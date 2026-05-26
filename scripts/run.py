import itertools
from pathlib import Path
import subprocess
import time
import signal
import os
import yaml
import argparse


LOAM_WORKSPACE = Path.home() / "catkin_gaussian_loam"
ORIG_WORKSPACE = Path.home() / "catkin_gaussian_orig"
WEIGHTED_WORKSPACE = Path.home() / "catkin_gaussian_weighted"
COCOLIC_CONFIG_PATH = Path.home() / "catkin_coco/src/Coco-LIC/config/ct_odometry_r3live.yaml"

CONFIG_PATHS = {
    "loam": LOAM_WORKSPACE / "src/Gaussian-LIC/config/r3live.yaml",
    "orig": ORIG_WORKSPACE / "src/gaussian-lic-research/config/r3live.yaml",
    "weighted": WEIGHTED_WORKSPACE / "src/gaussian-lic-research/config/r3live.yaml",
    "laplacian": WEIGHTED_WORKSPACE / "src/gaussian-lic-research/config/r3live.yaml",
}

# Edit these grids to test parameter sweeps for each workspace.
# Each key must exist in r3live.yaml and each value must be a list.
PARAM_GRID_LOAM = {
    "tree_max_leaves": [1000, 2500, 5000, 7500, 10000, 25000, 50000, 100000],
    "initial_opacity": [0.4, 0.7, 1],
    "coverage_alpha_threshold": [0.4, 0.7, 0.9],
    "rgb_only_edge_map": ["true", "false"],
}

PARAM_GRID_ORIG = {
    "downsample_rate": [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
}

PARAM_GRID_WEIGHTED = {
}

# Coupled parameters: values inside one option stay linked together.
# Example: keep x and y paired while still combining with the base param grid.
COUPLED_PARAM_GROUPS = {
    "rgb_edges": [
        {"rgb_edge_canny_low": 10, "rgb_edge_canny_high": 30},
        {"rgb_edge_canny_low": 30, "rgb_edge_canny_high": 90},
        {"rgb_edge_canny_low": 50, "rgb_edge_canny_high": 150},
    ]
}

GAUSSIAN_START_CMDS = {
    "loam": "source ~/catkin_gaussian_loam/devel/setup.zsh; exec roslaunch gaussian_lic r3live.launch",
    "orig": "source ~/catkin_gaussian_orig/devel/setup.zsh; exec roslaunch gaussian_lic r3live.launch",
    "weighted": "source ~/catkin_gaussian_weighted/devel/setup.zsh; exec roslaunch gaussian_lic r3live.launch",
    "laplacian": "source ~/catkin_gaussian_weighted/devel/setup.zsh; exec roslaunch gaussian_lic r3live.launch",
}

WEIGHTED_SAMPLING_METHODS = {
    "weighted": "gaussian",
    "laplacian": "laplacian",
}

COCOLIC_START_CMD = (
    "source ~/catkin_coco/devel/setup.zsh; "
    "roslaunch cocolic odometry.launch config_path:=config/ct_odometry_r3live.yaml"
)

COCOLIC_START_DELAY_SEC = 5


def stop_process_group(process, name):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGINT)
        print(f"--- Sent SIGINT to {name} ---")
    except ProcessLookupError:
        pass


def generate_combinations(param_grid):
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    values = [param_grid[key] for key in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def generate_coupled_combinations(coupled_groups):
    if not coupled_groups:
        return [{}]

    group_options = []
    seen_keys = set()

    for group_name, options in coupled_groups.items():
        if not options:
            raise ValueError(f"Coupled group '{group_name}' has no options")

        normalized_options = []
        for option in options:
            if not isinstance(option, dict) or not option:
                raise ValueError(f"Each option in coupled group '{group_name}' must be a non-empty dict")
            normalized_options.append(dict(option))

        option_keys = set(normalized_options[0].keys())
        for option in normalized_options[1:]:
            if set(option.keys()) != option_keys:
                raise ValueError(
                    f"All options in coupled group '{group_name}' must use the same keys"
                )

        overlap = seen_keys.intersection(option_keys)
        if overlap:
            raise ValueError(
                f"Duplicate coupled parameter key(s) across groups: {sorted(overlap)}"
            )

        seen_keys.update(option_keys)
        group_options.append(normalized_options)

    merged = []
    for choice_tuple in itertools.product(*group_options):
        combo = {}
        for option in choice_tuple:
            combo.update(option)
        merged.append(combo)

    return merged


def merge_combo_sources(base_combos, coupled_combos):
    merged = []
    for base in base_combos:
        for coupled in coupled_combos:
            overlap = set(base.keys()).intersection(coupled.keys())
            if overlap:
                raise ValueError(
                    f"Parameter key(s) exist in both PARAM_GRID and COUPLED_PARAM_GROUPS: {sorted(overlap)}"
                )
            merged_combo = dict(base)
            merged_combo.update(coupled)
            merged.append(merged_combo)
    return merged


def write_config(config, path):
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def prepare_run_config(original_config, combo, mode, dataset_name=None):
    run_config = dict(original_config)
    run_config.update(combo)
    sampling_method = WEIGHTED_SAMPLING_METHODS.get(mode)
    if sampling_method is not None:
        run_config["weighted_sampling_method"] = sampling_method
    if dataset_name:
        run_config["dataset_name"] = dataset_name
        run_config["dataset_bag_path"] = str(Path.home() / "data" / f"{dataset_name}.bag")
    return run_config


def set_bag_path(config_path, dataset_name):
    with config_path.open("r", encoding="utf-8") as f:
        original_text = f.read()

    config = yaml.safe_load(original_text)
    if not isinstance(config, dict):
        raise RuntimeError(f"Expected YAML mapping in {config_path}")

    # Always place datasets under the user's data folder: ~/data/<name>.bag
    bag_path = Path.home() / "data" / f"{dataset_name}.bag"
    config["bag_path"] = str(bag_path)
    write_config(config, config_path)
    return original_text


def get_dataset_list(args):
    if args.dataset and args.datasets:
        raise RuntimeError("Cannot use both --dataset and --datasets at the same time")
    if args.datasets:
        return args.datasets
    if args.dataset:
        return [args.dataset]
    return []


def run_single_combo(combo, run_idx, total_runs, start_cmd, mode, dataset_name=None):
    dataset_info = f" dataset={dataset_name}" if dataset_name else ""
    print(f"\n=== Run {run_idx}/{total_runs} [{mode.upper()}]{dataset_info} | params: {combo} ===")
    print(f"--- Starting Session 1: Gaussian {mode.upper()} ---")
    process1 = subprocess.Popen(
        start_cmd,
        executable="/bin/zsh",
        shell=True,
        preexec_fn=os.setsid,
    )

    # Give Gaussian LIC time to initialize topics before starting COCOLIC.
    time.sleep(COCOLIC_START_DELAY_SEC)

    print("--- Starting Session 2: COCOLIC ---")
    process2 = subprocess.Popen(
        COCOLIC_START_CMD,
        executable="/bin/zsh",
        shell=True,
        stdout=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

    try:
        # Gaussian LIC controls session lifetime.
        gaussian_rc = process1.wait()
    except KeyboardInterrupt:
        print("--- Interrupted. Stopping both sessions... ---")
        stop_process_group(process1, f"Gaussian {mode.upper()}")
        stop_process_group(process2, "COCOLIC")
        raise
    finally:
        stop_process_group(process2, "COCOLIC")

    if gaussian_rc != 0:
        print(f"--- Gaussian {mode.upper()} ended with exit code {gaussian_rc}. ---")
    else:
        print(f"--- Gaussian {mode.upper()} finished successfully. ---")


def run_workspace(args, mode):
    config_path = CONFIG_PATHS[mode]
    if mode == "loam":
        param_grid = PARAM_GRID_LOAM
    elif mode == "weighted":
        param_grid = PARAM_GRID_WEIGHTED
    else:
        param_grid = PARAM_GRID_ORIG
    start_cmd = GAUSSIAN_START_CMDS[mode]
    cocolic_original_text = None

    with config_path.open("r", encoding="utf-8") as f:
        original_text = f.read()

    original_config = yaml.safe_load(original_text)
    if not isinstance(original_config, dict):
        raise RuntimeError(f"Expected YAML mapping in {config_path}")

    dataset_names = get_dataset_list(args)

    # If --single flag is set, just run once without modifying config
    if args.single:
        print(f"--- Running single time without parameter sweep for {mode.upper()} ---")
        total_runs = len(dataset_names) if dataset_names else 1
        run_idx = 1

        for dataset_name in dataset_names or [None]:
            cocolic_original_text = None
            if dataset_name:
                cocolic_original_text = set_bag_path(COCOLIC_CONFIG_PATH, dataset_name)
            try:
                run_config = prepare_run_config(original_config, {}, mode, dataset_name)
                write_config(run_config, config_path)
                run_single_combo({}, run_idx, total_runs, start_cmd, mode, dataset_name)
            finally:
                if cocolic_original_text is not None:
                    with COCOLIC_CONFIG_PATH.open("w", encoding="utf-8") as f:
                        f.write(cocolic_original_text)
            run_idx += 1

        print(f"--- Single run completed for {mode.upper()}. ---")
        return

    base_combos = generate_combinations(param_grid)
    coupled_combos = generate_coupled_combinations(COUPLED_PARAM_GROUPS)
    combos = merge_combo_sources(base_combos, coupled_combos)
    dataset_names = get_dataset_list(args)
    total_runs = len(combos) * (len(dataset_names) if dataset_names else 1)
    print(f"--- Running {total_runs} parameter combinations for {mode.upper()} ---")

    try:
        run_idx = 1
        for dataset_name in dataset_names or [None]:
            cocolic_original_text = None
            if dataset_name:
                cocolic_original_text = set_bag_path(COCOLIC_CONFIG_PATH, dataset_name)
            try:
                for combo in combos:
                    run_config = prepare_run_config(original_config, combo, mode, dataset_name)
                    write_config(run_config, config_path)
                    run_single_combo(combo, run_idx, total_runs, start_cmd, mode, dataset_name)
                    run_idx += 1
            finally:
                if cocolic_original_text is not None:
                    with COCOLIC_CONFIG_PATH.open("w", encoding="utf-8") as f:
                        f.write(cocolic_original_text)
    finally:
        # Always restore the exact original file content (including comments/formatting).
        with config_path.open("w", encoding="utf-8") as f:
            f.write(original_text)
        if cocolic_original_text is not None:
            with COCOLIC_CONFIG_PATH.open("w", encoding="utf-8") as f:
                f.write(cocolic_original_text)
        print(f"--- Restored original r3live.yaml for {mode.upper()} ---")

    print(f"--- All runs completed for {mode.upper()}. ---")


def run_script(args):
    for mode in args.mode:
        run_workspace(args, mode)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Gaussian LIC with parameter sweeps or single run")
    parser.add_argument("--single", action="store_true", help="Run once without parameter sweep (no config modifications)")
    parser.add_argument("--mode", nargs="+", choices=["loam", "orig", "weighted", "laplacian"], default=["loam"], help="Modes to run (loam, orig, weighted, laplacian). Can specify multiple, e.g., --mode loam orig weighted laplacian")
    parser.add_argument("--dataset", help="Single dataset name to use for COCOLIC bag_path (writes <name>.bag)")
    parser.add_argument("--datasets", nargs="+", help="Multiple dataset names to sweep through in one run")
    args = parser.parse_args()
    
    run_script(args)