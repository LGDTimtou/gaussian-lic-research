import itertools
from pathlib import Path
import subprocess
import time
import signal
import os
import yaml
import argparse


CONFIG_PATH = Path.home() / "catkin_gaussian_loam/src/Gaussian-LIC/config/r3live.yaml"

# Edit this grid to test parameter sweeps.
# Each key must exist in r3live.yaml and each value must be a list.
PARAM_GRID = {
    "initial_opacity": [0.5, 0.7, 1.0],
    "tree_max_leaves": [1000, 2500, 5000, 10000, 20000],
    "tree_type": ["quadtree", "kdtree"],
    "coverage_alpha_threshold": [0.5, 0.7, 0.9],
}

# Coupled parameters: values inside one option stay linked together.
# Example: keep x and y paired while still combining with PARAM_GRID.
COUPLED_PARAM_GROUPS = {
    "rgb_edge_pair": [
        {"rgb_edge_canny_low": 30, "rgb_edge_canny_high": 90},
        {"rgb_edge_canny_low": 50, "rgb_edge_canny_high": 150},
        {"rgb_edge_canny_low": 100, "rgb_edge_canny_high": 300},
    ],
}

GAUSSIAN_START_CMD = "source ~/catkin_gaussian_loam/devel/setup.zsh; exec roslaunch gaussian_lic r3live.launch"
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


def run_single_combo(combo, run_idx, total_runs):
    print(f"\n=== Run {run_idx}/{total_runs} | params: {combo} ===")
    print("--- Starting Session 1: Gaussian LOAM ---")
    process1 = subprocess.Popen(
        GAUSSIAN_START_CMD,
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
        stop_process_group(process1, "Gaussian LOAM")
        stop_process_group(process2, "COCOLIC")
        raise
    finally:
        stop_process_group(process2, "COCOLIC")

    if gaussian_rc != 0:
        print(f"--- Gaussian LOAM ended with exit code {gaussian_rc}. ---")
    else:
        print("--- Gaussian LOAM finished successfully. ---")


def run_script(args):
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        original_text = f.read()

    original_config = yaml.safe_load(original_text)
    if not isinstance(original_config, dict):
        raise RuntimeError(f"Expected YAML mapping in {CONFIG_PATH}")

    # If --single flag is set, just run once without modifying config
    if args.single:
        print("--- Running single time without parameter sweep ---")
        run_single_combo({}, 1, 1)
        print("--- Single run completed. ---")
        return

    base_combos = generate_combinations(PARAM_GRID)
    coupled_combos = generate_coupled_combinations(COUPLED_PARAM_GROUPS)
    combos = merge_combo_sources(base_combos, coupled_combos)
    print(f"--- Running {len(combos)} parameter combinations ---")

    try:
        for run_idx, combo in enumerate(combos, start=1):
            run_config = dict(original_config)
            run_config.update(combo)
            write_config(run_config, CONFIG_PATH)
            run_single_combo(combo, run_idx, len(combos))
    finally:
        # Always restore the exact original file content (including comments/formatting).
        with CONFIG_PATH.open("w", encoding="utf-8") as f:
            f.write(original_text)
        print("--- Restored original r3live.yaml ---")

    print("--- All runs completed. ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Gaussian LIC with parameter sweeps or single run")
    parser.add_argument("--single", action="store_true", help="Run once without parameter sweep (no config modifications)")
    args = parser.parse_args()
    
    run_script(args)