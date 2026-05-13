#!/usr/bin/env python3
"""
Compare default vs tree algorithm runs and generate PSNR graphs.

This script compares optimization results between the default algorithm (default_single_frame)
and the tree-based algorithm (tree_single_frame) across different max_leaves/gaussians settings.
For each frame and leaf count, it generates a graph showing PSNR progression for:
1. Default run with specified max_initial_gaussians
2. Tree run with specified tree_max_leaves
"""

import json
import statistics
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


# ============================================================================
# EDITABLE CONSTANTS
# ============================================================================

# Root directory containing the results
RESULTS_ROOT = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten")

# Folder names
DEFAULT_FOLDER = "default_single_frame"
TREE_FOLDER = "tree_single_frame"

# Where to save the generated graphs
OUTPUT_ROOT = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/comparison_graphs")

# Where to cache the summary data
SUMMARY_DATA_FILE = OUTPUT_ROOT / "summary_data.json"

# Default matplotlib style
PLOT_STYLE = "seaborn-v0_8-darkgrid"
DPI = 100
FIGURE_SIZE = (12, 7)

# ============================================================================
# LEGEND LABELS (customize for your thesis)
# ============================================================================
DEFAULT_METHOD_NAME = "Gaussian-LIC2"
TREE_METHOD_NAME = "Proposed Method"

# ============================================================================
# DATA STRUCTURES
# ============================================================================

class RunMetrics:
    """Container for metrics from a single run."""
    def __init__(self, frame_name: str, param_value: int, opacity: Optional[float], is_default: bool):
        self.frame_name = frame_name
        self.param_value = param_value  # max_initial_gaussians or tree_max_leaves
        self.opacity = opacity  # None for default, 1.0 for tree
        self.is_default = is_default
        self.iterations: List[int] = []  # optimization_count
        self.psnr_values: List[float] = []  # corresponding PSNR
    
    def add_snapshot(self, optimization_count: int, psnr: float):
        self.iterations.append(optimization_count)
        self.psnr_values.append(psnr)
    
    def __repr__(self):
        opacity_str = f"_opacity_{self.opacity}" if self.opacity is not None else ""
        param_name = "gaussians" if self.is_default else "leaves"
        return f"{'DEFAULT' if self.is_default else 'TREE'}{opacity_str}_{param_name}_{self.param_value}"


class SeriesSummary:
    """Mean and spread for a single iteration series."""
    def __init__(self, iterations: List[int], means: List[float], stddevs: List[float]):
        self.iterations = iterations
        self.means = means
        self.stddevs = stddevs


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_json(file_path: Path) -> Optional[Dict]:
    """Load JSON file with error handling."""
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Warning: Failed to load {file_path}: {e}")
        return None


def extract_metrics_from_snapshots(snapshot_data: Dict) -> Optional[Tuple[int, float]]:
    """Extract optimization_count and psnr from a snapshot object."""
    try:
        opt_count = snapshot_data.get("optimization_count")
        psnr = snapshot_data.get("psnr")
        if opt_count is not None and psnr is not None:
            return int(opt_count), float(psnr)
    except (ValueError, KeyError):
        pass
    return None


def process_default_run(run_dir: Path) -> List[RunMetrics]:
    """Process a default algorithm run folder."""
    results = []
    
    # Read run_info.json
    run_info = load_json(run_dir / "run_info.json")
    if not run_info:
        return results
    
    # max_initial_gaussians is nested in parameters
    parameters = run_info.get("parameters", {})
    max_gaussians = parameters.get("max_initial_gaussians")
    if max_gaussians is None:
        return results
    
    # Read metrics.json
    snapshot_file = run_dir / "optimization_snapshots" / "metrics.json"
    snapshot_data = load_json(snapshot_file)
    if not snapshot_data:
        return results
    
    frames = snapshot_data.get("frames", [])
    for frame_obj in frames:
        frame_name = frame_obj.get("frame_name")
        if not frame_name:
            continue
        
        run_metrics = RunMetrics(frame_name, max_gaussians, opacity=None, is_default=True)
        
        snapshots = frame_obj.get("snapshots", [])
        for snapshot in snapshots:
            result = extract_metrics_from_snapshots(snapshot)
            if result:
                opt_count, psnr = result
                run_metrics.add_snapshot(opt_count, psnr)
        
        if run_metrics.iterations:  # Only add if we have data
            results.append(run_metrics)
    
    return results


def process_tree_run(run_dir: Path) -> List[RunMetrics]:
    """Process a tree algorithm run folder."""
    results = []
    
    # Read run_info.json
    run_info = load_json(run_dir / "run_info.json")
    if not run_info:
        return results
    
    # tree_max_leaves and initial_opacity are nested in parameters
    parameters = run_info.get("parameters", {})
    tree_max_leaves = parameters.get("tree_max_leaves")
    initial_opacity = parameters.get("initial_opacity")
    
    if tree_max_leaves is None or initial_opacity is None:
        return results
    
    # Read snapshots.json
    snapshot_file = run_dir / "optimization_snapshots" / "snapshots.json"
    snapshot_data = load_json(snapshot_file)
    if not snapshot_data:
        return results
    
    frames = snapshot_data.get("frames", [])
    for frame_obj in frames:
        frame_name = frame_obj.get("frame_name")
        if not frame_name:
            continue
        
        if float(initial_opacity) != 1.0:
            continue

        run_metrics = RunMetrics(frame_name, tree_max_leaves, opacity=initial_opacity, is_default=False)
        
        snapshots = frame_obj.get("snapshots", [])
        for snapshot in snapshots:
            result = extract_metrics_from_snapshots(snapshot)
            if result:
                opt_count, psnr = result
                run_metrics.add_snapshot(opt_count, psnr)
        
        if run_metrics.iterations:  # Only add if we have data
            results.append(run_metrics)
    
    return results


def collect_runs() -> Dict[str, Dict[int, List[RunMetrics]]]:
    """
    Collect all runs and organize by frame_name and param_value.
    
    Returns:
        dict: {frame_name: {param_value: [RunMetrics, ...]}}
    """
    data = defaultdict(lambda: defaultdict(list))
    
    default_dir = RESULTS_ROOT / DEFAULT_FOLDER
    tree_dir = RESULTS_ROOT / TREE_FOLDER
    
    # Process default runs
    if default_dir.exists():
        print(f"Processing default runs from {default_dir}...")
        for run_folder in default_dir.iterdir():
            if run_folder.is_dir():
                runs = process_default_run(run_folder)
                for run in runs:
                    data[run.frame_name][run.param_value].append(run)
    
    # Process tree runs
    if tree_dir.exists():
        print(f"Processing tree runs from {tree_dir}...")
        for run_folder in tree_dir.iterdir():
            if run_folder.is_dir():
                runs = process_tree_run(run_folder)
                for run in runs:
                    data[run.frame_name][run.param_value].append(run)
    
    return data


def build_frame_summary(data: Dict[str, Dict[int, List[RunMetrics]]]) -> Dict[int, Dict[str, Dict[int, List[float]]]]:
    """Aggregate PSNR values by parameter value, variant, and iteration across frames."""
    summary = defaultdict(lambda: {"default": defaultdict(list), "tree": defaultdict(list)})

    for frame_runs in data.values():
        for param_value, run_metrics_list in frame_runs.items():
            default_run = next((run for run in run_metrics_list if run.is_default), None)
            tree_run = next((run for run in run_metrics_list if not run.is_default and run.opacity == 1.0), None)

            if default_run is not None:
                for iteration, psnr in zip(default_run.iterations, default_run.psnr_values):
                    summary[param_value]["default"][iteration].append(psnr)

            if tree_run is not None:
                for iteration, psnr in zip(tree_run.iterations, tree_run.psnr_values):
                    summary[param_value]["tree"][iteration].append(psnr)

    return summary


def summarize_iteration_series(series_map: Dict[int, List[float]]) -> SeriesSummary:
    """Convert an iteration-to-values mapping into sorted mean/stddev series."""
    iterations = sorted(series_map.keys())
    means: List[float] = []
    stddevs: List[float] = []

    for iteration in iterations:
        values = series_map[iteration]
        means.append(statistics.mean(values))
        stddevs.append(statistics.pstdev(values) if len(values) > 1 else 0.0)

    return SeriesSummary(iterations, means, stddevs)


def format_param_value(param_value: int) -> str:
    """Format parameter value with K notation (e.g., 5000 -> [5K])."""
    if param_value >= 1000 and param_value % 1000 == 0:
        return f"[{param_value // 1000}K]"
    return f"[{param_value}]"


def generate_summary_graph(
    title: str,
    default_summary: SeriesSummary,
    tree_summary: SeriesSummary,
    output_path: Path,
    label_suffix: str = "",
):
    """Generate a summary plot with mean curves and shaded spread."""
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(14, 8), dpi=DPI)

    ax.plot(
        default_summary.iterations,
        default_summary.means,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label=f"{DEFAULT_METHOD_NAME}{label_suffix}",
    )
    ax.fill_between(
        default_summary.iterations,
        [m - s for m, s in zip(default_summary.means, default_summary.stddevs)],
        [m + s for m, s in zip(default_summary.means, default_summary.stddevs)],
        color="#1f77b4",
        alpha=0.15,
    )

    ax.plot(
        tree_summary.iterations,
        tree_summary.means,
        color="#ff7f0e",
        linewidth=2.2,
        marker="s",
        markersize=4,
        label=f"{TREE_METHOD_NAME}{label_suffix}",
    )
    ax.fill_between(
        tree_summary.iterations,
        [m - s for m, s in zip(tree_summary.means, tree_summary.stddevs)],
        [m + s for m, s in zip(tree_summary.means, tree_summary.stddevs)],
        color="#ff7f0e",
        alpha=0.15,
    )

    ax.set_xlabel("Optimization Iteration", fontsize=12, fontweight="bold")
    ax.set_ylabel("PSNR (dB)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.minorticks_on()
    ax.grid(which='major', linestyle='--', linewidth=0.8, color='0.6', alpha=0.9)
    ax.grid(which='minor', linestyle='--', linewidth=0.5, color='0.85', alpha=0.6)
    ax.set_xlim(left=0)
    ax.legend(fontsize=11, loc="best")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary: {output_path}")


def save_summary_data(summary_by_param: Dict[int, Dict[str, Dict[int, List[float]]]], file_path: Path):
    """Save aggregated summary data to JSON for later quick regeneration."""
    output_dict = {}

    for param_value in sorted(summary_by_param.keys()):
        param_key = str(param_value)
        output_dict[param_key] = {}

        for variant in ["default", "tree"]:
            series = summarize_iteration_series(summary_by_param[param_value][variant])
            output_dict[param_key][variant] = [
                {
                    "iteration": int(it),
                    "mean": float(mean),
                    "stddev": float(stddev),
                }
                for it, mean, stddev in zip(series.iterations, series.means, series.stddevs)
            ]

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(output_dict, f, indent=2)
    print(f"  Saved summary data: {file_path}")
    return output_dict


def load_summary_data(file_path: Path) -> Optional[Dict[str, Dict[str, List[Dict]]]]:
    """Load summary data from JSON file."""
    if not file_path.exists():
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Failed to load summary data: {e}")
        return None


def regenerate_plots_from_data(data_dict: Dict[str, Dict[str, List[Dict]]]):
    """Regenerate summary plots from cached JSON data."""
    summary_root = OUTPUT_ROOT / "summary"
    summary_root.mkdir(parents=True, exist_ok=True)

    print("\nRegenerating plots from cached summary data...")
    print()

    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=DPI)
    param_colors = plt.cm.tab10.colors
    param_values = sorted([int(k) for k in data_dict.keys()])

    for index, param_value in enumerate(param_values):
        param_key = str(param_value)
        color = param_colors[index % len(param_colors)]

        for variant, linestyle, label in [("default", "-", DEFAULT_METHOD_NAME), ("tree", "--", TREE_METHOD_NAME)]:
            data_points = data_dict[param_key][variant]
            iterations = [p["iteration"] for p in data_points]
            means = [p["mean"] for p in data_points]
            stddevs = [p["stddev"] for p in data_points]

            ax.plot(
                iterations,
                means,
                color=color,
                linewidth=2.0,
                linestyle=linestyle,
                label=f"{label} {format_param_value(param_value)}",
            )
            ax.fill_between(
                iterations,
                [m - s for m, s in zip(means, stddevs)],
                [m + s for m, s in zip(means, stddevs)],
                color=color,
                alpha=0.10,
            )

    ax.set_xlabel("Optimization Iteration", fontsize=12, fontweight="bold")
    ax.set_ylabel("PSNR (dB)", fontsize=12, fontweight="bold")
    ax.set_title("PSNR Summary Across All Frames", fontsize=14, fontweight="bold")
    ax.minorticks_on()
    ax.grid(which='major', linestyle='--', linewidth=0.8, color='0.6', alpha=0.9)
    ax.grid(which='minor', linestyle='--', linewidth=0.5, color='0.85', alpha=0.6)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1)
    fig.tight_layout()

    all_params_path = summary_root / "summary_all_params.png"
    plt.savefig(all_params_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary: {all_params_path}")

    for param_value in param_values:
        param_key = str(param_value)
        data_points_default = data_dict[param_key]["default"]
        data_points_tree = data_dict[param_key]["tree"]

        iterations_default = [p["iteration"] for p in data_points_default]
        means_default = [p["mean"] for p in data_points_default]
        stddevs_default = [p["stddev"] for p in data_points_default]

        iterations_tree = [p["iteration"] for p in data_points_tree]
        means_tree = [p["mean"] for p in data_points_tree]
        stddevs_tree = [p["stddev"] for p in data_points_tree]

        default_summary = SeriesSummary(iterations_default, means_default, stddevs_default)
        tree_summary = SeriesSummary(iterations_tree, means_tree, stddevs_tree)

        param_path = summary_root / f"summary_{param_value:05d}.png"
        generate_summary_graph(
            title=f"PSNR Summary: {param_value} Gaussians / Leaves",
            default_summary=default_summary,
            tree_summary=tree_summary,
            output_path=param_path,
        )

    numerical_results = generate_numerical_results(data_dict)
    save_numerical_results_to_csv(numerical_results, OUTPUT_ROOT / "numerical_results.csv")


def generate_numerical_results(data_dict: Dict[str, Dict[str, List[Dict]]]) -> Dict:
    """Generate numerical results for thesis: PSNR improvements, convergence metrics, etc."""
    results = {}
    param_values = sorted([int(k) for k in data_dict.keys()])

    for param_value in param_values:
        param_key = str(param_value)
        default_data = data_dict[param_key]["default"]
        tree_data = data_dict[param_key]["tree"]

        # Extract final PSNR (last iteration)
        default_final_psnr = default_data[-1]["mean"] if default_data else 0
        tree_final_psnr = tree_data[-1]["mean"] if tree_data else 0
        
        # Extract initial PSNR (first iteration, usually iteration 0)
        default_initial_psnr = default_data[0]["mean"] if default_data else 0
        tree_initial_psnr = tree_data[0]["mean"] if tree_data else 0

        # Calculate improvements
        psnr_improvement = tree_final_psnr - default_final_psnr
        psnr_improvement_pct = (psnr_improvement / default_final_psnr * 100) if default_final_psnr != 0 else 0
        
        # Convergence speed: iterations to reach 90% of final PSNR
        def iterations_to_threshold(data, threshold_pct):
            """Find iteration number where PSNR reaches threshold% of final value."""
            final_psnr = data[-1]["mean"]
            threshold_psnr = final_psnr * threshold_pct / 100.0
            for point in data:
                if point["mean"] >= threshold_psnr:
                    return point["iteration"]
            return data[-1]["iteration"]

        default_iter_90 = iterations_to_threshold(default_data, 90)
        tree_iter_90 = iterations_to_threshold(tree_data, 90)
        convergence_speedup = (default_iter_90 - tree_iter_90) / default_iter_90 * 100 if default_iter_90 > 0 else 0

        results[param_value] = {
            "default_initial_psnr": round(default_initial_psnr, 3),
            "default_final_psnr": round(default_final_psnr, 3),
            "tree_initial_psnr": round(tree_initial_psnr, 3),
            "tree_final_psnr": round(tree_final_psnr, 3),
            "psnr_improvement_db": round(psnr_improvement, 3),
            "psnr_improvement_pct": round(psnr_improvement_pct, 2),
            "default_iterations_to_90pct": default_iter_90,
            "tree_iterations_to_90pct": tree_iter_90,
            "convergence_speedup_pct": round(convergence_speedup, 2),
        }

    return results


def print_numerical_results(results: Dict):
    """Print formatted numerical results for thesis."""
    print("\n" + "=" * 100)
    print("NUMERICAL RESULTS: PSNR Comparison Between Methods")
    print("=" * 100)
    print()

    for param_value in sorted(results.keys()):
        data = results[param_value]
        print(f"Configuration: {format_param_value(param_value)}")
        print("-" * 100)
        print(f"  {DEFAULT_METHOD_NAME}:")
        print(f"    - Initial PSNR (iter 0):  {data['default_initial_psnr']:.3f} dB")
        print(f"    - Final PSNR (iter 100):  {data['default_final_psnr']:.3f} dB")
        print(f"    - Iterations to 90% convergence: {data['default_iterations_to_90pct']}")
        print()
        print(f"  {TREE_METHOD_NAME}:")
        print(f"    - Initial PSNR (iter 0):  {data['tree_initial_psnr']:.3f} dB")
        print(f"    - Final PSNR (iter 100):  {data['tree_final_psnr']:.3f} dB")
        print(f"    - Iterations to 90% convergence: {data['tree_iterations_to_90pct']}")
        print()
        print(f"  Improvements ({TREE_METHOD_NAME} vs {DEFAULT_METHOD_NAME}):")
        print(f"    - PSNR gain: +{data['psnr_improvement_db']:.3f} dB ({data['psnr_improvement_pct']:+.2f}%)")
        print(f"    - Convergence speedup: {data['convergence_speedup_pct']:.2f}% faster")
        print()

    # Overall statistics
    print("=" * 100)
    print("OVERALL STATISTICS")
    print("=" * 100)
    avg_psnr_improvement = sum(r["psnr_improvement_db"] for r in results.values()) / len(results)
    avg_psnr_improvement_pct = sum(r["psnr_improvement_pct"] for r in results.values()) / len(results)
    avg_convergence_speedup = sum(r["convergence_speedup_pct"] for r in results.values()) / len(results)

    print(f"\nAverage PSNR improvement: +{avg_psnr_improvement:.3f} dB ({avg_psnr_improvement_pct:+.2f}%)")
    print(f"Average convergence speedup: {avg_convergence_speedup:.2f}% faster")
    print()


def save_numerical_results_to_csv(results: Dict, output_path: Path):
    """Save numerical results to CSV for easy integration into thesis."""
    import csv
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            "Gaussians/Leaves",
            f"{DEFAULT_METHOD_NAME} Initial PSNR (dB)",
            f"{DEFAULT_METHOD_NAME} Final PSNR (dB)",
            f"{TREE_METHOD_NAME} Initial PSNR (dB)",
            f"{TREE_METHOD_NAME} Final PSNR (dB)",
            "PSNR Improvement (dB)",
            "PSNR Improvement (%)",
            f"{DEFAULT_METHOD_NAME} Iter to 90%",
            f"{TREE_METHOD_NAME} Iter to 90%",
            "Convergence Speedup (%)",
        ])
        
        # Data rows
        for param_value in sorted(results.keys()):
            data = results[param_value]
            writer.writerow([
                param_value,
                data["default_initial_psnr"],
                data["default_final_psnr"],
                data["tree_initial_psnr"],
                data["tree_final_psnr"],
                data["psnr_improvement_db"],
                data["psnr_improvement_pct"],
                data["default_iterations_to_90pct"],
                data["tree_iterations_to_90pct"],
                data["convergence_speedup_pct"],
            ])
    
    print(f"  Saved results to: {output_path}")


def save_raw_run_data_to_csv(data: Dict[str, Dict[int, List[RunMetrics]]], output_path: Path):
    """Save raw per-run PSNR values for every frame, parameter, and iteration."""
    import csv
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame",
            "Gaussians/Leaves",
            "Method",
            "Iteration",
            "PSNR (dB)",
        ])

        for frame_name in sorted(data.keys()):
            for param_value in sorted(data[frame_name].keys()):
                for run_metrics in data[frame_name][param_value]:
                    method = DEFAULT_METHOD_NAME if run_metrics.is_default else TREE_METHOD_NAME
                    for iteration, psnr in zip(run_metrics.iterations, run_metrics.psnr_values):
                        writer.writerow([
                            frame_name,
                            param_value,
                            method,
                            iteration,
                            psnr,
                        ])

    print(f"  Saved raw run data to: {output_path}")


def aggregate_run_data(data: Dict[str, Dict[int, List[RunMetrics]]]) -> Dict[Tuple[int, str, int], List[float]]:
    """Group raw run data by parameter, method, and iteration."""
    aggregated = defaultdict(list)

    for frame_name in sorted(data.keys()):
        for param_value in sorted(data[frame_name].keys()):
            for run_metrics in data[frame_name][param_value]:
                method = DEFAULT_METHOD_NAME if run_metrics.is_default else TREE_METHOD_NAME
                for iteration, psnr in zip(run_metrics.iterations, run_metrics.psnr_values):
                    aggregated[(param_value, method, iteration)].append(psnr)

    return aggregated


def save_aggregated_run_data_to_csv(aggregated_data: Dict[Tuple[int, str, int], List[float]], output_path: Path):
    """Save aggregated PSNR statistics grouped by parameter, method, and iteration."""
    import csv
    import statistics

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Gaussians/Leaves",
            "Method",
            "Iteration",
            "Mean PSNR (dB)",
            "Stddev PSNR (dB)",
            "Count",
        ])

        for (param_value, method, iteration), psnr_values in sorted(aggregated_data.items()):
            mean_psnr = statistics.mean(psnr_values)
            stddev_psnr = statistics.pstdev(psnr_values) if len(psnr_values) > 1 else 0.0
            writer.writerow([
                param_value,
                method,
                iteration,
                round(mean_psnr, 6),
                round(stddev_psnr, 6),
                len(psnr_values),
            ])

    print(f"  Saved aggregated run data to: {output_path}")


def build_summary_plots(data: Dict[str, Dict[int, List[RunMetrics]]]):
    """Generate summary plots across all frames and per parameter value."""
    summary_root = OUTPUT_ROOT / "summary"
    summary_by_param = build_frame_summary(data)

    summary_data_dict = save_summary_data(summary_by_param, SUMMARY_DATA_FILE)
    numerical_results = generate_numerical_results(summary_data_dict)
    save_numerical_results_to_csv(numerical_results, OUTPUT_ROOT / "numerical_results.csv")

    # One graph that combines all parameters across all frames.
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=DPI)
    param_colors = plt.cm.tab10.colors

    for index, param_value in enumerate(sorted(summary_by_param.keys())):
        color = param_colors[index % len(param_colors)]
        default_summary = summarize_iteration_series(summary_by_param[param_value]["default"])
        tree_summary = summarize_iteration_series(summary_by_param[param_value]["tree"])

        ax.plot(
            default_summary.iterations,
            default_summary.means,
            color=color,
            linewidth=2.0,
            linestyle="-",
            label=f"{DEFAULT_METHOD_NAME} {format_param_value(param_value)}",
        )
        ax.fill_between(
            default_summary.iterations,
            [m - s for m, s in zip(default_summary.means, default_summary.stddevs)],
            [m + s for m, s in zip(default_summary.means, default_summary.stddevs)],
            color=color,
            alpha=0.10,
        )

        ax.plot(
            tree_summary.iterations,
            tree_summary.means,
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"{TREE_METHOD_NAME} {format_param_value(param_value)}",
        )
        ax.fill_between(
            tree_summary.iterations,
            [m - s for m, s in zip(tree_summary.means, tree_summary.stddevs)],
            [m + s for m, s in zip(tree_summary.means, tree_summary.stddevs)],
            color=color,
            alpha=0.10,
        )

    ax.set_xlabel("Optimization Iteration", fontsize=12, fontweight="bold")
    ax.set_ylabel("PSNR (dB)", fontsize=12, fontweight="bold")
    ax.set_title("PSNR Summary Across All Frames", fontsize=14, fontweight="bold")
    ax.minorticks_on()
    ax.grid(which='major', linestyle='--', linewidth=0.8, color='0.6', alpha=0.9)
    ax.grid(which='minor', linestyle='--', linewidth=0.5, color='0.85', alpha=0.6)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1)
    fig.tight_layout()

    summary_root.mkdir(parents=True, exist_ok=True)
    all_params_path = summary_root / "summary_all_params.png"
    plt.savefig(all_params_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary: {all_params_path}")

    # Separate graph for each parameter value.
    for param_value in sorted(summary_by_param.keys()):
        default_summary = summarize_iteration_series(summary_by_param[param_value]["default"])
        tree_summary = summarize_iteration_series(summary_by_param[param_value]["tree"])

        param_path = summary_root / f"summary_{param_value:05d}.png"
        generate_summary_graph(
            title=f"PSNR Summary: {param_value} Gaussians / Leaves",
            default_summary=default_summary,
            tree_summary=tree_summary,
            output_path=param_path,
        )


def generate_graph(frame_name: str, param_value: int, run_metrics_list: List[RunMetrics], output_path: Path):
    """
    Generate a single comparison graph for a frame and parameter value.
    
    Expected run_metrics_list contains:
    - One default run
    - One tree run with opacity 1.0
    """
    # Separate by type and opacity
    default_run = None
    tree_opacity_1 = None
    
    for run in run_metrics_list:
        if run.is_default:
            default_run = run
        elif run.opacity == 1.0:
            tree_opacity_1 = run
    
    # Setup plot
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    
    # Plot each run
    if default_run:
        ax.plot(default_run.iterations, default_run.psnr_values, 
                marker='o', linewidth=2, label=f"Default (gaussians={param_value})", color='#1f77b4')
    
    if tree_opacity_1:
        ax.plot(tree_opacity_1.iterations, tree_opacity_1.psnr_values,
                marker='s', linewidth=2, label=f"Tree (leaves={param_value})", color='#ff7f0e')
    
    # Formatting
    ax.set_xlabel("Optimization Iteration", fontsize=12, fontweight='bold')
    ax.set_ylabel("PSNR (dB)", fontsize=12, fontweight='bold')
    ax.set_title(f"PSNR Comparison: {frame_name} (max_leaves/gaussians={param_value})", 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Save figure
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    numerical_results = generate_numerical_results(data_dict)
    save_numerical_results_to_csv(numerical_results, OUTPUT_ROOT / "numerical_results.csv")


def generate_combined_graph(frame_name: str, frame_runs: Dict[int, List[RunMetrics]], output_path: Path):
    """Generate one combined graph for a frame with all parameter values."""
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=DPI)

    param_values = sorted(frame_runs.keys())
    param_colors = plt.cm.tab10.colors
    variant_styles = {
        "default": {"label": "Default", "linestyle": "-", "marker": "o"},
        "tree_1": {"label": "Tree", "linestyle": "--", "marker": "s"},
    }

    for index, param_value in enumerate(param_values):
        color = param_colors[index % len(param_colors)]
        run_metrics_list = frame_runs[param_value]
        default_run = next((run for run in run_metrics_list if run.is_default), None)
        tree_opacity_1 = next((run for run in run_metrics_list if not run.is_default and run.opacity == 1.0), None)

        series = [
            (default_run, variant_styles["default"]),
            (tree_opacity_1, variant_styles["tree_1"]),
        ]

        for run, style in series:
            if run is None:
                continue
            ax.plot(
                run.iterations,
                run.psnr_values,
                label=f"{style['label']} (leaves/gaussians={param_value})",
                color=color,
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=1.8,
                markersize=4,
                alpha=0.95,
            )

    ax.set_xlabel("Optimization Iteration", fontsize=12, fontweight='bold')
    ax.set_ylabel("PSNR (dB)", fontsize=12, fontweight='bold')
    ax.set_title(f"PSNR Comparison: {frame_name} (all parameter values)", fontsize=14, fontweight='bold')
    ax.minorticks_on()
    ax.grid(which='major', linestyle='--', linewidth=0.8, color='0.6', alpha=0.9)
    ax.grid(which='minor', linestyle='--', linewidth=0.5, color='0.85', alpha=0.6)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9, loc='center left', bbox_to_anchor=(1.02, 0.5), ncol=1)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved combined: {output_path}")


def main():
    """Main execution function."""
    print("=" * 80)
    print("Comparing Default vs Tree Algorithm Runs")
    print("=" * 80)
    print(f"Results root: {RESULTS_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print()
    
    # Collect all runs
    data = collect_runs()
    
    if not data:
        print("No runs found!")
        return

    raw_csv_path = OUTPUT_ROOT / "raw_run_data.csv"
    save_raw_run_data_to_csv(data, raw_csv_path)
    
    aggregated_data = aggregate_run_data(data)
    aggregated_csv_path = OUTPUT_ROOT / "aggregated_run_data.csv"
    save_aggregated_run_data_to_csv(aggregated_data, aggregated_csv_path)
    
    # Check if cached summary data exists
    cached_data = load_summary_data(SUMMARY_DATA_FILE)
    if cached_data:
        print("Cached summary data found! Skipping data reprocessing.")
        print()
        regenerate_plots_from_data(cached_data)
        print()
        print("Summary graphs regenerated from cached data under the summary/ folder.")
        print()
        return
    
    print(f"\nFound data for {len(data)} frames")
    print()

    build_summary_plots(data)
    print()
    print("Summary graphs generated under the summary/ folder.")
    print()
    
    # Generate graphs
    total_graphs = 0
    for frame_name in sorted(data.keys()):
        frame_dir = OUTPUT_ROOT / frame_name
        print(f"Processing frame: {frame_name}")

        valid_frame_runs = {}
        
        for param_value in sorted(data[frame_name].keys()):
            run_metrics_list = data[frame_name][param_value]
            valid_frame_runs[param_value] = run_metrics_list
            
            # Check if we have the expected runs
            has_default = any(r.is_default for r in run_metrics_list)
            has_tree_1 = any(not r.is_default and r.opacity == 1.0 for r in run_metrics_list)
            
            if not (has_default and has_tree_1):
                missing = []
                if not has_default:
                    missing.append("default")
                if not has_tree_1:
                    missing.append("tree")
                print(f"  ⚠ Skipping param_value={param_value}: missing {', '.join(missing)}")
                continue
            
            # Generate graph
            output_filename = f"psnr_param_{param_value:05d}.png"
            output_path = frame_dir / output_filename
            generate_graph(frame_name, param_value, run_metrics_list, output_path)
            total_graphs += 1

        if valid_frame_runs:
            combined_output_path = frame_dir / "psnr_combined_all_params.png"
            generate_combined_graph(frame_name, valid_frame_runs, combined_output_path)
            total_graphs += 1
    
    print()
    print("=" * 80)
    print(f"Successfully generated {total_graphs} comparison graphs!")
    print(f"Graphs saved to: {OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    main()
