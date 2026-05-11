#!/usr/bin/env python3
"""
Compare default vs tree algorithm runs and generate PSNR graphs.

This script compares optimization results between the default algorithm (default_single_frame)
and the tree-based algorithm (tree_single_frame) across different max_leaves/gaussians settings.
For each frame and leaf count, it generates a graph showing PSNR progression for:
1. Default run with specified max_initial_gaussians
2. Tree run with opacity 1.0 and specified tree_max_leaves
3. Tree run with opacity 0.5 and specified tree_max_leaves
"""

import json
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

# Default matplotlib style
PLOT_STYLE = "seaborn-v0_8-darkgrid"
DPI = 100
FIGURE_SIZE = (12, 7)

# ============================================================================
# DATA STRUCTURES
# ============================================================================

class RunMetrics:
    """Container for metrics from a single run."""
    def __init__(self, frame_name: str, param_value: int, opacity: Optional[float], is_default: bool):
        self.frame_name = frame_name
        self.param_value = param_value  # max_initial_gaussians or tree_max_leaves
        self.opacity = opacity  # None for default, 0.5 or 1.0 for tree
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


def generate_graph(frame_name: str, param_value: int, run_metrics_list: List[RunMetrics], output_path: Path):
    """
    Generate a single comparison graph for a frame and parameter value.
    
    Expected run_metrics_list contains:
    - One default run
    - One tree run with opacity 1.0
    - One tree run with opacity 0.5
    """
    # Separate by type and opacity
    default_run = None
    tree_opacity_1 = None
    tree_opacity_05 = None
    
    for run in run_metrics_list:
        if run.is_default:
            default_run = run
        elif run.opacity == 1.0:
            tree_opacity_1 = run
        elif run.opacity == 0.5:
            tree_opacity_05 = run
    
    # Setup plot
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    
    # Plot each run
    if default_run:
        ax.plot(default_run.iterations, default_run.psnr_values, 
                marker='o', linewidth=2, label=f"Default (gaussians={param_value})", color='#1f77b4')
    
    if tree_opacity_1:
        ax.plot(tree_opacity_1.iterations, tree_opacity_1.psnr_values,
                marker='s', linewidth=2, label=f"Tree (leaves={param_value}, opacity=1.0)", color='#ff7f0e')
    
    if tree_opacity_05:
        ax.plot(tree_opacity_05.iterations, tree_opacity_05.psnr_values,
                marker='^', linewidth=2, label=f"Tree (leaves={param_value}, opacity=0.5)", color='#2ca02c')
    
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
    
    print(f"\nFound data for {len(data)} frames")
    print()
    
    # Generate graphs
    total_graphs = 0
    for frame_name in sorted(data.keys()):
        frame_dir = OUTPUT_ROOT / frame_name
        print(f"Processing frame: {frame_name}")
        
        for param_value in sorted(data[frame_name].keys()):
            run_metrics_list = data[frame_name][param_value]
            
            # Check if we have the expected runs
            has_default = any(r.is_default for r in run_metrics_list)
            has_tree_1 = any(not r.is_default and r.opacity == 1.0 for r in run_metrics_list)
            has_tree_05 = any(not r.is_default and r.opacity == 0.5 for r in run_metrics_list)
            
            if not (has_default and has_tree_1 and has_tree_05):
                missing = []
                if not has_default:
                    missing.append("default")
                if not has_tree_1:
                    missing.append("tree_opacity_1.0")
                if not has_tree_05:
                    missing.append("tree_opacity_0.5")
                print(f"  ⚠ Skipping param_value={param_value}: missing {', '.join(missing)}")
                continue
            
            # Generate graph
            output_filename = f"psnr_param_{param_value:05d}.png"
            output_path = frame_dir / output_filename
            generate_graph(frame_name, param_value, run_metrics_list, output_path)
            total_graphs += 1
    
    print()
    print("=" * 80)
    print(f"Successfully generated {total_graphs} comparison graphs!")
    print(f"Graphs saved to: {OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    main()
