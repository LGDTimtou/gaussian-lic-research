#!/usr/bin/env python3
"""
Visualize results from Gaussian-LIC parameter sweep experiments.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Configuration - edit these constants
RESULTS_ROOT = Path.home() / "Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/tree_benchmark_no_opt_snapshots"
OUTPUT_DIR = Path.home() / "catkin_gaussian_loam/src/Gaussian-LIC/scripts/viz_output"

# Metrics to visualize
METRICS = ["train_psnr", "train_ssim", "train_lpips", "novel_psnr", "novel_ssim", "novel_lpips"]
METRIC_LABELS = {
    "train_psnr": "Train PSNR (dB)",
    "train_ssim": "Train SSIM",
    "train_lpips": "Train LPIPS",
    "novel_psnr": "Novel PSNR (dB)",
    "novel_ssim": "Novel SSIM",
    "novel_lpips": "Novel LPIPS",
}

# Better is higher for PSNR and SSIM, lower for LPIPS
HIGHER_BETTER = ["train_psnr", "train_ssim", "novel_psnr", "novel_ssim"]

# Best-config analysis settings
BEST_RANGE_METRIC = "novel_psnr"

# Parallel coordinates settings
PARALLEL_COORD_TOP_N = 60
PARALLEL_COORD_BIN_SIZE = 50_000
PARALLEL_COORD_COLUMNS = [
    "num_final_gaussians",
    "novel_psnr",
    "tree_type",
    "tree_max_leaves",
    "rgb_edge_pair",
    "coverage_alpha_threshold",
    "initial_opacity",
    "novel_lpips",
]

# Scatter plot settings
SCATTER_Y_METRIC = "novel_psnr"
SCATTER_Y_LABEL = "Novel PSNR (dB)"
SCATTER_COLOR_PARAMS = [
    "tree_type",
    "tree_max_leaves",
    "coverage_alpha_threshold",
    "initial_opacity",
    "rgb_edge_pair",
]


def load_all_results() -> List[Dict]:
    """Load all run_info.json files and extract data."""
    data = []
    json_files = list(RESULTS_ROOT.glob("*/run_info.json"))
    print(f"Found {len(json_files)} run_info.json files")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                run_data = json.load(f)
            
            # Extract tree_type from folder name
            folder_name = run_data["paths"]["run_folder_name"]
            tree_type = extract_tree_type(folder_name)
            
            # Combine parameters and metrics with tree_type
            record = {
                **run_data["parameters"],
                **run_data["final_stats"],
                "tree_type": tree_type,
                "folder_name": folder_name,
            }
            data.append(record)
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return data


def extract_tree_type(folder_name: str) -> str:
    """Extract tree_type from folder name."""
    if "tree-quadtree" in folder_name:
        return "quadtree"
    elif "tree-kdtree" in folder_name:
        return "kdtree"
    else:
        return "unknown"


def create_dataframe(data: List[Dict]) -> pd.DataFrame:
    """Convert list of records to DataFrame."""
    df = pd.DataFrame(data)
    return df


def _param_signature(row: pd.Series) -> str:
    """Compact parameter signature for labeling/summary."""
    return (
        f"tree={row['tree_type']}, leaves={int(row['tree_max_leaves'])}, "
        f"rgb={int(row['rgb_edge_canny_low'])}-{int(row['rgb_edge_canny_high'])}, "
        f"cov={row['coverage_alpha_threshold']:.2f}, op={row['initial_opacity']:.2f}"
    )


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add helper columns used by plots."""
    df = df.copy()
    df["rgb_edge_pair"] = df.apply(
        lambda row: f"{int(row['rgb_edge_canny_low'])}-{int(row['rgb_edge_canny_high'])}",
        axis=1,
    )
    return df


def _min_max_normalize(series: pd.Series) -> pd.Series:
    """Normalize a series to [0, 1], robust to constant values."""
    s_min = series.min()
    s_max = series.max()
    if s_max - s_min < 1e-12:
        return pd.Series(np.full(len(series), 0.5), index=series.index)
    return (series - s_min) / (s_max - s_min)


def plot_param_scatter_psnr(df: pd.DataFrame, param: str, output_file: Path):
    """Plot num_final_gaussians vs novel PSNR, colored by a chosen parameter."""
    plot_df = df.copy()

    fig, ax = plt.subplots(figsize=(12, 7))
    x = plot_df["num_final_gaussians"].astype(float)
    y = plot_df[SCATTER_Y_METRIC].astype(float)

    ax.set_xscale("log")
    ax.set_xlabel("Number of Final Gaussians")
    ax.set_ylabel(SCATTER_Y_LABEL)
    ax.grid(alpha=0.25)

    # Use fixed discrete colors for all parameter values.
    if pd.api.types.is_numeric_dtype(plot_df[param]):
        unique_vals = sorted(plot_df[param].astype(float).unique())
        def format_num(v: float) -> str:
            return str(int(v)) if float(v).is_integer() else f"{v:g}"
        labels = [format_num(v) for v in unique_vals]
        value_to_label = {v: format_num(v) for v in unique_vals}
        plot_df["_param_label"] = plot_df[param].astype(float).map(value_to_label)
    else:
        labels = [str(v) for v in pd.Index(plot_df[param]).drop_duplicates().tolist()]
        plot_df["_param_label"] = plot_df[param].astype(str)

    # Use vibrant, highly contrasting colors (husl palette)
    palette = sns.color_palette("husl", n_colors=len(labels))
    color_map = {label: palette[i % len(palette)] for i, label in enumerate(labels)}

    for label in labels:
        subset = plot_df[plot_df["_param_label"] == label]
        ax.scatter(
            subset["num_final_gaussians"],
            subset[SCATTER_Y_METRIC],
            s=60,
            alpha=0.85,
            color=color_map[label],
            label=label,
            edgecolors="black",
            linewidth=0.5,
        )

    ax.legend(title=param, loc="best")

    ax.set_title(f"{SCATTER_Y_LABEL} vs #Gaussians colored by {param}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def plot_all_runs_scatter_monochrome(df: pd.DataFrame, output_file: Path):
    """Plot all runs together without color coding."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(
        df["num_final_gaussians"],
        df[SCATTER_Y_METRIC],
        s=40,
        alpha=0.65,
        color="dimgray",
        edgecolors="none",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Number of Final Gaussians")
    ax.set_ylabel(SCATTER_Y_LABEL)
    ax.set_title("All runs: Novel PSNR vs Number of Final Gaussians", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def find_bad_setups(df: pd.DataFrame) -> pd.DataFrame:
    """Find runs that are dominated by another run with fewer gaussians and higher PSNR."""
    working = df.copy().sort_values(["num_final_gaussians", "novel_psnr"], ascending=[True, False]).reset_index(drop=True)

    best_psnr_so_far = -np.inf
    best_run_so_far = None
    bad_rows = []

    for gaussian_count, group in working.groupby("num_final_gaussians", sort=True):
        for _, row in group.iterrows():
            if best_run_so_far is not None and row[SCATTER_Y_METRIC] < best_psnr_so_far:
                bad_row = row.copy()
                bad_row["dominating_folder_name"] = best_run_so_far["folder_name"]
                bad_row["dominating_num_final_gaussians"] = int(best_run_so_far["num_final_gaussians"])
                bad_row["dominating_novel_psnr"] = float(best_run_so_far[SCATTER_Y_METRIC])
                bad_rows.append(bad_row)

            if row[SCATTER_Y_METRIC] > best_psnr_so_far:
                best_psnr_so_far = float(row[SCATTER_Y_METRIC])
                best_run_so_far = row

    bad_df = pd.DataFrame(bad_rows)
    if not bad_df.empty:
        bad_df = bad_df.sort_values(["num_final_gaussians", SCATTER_Y_METRIC], ascending=[True, True]).reset_index(drop=True)
    return bad_df


def save_bad_setup_report(df: pd.DataFrame, output_file: Path):
    """Write a text file listing all dominated runs."""
    bad_df = find_bad_setups(df)

    with open(output_file, "w") as f:
        f.write("Bad setups report\n")
        f.write("A run is marked bad when there exists another run with fewer gaussians and higher PSNR.\n\n")
        f.write(f"Total runs: {len(df)}\n")
        f.write(f"Bad runs: {len(bad_df)}\n\n")

        if bad_df.empty:
            f.write("No dominated runs found.\n")
        else:
            for row in bad_df.itertuples():
                f.write(
                    f"BAD | PSNR={row.novel_psnr:.3f} | Gaussians={int(row.num_final_gaussians):,} | "
                    f"tree={row.tree_type} | leaves={int(row.tree_max_leaves)} | "
                    f"rgb={int(row.rgb_edge_canny_low)}-{int(row.rgb_edge_canny_high)} | "
                    f"cov={row.coverage_alpha_threshold:.2f} | op={row.initial_opacity:.2f} | "
                    f"dominated_by={row.dominating_folder_name} | "
                    f"dominating_psnr={row.dominating_novel_psnr:.3f} | "
                    f"dominating_gaussians={int(row.dominating_num_final_gaussians):,}\n"
                )

    print(f"Saved: {output_file}")


def find_good_setups(df: pd.DataFrame) -> pd.DataFrame:
    """Find Pareto-frontier runs that are not dominated by lower-gaussian higher-PSNR runs."""
    working = df.copy().sort_values(["num_final_gaussians", "novel_psnr"], ascending=[True, False]).reset_index(drop=True)

    best_psnr_so_far = -np.inf
    good_rows = []

    for gaussian_count, group in working.groupby("num_final_gaussians", sort=True):
        group_best_psnr = group[SCATTER_Y_METRIC].max()
        if group_best_psnr > best_psnr_so_far:
            good_candidates = group[group[SCATTER_Y_METRIC] == group_best_psnr]
            for _, row in good_candidates.iterrows():
                good_rows.append(row)
            best_psnr_so_far = float(group_best_psnr)

    good_df = pd.DataFrame(good_rows)
    if not good_df.empty:
        good_df = good_df.sort_values(["num_final_gaussians", SCATTER_Y_METRIC], ascending=[True, False]).reset_index(drop=True)
    return good_df


def save_good_setup_report(df: pd.DataFrame, output_file: Path):
    """Write a text file listing all good Pareto-frontier runs."""
    good_df = find_good_setups(df)

    with open(output_file, "w") as f:
        f.write("Good setups report\n")
        f.write("A run is marked good when it is on the Pareto frontier: no run with fewer gaussians has higher PSNR.\n\n")
        f.write(f"Total runs: {len(df)}\n")
        f.write(f"Good runs: {len(good_df)}\n\n")

        if good_df.empty:
            f.write("No Pareto-frontier runs found.\n")
        else:
            for row in good_df.itertuples():
                f.write(
                    f"GOOD | PSNR={row.novel_psnr:.3f} | Gaussians={int(row.num_final_gaussians):,} | "
                    f"tree={row.tree_type} | leaves={int(row.tree_max_leaves)} | "
                    f"rgb={int(row.rgb_edge_canny_low)}-{int(row.rgb_edge_canny_high)} | "
                    f"cov={row.coverage_alpha_threshold:.2f} | op={row.initial_opacity:.2f}\n"
                )

    print(f"Saved: {output_file}")


def plot_good_runs_frontier(df: pd.DataFrame, output_file: Path):
    """Plot all runs in gray and highlight the good Pareto-frontier runs in green."""
    good_df = find_good_setups(df)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(
        df["num_final_gaussians"],
        df[SCATTER_Y_METRIC],
        s=35,
        alpha=0.22,
        color="lightgray",
        edgecolors="none",
        label="All runs",
    )

    ax.scatter(
        good_df["num_final_gaussians"],
        good_df[SCATTER_Y_METRIC],
        s=120,
        alpha=0.95,
        color="seagreen",
        edgecolors="black",
        linewidths=0.6,
        label="Good runs (Pareto frontier)",
        zorder=5,
    )

    for row in good_df.itertuples():
        ax.annotate(
            _param_signature(row._asdict()),
            (row.num_final_gaussians, row.novel_psnr),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.75},
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Final Gaussians")
    ax.set_ylabel(SCATTER_Y_LABEL)
    ax.set_title("Good runs on the PSNR vs Gaussians frontier", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def plot_good_bad_param_summary(df: pd.DataFrame, param: str, output_file: Path):
    """Plot good-vs-bad distribution per parameter value."""
    good_df = find_good_setups(df)
    bad_df = find_bad_setups(df)

    # Build category labels and counts.
    all_values = pd.Index(df[param]).drop_duplicates().tolist()
    labels = [str(v) for v in all_values]

    good_counts = good_df[param].astype(str).value_counts()
    bad_counts = bad_df[param].astype(str).value_counts()

    good_vals = np.array([int(good_counts.get(label, 0)) for label in labels], dtype=float)
    bad_vals = np.array([int(bad_counts.get(label, 0)) for label in labels], dtype=float)
    total = good_vals + bad_vals
    good_ratio = np.divide(good_vals, total, out=np.zeros_like(good_vals), where=total > 0)

    x = np.arange(len(labels))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left: raw counts.
    ax1.bar(x - width / 2, good_vals, width=width, color="seagreen", alpha=0.85, label="Good")
    ax1.bar(x + width / 2, bad_vals, width=width, color="crimson", alpha=0.85, label="Bad")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.set_xlabel(param)
    ax1.set_ylabel("Run count")
    ax1.set_title(f"Good vs Bad counts by {param}")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="best")

    # Right: good ratio.
    ax2.bar(x, good_ratio, color="steelblue", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_xlabel(param)
    ax2.set_ylabel("Good ratio")
    ax2.set_ylim(0, 1)
    ax2.set_title(f"Good-run ratio by {param}")
    ax2.grid(axis="y", alpha=0.25)

    for i, ratio in enumerate(good_ratio):
        ax2.text(i, ratio, f"{ratio:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def _prepare_parallel_coords(df: pd.DataFrame, columns: List[str]):
    """Prepare normalized values and axis labels for a parallel coordinates plot."""
    prepared = []
    axis_specs = []

    for column in columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            values = series.astype(float)
            if column in {"num_final_gaussians", "tree_max_leaves"}:
                values = np.log10(values.clip(lower=1.0))
            s_min = values.min()
            s_max = values.max()
            if s_max - s_min < 1e-12:
                norm = np.full(len(values), 0.5)
            else:
                norm = (values - s_min) / (s_max - s_min)
            prepared.append(norm)

            if column in {"num_final_gaussians", "tree_max_leaves"}:
                display_values = series.astype(int)
            else:
                display_values = series.astype(float)
            axis_specs.append({
                "column": column,
                "kind": "numeric",
                "min": float(series.min()),
                "max": float(series.max()),
                "display_values": display_values,
            })
        else:
            categories = list(pd.Index(series).drop_duplicates())
            mapping = {value: idx for idx, value in enumerate(categories)}
            if len(categories) == 1:
                norm = np.full(len(series), 0.5)
            else:
                norm = series.map(mapping).astype(float) / (len(categories) - 1)
            prepared.append(norm)
            axis_specs.append({
                "column": column,
                "kind": "categorical",
                "categories": categories,
            })

    return np.vstack(prepared).T, axis_specs


def plot_parallel_coordinates(df: pd.DataFrame, output_file: Path, top_n: Optional[int] = None):
    """Plot a parallel coordinates view for scanning parameter combinations."""
    plot_df = df.copy().sort_values("novel_psnr", ascending=False)
    title_suffix = "All runs"

    if top_n is not None and len(plot_df) > top_n:
        plot_df = plot_df.head(top_n)
        title_suffix = f"Top {top_n} runs by novel PSNR"

    plot_df = add_derived_columns(plot_df)
    values, axis_specs = _prepare_parallel_coords(plot_df, PARALLEL_COORD_COLUMNS)
    x_positions = np.arange(values.shape[1])

    fig, ax = plt.subplots(figsize=(16, 8))
    colors = plt.cm.viridis(_min_max_normalize(plot_df["novel_psnr"]).to_numpy())

    # Draw lines from best to worst PSNR so prominent lines sit on top.
    draw_order = np.argsort(plot_df["novel_psnr"].to_numpy())
    for idx in draw_order:
        ax.plot(x_positions, values[idx], color=colors[idx], alpha=0.18, linewidth=1.0)

    # Highlight the best and worst global runs to help scanning.
    best_idx = plot_df["novel_psnr"].idxmax()
    worst_idx = plot_df["novel_psnr"].idxmin()
    for highlight_idx, color, label, marker in [
        (best_idx, "red", "Best run", "*"),
        (worst_idx, "royalblue", "Worst run", "X"),
    ]:
        row_pos = plot_df.index.get_loc(highlight_idx)
        ax.plot(x_positions, values[row_pos], color=color, linewidth=3.0, alpha=0.95, label=label)
        ax.scatter(x_positions, values[row_pos], color=color, s=38, marker=marker, zorder=6)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(PARALLEL_COORD_COLUMNS, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(f"Parallel Coordinates: parameter scan ({title_suffix})", fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # Draw each vertical axis and annotate the important labels next to it.
    for x, spec in zip(x_positions, axis_specs):
        ax.axvline(x, color="lightgray", linewidth=1.0, alpha=0.75)
        ax.text(x, 1.06, spec["column"], ha="center", va="bottom", fontsize=9, fontweight="bold")
        if spec["kind"] == "numeric":
            min_label = f"{spec['min']:.2f}"
            max_label = f"{spec['max']:.2f}"
            if spec["column"] in {"num_final_gaussians", "tree_max_leaves"}:
                min_label = f"{int(spec['min']):,}"
                max_label = f"{int(spec['max']):,}"
            ax.text(x, -0.05, min_label, ha="center", va="top", fontsize=8)
            ax.text(x, 1.01, max_label, ha="center", va="bottom", fontsize=8)
        else:
            categories = spec["categories"]
            if len(categories) <= 5:
                for idx, category in enumerate(categories):
                    y = 0.5 if len(categories) == 1 else idx / (len(categories) - 1)
                    ax.text(x + 0.04, y, str(category), ha="left", va="center", fontsize=8)
            else:
                for idx in [0, len(categories) // 2, len(categories) - 1]:
                    y = 0.5 if len(categories) == 1 else idx / (len(categories) - 1)
                    ax.text(x + 0.04, y, str(categories[idx]), ha="left", va="center", fontsize=8)

    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def plot_parallel_coordinates_good_bad(
    df: pd.DataFrame,
    output_file: Path,
    top_n: Optional[int] = None,
):
    """Plot parallel coordinates with good/bad classification on the first segment.

    A run is marked as good when the line goes up from num_final_gaussians to novel_psnr,
    and bad when it goes down.
    """
    plot_df = df.copy().sort_values("novel_psnr", ascending=False)
    title_suffix = "All runs"

    if top_n is not None and len(plot_df) > top_n:
        plot_df = plot_df.head(top_n)
        title_suffix = f"Top {top_n} runs by novel PSNR"

    plot_df = add_derived_columns(plot_df)
    values, axis_specs = _prepare_parallel_coords(plot_df, PARALLEL_COORD_COLUMNS)
    x_positions = np.arange(values.shape[1])

    good_mask = values[:, 1] >= values[:, 0]
    bad_mask = ~good_mask

    fig, ax = plt.subplots(figsize=(16, 8))

    # Draw bad runs first, then good runs on top.
    for mask, color, label, alpha in [
        (bad_mask, "crimson", "Bad: psnr drops after gaussian count", 0.28),
        (good_mask, "seagreen", "Good: psnr rises after gaussian count", 0.28),
    ]:
        for idx in np.where(mask)[0]:
            ax.plot(x_positions, values[idx], color=color, alpha=alpha, linewidth=1.0)

    # Highlight global best/worst within the shown subset.
    best_idx = plot_df["novel_psnr"].idxmax()
    worst_idx = plot_df["novel_psnr"].idxmin()
    for highlight_idx, color, label, marker in [
        (best_idx, "green", "Best run", "*"),
        (worst_idx, "red", "Worst run", "X"),
    ]:
        row_pos = plot_df.index.get_loc(highlight_idx)
        ax.plot(x_positions, values[row_pos], color=color, linewidth=3.0, alpha=0.95, label=label)
        ax.scatter(x_positions, values[row_pos], color=color, s=44, marker=marker, zorder=6)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(PARALLEL_COORD_COLUMNS, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(f"Parallel Coordinates: good vs bad ({title_suffix})", fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    for x, spec in zip(x_positions, axis_specs):
        ax.axvline(x, color="lightgray", linewidth=1.0, alpha=0.75)
        ax.text(x, 1.06, spec["column"], ha="center", va="bottom", fontsize=9, fontweight="bold")
        if spec["kind"] == "numeric":
            min_label = f"{spec['min']:.2f}"
            max_label = f"{spec['max']:.2f}"
            if spec["column"] in {"num_final_gaussians", "tree_max_leaves"}:
                min_label = f"{int(spec['min']):,}"
                max_label = f"{int(spec['max']):,}"
            ax.text(x, -0.05, min_label, ha="center", va="top", fontsize=8)
            ax.text(x, 1.01, max_label, ha="center", va="bottom", fontsize=8)
        else:
            categories = spec["categories"]
            if len(categories) <= 5:
                for idx, category in enumerate(categories):
                    y = 0.5 if len(categories) == 1 else idx / (len(categories) - 1)
                    ax.text(x + 0.04, y, str(category), ha="left", va="center", fontsize=8)
            else:
                for idx in [0, len(categories) // 2, len(categories) - 1]:
                    y = 0.5 if len(categories) == 1 else idx / (len(categories) - 1)
                    ax.text(x + 0.04, y, str(categories[idx]), ha="left", va="center", fontsize=8)

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color="seagreen", lw=3, label="Good (upward first step)"),
        Line2D([0], [0], color="crimson", lw=3, label="Bad (downward first step)"),
        Line2D([0], [0], color="green", lw=3, label="Best run"),
        Line2D([0], [0], color="red", lw=3, label="Worst run"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def build_fixed_gaussian_ranges(max_gaussians: float, bin_size: int = PARALLEL_COORD_BIN_SIZE) -> List[int]:
    """Build Gaussian-count ranges with finer low-end steps and larger high-end jumps."""
    edges = [0, 50_000, 100_000, 150_000, 200_000, 300_000, 500_000, 900_000]

    max_value = int(np.ceil(max_gaussians / 100_000) * 100_000)
    while edges[-1] < max_value:
        if edges[-1] < 200_000:
            next_edge = edges[-1] + 50_000
        elif edges[-1] < 300_000:
            next_edge = 300_000
        elif edges[-1] < 500_000:
            next_edge = 500_000
        elif edges[-1] < 900_000:
            next_edge = 900_000
        else:
            next_edge = edges[-1] + 400_000

        if next_edge <= edges[-1]:
            next_edge = edges[-1] + 100_000
        edges.append(next_edge)

    return edges


def plot_parallel_coordinates_by_gaussian_range(df: pd.DataFrame, output_dir: Path):
    """Save one parallel-coordinates plot per Gaussian-count range."""
    output_dir.mkdir(parents=True, exist_ok=True)
    edges = build_fixed_gaussian_ranges(float(df["num_final_gaussians"].max()))
    df = df.copy()
    df["gaussian_range"] = pd.cut(
        df["num_final_gaussians"],
        bins=edges,
        right=False,
        include_lowest=True,
    )

    for bin_interval, group in df.groupby("gaussian_range", observed=True):
        if group.empty:
            continue

        safe_left = int(bin_interval.left)
        safe_right = int(bin_interval.right)
        range_label = f"{safe_left // 1000}k-{safe_right // 1000}k"
        file_name = f"14_parallel_coordinates_{range_label}.png"
        output_file = output_dir / file_name

        # Keep the plot readable if a range contains many runs.
        top_n = PARALLEL_COORD_TOP_N if len(group) > PARALLEL_COORD_TOP_N else None
        plot_parallel_coordinates(
            group,
            output_file,
            top_n=top_n,
        )


def plot_parallel_coordinates_good_bad_by_gaussian_range(df: pd.DataFrame, output_dir: Path):
    """Save one good/bad parallel-coordinates plot per Gaussian-count range."""
    output_dir.mkdir(parents=True, exist_ok=True)
    edges = build_fixed_gaussian_ranges(float(df["num_final_gaussians"].max()))
    df = df.copy()
    df["gaussian_range"] = pd.cut(
        df["num_final_gaussians"],
        bins=edges,
        right=False,
        include_lowest=True,
    )

    for bin_interval, group in df.groupby("gaussian_range", observed=True):
        if group.empty:
            continue

        safe_left = int(bin_interval.left)
        safe_right = int(bin_interval.right)
        range_label = f"{safe_left // 1000}k-{safe_right // 1000}k"
        file_name = f"15_parallel_coordinates_goodbad_{range_label}.png"
        output_file = output_dir / file_name

        top_n = PARALLEL_COORD_TOP_N if len(group) > PARALLEL_COORD_TOP_N else None
        plot_parallel_coordinates_good_bad(
            group,
            output_file,
            top_n=top_n,
        )


def build_gaussian_bin_edges(max_gaussians: float) -> List[int]:
    """Build fixed Gaussian bin edges with finer low-end ranges, then doubling."""
    # Finer early bins, then the requested coarse progression.
    # 0-25k, 25-50k, 50-75k, 75-100k, 100-150k, 150-200k, 200-400k, 400-800k, ...
    edges = [0, 25_000, 50_000, 75_000, 100_000, 150_000, 200_000, 400_000, 800_000]
    while edges[-1] < max_gaussians:
        edges.append(edges[-1] * 2)
    return edges


def compute_best_configs_by_gaussian_range(df: pd.DataFrame) -> pd.DataFrame:
    """Pick the best parameter set per fixed Gaussian-count range using highest novel PSNR."""
    df = df.copy()

    edges = build_gaussian_bin_edges(float(df["num_final_gaussians"].max()))
    df["gaussian_bin"] = pd.cut(
        df["num_final_gaussians"],
        bins=edges,
        right=False,
        include_lowest=True,
    )

    best_rows = []
    grouped = df.groupby("gaussian_bin", observed=True)
    for bin_interval, group in grouped:
        if group.empty:
            continue
        # Primary criterion: highest novel PSNR in this Gaussian range.
        # Tie-breakers prefer lower LPIPS, higher SSIM, then fewer Gaussians.
        group_sorted = group.sort_values(
            by=[BEST_RANGE_METRIC, "novel_ssim", "novel_lpips", "num_final_gaussians"],
            ascending=[False, False, True, True],
        )
        best_idx = group_sorted.index[0]
        best = df.loc[best_idx].copy()
        best["gaussian_bin_label"] = f"[{int(bin_interval.left):,}, {int(bin_interval.right):,})"
        best["range_max_psnr"] = group[BEST_RANGE_METRIC].max()
        best_rows.append(best)

    best_df = pd.DataFrame(best_rows).sort_values("num_final_gaussians").reset_index(drop=True)
    best_df["param_signature"] = best_df.apply(_param_signature, axis=1)
    return best_df


def compute_worst_configs_by_gaussian_range(df: pd.DataFrame) -> pd.DataFrame:
    """Pick the worst parameter set per fixed Gaussian-count range using lowest novel PSNR."""
    df = df.copy()

    edges = build_gaussian_bin_edges(float(df["num_final_gaussians"].max()))
    df["gaussian_bin"] = pd.cut(
        df["num_final_gaussians"],
        bins=edges,
        right=False,
        include_lowest=True,
    )

    worst_rows = []
    grouped = df.groupby("gaussian_bin", observed=True)
    for bin_interval, group in grouped:
        if group.empty:
            continue
        # Primary criterion: lowest novel PSNR in this Gaussian range.
        # Tie-breakers prefer lower SSIM, higher LPIPS, then more Gaussians.
        group_sorted = group.sort_values(
            by=[BEST_RANGE_METRIC, "novel_ssim", "novel_lpips", "num_final_gaussians"],
            ascending=[True, True, False, False],
        )
        worst_idx = group_sorted.index[0]
        worst = df.loc[worst_idx].copy()
        worst["gaussian_bin_label"] = f"[{int(bin_interval.left):,}, {int(bin_interval.right):,})"
        worst["range_min_psnr"] = group[BEST_RANGE_METRIC].min()
        worst_rows.append(worst)

    worst_df = pd.DataFrame(worst_rows).sort_values("num_final_gaussians").reset_index(drop=True)
    worst_df["param_signature"] = worst_df.apply(_param_signature, axis=1)
    return worst_df


def validate_configuration_coverage(df: pd.DataFrame):
    """Print whether all grid combinations are present."""
    base_cols = [
        "tree_type",
        "tree_max_leaves",
        "coverage_alpha_threshold",
        "initial_opacity",
    ]
    rgb_pair_count = df[["rgb_edge_canny_low", "rgb_edge_canny_high"]].drop_duplicates().shape[0]
    expected = int(np.prod([df[c].nunique() for c in base_cols]) * rgb_pair_count)

    observed_cols = base_cols + ["rgb_edge_canny_low", "rgb_edge_canny_high"]
    observed = df[observed_cols].drop_duplicates().shape[0]
    print("\n" + "-" * 80)
    print("CONFIGURATION COVERAGE")
    print("-" * 80)
    print(f"Expected combinations from unique parameter values: {expected}")
    print(f"Observed unique combinations in run_info files: {observed}")
    if observed == expected:
        print("Coverage check: OK (all combinations present).")
    else:
        print("Coverage check: WARNING (missing combinations detected).")


def save_best_config_tables(df: pd.DataFrame, best_df: pd.DataFrame, worst_df: pd.DataFrame):
    """Save ranking tables for further inspection."""
    # Full ranking by novel PSNR (higher is better).
    full_cols = [
        "folder_name",
        "tree_type",
        "rgb_edge_canny_low",
        "rgb_edge_canny_high",
        "tree_max_leaves",
        "coverage_alpha_threshold",
        "initial_opacity",
        "num_final_gaussians",
        "novel_psnr",
        "novel_ssim",
        "novel_lpips",
    ]
    ranked_df = df.sort_values(
        by=["novel_psnr", "novel_ssim", "novel_lpips", "num_final_gaussians"],
        ascending=[False, False, True, True],
    )[full_cols]
    ranked_df.to_csv(OUTPUT_DIR / "best_configs_global_ranking.csv", index=False)

    # Best per gaussian range
    bin_cols = [
        "gaussian_bin_label",
        "folder_name",
        "param_signature",
        "tree_type",
        "rgb_edge_canny_low",
        "rgb_edge_canny_high",
        "tree_max_leaves",
        "coverage_alpha_threshold",
        "initial_opacity",
        "num_final_gaussians",
        "novel_psnr",
        "novel_ssim",
        "novel_lpips",
    ]
    best_df[bin_cols].to_csv(OUTPUT_DIR / "best_configs_by_gaussian_range.csv", index=False)
    plot_parallel_coordinates_good_bad(df, OUTPUT_DIR / "16_parallel_coordinates_all_goodbad.png")
    worst_df[bin_cols].to_csv(OUTPUT_DIR / "worst_configs_by_gaussian_range.csv", index=False)


    plot_parallel_coordinates_good_bad_by_gaussian_range(df, OUTPUT_DIR)
def plot_best_by_gaussian_range(
    df: pd.DataFrame,
    best_df: pd.DataFrame,
    worst_df: pd.DataFrame,
    output_file: Path,
):
    """Visualize best and worst configurations per Gaussian-count range."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # Left: all runs scatter + best-per-range highlight
    ax1.scatter(
        df["num_final_gaussians"],
        df["novel_psnr"],
        color="gray",
        alpha=0.45,
        s=35,
        edgecolors="none",
    )
    ax1.scatter(
        best_df["num_final_gaussians"],
        best_df["novel_psnr"],
        marker="*",
        s=260,
        c="red",
        edgecolors="black",
        linewidths=0.8,
        label="Best per range (max novel PSNR)",
        zorder=5,
    )
    ax1.scatter(
        worst_df["num_final_gaussians"],
        worst_df["novel_psnr"],
        marker="X",
        s=170,
        c="royalblue",
        edgecolors="black",
        linewidths=0.8,
        label="Worst per range (min novel PSNR)",
        zorder=5,
    )
    for _, row in best_df.iterrows():
        ax1.annotate(
            f"{row['tree_type']}, L={int(row['tree_max_leaves'])}\n"
            f"RGB {int(row['rgb_edge_canny_low'])}-{int(row['rgb_edge_canny_high'])}, "
            f"C={row['coverage_alpha_threshold']:.1f}, O={row['initial_opacity']:.1f}",
            (row["num_final_gaussians"], row["novel_psnr"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8},
        )

    # Use logarithmic x-scale for Gaussian counts.
    ax1.set_xscale("log")

    # Draw vertical lines at bin boundaries so ranges are visually explicit.
    max_gaussians = float(df["num_final_gaussians"].max())
    for edge in build_gaussian_bin_edges(max_gaussians):
        if edge <= 0:
            continue
        if edge >= max_gaussians:
            continue
        ax1.axvline(edge, color="black", linestyle="--", linewidth=0.8, alpha=0.35)

    ax1.set_xlabel("Number of Final Gaussians")
    ax1.set_ylabel("Novel PSNR (dB)")
    ax1.set_title("Novel PSNR vs #Gaussians\n(Highlighted: max-PSNR config per Gaussian range)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best")

    # Right: best and worst PSNR by range
    x = np.arange(len(best_df))
    width = 0.38
    ax2.bar(x - width / 2, best_df["novel_psnr"], width=width, color="teal", alpha=0.75, label="Best")
    ax2.bar(x + width / 2, worst_df["novel_psnr"], width=width, color="royalblue", alpha=0.75, label="Worst")
    ax2.set_xticks(x)
    ax2.set_xticklabels(best_df["gaussian_bin_label"], rotation=30, ha="right")
    ax2.set_xlabel("Gaussian Count Range")
    ax2.set_ylabel("Novel PSNR (dB)")
    ax2.set_title("Best vs Worst Config Per Gaussian Range")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="best")

    for i, row in enumerate(best_df.itertuples()):
        ax2.text(
            i - width / 2,
            row.novel_psnr,
            f"{row.novel_psnr:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for i, row in enumerate(worst_df.itertuples()):
        ax2.text(
            i + width / 2,
            row.novel_psnr,
            f"{row.novel_psnr:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def plot_parameter_effect(df: pd.DataFrame, param: str, metric: str, output_file: Path):
    """Plot how a single parameter affects a single metric, including num_gaussians."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Group by parameter and compute mean metric and gaussians
    grouped = df.groupby(param).agg({
        metric: ['mean', 'std', 'count'],
        'num_final_gaussians': 'mean'
    }).reset_index()
    grouped.columns = [param, 'mean', 'std', 'count', 'avg_gaussians']
    
    x_pos = np.arange(len(grouped))
    bars = ax.bar(x_pos, grouped['mean'], yerr=grouped['std'], capsize=5, alpha=0.7, color='steelblue')
    ax.set_xlabel(param, fontsize=12)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=12)
    ax.set_title(f"Effect of {param} on {METRIC_LABELS[metric]}", fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(v) for v in grouped[param]], rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add count and gaussians labels
    for i, (count, gaussians) in enumerate(zip(grouped['count'], grouped['avg_gaussians'])):
        label_text = f"n={count}\nGaussians: {int(gaussians):,}"
        ax.text(i, grouped['mean'].iloc[i], label_text, ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_two_param_effect(df: pd.DataFrame, param1: str, param2: str, metric: str, output_file: Path):
    """Plot how two parameters together affect a metric (heatmap style)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Metric heatmap
    pivot_metric = df.pivot_table(values=metric, index=param1, columns=param2, aggfunc='mean')
    sns.heatmap(pivot_metric, annot=True, fmt='.3f', 
                cmap='RdYlGn' if metric in HIGHER_BETTER else 'RdYlGn_r',
                cbar_kws={'label': METRIC_LABELS[metric]}, ax=ax1)
    ax1.set_title(f"{METRIC_LABELS[metric]}", fontsize=12, fontweight='bold')
    
    # Gaussians heatmap
    pivot_gaussians = df.pivot_table(values='num_final_gaussians', index=param1, columns=param2, aggfunc='mean')
    sns.heatmap(pivot_gaussians, annot=True, fmt='.0f', cmap='viridis',
                cbar_kws={'label': 'Num Gaussians'}, ax=ax2)
    ax2.set_title("Avg # Final Gaussians", fontsize=12, fontweight='bold')
    
    fig.suptitle(f"Effect of {param1} and {param2}", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_rgb_edge_effect(df: pd.DataFrame, metric: str, output_file: Path):
    """Plot effect of RGB edge parameters as a pair."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create label for RGB edge pair
    df_copy = df.copy()
    df_copy['rgb_edge'] = df_copy.apply(
        lambda x: f"{int(x['rgb_edge_canny_low'])}-{int(x['rgb_edge_canny_high'])}", 
        axis=1
    )
    
    grouped = df_copy.groupby('rgb_edge').agg({
        metric: ['mean', 'std', 'count'],
        'num_final_gaussians': 'mean'
    }).reset_index()
    grouped.columns = ['rgb_edge', 'mean', 'std', 'count', 'avg_gaussians']
    
    x_pos = np.arange(len(grouped))
    ax.bar(x_pos, grouped['mean'], yerr=grouped['std'], capsize=5, alpha=0.7, color='coral')
    ax.set_xlabel("RGB Edge Canny [Low-High]", fontsize=12)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=12)
    ax.set_title(f"Effect of RGB Edge Detection on {METRIC_LABELS[metric]}", fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(grouped['rgb_edge'], rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    for i, (count, gaussians) in enumerate(zip(grouped['count'], grouped['avg_gaussians'])):
        label_text = f"n={count}\nGaussians: {int(gaussians):,}"
        ax.text(i, grouped['mean'].iloc[i], label_text, ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_tree_type_comparison(df: pd.DataFrame, metric: str, output_file: Path):
    """Compare metrics between tree types with line plot and gaussians."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    for tree_type in sorted(df['tree_type'].unique()):
        subset = df[df['tree_type'] == tree_type].sort_values('tree_max_leaves')
        grouped = subset.groupby('tree_max_leaves').agg({
            metric: ['mean', 'std'],
            'num_final_gaussians': 'mean'
        }).reset_index()
        grouped.columns = ['tree_max_leaves', 'metric_mean', 'metric_std', 'avg_gaussians']
        
        # Metric plot
        ax1.errorbar(grouped['tree_max_leaves'], grouped['metric_mean'], 
                     yerr=grouped['metric_std'], marker='o', label=tree_type, 
                     capsize=5, linewidth=2, markersize=8)
        
        # Gaussians plot
        ax2.plot(grouped['tree_max_leaves'], grouped['avg_gaussians'], 
                 marker='s', label=tree_type, linewidth=2, markersize=8)
    
    ax1.set_xlabel("Tree Max Leaves", fontsize=12)
    ax1.set_ylabel(METRIC_LABELS[metric], fontsize=12)
    ax1.set_title(f"Metric: {METRIC_LABELS[metric]}", fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel("Tree Max Leaves", fontsize=12)
    ax2.set_ylabel("Avg # Final Gaussians", fontsize=12)
    ax2.set_title("Gaussian Count", fontsize=12, fontweight='bold')
    ax2.set_xscale('log')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(f"Tree Type Comparison: {METRIC_LABELS[metric]}", 
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_multi_param_heatmap(df: pd.DataFrame, param1: str, param2: str, metric: str, output_file: Path):
    """Create heatmap for two parameters with both metric and gaussians."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Pivot for metric
    pivot_metric = df.pivot_table(values=metric, index=param1, columns=param2, aggfunc='mean')
    sns.heatmap(pivot_metric, annot=True, fmt='.3f', 
                cmap='RdYlGn' if metric in HIGHER_BETTER else 'RdYlGn_r',
                cbar_kws={'label': METRIC_LABELS[metric]}, ax=ax1)
    ax1.set_title(f"{METRIC_LABELS[metric]}", fontsize=12, fontweight='bold')
    
    # Pivot for gaussians
    pivot_gaussians = df.pivot_table(values='num_final_gaussians', index=param1, columns=param2, aggfunc='mean')
    sns.heatmap(pivot_gaussians, annot=True, fmt='.0f', cmap='viridis',
                cbar_kws={'label': 'Num Gaussians'}, ax=ax2)
    ax2.set_title("Avg # Final Gaussians", fontsize=12, fontweight='bold')
    
    fig.suptitle(f"{param1} × {param2}: {METRIC_LABELS[metric]}", 
                 fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def print_summary_statistics(df: pd.DataFrame):
    """Print summary statistics."""
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"\nTotal runs: {len(df)}")
    print(f"\nTree types: {df['tree_type'].unique().tolist()}")
    print(f"\nRGB edge configurations:")
    print(df[['rgb_edge_canny_low', 'rgb_edge_canny_high']].drop_duplicates().to_string(index=False))
    print(f"\nTree max leaves values: {sorted(df['tree_max_leaves'].unique())}")
    print(f"Coverage alpha threshold values: {sorted(df['coverage_alpha_threshold'].unique())}")
    print(f"Initial opacity values: {sorted(df['initial_opacity'].unique())}")
    
    print("\n" + "-"*80)
    print("METRIC STATISTICS")
    print("-"*80)
    for metric in METRICS:
        mean_val = df[metric].mean()
        std_val = df[metric].std()
        min_val = df[metric].min()
        max_val = df[metric].max()
        print(f"{metric:20s}: mean={mean_val:.4f}, std={std_val:.4f}, "
              f"min={min_val:.4f}, max={max_val:.4f}")


def main():
    """Main execution."""
    print("Loading results...")
    data = load_all_results()
    
    if not data:
        print("No data found!")
        return
    
    df = create_dataframe(data)
    df = add_derived_columns(df)
    print(f"Loaded {len(df)} runs\n")
    validate_configuration_coverage(df)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Generating outputs...\n")
    
    # Find good and bad setups for reports
    good_df = find_good_setups(df)
    bad_df = find_bad_setups(df)
    
    # 1. Good-run scatter plots by parameter
    print("1. Good-run scatter plots:")
    for param in SCATTER_COLOR_PARAMS:
        safe_name = param.replace("_pair", "")
        plot_param_scatter_psnr(
            good_df,
            param,
            OUTPUT_DIR / f"20_scatter_good_runs_by_{safe_name}.png",
        )
    
    # 2. Text reports
    print("\n2. Text reports:")
    save_good_setup_report(df, OUTPUT_DIR / "01_good_setups_report.txt")
    save_bad_setup_report(df, OUTPUT_DIR / "02_bad_setups_report.txt")
    
    print(f"\n✓ All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
