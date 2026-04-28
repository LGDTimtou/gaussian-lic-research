#!/usr/bin/env python3
"""Compare default runs to tree_benchmark_no_opt_snapshots runs by Gaussian-count range."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_ROOT = Path.home() / "Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten"
DEFAULT_ROOT = RESULTS_ROOT / "default"
TREE_ROOT = RESULTS_ROOT / "tree_benchmark_no_opt_snapshots"
OUTPUT_DIR = Path(__file__).resolve().parent / "compare_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_gaussian_bin_edges(max_gaussians: float) -> List[int]:
    """Build fixed Gaussian bin edges with finer low-end ranges, then doubling."""
    edges = [0, 25_000, 50_000, 75_000, 100_000, 150_000, 200_000, 400_000, 800_000]
    while edges[-1] < max_gaussians:
        edges.append(edges[-1] * 2)
    return edges


def format_params(record: Dict) -> str:
    if record.get("tree_type"):
        return (
            f"tree={record['tree_type']}, leaves={record.get('tree_max_leaves','?')}, "
            f"rgb={record.get('rgb_edge_canny_low','?')}-{record.get('rgb_edge_canny_high','?')}, "
            f"cov={record.get('coverage_alpha_threshold','?')}, "
            f"op={record.get('initial_opacity','?')}"
        )
    return f"default run"


def load_runs(root: Path, source_name: str) -> pd.DataFrame:
    records = []
    for p in sorted(root.glob("*/run_info.json")):
        try:
            with open(p, "r") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"Warning: could not read {p}: {exc}")
            continue

        final_stats = data.get("final_stats", {})
        gaussians = final_stats.get("num_final_gaussians")
        psnr = final_stats.get("novel_psnr")
        if gaussians is None or psnr is None:
            continue

        record = {
            "source": source_name,
            "folder_name": p.parent.name,
            "folder_path": str(p.parent),
            "gaussians": int(gaussians),
            "novel_psnr": float(psnr),
            "run_info_path": str(p),
            "params": format_params({}),
        }

        if source_name == "tree_benchmark_no_opt_snapshots":
            params = data.get("parameters", {})
            folder_name = data.get("paths", {}).get("run_folder_name", p.parent.name)
            record["folder_name"] = folder_name
            record["folder_path"] = str(p.parent)
            tree_type = "quadtree" if "tree-quadtree" in folder_name else (
                "kdtree" if "tree-kdtree" in folder_name else "unknown"
            )
            record.update(
                {
                    "tree_type": tree_type,
                    "tree_max_leaves": params.get("tree_max_leaves"),
                    "rgb_edge_canny_low": params.get("rgb_edge_canny_low"),
                    "rgb_edge_canny_high": params.get("rgb_edge_canny_high"),
                    "coverage_alpha_threshold": params.get("coverage_alpha_threshold"),
                    "initial_opacity": params.get("initial_opacity"),
                }
            )
            record["params"] = format_params(record)

        records.append(record)

    if not records:
        return pd.DataFrame(columns=["source", "folder_name", "gaussians", "novel_psnr", "run_info_path", "params"])

    return pd.DataFrame(records)


def find_best_tree_within_range(
    df_default: pd.DataFrame,
    df_tree: pd.DataFrame,
    alpha: float = 0.10,
) -> pd.DataFrame:
    results = []
    for default_row in df_default.sort_values("gaussians").itertuples(index=False):
        low = int(np.floor(default_row.gaussians * (1 - alpha)))
        high = int(np.ceil(default_row.gaussians * (1 + alpha)))
        candidates = df_tree[(df_tree["gaussians"] >= low) & (df_tree["gaussians"] <= high)]

        if candidates.empty:
            results.append(
                {
                    "default_folder": default_row.folder_name,
                    "default_gaussians": default_row.gaussians,
                    "default_psnr": default_row.novel_psnr,
                    "search_low": low,
                    "search_high": high,
                    "tree_folder": None,
                    "tree_gaussians": None,
                    "tree_psnr": None,
                    "tree_params": None,
                    "psnr_delta": None,
                    "gaussians_delta_pct": None,
                }
            )
            continue

        best = candidates.sort_values("novel_psnr", ascending=False).iloc[0]
        delta_psnr = float(best["novel_psnr"] - default_row.novel_psnr)
        delta_gaussians_pct = float((best["gaussians"] - default_row.gaussians) / default_row.gaussians * 100)

        results.append(
            {
                "default_folder": default_row.folder_name,
                "default_folder_path": default_row.folder_path,
                "default_gaussians": default_row.gaussians,
                "default_psnr": default_row.novel_psnr,
                "search_low": low,
                "search_high": high,
                "tree_folder": best["folder_name"],
                "tree_folder_path": best["folder_path"],
                "tree_gaussians": best["gaussians"],
                "tree_psnr": best["novel_psnr"],
                "tree_params": best["params"],
                "psnr_delta": delta_psnr,
                "gaussians_delta_pct": delta_gaussians_pct,
            }
        )
    return pd.DataFrame(results)


def format_gaussian_label(default_count: int, tree_count: Optional[int]) -> str:
    def fmt(value: int) -> str:
        return f"{int(np.round(value / 1000))}k"

    if tree_count is None:
        return f"def {fmt(default_count)}\ntr -"
    return f"def {fmt(default_count)}\ntr {fmt(tree_count)}"


def save_comparison_bar_chart(comparison: pd.DataFrame, output_file: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(10, len(comparison) * 0.8), 6))
    idx = np.arange(len(comparison))
    width = 0.35

    default_bars = ax.bar(idx - width / 2, comparison["default_psnr"], width, label="Default")
    tree_bars = ax.bar(idx + width / 2, comparison["tree_psnr"], width, label="Tree benchmark", alpha=0.85)

    labels = [
        format_gaussian_label(row.default_gaussians, row.tree_gaussians)
        for row in comparison.itertuples(index=False)
    ]
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)

    ax.set_xlabel("Gaussians per run")
    ax.set_ylabel("Novel PSNR (dB)")
    ax.set_title("Default vs Tree benchmark: Best PSNR in ±10% Gaussian range")
    ax.legend()
    ax.bar_label(default_bars, fmt="%.2f", padding=3, fontsize=7)
    ax.bar_label(tree_bars, fmt="%.2f", padding=3, fontsize=7)

    # Use Matplotlib's default y-axis ticks and disable dotted gridlines.
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved PSNR bar chart to {output_file}")


def load_frame_snapshots(snapshot_file: Path) -> dict:
    if not snapshot_file.exists():
        return {}
    with open(snapshot_file, "r") as f:
        data = json.load(f)
    frames = {}
    for frame in data.get("frames", []):
        frame_name = frame.get("frame_name")
        if frame_name is None:
            continue
        frames[frame_name] = frame.get("snapshots", []) or []
    return frames


def plot_frame_psnr_comparison(
    default_snapshots: list,
    tree_snapshots: list,
    frame_name: str,
    output_file: Path,
) -> None:
    default_x = [snap.get("optimization_count", idx) for idx, snap in enumerate(default_snapshots)]
    default_y = [snap.get("psnr", np.nan) for snap in default_snapshots]
    tree_x = [snap.get("optimization_count", idx) for idx, snap in enumerate(tree_snapshots)]
    tree_y = [snap.get("psnr", np.nan) for snap in tree_snapshots]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(default_x, default_y, label="Default", marker="o", markersize=3, linewidth=1.4)
    if tree_snapshots:
        ax.plot(tree_x, tree_y, label="Tree benchmark", marker="s", markersize=3, linewidth=1.4)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("PSNR")
    ax.set_title(frame_name)
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close()


def save_frame_plots_for_match(row: pd.Series, output_dir: Path) -> None:
    default_snapshot_file = Path(row.default_folder_path) / "optimization_snapshots" / "metrics.json"
    tree_snapshot_file = Path(row.tree_folder_path) / "optimization_snapshots" / "snapshots.json"

    default_frames = load_frame_snapshots(default_snapshot_file)
    tree_frames = load_frame_snapshots(tree_snapshot_file)

    plot_dir = output_dir / str(row.default_gaussians)
    plot_dir.mkdir(parents=True, exist_ok=True)

    if not default_frames:
        print(f"No default snapshots found for run with {row.default_gaussians} gaussians")
        return

    for frame_name, default_snapshots in default_frames.items():
        tree_snapshots = tree_frames.get(frame_name, [])
        output_file = plot_dir / f"{frame_name}.png"
        plot_frame_psnr_comparison(default_snapshots, tree_snapshots, frame_name, output_file)


def save_comparison_text_report(comparison: pd.DataFrame, output_file: Path) -> None:
    lines = [
        "Default vs Tree benchmark comparison report",
        "===========================================",
        "",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(f"Default run: {row.default_folder}")
        lines.append(f"  Default gaussians: {row.default_gaussians:,}")
        lines.append(f"  Default novel_psnr: {row.default_psnr:.4f}")
        lines.append(f"  Search range: {row.search_low:,} - {row.search_high:,}")
        if row.tree_folder is None:
            lines.append("  Tree benchmark: geen run gevonden binnen ±10% gaussians")
        else:
            lines.append(f"  Tree benchmark run: {row.tree_folder}")
            lines.append(f"    Tree gaussians: {row.tree_gaussians:,}")
            lines.append(f"    Tree novel_psnr: {row.tree_psnr:.4f}")
            lines.append(f"    Delta PSNR: {row.psnr_delta:+.4f}")
            lines.append(f"    Delta gaussians: {row.gaussians_delta_pct:+.1f}%")
            lines.append(f"    Params: {row.tree_params}")
        lines.append("")

    summary = [
        "Summary:",
        f" - Better tree_psnr: {comparison[comparison['psnr_delta'] > 0].shape[0]}",
        f" - Equal tree_psnr: {comparison[comparison['psnr_delta'] == 0].shape[0]}",
        f" - Lower tree_psnr: {comparison[comparison['psnr_delta'] < 0].shape[0]}",
        f" - No match in ±10% range: {comparison[comparison['tree_folder'].isna()].shape[0]}",
    ]
    lines.extend(summary)

    output_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved comparison report to {output_file}")


def main() -> None:
    df_default = load_runs(DEFAULT_ROOT, "default")
    df_tree = load_runs(TREE_ROOT, "tree_benchmark_no_opt_snapshots")

    if df_default.empty:
        print(f"No default runs found in {DEFAULT_ROOT}")
        return
    if df_tree.empty:
        print(f"No tree benchmark runs found in {TREE_ROOT}")
        return

    comparison = find_best_tree_within_range(df_default, df_tree, alpha=0.10)

    print("Default vs tree_benchmark_no_opt_snapshots best-by-10%-gaussian-range comparison")
    print("---")
    for row in comparison.itertuples(index=False):
        print(f"Default run: {row.default_folder}")
        print(f" - Gaussians: {row.default_gaussians:,}, Novel PSNR: {row.default_psnr:.3f}")
        print(f" - Search range: {row.search_low:,} - {row.search_high:,}")
        if row.tree_folder is None:
            print(" - Tree benchmark: geen run gevonden binnen ±10% gaussians")
        else:
            delta_sign = "+" if row.psnr_delta >= 0 else ""
            print(f" - Best tree benchmark: {row.tree_folder}")
            print(f"   - Gaussians: {row.tree_gaussians:,}, Novel PSNR: {row.tree_psnr:.3f}")
            print(f"   - Delta PSNR: {delta_sign}{row.psnr_delta:.3f} | Delta Gaussians: {row.gaussians_delta_pct:+.1f}%")
            print(f"   - Params: {row.tree_params}")
        print()

    chart_file = OUTPUT_DIR / "default_vs_tree_psnr.png"
    report_file = OUTPUT_DIR / "default_vs_tree_report.txt"
    save_comparison_bar_chart(comparison, chart_file)
    save_comparison_text_report(comparison, report_file)

    plots_dir = OUTPUT_DIR / "frame_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for row in comparison.itertuples(index=False):
        if row.tree_folder_path is None:
            continue
        save_frame_plots_for_match(row, plots_dir)

    print("Summary:")
    wins = comparison[comparison["psnr_delta"] > 0].shape[0]
    ties = comparison[comparison["psnr_delta"] == 0].shape[0]
    losses = comparison[comparison["psnr_delta"] < 0].shape[0]
    missing = comparison[comparison["tree_folder"].isna()].shape[0]
    print(f" - Better tree_psnr: {wins}")
    print(f" - Equal tree_psnr: {ties}")
    print(f" - Lower tree_psnr: {losses}")
    print(f" - No match in ±10% range: {missing}")


if __name__ == "__main__":
    main()
