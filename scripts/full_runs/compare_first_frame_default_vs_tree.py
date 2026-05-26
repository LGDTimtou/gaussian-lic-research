#!/usr/bin/env python3
"""Compare first-frame PSNR series between default_runs and tree_runs.

Creates 4 plots per dataset: each plot compares a default run (downsample_rate==1)
and the best tree run with <= gaussians and highest novel_psnr.

Editable constants at top for paths and output location.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple


# ===== EDITABLE CONSTANTS =====
DEFAULT_RUNS_DIR = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/default_runs")
TREE_RUNS_DIR = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/tree_runs")
OUTPUT_DIR = Path(__file__).resolve().parent / "full_runs_plots"
MAX_DEFAULT_PER_DATASET = 4


def load_json(p: Path) -> Optional[dict]:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_tree_runs(tree_root: Path) -> List[dict]:
    runs = []
    for run_info_path in sorted(tree_root.glob("*/run_info.json")):
        data = load_json(run_info_path)
        if not data:
            continue
        params = data.get("parameters", {})
        final = data.get("final_stats", {})
        runs.append({
            "folder": run_info_path.parent,
            "dataset": params.get("dataset_name") or run_info_path.parent.name,
            "gaussians": int(final.get("num_final_gaussians") or 0),
            "novel_psnr": float(final.get("novel_psnr") or 0.0),
            "run_info": data,
        })
    return runs


def collect_default_runs(default_root: Path, dataset_names: List[str]) -> Dict[str, List[dict]]:
    by_dataset: Dict[str, List[dict]] = {d: [] for d in dataset_names}

    for run_dir in sorted(default_root.iterdir()):
        if not run_dir.is_dir():
            continue
        run_info = load_json(run_dir / "run_info.json")
        if not run_info:
            continue
        params = run_info.get("parameters", {})
        if int(params.get("downsample_rate", 0)) != 1:
            continue

        # determine dataset by substring match against known dataset names
        ds = None
        name = run_dir.name
        for candidate in dataset_names:
            if candidate in name:
                ds = candidate
                break
        if ds is None:
            # fallback: take suffix after last underscore
            ds = "_".join(name.split("_")[-2:])

        if ds not in by_dataset:
            by_dataset[ds] = []

        final = run_info.get("final_stats", {})
        by_dataset[ds].append({
            "folder": run_dir,
            "name": run_dir.name,
            "gaussians": int(final.get("num_final_gaussians") or 0),
            "novel_psnr": float(final.get("novel_psnr") or 0.0),
            "run_info": run_info,
        })

    # trim to MAX_DEFAULT_PER_DATASET (keep first found)
    for k in list(by_dataset.keys()):
        by_dataset[k] = sorted(by_dataset[k], key=lambda r: r.get("name"))[:MAX_DEFAULT_PER_DATASET]

    return by_dataset


def extract_first_frame_series_metrics_json(metrics_path: Path) -> List[Tuple[int, float]]:
    data = load_json(metrics_path)
    if not data:
        return []
    frames = data.get("frames", [])
    if not frames:
        return []
    first = frames[0]
    snaps = first.get("snapshots", [])
    series = []
    for idx, s in enumerate(snaps):
        opt = s.get("optimization_count", idx)
        psnr = s.get("psnr")
        if psnr is None:
            continue
        series.append((int(opt), float(psnr)))
    return series


def extract_first_frame_series_snapshots_json(snapshots_path: Path) -> List[Tuple[int, float]]:
    # structure is similar to metrics.json in these runs
    return extract_first_frame_series_metrics_json(snapshots_path)


def find_best_tree_for_default(default_run: dict, tree_runs: List[dict]) -> Optional[dict]:
    candidates = [t for t in tree_runs if t["dataset"] == default_run["dataset"] and t["gaussians"] <= default_run["gaussians"]]
    if not candidates:
        return None
    # choose highest novel_psnr
    best = max(candidates, key=lambda r: r["novel_psnr"])
    return best


def plot_series(default_series: List[Tuple[int, float]], tree_series: Optional[List[Tuple[int, float]]], out_path: Path, title: str):
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)

    if default_series:
        xs, ys = zip(*default_series)
        ax.plot(xs, ys, marker="o", label="Default")
    else:
        ax.text(0.5, 0.5, "No default data", transform=ax.transAxes, ha="center")

    if tree_series:
        xs2, ys2 = zip(*tree_series)
        ax.plot(xs2, ys2, marker="s", label="Tree")

    ax.set_xlabel("Optimization Iteration")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def main():
    tree_runs = collect_tree_runs(TREE_RUNS_DIR)
    dataset_names = sorted({r["dataset"] for r in tree_runs if r.get("dataset")})

    defaults_by_dataset = collect_default_runs(DEFAULT_RUNS_DIR, dataset_names)

    print(f"Found {len(dataset_names)} datasets from tree runs: {dataset_names}")

    for ds in dataset_names:
        defaults = defaults_by_dataset.get(ds, [])
        if not defaults:
            print(f"No default runs found for dataset {ds} (downsample_rate==1)")
            continue

        print(f"Processing dataset {ds}: {len(defaults)} default runs")
        ds_tree_runs = [t for t in tree_runs if t["dataset"] == ds]

        for i, d in enumerate(defaults):
            default_metrics = d["folder"] / "optimization_snapshots" / "metrics.json"
            default_series = extract_first_frame_series_metrics_json(default_metrics)

            best_tree = find_best_tree_for_default({**d, "dataset": ds}, ds_tree_runs)
            tree_series = None
            tree_name = "(none)"
            if best_tree:
                tree_metrics = best_tree["folder"] / "optimization_snapshots" / "snapshots.json"
                tree_series = extract_first_frame_series_snapshots_json(tree_metrics)
                tree_name = best_tree["folder"].name

            out_file = OUTPUT_DIR / ds / f"compare_{d['name']}_vs_{tree_name}.png"
            title = f"{ds} — default {d['name']} ({d['gaussians']} gauss) vs tree {tree_name}"
            plot_series(default_series, tree_series, out_file, title)
            print(f" Saved plot: {out_file}")


if __name__ == "__main__":
    main()
