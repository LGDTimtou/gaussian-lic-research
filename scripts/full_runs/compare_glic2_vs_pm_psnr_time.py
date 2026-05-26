#!/usr/bin/env python3
"""Select Gaussian-LIC2 vs proposed-method runs per dataset and plot PSNR over iteration and time.

The script performs three steps per dataset:
1. Pick the Gaussian-LIC2 run with downsample rate == 1.
2. Pick the proposed-method run with the highest final novel PSNR subject to num_final_gaussians <= the selected Gaussian-LIC2 run.
3. Aggregate per-iteration mean PSNR across frames, then remap that series to a time axis using the proposed-method timing window.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# EDITABLE CONSTANTS
# ============================================================================

RESULTS_ROOT = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten")
GLIC2_ROOT = RESULTS_ROOT / "default_runs"
PM_ROOT = RESULTS_ROOT / "tree_runs"

OUTPUT_ROOT = RESULTS_ROOT / "glic2_vs_pm_psnr_time"
ITERATION_OUTPUT = OUTPUT_ROOT / "iteration"
TIME_OUTPUT = OUTPUT_ROOT / "time"

ITERATION_SERIES_JSON = OUTPUT_ROOT / "iteration_series.json"
TIME_SERIES_JSON = OUTPUT_ROOT / "time_series.json"

PLOT_STYLE = "seaborn-v0_8-darkgrid"
DPI = 160
FIGURE_SIZE = (11, 6)

GLIC2_LABEL = "Gaussian-LIC2"
PM_LABEL = "Proposed Method"

DEFAULT_FOLDER_PATTERN = re.compile(r"^\d{8}_\d{6}_(.+)$")


# ============================================================================
# DATA STRUCTURES
# ============================================================================


@dataclass
class RunRecord:
    source: str
    dataset: str
    folder_name: str
    folder_path: str
    run_info_path: str
    snapshot_path: str
    downsample_rate: Optional[float]
    gaussians: Optional[int]
    final_psnr: Optional[float]
    train_psnr: Optional[float]
    tree_total_time: Optional[float]
    mapping_minus_snapshot_time: Optional[float]
    timing_window_seconds: Optional[float]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def load_json(file_path: Path) -> Optional[Dict]:
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"Warning: failed to load {file_path}: {exc}")
        return None


def save_json(payload: Dict, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def dataset_from_default_folder(folder_name: str) -> str:
    match = DEFAULT_FOLDER_PATTERN.match(folder_name)
    return match.group(1) if match else folder_name


def float_value(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def int_value(value: object) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def first_present(mapping: Dict, keys: Iterable[str]) -> Optional[object]:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def read_run_record(run_info_path: Path, source: str) -> Optional[RunRecord]:
    data = load_json(run_info_path)
    if not data:
        return None

    parameters = data.get("parameters", {})
    final_stats = data.get("final_stats", {})
    timings = data.get("timings_seconds", {})

    folder_name = run_info_path.parent.name
    if source == "glic2":
        dataset = dataset_from_default_folder(folder_name)
        snapshot_path = run_info_path.parent / "optimization_snapshots" / "metrics.json"
        downsample_rate = float_value(first_present(parameters, ("downsample_rate", "downsampling_rate")))
        tree_total_time = None
        mapping_minus_snapshot_time = None
        timing_window_seconds = None
    else:
        dataset = str(parameters.get("dataset_name") or folder_name)
        snapshot_path = run_info_path.parent / "optimization_snapshots" / "snapshots.json"
        tree_total_time = float_value(first_present(timings, ("tree_total", "tree_total_time")))
        total_mapping_time = float_value(first_present(timings, ("total_mapping", "total_mapping_time")))
        snapshot_time = float_value(first_present(timings, ("snapshot", "snapshot_saving")))
        if total_mapping_time is not None and snapshot_time is not None:
            mapping_minus_snapshot_time = total_mapping_time - snapshot_time
        else:
            mapping_minus_snapshot_time = None
        timing_window_seconds = mapping_minus_snapshot_time
        downsample_rate = None

    return RunRecord(
        source=source,
        dataset=dataset,
        folder_name=folder_name,
        folder_path=str(run_info_path.parent),
        run_info_path=str(run_info_path),
        snapshot_path=str(snapshot_path),
        downsample_rate=downsample_rate,
        gaussians=int_value(first_present(final_stats, ("num_final_gaussians", "gaussians"))),
        final_psnr=float_value(first_present(final_stats, ("novel_psnr", "psnr"))),
        train_psnr=float_value(first_present(final_stats, ("train_psnr",))),
        tree_total_time=tree_total_time,
        mapping_minus_snapshot_time=mapping_minus_snapshot_time,
        timing_window_seconds=timing_window_seconds,
    )


def collect_runs(root: Path, source: str) -> List[RunRecord]:
    runs: List[RunRecord] = []
    for run_info_path in sorted(root.glob("*/run_info.json")):
        run = read_run_record(run_info_path, source)
        if run is not None:
            runs.append(run)
    return runs


def select_glic2_runs(runs: List[RunRecord]) -> Dict[str, RunRecord]:
    selected: Dict[str, RunRecord] = {}
    for run in runs:
        if run.downsample_rate is None or abs(run.downsample_rate - 1.0) > 1e-9:
            continue
        if run.final_psnr is None:
            continue
        current = selected.get(run.dataset)
        if current is None:
            selected[run.dataset] = run
            continue
        current_key = (current.final_psnr or float("-inf"), -(current.gaussians or 10**18), current.folder_name)
        candidate_key = (run.final_psnr, -(run.gaussians or 10**18), run.folder_name)
        if candidate_key > current_key:
            selected[run.dataset] = run
    return selected


def select_pm_runs(pm_runs: List[RunRecord], glic2_runs: Dict[str, RunRecord]) -> Dict[str, RunRecord]:
    by_dataset: Dict[str, List[RunRecord]] = {}
    for run in pm_runs:
        by_dataset.setdefault(run.dataset, []).append(run)

    selected: Dict[str, RunRecord] = {}
    for dataset, glic2_run in glic2_runs.items():
        limit = glic2_run.gaussians
        if limit is None:
            continue

        # Select runs with gaussians <= limit and prefer highest train_psnr
        candidates = [
            run
            for run in by_dataset.get(dataset, [])
            if run.gaussians is not None and run.train_psnr is not None and run.gaussians <= limit
        ]
        if not candidates:
            continue

        # Sort by train_psnr (descending), then by gaussian count (ascending) and folder name
        candidates.sort(key=lambda run: (-run.train_psnr, run.gaussians, run.folder_name))
        selected[dataset] = candidates[0]
    return selected


def load_frame_snapshots(snapshot_path: Path) -> Dict[str, List[Dict]]:
    data = load_json(snapshot_path)
    if not data:
        return {}

    frames: Dict[str, List[Dict]] = {}
    for frame in data.get("frames", []):
        frame_name = frame.get("frame_name")
        if not frame_name:
            continue
        frames[frame_name] = frame.get("snapshots", []) or []
    return frames


def build_iteration_mean_series(snapshot_path: Path) -> List[Dict]:
    frames = load_frame_snapshots(snapshot_path)
    samples_by_iteration: Dict[int, List[float]] = {}

    for snapshots in frames.values():
        for snapshot in snapshots:
            iteration = int_value(snapshot.get("optimization_count"))
            psnr = float_value(snapshot.get("psnr"))
            if iteration is None or psnr is None or iteration < 1:
                continue
            samples_by_iteration.setdefault(iteration, []).append(psnr)

    series: List[Dict] = []
    for iteration in sorted(samples_by_iteration):
        values = samples_by_iteration[iteration]
        series.append(
            {
                "iteration": iteration,
                "mean_psnr": round(statistics.mean(values), 6),
                "sample_count": len(values),
            }
        )
    return series


def remap_iteration_series_to_time(
    series: List[Dict],
    time_start_seconds: float,
    time_span_seconds: float,
) -> List[Dict]:
    if not series:
        return []

    first_iteration = series[0]["iteration"]
    last_iteration = series[-1]["iteration"]

    if last_iteration == first_iteration:
        return [
            {
                "time_seconds": round(time_start_seconds, 6),
                "iteration": point["iteration"],
                "mean_psnr": point["mean_psnr"],
                "sample_count": point["sample_count"],
            }
            for point in series
        ]

    mapped: List[Dict] = []
    for point in series:
        normalized = (point["iteration"] - first_iteration) / (last_iteration - first_iteration)
        time_seconds = time_start_seconds + normalized * time_span_seconds
        mapped.append(
            {
                "time_seconds": round(time_seconds, 6),
                "iteration": point["iteration"],
                "mean_psnr": point["mean_psnr"],
                "sample_count": point["sample_count"],
            }
        )
    return mapped


def plot_psnr_series(
    glic2_series: List[Dict],
    pm_series: List[Dict],
    x_key: str,
    x_label: str,
    title: str,
    output_path: Path,
    pm_start_marker: Optional[float] = None,
    y_min: Optional[float] = None,
) -> None:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        [point[x_key] for point in glic2_series],
        [point["mean_psnr"] for point in glic2_series],
        label=GLIC2_LABEL,
        linewidth=1.8,
        marker="o",
        markersize=3,
    )
    ax.plot(
        [point[x_key] for point in pm_series],
        [point["mean_psnr"] for point in pm_series],
        label=PM_LABEL,
        linewidth=1.8,
        marker="s",
        markersize=3,
    )

    if pm_start_marker is not None:
        ax.axvline(pm_start_marker, color="gray", linestyle="--", linewidth=1.1, alpha=0.7)

    ax.set_xlabel(x_label)
    ax.set_ylabel("PSNR")
    if y_min is not None:
        ax.set_ylim(bottom=y_min)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    plt.style.use(PLOT_STYLE)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    ITERATION_OUTPUT.mkdir(parents=True, exist_ok=True)
    TIME_OUTPUT.mkdir(parents=True, exist_ok=True)

    glic2_runs = collect_runs(GLIC2_ROOT, "glic2")
    pm_runs = collect_runs(PM_ROOT, "proposed")

    selected_glic2 = select_glic2_runs(glic2_runs)
    selected_pm = select_pm_runs(pm_runs, selected_glic2)

    datasets = sorted(selected_glic2.keys())
    print(f"Found {len(datasets)} datasets with Gaussian-LIC2 downsample-rate 1 runs")

    iteration_payload: Dict[str, Dict] = {
        "meta": {
            "glic2_root": str(GLIC2_ROOT),
            "proposed_root": str(PM_ROOT),
            "selection_rule": "Gaussian-LIC2: downsample_rate == 1; Proposed Method: highest final novel PSNR with num_final_gaussians <= selected Gaussian-LIC2 run",
        },
        "datasets": {},
    }
    time_payload: Dict[str, Dict] = {
        "meta": {
            "glic2_root": str(GLIC2_ROOT),
            "proposed_root": str(PM_ROOT),
            "time_mapping": "Linear remap of iteration series; Gaussian-LIC2 starts at 0, Proposed Method starts at tree_total_time and ends at total_mapping-snapshot",
        },
        "datasets": {},
    }

    missing_pm = []

    for dataset in datasets:
        glic2_run = selected_glic2[dataset]
        pm_run = selected_pm.get(dataset)
        if pm_run is None:
            missing_pm.append(dataset)
            print(f"Warning: no proposed-method candidate found for {dataset}")
            continue

        iteration_series_glic2 = build_iteration_mean_series(Path(glic2_run.snapshot_path))
        iteration_series_pm = build_iteration_mean_series(Path(pm_run.snapshot_path))

        pm_window = pm_run.mapping_minus_snapshot_time or 0.0
        pm_start = pm_run.tree_total_time or 0.0
        pm_span = max(pm_window - pm_start, 0.0)

        time_series_glic2 = remap_iteration_series_to_time(iteration_series_glic2, 0.0, pm_window)
        time_series_pm = remap_iteration_series_to_time(iteration_series_pm, pm_start, pm_span)

        selected_entry = {
            "glic2_run": asdict(glic2_run),
            "proposed_run": asdict(pm_run),
            "timing_window_seconds": pm_window,
            "proposed_start_seconds": pm_start,
            "proposed_span_seconds": pm_span,
        }

        iteration_payload["datasets"][dataset] = {
            **selected_entry,
            "glic2_iteration_series": iteration_series_glic2,
            "proposed_iteration_series": iteration_series_pm,
        }
        time_payload["datasets"][dataset] = {
            **selected_entry,
            "glic2_time_series": time_series_glic2,
            "proposed_time_series": time_series_pm,
        }

        iteration_json_path = ITERATION_OUTPUT / f"{dataset}_iteration_psnr.json"
        time_json_path = TIME_OUTPUT / f"{dataset}_time_psnr.json"
        plot_iteration_path = ITERATION_OUTPUT / f"{dataset}_iteration_psnr.png"
        plot_time_path = TIME_OUTPUT / f"{dataset}_time_psnr.png"

        save_json(iteration_payload["datasets"][dataset], iteration_json_path)
        save_json(time_payload["datasets"][dataset], time_json_path)

        plot_psnr_series(
            glic2_series=iteration_series_glic2,
            pm_series=iteration_series_pm,
            x_key="iteration",
            x_label="Iteration",
            title=f"{dataset}: PSNR over iteration",
            output_path=plot_iteration_path,
        )

        plot_psnr_series(
            glic2_series=time_series_glic2,
            pm_series=time_series_pm,
            x_key="time_seconds",
            x_label="Time (s)",
            title=f"{dataset}: PSNR over time",
            output_path=plot_time_path,
            pm_start_marker=pm_start,
        )
        # Also save a time plot with y-axis forced to start at 0
        plot_time_y0_path = TIME_OUTPUT / f"{dataset}_time_psnr_y0.png"
        plot_psnr_series(
            glic2_series=time_series_glic2,
            pm_series=time_series_pm,
            x_key="time_seconds",
            x_label="Time (s)",
            title=f"{dataset}: PSNR over time (y=0 baseline)",
            output_path=plot_time_y0_path,
            pm_start_marker=pm_start,
            y_min=0.0,
        )

        print(
            f"{dataset}: GLIC2 {glic2_run.gaussians:,} gaussians, PSNR {glic2_run.final_psnr:.3f}; "
            f"PM {pm_run.gaussians:,} gaussians, PSNR {pm_run.final_psnr:.3f}; "
            f"PM start {pm_start:.3f}s, window {pm_window:.3f}s"
        )

    save_json(iteration_payload, ITERATION_SERIES_JSON)
    save_json(time_payload, TIME_SERIES_JSON)

    print(f"Saved iteration intermediate to {ITERATION_SERIES_JSON}")
    print(f"Saved time intermediate to {TIME_SERIES_JSON}")
    if missing_pm:
        print("Datasets without proposed-method match:", ", ".join(sorted(missing_pm)))
    print(f"Iteration plots written to {ITERATION_OUTPUT}")
    print(f"Time plots written to {TIME_OUTPUT}")


if __name__ == "__main__":
    main()