#!/usr/bin/env python3
"""Organize tree benchmark runs into good/ and bad/ subfolders using symlinks."""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path.home() / "Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/tree_benchmark_no_opt_snapshots"
GOOD_DIR = ROOT / "good"
BAD_DIR = ROOT / "bad"


def load_run_info(run_dir: Path) -> Optional[Dict]:
    run_info = run_dir / "run_info.json"
    if not run_info.exists():
        return None
    try:
        return json.loads(run_info.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Warning: could not read {run_info}: {exc}")
        return None


def extract_metrics(run_data: Dict) -> Optional[Tuple[float, float]]:
    final_stats = run_data.get("final_stats", {})
    gaussians = final_stats.get("num_final_gaussians")
    psnr = final_stats.get("novel_psnr")
    if gaussians is None or psnr is None:
        return None
    return float(gaussians), float(psnr)


def find_good_runs(run_rows: List[Tuple[Path, float, float]]) -> Set[Path]:
    sorted_rows = sorted(run_rows, key=lambda item: (item[1], -item[2]))
    best_psnr_so_far = float("-inf")
    good_runs: Set[Path] = set()
    index = 0
    while index < len(sorted_rows):
        gaussian_count = sorted_rows[index][1]
        group = []
        while index < len(sorted_rows) and sorted_rows[index][1] == gaussian_count:
            group.append(sorted_rows[index])
            index += 1

        group_best_psnr = max(item[2] for item in group)
        if group_best_psnr > best_psnr_so_far:
            for run_dir, _, psnr in group:
                if psnr == group_best_psnr:
                    good_runs.add(run_dir)
            best_psnr_so_far = group_best_psnr

    return good_runs


def move_run(source: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(source), str(target))


def main() -> None:
    if not ROOT.exists():
        print(f"Tree root does not exist: {ROOT}")
        return

    run_rows: List[Tuple[Path, float, float]] = []
    for run_dir in sorted(ROOT.iterdir()):
        if not run_dir.is_dir() or run_dir.name in {"good", "bad"}:
            continue
        run_data = load_run_info(run_dir)
        if not run_data:
            continue
        metrics = extract_metrics(run_data)
        if metrics is None:
            continue
        gaussians, psnr = metrics
        run_rows.append((run_dir, gaussians, psnr))

    if not run_rows:
        print(f"No runs found in {ROOT}")
        return

    good_runs = find_good_runs(run_rows)
    bad_runs = {run_dir for run_dir, _, _ in run_rows if run_dir not in good_runs}

    GOOD_DIR.mkdir(exist_ok=True)
    BAD_DIR.mkdir(exist_ok=True)

    for run_dir in good_runs:
        move_run(run_dir, GOOD_DIR / run_dir.name)
    for run_dir in bad_runs:
        move_run(run_dir, BAD_DIR / run_dir.name)

    print(f"Organized {len(run_rows)} runs")
    print(f"Good runs: {len(good_runs)} -> {GOOD_DIR}")
    print(f"Bad runs: {len(bad_runs)} -> {BAD_DIR}")


if __name__ == "__main__":
    main()
