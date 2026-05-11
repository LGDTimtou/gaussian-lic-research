#!/usr/bin/env python3
"""
Generate numerical results and statistics from cached summary data.
This script reads the summary_data.json and produces thesis-ready result tables and statistics.
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Optional


# ============================================================================
# EDITABLE CONSTANTS
# ============================================================================
RESULTS_ROOT = Path("/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/comparison_graphs")
SUMMARY_DATA_FILE = RESULTS_ROOT / "summary_data.json"
OUTPUT_DIR = RESULTS_ROOT / "summary"

DEFAULT_METHOD_NAME = "Gaussian-LIC2"
TREE_METHOD_NAME = "Proposed Method"


# ============================================================================
# FUNCTIONS
# ============================================================================

def format_param_value(param_value: int) -> str:
    """Format parameter value with K notation (e.g., 5000 -> [5K])."""
    if param_value >= 1000 and param_value % 1000 == 0:
        return f"[{param_value // 1000}K]"
    return f"[{param_value}]"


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
    print("\n" + "=" * 110)
    print("NUMERICAL RESULTS: PSNR Comparison Between Methods")
    print("=" * 110)
    print()

    for param_value in sorted(results.keys()):
        data = results[param_value]
        print(f"Configuration: {format_param_value(param_value)}")
        print("-" * 110)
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
        print(f"    - Convergence speedup: {data['convergence_speedup_pct']:.2f}% faster to 90% convergence")
        print()

    # Overall statistics
    print("=" * 110)
    print("OVERALL STATISTICS")
    print("=" * 110)
    avg_psnr_improvement = sum(r["psnr_improvement_db"] for r in results.values()) / len(results)
    avg_psnr_improvement_pct = sum(r["psnr_improvement_pct"] for r in results.values()) / len(results)
    avg_convergence_speedup = sum(r["convergence_speedup_pct"] for r in results.values()) / len(results)

    print(f"\nAverage PSNR improvement across all configurations: +{avg_psnr_improvement:.3f} dB ({avg_psnr_improvement_pct:+.2f}%)")
    print(f"Average convergence speedup: {avg_convergence_speedup:.2f}% faster")
    print()


def save_numerical_results_to_csv(results: Dict, output_path: Path):
    """Save numerical results to CSV for easy integration into thesis."""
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


def save_numerical_results_to_json(results: Dict, output_path: Path):
    """Save numerical results to JSON for easy parsing and further processing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"  Saved results to: {output_path}")


def export_summary_to_csv(data_dict: Dict[str, Dict[str, List[Dict]]], output_dir: Path):
    """Export summary data to per-parameter CSV files for PGFPlots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    param_values = sorted([int(k) for k in data_dict.keys()])
    
    print("\nExporting summary data to CSV files:")
    
    for param_value in param_values:
        param_key = str(param_value)
        default_data = data_dict[param_key]["default"]
        tree_data = data_dict[param_key]["tree"]
        
        csv_path = output_dir / f"summary_param_{param_value:05d}.csv"
        
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(["iteration", "default_mean", "default_std", "tree_mean", "tree_std"])
            
            # Data rows (ensure both default and tree have same number of iterations)
            num_rows = min(len(default_data), len(tree_data))
            for i in range(num_rows):
                d = default_data[i]
                t = tree_data[i]
                writer.writerow([
                    d["iteration"],
                    d["mean"],
                    d["stddev"],
                    t["mean"],
                    t["stddev"],
                ])
        
        print(f"  Saved: {csv_path}")


def main():
    """Main execution function."""
    print("=" * 110)
    print("Generating Results Reports")
    print("=" * 110)
    print(f"Loading data from: {SUMMARY_DATA_FILE}")
    print()
    
    # Load cached data
    data = load_summary_data(SUMMARY_DATA_FILE)
    if not data:
        print("Error: Could not load summary data. Have you run compare_algorithm_runs.py first?")
        return
    
    # Generate results
    print(f"Found {len(data)} parameter configurations")
    print()
    
    # Export summary data to CSV
    export_summary_to_csv(data, OUTPUT_DIR)
    
    # Generate numerical results
    results = generate_numerical_results(data)
    
    # Print to console
    print_numerical_results(results)
    
    # Save to files
    print("\nSaving numerical results...")
    csv_path = OUTPUT_DIR / "numerical_results.csv"
    json_path = OUTPUT_DIR / "numerical_results.json"
    
    save_numerical_results_to_csv(results, csv_path)
    save_numerical_results_to_json(results, json_path)
    
    print()
    print("=" * 110)
    print("Report generation complete!")
    print("=" * 110)


if __name__ == "__main__":
    main()
