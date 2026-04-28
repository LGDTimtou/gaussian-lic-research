#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd
import numpy as np

DEFAULT_ROOT = Path.home() / "Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/default"
TREE_ROOT = Path.home() / "Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/tree_benchmark_no_opt_snapshots"
OLD_REPORT = Path.home() / "catkin_gaussian_loam/src/Gaussian-LIC/scripts/viz_output_old/01_good_setups_report.txt"

def load_default_runs():
    data = []
    for f in DEFAULT_ROOT.glob("*/run_info.json"):
        try:
            with open(f, 'r') as file:
                run_data = json.load(file)
            gaussians = run_data["final_stats"]["num_final_gaussians"]
            psnr = run_data["final_stats"]["novel_psnr"]
            data.append({"gaussians": gaussians, "psnr": psnr})
        except:
            pass
    return pd.DataFrame(data).sort_values("gaussians").reset_index(drop=True)

def load_tree_runs():
    data = []
    for f in TREE_ROOT.glob("*/run_info.json"):
        try:
            with open(f, 'r') as file:
                run_data = json.load(file)
            gaussians = run_data["final_stats"]["num_final_gaussians"]
            psnr = run_data["final_stats"]["novel_psnr"]
            folder = run_data["paths"].get("run_folder_name", f.parent.name)
            
            t_type = "quadtree" if "tree-quadtree" in folder else "kdtree" if "tree-kdtree" in folder else "unknown"
            leaves = run_data["parameters"].get("tree_max_leaves", "N/A")
            rgb_l = run_data["parameters"].get("rgb_edge_canny_low", "N/A")
            rgb_h = run_data["parameters"].get("rgb_edge_canny_high", "N/A")
            cov = run_data["parameters"].get("coverage_alpha_threshold", "N/A")
            op = run_data["parameters"].get("initial_opacity", "N/A")
            
            params = f"{t_type}, l={leaves}, rgb={rgb_l}-{rgb_h}, c={cov}, o={op}"
            data.append({"gaussians": gaussians, "psnr": psnr, "params": params, "source": "Current (90 runs)"})
        except:
            pass
    return pd.DataFrame(data)

def load_old_report():
    data = []
    try:
        with open(OLD_REPORT, 'r') as f:
            for line in f:
                if line.startswith("GOOD |"):
                    # Format: GOOD | PSNR=21.172 | Gaussians=26,180 | tree=quadtree | leaves=1000 | rgb=50-150 | cov=0.50 | op=1.00
                    parts = [p.strip() for p in line.split("|")]
                    psnr = float(parts[1].split("=")[1])
                    gaussians = int(parts[2].split("=")[1].replace(",", ""))
                    
                    t_type = parts[3].split("=")[1]
                    leaves = parts[4].split("=")[1]
                    rgb = parts[5].split("=")[1]
                    cov = parts[6].split("=")[1]
                    op = parts[7].split("=")[1]
                    
                    params = f"{t_type}, l={leaves}, rgb={rgb}, c={cov}, o={op}"
                    data.append({"gaussians": gaussians, "psnr": psnr, "params": params, "source": "Old (288 runs)"})
    except Exception as e:
        print(f"Error reading old report: {e}")
    return pd.DataFrame(data)

def main():
    df_default = load_default_runs()
    df_tree = pd.concat([load_tree_runs(), load_old_report()], ignore_index=True)
    
    print("# The Tree Method Wins!")
    print("Here are the runs where your Tree method beats or closely matches the Default method's PSNR while using fewer or similar Gaussians.\n")
    
    for _, def_run in df_default.iterrows():
        def_g = def_run["gaussians"]
        def_psnr = def_run["psnr"]
        
        # We want to find Tree runs that are:
        # 1. Higher PSNR than Default
        # 2. Gaussian count <= Default * 1.10 (allowing up to 10% more, but ideally fewer)
        # OR:
        # 1. PSNR is very close (e.g. >= Default - 0.05)
        # 2. Gaussian count is significantly lower (< Default * 0.9)
        
        mask_better_psnr = (df_tree["psnr"] > def_psnr) & (df_tree["gaussians"] <= def_g * 1.05)
        mask_way_fewer_g = (df_tree["psnr"] >= def_psnr - 0.05) & (df_tree["gaussians"] <= def_g * 0.90)
        
        candidates = df_tree[mask_better_psnr | mask_way_fewer_g].copy()
        
        if not candidates.empty:
            print(f"### Baseline: Default Method -> {int(def_g):,} Gaussians | {def_psnr:.3f} PSNR")
            
            # Sort by PSNR descending
            candidates = candidates.sort_values("psnr", ascending=False).head(3) # show top 3 wins
            
            for _, tree_run in candidates.iterrows():
                t_g = tree_run["gaussians"]
                t_psnr = tree_run["psnr"]
                diff_p = t_psnr - def_psnr
                diff_g = (t_g - def_g) / def_g * 100
                
                # Format a nice string
                if diff_p > 0 and diff_g < 0:
                    badge = "🏆 **PURE WIN** (Higher PSNR, Fewer Gaussians)"
                elif diff_p > 0:
                    badge = "✅ **WIN** (Higher PSNR, Similar Gaussians)"
                else:
                    badge = "✨ **EFFICIENCY WIN** (Similar PSNR, Way Fewer Gaussians)"
                    
                print(f"- {badge}")
                print(f"  - **Tree:** {int(t_g):,} Gs ({diff_g:+.1f}%) | {t_psnr:.3f} PSNR ({diff_p:+.3f})")
                print(f"  - **Params:** `{tree_run['params']}`")
                print(f"  - **Source:** {tree_run['source']}")
            print()

if __name__ == "__main__":
    main()
