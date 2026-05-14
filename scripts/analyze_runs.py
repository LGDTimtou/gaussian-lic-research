#!/usr/bin/env python3
"""
Script to analyze optimization runs and generate statistics and visualizations.
Processes all run folders from kdtree_vs_quadtree directory.
"""

import os
import json
import re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ============ EDITABLE CONSTANTS ============
# Update this to point to the kdtree_vs_quadtree results folder
BASE_DIR = "/home/ticoucke/Dropbox/TIMON/Informatica2Ma/Thesis/project/resultaten/kdtree_vs_quadtree"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.join(SCRIPT_DIR, "analysis")
OUTPUT_CSV = f"{ANALYSIS_DIR}/analysis_results.csv"
OUTPUT_GRAPH = f"{ANALYSIS_DIR}/psnr_analysis.png"

# ============ END EDITABLE CONSTANTS ============

def parse_folder_name(folder_name):
    """
    Extract tree type, leaves count, and frame number from folder name.
    Expected format: timestamp_sel-X_rgb-XX-XX_tree-TREETYPE_leaves-NUM_frame-NUM_...
    """
    tree_match = re.search(r'tree-([a-z]+)_', folder_name)
    leaves_match = re.search(r'leaves-(\d+)', folder_name)
    frame_match = re.search(r'frame-(\d+)', folder_name)
    
    if not (tree_match and leaves_match and frame_match):
        return None
    
    return {
        'tree': tree_match.group(1),
        'leaves': int(leaves_match.group(1)),
        'frame': int(frame_match.group(1))
    }


def read_snapshots(json_path):
    """Read and extract PSNR data from snapshots.json"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        psnr_data = []
        for frame in data.get('frames', []):
            for snapshot in frame.get('snapshots', []):
                psnr_data.append({
                    'iteration': snapshot.get('optimization_count', 0),
                    'psnr': snapshot.get('psnr', None)
                })
        return psnr_data
    except Exception as e:
        print(f"Error reading {json_path}: {e}")
        return []


def process_all_runs():
    """Process all run folders and collect data"""
    all_data = []
    
    folders = sorted([d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))])
    print(f"Found {len(folders)} folders to process...")
    
    for i, folder in enumerate(folders):
        if (i + 1) % 50 == 0:
            print(f"Processing folder {i + 1}/{len(folders)}...")
        
        # Parse folder name
        params = parse_folder_name(folder)
        if not params:
            print(f"  Warning: Could not parse {folder}")
            continue
        
        # Read snapshots
        json_path = os.path.join(BASE_DIR, folder, 'optimization_snapshots', 'snapshots.json')
        if not os.path.exists(json_path):
            print(f"  Warning: No snapshots.json in {folder}")
            continue
        
        psnr_data = read_snapshots(json_path)
        
        # Store data with parameters
        for item in psnr_data:
            all_data.append({
                'tree': params['tree'],
                'leaves': params['leaves'],
                'frame': params['frame'],
                'iteration': item['iteration'],
                'psnr': item['psnr']
            })
    
    print(f"Collected {len(all_data)} data points")
    return all_data


def aggregate_data(all_data):
    """
    Aggregate data by (tree, leaves, iteration).
    Calculate mean PSNR and spread (std dev and min/max).
    """
    df = pd.DataFrame(all_data)
    
    # Group by tree, leaves, iteration
    grouped = df.groupby(['tree', 'leaves', 'iteration'])['psnr'].agg([
        'mean',
        'std',
        'min',
        'max',
        'count'
    ]).reset_index()
    
    # Rename columns
    grouped.columns = ['tree', 'leaves', 'iteration', 'avg_psnr', 'std_psnr', 'min_psnr', 'max_psnr', 'num_runs']
    
    # Calculate range
    grouped['range_psnr'] = grouped['max_psnr'] - grouped['min_psnr']
    
    # Sort for better readability
    grouped = grouped.sort_values(['tree', 'leaves', 'iteration'])
    
    return grouped


def create_visualizations(df):
    """Create plots showing PSNR over iterations for each tree/leaves combination"""
    
    # Get unique leaf counts and tree types
    leaf_counts = sorted(df['leaves'].unique())
    tree_types = sorted(df['tree'].unique())
    
    # Create figure: one row per leaf count, showing both tree types
    n_leaf_configs = len(leaf_counts)
    fig, axes = plt.subplots(n_leaf_configs, 1, figsize=(14, 4 * n_leaf_configs))
    
    if n_leaf_configs == 1:
        axes = [axes]
    
    colors = {'kdtree': '#1f77b4', 'quadtree': '#ff7f0e'}
    
    for idx, leaves in enumerate(leaf_counts):
        ax = axes[idx]
        
        for tree in tree_types:
            # Filter data for this combination
            mask = (df['tree'] == tree) & (df['leaves'] == leaves)
            subset = df[mask].sort_values('iteration')
            
            # Plot mean PSNR with error bands (std)
            color = colors.get(tree, None)
            ax.plot(subset['iteration'], subset['avg_psnr'], 'o-', 
                   linewidth=2.5, markersize=5, label=tree.upper(), color=color)
            ax.fill_between(subset['iteration'], 
                            subset['avg_psnr'] - subset['std_psnr'],
                            subset['avg_psnr'] + subset['std_psnr'],
                            alpha=0.2, color=color)
        
        ax.set_xlabel('Optimization Iteration', fontsize=11)
        ax.set_ylabel('PSNR (dB)', fontsize=11)
        ax.set_title(f'PSNR over Iterations - {leaves:,} Max Gaussians', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_GRAPH, dpi=150, bbox_inches='tight')
    print(f"Graph saved to: {OUTPUT_GRAPH}")
    plt.close()
    
    # Create a second figure showing all combinations in subplots
    combinations = df[['tree', 'leaves']].drop_duplicates().sort_values(['leaves', 'tree'])
    n_combos = len(combinations)
    n_cols = 3
    n_rows = (n_combos + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(combinations.iterrows()):
        tree = row['tree']
        leaves = row['leaves']
        
        # Filter data for this combination
        mask = (df['tree'] == tree) & (df['leaves'] == leaves)
        subset = df[mask].sort_values('iteration')
        
        ax = axes[idx]
        
        # Plot mean PSNR with error bands (std)
        color = colors.get(tree, None)
        ax.plot(subset['iteration'], subset['avg_psnr'], 'o-', linewidth=2, markersize=4, 
               label='Mean PSNR', color=color)
        ax.fill_between(subset['iteration'], 
                        subset['avg_psnr'] - subset['std_psnr'],
                        subset['avg_psnr'] + subset['std_psnr'],
                        alpha=0.3, label='±1 Std Dev', color=color)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('PSNR (dB)')
        ax.set_title(f'{tree.upper()} - {leaves:,} Gaussians')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Remove extra subplots
    for idx in range(n_combos, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_graph_detailed = OUTPUT_GRAPH.replace('.png', '_detailed.png')
    plt.savefig(output_graph_detailed, dpi=150, bbox_inches='tight')
    print(f"Detailed graph saved to: {output_graph_detailed}")
    plt.close()


def main():
    print("=" * 60)
    print("Analyzing optimization runs...")
    print("=" * 60)
    
    # Ensure analysis directory exists
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    
    # Process all runs
    all_data = process_all_runs()
    
    # Aggregate data
    aggregated_df = aggregate_data(all_data)
    
    # Save to CSV
    aggregated_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nCSV saved to: {OUTPUT_CSV}")
    print(f"Total rows: {len(aggregated_df)}")
    
    # Show summary
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print(aggregated_df.groupby(['tree', 'leaves'])['avg_psnr'].agg(['min', 'max', 'mean']).round(3))
    
    # Create visualizations
    print("\n" + "=" * 60)
    print("Creating visualizations...")
    create_visualizations(aggregated_df)
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
