#!/usr/bin/env python3
"""Estimate and visualize normals from a depth map image.

This script:
1) Loads and normalizes the input depth map
2) Estimates per-pixel normals from depth gradients
3) Visualizes:
   - normal RGB map
   - local normal similarity map
   - mask of points with similar local normals

No CLI parameters: edit the constants below.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# -------- Editable parameters --------
DEPTH_PATH = "test_depth_0000.png"
RGB_PATH = ""  # Optional RGB image for overlay ("" to disable)
SAVE_PATH = "normals_0000.png"  # "" to disable saving

# Depth proxy smoothing
BILATERAL_D = 9
BILATERAL_SIGMA_COLOR = 0.1
BILATERAL_SIGMA_SPACE = 9

# Normal estimation
SOBEL_KSIZE = 3            # 1, 3, 5, 7
NORMAL_Z_WEIGHT = 2.0      # Higher -> flatter normals (less tilt)

# Similar-normal visualization
SIMILARITY_THRESHOLD = 0.97  # Dot-product threshold for "similar" normals
# ------------------------------------


def normalize_for_display(arr: np.ndarray, use_abs: bool = True) -> np.ndarray:
    data = np.abs(arr) if use_abs else arr
    min_v = float(np.min(data))
    max_v = float(np.max(data))
    if max_v - min_v < 1e-12:
        return np.zeros_like(data, dtype=np.float32)
    return ((data - min_v) / (max_v - min_v)).astype(np.float32)


def load_and_prepare_depth(depth_path: Path) -> np.ndarray:
    """Load a depth image and normalize to [0, 1] for normal estimation."""
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise ValueError(f"Failed to read depth image: {depth_path}")

    if depth_raw.ndim == 3:
        # Handle accidental colorized depth inputs by converting to grayscale.
        depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)

    depth = depth_raw.astype(np.float32)
    valid = depth > 0
    depth_norm = np.zeros_like(depth, dtype=np.float32)

    if np.any(valid):
        min_v = float(depth[valid].min())
        max_v = float(depth[valid].max())
        if max_v - min_v > 1e-12:
            depth_norm[valid] = (depth[valid] - min_v) / (max_v - min_v)
    else:
        depth_norm = normalize_for_display(depth, use_abs=False)

    depth_smooth = cv2.bilateralFilter(
        depth_norm,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )
    return depth_smooth.astype(np.float32)


def load_overlay_rgb(depth: np.ndarray) -> np.ndarray:
    """Return an RGB image for overlay visualization."""
    if RGB_PATH:
        rgb_path = Path(RGB_PATH)
        if rgb_path.exists():
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Fallback: pseudo-RGB from normalized depth.
    return np.repeat(depth[..., None], 3, axis=2)


def estimate_normals_from_depth(depth: np.ndarray, ksize: int = 3, z_weight: float = 2.0) -> np.ndarray:
    """Estimate normals from depth gradients.

    n ~ [-dz/dx, -dz/dy, z_weight], normalized per pixel.
    """
    dzdx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=ksize)
    dzdy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=ksize)

    nx = -dzdx
    ny = -dzdy
    nz = np.full_like(depth, fill_value=float(z_weight), dtype=np.float32)

    normals = np.stack([nx, ny, nz], axis=2)
    norm = np.linalg.norm(normals, axis=2, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    normals /= norm
    return normals.astype(np.float32)


def normal_to_rgb(normals: np.ndarray) -> np.ndarray:
    """Map normals from [-1, 1] to [0, 1] for display."""
    return ((normals + 1.0) * 0.5).clip(0.0, 1.0)


def local_normal_similarity(normals: np.ndarray) -> np.ndarray:
    """Average dot-product similarity with 4-neighbors per pixel."""
    h, w, _ = normals.shape

    center = normals[1:h - 1, 1:w - 1, :]
    up = normals[0:h - 2, 1:w - 1, :]
    down = normals[2:h, 1:w - 1, :]
    left = normals[1:h - 1, 0:w - 2, :]
    right = normals[1:h - 1, 2:w, :]

    dot_up = np.sum(center * up, axis=2)
    dot_down = np.sum(center * down, axis=2)
    dot_left = np.sum(center * left, axis=2)
    dot_right = np.sum(center * right, axis=2)

    sim_inner = 0.25 * (dot_up + dot_down + dot_left + dot_right)
    sim_inner = np.clip(sim_inner, -1.0, 1.0)

    sim = np.zeros((h, w), dtype=np.float32)
    sim[1:h - 1, 1:w - 1] = sim_inner
    return sim


def main() -> None:
    if SOBEL_KSIZE not in {1, 3, 5, 7}:
        raise ValueError("SOBEL_KSIZE must be one of {1, 3, 5, 7}")

    depth_path = Path(DEPTH_PATH)
    if not depth_path.exists():
        raise FileNotFoundError(f"Depth image not found: {depth_path}")

    depth_norm = load_and_prepare_depth(depth_path)
    rgb = load_overlay_rgb(depth_norm)

    normals = estimate_normals_from_depth(depth_norm, ksize=SOBEL_KSIZE, z_weight=NORMAL_Z_WEIGHT)
    normals_rgb = normal_to_rgb(normals)

    sim = local_normal_similarity(normals)  # [-1, 1]
    sim01 = (sim + 1.0) * 0.5              # [0, 1]
    similar_mask = (sim >= SIMILARITY_THRESHOLD).astype(np.float32)

    # Colored view of similar-normal regions over original image
    overlay = rgb.copy()
    overlay[..., 1] = np.maximum(overlay[..., 1], similar_mask * 0.9)  # boost green where similar

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"Depth Normal Estimation (ksize={SOBEL_KSIZE}, z_weight={NORMAL_Z_WEIGHT})",
        fontsize=13,
    )

    views = [
        ("Original RGB", rgb, "rgb"),
        ("Input Depth (normalized)", depth_norm, "magma"),
        ("Normals (RGB encoding)", normals_rgb, "rgb"),
        ("Local Normal Similarity", sim01, "viridis"),
        (f"Similar Normals Mask (>= {SIMILARITY_THRESHOLD:.2f})", similar_mask, "gray"),
        ("Similar Normals Overlay", overlay, "rgb"),
    ]

    for ax, (title, arr, cmap) in zip(axes.ravel(), views):
        if cmap == "rgb":
            ax.imshow(arr)
        else:
            ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    if SAVE_PATH:
        out = Path(SAVE_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out), dpi=160)
        print(f"Saved figure to: {out}")

    plt.show()


if __name__ == "__main__":
    main()
