#!/usr/bin/env python3
"""Quick image derivative visualizer.

Shows first derivatives (gradient) and second derivatives for:
1) the grayscale image
2) a relative depth map estimated from the same image

Usage:
    1) Set IMAGE_PATH, KSIZE, and SAVE_PATH below.
    2) python3 src/gradient_derivatives.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# Set your image path here.
IMAGE_PATH = "test_0000.png"
# Sobel kernel size: 1, 3, 5, or 7.
KSIZE = 3
# Leave empty string to skip saving.
SAVE_PATH = "output_0000.png"


def normalize_for_display(arr: np.ndarray, use_abs: bool = True) -> np.ndarray:
    """Normalize array to [0, 1] for plotting."""
    data = np.abs(arr) if use_abs else arr
    min_v = float(np.min(data))
    max_v = float(np.max(data))
    if max_v - min_v < 1e-12:
        return np.zeros_like(data, dtype=np.float32)
    return ((data - min_v) / (max_v - min_v)).astype(np.float32)


def compute_derivatives(gray: np.ndarray, ksize: int = 3) -> dict[str, np.ndarray]:
    """Compute first and second derivative maps."""
    # 1st derivatives
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    grad_mag = cv2.magnitude(dx, dy)

    # 2nd derivatives
    dxx = cv2.Sobel(gray, cv2.CV_32F, 2, 0, ksize=ksize)
    dyy = cv2.Sobel(gray, cv2.CV_32F, 0, 2, ksize=ksize)
    dxy = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=ksize)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize)

    return {
        "gray": gray,
        "dx": dx,
        "dy": dy,
        "grad_mag": grad_mag,
        "dxx": dxx,
        "dyy": dyy,
        "dxy": dxy,
        "laplacian": lap,
    }


def estimate_relative_depth(gray: np.ndarray) -> np.ndarray:
    """Estimate a simple relative depth map from one image.

    This is a fast monocular proxy (not metric depth):
    - edge-preserving smoothing
    - invert intensity to produce a coarse near/far-like map
    """
    smooth = cv2.bilateralFilter(gray, d=9, sigmaColor=0.1, sigmaSpace=9)
    depth_rel = 1.0 - smooth
    return normalize_for_display(depth_rel, use_abs=False)


def main() -> None:
    if KSIZE not in {1, 3, 5, 7}:
        raise ValueError("KSIZE must be one of {1, 3, 5, 7}")

    img_path = Path(IMAGE_PATH)
    if not img_path.exists():
        raise FileNotFoundError(
            f"Image not found: {img_path}. Please set IMAGE_PATH in src/gradient_derivatives.py"
        )

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {img_path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    img_der = compute_derivatives(gray, ksize=KSIZE)
    depth_rel = estimate_relative_depth(gray)
    depth_der = compute_derivatives(depth_rel, ksize=KSIZE)

    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    fig.suptitle(f"Image + Relative Depth Derivatives (ksize={KSIZE})", fontsize=14)

    views = [
        ("Image Gray", img_der["gray"], False),
        ("Image dI/dx (1st)", img_der["dx"], True),
        ("Image dI/dy (1st)", img_der["dy"], True),
        ("Image |grad| (1st)", img_der["grad_mag"], False),
        ("Image d2I/dx2 (2nd)", img_der["dxx"], True),
        ("Image d2I/dy2 (2nd)", img_der["dyy"], True),
        ("Image d2I/dxdy (2nd)", img_der["dxy"], True),
        ("Image Laplacian (2nd)", img_der["laplacian"], True),
        ("Relative Depth", depth_der["gray"], False),
        ("Depth dD/dx (1st)", depth_der["dx"], True),
        ("Depth dD/dy (1st)", depth_der["dy"], True),
        ("Depth |grad| (1st)", depth_der["grad_mag"], False),
        ("Depth d2D/dx2 (2nd)", depth_der["dxx"], True),
        ("Depth d2D/dy2 (2nd)", depth_der["dyy"], True),
        ("Depth d2D/dxdy (2nd)", depth_der["dxy"], True),
        ("Depth Laplacian (2nd)", depth_der["laplacian"], True),
    ]

    for ax, (title, arr, use_abs) in zip(axes.ravel(), views):
        ax.imshow(normalize_for_display(arr, use_abs=use_abs), cmap="magma")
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
