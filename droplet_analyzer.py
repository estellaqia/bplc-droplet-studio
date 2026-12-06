#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Blue Phase Liquid Crystal Droplet Domain Analyzer (Python Implementation)
=============================================================================
1:1 Faithful algorithmic translation of the TypeScript image processing engine:
  - Droplet circular boundary masking & dark background elimination
  - Color space conversions (RGB <-> HSV, CIE 1931 xy, CIE proxy a* & b*)
  - K-Means unsupervised color quantization
  - 4-connected component domain segmentation & boundary perimeter detection
  - Morphometric feature extraction (Area, Perimeter, Circularity, Coordinates)
  - Color categorization (Red, Yellow, Green, Blue, Other)
  - Segmented mask generation (boundary in white, domains in mean color)
  - Batch processing with E7 concentration extraction from filenames
  - Publication-ready CSV and chart exports (Nature/Science style plots)

Dependencies:
    pip install numpy opencv-python matplotlib pillow pandas
=============================================================================
"""

import os
import re
import sys
import glob
import math
import argparse
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. Color Space Conversion Utilities
# =============================================================================

def rgb_to_cie_xy(r: float, g: float, b: float) -> Tuple[float, float]:
    """
    Convert sRGB (0-255) to CIE 1931 xy chromaticity coordinates
    with standard gamma correction and D65 white point fallback.
    Identical to `rgbToCieXy` in TypeScript.
    """
    rs = r / 255.0
    gs = g / 255.0
    bs = b / 255.0

    rs = ((rs + 0.055) / 1.055) ** 2.4 if rs > 0.04045 else (rs / 12.92)
    gs = ((gs + 0.055) / 1.055) ** 2.4 if gs > 0.04045 else (gs / 12.92)
    bs = ((bs + 0.055) / 1.055) ** 2.4 if bs > 0.04045 else (bs / 12.92)

    x = rs * 0.4124564 + gs * 0.3575761 + bs * 0.1804375
    y = rs * 0.2126729 + gs * 0.7151522 + bs * 0.0721750
    z = rs * 0.0193339 + gs * 0.1191920 + bs * 0.9503041

    total = x + y + z
    if total <= 1e-9:
        return 0.3127, 0.3290  # Standard D65 white point fallback

    return float(x / total), float(y / total)


def rgb_to_hsv(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """
    Convert RGB (0-255) to HSV:
      - H: [0, 360) degrees
      - S: [0, 100] percent
      - V: [0, 100] percent
    Identical to `rgbToHsv` in TypeScript.
    """
    r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0
    max_c = max(r_norm, g_norm, b_norm)
    min_c = min(r_norm, g_norm, b_norm)
    d = max_c - min_c

    v = max_c
    s = 0.0 if max_c == 0 else (d / max_c)

    if max_c == min_c:
        h = 0.0
    else:
        if max_c == r_norm:
            h = (g_norm - b_norm) / d + (6.0 if g_norm < b_norm else 0.0)
        elif max_c == g_norm:
            h = (b_norm - r_norm) / d + 2.0
        else:
            h = (r_norm - g_norm) / d + 4.0
        h /= 6.0

    return float(h * 360.0), float(s * 100.0), float(v * 100.0)


def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    """
    Convert HSV (H: 0-360, S: 0-100, V: 0-100) to RGB (0-255).
    Identical to `hsvToRgb` in TypeScript.
    """
    h_norm = h / 360.0
    s_norm = s / 100.0
    v_norm = v / 100.0

    i = int(math.floor(h_norm * 6.0))
    f = h_norm * 6.0 - i
    p = v_norm * (1.0 - s_norm)
    q = v_norm * (1.0 - f * s_norm)
    t = v_norm * (1.0 - (1.0 - f) * s_norm)

    rem = i % 6
    if rem == 0:
        r, g, b = v_norm, t, p
    elif rem == 1:
        r, g, b = q, v_norm, p
    elif rem == 2:
        r, g, b = p, v_norm, t
    elif rem == 3:
        r, g, b = p, q, v_norm
    elif rem == 4:
        r, g, b = t, p, v_norm
    else:
        r, g, b = v_norm, p, q

    return int(round(r * 255.0)), int(round(g * 255.0)), int(round(b * 255.0))


def categorize_hue(avg_h: float) -> str:
    """Categorize domain color based on dominant hue range."""
    if avg_h >= 330 or avg_h < 30:
        return 'Red'
    elif 30 <= avg_h < 90:
        return 'Yellow'
    elif 90 <= avg_h < 170:
        return 'Green'
    elif 170 <= avg_h < 270:
        return 'Blue'
    else:
        return 'Other'


# =============================================================================
# 2. Domain Feature Data Structure
# =============================================================================

@dataclass
class DomainFeature:
    id: int
    area: int               # pixels
    area_um2: float         # calibrated µm²
    perimeter: int          # boundary pixels
    circularity: float      # 4*pi*area / (perimeter^2)
    avg_hue: float          # 0-360 deg
    avg_saturation: float   # 0-100 %
    avg_value: float        # 0-100 %
    cie_x: float            # CIE 1931 x
    cie_y: float            # CIE 1931 y
    a_star: float           # Saturation * cos(Hue) * 100
    b_star: float           # Saturation * sin(Hue) * 100
    color_rgb: Tuple[int, int, int]
    color_hex: str
    color_category: str
    center_x: float
    center_y: float


# =============================================================================
# 3. Core Image Processing & Segmentation Engine
# =============================================================================

class DropletProcessor:
    """
    Liquid crystal droplet image processor replicating the exact browser pipeline.
    """

    def __init__(
        self,
        color_threshold: float = 30.0,
        min_area: int = 10,
        min_circularity: float = 0.2,
        circular_mask_ratio: float = 0.96,
        use_kmeans: bool = True,
        k_clusters: int = 5,
        px_per_um: float = 1.0
    ):
        self.color_threshold = color_threshold
        self.min_area = min_area
        self.min_circularity = min_circularity
        self.circular_mask_ratio = circular_mask_ratio
        self.use_kmeans = use_kmeans
        self.k_clusters = k_clusters
        self.px_per_um = px_per_um

    def process_image(
        self,
        image_rgb: np.ndarray,
        e7_count: Optional[int] = None
    ) -> Tuple[List[DomainFeature], np.ndarray, np.ndarray]:
        """
        Process a single image array (H x W x 3, uint8 RGB format).
        Returns:
          - features: List of DomainFeature objects
          - segmented_image: RGB image with mean colors and white 1px boundaries
          - mask: Binary circular ROI mask
        """
        height, width, channels = image_rgb.shape
        pixel_count = width * height

        # -------------------------------------------------------------
        # Step 0 & 1: Circular ROI Mask and HSV Conversion
        # -------------------------------------------------------------
        center_x = width / 2.0
        center_y = height / 2.0
        max_radius = min(center_x, center_y) * self.circular_mask_ratio
        max_radius_sq = max_radius * max_radius

        # Convert to HSV (OpenCV H is 0-180, S is 0-255, V is 0-255; normalize to 360, 100, 100)
        hsv_cv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        h_arr = hsv_cv[:, :, 0] * 2.0                 # [0, 360]
        s_arr = (hsv_cv[:, :, 1] / 255.0) * 100.0     # [0, 100]
        v_arr = (hsv_cv[:, :, 2] / 255.0) * 100.0     # [0, 100]

        # Meshgrid of coordinates for distance calculation
        y_coords, x_coords = np.ogrid[:height, :width]
        dist_sq = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2

        # Droplet mask: inside circular region AND brightness v > 20%
        roi_mask = (dist_sq <= max_radius_sq) & (v_arr > 20.0)
        roi_mask_uint8 = roi_mask.astype(np.uint8)

        # -------------------------------------------------------------
        # Step 2: K-Means Color Quantization (or Distance Fallback)
        # -------------------------------------------------------------
        cluster_labels = np.full((height, width), -1, dtype=np.int32)

        if self.use_kmeans:
            valid_y, valid_x = np.where(roi_mask)
            if len(valid_y) >= self.k_clusters:
                valid_rgb = image_rgb[valid_y, valid_x].astype(np.float32)

                # OpenCV k-means for high efficiency and precision
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
                flags = cv2.KMEANS_PP_CENTERS
                _, labels_1d, _ = cv2.kmeans(
                    valid_rgb,
                    self.k_clusters,
                    None,
                    criteria,
                    attempts=5,
                    flags=flags
                )
                cluster_labels[valid_y, valid_x] = labels_1d.flatten()

        # -------------------------------------------------------------
        # Step 3: Connected Component Labeling & Feature Extraction
        # -------------------------------------------------------------
        domain_labels = np.full((height, width), -1, dtype=np.int32)
        features: List[DomainFeature] = []
        current_domain_id = 0

        # We extract 4-connected components:
        # In K-Means mode: each cluster forms independent connected regions.
        if self.use_kmeans:
            for k in range(self.k_clusters):
                cluster_binary = ((cluster_labels == k) & roi_mask).astype(np.uint8)
                num_labels, comp_map, stats, centroids = cv2.connectedComponentsWithStats(
                    cluster_binary, connectivity=4
                )

                for label_id in range(1, num_labels):
                    area = int(stats[label_id, cv2.CC_STAT_AREA])
                    if area < self.min_area:
                        continue

                    # Mask for this individual component
                    comp_mask = (comp_map == label_id)

                    # Compute 4-connected boundary perimeter
                    # A pixel is boundary if eroded 4-neighborhood differs
                    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
                    eroded = cv2.erode(comp_mask.astype(np.uint8), kernel, iterations=1)
                    boundary_mask = comp_mask & (eroded == 0)
                    perimeter = int(np.sum(boundary_mask))

                    # Circularity metric: 4 * pi * Area / Perimeter^2
                    circularity = (4.0 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

                    if circularity < self.min_circularity:
                        continue

                    # Compute feature statistics
                    domain_labels[comp_mask] = current_domain_id

                    avg_h = float(np.mean(h_arr[comp_mask]))
                    avg_s = float(np.mean(s_arr[comp_mask]))
                    avg_v = float(np.mean(v_arr[comp_mask]))

                    r_mean, g_mean, b_mean = hsv_to_rgb(avg_h, avg_s, avg_v)
                    cie_x, cie_y = rgb_to_cie_xy(r_mean, g_mean, b_mean)

                    h_rad = math.radians(avg_h)
                    a_star = avg_s * math.cos(h_rad)
                    b_star = avg_s * math.sin(h_rad)

                    color_hex = f"#{r_mean:02x}{g_mean:02x}{b_mean:02x}"
                    color_cat = categorize_hue(avg_h)

                    cx = float(centroids[label_id][0])
                    cy = float(centroids[label_id][1])

                    area_um2 = area / (self.px_per_um ** 2)

                    features.append(DomainFeature(
                        id=current_domain_id,
                        area=area,
                        area_um2=area_um2,
                        perimeter=perimeter,
                        circularity=circularity,
                        avg_hue=avg_h,
                        avg_saturation=avg_s,
                        avg_value=avg_v,
                        cie_x=cie_x,
                        cie_y=cie_y,
                        a_star=a_star,
                        b_star=b_star,
                        color_rgb=(r_mean, g_mean, b_mean),
                        color_hex=color_hex,
                        color_category=color_cat,
                        center_x=cx,
                        center_y=cy
                    ))

                    current_domain_id += 1

        else:
            # Fallback iterative stack flood fill using Euclidean RGB distance
            # Identical to non-KMeans mode in TypeScript
            visited = np.zeros((height, width), dtype=bool)

            for y in range(height):
                for x in range(width):
                    if not roi_mask[y, x] or visited[y, x]:
                        continue

                    # Start region growing
                    stack = [(x, y)]
                    visited[y, x] = True
                    start_rgb = image_rgb[y, x].astype(np.float32)
                    comp_pixels = []

                    while stack:
                        cx, cy = stack.pop()
                        comp_pixels.append((cx, cy))

                        for nx, ny in [(cx, cy - 1), (cx, cy + 1), (cx - 1, cy), (cx + 1, cy)]:
                            if 0 <= nx < width and 0 <= ny < height:
                                if roi_mask[ny, nx] and not visited[ny, nx]:
                                    neighbor_rgb = image_rgb[ny, nx].astype(np.float32)
                                    dist = np.linalg.norm(start_rgb - neighbor_rgb)
                                    if dist < (self.color_threshold * 1.5):
                                        visited[ny, nx] = True
                                        stack.append((nx, ny))

                    area = len(comp_pixels)
                    if area < self.min_area:
                        continue

                    # Perimeter calculation
                    comp_mask = np.zeros((height, width), dtype=bool)
                    for px, py in comp_pixels:
                        comp_mask[py, px] = True

                    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
                    eroded = cv2.erode(comp_mask.astype(np.uint8), kernel, iterations=1)
                    perimeter = int(np.sum(comp_mask & (eroded == 0)))

                    circularity = (4.0 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
                    if circularity < self.min_circularity:
                        continue

                    domain_labels[comp_mask] = current_domain_id

                    comp_h = [h_arr[py, px] for px, py in comp_pixels]
                    comp_s = [s_arr[py, px] for px, py in comp_pixels]
                    comp_v = [v_arr[py, px] for px, py in comp_pixels]

                    avg_h = float(np.mean(comp_h))
                    avg_s = float(np.mean(comp_s))
                    avg_v = float(np.mean(comp_v))

                    r_mean, g_mean, b_mean = hsv_to_rgb(avg_h, avg_s, avg_v)
                    cie_x, cie_y = rgb_to_cie_xy(r_mean, g_mean, b_mean)

                    h_rad = math.radians(avg_h)
                    a_star = avg_s * math.cos(h_rad)
                    b_star = avg_s * math.sin(h_rad)

                    color_hex = f"#{r_mean:02x}{g_mean:02x}{b_mean:02x}"
                    color_cat = categorize_hue(avg_h)

                    mean_x = float(np.mean([px for px, py in comp_pixels]))
                    mean_y = float(np.mean([py for px, py in comp_pixels]))

                    features.append(DomainFeature(
                        id=current_domain_id,
                        area=area,
                        area_um2=area / (self.px_per_um ** 2),
                        perimeter=perimeter,
                        circularity=circularity,
                        avg_hue=avg_h,
                        avg_saturation=avg_s,
                        avg_value=avg_v,
                        cie_x=cie_x,
                        cie_y=cie_y,
                        a_star=a_star,
                        b_star=b_star,
                        color_rgb=(r_mean, g_mean, b_mean),
                        color_hex=color_hex,
                        color_category=color_cat,
                        center_x=mean_x,
                        center_y=mean_y
                    ))
                    current_domain_id += 1

        # -------------------------------------------------------------
        # Step 4: Render Segmented Image (Domain Mean Color + White Boundary)
        # -------------------------------------------------------------
        segmented_rgb = np.zeros((height, width, 3), dtype=np.uint8)

        # Fill domain mean colors
        for f in features:
            mask_f = (domain_labels == f.id)
            segmented_rgb[mask_f] = f.color_rgb

        # Find boundaries between different labeled domains or background
        # using gradient/Sobel boundary detection on the label map
        padded_labels = np.pad(domain_labels, pad_width=1, mode='edge')
        center = padded_labels[1:-1, 1:-1]
        top = padded_labels[:-2, 1:-1]
        bottom = padded_labels[2:, 1:-1]
        left = padded_labels[1:-1, :-2]
        right = padded_labels[1:-1, 2:]

        is_boundary = (
            (domain_labels != -1) &
            ((center != top) | (center != bottom) | (center != left) | (center != right))
        )

        # Draw boundaries in bright white
        segmented_rgb[is_boundary] = [255, 255, 255]

        return features, segmented_rgb, roi_mask_uint8


# =============================================================================
# 4. Publication-Grade Plotting & Visualizations
# =============================================================================

def set_publication_style():
    """Apply high-impact, clean journal style (Nature/Science aesthetic)."""
    plt.rcParams.update({
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'axes.linewidth': 1.2,
        'axes.edgecolor': '#000000',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight'
    })


def plot_single_analysis(
    original_rgb: np.ndarray,
    segmented_rgb: np.ndarray,
    features: List[DomainFeature],
    output_path: str,
    title: str = "Domain Analysis"
):
    """Save 3-panel figure showing Original, Segmentation, and Domain Area Histogram."""
    set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_rgb)
    axes[0].set_title("Polarized Microscope Image")
    axes[0].axis('off')

    axes[1].imshow(segmented_rgb)
    axes[1].set_title(f"Segmented Domains (N={len(features)})")
    axes[1].axis('off')

    if features:
        areas = [f.area_um2 for f in features]
        colors = [f.color_hex for f in features]
        axes[2].hist(areas, bins=20, color='#3b82f6', edgecolor='black', alpha=0.8)
        axes[2].set_xlabel("Domain Area (μm²)")
        axes[2].set_ylabel("Count")
        axes[2].set_title("Domain Size Distribution")
        axes[2].grid(True, linestyle='--', alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, "No domains detected", ha='center', va='center')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_batch_cie_drift(
    all_batch_features: List[Dict[str, Any]],
    output_path: str
):
    """
    Generate publication-standard CIE a* vs b* drift plot versus E7 concentration.
    Exact match to the web platform's CIE trend scatter plot.
    """
    if not all_batch_features:
        return

    set_publication_style()
    fig, ax = plt.subplots(figsize=(7, 7))

    for item in all_batch_features:
        ax.scatter(
            item['a_star'],
            item['b_star'],
            s=max(15, min(200, item.get('area_um2', 20))),
            c=item['color_hex'],
            edgecolors='black',
            linewidths=0.6,
            alpha=0.85
        )

    ax.set_xlim(-100, 100)
    ax.set_ylim(-100, 100)
    ax.set_xlabel("a* (Green → Red)", fontweight='bold', fontsize=12)
    ax.set_ylabel("b* (Blue → Yellow)", fontweight='bold', fontsize=12)
    ax.set_title("CIE Color Space Distribution vs E7 Concentration", fontweight='bold', fontsize=13)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.grid(True, linestyle=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# =============================================================================
# 5. CLI & Execution Entry Point
# =============================================================================

def extract_e7_from_name(filename: str) -> Optional[int]:
    """Parse E7 concentration number from filenames like '10E7_sample1.png'."""
    match = re.search(r"(\d+)\s*E7", filename, re.IGNORECASE)
    return int(match.group(1)) if match else None


def main():
    parser = argparse.ArgumentParser(
        description="Blue Phase Liquid Crystal Droplet Domain Analyzer (Python Engine)"
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input image file or directory")
    parser.add_argument("-o", "--output", default="./output", help="Output directory for CSVs and images")
    parser.add_argument("--px-per-um", type=float, required=True, help="Calibration scale (pixels per micrometer)")
    parser.add_argument("--k-clusters", type=int, default=5, help="Number of K-Means color clusters (default: 5)")
    parser.add_argument("--min-area", type=int, default=10, help="Minimum domain area in pixels (default: 10)")
    parser.add_argument("--min-circularity", type=float, default=0.2, help="Minimum circularity threshold 0-1 (default: 0.2)")
    parser.add_argument("--mask-ratio", type=float, default=0.96, help="Droplet circular mask ratio (default: 0.96)")
    parser.add_argument("--no-kmeans", action="store_true", help="Disable K-Means and use RGB Euclidean threshold")
    parser.add_argument("--color-threshold", type=float, default=30.0, help="Color distance threshold if k-means disabled")
    parser.add_argument("--plots", action="store_true", help="Generate publication-grade PNG charts")

    args = parser.parse_args()

    if not math.isfinite(args.px_per_um) or args.px_per_um <= 0:
        parser.error("--px-per-um must be a finite positive number")
    if not os.path.exists(args.input):
        parser.error("input path does not exist")
    os.makedirs(args.output, exist_ok=True)

    # Collect image files
    if os.path.isdir(args.input):
        valid_exts = ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp')
        image_paths = []
        for ext in valid_exts:
            image_paths.extend(glob.glob(os.path.join(args.input, ext)))
            image_paths.extend(glob.glob(os.path.join(args.input, ext.upper())))
        image_paths = sorted(list(set(image_paths)))
    else:
        image_paths = [args.input]

    if not image_paths:
        print(f"[Error] No valid images found at: {args.input}")
        sys.exit(1)

    print(f"\n=======================================================")
    print(f" Blue Phase Droplet Domain Analyzer (Python Local Engine)")
    print(f" Found {len(image_paths)} image(s) to process")
    print(f" Calibration: {args.px_per_um} px/µm | K-Means Clusters: {args.k_clusters}")
    print(f" Filter: Area >= {args.min_area} px | Circularity >= {args.min_circularity}")
    print(f"=======================================================\n")

    processor = DropletProcessor(
        color_threshold=args.color_threshold,
        min_area=args.min_area,
        min_circularity=args.min_circularity,
        circular_mask_ratio=args.mask_ratio,
        use_kmeans=not args.no_kmeans,
        k_clusters=args.k_clusters,
        px_per_um=args.px_per_um
    )

    batch_records: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(image_paths, 1):
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        e7_val = extract_e7_from_name(filename)

        print(f"[{idx}/{len(image_paths)}] Processing: {filename} (E7: {e7_val if e7_val is not None else 'N/A'})...")

        # Load image (BGR -> RGB)
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"  [Warning] Failed to read {filename}, skipping.")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Run segmentation
        features, segmented_rgb, roi_mask = processor.process_image(rgb, e7_count=e7_val)
        print(f"  -> Extracted {len(features)} valid domain(s)")

        # Save segmented image
        seg_out_path = os.path.join(args.output, f"{base_name}_segmented.png")
        cv2.imwrite(seg_out_path, cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2BGR))

        # Save single image features CSV
        single_csv_path = os.path.join(args.output, f"{base_name}_domains.csv")
        domain_rows = []
        for f in features:
            f_dict = asdict(f)
            f_dict['image_name'] = filename
            f_dict['e7_count'] = e7_val
            domain_rows.append(f_dict)
            batch_records.append(f_dict)

        if domain_rows:
            df_single = pd.DataFrame(domain_rows)
            df_single.to_csv(single_csv_path, index=False)

        # Optional single-image plot
        if args.plots:
            plot_path = os.path.join(args.output, f"{base_name}_analysis_plot.png")
            plot_single_analysis(rgb, segmented_rgb, features, plot_path)

    # Export master batch CSV
    if batch_records:
        batch_csv_path = os.path.join(args.output, "batch_analysis_results.csv")
        df_batch = pd.DataFrame(batch_records)
        df_batch.to_csv(batch_csv_path, index=False)
        print(f"\n[Success] Batch CSV saved to: {batch_csv_path}")

        # Export batch CIE drift plot
        if args.plots:
            drift_plot_path = os.path.join(args.output, "batch_cie_drift_plot.png")
            plot_batch_cie_drift(batch_records, drift_plot_path)
            print(f"[Success] Batch CIE trend plot saved to: {drift_plot_path}")

    print("\nProcessing complete! All results saved in:", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
