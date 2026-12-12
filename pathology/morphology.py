"""Measured (not model-predicted) morphology of dark, nucleus-like objects.

All numbers come directly from the pixels: Otsu thresholding of stained pixels finds
the darker (haematoxylin-rich) objects, small specks are removed, and each connected
object is measured. These are image measurements to support review, not diagnoses.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import limit_size, stained_mask


@dataclass
class Morphology:
    object_count: int
    mean_area_px: float          # in pixels of the uploaded image
    mean_circularity: float      # 4*pi*area/perimeter^2 (1.0 = perfect circle)
    dark_area_fraction: float    # dark-object area / stained area
    largest_object_ratio: float  # largest object / stained area (~N:C ratio for single-cell crops)
    stain_darkness: float        # 1 - mean brightness of stained pixels (0..1)
    outlined: np.ndarray         # image with measured objects outlined


def measure(rgb: np.ndarray) -> Morphology:
    img, scale = limit_size(rgb, 768)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    stain = stained_mask(img)
    if stain.sum() < 50:
        stain = np.ones_like(stain)

    t, _ = cv2.threshold(gray[stain].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((gray <= t) & stain).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    min_area = max(12.0, 0.0001 * img.shape[0] * img.shape[1])
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas, circ, keep = [], [], []
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        per = cv2.arcLength(c, True)
        areas.append(a)
        circ.append(min(1.0, 4 * np.pi * a / (per * per)) if per > 0 else 0.0)
        keep.append(c)

    stained_px = float(stain.sum())
    outlined = img.copy()
    cv2.drawContours(outlined, keep, -1, (0, 220, 255), max(1, round(max(img.shape[:2]) / 400)))
    px_to_orig = 1.0 / (scale * scale)
    return Morphology(
        object_count=len(areas),
        mean_area_px=float(np.mean(areas) * px_to_orig) if areas else 0.0,
        mean_circularity=float(np.mean(circ)) if circ else 0.0,
        dark_area_fraction=float(sum(areas) / stained_px),
        largest_object_ratio=float(max(areas) / stained_px) if areas else 0.0,
        stain_darkness=float(1 - gray[stain].mean() / 255),
        outlined=outlined,
    )
