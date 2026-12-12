"""Classification with Grad-CAM, sliding-window tumour scanning and segmentation."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .imaging import heat_overlay, limit_size, stained_mask
from .models import DEVICE, INPUT_SIZE, TO_TENSOR, TUMOUR_IDX


@dataclass
class Classification:
    probs: np.ndarray        # softmax probabilities, one per class
    pred: int                # index of the most likely class
    cam: np.ndarray          # Grad-CAM map in [0, 1] (7x7 upsampled to image size on display)
    heatmap: np.ndarray      # RGB colour map of the CAM
    overlay: np.ndarray      # CAM blended over the input image


def classify_with_gradcam(model: nn.Module, rgb: np.ndarray) -> Classification:
    """Run a ResNet-18 classifier and compute Grad-CAM for the predicted class.

    Grad-CAM is computed with torch.autograd.grad on the layer-4 feature map rather than
    with module hooks, so nothing is attached to the shared (cached) model and concurrent
    users cannot interfere with each other.
    """
    x = TO_TENSOR(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    with torch.enable_grad():
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        h = model.layer3(model.layer2(model.layer1(h)))
        feat = model.layer4(h)
        logits = model.fc(torch.flatten(model.avgpool(feat), 1))
        probs = F.softmax(logits, dim=1)[0]
        pred = int(probs.argmax())
        grad = torch.autograd.grad(logits[0, pred], feat)[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feat).sum(dim=1))[0].detach().cpu().numpy()
    cam = cam / cam.max() if cam.max() > 1e-8 else np.zeros_like(cam)

    shown, _ = limit_size(rgb, 512)
    heatmap, overlay = heat_overlay(shown, cam)
    return Classification(probs.detach().cpu().numpy(), pred, cam, heatmap, overlay)


@dataclass
class ScanResult:
    image: np.ndarray        # (possibly downscaled) image that was scanned
    scale: float             # scale applied to the upload before scanning
    patch: int               # window size in pixels of `image`
    boxes: list              # (x, y, size, p_tumour) for every tissue window scanned
    skipped: int             # background windows not scanned
    prob_map: np.ndarray     # per-pixel tumour probability (NaN = background)
    annotated: np.ndarray    # image with windows outlined


def scan_tissue(model: nn.Module, rgb: np.ndarray, patch: int = 96, max_windows: int = 400,
                threshold: float = 0.5, batch: int = 32) -> ScanResult:
    """Slide the PCam tumour classifier over an H&E image.

    PCam patches are 96x96 px, so windows default to 96 px at the uploaded resolution;
    each window is resized to 224 exactly as in training. Background windows (mostly
    unstained glass) are skipped. Very large images are downscaled so at most
    `max_windows` windows are evaluated.
    """
    h, w = rgb.shape[:2]
    n = max(1, h // patch) * max(1, w // patch)
    scale = min(1.0, (max_windows / n) ** 0.5)
    img = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    h, w = img.shape[:2]
    p = min(patch, h, w)

    def starts(length):
        s = list(range(0, length - p + 1, p))
        if s[-1] != length - p:
            s.append(length - p)  # cover the right / bottom edge
        return s

    stain = stained_mask(img)
    windows, skipped = [], 0
    for y in starts(h):
        for x in starts(w):
            if stain[y:y + p, x:x + p].mean() < 0.25:
                skipped += 1
            else:
                windows.append((x, y))

    probs = []
    with torch.no_grad():
        for i in range(0, len(windows), batch):
            xb = torch.stack([TO_TENSOR(Image.fromarray(img[y:y + p, x:x + p])) for x, y in windows[i:i + batch]])
            probs.extend(F.softmax(model(xb.to(DEVICE)), dim=1)[:, TUMOUR_IDX].cpu().tolist())

    prob_sum = np.zeros((h, w), np.float32)
    count = np.zeros((h, w), np.float32)
    annotated = img.copy()
    t = max(1, round(max(h, w) / 300))
    boxes = []
    for (x, y), pt in zip(windows, probs):
        boxes.append((x, y, p, pt))
        prob_sum[y:y + p, x:x + p] += pt
        count[y:y + p, x:x + p] += 1
    for x, y, s, pt in sorted(boxes, key=lambda b: b[3]):  # draw flagged boxes last (on top)
        colour = (220, 30, 30) if pt >= threshold else (40, 170, 80)
        cv2.rectangle(annotated, (x, y), (x + s - 1, y + s - 1), colour, t if pt >= threshold else max(1, t // 2))
    prob_map = np.where(count > 0, prob_sum / np.maximum(count, 1), np.nan)
    return ScanResult(img, scale, p, boxes, skipped, prob_map, annotated)


@dataclass
class Segmentation:
    image: np.ndarray
    prob: np.ndarray         # per-pixel tumour probability at `image` resolution
    mask: np.ndarray         # bool mask after threshold + small-speckle removal
    tumour_frac_tissue: float
    tumour_frac_image: float
    overlay: np.ndarray
    heatmap: np.ndarray


def _seg_tile(model: nn.Module, tile: np.ndarray) -> np.ndarray:
    x = cv2.resize(tile, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    t = torch.tensor(x / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p = model(t)[0, 0].cpu().numpy()
    return cv2.resize(p, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_LINEAR)


def segment(model: nn.Module, rgb: np.ndarray, threshold: float = 0.5, tile: int = 512) -> Segmentation:
    """Tumour segmentation with the SICAPv2 U-Net.

    Images up to ~1.5 tiles are processed in one pass at 224x224 (as in training);
    larger images are processed in 512 px tiles (the SICAPv2 patch size) and stitched.
    """
    img, _ = limit_size(rgb, 2048)
    h, w = img.shape[:2]
    if max(h, w) <= tile * 1.5:
        prob = _seg_tile(model, img)
    else:
        prob = np.zeros((h, w), np.float32)
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                prob[y:y + tile, x:x + tile] = _seg_tile(model, img[y:y + tile, x:x + tile])

    mask = (prob > threshold).astype(np.uint8)
    k = max(3, round(min(h, w) / 112) | 1)  # remove isolated pixels (~2 px at model scale)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)

    tissue = stained_mask(img)
    frac_tissue = float((mask & tissue).sum() / max(tissue.sum(), 1))
    frac_image = float(mask.mean())

    overlay = img.copy()
    red = np.zeros_like(img)
    red[:, :, 0] = 255
    overlay[mask] = cv2.addWeighted(img, 0.55, red, 0.45, 0)[mask]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 0), max(1, round(max(h, w) / 400)))
    heatmap, _ = heat_overlay(img, prob)
    return Segmentation(img, prob, mask, frac_tissue, frac_image, overlay, heatmap)
