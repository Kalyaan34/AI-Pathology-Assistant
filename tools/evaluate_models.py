"""Reproduce the accuracy figures shown in the app and README.

Usage:
  python tools/evaluate_models.py --sipakmed PATH/TO/sipakmed  --pcam-grid PATH/TO/pcam.jpg

--sipakmed   folder containing Test/im_<Class>/*.bmp  (e.g. a clone of github.com/ipi8/sipakmed)
--pcam-grid  pcam.jpg from github.com/basveeling/pcam (64 PCam tiles; a green square marks tumour)
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathology.models import CELL_CLASSES, TO_TENSOR, TUMOUR_IDX, load_cell_model, load_tissue_model  # noqa: E402


def eval_sipakmed(root):
    model = load_cell_model()
    files = sorted(glob.glob(os.path.join(root, "Test", "im_*", "*.bmp")))
    if not files:
        sys.exit(f"No images found under {root}/Test/im_*/")
    y = np.array([CELL_CLASSES.index(os.path.basename(os.path.dirname(f))[3:]) for f in files])
    preds = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([TO_TENSOR(Image.open(f).convert("RGB")) for f in files[i:i + 64]])
            preds.extend(model(x).argmax(1).tolist())
    preds = np.array(preds)
    print(f"SIPaKMeD: {len(files)} images, accuracy {(preds == y).mean() * 100:.1f}%")
    cm = np.zeros((5, 5), int)
    for a, b in zip(y, preds):
        cm[a, b] += 1
    print("Confusion matrix (rows = true, cols = predicted):", *CELL_CLASSES, sep="\n  ")
    print(cm)


def eval_pcam_grid(path):
    model = load_tissue_model()
    g = np.array(Image.open(path).convert("RGB")).astype(int)
    tiles, labels = [], []
    for r in range(g.shape[0] // 100):
        for c in range(g.shape[1] // 100):
            t = g[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100]
            gm = t[:, :, 1] - t[:, :, 0]
            ring = np.concatenate([gm[25:75, 15:25].ravel(), gm[25:75, 75:85].ravel()]).mean()
            labels.append(int(gm[38:62, 38:62].mean() - ring > 30))
            tiles.append(t[2:98, 2:98].astype(np.uint8))
    with torch.no_grad():
        x = torch.stack([TO_TENSOR(Image.fromarray(t)) for t in tiles])
        p = torch.softmax(model(x), 1)[:, TUMOUR_IDX].numpy()
    y = np.array(labels)
    auc = np.mean([a > b for a in p[y == 1] for b in p[y == 0]])
    print(f"PCam grid: {len(y)} tiles ({y.sum()} tumour), accuracy {((p >= 0.5) == y).mean() * 100:.1f}%, AUC {auc:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sipakmed")
    ap.add_argument("--pcam-grid")
    a = ap.parse_args()
    if not (a.sipakmed or a.pcam_grid):
        ap.error("give --sipakmed and/or --pcam-grid")
    if a.sipakmed:
        eval_sipakmed(a.sipakmed)
    if a.pcam_grid:
        eval_pcam_grid(a.pcam_grid)
