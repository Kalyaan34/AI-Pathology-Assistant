"""Regression tests for the analysis pipeline. Run with:  python -m pytest -q"""
import io

import numpy as np
import pytest
from PIL import Image

from pathology.imaging import ImageLoadError, heat_overlay, load_rgb
from pathology.inference import classify_with_gradcam, scan_tissue, segment
from pathology.models import CELL_CLASSES, load_cell_model, load_seg_model, load_tissue_model
from pathology.morphology import measure
from pathology.stain import he_probability


@pytest.fixture(scope="module")
def models():
    return load_cell_model(), load_tissue_model(), load_seg_model()


def tissue_like(size=288, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (225, 160, 205), np.uint8)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(size // 3):
        cy, cx, r = rng.integers(0, size, 2).tolist() + [int(rng.integers(4, 10))]
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = (110, 50, 140)
    return img


def test_classifier_outputs_are_probabilities(models):
    res = classify_with_gradcam(models[0], tissue_like())
    assert res.probs.shape == (len(CELL_CLASSES),)
    assert abs(res.probs.sum() - 1) < 1e-5
    assert 0 <= res.cam.min() and res.cam.max() <= 1


def test_gradcam_leaves_no_hooks(models):
    for _ in range(3):
        classify_with_gradcam(models[0], tissue_like())
    for module in models[0].modules():
        assert not module._forward_hooks and not module._backward_hooks


def test_overlay_never_wraps_around():
    bright = np.full((64, 64, 3), 250, np.uint8)
    heat, overlay = heat_overlay(bright, np.ones((7, 7)))
    # JET at 1.0 is dark red in RGB: red channel high, blue low (checks BGR->RGB conversion)
    assert heat[..., 0].mean() > 100 and heat[..., 2].mean() < 50
    # blending 250 with red must stay bright in the red channel, not wrap to a small number
    assert overlay[..., 0].min() > 150  # 0.55*250 + 0.45*128 = 195; the old bug wrapped to ~45


def test_scanner_skips_background(models):
    white = np.full((300, 300, 3), 245, np.uint8)
    res = scan_tissue(models[1], white)
    assert res.boxes == [] and res.skipped > 0


def test_scanner_reports_probabilities(models):
    res = scan_tissue(models[1], tissue_like(384))
    assert res.boxes and all(0 <= b[3] <= 1 for b in res.boxes)


def test_segmentation_blank_is_empty(models):
    res = segment(models[2], np.full((256, 256, 3), 245, np.uint8))
    assert res.tumour_frac_tissue == 0.0


def test_morphology_counts_objects():
    img = np.full((200, 200, 3), (230, 170, 210), np.uint8)
    for cx in (50, 150):
        img[40:60, cx - 10:cx + 10] = (90, 40, 120)
    m = measure(img)
    assert m.object_count == 2
    assert 300 < m.mean_area_px < 500


def test_stain_detector_on_colours():
    assert he_probability(tissue_like()) > 0.5
    pap = np.full((120, 120, 3), (150, 205, 210), np.uint8)  # blue-green Pap cytoplasm
    pap[45:75, 45:75] = (60, 70, 120)
    assert he_probability(pap) < 0.5


def test_loader_handles_formats_and_rejects_garbage():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 4), np.uint8)).save(buf, format="PNG")
    assert load_rgb(buf.getvalue()).shape == (32, 32, 3)
    buf = io.BytesIO()
    Image.fromarray((np.arange(1024).reshape(32, 32) * 60).astype(np.uint16)).save(buf, format="TIFF")
    assert load_rgb(buf.getvalue()).dtype == np.uint8
    with pytest.raises(ImageLoadError):
        load_rgb(b"not an image")
