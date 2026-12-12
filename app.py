"""AI Pathology Assistant - Streamlit user interface.

All analysis code lives in the `pathology` package; this file only handles the UI.
Every number shown comes from a model output or a direct pixel measurement.
"""
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pathology.imaging import ImageLoadError, heat_overlay, load_rgb
from pathology.inference import classify_with_gradcam, scan_tissue, segment
from pathology.models import (
    ABNORMAL_CELL_IDX, CELL_CATEGORY, CELL_CLASSES, DEVICE, TISSUE_CLASSES, TUMOUR_IDX,
    load_cell_model, load_seg_model, load_tissue_model,
)
from pathology.morphology import measure
from pathology.stain import he_probability

st.set_page_config(page_title="AI Pathology Assistant", page_icon="🔬", layout="wide")

st.markdown(
    """
<style>
.gwrap{position:relative;width:150px;height:150px;margin:6px auto 4px}
.ring{position:absolute;inset:0;border-radius:50%;
  background:conic-gradient(var(--c) calc(var(--p)*1%), rgba(128,128,128,.22) 0);
  -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 15px),#000 calc(100% - 14px));
  mask:radial-gradient(farthest-side,transparent calc(100% - 15px),#000 calc(100% - 14px))}
.gval{position:absolute;inset:0;display:grid;place-items:center;font-size:30px;font-weight:700;color:var(--c)}
.glabel{text-align:center;font-weight:600;color:var(--c);margin-bottom:2px}
.gsub{text-align:center;font-size:13px;opacity:.75}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:13px;font-weight:600;
  border:1px solid var(--c);color:var(--c)}
</style>
""",
    unsafe_allow_html=True,
)

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
RED, AMBER, GREEN = "#e5484d", "#f5a524", "#30a46c"


# ---------------------------------------------------------------- models & cached analysis
@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return {"cell": load_cell_model(), "tissue": load_tissue_model(), "seg": load_seg_model()}


@st.cache_data(max_entries=24, show_spinner=False)
def decode(data: bytes) -> np.ndarray:
    return load_rgb(data)


@st.cache_data(max_entries=24, show_spinner=False)
def run_classify(kind: str, data: bytes):
    rgb = decode(data)
    return classify_with_gradcam(get_models()[kind], rgb), measure(rgb), he_probability(rgb)


@st.cache_data(max_entries=12, show_spinner=False)
def run_scan(data: bytes, patch: int, threshold: float):
    rgb = decode(data)
    return scan_tissue(get_models()["tissue"], rgb, patch=patch, threshold=threshold), he_probability(rgb)


@st.cache_data(max_entries=12, show_spinner=False)
def run_segment(data: bytes, threshold: float):
    rgb = decode(data)
    return segment(get_models()["seg"], rgb, threshold=threshold), he_probability(rgb)


# ---------------------------------------------------------------- small UI helpers
def gauge(pct: float, label: str, sub: str, colour: str):
    st.markdown(
        f"""<div style="--p:{pct:.1f};--c:{colour}">
        <div class="gwrap"><div class="ring"></div><div class="gval">{pct:.1f}%</div></div>
        <div class="glabel">{label}</div><div class="gsub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def badge(text: str, colour: str) -> str:
    return f'<span class="badge" style="--c:{colour}">{text}</span>'


def prob_table(classes, probs, extra=None):
    df = pd.DataFrame({"Class": classes, "Probability": probs.astype(float) * 100})
    if extra:
        df.insert(1, extra[0], [extra[1][c] for c in classes])
    df = df.sort_values("Probability", ascending=False)
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={"Probability": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)},
    )


def upload(label: str, key: str):
    file = st.file_uploader(label, type=IMAGE_TYPES, key=key)
    if file is None:
        return None, None
    data = file.getvalue()
    try:
        decode(data)
    except ImageLoadError as exc:
        st.error(f"⚠️ {exc}")
        return None, None
    return file.name, data


def morphology_section(m):
    st.markdown("#### 🔬 Measured morphology")
    st.caption(
        "Measured directly from the pixels (Otsu threshold on stained pixels, connected objects). "
        "These are measurements to support review, not a diagnosis."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dark objects", f"{m.object_count}")
    c2.metric("Mean object area", f"{m.mean_area_px:,.0f} px")
    c3.metric("Mean circularity", f"{m.mean_circularity:.2f}", help="4π·area/perimeter²; 1.00 = perfect circle")
    c4.metric("Dark area / stained", f"{m.dark_area_fraction * 100:.1f}%")
    c5.metric("Largest object / stained", f"{m.largest_object_ratio * 100:.1f}%",
              help="For a single-cell crop this approximates the nucleus-to-cell (N:C) area ratio.")
    with st.expander("Show measured objects"):
        st.image(m.outlined, caption="Objects included in the measurements (outlined in cyan)", width=420)


def report_text(title, name, lines):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body = "\n".join(f"- {line}" for line in lines)
    return (f"# {title}\n\nFile: {name}\nGenerated: {ts}\n\n{body}\n\n"
            "Research/education use only. Not a medical device; findings must be reviewed by a qualified pathologist.\n")


# ---------------------------------------------------------------- result views
def show_cell(name, data, key="cell"):
    with st.spinner("Analysing cell image..."):
        cls, morph, he = run_classify("cell", data)
    rgb = decode(data)
    if he > 0.8:
        st.warning(f"This looks like an **H&E tissue** image (stain detector: {he * 100:.0f}% H&E). "
                   "The cell model was trained on Pap-smear cell crops, so this result is unreliable — "
                   "try the **Tissue** or **Patch scanner** tab.")
    if max(rgb.shape[:2]) > 600:
        st.info("The cell model was trained on **single-cell crops** (~100–300 px). For a field with many "
                "cells, crop one cell for the most reliable result.")

    label = CELL_CLASSES[cls.pred]
    category = CELL_CATEGORY[label]
    p_abn = float(cls.probs[ABNORMAL_CELL_IDX].sum())
    colour = RED if p_abn >= 0.5 else (AMBER if p_abn >= 0.2 else GREEN)
    verdict = "Abnormal pattern" if p_abn >= 0.5 else ("Uncertain" if p_abn >= 0.2 else "Normal / benign pattern")
    cat_colour = {"Abnormal": RED, "Benign": AMBER, "Normal": GREEN}[category]

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(f"### {label} &nbsp; {badge(category, cat_colour)}", unsafe_allow_html=True)
        st.write(f"Model probability: **{cls.probs[cls.pred] * 100:.1f}%**")
        if cls.probs[cls.pred] < 0.6:
            st.caption("⚠️ Low confidence — the model is unsure between several classes.")
        gauge(p_abn * 100, verdict, "Probability of an abnormal class<br>(Dyskeratotic + Koilocytotic)", colour)
    with right:
        st.markdown("**Class probabilities**")
        prob_table(CELL_CLASSES, cls.probs, ("SIPaKMeD group", CELL_CATEGORY))

    st.markdown("#### 🧠 Where the model looked (Grad-CAM)")
    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Original", width="stretch")
    c2.image(cls.heatmap, caption=f"Grad-CAM for “{label}” (red = most influential)", width="stretch")
    c3.image(cls.overlay, caption="Overlay", width="stretch")

    morphology_section(morph)
    lines = [f"Predicted class: {label} ({category}) — {cls.probs[cls.pred] * 100:.1f}%",
             f"Abnormal-class probability: {p_abn * 100:.1f}% → {verdict}"]
    lines += [f"P({c}) = {p * 100:.1f}%" for c, p in zip(CELL_CLASSES, cls.probs)]
    lines += [f"Dark objects: {morph.object_count}", f"Mean object area: {morph.mean_area_px:.0f} px",
              f"Mean circularity: {morph.mean_circularity:.2f}",
              f"Largest object / stained area: {morph.largest_object_ratio * 100:.1f}%"]
    st.download_button("⬇️ Download report", report_text("Cell analysis report", name, lines),
                       file_name=f"{name.rsplit('.', 1)[0]}_cell_report.md", key=f"dl_{key}")


def show_tissue(name, data, key="tissue"):
    with st.spinner("Analysing tissue image..."):
        cls, morph, he = run_classify("tissue", data)
    rgb = decode(data)
    if he < 0.2:
        st.warning(f"This looks like a **Pap-smear cell** image (stain detector: {(1 - he) * 100:.0f}% Pap). "
                   "The tissue model was trained on H&E lymph-node patches — try the **Cell** tab.")
    if max(rgb.shape[:2]) > 300:
        st.info("The tissue model was trained on **96 × 96 px** PatchCamelyon patches. For a larger image, the "
                "**Patch scanner** tab analyses it window by window, which is more reliable.")

    p_t = float(cls.probs[TUMOUR_IDX])
    colour = RED if p_t >= 0.5 else (AMBER if p_t >= 0.2 else GREEN)
    verdict = "Tumour suspected" if p_t >= 0.5 else ("Uncertain" if p_t >= 0.2 else "No tumour detected")
    label = TISSUE_CLASSES[cls.pred]

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(f"### {label}")
        st.write(f"Model probability: **{cls.probs[cls.pred] * 100:.1f}%**")
        gauge(p_t * 100, verdict, "Probability of metastatic tumour tissue", colour)
    with right:
        st.markdown("**Class probabilities**")
        prob_table(TISSUE_CLASSES, cls.probs)

    st.markdown("#### 🧠 Where the model looked (Grad-CAM)")
    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Original", width="stretch")
    c2.image(cls.heatmap, caption=f"Grad-CAM for “{label}” (red = most influential)", width="stretch")
    c3.image(cls.overlay, caption="Overlay", width="stretch")

    morphology_section(morph)
    lines = [f"Prediction: {label} — {cls.probs[cls.pred] * 100:.1f}%",
             f"Tumour probability: {p_t * 100:.1f}% → {verdict}",
             f"Dark objects: {morph.object_count}", f"Mean object area: {morph.mean_area_px:.0f} px",
             f"Dark area / stained area: {morph.dark_area_fraction * 100:.1f}%"]
    st.download_button("⬇️ Download report", report_text("Tissue analysis report", name, lines),
                       file_name=f"{name.rsplit('.', 1)[0]}_tissue_report.md", key=f"dl_{key}")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🔬 AI Pathology Assistant")
    st.caption("Deep-learning decision support for cytology and histopathology images.")
    st.markdown("### Models and measured accuracy")
    st.markdown(
        "- **Cell type** — ResNet-18 on SIPaKMeD: **97.8%** accuracy on 500 labelled test cells\n"
        "- **Tumour patch** — ResNet-18 on PatchCamelyon: **87.5%** accuracy, AUC 0.94 on 64 sample tiles\n"
        "- **Tumour region** — U-Net on SICAPv2: not yet validated"
    )
    st.caption("Measured on public labelled images. See the README for details and caveats.")
    st.markdown("### How to read results")
    st.markdown(
        "- **Probabilities** are the model's softmax outputs.\n"
        "- **Grad-CAM** shows which regions drove the prediction.\n"
        "- **Morphology** values are measured from pixels, not predicted."
    )
    st.caption(f"Running on: {'GPU' if DEVICE.type == 'cuda' else 'CPU'}")

# ---------------------------------------------------------------- header
st.title("AI Pathology Assistant")
st.info(
    "**Research and education tool — not a medical device.** Results are model estimates and must be "
    "reviewed by a qualified pathologist. Do not upload identifiable patient data.",
    icon="⚕️",
)

get_models()  # load once up front so the first analysis is fast

tab_cell, tab_tissue, tab_auto, tab_seg, tab_scan = st.tabs([
    "🧫 Cell analysis", "🧬 Tissue analysis", "🤖 Auto detect", "🎯 Tumour segmentation", "🔍 Patch scanner",
])

with tab_cell:
    st.subheader("Cervical cell classification (SIPaKMeD)")
    st.caption("Upload a single Pap-smear cell crop. Classes: Dyskeratotic, Koilocytotic (abnormal), "
               "Metaplastic (benign), Parabasal, Superficial-Intermediate (normal).")
    name, data = upload("Upload a cell image", "up_cell")
    if data:
        show_cell(name, data)

with tab_tissue:
    st.subheader("Tumour detection in tissue patches (PatchCamelyon)")
    st.caption("Upload an H&E-stained lymph-node patch (PCam tiles are 96 × 96 px). "
               "The model estimates whether metastatic tumour tissue is present.")
    name, data = upload("Upload a tissue patch", "up_tissue")
    if data:
        show_tissue(name, data)

with tab_auto:
    st.subheader("Automatic image-type detection")
    st.caption("A stain-colour detector (trained on real Pap and H&E images, 91–98% cross-validated accuracy) "
               "decides which model to use. You can override it.")
    name, data = upload("Upload any cell or tissue image", "up_auto")
    if data:
        he = he_probability(decode(data))
        detected = "tissue" if he >= 0.5 else "cell"
        st.markdown(
            f"Detected: **{'H&E tissue' if detected == 'tissue' else 'Pap-smear cell'}** "
            f"(H&E probability {he * 100:.0f}%, Pap probability {(1 - he) * 100:.0f}%)"
        )
        choice = st.radio("Model to use", ["Automatic", "Cell model", "Tissue model"], horizontal=True, key="auto_choice")
        kind = detected if choice == "Automatic" else ("cell" if choice == "Cell model" else "tissue")
        st.divider()
        (show_cell if kind == "cell" else show_tissue)(name, data, key="auto")

with tab_seg:
    st.subheader("Tumour region segmentation (SICAPv2 U-Net)")
    st.caption("Pixel-level tumour map for H&E prostate tissue. Large images are processed in 512 px tiles.")
    st.warning("This segmentation model has not been validated in this app. Use the map only as a visual aid.",
               icon="⚠️")
    thr = st.slider("Probability threshold", 0.30, 0.90, 0.50, 0.05, key="seg_thr",
                    help="Pixels with tumour probability above this value are marked.")
    name, data = upload("Upload an H&E tissue image", "up_seg")
    if data:
        with st.spinner("Segmenting..."):
            seg, he = run_segment(data, thr)
        if he < 0.2:
            st.warning("This looks like a Pap-smear cell image; the segmentation model expects H&E tissue.")
        n_regions = int(cv2.connectedComponents(seg.mask.astype(np.uint8))[0] - 1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Tumour area (of tissue)", f"{seg.tumour_frac_tissue * 100:.1f}%")
        c2.metric("Tumour area (of image)", f"{seg.tumour_frac_image * 100:.1f}%")
        c3.metric("Separate regions", f"{n_regions}")
        if seg.tumour_frac_tissue < 0.005:
            st.success("No tumour region above the threshold was found.")
        elif seg.tumour_frac_tissue < 0.10:
            st.info("Small, localised regions above the threshold — review the highlighted areas.")
        elif seg.tumour_frac_tissue < 0.30:
            st.warning("Moderate area above the threshold — review the highlighted areas.")
        else:
            st.error("Large area above the threshold — review the highlighted areas.")
        i1, i2, i3 = st.columns(3)
        i1.image(seg.image, caption="Original", width="stretch")
        i2.image(seg.heatmap, caption="Tumour probability (red = high)", width="stretch")
        i3.image(seg.overlay, caption=f"Regions above {thr:.2f} (red, yellow outline)", width="stretch")

with tab_scan:
    st.subheader("Patch scanner (sliding-window tumour detection)")
    st.caption("Slides the PCam tumour model across a larger H&E image, one window at a time, and highlights "
               "windows above the threshold. Background (unstained) windows are skipped.")
    c1, c2 = st.columns(2)
    patch = c1.select_slider("Window size (px)", options=[64, 96, 128, 192, 256], value=96, key="scan_patch",
                             help="PCam patches are 96 px at ~10× magnification. Match this to your image's scale.")
    sthr = c2.slider("Tumour probability threshold", 0.30, 0.95, 0.50, 0.05, key="scan_thr")
    name, data = upload("Upload an H&E image to scan", "up_scan")
    if data:
        with st.spinner("Scanning windows..."):
            scan, he = run_scan(data, patch, sthr)
        if he < 0.2:
            st.warning("This looks like a Pap-smear cell image; the scanner uses the H&E tissue model.")
        if scan.scale < 1:
            st.info(f"Large image: scanned at {scan.scale * 100:.0f}% size to keep analysis fast.")
        probs = np.array([b[3] for b in scan.boxes]) if scan.boxes else np.array([])
        flagged = int((probs >= sthr).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tissue windows scanned", f"{len(scan.boxes)}")
        m2.metric("Flagged windows", f"{flagged}")
        m3.metric("Flagged share", f"{(flagged / len(probs) * 100) if len(probs) else 0:.1f}%")
        m4.metric("Highest tumour probability", f"{probs.max() * 100:.1f}%" if len(probs) else "—")
        if not len(probs):
            st.info("No stained tissue found to scan.")
        elif flagged == 0:
            st.success("No window exceeded the tumour threshold.")
        else:
            st.warning(f"{flagged} of {len(probs)} tissue windows exceeded the threshold — review the red boxes.")
        pm = np.nan_to_num(scan.prob_map, nan=0.0)
        _, prob_overlay = heat_overlay(scan.image, pm, alpha=0.5)
        i1, i2 = st.columns(2)
        i1.image(scan.annotated, caption="Red = above threshold, green = below", width="stretch")
        i2.image(prob_overlay, caption="Tumour probability map (red = high)", width="stretch")
