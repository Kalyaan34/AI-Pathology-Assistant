# 🔬 AI Pathology Assistant

A deep-learning decision-support tool for cytology and histopathology images. It classifies
cervical (Pap-smear) cells, detects tumour tissue in H&E patches, scans larger images window by
window, segments tumour regions, and explains each prediction with Grad-CAM.

**Live demo:** https://ai-pathology-assistant-69aigvs7hx96pyw8bfv2gf.streamlit.app/

> ⚠️ **Research and education use only — not a medical device.** All outputs are model estimates
> and must be reviewed by a qualified pathologist. Do not upload identifiable patient data.

---

## Features

| Tab | What it does | Model |
|---|---|---|
| 🧫 **Cell analysis** | Classifies a single Pap-smear cell into 5 SIPaKMeD classes, shows every class probability, the probability of an abnormal class, Grad-CAM, and measured morphology | ResNet-18 (SIPaKMeD) |
| 🧬 **Tissue analysis** | Estimates the probability that an H&E lymph-node patch contains metastatic tumour | ResNet-18 (PatchCamelyon) |
| 🤖 **Auto detect** | Identifies the stain (Pap vs H&E) from colour and routes the image to the right model; you can override it | Colour classifier + the above |
| 🎯 **Tumour segmentation** | Pixel-level tumour probability map, regions above an adjustable threshold, and tumour area as a share of tissue | U-Net (SICAPv2) |
| 🔍 **Patch scanner** | Slides the tumour model across a larger H&E image in 96 px windows (the PCam patch size), skips background, and highlights windows above the threshold | ResNet-18 (PatchCamelyon) |

Every result can be downloaded as a short report.

### Every number is real
- **Probabilities** are the models' softmax outputs. The cell "abnormal probability" is
  P(Dyskeratotic) + P(Koilocytotic), the two classes SIPaKMeD groups as abnormal. The tissue gauge is
  P(tumour).
- **Grad-CAM** is computed for the predicted class from the layer-4 feature maps.
- **Morphology** (object count, mean area, circularity, dark-area share, largest-object ratio) is
  measured directly from pixels using Otsu thresholding of stained pixels. You can view the measured
  objects in the app.
- **Patch scanner** and **segmentation** percentages are counts of windows or pixels above the threshold you choose.

## Measured performance

Measured with [`tools/evaluate_models.py`](tools/evaluate_models.py) on public labelled images:

| Model | Test data | Result |
|---|---|---|
| Cell classifier | 500 SIPaKMeD test cells (100 per class), from [ipi8/sipakmed](https://github.com/ipi8/sipakmed) | **97.8% accuracy** |
| Tissue classifier | 64 PatchCamelyon sample tiles, from [basveeling/pcam](https://github.com/basveeling/pcam) `pcam.jpg` | **87.5% accuracy, AUC 0.94** |
| Stain detector | Same images, grouped 5-fold cross-validation | 91.0% of Pap and 98.4% of H&E images correct |
| Segmentation U-Net | — | Not yet validated (no SICAPv2 ground truth evaluated) |

**Caveats:** this SIPaKMeD split may not match the split the model was trained on, so some test
images could have been seen during training, which would inflate accuracy. The PCam grid is small,
and its tumour tiles carry a faint green marker. Treat these as sanity checks, not clinical validation.

<details>
<summary>SIPaKMeD confusion matrix</summary>

| True ↓ / Predicted → | Dysk. | Koil. | Metap. | Parab. | Sup.-Int. |
|---|---|---|---|---|---|
| Dyskeratotic | 99 | 1 | 0 | 0 | 0 |
| Koilocytotic | 2 | 97 | 0 | 0 | 1 |
| Metaplastic | 0 | 0 | 95 | 0 | 5 |
| Parabasal | 0 | 0 | 0 | 100 | 0 |
| Superficial-Intermediate | 0 | 2 | 0 | 0 | 98 |
</details>

### Preprocessing (verified)
The classifiers were trained on images resized to 224 × 224 and scaled to [0, 1] **without**
ImageNet normalisation. The first-layer BatchNorm statistics match un-normalised input (correlation
0.999), and accuracy collapses with ImageNet normalisation (SIPaKMeD 61.2%, PCam 39.1%). The app
uses the matching preprocessing everywhere.

## Screenshots

| Cell analysis | Tissue analysis |
|---|---|
| ![Cell analysis](docs/screenshots/cell_analysis.png) | ![Tissue analysis](docs/screenshots/tissue_analysis.png) |
| **Tumour segmentation** | **Patch scanner** |
| ![Tumour segmentation](docs/screenshots/tumour_segmentation.png) | ![Patch scanner](docs/screenshots/patch_scanner.png) |

## Run locally

```bash
git clone https://github.com/Kalyaan34/AI-Pathology-Assistant.git
cd AI-Pathology-Assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` installs the CPU-only build of PyTorch, which is smaller and uses much less memory.
If you have an NVIDIA GPU, install the CUDA build of PyTorch first; the app uses the GPU automatically.

### Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Deploy

### Streamlit Community Cloud (free)
1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from this repo with **Main file: `app.py`**.
   Choose Python 3.12 under *Advanced settings*.
3. An app that is already deployed redeploys automatically on every push to `main`.

### Render (Docker)
1. In the [Render dashboard](https://dashboard.render.com): **New → Blueprint**, then select this repository.
   Render reads [`render.yaml`](render.yaml) and builds the [`Dockerfile`](Dockerfile).
2. The blueprint uses the **Standard** plan (1 CPU, 2 GB RAM). PyTorch plus the three models need more
   than the 512 MB that the Free and Starter plans provide.
3. The health check is at `/_stcore/health`. The container listens on Render's `$PORT`.

Any Docker host works the same way:
```bash
docker build -t ai-pathology-assistant .
docker run -p 8501:8501 ai-pathology-assistant   # then open http://localhost:8501
```

## Project structure

```
app.py                     Streamlit user interface
pathology/
  models.py                Model definitions, weight loading, training preprocessing
  inference.py             Classification + Grad-CAM, patch scanner, segmentation
  morphology.py            Pixel-measured morphology
  stain.py                 Pap vs H&E stain detector (coefficients in stain_detector.json)
  imaging.py               Safe image loading (TIFF, 16-bit, alpha, size limits) and overlays
tools/
  evaluate_models.py       Reproduces the accuracy figures above
  train_stain_detector.py  Retrains the stain detector
tests/                     Regression tests (pytest)
sipakmed_model.pth         ResNet-18, 5 SIPaKMeD classes
pcam_model.pth             ResNet-18, PCam normal / tumour
sicap_segmentation.pth     U-Net, SICAPv2 tumour segmentation
herlev_model.pth           ResNet-18, 7 Herlev classes (not used by the app yet)
```

## Technologies
Python · PyTorch · torchvision (ResNet-18) · U-Net · Grad-CAM · OpenCV · Streamlit · Docker

## Datasets
- **SIPaKMeD:** Plissiti et al., *SIPAKMED: A new dataset for feature and image based classification of
  normal and pathological cervical cells in Pap smear images*, ICIP 2018.
- **PatchCamelyon (PCam):** Veeling et al., *Rotation Equivariant CNNs for Digital Pathology*, MICCAI 2018 (CC0).
- **SICAPv2:** Silva-Rodríguez et al., *Going deeper through the Gleason scoring scale*, Computer Methods
  and Programs in Biomedicine, 2020.

## Limitations
- The cell model expects **single-cell crops**. Fields with many cells are outside its training data.
- The tissue model was trained on 96 × 96 px lymph-node patches at about 10× magnification. Other organs,
  scanners or magnifications may reduce accuracy.
- The segmentation model has not been validated in this app.
- This is decision support only. It does not provide a diagnosis.
