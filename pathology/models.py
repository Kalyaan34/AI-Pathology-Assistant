"""Model definitions, weight loading and the exact preprocessing used in training.

Preprocessing note: the classifiers were trained on images resized to 224x224 and
scaled to [0, 1] with NO ImageNet mean/std normalisation. This was verified two ways:
the saved BatchNorm statistics of the first layer match un-normalised input
(correlation 0.999), and accuracy on real test images is far higher without
normalisation (SIPaKMeD 97.8% vs 61.2%; PCam sample tiles 87.5% vs 39.1%).
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SIPaKMeD classes, in the (alphabetical) order the model was trained with.
CELL_CLASSES = [
    "Dyskeratotic",
    "Koilocytotic",
    "Metaplastic",
    "Parabasal",
    "Superficial-Intermediate",
]
# SIPaKMeD groups Dyskeratotic and Koilocytotic cells as abnormal, Metaplastic as
# benign, and Parabasal / Superficial-Intermediate as normal.
CELL_CATEGORY = {
    "Dyskeratotic": "Abnormal",
    "Koilocytotic": "Abnormal",
    "Metaplastic": "Benign",
    "Parabasal": "Normal",
    "Superficial-Intermediate": "Normal",
}
ABNORMAL_CELL_IDX = [i for i, c in enumerate(CELL_CLASSES) if CELL_CATEGORY[c] == "Abnormal"]

# PatchCamelyon: label 1 = metastatic tumour tissue in the centre of the patch.
TISSUE_CLASSES = ["Normal tissue", "Tumour tissue"]
TUMOUR_IDX = 1

INPUT_SIZE = 224
TO_TENSOR = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
])


def _resnet(num_classes: int, weights_file: str) -> nn.Module:
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(ROOT / weights_file, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)  # strict: fails loudly if the file does not match
    return model.to(DEVICE).eval()


def load_cell_model() -> nn.Module:
    return _resnet(len(CELL_CLASSES), "sipakmed_model.pth")


def load_tissue_model() -> nn.Module:
    return _resnet(len(TISSUE_CLASSES), "pcam_model.pth")


class UNet(nn.Module):
    """Small two-level U-Net trained on SICAPv2 prostate tissue (input in [0, 1])."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.up = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d = self.dec(torch.cat([self.up(e2), e1], dim=1))
        return torch.sigmoid(self.out(d))


def load_seg_model() -> nn.Module:
    model = UNet()
    state = torch.load(ROOT / "sicap_segmentation.pth", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)  # strict
    return model.to(DEVICE).eval()
