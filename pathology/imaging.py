"""Safe image loading and small display helpers."""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps

# Refuse absurdly large images (decompression bombs) instead of exhausting memory.
Image.MAX_IMAGE_PIXELS = 60_000_000


class ImageLoadError(ValueError):
    pass


def load_rgb(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to an RGB uint8 array (handles TIFF, 16-bit, alpha, EXIF)."""
    try:
        img = Image.open(io.BytesIO(data))
        img.seek(0)  # first page of multi-page TIFFs
        img = ImageOps.exif_transpose(img)
        if img.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(img, dtype=np.float32)
            lo, hi = np.percentile(arr, (0.5, 99.5))
            arr = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        rgb = np.asarray(img.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise ImageLoadError("Image is too large (over 60 megapixels). Please upload a smaller crop.") from exc
    except Exception as exc:  # noqa: BLE001 - any decode failure is a user-facing error
        raise ImageLoadError(f"Could not read this file as an image ({exc.__class__.__name__}).") from exc
    if min(rgb.shape[:2]) < 16:
        raise ImageLoadError("Image is too small to analyse (minimum 16 x 16 pixels).")
    return np.ascontiguousarray(rgb)


def limit_size(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is at most max_side. Returns (image, scale)."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return rgb, s


def stained_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels that carry stain (not white glass / background)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 1] > 25) & (hsv[:, :, 2] < 235)


def heat_overlay(rgb: np.ndarray, prob: np.ndarray, alpha: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """Colour a [0,1] map with the JET colormap (in RGB order) and blend it over the image."""
    prob = cv2.resize(prob.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(np.clip(prob, 0, 1) * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)  # OpenCV colormaps are BGR
    return heat, cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)  # saturating, no uint8 wrap-around
