"""
Error Level Analysis (ELA): a classical forensics technique that highlights regions
of an image with different JPEG compression history than the rest -- a strong signal
that a region was edited/spliced in after the original photo was taken/scanned.

How it works: re-save the image at a known JPEG quality, diff against the original.
Untouched regions settle into a stable low-error state; spliced/edited regions (which
have already been compressed at least once before, with different quantization) show
elevated error.

This needs zero training data and runs in milliseconds -- it's the first fraud signal
to ship, before any model work.
"""
import io

import cv2
import numpy as np
from PIL import Image


def compute_ela(image_path: str, quality: int = 90) -> np.ndarray:
    original = Image.open(image_path).convert("RGB")

    buffer = io.BytesIO()
    original.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer)

    orig_arr = np.array(original).astype(np.int16)
    recompressed_arr = np.array(recompressed).astype(np.int16)
    diff = np.abs(orig_arr - recompressed_arr).astype(np.uint8)

    # amplify so it's usable as both a visual heatmap and a numeric signal
    ela_map = cv2.convertScaleAbs(diff, alpha=8)
    return ela_map


def ela_anomaly_score(image_path: str, quality: int = 90) -> dict:
    """Returns a 0-1 anomaly score plus the region of highest suspicion.

    Score is the ratio of high-error pixels concentrated in a small area vs spread
    evenly -- genuine scans/photos show fairly uniform low-level noise; splices show
    a tight cluster of high error at the edit boundary.
    """
    ela_map = compute_ela(image_path, quality)
    gray = cv2.cvtColor(ela_map, cv2.COLOR_RGB2GRAY)

    threshold = np.percentile(gray, 95)
    hot_mask = (gray >= threshold).astype(np.uint8)

    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"score": 0.0, "bbox": None}

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / (gray.shape[0] * gray.shape[1])
    concentration = float(np.mean(gray[hot_mask == 1])) / 255.0

    # Concentrated (small area, high intensity) hot spots are more suspicious than
    # diffuse high-error regions (which are often just JPEG blocking near edges/text).
    score = min(1.0, concentration * (1.0 - area_ratio) * 2.0)
    x, y, w, h = cv2.boundingRect(largest)

    return {"score": round(score, 3), "bbox": [int(x), int(y), int(w), int(h)]}
