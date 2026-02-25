from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _normalize_01(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    mn = float(array.min())
    mx = float(array.max())
    if mx - mn < 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return (array - mn) / (mx - mn)


def segment_from_dino_feature_map(
    dino_map: np.ndarray,
    threshold_quantile: float = 0.85,
    min_area_pixels: int = 256,
) -> np.ndarray:
    """
    Convert a dense DINO feature map to a binary object mask.

    Accepts shape [T, C], [H, W, C], or [C, H, W].
    """
    fmap = np.asarray(dino_map)

    if fmap.ndim == 2:
        tokens = fmap
        side = int(np.sqrt(tokens.shape[0]))
        if side * side == tokens.shape[0]:
            fmap = tokens.reshape(side, side, tokens.shape[1])
        else:
            fmap = tokens.reshape(tokens.shape[0], 1, tokens.shape[1])

    if fmap.ndim == 3 and fmap.shape[0] < 16 and fmap.shape[0] != fmap.shape[1]:
        fmap = np.transpose(fmap, (1, 2, 0))

    if fmap.ndim != 3:
        raise ValueError(f"Unsupported feature map shape: {fmap.shape}")

    energy = np.linalg.norm(fmap, axis=-1)
    energy = _normalize_01(energy)
    thr = float(np.quantile(energy, threshold_quantile))
    mask = (energy >= thr).astype(np.uint8)

    try:
        import cv2

        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= min_area_pixels:
                keep[labels == label] = 1
        if keep.any():
            mask = keep
    except ImportError:
        pass

    return mask.astype(bool)


def save_mask(mask: np.ndarray, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray((mask.astype(np.uint8) * 255))
    image.save(out)
    return out


def load_dino_feature(path: str | Path, sample_index: int = 0) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
        return np.asarray(arr[sample_index])

    if p.suffix in {".pt", ".pth"}:
        import torch

        payload = torch.load(p, map_location="cpu")
        if isinstance(payload, dict) and "latents" in payload:
            latents = payload["latents"]
            if hasattr(latents, "numpy"):
                latents = latents.numpy()
            return np.asarray(latents[sample_index])
        if hasattr(payload, "numpy"):
            return np.asarray(payload.numpy()[sample_index])

    raise ValueError(f"Unsupported feature file: {p}")
