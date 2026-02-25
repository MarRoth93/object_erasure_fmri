from __future__ import annotations

from pathlib import Path

import numpy as np

from object_erasure.utils.io import dump_json


def _voxel_correlations(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    num = np.sum(a * b, axis=0)
    den = np.sqrt(np.sum(a**2, axis=0) * np.sum(b**2, axis=0)) + 1e-8
    return num / den


def compare_voxel_arrays(
    original: np.ndarray,
    simulated: np.ndarray,
    output_dir: str | Path,
) -> dict[str, float]:
    if original.shape != simulated.shape:
        raise ValueError(f"Shape mismatch: original {original.shape}, simulated {simulated.shape}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    delta = simulated - original
    corr = _voxel_correlations(original, simulated)

    np.save(out / "voxel_delta.npy", delta)
    np.save(out / "voxel_correlation.npy", corr)

    summary = {
        "delta_mean": float(delta.mean()),
        "delta_abs_mean": float(np.abs(delta).mean()),
        "corr_mean": float(np.mean(corr)),
        "corr_median": float(np.median(corr)),
        "corr_p10": float(np.percentile(corr, 10)),
        "corr_p90": float(np.percentile(corr, 90)),
    }
    dump_json(summary, out / "summary.json")
    return summary
