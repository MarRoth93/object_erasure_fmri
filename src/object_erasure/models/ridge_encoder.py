from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class RidgeEncoderResult:
    model: Ridge
    metrics: dict[str, float]


def build_latent_matrix(clip_latents: np.ndarray, dino_latents: np.ndarray) -> np.ndarray:
    clip = np.asarray(clip_latents, dtype=np.float32)
    dino = np.asarray(dino_latents, dtype=np.float32).reshape(len(dino_latents), -1)
    return np.concatenate([clip, dino], axis=1)


def _voxel_correlations(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = y_true - y_true.mean(axis=0, keepdims=True)
    y_pred = y_pred - y_pred.mean(axis=0, keepdims=True)
    num = np.sum(y_true * y_pred, axis=0)
    den = np.sqrt(np.sum(y_true**2, axis=0) * np.sum(y_pred**2, axis=0)) + 1e-8
    return num / den


def train_ridge_encoder(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 1000.0,
    fit_intercept: bool = True,
) -> RidgeEncoderResult:
    model = Ridge(alpha=alpha, fit_intercept=fit_intercept, random_state=0)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

    mse = float(np.mean((pred - y_test) ** 2))
    voxel_corr = _voxel_correlations(y_test, pred)

    return RidgeEncoderResult(
        model=model,
        metrics={
            "mse": mse,
            "voxel_corr_mean": float(np.mean(voxel_corr)),
            "voxel_corr_median": float(np.median(voxel_corr)),
        },
    )


def save_ridge_encoder(result: RidgeEncoderResult, output_dir: str | Path) -> None:
    def _dump(obj: object, path: Path) -> None:
        try:
            import joblib

            joblib.dump(obj, path)
        except ImportError:
            with path.open("wb") as handle:
                pickle.dump(obj, handle)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _dump(result.model, out / "ridge_encoder.joblib")
    _dump({"metrics": result.metrics}, out / "ridge_encoder_meta.joblib")
