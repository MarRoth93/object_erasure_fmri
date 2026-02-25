from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class RidgeDecoderResult:
    clip_model: Ridge
    dino_model: Ridge
    metrics: dict[str, float]


def _flatten_target(target: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    target = np.asarray(target, dtype=np.float32)
    if target.ndim == 2:
        return target, target.shape[1:]
    flat = target.reshape(target.shape[0], -1)
    return flat, target.shape[1:]


def _mean_cosine_similarity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_norm = np.linalg.norm(y_true, axis=1, keepdims=True) + 1e-8
    pred_norm = np.linalg.norm(y_pred, axis=1, keepdims=True) + 1e-8
    true_unit = y_true / true_norm
    pred_unit = y_pred / pred_norm
    cos = np.sum(true_unit * pred_unit, axis=1)
    return float(np.mean(cos))


def train_ridge_decoder(
    x_train: np.ndarray,
    y_clip_train: np.ndarray,
    y_dino_train: np.ndarray,
    x_test: np.ndarray,
    y_clip_test: np.ndarray,
    y_dino_test: np.ndarray,
    alpha_clip: float = 1000.0,
    alpha_dino: float = 1000.0,
) -> RidgeDecoderResult:
    x_train = np.asarray(x_train, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_clip_train = np.asarray(y_clip_train, dtype=np.float32)
    y_clip_test = np.asarray(y_clip_test, dtype=np.float32)

    y_dino_train_flat, _ = _flatten_target(y_dino_train)
    y_dino_test_flat, _ = _flatten_target(y_dino_test)

    clip_model = Ridge(alpha=alpha_clip, random_state=0)
    clip_model.fit(x_train, y_clip_train)
    clip_pred = clip_model.predict(x_test)

    dino_model = Ridge(alpha=alpha_dino, random_state=0)
    dino_model.fit(x_train, y_dino_train_flat)
    dino_pred = dino_model.predict(x_test)

    clip_cos = _mean_cosine_similarity(y_clip_test, clip_pred)
    dino_mse = float(np.mean((dino_pred - y_dino_test_flat) ** 2))

    return RidgeDecoderResult(
        clip_model=clip_model,
        dino_model=dino_model,
        metrics={
            "clip_cosine_mean": clip_cos,
            "dino_mse": dino_mse,
        },
    )


def predict_ridge_decoder(
    clip_model: Ridge,
    dino_model: Ridge,
    x: np.ndarray,
    dino_target_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    clip_pred = clip_model.predict(x)
    dino_pred = dino_model.predict(x)
    if dino_target_shape:
        dino_pred = dino_pred.reshape((dino_pred.shape[0], *dino_target_shape))
    return clip_pred, dino_pred


def save_ridge_decoder(
    result: RidgeDecoderResult,
    output_dir: str | Path,
    dino_target_shape: tuple[int, ...],
) -> None:
    def _dump(obj: object, path: Path) -> None:
        try:
            import joblib

            joblib.dump(obj, path)
        except ImportError:
            with path.open("wb") as handle:
                pickle.dump(obj, handle)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    _dump(result.clip_model, out / "ridge_clip.joblib")
    _dump(result.dino_model, out / "ridge_dino.joblib")

    meta = {
        "metrics": result.metrics,
        "dino_target_shape": list(dino_target_shape),
    }
    _dump(meta, out / "ridge_decoder_meta.joblib")
