#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.data.nsd_index import load_processed_splits
from object_erasure.models.ridge_encoder import (
    build_latent_matrix,
    save_ridge_encoder,
    train_ridge_encoder,
)
from object_erasure.utils.io import ensure_dir, load_yaml
from object_erasure.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train latent->voxel encoder")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument(
        "--model-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model_encoder.yaml"),
    )
    parser.add_argument("--altered-clip", type=str, default=None)
    parser.add_argument("--altered-dino", type=str, default=None)
    return parser.parse_args()


def _load_payload(path: str) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu")
    ids = payload["stim_ids"]
    latents = payload["latents"]

    if hasattr(ids, "numpy"):
        ids = ids.numpy()
    if hasattr(latents, "numpy"):
        latents = latents.numpy()

    return np.asarray(ids, dtype=np.int64), np.asarray(latents)


def _align(stim_ids: np.ndarray, payload_ids: np.ndarray, payload_latents: np.ndarray) -> np.ndarray:
    index = {int(k): i for i, k in enumerate(payload_ids.tolist())}
    order = [index[int(s)] for s in stim_ids.tolist() if int(s) in index]
    if len(order) != len(stim_ids):
        missing = [int(s) for s in stim_ids.tolist() if int(s) not in index]
        raise KeyError(f"Missing stim ids in latents: {missing[:10]}")
    return payload_latents[np.asarray(order, dtype=np.int64)]


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    enc_cfg = load_yaml(args.model_config)
    log = setup_logger("train_encoder")

    split_data = load_processed_splits(
        processed_subject_dir=cfg["paths"]["processed_subject_dir"],
        subject_num=int(cfg["project"]["subject_num"]),
        preferred_mask=cfg["roi"].get("preferred_mask", "nsdgeneral"),
        nsd_design_dir=cfg["paths"].get("nsd_design_dir"),
    )

    clip_ids, clip_lat = _load_payload(cfg["outputs"]["clip_latents"])
    dino_ids, dino_lat = _load_payload(cfg["outputs"]["dino_latents"])

    clip_train = _align(split_data.train_stim_ids, clip_ids, clip_lat)
    dino_train = _align(split_data.train_stim_ids, dino_ids, dino_lat)
    clip_test = _align(split_data.test_stim_ids, clip_ids, clip_lat)
    dino_test = _align(split_data.test_stim_ids, dino_ids, dino_lat)

    x_train = build_latent_matrix(clip_train, dino_train)
    y_train = split_data.train_fmri.astype(np.float32)

    x_test = build_latent_matrix(clip_test, dino_test)
    y_test = split_data.test_fmri.astype(np.float32)

    ridge_cfg = enc_cfg.get("ridge", {})
    result = train_ridge_encoder(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        alpha=float(ridge_cfg.get("alpha", 1000.0)),
        fit_intercept=bool(ridge_cfg.get("fit_intercept", True)),
    )

    out_dir = ensure_dir(cfg["outputs"]["encoder_dir"])
    save_ridge_encoder(result=result, output_dir=out_dir)
    log.info("encoder metrics: %s", result.metrics)

    pred_dir = ensure_dir(cfg["outputs"]["predicted_dir"])

    if args.altered_clip and args.altered_dino:
        _, altered_clip = _load_payload(args.altered_clip)
        _, altered_dino = _load_payload(args.altered_dino)
        altered_x = build_latent_matrix(altered_clip, altered_dino)
        simulated = result.model.predict(altered_x)
        np.save(pred_dir / "simulated_voxels_altered.npy", simulated)
        log.info("saved simulated altered voxels: %s", pred_dir / "simulated_voxels_altered.npy")
    else:
        baseline = result.model.predict(x_test)
        np.save(pred_dir / "simulated_voxels_test.npy", baseline)
        log.info("saved baseline simulated voxels: %s", pred_dir / "simulated_voxels_test.npy")


if __name__ == "__main__":
    main()
