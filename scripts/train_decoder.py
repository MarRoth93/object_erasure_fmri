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
from object_erasure.models.mlp_decoder import save_mlp_decoder, train_mlp_decoder
from object_erasure.models.ridge_decoder import (
    predict_ridge_decoder,
    save_ridge_decoder,
    train_ridge_decoder,
)
from object_erasure.utils.io import ensure_dir, load_yaml
from object_erasure.utils.logging import setup_logger
from object_erasure.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fMRI->latent decoder")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument(
        "--model-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model_decoder.yaml"),
    )
    parser.add_argument("--model", choices=["ridge", "mlp"], default="ridge")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _load_latent_payload(path: str) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu")
    if "stim_ids" not in payload or "latents" not in payload:
        raise ValueError(f"Latent file missing keys: {path}")
    stim_ids = payload["stim_ids"]
    latents = payload["latents"]

    if hasattr(stim_ids, "numpy"):
        stim_ids = stim_ids.numpy()
    if hasattr(latents, "numpy"):
        latents = latents.numpy()

    return np.asarray(stim_ids, dtype=np.int64), np.asarray(latents)


def _align_latents(stim_ids: np.ndarray, latent_ids: np.ndarray, latents: np.ndarray) -> np.ndarray:
    index = {int(k): i for i, k in enumerate(latent_ids.tolist())}
    missing = [int(s) for s in stim_ids.tolist() if int(s) not in index]
    if missing:
        raise KeyError(f"Missing {len(missing)} stim ids in latent file. First 10: {missing[:10]}")
    order = np.asarray([index[int(s)] for s in stim_ids.tolist()], dtype=np.int64)
    return latents[order]


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    log = setup_logger("train_decoder")

    split_data = load_processed_splits(
        processed_subject_dir=cfg["paths"]["processed_subject_dir"],
        subject_num=int(cfg["project"]["subject_num"]),
        preferred_mask=cfg["roi"].get("preferred_mask", "nsdgeneral"),
        nsd_design_dir=cfg["paths"].get("nsd_design_dir"),
    )

    clip_ids, clip_latents = _load_latent_payload(cfg["outputs"]["clip_latents"])
    dino_ids, dino_latents = _load_latent_payload(cfg["outputs"]["dino_latents"])

    y_clip_train = _align_latents(split_data.train_stim_ids, clip_ids, clip_latents)
    y_clip_test = _align_latents(split_data.test_stim_ids, clip_ids, clip_latents)
    y_dino_train = _align_latents(split_data.train_stim_ids, dino_ids, dino_latents)
    y_dino_test = _align_latents(split_data.test_stim_ids, dino_ids, dino_latents)

    x_train = split_data.train_fmri.astype(np.float32)
    x_test = split_data.test_fmri.astype(np.float32)
    dino_target_shape = tuple(y_dino_train.shape[1:])

    model_root = ensure_dir(cfg["outputs"]["decoder_dir"])
    pred_root = ensure_dir(cfg["outputs"]["predicted_dir"])

    if args.model == "ridge":
        ridge_cfg = model_cfg.get("ridge", {})
        alpha_clip = ridge_cfg.get("alpha_clip_grid", ridge_cfg.get("alpha_clip", 1000.0))
        alpha_dino = ridge_cfg.get("alpha_dino_grid", ridge_cfg.get("alpha_dino", 1000.0))
        result = train_ridge_decoder(
            x_train=x_train,
            y_clip_train=y_clip_train,
            y_dino_train=y_dino_train,
            x_test=x_test,
            y_clip_test=y_clip_test,
            y_dino_test=y_dino_test,
            alpha_clip=alpha_clip,
            alpha_dino=alpha_dino,
        )

        out_dir = model_root / "ridge"
        save_ridge_decoder(result=result, output_dir=out_dir, dino_target_shape=dino_target_shape)

        clip_pred, dino_pred = predict_ridge_decoder(
            clip_model=result.clip_model,
            dino_model=result.dino_model,
            x=x_test,
            dino_target_shape=dino_target_shape,
        )
        torch.save(
            {"stim_ids": torch.tensor(split_data.test_stim_ids), "latents": torch.tensor(clip_pred)},
            pred_root / "pred_clip_test.pt",
        )
        torch.save(
            {"stim_ids": torch.tensor(split_data.test_stim_ids), "latents": torch.tensor(dino_pred)},
            pred_root / "pred_dino_test.pt",
        )
        log.info("ridge metrics: %s", result.metrics)

    else:
        mlp_cfg = model_cfg.get("mlp", {})
        result = train_mlp_decoder(
            x_train=x_train,
            y_clip_train=y_clip_train,
            y_dino_train=y_dino_train,
            x_val=x_test,
            y_clip_val=y_clip_test,
            y_dino_val=y_dino_test,
            hidden_dim=int(mlp_cfg.get("hidden_dim", 4096)),
            dropout=float(mlp_cfg.get("dropout", 0.2)),
            lr=float(mlp_cfg.get("lr", 1.0e-4)),
            weight_decay=float(mlp_cfg.get("weight_decay", 1.0e-5)),
            epochs=int(mlp_cfg.get("epochs", 30)),
            batch_size=int(mlp_cfg.get("batch_size", 128)),
            device=args.device,
        )

        out_dir = model_root / "mlp"
        save_mlp_decoder(result=result, output_dir=out_dir, dino_target_shape=dino_target_shape)

        with torch.no_grad():
            model = result.model.eval()
            x_test_t = torch.tensor(x_test, dtype=torch.float32)
            device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            pred_c, pred_d = model(x_test_t.to(device))
            pred_c = pred_c.cpu()
            pred_d = pred_d.cpu().reshape((len(x_test), *dino_target_shape))

        torch.save(
            {"stim_ids": torch.tensor(split_data.test_stim_ids), "latents": pred_c},
            pred_root / "pred_clip_test.pt",
        )
        torch.save(
            {"stim_ids": torch.tensor(split_data.test_stim_ids), "latents": pred_d},
            pred_root / "pred_dino_test.pt",
        )
        log.info("mlp metrics: %s", result.metrics)


if __name__ == "__main__":
    main()
