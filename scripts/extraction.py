#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.data.nsd_index import build_manifest, load_processed_splits, split_unique_stim_ids
from object_erasure.features.extract_clip import ClipExtractionConfig, extract_clip_latents
from object_erasure.features.extract_dino import DinoExtractionConfig, extract_dino_latents
from object_erasure.utils.io import ensure_dir, load_yaml
from object_erasure.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CLIP/DINO latents for NSD subj01")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--mode", choices=["clip", "dino", "both"], default="both")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--clip-batch-size", type=int, default=None)
    parser.add_argument("--dino-batch-size", type=int, default=None)
    parser.add_argument("--dino-backend", choices=["transformers", "timm"], default=None)
    parser.add_argument("--dino-model", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _select_stim_ids(split: str, train_ids: np.ndarray, test_ids: np.ndarray, all_ids: np.ndarray) -> np.ndarray:
    if split == "train":
        return train_ids
    if split == "test":
        return test_ids
    return all_ids


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    extraction_cfg = cfg.get("extraction", {})

    log = setup_logger("extract")
    split_data = load_processed_splits(
        processed_subject_dir=cfg["paths"]["processed_subject_dir"],
        subject_num=int(cfg["project"]["subject_num"]),
        preferred_mask=cfg["roi"].get("preferred_mask", "nsdgeneral"),
        nsd_design_dir=cfg["paths"].get("nsd_design_dir"),
    )

    train_u, test_u, all_u = split_unique_stim_ids(split_data)
    selected = _select_stim_ids(args.split, train_u, test_u, all_u)
    if args.max_images is not None:
        selected = selected[: args.max_images]

    manifest_path = build_manifest(
        train_stim_ids=split_data.train_stim_ids,
        test_stim_ids=split_data.test_stim_ids,
        output_path=cfg["outputs"]["manifest"],
        subject=cfg["project"]["subject"],
    )
    log.info("manifest written: %s", manifest_path)
    log.info("selected %d images for split=%s", len(selected), args.split)

    if args.mode in {"clip", "both"}:
        clip_batch_size = int(args.clip_batch_size or extraction_cfg.get("clip_batch_size", 64))
        clip_cfg = ClipExtractionConfig(
            batch_size=clip_batch_size,
            num_workers=int(cfg.get("loader", {}).get("num_workers", 8)),
        )
        clip_out = cfg["outputs"]["clip_latents"]
        ensure_dir(Path(clip_out).parent)
        payload = extract_clip_latents(
            stim_ids=selected,
            hdf5_path=cfg["paths"]["stimuli_hdf5"],
            output_path=clip_out,
            cfg=clip_cfg,
            device=args.device,
        )
        log.info("clip latents saved: %s shape=%s", clip_out, tuple(payload["latents"].shape))

    if args.mode in {"dino", "both"}:
        dino_batch_size = int(args.dino_batch_size or extraction_cfg.get("dino_batch_size", 1))
        dino_backend = args.dino_backend or extraction_cfg.get("dino_backend", "transformers")
        dino_model = args.dino_model or extraction_cfg.get(
            "dino_model",
            "facebook/dinov2-giant",
        )
        dino_cfg = DinoExtractionConfig(
            model_name=dino_model,
            backend=dino_backend,
            batch_size=dino_batch_size,
            num_workers=int(extraction_cfg.get("dino_num_workers", cfg.get("loader", {}).get("num_workers", 2))),
            image_size=int(cfg.get("loader", {}).get("image_size", 224)),
            pin_memory=bool(extraction_cfg.get("dino_pin_memory", cfg.get("loader", {}).get("pin_memory", False))),
            prefetch_factor=int(extraction_cfg.get("dino_prefetch_factor", 1)),
            output_dtype=str(extraction_cfg.get("dino_output_dtype", "float16")),
            max_output_gb=extraction_cfg.get("dino_max_output_gb", 96.0),
        )
        dino_out = cfg["outputs"]["dino_latents"]
        ensure_dir(Path(dino_out).parent)
        log.info(
            "DINO extraction config: model=%s backend=%s batch=%d workers=%d dtype=%s max_output_gb=%s",
            dino_cfg.model_name,
            dino_cfg.backend,
            dino_cfg.batch_size,
            dino_cfg.num_workers,
            dino_cfg.output_dtype,
            dino_cfg.max_output_gb,
        )
        payload = extract_dino_latents(
            stim_ids=selected,
            hdf5_path=cfg["paths"]["stimuli_hdf5"],
            output_path=dino_out,
            cfg=dino_cfg,
            device=args.device,
        )
        log.info("dino latents saved: %s shape=%s", dino_out, tuple(payload["latents"].shape))


if __name__ == "__main__":
    main()
