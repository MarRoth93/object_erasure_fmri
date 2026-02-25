#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.generation.inpaint import inpaint_image
from object_erasure.generation.reconstruct import reconstruct_from_clip_embedding
from object_erasure.generation.segment_object import (
    load_dino_feature,
    save_mask,
    segment_from_dino_feature_map,
)
from object_erasure.utils.io import ensure_dir, load_yaml
from object_erasure.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruct/segment/inpaint pipeline")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument(
        "--generation-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "generation.yaml"),
    )
    parser.add_argument("--action", choices=["reconstruct", "segment", "inpaint", "full"], default="full")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--clip-input", type=str, default=None)
    parser.add_argument("--dino-input", type=str, default=None)
    parser.add_argument("--image-path", type=str, default=None)
    parser.add_argument("--mask-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _load_latent_sample(path: str, sample_index: int) -> np.ndarray:
    payload = torch.load(path, map_location="cpu")
    latents = payload["latents"] if isinstance(payload, dict) and "latents" in payload else payload
    if hasattr(latents, "numpy"):
        latents = latents.numpy()
    latents = np.asarray(latents)
    if sample_index >= len(latents):
        raise IndexError(f"sample-index={sample_index} out of range for {path} with {len(latents)} entries")
    return np.asarray(latents[sample_index])


def _resize_mask_to_image(mask_path: Path, image_path: Path) -> Path:
    image = Image.open(image_path)
    mask = Image.open(mask_path).convert("L").resize(image.size, Image.NEAREST)
    mask.save(mask_path)
    return mask_path


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    gen = load_yaml(args.generation_config)
    log = setup_logger("generate")

    pred_dir = Path(cfg["outputs"]["predicted_dir"])
    clip_input = args.clip_input or str(pred_dir / "pred_clip_test.pt")
    dino_input = args.dino_input or str(pred_dir / "pred_dino_test.pt")

    recon_dir = ensure_dir(cfg["outputs"]["reconstruction_dir"])
    mask_dir = ensure_dir(cfg["outputs"]["mask_dir"])
    inpaint_dir = ensure_dir(cfg["outputs"]["inpaint_dir"])

    recon_path = Path(args.image_path) if args.image_path else recon_dir / f"recon_{args.sample_index:05d}.png"
    mask_path = Path(args.mask_path) if args.mask_path else mask_dir / f"mask_{args.sample_index:05d}.png"
    inpaint_path = inpaint_dir / f"inpaint_{args.sample_index:05d}.png"

    if args.action in {"reconstruct", "full"}:
        clip_sample = _load_latent_sample(clip_input, args.sample_index)
        reconstruct_from_clip_embedding(
            clip_embedding=clip_sample,
            output_path=recon_path,
            model_id=gen["reconstruction"]["model_id"],
            num_inference_steps=int(gen["reconstruction"].get("num_inference_steps", 50)),
            guidance_scale=float(gen["reconstruction"].get("guidance_scale", 3.0)),
            device=args.device,
        )
        log.info("reconstruction saved: %s", recon_path)

    if args.action in {"segment", "full"}:
        dino_map = load_dino_feature(dino_input, sample_index=args.sample_index)
        mask = segment_from_dino_feature_map(
            dino_map,
            threshold_quantile=float(gen["segmentation"].get("threshold_quantile", 0.85)),
            min_area_pixels=int(gen["segmentation"].get("min_area_pixels", 256)),
        )
        save_mask(mask, mask_path)
        _resize_mask_to_image(mask_path=mask_path, image_path=recon_path)
        log.info("mask saved: %s", mask_path)

    if args.action in {"inpaint", "full"}:
        inpaint_image(
            image_path=recon_path,
            mask_path=mask_path,
            output_path=inpaint_path,
            model_id=gen["inpainting"]["model_id"],
            prompt=gen["inpainting"].get("prompt", ""),
            negative_prompt=gen["inpainting"].get("negative_prompt", ""),
            num_inference_steps=int(gen["inpainting"].get("num_inference_steps", 40)),
            guidance_scale=float(gen["inpainting"].get("guidance_scale", 7.5)),
            device=args.device,
        )
        log.info("inpainted image saved: %s", inpaint_path)


if __name__ == "__main__":
    main()
