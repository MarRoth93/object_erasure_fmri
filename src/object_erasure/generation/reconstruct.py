from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def reconstruct_from_clip_embedding(
    clip_embedding: np.ndarray,
    output_path: str | Path,
    model_id: str = "lambdalabs/sd-image-variations-diffusers",
    num_inference_steps: int = 50,
    guidance_scale: float = 3.0,
    device: str | None = None,
) -> Path:
    """
    Reconstruct an image from CLIP embedding using SD image-variation pipeline.
    """
    try:
        from diffusers import StableDiffusionImageVariationPipeline
    except ImportError as exc:
        raise ImportError("diffusers is required for reconstruction") from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    pipe = StableDiffusionImageVariationPipeline.from_pretrained(
        model_id, torch_dtype=dtype, use_safetensors=True,
    )
    pipe = pipe.to(device)

    emb = torch.tensor(clip_embedding, dtype=dtype, device=device)
    if emb.ndim == 1:
        emb = emb.unsqueeze(0)

    with torch.inference_mode():
        result = pipe(
            image_embeds=emb,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )

    image = result.images[0]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    return out
