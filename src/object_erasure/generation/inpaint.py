from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image


def inpaint_image(
    image_path: str | Path,
    mask_path: str | Path,
    output_path: str | Path,
    model_id: str = "runwayml/stable-diffusion-inpainting",
    prompt: str = "high quality natural scene, coherent background",
    negative_prompt: str = "artifact, distorted, blurry",
    num_inference_steps: int = 40,
    guidance_scale: float = 7.5,
    device: str | None = None,
) -> Path:
    try:
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise ImportError("diffusers is required for inpainting") from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    pipe = StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out)
    return out
