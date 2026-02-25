from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from object_erasure.data.nsd_dataset import stim_id_to_hdf5_index


@dataclass
class DinoExtractionConfig:
    model_name: str = "facebook/dinov3-vit7b16-pretrain-lvd1689m"
    backend: str = "transformers"
    batch_size: int = 1
    num_workers: int = 8
    image_size: int = 224


class HDF5ImageDataset(Dataset):
    def __init__(self, stim_ids: np.ndarray, hdf5_path: str | Path, transform) -> None:
        self.stim_ids = np.asarray(stim_ids, dtype=np.int64)
        self.hdf5_path = str(hdf5_path)
        self.transform = transform
        self._h5: h5py.File | None = None

    def _dataset(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        return self._h5["imgBrick"]

    def __len__(self) -> int:
        return len(self.stim_ids)

    def __getitem__(self, index: int):
        stim_id = int(self.stim_ids[index])
        image_np = np.asarray(self._dataset()[stim_id_to_hdf5_index(stim_id)], dtype=np.uint8)
        image = Image.fromarray(image_np)
        return self.transform(image), torch.tensor(stim_id, dtype=torch.long)


def _sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _build_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def _extract_with_transformers(
    loader: DataLoader,
    model_name: str,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from transformers import AutoImageProcessor, AutoModel

    use_cuda = device.startswith("cuda")
    model_dtype = torch.bfloat16 if use_cuda else torch.float32

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    ).eval().to(device)

    all_ids: list[torch.Tensor] = []
    all_latents: list[torch.Tensor] = []

    with torch.inference_mode():
        for images, ids in loader:
            images_np = (images.permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
            proc = processor(images=list(images_np), return_tensors="pt")
            pix = proc["pixel_values"].to(device=device, dtype=model_dtype)
            outputs = model(pixel_values=pix)
            tokens = outputs.last_hidden_state[:, 1:, :].float()
            all_ids.append(ids)
            all_latents.append(tokens.cpu())

    return torch.cat(all_ids, dim=0), torch.cat(all_latents, dim=0)


def _extract_with_timm(
    loader: DataLoader,
    model_name: str,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    import timm

    model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="")
    model = model.eval().to(device)

    all_ids: list[torch.Tensor] = []
    all_latents: list[torch.Tensor] = []

    with torch.inference_mode():
        for images, ids in loader:
            images = images.to(device, non_blocking=True)
            feats = model.forward_features(images)
            if feats.ndim == 4:
                feats = feats.flatten(2).transpose(1, 2)
            elif feats.ndim == 3 and feats.shape[1] > 1:
                feats = feats[:, 1:, :]
            feats = feats.float().cpu()
            all_ids.append(ids)
            all_latents.append(feats)

    return torch.cat(all_ids, dim=0), torch.cat(all_latents, dim=0)


def extract_dino_latents(
    stim_ids: np.ndarray,
    hdf5_path: str | Path,
    output_path: str | Path,
    cfg: DinoExtractionConfig,
    device: str | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    transform = _build_transform(cfg.image_size)

    ds = HDF5ImageDataset(stim_ids=stim_ids, hdf5_path=hdf5_path, transform=transform)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    if cfg.backend == "transformers":
        ids, latents = _extract_with_transformers(loader=loader, model_name=cfg.model_name, device=device)
    elif cfg.backend == "timm":
        ids, latents = _extract_with_timm(loader=loader, model_name=cfg.model_name, device=device)
    else:
        raise ValueError(f"Unsupported DINO backend: {cfg.backend}")

    payload = {
        "stim_ids": ids,
        "latents": latents,
        "model_name": cfg.model_name,
        "backend": cfg.backend,
        "sha256": _sha256_tensor(latents),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)

    meta_path = out.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "count": int(latents.shape[0]),
                "latent_shape": list(latents.shape),
                "model_name": cfg.model_name,
                "backend": cfg.backend,
                "sha256": payload["sha256"],
            },
            handle,
            indent=2,
        )

    return payload
