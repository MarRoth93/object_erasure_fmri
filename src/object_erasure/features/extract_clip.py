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
class ClipExtractionConfig:
    model_name: str = "ViT-L-14"
    pretrained: str = "openai"
    batch_size: int = 64
    num_workers: int = 8


class HDF5StimulusDataset(Dataset):
    def __init__(self, stim_ids: np.ndarray, hdf5_path: str | Path, transform) -> None:
        self.stim_ids = np.asarray(stim_ids, dtype=np.int64)
        self.hdf5_path = str(hdf5_path)
        self.transform = transform
        self._h5: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.stim_ids)

    def _dataset(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        return self._h5["imgBrick"]

    def __getitem__(self, index: int):
        stim_id = int(self.stim_ids[index])
        image_np = np.asarray(self._dataset()[stim_id_to_hdf5_index(stim_id)], dtype=np.uint8)
        image = Image.fromarray(image_np)
        return self.transform(image), torch.tensor(stim_id, dtype=torch.long)


def _sha256_tensor(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def extract_clip_latents(
    stim_ids: np.ndarray,
    hdf5_path: str | Path,
    output_path: str | Path,
    cfg: ClipExtractionConfig,
    device: str | None = None,
) -> dict:
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError("open_clip_torch is required for CLIP extraction") from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.model_name,
        pretrained=cfg.pretrained,
    )
    model = model.eval().to(device)

    ds = HDF5StimulusDataset(stim_ids=stim_ids, hdf5_path=hdf5_path, transform=preprocess)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    all_ids: list[torch.Tensor] = []
    all_latents: list[torch.Tensor] = []

    with torch.inference_mode():
        for images, batch_ids in loader:
            images = images.to(device, non_blocking=True)
            feats = model.encode_image(images)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
            all_ids.append(batch_ids.cpu())
            all_latents.append(feats.cpu())

    stim_tensor = torch.cat(all_ids, dim=0)
    latent_tensor = torch.cat(all_latents, dim=0)

    payload = {
        "stim_ids": stim_tensor,
        "latents": latent_tensor,
        "model_name": cfg.model_name,
        "pretrained": cfg.pretrained,
        "sha256": _sha256_tensor(latent_tensor),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)

    meta_path = out.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "count": int(latent_tensor.shape[0]),
                "latent_shape": list(latent_tensor.shape),
                "model_name": cfg.model_name,
                "pretrained": cfg.pretrained,
                "sha256": payload["sha256"],
            },
            handle,
            indent=2,
        )

    return payload
