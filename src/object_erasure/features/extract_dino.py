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
    model_name: str = "facebook/dinov2-giant"
    backend: str = "transformers"
    batch_size: int = 1
    num_workers: int = 2
    image_size: int = 224
    pin_memory: bool = False
    prefetch_factor: int = 1
    output_dtype: str = "float16"
    max_output_gb: float | None = 96.0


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


def _sha256_tensor(tensor: torch.Tensor, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    # Hash in chunks to avoid materializing an extra full-size byte copy.
    arr_u8 = tensor.detach().cpu().contiguous().numpy().view(np.uint8).reshape(-1)
    step = max(1, int(chunk_bytes))
    hasher = hashlib.sha256()
    for start in range(0, arr_u8.size, step):
        hasher.update(memoryview(arr_u8[start : start + step]))
    return hasher.hexdigest()


def _resolve_output_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported output dtype: {name}. Supported: {sorted(mapping)}")
    return mapping[name]


def _estimated_latent_gb(total_samples: int, per_sample_shape: torch.Size, dtype: torch.dtype) -> float:
    per_sample_elems = int(np.prod(per_sample_shape))
    bytes_total = total_samples * per_sample_elems * torch.tensor([], dtype=dtype).element_size()
    return float(bytes_total) / (1024**3)


def _checked_max_output_gb(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if value <= 0:
        return None
    return value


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
    output_dtype: torch.dtype,
    max_output_gb: float | None,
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

    num_samples = len(loader.dataset)
    all_ids = torch.empty(num_samples, dtype=torch.long)
    all_latents: torch.Tensor | None = None
    offset = 0

    with torch.inference_mode():
        for images, ids in loader:
            images_np = (images.permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
            proc = processor(images=list(images_np), return_tensors="pt")
            pix = proc["pixel_values"].to(device=device, dtype=model_dtype)
            outputs = model(pixel_values=pix)
            tokens = outputs.last_hidden_state[:, 1:, :].to(device="cpu", dtype=output_dtype)
            if all_latents is None:
                estimated_gb = _estimated_latent_gb(num_samples, tokens.shape[1:], output_dtype)
                if max_output_gb is not None and estimated_gb > max_output_gb:
                    raise RuntimeError(
                        f"Estimated DINO latent tensor size {estimated_gb:.2f} GB exceeds "
                        f"configured safety limit {max_output_gb:.2f} GB. "
                        "Use fewer images, a smaller model, or raise extraction.dino_max_output_gb."
                    )
                all_latents = torch.empty((num_samples, *tokens.shape[1:]), dtype=output_dtype)
            batch_size = tokens.shape[0]
            all_ids[offset : offset + batch_size] = ids
            all_latents[offset : offset + batch_size] = tokens
            offset += batch_size

    if all_latents is None:
        return all_ids[:0], torch.empty((0,), dtype=output_dtype)
    return all_ids[:offset], all_latents[:offset]


def _extract_with_timm(
    loader: DataLoader,
    model_name: str,
    device: str,
    output_dtype: torch.dtype,
    max_output_gb: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import timm

    model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="")
    model = model.eval().to(device)

    num_samples = len(loader.dataset)
    all_ids = torch.empty(num_samples, dtype=torch.long)
    all_latents: torch.Tensor | None = None
    offset = 0

    with torch.inference_mode():
        for images, ids in loader:
            images = images.to(device, non_blocking=True)
            feats = model.forward_features(images)
            if feats.ndim == 4:
                feats = feats.flatten(2).transpose(1, 2)
            elif feats.ndim == 3 and feats.shape[1] > 1:
                feats = feats[:, 1:, :]
            feats = feats.to(device="cpu", dtype=output_dtype)
            if all_latents is None:
                estimated_gb = _estimated_latent_gb(num_samples, feats.shape[1:], output_dtype)
                if max_output_gb is not None and estimated_gb > max_output_gb:
                    raise RuntimeError(
                        f"Estimated DINO latent tensor size {estimated_gb:.2f} GB exceeds "
                        f"configured safety limit {max_output_gb:.2f} GB. "
                        "Use fewer images, a smaller model, or raise extraction.dino_max_output_gb."
                    )
                all_latents = torch.empty((num_samples, *feats.shape[1:]), dtype=output_dtype)
            batch_size = feats.shape[0]
            all_ids[offset : offset + batch_size] = ids
            all_latents[offset : offset + batch_size] = feats
            offset += batch_size

    if all_latents is None:
        return all_ids[:0], torch.empty((0,), dtype=output_dtype)
    return all_ids[:offset], all_latents[:offset]


def extract_dino_latents(
    stim_ids: np.ndarray,
    hdf5_path: str | Path,
    output_path: str | Path,
    cfg: DinoExtractionConfig,
    device: str | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    transform = _build_transform(cfg.image_size)
    output_dtype = _resolve_output_dtype(cfg.output_dtype)
    max_output_gb = _checked_max_output_gb(cfg.max_output_gb)

    loader_kwargs = {
        "dataset": HDF5ImageDataset(stim_ids=stim_ids, hdf5_path=hdf5_path, transform=transform),
        "batch_size": cfg.batch_size,
        "shuffle": False,
        "num_workers": cfg.num_workers,
        "pin_memory": bool(cfg.pin_memory and device.startswith("cuda")),
    }
    if cfg.num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(1, int(cfg.prefetch_factor))

    loader = DataLoader(**loader_kwargs)

    if cfg.backend == "transformers":
        ids, latents = _extract_with_transformers(
            loader=loader,
            model_name=cfg.model_name,
            device=device,
            output_dtype=output_dtype,
            max_output_gb=max_output_gb,
        )
    elif cfg.backend == "timm":
        ids, latents = _extract_with_timm(
            loader=loader,
            model_name=cfg.model_name,
            device=device,
            output_dtype=output_dtype,
            max_output_gb=max_output_gb,
        )
    else:
        raise ValueError(f"Unsupported DINO backend: {cfg.backend}")

    payload = {
        "stim_ids": ids,
        "latents": latents,
        "model_name": cfg.model_name,
        "backend": cfg.backend,
        "latent_dtype": str(latents.dtype),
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
                "latent_dtype": payload["latent_dtype"],
                "sha256": payload["sha256"],
            },
            handle,
            indent=2,
        )

    return payload
