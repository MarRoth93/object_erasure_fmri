from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from object_erasure.data.nsd_index import ProcessedSplitData, load_processed_splits


def _default_transform(image_size: int = 224):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
        ]
    )


def stim_id_to_hdf5_index(stim_id: int) -> int:
    return int(stim_id - 1) if stim_id > 0 else int(stim_id)


def apply_voxel_mask(fmri: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if fmri.ndim != 2:
        raise ValueError(f"Expected fmri shape [N, V], got {fmri.shape}")
    flat_mask = np.asarray(mask).astype(bool).ravel()
    if flat_mask.size != fmri.shape[1]:
        raise ValueError(
            f"Mask size {flat_mask.size} does not match fmri voxel dim {fmri.shape[1]}."
        )
    return fmri[:, flat_mask]


@dataclass
class PhaseADatasets:
    train: "NSDPreparedDataset"
    test: "NSDPreparedDataset"
    split_data: ProcessedSplitData


class NSDPreparedDataset(Dataset):
    """
    Dataset using processed subj arrays and NSD stimuli HDF5.

    Returns dict with:
    - image: FloatTensor [3, H, W]
    - fmri: FloatTensor [V]
    - stim_id: LongTensor scalar
    """

    def __init__(
        self,
        fmri: np.ndarray,
        stim_ids: np.ndarray,
        stimuli_hdf5: str | Path,
        image_size: int = 224,
        transform: Any | None = None,
    ) -> None:
        if len(fmri) != len(stim_ids):
            raise ValueError(
                f"fmri/sample count mismatch: {len(fmri)} vs stim ids {len(stim_ids)}"
            )

        self.fmri = np.asarray(fmri, dtype=np.float32)
        self.stim_ids = np.asarray(stim_ids, dtype=np.int64)
        self.hdf5_path = str(stimuli_hdf5)
        self.transform = transform or _default_transform(image_size)
        self._h5: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.stim_ids)

    def _stim_ds(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        if "imgBrick" not in self._h5:
            raise KeyError(f"Dataset 'imgBrick' not found in {self.hdf5_path}")
        return self._h5["imgBrick"]

    def _load_image(self, stim_id: int) -> torch.Tensor:
        ds = self._stim_ds()
        idx = stim_id_to_hdf5_index(int(stim_id))
        image_np = np.asarray(ds[idx], dtype=np.uint8)
        image = Image.fromarray(image_np)
        return self.transform(image)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stim_id = int(self.stim_ids[index])
        image = self._load_image(stim_id)
        fmri = torch.from_numpy(self.fmri[index])
        return {
            "image": image,
            "fmri": fmri,
            "stim_id": torch.tensor(stim_id, dtype=torch.long),
        }


def build_phase_a_datasets(data_cfg: dict[str, Any]) -> PhaseADatasets:
    split_data = load_processed_splits(
        processed_subject_dir=data_cfg["paths"]["processed_subject_dir"],
        subject_num=int(data_cfg["project"]["subject_num"]),
        preferred_mask=data_cfg["roi"].get("preferred_mask", "nsdgeneral"),
        nsd_design_dir=data_cfg["paths"].get("nsd_design_dir"),
    )

    image_size = int(data_cfg.get("loader", {}).get("image_size", 224))
    stimuli_hdf5 = data_cfg["paths"]["stimuli_hdf5"]

    train_ds = NSDPreparedDataset(
        fmri=split_data.train_fmri,
        stim_ids=split_data.train_stim_ids,
        stimuli_hdf5=stimuli_hdf5,
        image_size=image_size,
    )
    test_ds = NSDPreparedDataset(
        fmri=split_data.test_fmri,
        stim_ids=split_data.test_stim_ids,
        stimuli_hdf5=stimuli_hdf5,
        image_size=image_size,
    )

    return PhaseADatasets(train=train_ds, test=test_ds, split_data=split_data)
