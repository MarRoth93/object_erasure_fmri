from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from object_erasure.utils.io import ensure_dir, resolve_path


@dataclass
class ProcessedSplitData:
    train_fmri: np.ndarray
    test_fmri: np.ndarray
    train_stim_ids: np.ndarray
    test_stim_ids: np.ndarray


def _subject_suffix(subject_num: int) -> str:
    return f"sub{subject_num}"


def _resolve_nsd_expdesign_path(nsd_design_dir: str | Path | None) -> Path:
    if nsd_design_dir is None:
        raise ValueError(
            "nsd_design_dir is required when processed stim arrays are images; "
            "set paths.nsd_design_dir in config."
        )
    base = resolve_path(nsd_design_dir)
    if base.is_file():
        return base
    mat_path = base / "nsd_expdesign.mat"
    if mat_path.exists():
        return mat_path
    raise FileNotFoundError(f"Could not find nsd_expdesign.mat under {base}")


def _derive_stim_ids_from_nsd_design(
    nsd_design_dir: str | Path | None,
    subject_num: int,
    num_trials: int = 37 * 750,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError("scipy is required to derive stim IDs from nsd_expdesign.mat") from exc

    mat_path = _resolve_nsd_expdesign_path(nsd_design_dir)
    stim_order = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    if "masterordering" not in stim_order or "subjectim" not in stim_order:
        raise KeyError(f"{mat_path} missing required keys: masterordering and subjectim")

    masterordering = np.asarray(stim_order["masterordering"], dtype=np.int64).reshape(-1)
    subjectim = np.asarray(stim_order["subjectim"], dtype=np.int64)
    if subjectim.ndim != 2:
        raise ValueError(f"subjectim expected 2D, got shape={subjectim.shape}")

    subject_row = subject_num - 1
    if subject_row < 0 or subject_row >= subjectim.shape[0]:
        raise ValueError(f"subject_num={subject_num} out of range for subjectim shape={subjectim.shape}")

    trial_limit = min(int(num_trials), int(masterordering.shape[0]))
    train_ids: dict[int, None] = {}
    test_ids: dict[int, None] = {}
    for idx in range(trial_limit):
        ordered = int(masterordering[idx])
        if ordered <= 0 or ordered > subjectim.shape[1]:
            raise ValueError(
                f"masterordering[{idx}]={ordered} out of bounds for subjectim second dim={subjectim.shape[1]}"
            )
        nsd_id = int(subjectim[subject_row, ordered - 1]) - 1
        if ordered > 1000:
            if nsd_id not in train_ids:
                train_ids[nsd_id] = None
        else:
            if nsd_id not in test_ids:
                test_ids[nsd_id] = None

    return np.asarray(list(train_ids.keys()), dtype=np.int64), np.asarray(list(test_ids.keys()), dtype=np.int64)


def _load_train_test_stim_ids(
    train_stim_path: Path,
    test_stim_path: Path,
    subject_num: int,
    nsd_design_dir: str | Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    # Use memmap for shape introspection to avoid loading very large image arrays into RAM.
    train_stim = np.load(train_stim_path, mmap_mode="r")
    test_stim = np.load(test_stim_path, mmap_mode="r")

    if train_stim.ndim == 1 and test_stim.ndim == 1:
        return np.asarray(train_stim, dtype=np.int64), np.asarray(test_stim, dtype=np.int64)

    train_ids, test_ids = _derive_stim_ids_from_nsd_design(
        nsd_design_dir=nsd_design_dir,
        subject_num=subject_num,
    )
    if train_stim.shape[0] != len(train_ids) or test_stim.shape[0] != len(test_ids):
        raise ValueError(
            "Derived stim IDs do not match processed stim arrays. "
            f"train_stim_shape={train_stim.shape}, test_stim_shape={test_stim.shape}, "
            f"derived_train_ids={len(train_ids)}, derived_test_ids={len(test_ids)}"
        )
    return train_ids, test_ids


def load_processed_splits(
    processed_subject_dir: str | Path,
    subject_num: int = 1,
    preferred_mask: str = "nsdgeneral",
    nsd_design_dir: str | Path | None = None,
) -> ProcessedSplitData:
    """
    Load preprocessed NSD train/test arrays produced by brain-diffuser utilities.
    """
    base = resolve_path(processed_subject_dir)
    sub = _subject_suffix(subject_num)

    train_fmri_path = base / f"nsd_train_fmriavg_{preferred_mask}_{sub}.npy"
    test_fmri_path = base / f"nsd_test_fmriavg_{preferred_mask}_{sub}.npy"
    train_stim_path = base / f"nsd_train_stim_{sub}.npy"
    test_stim_path = base / f"nsd_test_stim_{sub}.npy"

    required = [train_fmri_path, test_fmri_path, train_stim_path, test_stim_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing processed split files: {missing}")

    train_fmri = np.load(train_fmri_path)
    test_fmri = np.load(test_fmri_path)
    train_stim_ids, test_stim_ids = _load_train_test_stim_ids(
        train_stim_path=train_stim_path,
        test_stim_path=test_stim_path,
        subject_num=subject_num,
        nsd_design_dir=nsd_design_dir,
    )

    if train_fmri.shape[0] != len(train_stim_ids) or test_fmri.shape[0] != len(test_stim_ids):
        raise ValueError(
            "fMRI/stim-id sample count mismatch: "
            f"train_fmri={train_fmri.shape[0]} train_ids={len(train_stim_ids)} "
            f"test_fmri={test_fmri.shape[0]} test_ids={len(test_stim_ids)}"
        )

    return ProcessedSplitData(
        train_fmri=train_fmri,
        test_fmri=test_fmri,
        train_stim_ids=train_stim_ids,
        test_stim_ids=test_stim_ids,
    )


def build_manifest(
    train_stim_ids: np.ndarray,
    test_stim_ids: np.ndarray,
    output_path: str | Path,
    subject: str = "subj01",
    approx_trials_per_session: int = 750,
) -> Path:
    """
    Create a split manifest indexed by NSD stimulus id.

    Session/trial columns are deterministic placeholders when direct per-session
    event logs are not yet parsed.
    """

    def _rows(stim_ids: np.ndarray, split: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, stim_id in enumerate(stim_ids.astype(np.int64).tolist()):
            hdf5_index = stim_id - 1 if stim_id > 0 else stim_id
            rows.append(
                {
                    "subject": subject,
                    "split": split,
                    "trial_index": idx,
                    "nsd_stim_id": int(stim_id),
                    "hdf5_index": int(hdf5_index),
                    "beta_session": int(idx // approx_trials_per_session) + 1,
                    "beta_trial": int(idx % approx_trials_per_session),
                }
            )
        return rows

    frame = pd.DataFrame(_rows(train_stim_ids, "train") + _rows(test_stim_ids, "test"))
    out = resolve_path(output_path)
    ensure_dir(out.parent)

    try:
        frame.to_parquet(out, index=False)
    except Exception:
        fallback = out.with_suffix(".csv")
        frame.to_csv(fallback, index=False)
        return fallback

    return out


def split_unique_stim_ids(data: ProcessedSplitData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique train, test, and all ids with stable ordering."""
    train_unique = np.unique(data.train_stim_ids)
    test_unique = np.unique(data.test_stim_ids)
    all_unique = np.unique(np.concatenate([train_unique, test_unique], axis=0))
    return train_unique, test_unique, all_unique
