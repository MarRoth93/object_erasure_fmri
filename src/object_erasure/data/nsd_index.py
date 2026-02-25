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


def load_processed_splits(
    processed_subject_dir: str | Path,
    subject_num: int = 1,
    preferred_mask: str = "nsdgeneral",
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

    return ProcessedSplitData(
        train_fmri=np.load(train_fmri_path),
        test_fmri=np.load(test_fmri_path),
        train_stim_ids=np.load(train_stim_path).astype(np.int64),
        test_stim_ids=np.load(test_stim_path).astype(np.int64),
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
