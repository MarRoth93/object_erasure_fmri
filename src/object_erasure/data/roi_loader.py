from __future__ import annotations

from pathlib import Path

import numpy as np

VISUAL_ROI_DEFAULT_KEYWORDS = ("v1", "v2", "v3", "v4", "loc", "floc", "hvc", "nsdgeneral")


def list_roi_files(roi_dir: str | Path) -> list[Path]:
    base = Path(roi_dir)
    if not base.exists():
        raise FileNotFoundError(f"ROI directory not found: {base}")

    files = [
        path
        for path in sorted(base.iterdir())
        if path.is_file()
        and (
            path.suffix in {".npy", ".mgz", ".nii"}
            or path.name.endswith(".nii.gz")
            or path.name.endswith(".mat")
        )
    ]
    return files


def _matches_keywords(path: Path, keywords: tuple[str, ...]) -> bool:
    name = path.name.lower()
    return any(keyword in name for keyword in keywords)


def _load_mask(path: Path) -> np.ndarray:
    name = path.name.lower()

    if path.suffix == ".npy":
        array = np.load(path)
        return np.asarray(array).astype(bool).ravel()

    if name.endswith(".nii") or name.endswith(".nii.gz") or path.suffix == ".mgz":
        import nibabel as nib

        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)
        return (data > 0).astype(bool).ravel()

    if path.suffix == ".mat":
        from scipy.io import loadmat

        mat = loadmat(path)
        for key, value in mat.items():
            if key.startswith("__"):
                continue
            arr = np.asarray(value)
            if arr.size > 0:
                return (arr > 0).astype(bool).ravel()

    raise ValueError(f"Unsupported ROI file format: {path}")


def load_visual_roi_mask(
    roi_dir: str | Path,
    preferred_mask: str = "nsdgeneral",
    keywords: tuple[str, ...] = VISUAL_ROI_DEFAULT_KEYWORDS,
) -> tuple[np.ndarray, list[str]]:
    """
    Load a visual ROI mask.

    Priority:
    1) Any mask matching preferred_mask in filename.
    2) Union of masks matching visual keywords.
    """
    files = list_roi_files(roi_dir)

    preferred = [path for path in files if preferred_mask.lower() in path.name.lower()]
    if preferred:
        mask = _load_mask(preferred[0])
        return mask, [preferred[0].name]

    matching = [path for path in files if _matches_keywords(path, keywords)]
    if not matching:
        raise FileNotFoundError(
            f"No ROI files matched keywords {keywords} in {roi_dir}. "
            f"Available: {[p.name for p in files]}"
        )

    masks = [_load_mask(path) for path in matching]
    target_len = min(mask.size for mask in masks)
    clipped = [mask[:target_len] for mask in masks]
    union = np.logical_or.reduce(clipped)
    return union.astype(bool), [path.name for path in matching]
