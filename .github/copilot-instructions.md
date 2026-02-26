# Copilot Instructions — object_erasure

## Project overview

NSD (Natural Scenes Dataset) subj01 pipeline: decode fMRI → visual features → reconstructed images → object erasure → re-encode → voxel comparison. Runs on an HPC cluster via SLURM.

## Architecture & pipeline stages

```
data (nsd_index, nsd_dataset, roi_loader)
  → features (extract_clip, extract_dino)       # stage 1: parallel
    → models/decoder (ridge, MLP)               # stage 2: sequential
      → generation (reconstruct → segment → inpaint)  # stage 3
    → models/encoder (ridge)                    # stage 2b: parallel with decoder
      → analysis (compare_voxels, flatmap_viz)  # stage 4: joins both branches
```

Each stage has a matching script in `scripts/` and SLURM job in `slurm/`. The pipeline is submitted as a DAG via `slurm/submit_pipeline.sh` using `--dependency=afterok`.

## Config system

**Plain YAML + argparse** — NOT Hydra composition despite the dependency being present. Scripts load configs with `load_yaml()` from `object_erasure.utils.io` and access values via dict subscripting:

```python
cfg = load_yaml("configs/data.yaml")
out = cfg["outputs"]["clip_latents"]   # always dict access, never OmegaConf
```

Four config files: `data.yaml` (paths/data/extraction), `model_decoder.yaml`, `model_encoder.yaml`, `generation.yaml`. All paths are absolute (hardcoded to `/home/rothermm/`).

## Script template (follow exactly)

Every script in `scripts/` uses this structure — replicate it for new scripts:

```python
from __future__ import annotations          # required in ALL files
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))       # scripts don't rely on pip install
```

- `parse_args() → argparse.Namespace` with `--config` defaulting to `data.yaml`
- `main() → None` as sole entry point under `if __name__ == "__main__":` guard

## Import conventions

- `from __future__ import annotations` at top of **every** file (enables `str | Path` union syntax)
- Heavy ML libraries (`open_clip`, `diffusers`, `transformers`, `timm`, `cv2`) are imported **inside function bodies** with `try/except ImportError` and descriptive re-raise
- Subpackage `__init__.py` files are docstring-only (no re-exports); import specific modules directly: `from object_erasure.models.ridge_decoder import train_ridge_decoder`

## Latent file format

All `.pt` feature files use a standard dict payload:

```python
{"stim_ids": Tensor, "latents": Tensor, "model_name": str, "sha256": str}
```

A sidecar `.json` metadata file accompanies each. Loading always uses `torch.load(path, map_location="cpu")`.

## Critical pattern: latent alignment

Both `train_decoder.py` and `train_encoder.py` implement `_align_latents()` / `_align()` to reorder latent arrays by stim-ID index matching. Any new code working with latents + fMRI must maintain this alignment — stim_id ordering between features and brain data is NOT guaranteed to match.

## Device handling

Use the established pattern everywhere:

```python
device = device or ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.startswith("cuda") else torch.float32
```

## Testing & validation

No formal test suite exists. Validation is done via:
- Notebooks in `notebooks/` (reconstruction examples, mask quality, original vs. simulated fMRI)
- `scripts/check_paths.py` for config path validation
- Guard clauses with descriptive errors (shape mismatches, missing files) at function entry

## Environment

- Conda env `objerase_nsd` from `environment.yml` (Python 3.10, PyTorch 2.5, CUDA 12.1)
- `pyproject.toml` declares a pip-installable package from `src/` but scripts use `sys.path` injection instead
- Activate: `conda activate objerase_nsd`
