# object_erasure

Cluster-ready NSD `subj01` pipeline for bidirectional decoding/encoding with CLIP + DINO latents, reconstruction, object erasure, and voxel analysis.

## Expected deployment path

The code is written to run from:

- `/home/rothermm/object_erasure`

and store large outputs/logs in:

- `/home/rothermm/object_erasure/outputs`
- `/home/rothermm/object_erasure/logs`

## Quick start on cluster

1. Create the environment:
   - `conda env create -f environment.yml`
   - `conda activate objerase_nsd`
2. Ensure output directories exist:
   - `mkdir -p /home/rothermm/object_erasure/{logs,outputs/{manifests,features,models,predictions,reconstructions,masks,inpainted,analysis}}`
3. Validate data config:
   - `python scripts/extraction.py --mode clip --max-images 128`
4. Submit full pipeline:
   - `bash slurm/submit_pipeline.sh`

## Data assumptions

Absolute NSD paths in `configs/data.yaml` point to the existing brain-diffuser data layout:

- `/home/rothermm/brain-diffuser/data/nsddata/...`
- `/home/rothermm/brain-diffuser/data/nsddata_stimuli/...`
- `/home/rothermm/brain-diffuser/data/nsddata_betas/...`
- `/home/rothermm/brain-diffuser/data/processed_data/subj01`

## Main entrypoints

- `scripts/extraction.py`
- `scripts/train_decoder.py`
- `scripts/generate.py`
- `scripts/train_encoder.py`
- `scripts/analyze.py`

Default DINO extraction model is the largest natural-image DINOv3 checkpoint:
- `facebook/dinov3-vit7b16-pretrain-lvd1689m`

## SLURM scripts

See `slurm/` for resource-sized jobs and `slurm/submit_pipeline.sh` for dependency chaining via `afterok`.
