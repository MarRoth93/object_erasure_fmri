#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.analysis.compare_voxels import compare_voxel_arrays
from object_erasure.analysis.flatmap_viz import save_delta_summary_plots
from object_erasure.data.nsd_index import load_processed_splits
from object_erasure.utils.io import load_yaml
from object_erasure.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze original vs simulated voxel responses")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--simulated-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    log = setup_logger("analyze")

    split_data = load_processed_splits(
        processed_subject_dir=cfg["paths"]["processed_subject_dir"],
        subject_num=int(cfg["project"]["subject_num"]),
        preferred_mask=cfg["roi"].get("preferred_mask", "nsdgeneral"),
        nsd_design_dir=cfg["paths"].get("nsd_design_dir"),
    )

    simulated_path = args.simulated_path or str(Path(cfg["outputs"]["predicted_dir"]) / "simulated_voxels_test.npy")
    simulated = np.load(simulated_path)
    original = split_data.test_fmri.astype(np.float32)

    summary = compare_voxel_arrays(
        original=original,
        simulated=simulated,
        output_dir=cfg["outputs"]["analysis_dir"],
    )
    log.info("summary: %s", summary)

    delta = np.load(Path(cfg["outputs"]["analysis_dir"]) / "voxel_delta.npy")
    corr = np.load(Path(cfg["outputs"]["analysis_dir"]) / "voxel_correlation.npy")
    paths = save_delta_summary_plots(delta=delta, corr=corr, output_dir=cfg["outputs"]["analysis_dir"])
    log.info("plots: %s", [str(p) for p in paths])


if __name__ == "__main__":
    main()
