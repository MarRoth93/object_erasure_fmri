#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.data.nsd_dataset import build_phase_a_datasets
from object_erasure.utils.io import load_yaml
from object_erasure.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick Phase-A dataloader shape check")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    log = setup_logger("debug_phase_a")

    datasets = build_phase_a_datasets(cfg)
    loader = DataLoader(datasets.train, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))

    log.info("train samples=%d test samples=%d", len(datasets.train), len(datasets.test))
    log.info("batch image shape=%s", tuple(batch["image"].shape))
    log.info("batch fmri shape=%s", tuple(batch["fmri"].shape))
    log.info("batch stim ids shape=%s", tuple(batch["stim_id"].shape))


if __name__ == "__main__":
    main()
