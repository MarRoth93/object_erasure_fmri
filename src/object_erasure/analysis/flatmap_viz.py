from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_delta_summary_plots(delta: np.ndarray, corr: np.ndarray, output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig1 = plt.figure(figsize=(7, 4))
    plt.hist(corr, bins=60)
    plt.title("Voxel-wise Correlation Distribution")
    plt.xlabel("Correlation")
    plt.ylabel("Count")
    corr_path = out / "voxel_corr_hist.png"
    fig1.tight_layout()
    fig1.savefig(corr_path, dpi=150)
    plt.close(fig1)
    saved.append(corr_path)

    fig2 = plt.figure(figsize=(7, 4))
    abs_delta = np.abs(delta).mean(axis=0)
    plt.plot(abs_delta)
    plt.title("Mean Absolute Delta per Voxel")
    plt.xlabel("Voxel Index")
    plt.ylabel("Mean |Delta|")
    delta_path = out / "voxel_delta_curve.png"
    fig2.tight_layout()
    fig2.savefig(delta_path, dpi=150)
    plt.close(fig2)
    saved.append(delta_path)

    return saved
