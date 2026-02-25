from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DualHeadMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, clip_dim: int, dino_dim: int, dropout: float = 0.2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.clip_head = nn.Linear(hidden_dim, clip_dim)
        self.dino_head = nn.Linear(hidden_dim, dino_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)
        return self.clip_head(z), self.dino_head(z)


@dataclass
class MLPTrainResult:
    model: DualHeadMLP
    metrics: dict[str, float]


def _mean_cosine_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    y_true = torch.nn.functional.normalize(y_true, dim=-1)
    y_pred = torch.nn.functional.normalize(y_pred, dim=-1)
    return (y_true * y_pred).sum(dim=-1).mean()


def train_mlp_decoder(
    x_train: np.ndarray,
    y_clip_train: np.ndarray,
    y_dino_train: np.ndarray,
    x_val: np.ndarray,
    y_clip_val: np.ndarray,
    y_dino_val: np.ndarray,
    hidden_dim: int = 4096,
    dropout: float = 0.2,
    lr: float = 1.0e-4,
    weight_decay: float = 1.0e-5,
    epochs: int = 30,
    batch_size: int = 128,
    device: str | None = None,
) -> MLPTrainResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_clip_train_t = torch.tensor(y_clip_train, dtype=torch.float32)
    y_dino_train_t = torch.tensor(y_dino_train.reshape(len(y_dino_train), -1), dtype=torch.float32)

    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_clip_val_t = torch.tensor(y_clip_val, dtype=torch.float32)
    y_dino_val_t = torch.tensor(y_dino_val.reshape(len(y_dino_val), -1), dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(x_train_t, y_clip_train_t, y_dino_train_t),
        batch_size=batch_size,
        shuffle=True,
    )

    model = DualHeadMLP(
        in_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        clip_dim=y_clip_train_t.shape[1],
        dino_dim=y_dino_train_t.shape[1],
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse = nn.MSELoss()

    best_state = None
    best_val = float("inf")

    for _ in range(epochs):
        model.train()
        for xb, ycb, ydb in train_loader:
            xb = xb.to(device)
            ycb = ycb.to(device)
            ydb = ydb.to(device)

            pred_c, pred_d = model(xb)
            loss = mse(pred_c, ycb) + mse(pred_d, ydb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_c_val, pred_d_val = model(x_val_t.to(device))
            val_loss = mse(pred_c_val, y_clip_val_t.to(device)) + mse(pred_d_val, y_dino_val_t.to(device))
            if float(val_loss.item()) < best_val:
                best_val = float(val_loss.item())
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_c_val, pred_d_val = model(x_val_t.to(device))
        clip_cos = float(_mean_cosine_torch(y_clip_val_t.to(device), pred_c_val).item())
        dino_mse = float(torch.mean((pred_d_val - y_dino_val_t.to(device)) ** 2).item())

    return MLPTrainResult(
        model=model,
        metrics={
            "clip_cosine_mean": clip_cos,
            "dino_mse": dino_mse,
            "val_loss": best_val,
        },
    )


def save_mlp_decoder(result: MLPTrainResult, output_dir: str | Path, dino_target_shape: tuple[int, ...]) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.save(result.model.state_dict(), out / "mlp_decoder.pt")
    torch.save(
        {
            "metrics": result.metrics,
            "dino_target_shape": dino_target_shape,
        },
        out / "mlp_decoder_meta.pt",
    )
