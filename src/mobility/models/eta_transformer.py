"""DeepETA-style Transformer for trip duration.

Every input becomes a token:
  * categorical tokens  - pickup zone, dropoff zone, their boroughs, hour, weekday (learned embeddings)
  * continuous tokens   - one token per numeric feature: value * w_i + b_i (FT-Transformer style)
  * a [CLS] token       - its final state feeds the regression head

Self-attention lets the model learn interactions such as "zone 132 (JFK) -> Manhattan
at 17h on a rainy weekday" without hand-crafted crosses. The target is log1p(minutes)
trained with L1, so the model estimates the conditional median duration.

The `ablation` flags switch parts of the model off for the ablation study.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from mobility.features.common import N_ZONE_IDS
from mobility.features.eta import CONTINUOUS, WEATHER
from mobility.runtime import configure_torch

log = logging.getLogger(__name__)
configure_torch()


@dataclass
class TransformerConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 2048
    epochs: int = 6
    lr: float = 2e-3
    weight_decay: float = 1e-4
    # ablation switches
    use_zone_embeddings: bool = True  # False -> only borough-level location tokens
    use_weather: bool = True
    use_attention: bool = True  # False -> concatenate tokens into an MLP (same embeddings, no attention)
    seed: int = 7


class ETATransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig, n_boroughs: int, continuous: list[str]):
        super().__init__()
        self.cfg = cfg
        self.continuous = continuous
        d = cfg.d_model
        self.zone = nn.Embedding(N_ZONE_IDS, d) if cfg.use_zone_embeddings else None
        self.borough = nn.Embedding(n_boroughs + 1, d)
        self.hour = nn.Embedding(24, d)
        self.dow = nn.Embedding(7, d)
        # role embeddings tell pickup tokens from dropoff tokens
        self.role = nn.Parameter(torch.zeros(2, d))
        self.num_w = nn.Parameter(torch.randn(len(continuous), d) * 0.02)
        self.num_b = nn.Parameter(torch.zeros(len(continuous), d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        n_tokens = 1 + (4 if cfg.use_zone_embeddings else 2) + 2 + len(continuous)
        if cfg.use_attention:
            layer = nn.TransformerEncoderLayer(
                d, cfg.n_heads, dim_feedforward=4 * d, dropout=cfg.dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
            head_in = d
        else:
            self.encoder = None
            head_in = n_tokens * d
        self.norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(
            nn.Linear(head_in, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, 1)
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        # cat columns: pu, do, pu_borough, do_borough, hour, dow
        pu, do, pb, db, hour, dow = cat.unbind(-1)
        tokens = []
        if self.zone is not None:
            tokens += [self.zone(pu) + self.role[0], self.zone(do) + self.role[1]]
        tokens += [
            self.borough(pb) + self.role[0],
            self.borough(db) + self.role[1],
            self.hour(hour),
            self.dow(dow),
        ]
        x = torch.stack(tokens, dim=1)
        x_num = num.unsqueeze(-1) * self.num_w + self.num_b
        x = torch.cat([self.cls.expand(len(cat), -1, -1), x, x_num], dim=1)
        h = self.encoder(x)[:, 0] if self.encoder is not None else x.flatten(1)
        return self.head(self.norm(h)).squeeze(-1)


class TransformerETA:
    """sklearn-style wrapper: scaling, training loop with early stopping, inference."""

    name = "transformer"

    def __init__(self, cfg: TransformerConfig, n_boroughs: int):
        self.cfg = cfg
        self.n_boroughs = n_boroughs
        self.continuous = [c for c in CONTINUOUS if cfg.use_weather or c not in WEATHER]
        self.model: ETATransformer | None = None
        self.history: list[dict] = []

    # ---- tensors -----------------------------------------------------------------
    def _tensors(self, X: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        cat = torch.as_tensor(
            X[["pu", "do", "pu_borough", "do_borough", "hour", "dow"]].to_numpy(dtype=np.int64)
        )
        num = (X[self.continuous].to_numpy(dtype=np.float32) - self.mean) / self.std
        return cat, torch.as_tensor(num, dtype=torch.float32)

    # ---- training ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> TransformerETA:
        torch.manual_seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)
        num = X[self.continuous].to_numpy(dtype=np.float32)
        self.mean, self.std = num.mean(0), num.std(0) + 1e-6
        self.model = ETATransformer(self.cfg, self.n_boroughs, self.continuous)

        cat_tr, num_tr = self._tensors(X)
        y_tr = torch.as_tensor(np.log1p(y), dtype=torch.float32)
        with torch.no_grad():  # start from the median duration instead of exp(0) = 1 minute
            self.model.head[-1].bias.fill_(float(y_tr.median()))
        n = len(y_tr)
        steps = self.cfg.epochs * int(np.ceil(n / self.cfg.batch_size))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.cfg.lr, total_steps=steps, pct_start=0.1)
        loss_fn = nn.L1Loss()

        best_mae, best_state = np.inf, None
        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            self.model.train()
            perm = torch.as_tensor(rng.permutation(n))
            total = 0.0
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i : i + self.cfg.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(self.model(cat_tr[idx], num_tr[idx]), y_tr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            val_mae = float(np.mean(np.abs(self.predict(X_val) - y_val)))
            self.history.append({"epoch": epoch + 1, "train_l1_log": total / n, "val_mae_min": val_mae})
            log.info(
                "epoch %d  train L1(log) %.4f  val MAE %.3f min  (%.0fs)",
                epoch + 1,
                total / n,
                val_mae,
                time.time() - t0,
            )
            if val_mae < best_mae:
                best_mae, best_state = val_mae, copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, X: pd.DataFrame, batch_size: int = 32768) -> np.ndarray:
        self.model.eval()
        cat, num = self._tensors(X)
        out = [
            self.model(cat[i : i + batch_size], num[i : i + batch_size])
            for i in range(0, len(cat), batch_size)
        ]
        return np.clip(np.expm1(torch.cat(out).numpy()), 1.0, None)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    # ---- persistence -------------------------------------------------------------------
    def state(self) -> dict:
        return {
            "cfg": asdict(self.cfg),
            "n_boroughs": self.n_boroughs,
            "mean": self.mean,
            "std": self.std,
            "weights": self.model.state_dict(),
        }

    @classmethod
    def from_state(cls, state: dict) -> TransformerETA:
        obj = cls(TransformerConfig(**state["cfg"]), state["n_boroughs"])
        obj.mean, obj.std = state["mean"], state["std"]
        obj.model = ETATransformer(obj.cfg, obj.n_boroughs, obj.continuous)
        obj.model.load_state_dict(state["weights"])
        obj.model.eval()
        return obj
