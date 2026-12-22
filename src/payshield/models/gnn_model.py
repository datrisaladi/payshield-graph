"""Ablation 3: Pure-PyTorch GraphSAGE-style model over causal entity-linked transaction graphs.

Using directed causal edges (earlier_tx -> current_tx) avoids future neighbor leakage while
keeping the model lightweight and runnable without PyTorch Geometric binary dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

from payshield.config import ARTIFACTS_DIR, GRAPH_FEATURES, NUMERIC_FEATURES, SEED


def _build_normalized_adj(n: int, edge_lists: dict[str, list[tuple[int, int]]], device: torch.device) -> torch.Tensor:
    """Build row-normalized sparse adjacency matrix across shared seller/buyer/device/ip/card edges."""
    # Higher weights on shared device/ip/card edges reflect stronger ring collusion signal.
    rel_weights = {
        "seller": 0.45,
        "buyer": 0.45,
        "device": 1.25,
        "ip": 1.15,
        "card": 1.35,
    }
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for rel, edges in edge_lists.items():
        w = rel_weights.get(rel, 1.0)
        for src, dst in edges:
            # Message flows from earlier transaction src -> current transaction dst
            rows.append(dst)
            cols.append(src)
            vals.append(w)

    if not rows:
        idx = torch.arange(n, device=device)
        return torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(n, device=device), (n, n)).coalesce()

    row_t = torch.tensor(rows, dtype=torch.long)
    col_t = torch.tensor(cols, dtype=torch.long)
    val_t = torch.tensor(vals, dtype=torch.float32)

    deg = torch.zeros(n, dtype=torch.float32)
    deg.scatter_add_(0, row_t, val_t)
    norm_val = val_t / torch.clamp(deg[row_t], min=1.0)

    indices = torch.stack([row_t, col_t]).to(device)
    values = norm_val.to(device)
    return torch.sparse_coo_tensor(indices, values, (n, n), check_invariants=False).coalesce()


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.sparse.mm(adj, x)
        h = self.self_lin(x) + self.neigh_lin(neigh)
        return self.dropout(F.gelu(self.norm(h)))


class TransactionGraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.sage1 = GraphSAGELayer(hidden_dim, hidden_dim, dropout=dropout)
        self.sage2 = GraphSAGELayer(hidden_dim, hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = self.input_proj(x)
        h1 = self.sage1(h0, adj) + h0
        h2 = self.sage2(h1, adj) + h1
        # Residual skip from local node representation preserves non-ring fraud signals
        logits = self.head(torch.cat([h0, h2], dim=-1)).squeeze(-1)
        return logits


@dataclass
class GNNArtifacts:
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray
    state_dict: dict
    hidden_dim: int
    best_val_pr_auc: float
    device_used: str


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            # Verify CUDA runtime actually allocates before training.
            _ = torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except RuntimeError:
            return torch.device("cpu")
    return torch.device("cpu")


def train_gnn_model(
    df: pd.DataFrame,
    edge_lists: dict[str, list[tuple[int, int]]],
    train_mask: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 90,
    hidden_dim: int = 64,
    lr: float = 3e-3,
    seed: int = SEED,
) -> tuple[GNNArtifacts, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _pick_device()

    cols = list(NUMERIC_FEATURES) + list(GRAPH_FEATURES)
    raw_X = df[cols].to_numpy(dtype=np.float32)
    y = df["is_fraud"].to_numpy(dtype=np.float32)

    mean = raw_X[train_mask].mean(axis=0)
    std = np.where(raw_X[train_mask].std(axis=0) > 1e-6, raw_X[train_mask].std(axis=0), 1.0)
    X_norm = np.clip((raw_X - mean) / std, -8.0, 8.0)

    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    train_idx_t = torch.tensor(np.flatnonzero(train_mask), dtype=torch.long, device=device)
    adj = _build_normalized_adj(len(df), edge_lists, device)

    pos = max(1.0, float(y[train_mask].sum()))
    neg = max(1.0, float((y[train_mask] == 0).sum()))
    pos_weight = torch.tensor([float(np.clip(neg / pos, 1.0, 12.0))], device=device)

    model = TransactionGraphSAGE(in_dim=len(cols), hidden_dim=hidden_dim, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_pr = -1.0
    best_state = None
    val_y = y[val_idx]

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X_t, adj)
        loss = loss_fn(logits[train_idx_t], y_t[train_idx_t])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X_t, adj)).detach().cpu().numpy()
            pr = float(average_precision_score(val_y, probs[val_idx])) if val_y.sum() > 0 else 0.0
            if pr > best_pr:
                best_pr = pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_probs = torch.sigmoid(model(X_t, adj)).detach().cpu().numpy().astype(np.float32)

    artifacts = GNNArtifacts(
        feature_names=cols,
        mean=mean,
        std=std,
        state_dict=best_state or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        hidden_dim=hidden_dim,
        best_val_pr_auc=best_pr,
        device_used=str(device),
    )
    return artifacts, all_probs


def predict_gnn(
    artifacts: GNNArtifacts,
    df: pd.DataFrame,
    edge_lists: dict[str, list[tuple[int, int]]],
) -> np.ndarray:
    device = _pick_device()
    raw_X = df[artifacts.feature_names].to_numpy(dtype=np.float32)
    X_norm = np.clip((raw_X - artifacts.mean) / artifacts.std, -8.0, 8.0)
    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    adj = _build_normalized_adj(len(df), edge_lists, device)

    model = TransactionGraphSAGE(in_dim=len(artifacts.feature_names), hidden_dim=artifacts.hidden_dim, dropout=0.0).to(device)
    model.load_state_dict(artifacts.state_dict)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_t, adj)).detach().cpu().numpy().astype(np.float32)


def save_gnn_artifacts(artifacts: GNNArtifacts, path=None) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    target = path or (ARTIFACTS_DIR / "graphsage_model.pt")
    torch.save(
        {
            "feature_names": artifacts.feature_names,
            "mean": artifacts.mean,
            "std": artifacts.std,
            "state_dict": artifacts.state_dict,
            "hidden_dim": artifacts.hidden_dim,
            "best_val_pr_auc": artifacts.best_val_pr_auc,
            "device_used": artifacts.device_used,
        },
        target,
    )


def load_gnn_artifacts(path=None) -> GNNArtifacts:
    target = path or (ARTIFACTS_DIR / "graphsage_model.pt")
    payload = torch.load(target, map_location="cpu", weights_only=False)
    return GNNArtifacts(**payload)
