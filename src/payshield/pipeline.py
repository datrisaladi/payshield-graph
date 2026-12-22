"""Shared runtime loader for CLI, evaluation harness, and FastAPI server."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from payshield.config import ARTIFACTS_DIR, DB_PATH
from payshield.features import SplitBundle, load_sql_features, make_chronological_splits
from payshield.graph_builder import build_entity_graph, compute_point_in_time_graph_features
from payshield.models.gnn_model import (
    GNNArtifacts,
    load_gnn_artifacts,
    predict_gnn,
    save_gnn_artifacts,
    train_gnn_model,
)
from payshield.models.rules_baseline import score_rules
from payshield.models.tabular_model import (
    TabularArtifacts,
    load_tabular_artifacts,
    predict_tabular,
    save_tabular_artifacts,
    train_tabular_models,
)
from payshield.rag import HybridPolicyRetriever


@dataclass
class PreparedData:
    df: pd.DataFrame
    edge_lists: dict[str, list[tuple[int, int]]]
    splits: SplitBundle


@dataclass
class RuntimeContext:
    prepared: PreparedData
    tabular: TabularArtifacts
    gnn: GNNArtifacts
    rules_scores: np.ndarray
    tabular_scores: np.ndarray
    gnn_scores: np.ndarray
    ensemble_scores: np.ndarray
    retriever: HybridPolicyRetriever
    entity_graph: nx.Graph
    tx_to_row: dict[str, int]


def prepare_data(db_path: Path = DB_PATH) -> PreparedData:
    base_df = load_sql_features(db_path)
    g_df, edge_lists = compute_point_in_time_graph_features(base_df)
    full_df = pd.concat([base_df.reset_index(drop=True), g_df.reset_index(drop=True)], axis=1)
    splits = make_chronological_splits(full_df, simulate_label_delay=True)
    return PreparedData(df=full_df, edge_lists=edge_lists, splits=splits)


def train_and_save_all(db_path: Path = DB_PATH, epochs: int = 90) -> dict:
    prepared = prepare_data(db_path)
    df = prepared.df
    splits = prepared.splits

    tabular = train_tabular_models(df, splits.delayed_label_mask)
    save_tabular_artifacts(tabular)

    gnn, _ = train_gnn_model(df, prepared.edge_lists, splits.delayed_label_mask, splits.val_idx, epochs=epochs)
    save_gnn_artifacts(gnn)

    return {
        "rows": len(df),
        "train_rows": len(splits.train_idx),
        "train_confirmed_labels": int(splits.delayed_label_mask.sum()),
        "val_rows": len(splits.val_idx),
        "test_rows": len(splits.test_idx),
        "gnn_val_pr_auc": round(gnn.best_val_pr_auc, 4),
        "gnn_device": gnn.device_used,
    }


def load_runtime(db_path: Path = DB_PATH) -> RuntimeContext:
    prepared = prepare_data(db_path)
    tab_path = ARTIFACTS_DIR / "tabular_models.joblib"
    gnn_path = ARTIFACTS_DIR / "graphsage_model.pt"
    if not tab_path.exists() or not gnn_path.exists():
        train_and_save_all(db_path)

    tabular = load_tabular_artifacts(tab_path)
    gnn = load_gnn_artifacts(gnn_path)

    rules_scores = score_rules(prepared.df)
    tabular_scores = predict_tabular(tabular, prepared.df, model_kind="hgb")
    gnn_scores = predict_gnn(gnn, prepared.df, prepared.edge_lists)
    ensemble_scores = np.clip(0.50 * tabular_scores + 0.40 * gnn_scores + 0.10 * rules_scores, 0.0, 1.0)

    retriever = HybridPolicyRetriever()
    entity_graph = build_entity_graph(prepared.df, up_to_ts=None)
    tx_to_row = {tx_id: idx for idx, tx_id in enumerate(prepared.df["tx_id"].tolist())}

    return RuntimeContext(
        prepared=prepared,
        tabular=tabular,
        gnn=gnn,
        rules_scores=rules_scores,
        tabular_scores=tabular_scores,
        gnn_scores=gnn_scores,
        ensemble_scores=ensemble_scores,
        retriever=retriever,
        entity_graph=entity_graph,
        tx_to_row=tx_to_row,
    )
