"""Verify chronological splitting, delayed label withholding, and tabular/GNN pipelines."""

from __future__ import annotations

from pathlib import Path

from payshield.data_gen import generate_dataset
from payshield.eval.benchmark import run_benchmark
from payshield.models.gnn_model import train_gnn_model
from payshield.models.tabular_model import train_tabular_models
from payshield.pipeline import prepare_data


def test_chronological_split_and_delayed_labels(tmp_path: Path) -> None:
    db = tmp_path / "ml.db"
    generate_dataset(db, seed=11, horizon_days=60)
    prep = prepare_data(db)
    splits = prep.splits

    assert prep.df.iloc[splits.train_idx]["ts"].max() <= prep.df.iloc[splits.val_idx]["ts"].min()
    assert prep.df.iloc[splits.val_idx]["ts"].max() <= prep.df.iloc[splits.test_idx]["ts"].min()
    assert int(splits.delayed_label_mask.sum()) < len(splits.train_idx)

    tab = train_tabular_models(prep.df, splits.delayed_label_mask)
    gnn, probs = train_gnn_model(prep.df, prep.edge_lists, splits.delayed_label_mask, splits.val_idx, epochs=12)
    assert probs.shape[0] == len(prep.df)
    assert 0.0 <= float(probs.min()) and float(probs.max()) <= 1.0
    assert gnn.best_val_pr_auc >= 0.0
    assert tab.feature_names


def test_benchmark_metrics_sane() -> None:
    report = run_benchmark(write_reports=False)
    assert len(report["ablations"]) == 5
    assert report["scenario_recall"]["ensemble"]["mule_collusion"]["count"] > 0
    assert report["safety"]["pii_redaction_pass_rate"] == 1.0
    assert report["safety"]["injection_detection_rate"] >= 0.95
    assert report["agent_and_rag"]["tool_call_validity"] == 1.0
