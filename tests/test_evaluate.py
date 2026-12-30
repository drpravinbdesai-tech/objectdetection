from __future__ import annotations

import json
from pathlib import Path

from objectdetection.config import load_decision_config
from objectdetection.evaluate import check_quality_gates, compute_metrics
from objectdetection.evaluate import main as eval_main


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "true_label": "sugar_bag",
            "mean_luma": 120,
            "probs": {"sugar_bag": 0.95, "wrong_item": 0.03, "empty_belt": 0.02},
        },
        {
            "true_label": "sugar_bag",
            "mean_luma": 130,
            "probs": {"sugar_bag": 0.91, "wrong_item": 0.05, "empty_belt": 0.04},
        },
        {
            "true_label": "wrong_item",
            "mean_luma": 125,
            "probs": {"sugar_bag": 0.04, "wrong_item": 0.93, "empty_belt": 0.03},
        },
        {
            "true_label": "empty_belt",
            "mean_luma": 115,
            "probs": {"sugar_bag": 0.05, "wrong_item": 0.05, "empty_belt": 0.90},
        },
    ]


def test_compute_metrics_clean_predictions() -> None:
    cfg = load_decision_config("configs/decision.yaml")
    metrics = compute_metrics(_sample_records(), cfg)
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["sugar_accept_rate"] == 1.0
    assert metrics["wrong_item_escape_rate"] == 0.0
    assert check_quality_gates(metrics, min_accuracy=0.95, max_escape_rate=0.01) == []


def test_eval_cli_fails_when_wrong_item_escapes(tmp_path: Path) -> None:
    records = _sample_records()
    records.append(
        {
            "true_label": "wrong_item",
            "mean_luma": 120,
            "probs": {"sugar_bag": 0.92, "wrong_item": 0.05, "empty_belt": 0.03},
        }
    )
    preds_path = tmp_path / "preds.json"
    preds_path.write_text(json.dumps(records), encoding="utf-8")
    out_path = tmp_path / "metrics.json"

    code = eval_main(
        [
            "--predictions",
            str(preds_path),
            "--output",
            str(out_path),
            "--max-escape-rate",
            "0.01",
        ]
    )
    assert code == 1
    metrics = json.loads(out_path.read_text(encoding="utf-8"))
    assert metrics["wrong_counted_as_sugar"] == 1
    assert metrics["wrong_item_escape_rate"] == 0.5
