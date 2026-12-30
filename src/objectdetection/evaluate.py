"""Evaluate TinyML predictions with conveyor safety metrics and CI quality gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from objectdetection.config import DecisionConfig, load_decision_config
from objectdetection.decision import decide_item


def compute_metrics(
    records: list[dict[str, Any]],
    decision_cfg: DecisionConfig,
) -> dict[str, Any]:
    """Compute top-1 accuracy, per-class P/R/F1, confusion matrix, and safety rates.

    Each record requires:
      - ``true_label``: ground truth class name
      - ``probs``: mapping of class name -> float probability in [0, 1]
      - optional ``mean_luma``: mean grayscale intensity (0..255)
    """
    if not records:
        raise ValueError("Cannot evaluate an empty list of prediction records.")

    classes = [decision_cfg.sugar_class, decision_cfg.wrong_class, decision_cfg.empty_class]
    confusion: dict[str, dict[str, int]] = {t: {p: 0 for p in classes} for t in classes}
    verdict_counts: dict[str, int] = {
        "SUGAR_BAG": 0,
        "WRONG_ITEM": 0,
        "EMPTY_TRIGGER": 0,
        "CHECK_ITEM": 0,
    }

    correct = 0
    wrong_total = 0
    wrong_counted_as_sugar = 0
    sugar_total = 0
    sugar_accepted = 0

    for rec in records:
        true_label = str(rec["true_label"])
        probs = {str(k): float(v) for k, v in rec["probs"].items()}
        mean_luma = rec.get("mean_luma")

        pred_label = max(classes, key=lambda c: probs.get(c, 0.0))
        if true_label in confusion:
            confusion[true_label][pred_label] += 1
        if pred_label == true_label:
            correct += 1

        decision = decide_item(
            probs,
            decision_cfg,
            mean_luma=float(mean_luma) if mean_luma is not None else None,
        )
        verdict_counts[decision.verdict] += 1

        if true_label == decision_cfg.wrong_class:
            wrong_total += 1
            if decision.increment_sugar_count:
                wrong_counted_as_sugar += 1
        elif true_label == decision_cfg.sugar_class:
            sugar_total += 1
            if decision.increment_sugar_count:
                sugar_accepted += 1

    per_class: dict[str, dict[str, float]] = {}
    for cls in classes:
        tp = confusion[cls][cls]
        fp = sum(confusion[t][cls] for t in classes if t != cls)
        fn = sum(confusion[cls][p] for p in classes if p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    accuracy = correct / len(records)
    escape_rate = wrong_counted_as_sugar / wrong_total if wrong_total > 0 else 0.0
    sugar_accept_rate = sugar_accepted / sugar_total if sugar_total > 0 else 0.0

    return {
        "total_samples": len(records),
        "top1_accuracy": round(accuracy, 4),
        "wrong_item_escape_rate": round(escape_rate, 4),
        "sugar_accept_rate": round(sugar_accept_rate, 4),
        "wrong_total": wrong_total,
        "wrong_counted_as_sugar": wrong_counted_as_sugar,
        "sugar_total": sugar_total,
        "sugar_accepted": sugar_accepted,
        "verdict_counts": verdict_counts,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def check_quality_gates(
    metrics: dict[str, Any],
    *,
    min_accuracy: float | None = None,
    max_escape_rate: float | None = None,
    min_sugar_accept: float | None = None,
) -> list[str]:
    """Return a list of failed quality-gate descriptions (empty if all pass)."""
    failures: list[str] = []
    if min_accuracy is not None and metrics["top1_accuracy"] < min_accuracy:
        failures.append(
            f"top1_accuracy {metrics['top1_accuracy']:.4f} < required {min_accuracy:.4f}"
        )
    if max_escape_rate is not None and metrics["wrong_item_escape_rate"] > max_escape_rate:
        failures.append(
            f"wrong_item_escape_rate {metrics['wrong_item_escape_rate']:.4f} > allowed {max_escape_rate:.4f}"
        )
    if min_sugar_accept is not None and metrics["sugar_accept_rate"] < min_sugar_accept:
        failures.append(
            f"sugar_accept_rate {metrics['sugar_accept_rate']:.4f} < required {min_sugar_accept:.4f}"
        )
    return failures


def run_tflite_on_folder(
    *,
    tflite_path: str | Path,
    split_dir: str | Path,
    classes: list[str],
) -> list[dict[str, Any]]:
    """Run an INT8/FP32 TFLite model over a split directory and return prediction records."""
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "Running .tflite inference requires TensorFlow and NumPy: pip install -e '.[train]'"
        ) from exc

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    _, height, width, _ = in_det["shape"]
    in_scale, in_zero = in_det["quantization"]
    out_scale, out_zero = out_det["quantization"]

    records: list[dict[str, Any]] = []
    root = Path(split_dir)
    for cls_name in classes:
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(img_path) as im:
                rgb = im.convert("RGB").resize((int(width), int(height)))
                arr = np.asarray(rgb, dtype=np.float32)
                mean_luma = float(np.asarray(rgb.convert("L"), dtype=np.float32).mean())

            if in_det["dtype"] == np.int8 and in_scale > 0:
                inp = np.round(arr / in_scale + in_zero).clip(-128, 127).astype(np.int8)
            else:
                inp = arr.astype(in_det["dtype"])
            inp = np.expand_dims(inp, axis=0)

            interpreter.set_tensor(in_det["index"], inp)
            interpreter.invoke()
            raw_out = interpreter.get_tensor(out_det["index"])[0]
            if out_det["dtype"] == np.int8 and out_scale > 0:
                probs_vec = (raw_out.astype(np.float32) - out_zero) * out_scale
            else:
                probs_vec = raw_out.astype(np.float32)

            records.append(
                {
                    "path": str(img_path),
                    "true_label": cls_name,
                    "mean_luma": round(mean_luma, 2),
                    "probs": {c: float(probs_vec[i]) for i, c in enumerate(classes)},
                }
            )
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate TinyML predictions or a .tflite model with conveyor safety gates."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", help="Path to JSON file containing prediction records.")
    source.add_argument("--model", help="Path to .tflite model to evaluate against --split-dir.")

    parser.add_argument("--split-dir", help="Split folder (required when using --model).")
    parser.add_argument(
        "--decision-config",
        default="configs/decision.yaml",
        help="Path to decision thresholds YAML.",
    )
    parser.add_argument("--output", help="Optional path to write metrics JSON.")
    parser.add_argument("--min-accuracy", type=float, help="Fail if top1_accuracy is below this.")
    parser.add_argument(
        "--max-escape-rate",
        type=float,
        help="Fail if wrong_item_escape_rate exceeds this (e.g. 0.01).",
    )
    parser.add_argument(
        "--min-sugar-accept",
        type=float,
        help="Fail if sugar_accept_rate is below this.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    decision_cfg = load_decision_config(args.decision_config)
    classes = [decision_cfg.sugar_class, decision_cfg.wrong_class, decision_cfg.empty_class]

    if args.predictions:
        records = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    else:
        if not args.split_dir:
            print("ERROR: --split-dir is required when using --model.", file=sys.stderr)
            return 2
        records = run_tflite_on_folder(
            tflite_path=args.model, split_dir=args.split_dir, classes=classes
        )

    metrics = compute_metrics(records, decision_cfg)
    print(f"Samples evaluated:       {metrics['total_samples']}")
    print(f"Top-1 Accuracy:          {metrics['top1_accuracy']:.4f}")
    print(f"Sugar Accept Rate:       {metrics['sugar_accept_rate']:.4f}")
    print(
        f"Wrong-Item Escape Rate:  {metrics['wrong_item_escape_rate']:.4f} "
        f"({metrics['wrong_counted_as_sugar']}/{metrics['wrong_total']})"
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    failures = check_quality_gates(
        metrics,
        min_accuracy=args.min_accuracy,
        max_escape_rate=args.max_escape_rate,
        min_sugar_accept=args.min_sugar_accept,
    )
    for failure in failures:
        print(f"GATE FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
