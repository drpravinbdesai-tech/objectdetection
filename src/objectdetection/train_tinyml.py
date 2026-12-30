"""Train a compact MobileNetV2 classifier and export an INT8 TFLite model for ESP32-S3-CAM."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from objectdetection.config import (
    deep_merge,
    load_dataset_config,
    load_yaml,
    validate_train_config,
)
from objectdetection.dataset import validate_dataset


def _require_tf() -> tuple[Any, Any]:
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "Training requires TensorFlow and NumPy. Install with: pip install -e '.[train]'"
        ) from exc
    return tf, np


def build_mobilenet_v2(
    *,
    input_size: int,
    alpha: float,
    num_classes: int,
    dropout: float,
    augmentation: dict[str, Any],
) -> tuple[Any, Any]:
    """Build a transfer-learning MobileNetV2 classifier suitable for INT8 quantization."""
    tf, _ = _require_tf()
    keras = tf.keras
    layers = keras.layers

    aug_layers = []
    if augmentation.get("horizontal_flip", True):
        aug_layers.append(
            layers.RandomFlip(
                "horizontal_and_vertical"
                if augmentation.get("vertical_flip", True)
                else "horizontal"
            )
        )
    elif augmentation.get("vertical_flip", False):
        aug_layers.append(layers.RandomFlip("vertical"))

    rot = float(augmentation.get("rotation_factor", 0.0))
    if rot > 0:
        aug_layers.append(layers.RandomRotation(rot))
    contrast = float(augmentation.get("contrast_factor", 0.0))
    if contrast > 0:
        aug_layers.append(layers.RandomContrast(contrast))

    data_aug = keras.Sequential(aug_layers, name="conveyor_augmentation") if aug_layers else None

    base_model = keras.applications.MobileNetV2(
        input_shape=(input_size, input_size, 3),
        alpha=alpha,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(input_size, input_size, 3), name="image")
    x = inputs
    if data_aug is not None:
        x = data_aug(x)
    # Normalize uint8 [0, 255] -> [-1, 1] expected by MobileNetV2.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    model = keras.Model(inputs, outputs, name="sugar_bag_mobilenet_v2")
    return model, base_model


def _default_train_backend(
    dataset_cfg_classes: tuple[str, ...],
    train_dir: Path,
    val_dir: Path,
    train_cfg: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    """Run Keras training, optional fine-tuning, and INT8 TFLite conversion."""
    tf, np = _require_tf()
    model_cfg = train_cfg["model"]
    t_cfg = train_cfg["training"]
    aug_cfg = train_cfg.get("augmentation", {})
    q_cfg = train_cfg.get("quantization", {})

    tf.keras.utils.set_random_seed(int(t_cfg.get("seed", 42)))

    input_size = int(model_cfg["input_size"])
    batch_size = int(t_cfg["batch_size"])
    class_names = list(dataset_cfg_classes)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(input_size, input_size),
        batch_size=batch_size,
        shuffle=True,
        seed=int(t_cfg.get("seed", 42)),
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(input_size, input_size),
        batch_size=batch_size,
        shuffle=False,
    )

    model, base_model = build_mobilenet_v2(
        input_size=input_size,
        alpha=float(model_cfg["alpha"]),
        num_classes=len(class_names),
        dropout=float(model_cfg.get("dropout", 0.25)),
        augmentation=aug_cfg,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(t_cfg["learning_rate"])),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(t_cfg["epochs"]),
        callbacks=callbacks,
    )

    fine_tune_epochs = int(t_cfg.get("fine_tune_epochs", 0))
    if fine_tune_epochs > 0:
        base_model.trainable = True
        # Keep early edge/texture layers frozen to avoid overfitting on small conveyor sets.
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=float(t_cfg.get("fine_tune_lr", 1e-4))
            ),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )

    keras_path = run_dir / "model.keras"
    model.save(keras_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if q_cfg.get("full_int8", True):
        cal_limit = int(q_cfg.get("calibration_samples", 150))

        def representative_data_gen() -> Any:
            yielded = 0
            for batch_images, _ in train_ds:
                for img in batch_images:
                    yield [np.expand_dims(img.numpy().astype(np.float32), axis=0)]
                    yielded += 1
                    if yielded >= cal_limit:
                        return

        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    tflite_path = run_dir / "model_int8.tflite"
    tflite_path.write_bytes(tflite_bytes)

    max_bytes = int(q_cfg.get("max_model_bytes", 1_048_576))
    if len(tflite_bytes) > max_bytes:
        raise RuntimeError(
            f"Quantized model ({len(tflite_bytes)} bytes) exceeds Flash budget ({max_bytes} bytes). "
            "Reduce model.alpha or model.input_size."
        )

    labels_path = run_dir / "labels.json"
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    val_acc_hist = history.history.get("val_accuracy", [])
    return {
        "keras_path": str(keras_path),
        "tflite_path": str(tflite_path),
        "labels_path": str(labels_path),
        "tflite_bytes": len(tflite_bytes),
        "best_head_val_accuracy": float(max(val_acc_hist)) if val_acc_hist else None,
    }


def run_training(
    *,
    dataset_config_path: str | Path,
    train_config_path: str | Path,
    overrides: dict[str, Any] | None = None,
    skip_validate: bool = False,
    backend: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate dataset, merge config overrides, execute training backend, and save metadata."""
    dataset_cfg = load_dataset_config(dataset_config_path)
    base_train_cfg = load_yaml(train_config_path)
    merged_cfg = validate_train_config(deep_merge(base_train_cfg, overrides or {}))

    dataset_report = None
    if not skip_validate:
        dataset_report = validate_dataset(dataset_cfg)
        if not dataset_report.ok:
            raise ValueError(
                f"Dataset validation failed with {len(dataset_report.errors)} error(s): "
                + "; ".join(dataset_report.errors[:5])
            )

    out_root = Path(merged_cfg["training"].get("output_dir", "runs/tinyml"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_dir = dataset_cfg.root / dataset_cfg.splits["train"]
    val_dir = dataset_cfg.root / dataset_cfg.splits["val"]

    exec_backend = backend or _default_train_backend
    artifacts = exec_backend(dataset_cfg.classes, train_dir, val_dir, merged_cfg, run_dir)

    metadata = {
        "timestamp_utc": timestamp,
        "dataset_config": str(dataset_config_path),
        "train_config": merged_cfg,
        "classes": list(dataset_cfg.classes),
        "dataset_summary": dataset_report.split_counts if dataset_report else None,
        "artifacts": artifacts,
    }
    meta_path = run_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["metadata_path"] = str(meta_path)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and INT8-quantize a TinyML sugar bag classifier for ESP32-S3-CAM."
    )
    parser.add_argument("--data", required=True, help="Path to dataset YAML config.")
    parser.add_argument(
        "--config", default="configs/train_tinyml.yaml", help="Path to train_tinyml YAML config."
    )
    parser.add_argument("--epochs", type=int, help="Override training.epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, help="Override training.fine_tune_epochs.")
    parser.add_argument(
        "--input-size", type=int, help="Override model.input_size (e.g. 96 or 128)."
    )
    parser.add_argument("--alpha", type=float, help="Override model.alpha (0.35, 0.5, 0.75, 1.0).")
    parser.add_argument("--output-dir", help="Override training.output_dir.")
    parser.add_argument(
        "--skip-validate", action="store_true", help="Skip dataset pre-flight validation."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {
        "model": {
            "input_size": args.input_size,
            "alpha": args.alpha,
        },
        "training": {
            "epochs": args.epochs,
            "fine_tune_epochs": args.fine_tune_epochs,
            "output_dir": args.output_dir,
        },
    }
    metadata = run_training(
        dataset_config_path=args.data,
        train_config_path=args.config,
        overrides=overrides,
        skip_validate=args.skip_validate,
    )
    print(f"Training complete. Metadata saved to: {metadata['metadata_path']}")
    print(f"TFLite INT8 model: {metadata['artifacts']['tflite_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
