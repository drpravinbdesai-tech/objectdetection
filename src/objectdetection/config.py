"""YAML configuration loading, merging, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a YAML configuration file is missing or invalid."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a YAML mapping: {cfg_path}")
    return data


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge non-None override keys into a copy of base."""
    merged = dict(base)
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    splits: dict[str, str]
    classes: tuple[str, ...]
    min_images_per_class: dict[str, int]
    allowed_extensions: tuple[str, ...]
    check_image_integrity: bool = True


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Load and validate a dataset YAML configuration."""
    cfg_path = Path(path)
    raw = load_yaml(cfg_path)

    root_val = raw.get("root")
    if not isinstance(root_val, str) or not root_val.strip():
        raise ConfigError("Dataset config requires a non-empty string 'root'.")
    root_path = Path(root_val)
    if not root_path.is_absolute():
        # Resolve relative to repo/cwd if it exists, otherwise relative to config parent.
        if not root_path.exists():
            candidate = (cfg_path.parent / root_path).resolve()
            root_path = candidate if candidate.exists() else root_path.resolve()

    splits = raw.get("splits")
    if not isinstance(splits, dict) or "train" not in splits or "val" not in splits:
        raise ConfigError(
            "Dataset config 'splits' must be a mapping with at least 'train' and 'val'."
        )
    for k, v in splits.items():
        if not isinstance(k, str) or not isinstance(v, str) or not v.strip():
            raise ConfigError(f"Invalid split mapping: {k!r} -> {v!r}")

    classes = raw.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(c, str) and c.strip() for c in classes)
    ):
        raise ConfigError("Dataset config 'classes' must be a list of at least 2 class names.")
    if len(set(classes)) != len(classes):
        raise ConfigError("Dataset config 'classes' must not contain duplicates.")

    min_counts_raw = raw.get("min_images_per_class", {})
    if not isinstance(min_counts_raw, dict):
        raise ConfigError("'min_images_per_class' must be a mapping.")
    min_counts: dict[str, int] = {}
    for split_name, val in min_counts_raw.items():
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ConfigError(f"Invalid min_images_per_class for '{split_name}': {val!r}")
        min_counts[split_name] = val

    exts = raw.get("allowed_extensions", [".jpg", ".jpeg", ".png"])
    if (
        not isinstance(exts, list)
        or not exts
        or not all(isinstance(e, str) and e.startswith(".") for e in exts)
    ):
        raise ConfigError("'allowed_extensions' must be a non-empty list of dotted suffixes.")

    return DatasetConfig(
        root=root_path,
        splits=dict(splits),
        classes=tuple(classes),
        min_images_per_class=min_counts,
        allowed_extensions=tuple(e.lower() for e in exts),
        check_image_integrity=bool(raw.get("check_image_integrity", True)),
    )


def validate_train_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate TinyML training & quantization configuration values."""
    model = raw.get("model", {})
    training = raw.get("training", {})
    quant = raw.get("quantization", {})

    alpha = model.get("alpha", 0.35)
    if alpha not in (0.35, 0.5, 0.75, 1.0):
        raise ConfigError(
            f"Unsupported MobileNetV2 alpha: {alpha!r}. Choose from 0.35, 0.5, 0.75, 1.0."
        )

    input_size = model.get("input_size", 96)
    if (
        not isinstance(input_size, int)
        or isinstance(input_size, bool)
        or input_size < 32
        or input_size > 320
    ):
        raise ConfigError(f"Invalid model.input_size: {input_size!r} (expected integer 32..320).")

    epochs = training.get("epochs", 25)
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ConfigError(f"Invalid training.epochs: {epochs!r} (must be >= 1).")

    fine_tune_epochs = training.get("fine_tune_epochs", 0)
    if (
        not isinstance(fine_tune_epochs, int)
        or isinstance(fine_tune_epochs, bool)
        or fine_tune_epochs < 0
    ):
        raise ConfigError(
            f"Invalid training.fine_tune_epochs: {fine_tune_epochs!r} (must be >= 0)."
        )

    batch_size = training.get("batch_size", 32)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ConfigError(f"Invalid training.batch_size: {batch_size!r} (must be >= 1).")

    lr = training.get("learning_rate", 0.001)
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or lr <= 0:
        raise ConfigError(f"Invalid training.learning_rate: {lr!r} (must be > 0).")

    max_bytes = quant.get("max_model_bytes", 1_048_576)
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ConfigError(f"Invalid quantization.max_model_bytes: {max_bytes!r}.")

    return raw


@dataclass(frozen=True)
class DecisionConfig:
    sugar_class: str
    wrong_class: str
    empty_class: str
    sugar_min_prob: float = 0.85
    sugar_min_margin: float = 0.30
    empty_min_prob: float = 0.70
    min_luma: float = 35.0
    max_luma: float = 225.0


def load_decision_config(path: str | Path) -> DecisionConfig:
    """Load and validate shared conveyor decision thresholds."""
    raw = load_yaml(path)
    classes = raw.get("classes", {})
    thresholds = raw.get("thresholds", {})

    sugar_cls = classes.get("sugar", "sugar_bag")
    wrong_cls = classes.get("wrong", "wrong_item")
    empty_cls = classes.get("empty", "empty_belt")
    if len({sugar_cls, wrong_cls, empty_cls}) != 3:
        raise ConfigError("Decision classes (sugar, wrong, empty) must be three distinct names.")

    def _prob(name: str, default: float) -> float:
        val = thresholds.get(name, default)
        if (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
            or not (0.0 <= float(val) <= 1.0)
        ):
            raise ConfigError(f"Threshold '{name}' must be in [0.0, 1.0], got {val!r}.")
        return float(val)

    min_luma = float(thresholds.get("min_luma", 35.0))
    max_luma = float(thresholds.get("max_luma", 225.0))
    if not (0.0 <= min_luma < max_luma <= 255.0):
        raise ConfigError(f"Invalid luma bounds: min_luma={min_luma}, max_luma={max_luma}.")

    return DecisionConfig(
        sugar_class=sugar_cls,
        wrong_class=wrong_cls,
        empty_class=empty_cls,
        sugar_min_prob=_prob("sugar_min_prob", 0.85),
        sugar_min_margin=_prob("sugar_min_margin", 0.30),
        empty_min_prob=_prob("empty_min_prob", 0.70),
        min_luma=min_luma,
        max_luma=max_luma,
    )
