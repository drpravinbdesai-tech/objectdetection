from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from objectdetection.config import (
    ConfigError,
    deep_merge,
    load_dataset_config,
    load_decision_config,
    load_yaml,
    validate_train_config,
)


def test_load_existing_repo_configs() -> None:
    ds_cfg = load_dataset_config("configs/dataset.example.yaml")
    assert ds_cfg.classes == ("sugar_bag", "wrong_item", "empty_belt")
    assert "train" in ds_cfg.splits and "val" in ds_cfg.splits

    train_cfg = validate_train_config(load_yaml("configs/train_tinyml.yaml"))
    assert train_cfg["model"]["alpha"] == 0.35
    assert train_cfg["quantization"]["full_int8"] is True

    dec_cfg = load_decision_config("configs/decision.yaml")
    assert dec_cfg.sugar_min_prob == pytest.approx(0.85)
    assert dec_cfg.sugar_min_margin == pytest.approx(0.30)


def test_deep_merge_skips_none_overrides() -> None:
    base = {"model": {"alpha": 0.35, "input_size": 96}, "training": {"epochs": 25}}
    overrides = {"model": {"alpha": None, "input_size": 128}, "training": {"epochs": None}}
    merged = deep_merge(base, overrides)
    assert merged["model"]["alpha"] == 0.35
    assert merged["model"]["input_size"] == 128
    assert merged["training"]["epochs"] == 25


def test_invalid_dataset_config_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump({"root": "data", "splits": {"train": "train"}, "classes": ["a", "a"]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="train.*val"):
        load_dataset_config(bad)


def test_duplicate_classes_raises(tmp_path: Path) -> None:
    bad = tmp_path / "dup.yaml"
    bad.write_text(
        yaml.safe_dump(
            {"root": "data", "splits": {"train": "train", "val": "val"}, "classes": ["a", "a"]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="duplicates"):
        load_dataset_config(bad)


def test_invalid_train_config_bounds() -> None:
    with pytest.raises(ConfigError, match="alpha"):
        validate_train_config({"model": {"alpha": 0.4}})
    with pytest.raises(ConfigError, match="input_size"):
        validate_train_config({"model": {"input_size": 16}})
    with pytest.raises(ConfigError, match="epochs"):
        validate_train_config({"training": {"epochs": 0}})


def test_invalid_decision_config_bounds(tmp_path: Path) -> None:
    bad = tmp_path / "dec.yaml"
    bad.write_text(
        yaml.safe_dump(
            {
                "classes": {"sugar": "s", "wrong": "w", "empty": "e"},
                "thresholds": {"sugar_min_prob": 1.5},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="sugar_min_prob"):
        load_decision_config(bad)
