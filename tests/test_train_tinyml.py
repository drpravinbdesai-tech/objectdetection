from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from objectdetection.train_tinyml import run_training


def _make_dataset_yaml(tmp_path: Path, *, valid: bool = True) -> Path:
    root = tmp_path / "data"
    idx = 0
    for split in ("train", "val"):
        for cls in ("sugar_bag", "wrong_item", "empty_belt"):
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            if valid:
                img_path = cls_dir / f"img_{idx}.jpg"
                Image.new("RGB", (16, 16), color=(idx * 30 % 256, 80, 120)).save(img_path)
                idx += 1
    ds_yaml = tmp_path / "dataset.yaml"
    ds_yaml.write_text(
        yaml.safe_dump(
            {
                "root": str(root),
                "splits": {"train": "train", "val": "val"},
                "classes": ["sugar_bag", "wrong_item", "empty_belt"],
                "min_images_per_class": {"train": 1, "val": 1},
            }
        ),
        encoding="utf-8",
    )
    return ds_yaml


def test_run_training_invokes_backend_and_writes_metadata(tmp_path: Path) -> None:
    ds_yaml = _make_dataset_yaml(tmp_path, valid=True)
    captured: dict[str, Any] = {}

    def fake_backend(
        classes: tuple[str, ...],
        train_dir: Path,
        val_dir: Path,
        train_cfg: dict[str, Any],
        run_dir: Path,
    ) -> dict[str, Any]:
        captured["classes"] = classes
        captured["train_cfg"] = train_cfg
        captured["train_dir"] = train_dir
        captured["val_dir"] = val_dir
        tflite = run_dir / "model_int8.tflite"
        tflite.write_bytes(b"\x01\x02\x03")
        return {"tflite_path": str(tflite), "tflite_bytes": 3}

    meta = run_training(
        dataset_config_path=ds_yaml,
        train_config_path="configs/train_tinyml.yaml",
        overrides={
            "model": {"input_size": 128},
            "training": {"epochs": 3, "output_dir": str(tmp_path / "runs")},
        },
        backend=fake_backend,
    )
    assert captured["classes"] == ("sugar_bag", "wrong_item", "empty_belt")
    assert captured["train_cfg"]["model"]["input_size"] == 128
    assert captured["train_cfg"]["training"]["epochs"] == 3
    meta_file = Path(meta["metadata_path"])
    assert meta_file.is_file()
    saved = json.loads(meta_file.read_text(encoding="utf-8"))
    assert saved["artifacts"]["tflite_bytes"] == 3


def test_run_training_blocks_invalid_dataset(tmp_path: Path) -> None:
    ds_yaml = _make_dataset_yaml(tmp_path, valid=False)
    with pytest.raises(ValueError, match="Dataset validation failed"):
        run_training(
            dataset_config_path=ds_yaml,
            train_config_path="configs/train_tinyml.yaml",
            overrides={"training": {"output_dir": str(tmp_path / "runs")}},
            backend=lambda *args: {},
        )
