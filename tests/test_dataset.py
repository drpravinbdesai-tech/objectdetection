from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from objectdetection.config import DatasetConfig
from objectdetection.dataset import main as dataset_main
from objectdetection.dataset import validate_dataset


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="JPEG")


def _build_valid_dataset(root: Path) -> DatasetConfig:
    classes = ("sugar_bag", "wrong_item", "empty_belt")
    splits = {"train": "train", "val": "val", "test": "test"}
    idx = 0
    for split_name in splits:
        for cls_name in classes:
            for _ in range(2):
                color = ((idx * 37) % 256, (idx * 73) % 256, (idx * 19) % 256)
                _make_img(root / split_name / cls_name / f"img_{idx}.jpg", color)
                idx += 1
    return DatasetConfig(
        root=root,
        splits=splits,
        classes=classes,
        min_images_per_class={"train": 2, "val": 2, "test": 2},
        allowed_extensions=(".jpg", ".jpeg", ".png"),
        check_image_integrity=True,
    )


def test_validate_valid_dataset(tmp_path: Path) -> None:
    cfg = _build_valid_dataset(tmp_path / "data")
    report = validate_dataset(cfg)
    assert report.ok is True
    assert report.errors == []
    assert report.split_counts["train"]["sugar_bag"] == 2


def test_validate_detects_corrupt_image(tmp_path: Path) -> None:
    cfg = _build_valid_dataset(tmp_path / "data")
    corrupt = cfg.root / "train" / "sugar_bag" / "bad.jpg"
    corrupt.write_bytes(b"not-a-jpeg")
    report = validate_dataset(cfg)
    assert report.ok is False
    assert any("Corrupt" in e for e in report.errors)


def test_validate_detects_cross_split_duplicate(tmp_path: Path) -> None:
    cfg = _build_valid_dataset(tmp_path / "data")
    src = cfg.root / "train" / "sugar_bag" / "img_0.jpg"
    dup = cfg.root / "val" / "sugar_bag" / "leaked.jpg"
    dup.write_bytes(src.read_bytes())
    report = validate_dataset(cfg)
    assert report.ok is False
    assert any("Cross-split duplicate" in e for e in report.errors)


def test_validate_missing_class_folder(tmp_path: Path) -> None:
    cfg = _build_valid_dataset(tmp_path / "data")
    for p in (cfg.root / "val" / "empty_belt").iterdir():
        p.unlink()
    (cfg.root / "val" / "empty_belt").rmdir()
    report = validate_dataset(cfg)
    assert report.ok is False
    assert any("Missing class folder" in e for e in report.errors)


def test_dataset_cli_writes_json_report(tmp_path: Path) -> None:
    cfg = _build_valid_dataset(tmp_path / "data")
    yaml_path = tmp_path / "ds.yaml"
    yaml_path.write_text(
        f"root: {cfg.root}\n"
        "splits:\n  train: train\n  val: val\n  test: test\n"
        "classes:\n  - sugar_bag\n  - wrong_item\n  - empty_belt\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"
    code = dataset_main(["--config", str(yaml_path), "--json-out", str(out_json)])
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ok"] is True
