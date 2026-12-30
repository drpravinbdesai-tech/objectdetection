"""Dataset validation and reporting for ESP32-S3-CAM TinyML classification datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from objectdetection.config import DatasetConfig, load_dataset_config


@dataclass
class DatasetReport:
    root: str
    classes: list[str]
    split_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    duplicate_hashes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image(path: Path) -> str | None:
    try:
        with Image.open(path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        return f"Corrupt or unreadable image '{path}': {exc}"
    return None


def validate_dataset(cfg: DatasetConfig, *, check_duplicates: bool = True) -> DatasetReport:
    """Validate directory layout, image integrity, class balance, and cross-split leakage."""
    report = DatasetReport(root=str(cfg.root), classes=list(cfg.classes))

    if not cfg.root.is_dir():
        report.errors.append(f"Dataset root directory does not exist: {cfg.root}")
        return report

    seen_hashes: dict[str, tuple[str, Path]] = {}

    for split_key, split_rel in cfg.splits.items():
        split_dir = cfg.root / split_rel
        if not split_dir.is_dir():
            if split_key in ("train", "val"):
                report.errors.append(f"Required split directory missing: {split_dir}")
            else:
                report.warnings.append(f"Optional split directory missing: {split_dir}")
            continue

        report.split_counts[split_key] = {}
        min_required = cfg.min_images_per_class.get(split_key, 0)

        for cls_name in cfg.classes:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                report.errors.append(
                    f"Missing class folder '{cls_name}' in split '{split_key}': {cls_dir}"
                )
                report.split_counts[split_key][cls_name] = 0
                continue

            images = sorted(
                p
                for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in cfg.allowed_extensions
            )
            valid_count = 0
            for img_path in images:
                if cfg.check_image_integrity:
                    err = _verify_image(img_path)
                    if err:
                        report.errors.append(err)
                        continue
                if check_duplicates:
                    h = _sha256_file(img_path)
                    prev = seen_hashes.get(h)
                    if prev is not None:
                        prev_split, prev_path = prev
                        if prev_split != split_key:
                            report.errors.append(
                                f"Cross-split duplicate image detected: {img_path} ({split_key}) "
                                f"matches {prev_path} ({prev_split})"
                            )
                            report.duplicate_hashes.append(h)
                        else:
                            report.warnings.append(
                                f"Duplicate image inside split '{split_key}': {img_path} matches {prev_path}"
                            )
                    else:
                        seen_hashes[h] = (split_key, img_path)
                valid_count += 1

            report.split_counts[split_key][cls_name] = valid_count
            if valid_count == 0:
                report.errors.append(
                    f"No valid images found for class '{cls_name}' in split '{split_key}'."
                )
            elif valid_count < min_required:
                report.warnings.append(
                    f"Class '{cls_name}' in split '{split_key}' has {valid_count} images "
                    f"(recommended minimum: {min_required})."
                )

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a TinyML conveyor image dataset.")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config.")
    parser.add_argument("--json-out", help="Optional path to write JSON validation report.")
    parser.add_argument(
        "--no-dup-check", action="store_true", help="Skip SHA-256 duplicate leakage checks."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_dataset_config(args.config)
    report = validate_dataset(cfg, check_duplicates=not args.no_dup_check)

    print(f"Dataset root: {report.root}")
    for split, counts in report.split_counts.items():
        summary = ", ".join(f"{cls}={n}" for cls, n in counts.items())
        print(f"  [{split}] {summary}")
    for warning in report.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in report.errors:
        print(f"ERROR: {error}", file=sys.stderr)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
