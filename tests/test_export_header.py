from __future__ import annotations

import re
from pathlib import Path

import pytest

from objectdetection.export_header import export_model_headers, format_c_array


def test_format_c_array_round_trips_bytes() -> None:
    payload = bytes(range(20))
    header = format_c_array(payload, symbol="test_model")
    assert "alignas(16) const unsigned char test_model[]" in header
    assert "const std::size_t test_model_len = 20;" in header
    hex_bytes = [int(x, 16) for x in re.findall(r"0x([0-9a-f]{2})", header)]
    assert bytes(hex_bytes) == payload


def test_export_model_headers_writes_both_files(tmp_path: Path) -> None:
    tflite = tmp_path / "model_int8.tflite"
    tflite.write_bytes(b"TFL3\x00\x01\x02\x03")
    out_dir = tmp_path / "fw"

    info = export_model_headers(
        tflite_path=tflite,
        out_dir=out_dir,
        labels=["sugar_bag", "wrong_item", "empty_belt"],
        max_bytes=1024,
    )
    assert info["model_bytes"] == 8
    assert (out_dir / "model_data.h").is_file()
    labels_txt = (out_dir / "model_labels.h").read_text(encoding="utf-8")
    assert "kModelLabelsCount = 3" in labels_txt
    assert '"sugar_bag"' in labels_txt


def test_export_rejects_oversized_model(tmp_path: Path) -> None:
    tflite = tmp_path / "huge.tflite"
    tflite.write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        export_model_headers(tflite_path=tflite, out_dir=tmp_path / "fw", max_bytes=32)
