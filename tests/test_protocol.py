from __future__ import annotations

import pytest

from objectdetection.protocol import (
    CommandPacket,
    HeartbeatPacket,
    ResultPacket,
    decode_packet,
    xor_checksum,
)


def test_result_packet_round_trip() -> None:
    pkt = ResultPacket(
        seq=42,
        status="WRONG_ITEM",
        label="unknown",
        conf_pct=52,
        sugar_total=125,
        wrong_total=5,
    )
    raw = pkt.encode()
    assert raw.startswith("$RES,42,WRONG_ITEM,unknown,52,125,5*")
    assert raw.endswith("\n")
    decoded = decode_packet(raw)
    assert decoded == pkt


def test_heartbeat_packet_round_trip() -> None:
    hb = HeartbeatPacket(uptime_s=180, mode="RUN")
    decoded = decode_packet(hb.encode())
    assert decoded == hb


def test_command_packet_round_trip() -> None:
    cmd = CommandPacket(action="RESET")
    raw = cmd.encode()
    assert raw.startswith("$CMD,RESET*")
    assert decode_packet(raw) == cmd


def test_checksum_mismatch_rejected() -> None:
    bad = "$RES,1,SUGAR_BAG,sugar_bag,95,1,0*00\n"
    assert xor_checksum("RES,1,SUGAR_BAG,sugar_bag,95,1,0") != 0
    with pytest.raises(ValueError, match="Checksum mismatch"):
        decode_packet(bad)


def test_malformed_packet_rejected() -> None:
    with pytest.raises(ValueError, match="Malformed"):
        decode_packet("RES,1,SUGAR_BAG\n")
    with pytest.raises(ValueError, match="Unknown packet type"):
        cs = xor_checksum("FOO,1,2")
        decode_packet(f"$FOO,1,2*{cs:02X}\n")
