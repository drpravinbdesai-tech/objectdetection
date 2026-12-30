"""Checksummed ASCII serial protocol shared with ESP32-S3-CAM and Arduino Uno.

Packet formats (9600 baud, LF-terminated for reliable Arduino Uno SoftwareSerial):
    $RES,<seq>,<status>,<label>,<conf_pct>,<sugar_total>,<wrong_total>*<HEX_CS>\n
    $HB,<uptime_s>,<mode>*<HEX_CS>\n
"""

from __future__ import annotations

from dataclasses import dataclass

VALID_STATUSES = frozenset({"SUGAR_BAG", "WRONG_ITEM", "EMPTY_TRIGGER", "CHECK_ITEM"})


def xor_checksum(payload: str) -> int:
    """Compute 8-bit XOR checksum over ASCII payload bytes (excluding '$' and '*')."""
    cs = 0
    for ch in payload.encode("ascii"):
        cs ^= ch
    return cs & 0xFF


def frame_packet(payload: str) -> str:
    """Wrap a payload string with leading '$', XOR checksum '*XX', and trailing newline."""
    cs = xor_checksum(payload)
    return f"${payload}*{cs:02X}\n"


def verify_and_strip_frame(line: str) -> str:
    """Validate framing and XOR checksum, returning the inner payload or raising ValueError."""
    text = line.strip()
    if not text.startswith("$") or "*" not in text:
        raise ValueError(f"Malformed packet framing: {line!r}")
    body, cs_hex = text[1:].rsplit("*", 1)
    if len(cs_hex) != 2:
        raise ValueError(f"Invalid checksum length in packet: {line!r}")
    try:
        expected = int(cs_hex, 16)
    except ValueError as exc:
        raise ValueError(f"Non-hex checksum in packet: {line!r}") from exc
    actual = xor_checksum(body)
    if actual != expected:
        raise ValueError(f"Checksum mismatch: expected {expected:02X}, got {actual:02X}")
    return body


@dataclass(frozen=True)
class ResultPacket:
    seq: int
    status: str
    label: str
    conf_pct: int
    sugar_total: int
    wrong_total: int

    def encode(self) -> str:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Unsupported status: {self.status!r}")
        if not (0 <= self.conf_pct <= 100):
            raise ValueError(f"conf_pct must be 0..100, got {self.conf_pct}")
        safe_label = self.label.replace(",", "_").replace("*", "_")
        payload = (
            f"RES,{self.seq},{self.status},{safe_label},"
            f"{self.conf_pct},{self.sugar_total},{self.wrong_total}"
        )
        return frame_packet(payload)


@dataclass(frozen=True)
class HeartbeatPacket:
    uptime_s: int
    mode: str

    def encode(self) -> str:
        safe_mode = self.mode.replace(",", "_").replace("*", "_")
        return frame_packet(f"HB,{self.uptime_s},{safe_mode}")


@dataclass(frozen=True)
class CommandPacket:
    action: str

    def encode(self) -> str:
        safe_action = self.action.replace(",", "_").replace("*", "_").upper()
        return frame_packet(f"CMD,{safe_action}")


def decode_packet(line: str) -> ResultPacket | HeartbeatPacket | CommandPacket:
    """Decode and checksum-verify a '$RES,...', '$HB,...', or '$CMD,...' serial line."""
    body = verify_and_strip_frame(line)
    parts = body.split(",")
    kind = parts[0]

    if kind == "RES":
        if len(parts) != 7:
            raise ValueError(f"RES packet must have 7 fields, got {len(parts)}: {body!r}")
        status = parts[2]
        if status not in VALID_STATUSES:
            raise ValueError(f"Unknown RES status: {status!r}")
        return ResultPacket(
            seq=int(parts[1]),
            status=status,
            label=parts[3],
            conf_pct=int(parts[4]),
            sugar_total=int(parts[5]),
            wrong_total=int(parts[6]),
        )

    if kind == "HB":
        if len(parts) != 3:
            raise ValueError(f"HB packet must have 3 fields, got {len(parts)}: {body!r}")
        return HeartbeatPacket(uptime_s=int(parts[1]), mode=parts[2])

    if kind == "CMD":
        if len(parts) != 2 or not parts[1]:
            raise ValueError(f"CMD packet must have 2 fields, got {len(parts)}: {body!r}")
        return CommandPacket(action=parts[1])

    raise ValueError(f"Unknown packet type: {kind!r}")
