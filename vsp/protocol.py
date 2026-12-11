"""VSP/1: the framed application protocol used between sender.py and receiver.py.

Wire layout of one message (see PROTOCOL.md for the full specification):

    +----------------+-------------------------------+---------------------------+
    | header_len (4) | UTF-8 JSON header (header_len) | payload (payload_bytes)   |
    | uint32, big-   |                               | e.g. one JPEG bitstream   |
    | endian         |                               |                           |
    +----------------+-------------------------------+---------------------------+

The codec (JPEG) compresses pixels; this module only packages and transports bytes.
"""

from __future__ import annotations

import json
import socket
import struct
import time

VERSION = 1
LEN_STRUCT = struct.Struct("!I")          # 4-byte network-order (big-endian) unsigned length
MAX_HEADER_BYTES = 16 * 1024              # a header larger than this is a protocol error
MAX_PAYLOAD_BYTES = 4 * 1024 * 1024       # 4 MiB: far above any 320x180 JPEG
MSG_TYPES = {"hello", "frame", "heartbeat", "status", "bye"}
REQUIRED = ("version", "type", "camera_id", "sequence", "send_timestamp",
            "width", "height", "codec", "payload_bytes")


class ProtocolError(Exception):
    """Malformed or out-of-range message: the connection must be dropped."""


def now_ns() -> int:
    """send_timestamp clock: time.monotonic_ns(), nanoseconds.

    Monotonic clocks are only comparable between processes on the SAME host
    (CLOCK_MONOTONIC on Linux, mach_absolute_time on macOS). Latency computed from
    it is therefore valid only for the recommended localhost deployment.
    """
    return time.monotonic_ns()


def make_header(msg_type: str, camera_id: str, sequence: int, width: int = 0, height: int = 0,
                codec: str = "none", payload_bytes: int = 0, **extra) -> dict:
    if msg_type not in MSG_TYPES:
        raise ValueError(msg_type)
    hdr = {
        "version": VERSION,
        "type": msg_type,
        "camera_id": camera_id,
        "sequence": int(sequence),
        "send_timestamp": now_ns(),
        "width": int(width),
        "height": int(height),
        "codec": codec,
        "payload_bytes": int(payload_bytes),
    }
    hdr.update(extra)
    return hdr


def pack(header: dict, payload: bytes = b"") -> bytes:
    """Serialise one message. Returns the exact bytes that go on the wire."""
    if header["payload_bytes"] != len(payload):
        raise ValueError("payload_bytes does not match payload length")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("payload too large")
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(hb) > MAX_HEADER_BYTES:
        raise ValueError("header too large")
    return LEN_STRUCT.pack(len(hb)) + hb + payload


def overhead_bytes(header: dict) -> int:
    """Protocol overhead of a message = length prefix + JSON header (everything but the payload)."""
    return LEN_STRUCT.size + len(json.dumps(header, separators=(",", ":")).encode("utf-8"))


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes. A TCP recv() may return part of a message or parts of several."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError(f"peer closed after {got}/{n} bytes")
        got += k
    return bytes(buf)


def validate(header: dict) -> None:
    for key in REQUIRED:
        if key not in header:
            raise ProtocolError(f"missing field {key}")
    if header["version"] != VERSION:
        raise ProtocolError(f"unsupported version {header['version']}")
    if header["type"] not in MSG_TYPES:
        raise ProtocolError(f"unknown type {header['type']}")
    pb = header["payload_bytes"]
    if not isinstance(pb, int) or pb < 0 or pb > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"payload_bytes out of range: {pb}")
    if header["type"] == "frame":
        if header["codec"] not in ("jpeg",):
            raise ProtocolError(f"unsupported codec {header['codec']}")
        if not (0 < header["width"] <= 8192 and 0 < header["height"] <= 8192) or pb == 0:
            raise ProtocolError("bad frame geometry or empty payload")


def recv_message(sock: socket.socket) -> tuple[dict, bytes, int]:
    """Receive one message. Returns (header, payload, total_wire_bytes)."""
    (hlen,) = LEN_STRUCT.unpack(recv_exact(sock, LEN_STRUCT.size))
    if hlen == 0 or hlen > MAX_HEADER_BYTES:
        raise ProtocolError(f"header length out of range: {hlen}")
    try:
        header = json.loads(recv_exact(sock, hlen).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"bad header: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header is not a JSON object")
    validate(header)
    payload = recv_exact(sock, header["payload_bytes"]) if header["payload_bytes"] else b""
    return header, payload, LEN_STRUCT.size + hlen + len(payload)
