# VSP/1 — Vision Stream Protocol, version 1

VSP/1 is this project's own application-layer format for carrying compressed camera frames from
`sender.py` to `receiver.py`. **It is not an industry standard.** It is inspired by the
encoder → channel → decoder model in the lectures (Basic_compression.pdf slides 21–25;
Image compression.pdf slide 8).

**Codec vs. protocol.** The *codec* (baseline JPEG via libjpeg in `cv2.imencode` / `cv2.imdecode`)
turns pixels into a compressed bitstream and back. The *protocol* (VSP/1) does not touch pixels.
It frames those bytes, labels them (camera, sequence, time, size, codec) and carries them over TCP.
The protocol could carry H.264 or PNG payloads without changes; only the `codec` field would differ.

## 1. Transport

* One TCP connection, sender → receiver. The receiver listens (default `127.0.0.1:9727`) and the
  sender connects. Recommended deployment: two processes on one laptop over localhost.
* TCP gives ordered, reliable delivery. VSP/1 therefore needs no retransmission. It still has to
  frame messages, because TCP is a byte stream: one `recv()` can return part of a message or
  pieces of several. The receiver uses a **receive-exact loop** (`protocol.recv_exact`).
* `TCP_NODELAY` is set on the sender, so small heartbeats are not held back by Nagle's algorithm.
* All cameras share the one connection. The sender serves them round-robin from per-camera
  outgoing slots that each hold one message (see §5).

## 2. Message framing

```
 0               4                               4+H                         4+H+P
 +---------------+-------------------------------+---------------------------+
 | header_len H  | header: UTF-8 JSON, H bytes   | payload: P bytes          |
 | uint32, big-  | (one JSON object, no BOM)     | P = header.payload_bytes  |
 | endian        |                               | (0 for control messages)  |
 +---------------+-------------------------------+---------------------------+
```

| Limit | Value | On violation |
|---|---|---|
| `header_len` | 1 … 16 384 bytes | `ProtocolError` → receiver drops the connection |
| `payload_bytes` | 0 … 4 194 304 bytes (4 MiB) | `ProtocolError` |
| `frame` payload | > 0 bytes, decodes to exactly `width × height` | `ProtocolError` |

The receiver validates the length prefix *before* allocating or reading the header. It validates
`payload_bytes` *before* reading the payload, so a corrupt or hostile peer cannot make it allocate
unbounded memory.

## 3. Header fields

Every message carries these fields (all required):

| Field | Type | Meaning |
|---|---|---|
| `version` | int | protocol version, `1`. Other values are rejected. |
| `type` | string | `hello`, `frame`, `heartbeat`, `status` or `bye` |
| `camera_id` | string | camera key from `config/*.json` (`"*"` for connection-level messages) |
| `sequence` | int | per-camera message counter, starts at 1 for each sender process and counts every message for that camera (frames, heartbeats, status). A jump of *k* > 1 means *k*−1 messages were discarded at the sender (obsolete frames, §5). |
| `send_timestamp` | int | **nanoseconds of `time.monotonic_ns()` on the sender host**, taken just before the message is written to the socket |
| `width`, `height` | int | payload image size in pixels (0 for control messages) |
| `codec` | string | `jpeg` for frames; `none` otherwise |
| `payload_bytes` | int | exact length of the payload that follows |

Optional fields on `frame` messages: `frame_index` (sender decode counter), `capture_ts` (sender
monotonic ns when FFmpeg delivered the decoded frame), `quality` (JPEG quality used),
`reason` (`active` / `quiet` / `refresh` / empty for fixed), `motion_score`, `policy_mode`
(`ACTIVE` / `QUIET` / `fixed …`), `encode_ms`.
Optional fields on `heartbeat`: `state` (`live` / `connecting` / `offline`), `last_error`,
`frame_age_s`, `reconnects`. On `status`: `event` (text, e.g. a fault or recovery).
On `hello`: `cameras` (id + name), `source_mode` (`live` / `replay` / `test`), `policy`, `quality`,
`fps`, `tile`, `run`. Receivers must ignore unknown optional fields.

### Clock assumptions

`send_timestamp` and `capture_ts` use a monotonic clock. On Linux (`CLOCK_MONOTONIC`) and macOS
(`mach_absolute_time`) this clock is system-wide, so it can be compared between processes **on the
same host**. Latency figures (transport = receive time − `send_timestamp`; decode-to-display =
mosaic composition time − `capture_ts`) are therefore valid only for the localhost deployment.
Across hosts the two clocks are unrelated; you would need NTP/PTP wall-clock timestamps and a
measured offset. The FOX HLS segments carry no capture wall-clock time, so **source-to-display
latency is unknown** and is never reported as measured.

## 4. Message types

| type | direction | payload | purpose |
|---|---|---|---|
| `hello` | S→R, first message | none | run metadata; lets the receiver label tiles LIVE/REPLAY |
| `frame` | S→R | JPEG bitstream | one compressed tile (default 320×180, letterboxed) |
| `heartbeat` | S→R | none | sent when a camera has not produced a frame for `heartbeat_s` (1 s). It keeps a quiet or broken camera's tile alive and carries its state. |
| `status` | S→R | none | events (camera feed lost/recovered, injected faults) shown on the mosaic |
| `bye` | S→R | none | clean shutdown |

## 5. Flow control and obsolete data

* Each camera has its own capture worker and a **capacity-1 latest-frame slot** after the decoder.
  A newer decoded frame overwrites an older one (counted as `decoder_slot_dropped`).
* After policy + JPEG, each camera has a **capacity-1 outgoing slot**. If the link has not taken
  the previous frame yet, the new frame replaces it (counted as `tx_obsolete_discarded`). There is
  never a backlog, so a slow link adds no latency, only a lower frame rate. A `status` message
  is never overwritten by a frame.
* When the TCP link is re-established, every frame queued while it was down is discarded as
  obsolete.

## 6. Failure handling

| Failure | Detection | Action | What the mosaic shows |
|---|---|---|---|
| one FOX feed stalls/ends | no decoded frame for `frame_timeout_s` (25 s, > 3 HLS segments), HTTP error, or the playlist stops advancing | kill that camera's FFmpeg; reconnect with exponential backoff 1 → 30 s (±20 % jitter); reload the player page for a fresh signed URL | tile → STALE after 3 s, OFFLINE (last frame dimmed + reason) once the sender reports it; LIVE again on recovery |
| signed URL expires (30 min) | HTTP 401/403/404/410 on the playlist | reload the public player page, exactly as the official player does | nothing visible |
| TCP link drops | `sendall` error (sender) / EOF or 10 s receive timeout (receiver) | sender reconnects with backoff 0.5 → 10 s; the receiver goes back to `accept()` | header "link down", tiles STALE; "link re-established" event |
| malformed message | `ProtocolError` | receiver closes the connection; the sender reconnects | "protocol error" event |

Other cameras are unaffected in every case. Each camera has its own capture thread, decoder
process and outgoing slot.

## 7. Example frame message (illustrative values)

```
00 00 01 2B                                   header_len = 299
{"version":1,"type":"frame","camera_id":"cdc","sequence":412,"send_timestamp":1234567890123,
 "width":320,"height":180,"codec":"jpeg","payload_bytes":6981,"frame_index":603,
 "capture_ts":1234567801234,"quality":60,"reason":"quiet","motion_score":0.00041,
 "policy_mode":"QUIET","encode_ms":0.61}
FF D8 FF E0 ... FF D9                          6981 bytes of baseline JPEG
```

Protocol overhead for this frame = 4 + 299 = 303 bytes (4.2 %). The measured overhead for every
configuration is in `results/results.csv` (`overhead_pct`). A binary header would cut this to
about 40 bytes. The JSON header was kept because it is easy to read and debug.
