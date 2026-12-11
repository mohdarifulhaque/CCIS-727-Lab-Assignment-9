"""Normal-player HLS acquisition for the FOX 5 Netcams (served by the WeatherMet "WMVision" player).

How the official page works (observed in browser DevTools, see README "Access instructions"):
  fox5atlanta.com/netcams  ->  <iframe src="https://api.wetmet.net/widgets/stream/frame.php?uid=UID">
  the iframe page contains   var vurl = 'https://<server>/live/<stream>/playlist.m3u8?wmsAuthSign=...'
  playlist.m3u8 is a MASTER playlist (one or more renditions) -> chunks.m3u8 is the MEDIA playlist
  (8-second MPEG-TS segments, H.264).
The wmsAuthSign token is issued to every visitor of the public page and is valid for 30 minutes
(validminutes=30). When it expires we simply load the player page again, exactly as the
player does on reload. Nothing here bypasses DRM, authentication or access control.

Every HTTP body byte received is counted so that FOX-to-sender traffic is measured, not guessed.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 CCIS727-Lab9-student-project")
PLAYER_URL = "https://api.wetmet.net/widgets/stream/frame.php?uid={uid}"
REFERER = "https://www.fox5atlanta.com/"
VURL_RE = re.compile(r"var\s+vurl\s*=\s*'([^']+)'")


class AccessError(Exception):
    pass


def http_get(url: str, timeout: float = 10.0, referer: str = REFERER) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def resolve_player(uid: str, timeout: float = 10.0) -> str:
    """Load the public player page and return the signed master-playlist URL it hands out."""
    html = http_get(PLAYER_URL.format(uid=uid), timeout).decode("utf-8", "replace")
    m = VURL_RE.search(html)
    if not m:
        raise AccessError("player page has no stream URL (camera offline or page changed)")
    return m.group(1)


@dataclass
class Rendition:
    url: str
    bandwidth: int = 0
    width: int = 0
    height: int = 0
    frame_rate: float = 0.0
    codecs: str = ""


def parse_master(text: str, base: str) -> list[Rendition]:
    """Return renditions of a master playlist, or [] if `text` is already a media playlist."""
    out: list[Rendition] = []
    lines = [l.strip() for l in text.splitlines()]
    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF:"):
            attrs = dict(re.findall(r'([A-Z0-9-]+)=("[^"]*"|[^,]*)', line.split(":", 1)[1]))
            uri = next((l for l in lines[i + 1:] if l and not l.startswith("#")), None)
            if uri is None:
                continue
            res = attrs.get("RESOLUTION", "0x0").split("x")
            out.append(Rendition(
                url=urllib.parse.urljoin(base, uri),
                bandwidth=int(attrs.get("BANDWIDTH", 0) or 0),
                width=int(res[0]), height=int(res[1]),
                frame_rate=float(attrs.get("FRAME-RATE", 0) or 0),
                codecs=attrs.get("CODECS", "").strip('"')))
    return out


def choose_rendition(renditions: list[Rendition], min_height: int = 360) -> Rendition:
    """Smallest bandwidth that still has >= min_height lines; otherwise the tallest available.
    The tiles are 320x180, so anything >= 360 lines leaves margin for the CV task."""
    ok = [r for r in renditions if r.height >= min_height]
    if ok:
        return min(ok, key=lambda r: r.bandwidth or 10**12)
    return max(renditions, key=lambda r: (r.height, r.bandwidth))


def parse_media(text: str, base: str) -> tuple[float, int, list[tuple[int, float, str]], bool]:
    """Return (target_duration, media_sequence, [(seq, duration, url)], endlist)."""
    target, seq0, segs, dur, endlist = 8.0, 0, [], None, False
    n = 0
    for line in (l.strip() for l in text.splitlines()):
        if line.startswith("#EXT-X-TARGETDURATION:"):
            target = float(line.split(":", 1)[1])
        elif line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            seq0 = int(line.split(":", 1)[1])
        elif line.startswith("#EXTINF:"):
            dur = float(line.split(":", 1)[1].split(",")[0])
        elif line.startswith("#EXT-X-ENDLIST"):
            endlist = True
        elif line and not line.startswith("#"):
            segs.append((seq0 + n, dur or target, urllib.parse.urljoin(base, line)))
            n += 1
            dur = None
    return target, seq0, segs, endlist


@dataclass
class IngestStats:
    body_bytes: int = 0          # all HTTP response bodies (player page + playlists + segments)
    segment_bytes: int = 0       # MPEG-TS media bytes only
    segments: int = 0
    resolves: int = 0
    errors: int = 0
    rendition: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, n: int, segment: bool = False) -> None:
        with self.lock:
            self.body_bytes += n
            if segment:
                self.segment_bytes += n
                self.segments += 1


class HLSFetcher:
    """Follows one live media playlist and pushes each new MPEG-TS segment to `sink(bytes)`.

    Raises on unrecoverable errors so the owning CameraSource can back off and reconnect.
    """

    def __init__(self, uid: str, stats: IngestStats, stop: threading.Event,
                 min_height: int = 360, start_segments: int = 1, timeout: float = 10.0):
        self.uid, self.stats, self.stop = uid, stats, stop
        self.min_height, self.start_segments, self.timeout = min_height, start_segments, timeout

    def _get(self, url: str, segment: bool = False) -> bytes:
        data = http_get(url, self.timeout)
        self.stats.add(len(data), segment)
        return data

    def _media_url(self) -> str:
        page = http_get(PLAYER_URL.format(uid=self.uid), self.timeout)
        self.stats.add(len(page))
        self.stats.resolves += 1
        m = VURL_RE.search(page.decode("utf-8", "replace"))
        if not m:
            raise AccessError("player page has no stream URL")
        master_url = m.group(1)
        text = self._get(master_url).decode("utf-8", "replace")
        rends = parse_master(text, master_url)
        if not rends:
            return master_url                       # already a media playlist
        r = choose_rendition(rends, self.min_height)
        self.stats.rendition = {"bandwidth": r.bandwidth, "width": r.width, "height": r.height,
                                "frame_rate": r.frame_rate, "codecs": r.codecs}
        return r.url

    def run(self, sink) -> None:
        media_url = self._media_url()
        last_seq = None
        stale_polls = 0
        while not self.stop.is_set():
            try:
                text = self._get(media_url).decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404, 410):          # token expired / session gone
                    media_url = self._media_url()               # reload player page, as the player does
                    continue
                raise
            target, _, segs, endlist = parse_media(text, media_url)
            if last_seq is None and segs:
                last_seq = segs[-1][0] - self.start_segments    # start near the live edge
            new = [s for s in segs if s[0] > last_seq] if last_seq is not None else []
            if last_seq is not None and segs and segs[0][0] > last_seq + 1:
                self.stats.errors += 1                          # fell behind: segments skipped
            for seq, _dur, url in new:
                if self.stop.is_set():
                    return
                sink(self._get(url, segment=True))
                last_seq = seq
            stale_polls = 0 if new else stale_polls + 1
            if stale_polls * max(1.0, target / 2) > 4 * target:
                raise AccessError("playlist stopped advancing")
            if endlist:
                raise AccessError("stream ended (ENDLIST)")
            self.stop.wait(max(1.0, target / 2))
