"""Hardware/software description and process resource usage for the report."""

from __future__ import annotations

import os
import platform
import resource
import shutil
import subprocess
import sys


def resource_usage(elapsed_s: float) -> dict:
    """CPU seconds and peak RSS of this process and of its reaped children (the FFmpeg decoders)."""
    me, ch = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024           # ru_maxrss: bytes on macOS, KiB on Linux
    cpu_self, cpu_children = me.ru_utime + me.ru_stime, ch.ru_utime + ch.ru_stime
    return {"cpu_s_python": round(cpu_self, 2), "cpu_s_ffmpeg_children": round(cpu_children, 2),
            "cpu_pct_of_one_core": round(100 * (cpu_self + cpu_children) / max(elapsed_s, 1e-9), 1),
            "peak_rss_mb_python": round(me.ru_maxrss * scale / 1e6, 1),
            "peak_rss_mb_largest_child": round(ch.ru_maxrss * scale / 1e6, 1)}


def describe() -> dict:
    import cv2
    import numpy
    ff = shutil.which("ffmpeg") or "ffmpeg"
    try:
        ffv = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:  # noqa: BLE001
        ffv = "unknown"
    mem = ""
    try:
        with open("/proc/meminfo") as f:
            mem = f.readline().split(":")[1].strip()
    except OSError:
        pass
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("model name", "cpu model")):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "memory": mem, "python": sys.version.split()[0],
            "opencv": cv2.__version__, "numpy": numpy.__version__, "ffmpeg": ffv}
