"""Raw benchmark output: every number in the README comes from one of these files."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def machine() -> dict:
    import duckdb
    import lightgbm

    return {
        "platform": platform.platform(),
        "cpu": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": int(_run(["sysctl", "-n", "hw.memsize"]) or 0),
        "load_average_1_5_15": list(os.getloadavg()),
        "python": sys.version.split()[0],
        "go": _run(["go", "version"]) or _run(["/opt/homebrew/bin/go", "version"]),
        "duckdb": duckdb.__version__,
        "lightgbm": lightgbm.__version__,
        "note": "shared machine: other workloads were running; see load_average",
    }


def commit() -> dict:
    sha = _run(["git", "rev-parse", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "engine", "features.toml", "scripts"]))
    return {"commit": sha, "code_dirty": dirty}


def write(path: str | Path, benchmark: str, data_source: str, data: dict, result: dict, command: str | None = None) -> dict:
    if data_source not in ("synthetic", "ieee-cis"):
        raise ValueError("data_source must be 'synthetic' or 'ieee-cis'")
    doc = {
        "benchmark": benchmark,
        "data_source": data_source,
        "label": "SYNTHETIC DATA: not a claim about real fraud" if data_source == "synthetic" else "real data: IEEE-CIS (Kaggle)",
        "data": data,
        "command": command or " ".join(shlex.quote(a) for a in sys.argv),
        **commit(),
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "machine": machine(),
        "result": result,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=2, default=_default) + "\n")
    return doc


def _default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
