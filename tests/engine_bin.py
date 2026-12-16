"""Build the Go engine once per test session."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def build_engine(tmp_dir: Path) -> Path:
    go = shutil.which("go") or "/opt/homebrew/bin/go"
    if not Path(go).exists():
        pytest.skip("Go toolchain not available")
    out = tmp_dir / "skewless-engine"
    subprocess.run([go, "build", "-o", str(out), "./cmd/skewless-engine"], cwd=ROOT / "engine", check=True)
    return out
