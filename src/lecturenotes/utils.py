from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install ffmpeg and try again.\n"
            "Windows: winget install Gyan.FFmpeg  (or choco install ffmpeg)\n"
            "macOS: brew install ffmpeg\n"
            "Linux: sudo apt-get install ffmpeg"
        )


def run(cmd: Iterable[str]) -> None:
    subprocess.run(list(cmd), check=True)


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
