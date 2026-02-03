from __future__ import annotations

from pathlib import Path

from .utils import ensure_ffmpeg, run, safe_mkdir


def split_audio(
    input_path: Path,
    out_dir: Path,
    chunk_minutes: int,
) -> list[Path]:
    """
    Split input audio into chunked WAVs (mono 16kHz) using ffmpeg.
    Returns list of chunk file paths.
    """
    ensure_ffmpeg()
    safe_mkdir(out_dir)

    chunk_seconds = chunk_minutes * 60
    # Output pattern
    pattern = out_dir / "chunk_%03d.wav"

    # Re-encode to consistent format while segmenting
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(pattern),
    ]
    run(cmd)

    chunks = sorted(out_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError("No chunks produced. Is the input file readable?")
    return chunks
