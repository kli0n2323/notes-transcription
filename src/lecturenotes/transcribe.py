from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import whisper


@dataclass(frozen=True)
class TranscriptChunk:
    chunk_path: Path
    text: str


def transcribe_chunks(
    chunks: list[Path],
    model_name: str,
    language: str | None,
    fp16: bool,
) -> list[TranscriptChunk]:
    """
    Transcribe each chunk with local Whisper and return texts.
    fp16 should be False on CPU; True is usually for CUDA.
    """
    model = whisper.load_model(model_name)

    results: list[TranscriptChunk] = []
    for p in chunks:
        r = model.transcribe(
            str(p),
            language=language,
            fp16=fp16,
            verbose=False,
        )
        text = (r.get("text") or "").strip()
        results.append(TranscriptChunk(chunk_path=p, text=text))
    return results


def write_transcripts(
    items: list[TranscriptChunk],
    out_dir: Path,
) -> tuple[Path, list[Path]]:
    """
    Writes per-chunk transcripts and a combined transcript.
    Returns (combined_path, chunk_paths).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    chunk_txt_paths: list[Path] = []
    for item in items:
        chunk_name = item.chunk_path.stem  # chunk_001
        txt_path = out_dir / f"{chunk_name}.txt"
        txt_path.write_text(item.text + "\n", encoding="utf-8")
        chunk_txt_paths.append(txt_path)

    combined_path = out_dir / "transcript_full.txt"
    combined_text = "\n\n".join(item.text for item in items).strip() + "\n"
    combined_path.write_text(combined_text, encoding="utf-8")

    return combined_path, chunk_txt_paths
