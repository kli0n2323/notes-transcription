from __future__ import annotations

from pathlib import Path
import time

import typer
from rich.console import Console
from rich.table import Table

from .audio import split_audio
from .notes import NotesConfig, write_notes_scaffold
from .transcribe import transcribe_chunks, write_transcripts
from .utils import safe_mkdir

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def run(
    input: Path = typer.Argument(..., help="Path to lecture audio file (m4a/mp3/wav/etc)."),
    out: Path = typer.Option(Path("out"), "--out", help="Output directory."),
    chunk_minutes: int = typer.Option(15, "--chunk-min", min=1, help="Chunk size in minutes."),
    model: str = typer.Option("medium", "--model", help="Whisper model: tiny/base/small/medium/large."),
    language: str = typer.Option("en", "--language", help="Language code, or 'auto' to auto-detect."),
    fp16: bool = typer.Option(False, "--fp16", help="Use fp16 (usually only if you have CUDA)."),
    course: str = typer.Option(None, "--course", help="Course name (optional, for headers)."),
    title: str = typer.Option(None, "--title", help="Lecture title (optional, for headers)."),
    llm_hook: bool = typer.Option(False, "--llm-hook", help="Use notes.py summarize_text() hook."),
):
    """
    One-command pipeline:
    audio -> chunk wavs -> local Whisper transcripts -> combined transcript -> notes scaffolding
    """
    t0 = time.time()
    input = input.expanduser().resolve()
    out = out.expanduser().resolve()

    if not input.exists():
        raise typer.BadParameter(f"Input file not found: {input}")

    safe_mkdir(out)
    dirs = {
        "chunks": out / "chunks",
        "transcripts": out / "transcripts",
        "notes": out / "notes",
    }
    for d in dirs.values():
        safe_mkdir(d)

    console.print(f"[bold]Input:[/bold] {input}")
    console.print(f"[bold]Output:[/bold] {out}")
    console.print(f"[bold]Chunk size:[/bold] {chunk_minutes} min")
    console.print(f"[bold]Whisper model:[/bold] {model}")

    # 1) Split
    console.print("\n[bold cyan]1) Splitting audio...[/bold cyan]")
    chunks = split_audio(input, dirs["chunks"], chunk_minutes)

    console.print(f"Produced {len(chunks)} chunks in {dirs['chunks']}")

    # 2) Transcribe
    console.print("\n[bold cyan]2) Transcribing with local Whisper...[/bold cyan]")
    lang = None if language.lower() == "auto" else language
    items = transcribe_chunks(chunks, model_name=model, language=lang, fp16=fp16)

    # 3) Write transcripts
    console.print("\n[bold cyan]3) Writing transcripts...[/bold cyan]")
    transcript_full, chunk_txts = write_transcripts(items, dirs["transcripts"])

    # 4) Notes scaffolding
    console.print("\n[bold cyan]4) Creating notes scaffolding...[/bold cyan]")
    cfg = NotesConfig(course=course, lecture_title=title)
    notes_by_chunk, notes_synth = write_notes_scaffold(
        transcript_full_path=transcript_full,
        chunk_transcripts=chunk_txts,
        out_dir=dirs["notes"],
        cfg=cfg,
        use_llm_hook=llm_hook,
    )

    # Summary table
    elapsed = time.time() - t0
    table = Table(title="Done", show_lines=True)
    table.add_column("Artifact")
    table.add_column("Path")

    table.add_row("Chunks", str(dirs["chunks"]))
    table.add_row("Chunk transcripts", str(dirs["transcripts"]))
    table.add_row("Full transcript", str(transcript_full))
    table.add_row("Notes by chunk", str(notes_by_chunk))
    table.add_row("Notes synthesis", str(notes_synth))
    table.add_row("Elapsed (s)", f"{elapsed:.1f}")

    console.print()
    console.print(table)


if __name__ == "__main__":
    app()
