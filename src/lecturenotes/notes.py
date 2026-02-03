from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NotesConfig:
    course: str | None
    lecture_title: str | None


CHUNK_PROMPT = """You are summarizing a university lecture transcript.

Create:
- A concise bullet summary
- Key definitions
- Important examples or arguments
- Any formulas or claims that sound testable

Do NOT:
- Add external info
- Invent details
- Get casual—keep it study-ready
"""

SYNTH_PROMPT = """You are combining lecture notes.

Produce:
- A structured outline
- Major themes
- Conceptual through-line
- Anything emphasized multiple times
- A short "what to study" checklist
"""


def summarize_text(_text: str, _prompt: str) -> str:
    """
    Hook for LLM summarization.

    Right now, this returns a placeholder so the pipeline is fully local/offline.
    Replace this with:
    - a local LLM call (e.g., Ollama)
    - an API call (OpenAI, etc.)
    """
    return "_(LLM summary not configured yet — replace summarize_text() in notes.py)_"


def write_notes_scaffold(
    transcript_full_path: Path,
    chunk_transcripts: list[Path],
    out_dir: Path,
    cfg: NotesConfig,
    use_llm_hook: bool,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    header_lines = [
        f"# Lecture Notes",
        "",
    ]
    if cfg.course:
        header_lines.append(f"**Course:** {cfg.course}")
    if cfg.lecture_title:
        header_lines.append(f"**Lecture:** {cfg.lecture_title}")
    header_lines.append("")

    # Chunk notes
    chunk_md = out_dir / "notes_by_chunk.md"
    lines = header_lines[:]
    lines += ["## Chunk Summaries", ""]

    for i, cpath in enumerate(chunk_transcripts, start=1):
        text = cpath.read_text(encoding="utf-8")
        lines.append(f"### Chunk {i:03d} ({cpath.stem})")
        lines.append("")
        lines.append("**Prompt:**")
        lines.append("```")
        lines.append(CHUNK_PROMPT.strip())
        lines.append("```")
        lines.append("")

        if use_llm_hook:
            summary = summarize_text(text, CHUNK_PROMPT)
            lines.append(summary)
        else:
            lines.append("_Add summary here (or enable --llm-hook)_")

        lines.append("")
        lines.append("---")
        lines.append("")

    chunk_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # Full synthesis
    synth_md = out_dir / "notes_synthesis.md"
    full_text = transcript_full_path.read_text(encoding="utf-8")

    synth_lines = header_lines[:]
    synth_lines += ["## Full Lecture Synthesis", ""]
    synth_lines += ["**Prompt:**", "```", SYNTH_PROMPT.strip(), "```", ""]

    if use_llm_hook:
        synth = summarize_text(full_text, SYNTH_PROMPT)
        synth_lines.append(synth)
    else:
        synth_lines.append("_Add synthesis here (or enable --llm-hook)_")

    synth_lines.append("")
    synth_md.write_text("\n".join(synth_lines).rstrip() + "\n", encoding="utf-8")

    return chunk_md, synth_md
