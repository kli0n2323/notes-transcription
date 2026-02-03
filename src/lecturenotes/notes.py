from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class NotesConfig:
    course: str | None
    lecture_title: str | None


class Summarizer(Protocol):
    def summarize(self, text: str, prompt: str) -> str: ...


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

STUDY_GUIDE_PROMPT = """You are creating a study guide for a university lecture.

You will receive CHUNK SUMMARIES (not the raw transcript). Use ONLY what is present.

Output a single Markdown document with exactly these sections:

## 1. One-page exam sheet
- ultra-dense bullets
- key definitions
- key contrasts/comparisons
- any formulas/claims that seem testable
- include short "if asked X, answer Y" bullets

## 2. Flashcards (Q/A)
Create 12–25 flashcards depending on content density.
Format:
Q: ...
A: ...

## 3. What the professor emphasized
Infer emphasis ONLY from repetition, phrasing like “important”, “remember”, “on the exam”, or multiple chunks covering same topic.
List:
- likely exam topics
- common traps/misconceptions
- places students typically get confused (if suggested by the notes)

Rules:
- No outside knowledge.
- If something is unclear, mark it as [UNCERTAIN] instead of guessing.
- Keep it study-ready, not chatty.
"""


def _header(cfg: NotesConfig) -> list[str]:
    lines = ["# Lecture Notes", ""]
    if cfg.course:
        lines.append(f"**Course:** {cfg.course}")
    if cfg.lecture_title:
        lines.append(f"**Lecture:** {cfg.lecture_title}")
    lines.append("")
    return lines


def write_notes_scaffold(
    transcript_full_path: Path,
    chunk_transcripts: list[Path],
    out_dir: Path,
    cfg: NotesConfig,
    summarizer: Summarizer | None,
) -> tuple[Path, Path, Path]:
    """
    Writes:
      - notes_by_chunk.md
      - notes_synthesis.md
      - study_guide.md (third pass, uses chunk summaries only)
    Returns paths in that order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1) Chunk notes ---
    chunk_md = out_dir / "notes_by_chunk.md"
    lines = _header(cfg)
    lines += ["## Chunk Summaries", ""]

    chunk_summaries: list[str] = []

    for i, cpath in enumerate(chunk_transcripts, start=1):
        text = cpath.read_text(encoding="utf-8")
        lines.append(f"### Chunk {i:03d} ({cpath.stem})")
        lines.append("")
        lines.append("**Prompt:**")
        lines.append("```")
        lines.append(CHUNK_PROMPT.strip())
        lines.append("```")
        lines.append("")

        if summarizer:
            summary = summarizer.summarize(text, CHUNK_PROMPT).strip()
            if not summary:
                summary = "_(Empty summary returned)_"
            lines.append(summary)
            chunk_summaries.append(f"## Chunk {i:03d}\n{summary}".strip())
        else:
            lines.append("_Add summary here (or run with --summarizer openai)_")
            chunk_summaries.append(f"## Chunk {i:03d}\n_(missing summary)_")

        lines.append("")
        lines.append("---")
        lines.append("")

    chunk_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # --- 2) Full synthesis (second pass) ---
    synth_md = out_dir / "notes_synthesis.md"
    full_text = transcript_full_path.read_text(encoding="utf-8")

    synth_lines = _header(cfg)
    synth_lines += ["## Full Lecture Synthesis", ""]
    synth_lines += ["**Prompt:**", "```", SYNTH_PROMPT.strip(), "```", ""]

    if summarizer:
        synth = summarizer.summarize(full_text, SYNTH_PROMPT).strip()
        synth_lines.append(synth if synth else "_(Empty synthesis returned)_")
    else:
        synth_lines.append("_Add synthesis here (or run with --summarizer openai)_")

    synth_lines.append("")
    synth_md.write_text("\n".join(synth_lines).rstrip() + "\n", encoding="utf-8")

    # --- 3) Study guide (third pass) using chunk summaries only ---
    guide_md = out_dir / "study_guide.md"
    guide_lines = _header(cfg)
    guide_lines += ["## Study Guide", ""]
    guide_lines += ["**Prompt:**", "```", STUDY_GUIDE_PROMPT.strip(), "```", ""]

    chunk_summary_blob = "\n\n".join(chunk_summaries).strip()

    if summarizer:
        guide = summarizer.summarize(chunk_summary_blob, STUDY_GUIDE_PROMPT).strip()
        guide_lines.append(guide if guide else "_(Empty study guide returned)_")
    else:
        guide_lines.append("_Run with --summarizer openai to generate the study guide automatically._")

    guide_lines.append("")
    guide_md.write_text("\n".join(guide_lines).rstrip() + "\n", encoding="utf-8")

    return chunk_md, synth_md, guide_md
