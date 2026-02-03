# lecturenotes

One-command CLI to turn a lecture audio file into:
- chunked WAVs (mono 16k)
- local Whisper transcripts (per chunk)
- a combined full transcript
- notes scaffolding Markdown files

## Install

From the project root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -U pip
pip install -e .
