from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

from openai import OpenAI


@dataclass(frozen=True)
class OpenAISummarizerConfig:
    model: str = "gpt-4.1-mini"
    temperature: float = 0.2
    max_output_tokens: int = 700
    store: bool = False  # reduce server-side retention if your org settings allow


class OpenAISummarizer:
    def __init__(self, cfg: OpenAISummarizerConfig):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in your environment and try again.\n"
                "Windows PowerShell: setx OPENAI_API_KEY \"sk-...\"\n"
                "macOS/Linux: export OPENAI_API_KEY=\"sk-...\""
            )
        self.client = OpenAI(api_key=api_key)
        self.cfg = cfg

    def summarize(self, text: str, prompt: str) -> str:
        """
        Uses the Responses API:
        - instructions = prompt (your summarization rubric)
        - input = transcript text
        """
        # Basic transient-retry loop (rate limits / timeouts / flaky network)
        max_attempts = 6
        base_delay = 1.2

        for attempt in range(1, max_attempts + 1):
            try:
                resp = self.client.responses.create(
                    model=self.cfg.model,
                    instructions=prompt,
                    input=text,
                    temperature=self.cfg.temperature,
                    max_output_tokens=self.cfg.max_output_tokens,
                    store=self.cfg.store,
                )
                out = (resp.output_text or "").strip()
                if not out:
                    return "_(Empty summary returned — try increasing max_output_tokens or using a larger model.)_"
                return out

            except Exception as e:
                # Exponential backoff with jitter
                if attempt == max_attempts:
                    raise RuntimeError(f"OpenAI summarization failed after {max_attempts} attempts: {e}") from e
                sleep_s = (base_delay ** attempt) + random.uniform(0, 0.6)
                time.sleep(sleep_s)

        # unreachable
        return "_(Unexpected summarizer exit.)_"
