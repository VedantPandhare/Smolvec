"""Gemini question writer (extra: smolvec[gemini]). Remote: needs --allow-remote.

Several chunks go into one request (a numbered list in, a JSON array out), so 500 questions
take ~50 requests: fewer rate-limit waits, and less of the daily free quota.
"""

from __future__ import annotations

import json
from typing import Any

from smolvec.questions.base import INSTRUCTION, LLMWriter
from smolvec.remote import RemoteCaller, gemini_client

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_RPM = 10
PER_REQUEST = 10
SYSTEM = (
    INSTRUCTION
    + " You get numbered texts. Return a JSON array of strings with exactly one question per "
    "text, in the same order, and nothing else."
)


class GeminiWriter(LLMWriter):
    name = "gemini"
    remote = True

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        client: Any = None,
        caller: RemoteCaller | None = None,
        per_request: int = PER_REQUEST,
    ) -> None:
        super().__init__()
        self.model = model
        self.client = gemini_client(client)
        self.caller = caller or RemoteCaller("Gemini", DEFAULT_RPM)
        self.per_request = per_request

    def _ask(self, texts: list[str], sample: bool) -> list[str] | None:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0.8 if sample else 0.0,
            response_mime_type="application/json",
            max_output_tokens=80 * len(texts) + 50,
        )
        body = "\n\n".join(f"Text {i + 1}:\n{t}" for i, t in enumerate(texts))
        res = self.caller(
            lambda: self.client.models.generate_content(
                model=self.model, contents=body, config=config
            )
        )
        try:
            items = json.loads(res.text or "")
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(items, list) or len(items) != len(texts):
            return None
        return [str(x) for x in items]

    def generate(self, texts: list[str], sample: bool) -> list[str]:
        out: list[str] = []
        for start in range(0, len(texts), self.per_request):
            part = texts[start : start + self.per_request]
            got = self._ask(part, sample)
            if got is None and len(part) > 1:  # malformed batch: one text per request
                got = [(self._ask([t], sample) or [""])[0] for t in part]
            out.extend(got or [""] * len(part))
        return out


def load_gemini_writer(
    model: str = DEFAULT_GEMINI_MODEL, *, rpm: float = DEFAULT_RPM, client: Any = None, notify=None
) -> GeminiWriter:
    return GeminiWriter(model, client=client, caller=RemoteCaller("Gemini", rpm, notify=notify))
