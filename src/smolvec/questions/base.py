"""Question writer interface, the LLM instruction and the copy check (SPEC §5.3)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol

INSTRUCTION = (
    "Write the question a user would type to find this information, without reusing "
    "distinctive phrases from the text."
)
COPY_SPAN = 8  # a question sharing an 8-token span with its chunk is rejected
MAX_CHUNK_CHARS = 2000  # longer chunks are cut before prompting (keeps CPU time bounded)
OPTIMISTIC = "optimistic lower bound"

_TOKEN = re.compile(r"\w+", re.UNICODE)


class QuestionWriter(Protocol):
    name: str  # "sentence" | "local" | "gemini" | "stub"
    model: str
    label: str | None  # e.g. "optimistic lower bound" for the sentence writer
    remote: bool

    def write(self, texts: Sequence[str]) -> list[str | None]:
        """One question per text; None when no usable question could be written."""
        ...


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def copied_span(question: str, text: str, n: int = COPY_SPAN) -> bool:
    """True if the question shares a run of `n` or more tokens with the text."""
    q = tokens(question)
    if len(q) < n:
        return False
    t = tokens(text)
    grams = {tuple(t[i : i + n]) for i in range(len(t) - n + 1)}
    return any(tuple(q[i : i + n]) in grams for i in range(len(q) - n + 1))


def clean_question(raw: str) -> str | None:
    """First non-empty line, without quotes, list markers or a 'Question:' label."""
    for line in raw.strip().splitlines():
        line = line.strip().strip("\"'`*").strip()
        line = re.sub(r"^(question|q)\s*[:.\-]\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^\d+[.)]\s*", "", line).strip().strip("\"'")
        if len(tokens(line)) >= 2:
            return line
    return None


class LLMWriter(ABC):
    """A model writes questions; copies of the chunk are rejected and rewritten once."""

    name = "llm"
    model = ""
    label: str | None = None
    remote = False

    def __init__(self) -> None:
        self.rejected = 0  # questions that copied the text (first try)
        self.failed = 0  # still unusable after the retry

    @abstractmethod
    def generate(self, texts: list[str], sample: bool) -> list[str]:
        """Raw model output for each (already shortened) text."""

    def write(self, texts: Sequence[str]) -> list[str | None]:
        short = [t[:MAX_CHUNK_CHARS] for t in texts]
        out: list[str | None] = [clean_question(r) for r in self.generate(short, sample=False)]
        retry = [i for i, q in enumerate(out) if q is None or copied_span(q, texts[i])]
        self.rejected += sum(1 for i in retry if out[i] is not None)
        if retry:
            again = self.generate([short[i] for i in retry], sample=True)
            for i, raw in zip(retry, again, strict=True):
                q = clean_question(raw)
                out[i] = None if q is None or copied_span(q, texts[i]) else q
        self.failed += sum(1 for i in retry if out[i] is None)
        return out
