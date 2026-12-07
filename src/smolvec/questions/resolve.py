"""Which question writer to use, and falling back when one fails (SPEC §5.3).

`auto`: local LLM (if installed) -> Gemini (only with --allow-remote) -> sentence.
A writer that fails to load, or runs out of quota part-way, hands the remaining chunks to
the next one; every switch is noted in the report.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from smolvec.errors import ConfigError
from smolvec.questions.base import OPTIMISTIC, QuestionWriter
from smolvec.questions.cache import CachedWriter
from smolvec.questions.gemini import DEFAULT_GEMINI_MODEL
from smolvec.questions.local import DEFAULT_LOCAL_MODEL
from smolvec.remote import QuotaExhausted, RemoteNotAllowed

Factory = Callable[[str], QuestionWriter]


@dataclass
class WriterPlan:
    chain: list[str]  # "local:<model>", "gemini:<model>", "sentence", "stub"
    notes: list[str] = field(default_factory=list)


def plan_writers(
    kind: str,
    *,
    allow_remote: bool,
    local_installed: bool,
    gemini_ready: bool,
    local_minutes: float | None = None,
    max_local_minutes: float = 30.0,
) -> WriterPlan:
    """The writers to try, in order. `gemini_ready`: google-genai installed and key set."""
    kind = kind.strip() or "auto"
    backend, _, model = kind.partition(":")
    if backend == "sentence":
        return WriterPlan(["sentence"])
    if backend == "gemini":
        if not allow_remote:
            raise RemoteNotAllowed(
                "The Gemini question writer sends chunk text to Google: add --allow-remote."
            )
        return WriterPlan([f"gemini:{model or DEFAULT_GEMINI_MODEL}", "sentence"])
    if backend == "local":
        chain = [f"local:{model or DEFAULT_LOCAL_MODEL}"]
        if allow_remote and gemini_ready:
            chain.append(f"gemini:{DEFAULT_GEMINI_MODEL}")
        return WriterPlan([*chain, "sentence"])
    if backend != "auto":
        raise ConfigError(
            f"unknown question writer {kind!r}: auto | local:<model> | gemini:<model> | sentence"
        )
    notes: list[str] = []
    local = f"local:{DEFAULT_LOCAL_MODEL}"
    gemini = f"gemini:{DEFAULT_GEMINI_MODEL}" if allow_remote and gemini_ready else None
    chain: list[str] = []
    if local_installed:
        chain.append(local)
    if gemini:
        slow = local_minutes is not None and local_minutes > max_local_minutes
        if local_installed and slow:
            chain.insert(0, gemini)
            notes.append(
                f"The local writer would take ~{local_minutes:.0f} min here; using Gemini "
                "first (--allow-remote)."
            )
        else:
            chain.append(gemini)
    chain.append("sentence")
    if chain == ["sentence"]:
        notes.append(
            "Questions come from the sentence writer (results are an optimistic lower bound). "
            "For better ones install smolvec[local], or use --allow-remote with GEMINI_API_KEY."
        )
    return WriterPlan(chain, notes)


@dataclass
class QuestionSet:
    questions: list[str | None]
    writers: list[str]  # writer used for each text ("" when no question was written)
    notes: list[str] = field(default_factory=list)

    @property
    def by_writer(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for w in self.writers:
            if w:
                out[w] = out.get(w, 0) + 1
        return out

    @property
    def label(self) -> str | None:
        """'optimistic lower bound' if any question came from the sentence writer."""
        return OPTIMISTIC if "sentence" in self.by_writer else None

    @property
    def llm_share(self) -> float:
        n = sum(self.by_writer.values())
        llm = sum(v for k, v in self.by_writer.items() if k not in ("sentence",))
        return llm / n if n else 0.0


def write_questions(
    plan: WriterPlan,
    texts: Sequence[str],
    factory: Factory,
    *,
    cache_dir: Path | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> QuestionSet:
    questions: list[str | None] = [None] * len(texts)
    writers = [""] * len(texts)
    notes = list(plan.notes)
    todo = list(range(len(texts)))
    for spec in plan.chain:
        if not todo:
            break
        try:
            writer = factory(spec)
        except Exception as e:  # noqa: BLE001 - load failures fall through to the next writer
            notes.append(f"Question writer {spec} could not start ({_short(e)}); falling back.")
            continue
        path = cache_dir / "questions.jsonl" if cache_dir and spec != "stub" else None
        cached = CachedWriter(writer, path)
        part = [texts[i] for i in todo]
        cb = (lambda d, t, s=spec: progress(f"Writing questions ({s})", d, t)) if progress else None
        try:
            got = cached.write(part, progress=cb)
        except Exception as e:  # noqa: BLE001 - quota, network: keep what was written
            got = [cached.data.get(cached._key(t)) for t in part]
            reason = str(e) if isinstance(e, QuotaExhausted) else _short(e)
            done = sum(1 for t in part if cached._key(t) in cached.data)
            notes.append(f"{spec} stopped after {done} of {len(part)} chunks ({reason}).")
        left = []
        for i, q, t in zip(todo, got, part, strict=True):
            if q is not None:
                questions[i], writers[i] = q, writer.name
            elif cached._key(t) not in cached.data:
                left.append(i)  # never attempted: next writer
        rejected = getattr(writer, "failed", 0)
        if rejected:
            notes.append(
                f"{rejected} question(s) from {spec} copied the chunk even after a retry and "
                "were dropped."
            )
        todo = left
    if questions and "sentence" in {w for w in writers if w} and len(set(writers) - {""}) > 1:
        notes.append(
            f"{sum(1 for w in writers if w == 'sentence')} question(s) came from the "
            "sentence writer (optimistic lower bound)."
        )
    return QuestionSet(questions, writers, notes)


def _short(e: BaseException) -> str:
    msg = str(e).splitlines()[0] if str(e) else type(e).__name__
    return msg[:160]


__all__ = ["RemoteNotAllowed", "QuestionSet", "WriterPlan", "plan_writers", "write_questions"]


def default_factory(*, rpm: float = 10, notify: Callable[[str], None] | None = None) -> Factory:
    """Build writers by spec: "local:<model>", "gemini:<model>", "sentence"."""

    def make(spec: str) -> QuestionWriter:
        backend, _, model = spec.partition(":")
        if backend == "sentence":
            from smolvec.questions.sentence import SentenceWriter

            return SentenceWriter()
        if backend == "local":
            from smolvec.questions.local import load_local

            return load_local(model or DEFAULT_LOCAL_MODEL)
        if backend == "gemini":
            from smolvec.questions.gemini import load_gemini_writer

            return load_gemini_writer(model or DEFAULT_GEMINI_MODEL, rpm=rpm, notify=notify)
        raise ConfigError(f"unknown question writer {spec!r}")

    return make


def gemini_ready() -> bool:
    """google-genai installed and GEMINI_API_KEY set (the key itself is never read here)."""
    import importlib.util
    import os

    return (
        bool(os.environ.get("GEMINI_API_KEY"))
        and importlib.util.find_spec("google") is not None
        and importlib.util.find_spec("google.genai") is not None
    )
