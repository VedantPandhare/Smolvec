"""Question cache: `(writer, model, chunk content hash)` -> question, in .smolvec/cache/.

The questions are derived from user chunks, so the cache lives under .smolvec/ (gitignored).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from smolvec.questions.base import QuestionWriter


def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedWriter:
    """Wraps a writer; only texts not seen before reach the model."""

    def __init__(self, writer: QuestionWriter, path: Path | None) -> None:
        self.writer = writer
        self.path = path
        self.name, self.model = writer.name, writer.model
        self.label, self.remote = writer.label, writer.remote
        self.hits = 0
        self.data: dict[str, str | None] = {}
        if path and path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.data[row["k"]] = row["q"]

    def _key(self, text: str) -> str:
        return f"{self.writer.name}\x1f{self.writer.model}\x1f{chunk_hash(text)}"

    def missing(self, texts: Sequence[str]) -> int:
        return len({k for k in map(self._key, texts) if k not in self.data})

    def write(
        self,
        texts: Sequence[str],
        *,
        batch: int = 16,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[str | None]:
        """Questions for `texts`. New ones are stored batch by batch, so an interrupted run
        (quota, Ctrl-C) keeps what it already paid for."""
        keys = [self._key(t) for t in texts]
        text_of = dict(zip(keys, texts, strict=True))
        missing = [k for k in dict.fromkeys(keys) if k not in self.data]
        self.hits += sum(1 for k in keys if k in self.data)
        for start in range(0, len(missing), batch):
            part = missing[start : start + batch]
            new = self.writer.write([text_of[k] for k in part])
            self._store(dict(zip(part, new, strict=True)))
            if progress:
                progress(min(start + batch, len(missing)), len(missing))
        return [self.data[k] for k in keys]

    def _store(self, items: dict[str, str | None]) -> None:
        self.data.update(items)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for k, q in items.items():
                f.write(json.dumps({"k": k, "q": q}, ensure_ascii=False) + "\n")
