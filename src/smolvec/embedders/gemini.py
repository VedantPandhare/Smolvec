"""Gemini embedder (extra: smolvec[gemini]). Remote: needs --allow-remote."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from smolvec.embedders.base import Embedder
from smolvec.embedders.presets import PrefixSettings, resolve_prefixes
from smolvec.remote import RemoteCaller, gemini_client

BATCH = 100  # texts per embed_content request
DEFAULT_RPM = 10


class EmbeddingCache:
    """`(model, dims, task type, text)` -> vector, in a jsonl file under .smolvec/cache/."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, np.ndarray] = {}
        if path and path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        raw = base64.b64decode(row["v"])
                        self.data[row["k"]] = np.frombuffer(raw, np.float32).copy()

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()

    def put(self, items: dict[str, np.ndarray]) -> None:
        self.data.update(items)
        if self.path is None or not items:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for k, v in items.items():
                b64 = base64.b64encode(np.asarray(v, np.float32).tobytes()).decode()
                f.write(json.dumps({"k": k, "v": b64}) + "\n")


class GeminiEmbedder(Embedder):
    remote = True

    def __init__(
        self,
        model: str,
        prefixes: PrefixSettings,
        *,
        output_dimensionality: int = 0,
        client: Any = None,
        caller: RemoteCaller | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        super().__init__(prefixes)
        self.model = model
        self.name = f"gemini:{model}"
        self.dims = output_dimensionality
        self.client = gemini_client(client)
        self.caller = caller or RemoteCaller("Gemini", DEFAULT_RPM)
        self.cache = cache or EmbeddingCache(None)

    def _request(self, texts: list[str], task_type: str | None) -> list[np.ndarray]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=self.dims or None
        )
        res = self.caller(
            lambda: self.client.models.embed_content(
                model=self.model, contents=texts, config=config
            )
        )
        return [np.asarray(e.values, np.float32) for e in res.embeddings]

    def _encode(self, texts: list[str], task_type: str | None) -> np.ndarray:
        keys = [EmbeddingCache.key(self.model, self.dims, task_type, t) for t in texts]
        todo = list(dict.fromkeys(k for k in keys if k not in self.cache.data))
        text_of = dict(zip(keys, texts, strict=True))
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            vecs = self._request([text_of[k] for k in batch], task_type)
            self.cache.put(dict(zip(batch, vecs, strict=True)))
        if not texts:
            return np.zeros((0, self.dims or 0), np.float32)
        return np.stack([self.cache.data[k] for k in keys]).astype(np.float32)


def load_gemini(
    model: str,
    *,
    preset: str = "auto",
    query_prefix: str = "",
    document_prefix: str = "",
    output_dimensionality: int = 0,
    rpm: float = DEFAULT_RPM,
    cache_dir: Path | None = None,
    client: Any = None,
    notify=None,
) -> GeminiEmbedder:
    prefixes = resolve_prefixes(model, preset, query_prefix, document_prefix)
    cache = EmbeddingCache(cache_dir / "gemini_embeddings.jsonl" if cache_dir else None)
    caller = RemoteCaller("Gemini", rpm, notify=notify)
    return GeminiEmbedder(
        model,
        prefixes,
        output_dimensionality=output_dimensionality,
        client=client,
        caller=caller,
        cache=cache,
    )
