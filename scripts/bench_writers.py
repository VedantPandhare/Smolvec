"""Benchmark question writers on SciFact (manual, dev only; Phase 4 Task 9).

    uv run --group bench python scripts/bench_writers.py [--yes] [--chunks 200]
        [--models Qwen/Qwen2.5-0.5B-Instruct,...] [--gemini gemini-2.5-flash-lite]

For 200 SciFact chunks that have real test queries, each writer writes one question per
chunk. We measure:
  - seconds per question (CPU, this machine);
  - own-question hit@10: the chunk is in the top 10 when its question is embedded with
    bge-small (query prefix) and searched over all 5,183 SciFact chunks;
  - copy rate: first-try questions sharing an 8-token span with the chunk (then retried);
  - word overlap: share of the question's content words that appear in the chunk;
and compare with the real SciFact test queries for the same chunks.

Needs scripts/scifact.py --models bge-small first. Local models are downloaded from Hugging
Face (sizes shown; confirm). --gemini needs GEMINI_API_KEY in the environment and sends the
200 chunks (public SciFact abstracts) to Google.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smolvec.embedders.hub import download_size, is_cached  # noqa: E402
from smolvec.embedders.presets import BGE_QUERY  # noqa: E402
from smolvec.preflight import human_bytes  # noqa: E402
from smolvec.questions.base import LLMWriter, copied_span, tokens  # noqa: E402
from smolvec.questions.sentence import _STOP, SentenceWriter  # noqa: E402

ROOT = Path(".smolvec") / "datasets" / "scifact"
OUT = Path(".smolvec") / "bench" / "writers"
CANDIDATES = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _sample(n: int) -> tuple[list[int], list[str], dict[int, list[str]]]:
    info = json.loads((ROOT / "bge-small" / "info.json").read_text(encoding="utf-8"))
    corpus = _read_jsonl(ROOT / "corpus.jsonl")
    queries = {q["_id"]: q["text"] for q in _read_jsonl(ROOT / "queries.jsonl")}
    pos = {c: i for i, c in enumerate(info["corpus_ids"])}
    real: dict[int, list[str]] = {}
    with (ROOT / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            q, c, s = line.rstrip("\n").split("\t")
            if int(s) > 0 and c in pos:
                real.setdefault(pos[c], []).append(queries[q])
    rows = sorted(real)[:: max(1, len(real) // n)][:n]
    texts = [(corpus[r].get("title", "") + " " + corpus[r]["text"]).strip() for r in rows]
    return rows, texts, {r: real[r] for r in rows}


class _Recorder(LLMWriter):
    """Wraps a writer to count first-try copies (LLMWriter retries them)."""

    def __init__(self, inner: LLMWriter) -> None:
        super().__init__()
        self.inner = inner
        self.name, self.model = inner.name, inner.model
        self.first: list[str] = []

    def generate(self, texts: list[str], sample: bool) -> list[str]:
        out = self.inner.generate(texts, sample)
        if not sample:
            self.first.extend(out)
        return out


def _overlap(question: str, text: str) -> float:
    q = {w for w in tokens(question) if w not in _STOP and len(w) > 2}
    return len(q & set(tokens(text))) / len(q) if q else 0.0


def _hit10(model, corpus: np.ndarray, qs: list[str | None], rows: list[int]) -> float:
    ok = [(q, r) for q, r in zip(qs, rows, strict=True) if q]
    if not ok:
        return 0.0
    v = model.encode([BGE_QUERY + q for q, _ in ok], normalize_embeddings=True, batch_size=32)
    top = np.argsort(-(np.asarray(v, np.float32) @ corpus.T), axis=1)[:, :10]
    return float(np.mean([r in top[i] for i, (_, r) in enumerate(ok)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", type=int, default=200)
    ap.add_argument("--models", default=",".join(CANDIDATES))
    ap.add_argument("--gemini", default="", help="also run this Gemini model (remote)")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]
    todo = [m for m in models if not is_cached(m)]
    if todo:
        print("Pre-flight: these models will be downloaded from huggingface.co:")
        for m in todo:
            size = download_size(m)
            print(f"  {m} ({human_bytes(size) if size else 'size unknown'})")
        if not args.yes and input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Cancelled.")
    if args.gemini:
        print(
            f"Pre-flight: {args.chunks} SciFact abstracts will be sent to Gemini "
            f"({args.gemini}); free-tier text may be used by Google."
        )

    from sentence_transformers import SentenceTransformer

    info = json.loads((ROOT / "bge-small" / "info.json").read_text(encoding="utf-8"))
    bge = SentenceTransformer(info["model"], revision=info["revision"], device="cpu")
    corpus = np.load(ROOT / "bge-small" / "corpus.npy")
    rows, texts, real = _sample(args.chunks)
    OUT.mkdir(parents=True, exist_ok=True)

    results = []
    real_q = [real[r][0] for r in rows]
    results.append(
        {
            "writer": "real SciFact queries",
            "hit_at_10": _hit10(bge, corpus, real_q, rows),
            "copy_rate": float(
                np.mean([copied_span(q, t) for q, t in zip(real_q, texts, strict=False)])
            ),
            "word_overlap": float(
                np.mean([_overlap(q, t) for q, t in zip(real_q, texts, strict=False)])
            ),
            "seconds_per_question": None,
        }
    )
    t0 = time.perf_counter()
    sq = SentenceWriter().write(texts)
    results.append(
        {
            "writer": "sentence",
            "hit_at_10": _hit10(bge, corpus, sq, rows),
            "copy_rate": float(
                np.mean([bool(q) and copied_span(q, t) for q, t in zip(sq, texts, strict=False)])
            ),
            "word_overlap": float(
                np.mean([_overlap(q or "", t) for q, t in zip(sq, texts, strict=False)])
            ),
            "seconds_per_question": (time.perf_counter() - t0) / len(texts),
        }
    )

    writers = [("local", m) for m in models] + ([("gemini", args.gemini)] if args.gemini else [])
    for kind, m in writers:
        if kind == "local":
            from smolvec.questions.local import load_local

            t_load = time.perf_counter()
            inner = load_local(m)
            load_s = time.perf_counter() - t_load
        else:
            from smolvec.questions.gemini import load_gemini_writer

            inner, load_s = load_gemini_writer(m, rpm=10, notify=print), 0.0
        rec = _Recorder(inner)
        t0 = time.perf_counter()
        qs = rec.write(texts)
        secs = (time.perf_counter() - t0) / len(texts)
        first_copy = float(
            np.mean([copied_span(q, t) for q, t in zip(rec.first, texts, strict=False)])
        )
        row = {
            "writer": f"{kind}:{m}",
            "hit_at_10": _hit10(bge, corpus, qs, rows),
            "copy_rate": first_copy,
            "dropped": sum(q is None for q in qs),
            "word_overlap": float(
                np.mean([_overlap(q or "", t) for q, t in zip(qs, texts, strict=False)])
            ),
            "seconds_per_question": secs,
            "load_seconds": load_s,
        }
        results.append(row)
        print(json.dumps(row))
        safe = m.replace("/", "__")
        (OUT / f"{safe}.json").write_text(
            json.dumps({"rows": rows, "questions": qs, "first_try": rec.first}, indent=1),
            encoding="utf-8",
        )
        del inner, rec

    print("\nwriter | hit@10 | copy (1st try) | word overlap | s/question")
    for r in results:
        s = r["seconds_per_question"]
        print(
            f"{r['writer']} | {r['hit_at_10']:.3f} | {r['copy_rate']:.1%} | "
            f"{r['word_overlap']:.2f} | {'-' if s is None else f'{s:.2f}'}"
        )
    (OUT / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
