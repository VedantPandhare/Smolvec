"""Build the `smolvec demo` dataset: SciFact + bge-small with planted problems (dev only).

    uv run python scripts/make_demo.py            # needs scripts/scifact.py output first

Reads .smolvec/datasets/scifact/{corpus.jsonl, bge-small/}. Writes
.smolvec/demo-build/smolvec-demo-scifact-v1.zip and prints its size and sha256 for
src/smolvec/demo.py. Upload the zip to the GitHub release `demo-data-v1`. Never commit it:
SciFact is CC BY-NC 2.0 and is redistributed non-commercially, with attribution, in the zip.

Planted (seeded, listed in PLANTED.md inside the zip):
  40 exact text duplicates   copies of chunks under new ids (same text, same vector)
  30 near-duplicates         lightly edited text, vector at cosine ~0.99
   5 zero + 3 NaN vectors    on existing chunks
 300 simulated second model  a block of chunks rotated by a random orthogonal matrix
  25 orphan sources          removed from the manifest
  15 stale sources           manifest hash changed (a newer version of the file)
  10 missing sources         in the manifest, never indexed
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(".smolvec") / "datasets" / "scifact"
OUT = Path(".smolvec") / "demo-build"
NAME = "smolvec-demo-scifact-v1"
MODEL = "BAAI/bge-small-en-v1.5"
SEED = 2026

CONFIG = """\
# smolvec config for the demo dataset (SciFact + planted problems).
[source]
type = "files"
vectors = "vectors.npy"
records = "records.jsonl"
metric = "cosine"
text_field = "text"
source_id_field = "source"
content_hash_field = "content_hash"

[embedder]                       # for the text checks: smolvec check demo --embedder auto
kind = "st:BAAI/bge-small-en-v1.5"
"""

LICENSE = """\
# SciFact: license and attribution

The chunk text in this dataset is the SciFact corpus (scientific abstracts), as distributed
by the BEIR benchmark.

- Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020.
  https://github.com/allenai/scifact
- Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information
  Retrieval Models", NeurIPS 2021 Datasets and Benchmarks. https://github.com/beir-cellar/beir

SciFact is licensed under Creative Commons Attribution-NonCommercial 2.0 (CC BY-NC 2.0),
https://creativecommons.org/licenses/by-nc/2.0/. This copy is redistributed non-commercially
for demonstrating smolvec. Changes: embedded with BAAI/bge-small-en-v1.5, and problems were
planted on purpose (see PLANTED.md): duplicate and edited copies, broken vectors, a rotated
block, and a source manifest with removed, changed and extra entries.
"""


def h16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    corpus_path = ROOT / "corpus.jsonl"
    vec_path = ROOT / "bge-small" / "corpus.npy"
    info = json.loads((ROOT / "bge-small" / "info.json").read_text("utf-8"))
    if not corpus_path.exists() or not vec_path.exists():
        print("Run scripts/scifact.py first.")
        return 1
    docs = {}
    for line in corpus_path.read_text("utf-8").splitlines():
        d = json.loads(line)
        docs[d["_id"]] = (d.get("title") or "").strip() + "\n" + d["text"].strip()
    ids = [str(i) for i in info["corpus_ids"]]
    vectors = np.load(vec_path).astype(np.float32)
    assert len(ids) == len(vectors)
    rng = np.random.default_rng(SEED)
    n, dim = vectors.shape

    records = [
        {
            "id": f"doc-{cid}",
            "text": docs[cid],
            "source": f"papers/{cid}.txt",
            "content_hash": h16(docs[cid]),
            "model": MODEL,
        }
        for cid in ids
    ]
    rows = [vectors[i] for i in range(n)]
    order = rng.permutation(n)
    take = iter(order.tolist())

    def pick(k: int) -> list[int]:
        return [next(take) for _ in range(k)]

    planted: dict[str, list[str]] = {}

    exact = pick(40)
    planted["exact text duplicates (copies)"] = []
    for i in exact:
        rec = {**records[i], "id": records[i]["id"] + "-copy"}
        records.append(rec)
        rows.append(vectors[i].copy())
        planted["exact text duplicates (copies)"].append(rec["id"])

    near = pick(30)
    planted["near-duplicates (edited copies)"] = []
    for i in near:
        rec = {
            **records[i],
            "id": records[i]["id"] + "-v2",
            "text": records[i]["text"] + "\n(Revised version of this abstract.)",
        }
        noise = rng.normal(size=dim).astype(np.float32)
        noise -= noise @ vectors[i] * vectors[i]
        noise /= np.linalg.norm(noise)
        v = vectors[i] * 0.99 + noise * np.sqrt(1 - 0.99**2)
        records.append(rec)
        rows.append(v.astype(np.float32))
        planted["near-duplicates (edited copies)"].append(rec["id"])

    zero, nan = pick(5), pick(3)
    for i in zero:
        rows[i] = np.zeros(dim, np.float32)
    for i in nan:
        rows[i] = np.full(dim, np.nan, np.float32)
    planted["zero vectors"] = [records[i]["id"] for i in zero]
    planted["NaN vectors"] = [records[i]["id"] for i in nan]

    block = pick(300)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    for i in block:
        rows[i] = (vectors[i] @ q).astype(np.float32)  # same text, a different "model" space
    planted["simulated second model (rotated vectors)"] = [records[i]["id"] for i in block]

    # manifest: every indexed source as it is "today"
    manifest = {r["source"]: h16(docs[r["source"][7:-4]]) for r in records}
    orphan, stale = pick(25), pick(15)
    for i in orphan:
        manifest.pop(records[i]["source"], None)
    for i in stale:
        manifest[records[i]["source"]] = h16(docs[ids[i]] + " (updated)")
    missing = [f"papers/new-{k:03d}.txt" for k in range(10)]
    for m in missing:
        manifest[m] = h16(m)
    planted["orphan sources (removed from the manifest)"] = [records[i]["source"] for i in orphan]
    planted["stale sources (changed since indexing)"] = [records[i]["source"] for i in stale]
    planted["missing sources (never indexed)"] = missing

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / NAME
    tmp.mkdir(exist_ok=True)
    np.save(tmp / "vectors.npy", np.stack(rows).astype(np.float32))
    with (tmp / "records.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), "utf-8")
    (tmp / "smolvec.toml").write_text(CONFIG, encoding="utf-8")
    (tmp / "LICENSE-SCIFACT.md").write_text(LICENSE, encoding="utf-8")
    lines = [
        "# Planted problems",
        "",
        f"SciFact ({n:,} abstracts, {MODEL}) plus these problems, planted on purpose "
        f"(seed {SEED}). The rotated block simulates a second embedding model; it is not real "
        "output of another model.",
        "",
    ]
    for title, items in planted.items():
        lines += [f"## {title} ({len(items)})", "", *[f"- {x}" for x in items], ""]
    (tmp / "PLANTED.md").write_text("\n".join(lines), encoding="utf-8")

    zpath = OUT / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(tmp.iterdir()):
            z.write(p, f"{NAME}/{p.name}")
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    print(f"{zpath}: {zpath.stat().st_size:,} bytes, {len(records):,} chunks")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
