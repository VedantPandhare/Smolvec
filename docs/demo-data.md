# Demo dataset

`smolvec demo` downloads a ready-made index so a new user sees a full report in about a
minute, without embedding anything. Embedding SciFact with bge-small takes about 19 minutes
on a laptop CPU, which is why the demo data is shipped pre-embedded.

## What it is

The data is BEIR SciFact: 5,183 scientific abstracts, embedded with `BAAI/bge-small-en-v1.5`.
These problems were planted on purpose, and `PLANTED.md` inside the zip lists every id:

| Planted | Count | Found by |
|---|---|---|
| Exact text duplicates (copies under new ids) | 40 | duplicates (`exact_text_duplicate`), listed in `delete_ids.txt` |
| Near-duplicates (edited text, cosine ≈ 0.99) | 30 | duplicates (`near_duplicate_group`); advice only |
| Zero / NaN vectors | 5 / 3 | broken, listed in `reembed_ids.txt` |
| Simulated second model (300 chunks rotated by a random orthogonal matrix) | 300 | mixed model (`possible_second_model`) |
| Orphan sources (removed from the manifest) | 25 | staleness, listed in `delete_ids.txt` |
| Stale sources (manifest hash changed) | 15 | staleness, listed in `reembed_ids.txt` |
| Missing sources (in the manifest only) | 10 | staleness |

The rotated block simulates a second embedding model. It is not real output of another
model, and `PLANTED.md` says so.

Check run on 2026-12-08 (`--embedder none`, laptop CPU): snapshot and check took 16 s in
total. The run found all 40 exact copies, 29 of the 30 near-duplicates (the duplicate check
samples its queries), all 8 broken vectors, all 300 rotated chunks, and the exact orphan,
stale and missing counts.

## License

SciFact is licensed CC BY-NC 2.0 (Wadden et al., EMNLP 2020; distributed by BEIR). The zip
redistributes it non-commercially, with attribution and a description of the changes, in
`LICENSE-SCIFACT.md`. The data is never committed to this repository.

## Building and publishing (maintainers)

1. `uv sync --group bench && uv run --group bench python scripts/scifact.py --models bge-small`
   (about 19 minutes on a CPU), then `uv run python scripts/make_demo.py`.
2. The script prints the zip's size and sha256. Put both in `src/smolvec/demo.py`
   (`DEMO_SIZE`, `DEMO_SHA256`).
3. Upload `.smolvec/demo-build/smolvec-demo-scifact-v1.zip` as an asset of the GitHub
   release `demo-data-v1`.

Current asset `smolvec-demo-scifact-v1.zip`: 10,496,180 bytes, sha256
`d75dfbfa902599ba5e3f62427dc7318d0ac62590e09363a9d82075a2a0808308`.

Note: `np.save` and zip timestamps make each rebuild's sha256 different. After rebuilding,
upload the new zip and update `demo.py` together.
