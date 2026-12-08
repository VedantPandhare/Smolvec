---
name: shrink
description: Recommend how far a vector index can be compressed (fewer dimensions, float16, int8, binary, rescoring) while keeping its search results, with ready config for Qdrant, pgvector, FAISS or Pinecone. Use when the user asks to cut vector DB memory or cost, quantize embeddings, or choose a compression setting.
---

# Shrink: compression advice with smolvec

Use the `smolvec` MCP tools. smolvec measures, on the user's own vectors, how many of each
query's exact top-10 results every compressed setting keeps, and recommends the cheapest one
that keeps the target (95% by default). It never changes the database.

## Steps

1. Get a snapshot: `list_snapshots`, or `take_snapshot` (show the estimate, confirm only
   after the user agrees). See the index-checkup skill for writing `smolvec.toml`.
2. `recommend_compression` with the snapshot name (and `target_overlap` if the user named
   one). Show the estimate, then call again with `confirm: true`.
3. Explain the result:
   - the recommended setting and its memory saving;
   - overlap@10 with its 95% interval, and the query source (pseudo queries are an estimate:
     real queries can differ, and the recommendation then needs a higher margin);
   - the mode (within-sample numbers can be off by a few points);
   - any notes, for example that the model is not Matryoshka-trained, so cutting dimensions
     loses results.
4. Show the config file for the user's database (`config_files`) and explain how to apply
   it. Applying it is the user's step: for Qdrant and pgvector it creates a new index or
   collection setting; for Pinecone fewer dimensions need a new index and a re-upload.
5. If no setting meets the target, say so and recommend keeping the current one.
