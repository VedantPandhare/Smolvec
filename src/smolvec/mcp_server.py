"""`smolvec mcp`: the MCP server (stdio). SPEC §8.

Every tool is read-only towards the user's vector DB. Tools that cost time, disk, downloads
or Pinecone reads return the pre-flight estimate unless called with `confirm=true`; the
assistant must ask the user before confirming. Remote models (Gemini) are used only when the
user set `[questions] allow_remote = true` in smolvec.toml: no tool argument can allow them.
Secrets come only from environment variables and are scrubbed from every message.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from smolvec import service
from smolvec.config import load_config
from smolvec.errors import SmolvecError
from smolvec.preflight import estimate_check_seconds, human_seconds
from smolvec.report.build import PREVIEW_CHARS
from smolvec.snapshot import DEFAULT_ROOT

INSTRUCTIONS = """\
smolvec checks a RAG vector index (Chroma, Qdrant, pgvector, Pinecone or .npy files) without
ever writing to it. Typical flow: list_snapshots -> take_snapshot (reads the DB into a local
snapshot) -> run_checkup (all checks, writes report.html/report.json and fix files) ->
get_findings / explain_chunk for details. recommend_compression gives the Shrink advice only;
diff_snapshots compares two snapshots.

Tools marked costly return a pre-flight estimate first. Show it to the user and call again
with confirm=true only after the user agrees. Never claim smolvec changed the database: fixes
are files (fixes/delete_ids.txt, reembed_ids.txt, compression configs) that the user reviews
and applies. Always mention the mode (full or within-sample), the sample sizes, the labels
and the confidence of findings you report.
"""

_CONFIDENCE = {"high": 0, "medium": 1, "low": 2}
_SECRET_ENV = ("PINECONE_API_KEY", "QDRANT_API_KEY", "DATABASE_URL", "GEMINI_API_KEY")
_URL_CREDENTIALS = re.compile(r"(\w+://)[^/@\s:]+(:[^/@\s]*)?@")
_MAX_IDS = 20

READ_LOCAL = ToolAnnotations(read_only_hint=True, open_world_hint=False)
READS_SOURCE = ToolAnnotations(read_only_hint=True, open_world_hint=True)
WRITES_LOCAL = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def scrub(text: str) -> str:
    """Remove credentials: user:password@ in URLs and the values of the secret env vars."""
    text = _URL_CREDENTIALS.sub(r"\1***@", text)
    for name in _SECRET_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 4:
            text = text.replace(value, "***")
    return text


def _fail(e: Exception) -> ToolError:
    return ToolError(scrub(str(e)))


def _preview(text: Any) -> str | None:
    if not text:
        return None
    t = " ".join(str(text).split())
    return t if len(t) <= PREVIEW_CHARS else t[:PREVIEW_CHARS].rstrip() + "…"


async def _in_thread(ctx: Context | None, work: Callable[[Callable[[str, int, int], None]], Any]):
    """Run blocking work in a worker thread; forward its progress as MCP progress
    notifications (a counter that only grows, with the stage in the message)."""
    state = {"count": 0, "last": 0.0}

    def update(stage: str, done: int, total: int) -> None:
        if ctx is None:
            return
        now = time.monotonic()
        if now - state["last"] < 0.5 and done < total:
            return
        state["last"] = now
        state["count"] += 1
        message = f"{stage}: {done:,}/{total:,}" if total else stage
        try:
            anyio.from_thread.run(ctx.report_progress, state["count"], None, message)
        except Exception:  # noqa: BLE001 - progress is best effort
            pass

    return await anyio.to_thread.run_sync(lambda: work(update))


def _estimate(lines: list[str], seconds: float | None = None, **extra: Any) -> dict[str, Any]:
    out = {
        "status": "needs_confirmation",
        "estimate": [scrub(x) for x in lines if x],
        "next": "Show this estimate to the user. If they agree, call again with confirm=true.",
        **extra,
    }
    if seconds is not None:
        out["estimated_time"] = human_seconds(seconds)
    return out


def _report_of(name: str) -> dict[str, Any]:
    path = service.report_dir(None, name) / "report.json"
    if not path.exists():
        raise ToolError(f"No report for {name!r} yet: run run_checkup first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _neighbours(snap: Any, row: int, k: int) -> list[tuple[int, float]]:
    """Exact top-k for one stored vector, by the snapshot's metric, in blocks."""
    vectors = snap.vectors
    q = np.asarray(vectors[row], np.float64)
    if not np.isfinite(q).all():
        return []
    metric = snap.meta.metric
    if metric == "cosine":
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        q = q / norm
    best: list[tuple[float, int]] = []
    block = 65_536
    for start in range(0, len(vectors), block):
        x = np.asarray(vectors[start : start + block], np.float64)
        ok = np.isfinite(x).all(1)
        with np.errstate(all="ignore"):
            if metric == "cosine":
                norms = np.linalg.norm(x, axis=1)
                ok &= norms > 0
                score = (x @ q) / np.where(norms > 0, norms, 1)
            elif metric == "dot":
                score = x @ q
            elif metric == "l2":
                score = -np.linalg.norm(x - q, axis=1)
            else:
                score = -np.abs(x - q).sum(1)
        score = np.where(ok, score, -np.inf)
        if 0 <= row - start < len(x):
            score[row - start] = -np.inf  # not its own neighbour
        top = np.argsort(-score)[:k]
        best.extend((float(score[i]), start + int(i)) for i in top if np.isfinite(score[i]))
        best = sorted(best, reverse=True)[:k]
    return [(r, s) for s, r in best]


def _cause_for(finding: dict[str, Any], chunk_id: str) -> str | None:
    kind = finding["kind"]
    if kind == "bad_hub":
        return "hub: appears in far more result lists than chance, crowding out other chunks"
    if kind in ("near_duplicate_group", "exact_text_duplicate"):
        keeper = finding["evidence"].get("keeper")
        role = "kept copy" if keeper == chunk_id else f"copy of {keeper}"
        return f"duplicate ({role}): near-identical chunks share its results"
    if kind in ("nan", "inf", "zero"):
        return f"broken vector ({kind}): it can't be retrieved; re-embed it"
    if kind == "norm_outlier":
        return "unusual vector length: embedded differently from the rest"
    if kind in ("possible_second_model", "model_field_differs"):
        return "possibly embedded with a different model than the rest of the index"
    if kind in ("orphan_source", "stale_source"):
        return f"{kind.replace('_', ' ')}: its source file is gone or changed"
    return None


def build_server(root: Path = DEFAULT_ROOT) -> MCPServer:
    mcp = MCPServer("smolvec", instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_LOCAL)
    def list_snapshots() -> list[dict[str, Any]]:
        """Local snapshots smolvec has taken, and whether each has a report."""
        out = []
        for s in service.list_snapshots(root):
            m = s.meta
            report = service.report_dir(None, m.name) / "report.json"
            out.append(
                {
                    "name": m.name,
                    "source": f"{m.source_type}: {m.collection}",
                    "chunks": m.count,
                    "dims": m.dim,
                    "metric": m.metric,
                    "mode": m.mode,
                    "sample_p": m.sample_p,
                    "created": m.created_at,
                    "complete": m.complete,
                    "report": str(report.resolve()) if report.exists() else None,
                }
            )
        return out

    @mcp.tool(annotations=READ_LOCAL)
    def get_findings(
        snapshot: str, check: str | None = None, limit: int = 20, include_text: bool = True
    ) -> dict[str, Any]:
        """Findings from the snapshot's last checkup, most confident first. `check`: broken,
        duplicates, hubs, mixed_model, reachability, staleness or shrink. Text previews are
        short (200 characters); include_text=false leaves them out."""
        report = _report_of(snapshot)
        checks = [c for c in report["checks"] if check is None or c["check"] == check]
        if check is not None and not checks:
            raise ToolError(f"No {check!r} check in the report for {snapshot!r}.")
        findings = []
        for c in checks:
            for f in c["findings"]:
                item = {**f, "chunk_count": len(f["chunk_ids"]), "labels": c["labels"]}
                item["chunk_ids"] = f["chunk_ids"][:_MAX_IDS]
                if not include_text:
                    item["previews"] = {}
                findings.append(item)
        findings.sort(key=lambda f: _CONFIDENCE.get(f["confidence"], 3))
        limit = max(1, min(limit, 200))
        return {
            "summary": service.summary_of(report),
            "findings": findings[:limit],
            "more": max(0, len(findings) - limit),
        }

    @mcp.tool(annotations=READ_LOCAL)
    def explain_chunk(snapshot: str, chunk_id: str, include_text: bool = True) -> dict[str, Any]:
        """Everything about one chunk: the findings that name it, its 10 nearest neighbours in
        the snapshot, and the likely causes."""
        try:
            snap = service.open_snapshot(snapshot, root)
        except SmolvecError as e:
            raise _fail(e) from None
        try:
            row = snap.ids.index(chunk_id)
        except ValueError:
            raise ToolError(f"No chunk {chunk_id!r} in snapshot {snapshot!r}.") from None
        texts = snap.texts() if include_text else None
        findings, causes = [], []
        path = service.report_dir(None, snap.meta.name) / "report.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            for c in report["checks"]:
                for f in c["findings"]:
                    if chunk_id in f["chunk_ids"] or f["evidence"].get("keeper") == chunk_id:
                        findings.append({k: v for k, v in f.items() if k not in ("previews",)})
                        cause = _cause_for(f, chunk_id)
                        if cause:
                            causes.append(cause)
                        causes.extend(f["evidence"].get("likely_causes") or [])
        neighbours = [
            {
                "id": snap.ids[r],
                "score": round(score, 4),
                **({"text": _preview(texts[r])} if texts else {}),
            }
            for r, score in _neighbours(snap, row, 10)
        ]
        return {
            "chunk_id": chunk_id,
            "snapshot": snap.meta.name,
            "metric": snap.meta.metric,
            "mode": snap.meta.mode,
            **({"text": _preview(texts[row])} if texts else {}),
            "findings": findings,
            "likely_causes": list(dict.fromkeys(causes)),
            "neighbours": neighbours,
            "note": None if path.exists() else "No report yet: run run_checkup for findings.",
        }

    @mcp.tool(annotations=READS_SOURCE)
    async def take_snapshot(
        ctx: Context,
        config: str = "smolvec.toml",
        collection: str | None = None,
        mode: str = "auto",
        name: str | None = None,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Read the index named in smolvec.toml ([source]) into a local snapshot, read-only.
        Credentials come from env vars, never from arguments. Costly: returns an estimate
        (disk, memory, time, Pinecone read units) unless confirm=true."""
        try:
            cfg = load_config(Path(config) if Path(config).exists() else None)
            plan = service.plan_snapshot(cfg, {"collection": collection}, mode, root)
        except SmolvecError as e:
            raise _fail(e) from None
        if not confirm:
            if hasattr(plan.adapter, "close"):
                plan.adapter.close()
            return _estimate(plan.lines)

        def work(update):
            total = plan.info.count
            return service.run_snapshot(
                plan, out=root, name=name, progress=lambda n: update("Reading", n, total)
            )

        try:
            snap = await _in_thread(ctx, work)
        except SmolvecError as e:
            raise _fail(e) from None
        m = snap.meta
        return {
            "status": "done",
            "snapshot": m.name,
            "chunks": m.count,
            "mode": m.mode,
            "sample_p": m.sample_p,
            "complete": m.complete,
            "note": m.note,
            "next": "run_checkup with this snapshot name",
        }

    @mcp.tool(annotations=WRITES_LOCAL)
    async def run_checkup(
        ctx: Context,
        snapshot: str,
        config: str = "smolvec.toml",
        sample_queries: int | None = None,
        manifest: str | None = None,
        embedder: str | None = None,
        text_only: bool = False,
        include_text_in_report: bool = True,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """All checks on a snapshot (broken vectors, duplicates, hubs, mixed models,
        reachability, staleness with a manifest, Shrink). Writes report.html, report.json and
        fixes/ next to the report; never touches the database. `embedder`: st:<model> or
        none (default: from smolvec.toml). Costly: returns an estimate (time, model
        downloads) unless confirm=true."""
        try:
            cfg = load_config(Path(config) if Path(config).exists() else None)
            snap = service.open_snapshot(snapshot, root)
            req = service.CheckRequest(
                queries=sample_queries,
                embedder=embedder,
                text_only=text_only,
                manifest=Path(manifest) if manifest else None,
                no_text=not include_text_in_report,
            )
            said: list[str] = []
            plan = service.plan_check(
                snap,
                cfg,
                req,
                yes=False,
                confirm=lambda _q: confirm,
                say=said.append,
                remote_by_prompt=False,
            )
        except SmolvecError as e:
            raise _fail(e) from None
        if not confirm:
            return _estimate(plan.lines, plan.seconds)
        try:
            run = await _in_thread(ctx, lambda update: service.run_check(plan, update))
            outputs = service.write_outputs(
                run,
                snap,
                cfg,
                service.report_dir(None, snap.meta.name),
                no_text=req.no_text,
            )
        except SmolvecError as e:
            raise _fail(e) from None
        return {
            "status": "done",
            **service.summary_of(outputs.report),
            "report_html": str(outputs.html.resolve()),
            "report_json": str((outputs.folder / "report.json").resolve()),
            "fix_files": [str((outputs.folder / f["path"]).resolve()) for f in outputs.fixes],
            "next": "get_findings or explain_chunk for details. Fix files are for the user to "
            "review and run; smolvec never changes the database.",
        }

    @mcp.tool(annotations=WRITES_LOCAL)
    async def recommend_compression(
        ctx: Context,
        snapshot: str,
        target_overlap: float = 0.95,
        sample_queries: int | None = None,
        config: str = "smolvec.toml",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Shrink: the cheapest compression (fewer dims, float16/int8/binary, rescoring) that
        keeps `target_overlap` of each query's exact top-10, with config files for the user's
        DB. Costly: returns an estimate unless confirm=true."""
        if not 0 < target_overlap <= 1:
            raise ToolError("target_overlap must be in (0, 1].")
        try:
            cfg = load_config(Path(config) if Path(config).exists() else None)
            snap = service.open_snapshot(snapshot, root)
            opts, n_q, seconds = service.plan_shrink(snap, cfg, sample_queries, target_overlap)
        except SmolvecError as e:
            raise _fail(e) from None
        if not confirm:
            m = snap.meta
            return _estimate([f"{m.count:,} chunks x {m.dim} dims, {n_q:,} queries"], seconds)
        try:
            run = await _in_thread(
                ctx, lambda update: service.run_shrink_only(snap, opts, n_q, update)
            )
            outputs = service.write_outputs(
                run, snap, cfg, service.report_dir(None, snap.meta.name), no_text=True
            )
        except SmolvecError as e:
            raise _fail(e) from None
        result = run.outcome.result
        finding = result.findings[0] if result.findings else None
        return {
            "status": "done",
            "snapshot": snap.meta.name,
            "mode": snap.meta.mode,
            "queries": n_q,
            "query_source": result.summary["query_source"],
            "recommended": result.summary["recommended"],
            "evidence": finding.evidence if finding else None,
            "confidence": finding.confidence if finding else None,
            "fix": finding.fix if finding else "Keep the current setting.",
            "notes": result.notes,
            "config_files": [str(p.resolve()) for p in outputs.configs],
            "report_html": str(outputs.html.resolve()),
        }

    @mcp.tool(annotations=READ_LOCAL)
    async def diff_snapshots(
        ctx: Context, a: str, b: str, config: str = "smolvec.toml", confirm: bool = False
    ) -> dict[str, Any]:
        """Compare two snapshots: added/removed/changed chunks, how each shared chunk's top-10
        moved, new hubs/duplicates/broken vectors, and the [gate] verdict. Costly: returns an
        estimate unless confirm=true."""
        from smolvec.checks.run import VectorCheckOptions, auto_queries, search_passes
        from smolvec.diff import DIFF_QUERIES, GateThresholds, markdown, run_diff

        try:
            cfg = load_config(Path(config) if Path(config).exists() else None)
            sa, sb = service.open_snapshot(a, root), service.open_snapshot(b, root)
        except SmolvecError as e:
            raise _fail(e) from None
        seconds = 0.0
        for s in (sa, sb):
            n_q = auto_queries(s.meta.count, s.meta.dim, None)
            seconds += estimate_check_seconds(
                s.meta.count, s.meta.dim, n_q, search_passes(s.meta.metric)
            )
            seconds += estimate_check_seconds(s.meta.count, s.meta.dim, DIFF_QUERIES, 1)
        if not confirm:
            lines = [
                f"{sa.meta.name} ({sa.meta.count:,} chunks) vs {sb.meta.name} "
                f"({sb.meta.count:,}): checks on both"
            ]
            return _estimate(lines, seconds)
        g, t = cfg.gate, cfg.thresholds
        limits = GateThresholds(
            g.max_hit_drop, g.min_overlap, g.max_new_hubs, g.max_new_duplicates, g.max_new_broken
        )
        opts = VectorCheckOptions(
            max_block_mb=cfg.sample.max_block_mb,
            duplicate_cosine=t.duplicate_cosine,
            hub_p_value=t.hub_p_value,
            hub_min_count=t.hub_min_count,
            hub_ratio=t.hub_ratio,
        )
        try:
            result = await _in_thread(
                ctx,
                lambda update: run_diff(
                    sa,
                    sb,
                    thresholds=limits,
                    vector_opts=opts,
                    max_block_mb=cfg.sample.max_block_mb,
                    progress=update,
                ),
            )
        except SmolvecError as e:
            raise _fail(e) from None
        return {
            "status": "done",
            "gate_failed": result.gate_failed,
            "gate": result.gate,
            "notes": result.notes,
            "summary_markdown": markdown(result),
        }

    return mcp


def main() -> None:  # pragma: no cover - exercised through `smolvec mcp`
    build_server().run("stdio")


__all__ = ["build_server", "main", "scrub"]
