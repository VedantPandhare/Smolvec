"""Plan and run snapshot / check / shrink / diff without prompts or printing.

The CLI and the MCP server both go through here, so the pre-flight gate is the same for
both. A `plan_*` function decides what will happen and what it costs; a `run_*` function
does the work. Nothing here writes to a vector database.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from smolvec.adapters import open_source
from smolvec.config import Config
from smolvec.errors import ConfigError, PreflightStop
from smolvec.preflight import (
    ModeDecision,
    choose_mode,
    estimate_check_seconds,
    estimate_snapshot,
    human_seconds,
    machine_resources,
    pinecone_fit,
    pinecone_read_units,
)
from smolvec.preflight import check as preflight_check
from smolvec.shrink.run import estimate_shrink_seconds
from smolvec.snapshot import DEFAULT_ROOT, Snapshot, take_snapshot

Update = Callable[[str, int, int], None]  # stage, done, total
Confirm = Callable[[str], bool]
Say = Callable[[str], None]
REPORTS = Path(".smolvec") / "reports"


def report_dir(out: Path | None, snapshot_name: str) -> Path:
    return out if out is not None else REPORTS / snapshot_name


def open_snapshot(ref: str, root: Path = DEFAULT_ROOT) -> Snapshot:
    path = Path(ref)
    if not (path / "meta.json").exists():
        path = root / ref
    if not (path / "meta.json").exists():
        raise ConfigError(f"no snapshot {ref!r} (looked in . and {root})")
    return Snapshot.open(path)


def list_snapshots(root: Path = DEFAULT_ROOT) -> list[Snapshot]:
    if not root.is_dir():
        return []
    snaps = []
    for path in sorted(root.iterdir()):
        if (path / "meta.json").exists():
            try:
                snaps.append(Snapshot.open(path))
            except Exception:  # noqa: BLE001 - a broken folder must not hide the others
                continue
    return snaps


# ---------------------------------------------------------------- snapshot


@dataclass
class SnapshotPlan:
    adapter: Any
    info: Any
    decision: ModeDecision
    preflight: Any
    lines: list[str] = field(default_factory=list)


def plan_snapshot(
    cfg: Config,
    overrides: dict[str, Any],
    mode: str | None,
    out: Path,
    batch_size: int = 1000,
) -> SnapshotPlan:
    """Open the source (read-only), pick the size mode, estimate disk / RAM / time / reads.
    Raises PreflightStop on a hard stop."""
    overrides = {k: v for k, v in overrides.items() if v is not None}
    try:
        src = cfg.source.model_validate({**cfg.source.model_dump(), **overrides})
    except ValueError as e:
        raise ConfigError(str(e)) from e
    cap = cfg.pinecone.max_read_units
    adapter = open_source(src, max_read_units=cap)
    info = adapter.describe()
    decision = choose_mode(
        info.source_type, info.count, info.dim, mode or cfg.sample.mode, cfg.sample.chunks
    )
    if info.source_type == "pinecone" and pinecone_read_units(info.count, decision.sample_p) > cap:
        p_fit = pinecone_fit(info.count, cap)
        if p_fit is None:
            need = pinecone_read_units(info.count, 0.0)
            raise PreflightStop(
                f"listing the index alone needs ~{need:,} read units, over max_read_units = "
                f"{cap:,}. Raise [pinecone] max_read_units to continue."
            )
        decision = ModeDecision(
            "within", p_fit, decision.tier, f"sample lowered to fit max_read_units = {cap:,}"
        )
    estimate = estimate_snapshot(
        info.source_type, info.count, info.dim, decision.sample_p, batch_size
    )
    free_disk, available_ram = machine_resources(out)
    pf = preflight_check(
        estimate,
        free_disk=free_disk,
        available_ram=available_ram,
        batch_size=batch_size,
        dim=info.dim,
        max_read_units=cap if info.source_type == "pinecone" else None,
    )
    lines = [
        f"{info.count:,} chunks x {info.dim} dims, metric {info.metric} "
        f"({info.source_type}: {info.collection})",
        f"Mode: {decision.mode} ({decision.reason}), p = {decision.sample_p:.2%}",
        *pf.lines(),
        *(f"! {w}" for w in pf.warnings),
    ]
    if pf.stop:
        raise PreflightStop(pf.stop)
    return SnapshotPlan(adapter, info, decision, pf, lines)


def run_snapshot(
    plan: SnapshotPlan, *, out: Path, name: str | None, progress: Callable[[int], None] | None
) -> Snapshot:
    try:
        return take_snapshot(
            plan.adapter,
            root=out,
            name=name,
            mode=plan.decision.mode,
            sample_p=plan.decision.sample_p,
            batch_size=plan.preflight.batch_size,
            progress=progress,
        )
    finally:
        if hasattr(plan.adapter, "close"):
            plan.adapter.close()


# ---------------------------------------------------------------- check


@dataclass
class CheckRequest:
    queries: int | None = None
    full_dedup: bool = False
    shrink: bool = True
    max_block_mb: int | None = None
    embedder: str | None = None
    questions: str | None = None
    allow_remote: bool = False
    trust_embedder: bool = False
    text_only: bool = False
    manifest: Path | None = None
    query_log: Path | None = None
    no_text: bool = False


@dataclass
class CheckPlan:
    snap: Snapshot
    cfg: Config
    req: CheckRequest
    opts: Any
    shrink_opts: Any
    queries: int
    seconds: float
    setup: Any
    lines: list[str] = field(default_factory=list)


def shrink_options(
    cfg: Config, queries: int | None, max_block_mb: int | None, target: float | None
):
    from smolvec.shrink.run import ShrinkOptions

    return ShrinkOptions(
        queries=queries or cfg.sample.shrink_queries,
        target_overlap=target if target is not None else cfg.thresholds.target_overlap,
        overlap_tolerance=cfg.thresholds.overlap_tolerance,
        max_block_mb=max_block_mb or cfg.sample.max_block_mb,
    )


def plan_check(
    snap: Snapshot,
    cfg: Config,
    req: CheckRequest,
    *,
    yes: bool,
    confirm: Confirm,
    say: Say,
    notify: Say | None = None,
    remote_by_prompt: bool = True,
) -> CheckPlan:
    """Decide the queries, embedder and question writer; confirm downloads via `confirm`.
    With `remote_by_prompt=False` (MCP), remote models need `allow_remote` in the config."""
    from smolvec.checks.run import VectorCheckOptions, auto_queries, search_passes
    from smolvec.cli_text import plan_text_checks

    meta = snap.meta
    t = cfg.thresholds
    opts = VectorCheckOptions(
        queries=req.queries,
        max_block_mb=req.max_block_mb or cfg.sample.max_block_mb,
        full_dedup=req.full_dedup,
        duplicate_cosine=t.duplicate_cosine,
        hub_p_value=t.hub_p_value,
        hub_min_count=t.hub_min_count,
        hub_ratio=t.hub_ratio,
    )
    shrink_opts = shrink_options(cfg, None, req.max_block_mb, None)
    n_q = auto_queries(meta.count, meta.dim, req.queries)
    seconds = estimate_check_seconds(meta.count, meta.dim, n_q, search_passes(meta.metric))
    if req.shrink:
        seconds += estimate_shrink_seconds(
            meta.count, meta.dim, shrink_opts.queries, meta.source_type, reuse=True
        )
    lines = [f"{meta.count:,} chunks x {meta.dim} dims, {n_q:,} queries"]

    def say_and_keep(line: str) -> None:
        lines.append(line.strip())
        say(line)

    setup = plan_text_checks(
        snap,
        cfg,
        embedder_kind=req.embedder,
        questions_kind=req.questions,
        allow_remote=req.allow_remote,
        trust_embedder=req.trust_embedder,
        queries_path=req.query_log,
        reachability_chunks=cfg.sample.reachability_chunks,
        yes=yes,
        confirm=confirm,
        say=say_and_keep,
        cache_dir=Path(".smolvec") / "cache",
        notify=notify,
        remote_by_prompt=remote_by_prompt,
    )
    verification = setup.verification
    if req.text_only and (setup.embedder is None or not (verification and verification.usable)):
        why = verification.causes if verification else setup.notes
        raise ConfigError("Text-based checks can't run: " + "; ".join(why or ["no embedder"]))
    seconds += setup.seconds
    lines.append(f"Estimated time: ~{human_seconds(seconds)}")
    opts.log_queries = setup.log_vectors
    return CheckPlan(snap, cfg, req, opts, shrink_opts, n_q, seconds, setup, lines)


@dataclass
class CheckRun:
    checkup: Any
    outcome: Any = None  # ShrinkOutcome, if Shrink ran


def run_check(plan: CheckPlan, progress: Update | None = None) -> CheckRun:
    import numpy as np

    from smolvec.checks.run import run_vector_checks
    from smolvec.checks.staleness import check_staleness
    from smolvec.checks.text import TextCheckOptions, run_reachability
    from smolvec.manifest import read_manifest
    from smolvec.querylog import hit_counts
    from smolvec.shrink.run import run_shrink

    snap, cfg, req, setup, opts = plan.snap, plan.cfg, plan.req, plan.setup, plan.opts
    meta = snap.meta
    t = cfg.thresholds
    checkup = run_vector_checks(snap, opts, progress)
    log_hits = None
    if setup.log is not None:
        log_hits = hit_counts(
            setup.log,
            snap.ids,
            snap.vectors,
            checkup.search["valid"],
            meta.metric,
            setup.log_vectors,
            max_block_mb=opts.max_block_mb,
        )
    reach = run_reachability(
        snap,
        checkup,
        embedder=setup.embedder,
        verification=setup.verification,
        plan=setup.plan,
        factory=setup.factory,
        log_hits=log_hits,
        opts=TextCheckOptions(
            reachability_chunks=setup.chunks or cfg.sample.reachability_chunks,
            duplicate_cosine=t.duplicate_cosine,
            max_block_mb=opts.max_block_mb,
        ),
        cache_dir=Path(".smolvec") / "cache",
        progress=progress,
    )
    reach.result.notes.extend(setup.notes + (setup.log.notes if setup.log else []))
    if req.text_only:
        checkup.results = []
    checkup.results.append(reach.result)
    if req.manifest is not None and not req.text_only:
        checkup.results.append(
            check_staleness(
                snap.ids,
                snap.metadata(),
                read_manifest(req.manifest),
                source_field=cfg.source.source_id_field,
                hash_field=cfg.source.content_hash_field,
                mode=meta.mode,
                sample_p=meta.sample_p,
            )
        )
    outcome = None
    if req.shrink and not req.text_only:
        shrink_opts = plan.shrink_opts
        sq, targets = None, None
        if setup.log_vectors is not None and np.isfinite(setup.log_vectors).all(1).sum():
            sq, shrink_opts.query_source = setup.log_vectors, "log"
        elif reach.question_vectors is not None and reach.query_source:
            sq, targets = reach.question_vectors, reach.rows
            shrink_opts.query_source = reach.query_source
        outcome = run_shrink(
            snap, shrink_opts, checkup=checkup, progress=progress, queries=sq, targets=targets
        )
        checkup.results.append(outcome.result)
    return CheckRun(checkup, outcome)


# ---------------------------------------------------------------- shrink


def plan_shrink(
    snap: Snapshot,
    cfg: Config,
    queries: int | None,
    target: float | None,
    max_block_mb: int | None = None,
):
    opts = shrink_options(cfg, queries, max_block_mb, target)
    n_q = min(opts.queries, snap.meta.count)
    seconds = estimate_shrink_seconds(snap.meta.count, snap.meta.dim, n_q, snap.meta.source_type)
    return opts, n_q, seconds


def run_shrink_only(
    snap: Snapshot, opts: Any, n_q: int, progress: Update | None = None
) -> CheckRun:
    from smolvec.checks.run import Checkup
    from smolvec.shrink.run import run_shrink

    meta = snap.meta
    outcome = run_shrink(snap, opts, progress=progress)
    context = {
        "metric": meta.metric,
        "mode": meta.mode,
        "sample_p": meta.sample_p,
        "chunks": meta.count,
        "queries": n_q,
        "query_source": opts.query_source,
    }
    return CheckRun(Checkup(meta.name, context, [outcome.result]), outcome)


# ---------------------------------------------------------------- outputs


@dataclass
class Outputs:
    folder: Path
    html: Path
    report: dict[str, Any]
    fixes: list[dict[str, Any]]
    configs: list[Path]


def write_shrink_configs(outcome: Any, cfg: Config, out: Path) -> list[Path]:
    from smolvec.shrink.configs import write_configs

    target = outcome.target
    if cfg.source.type == target.source_type:
        target = dataclasses.replace(
            target,
            collection=cfg.source.collection or target.collection,
            vector_name=cfg.source.vector_name or "",
            vector_field=cfg.source.vector_field or target.vector_field,
        )
    return write_configs(out / "fixes", outcome.recommendation.row, target)


def preview_texts(checkup: Any, snap: Snapshot) -> dict[str, str | None]:
    """Stored text of the chunks a finding lists first (the report previews a few each)."""
    from smolvec.report.build import PREVIEW_CHUNKS

    first = 2 * PREVIEW_CHUNKS  # some chunks may have no text
    wanted = {cid for r in checkup.results for f in r.findings for cid in f.chunk_ids[:first]}
    texts = snap.texts() if wanted else None
    if not texts:
        return {}
    return {cid: texts[i] for i, cid in enumerate(snap.ids) if cid in wanted}


def save_report(report: dict[str, Any], out: Path, json_copy: Path | None = None) -> Path:
    from smolvec.report.render import render_html

    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "report.json").write_text(body, encoding="utf-8")
    html = out / "report.html"
    html.write_text(render_html(report), encoding="utf-8")
    if json_copy is not None:
        json_copy.write_text(body, encoding="utf-8")
    return html


def write_outputs(
    run: CheckRun,
    snap: Snapshot,
    cfg: Config,
    out: Path,
    *,
    no_text: bool,
    json_copy: Path | None = None,
) -> Outputs:
    """fixes/ (replacing an earlier run's files), report.json and report.html."""
    from smolvec.fixes.writers import clear_fixes, write_fixes
    from smolvec.report.build import build_report

    clear_fixes(out)
    configs = write_shrink_configs(run.outcome, cfg, out) if run.outcome is not None else []
    fixes = write_fixes(out, run.checkup.results, configs)
    texts = None if no_text else preview_texts(run.checkup, snap)
    report = build_report(run.checkup, snap.meta, texts=texts, fixes=fixes)
    html = save_report(report, out, json_copy)
    return Outputs(out, html, report, fixes, configs)


def summary_of(report: dict[str, Any]) -> dict[str, Any]:
    """The short version for an agent: what was checked, how, and what needs attention."""
    snap = report["snapshot"]
    return {
        "snapshot": snap["name"],
        "mode": snap["mode"],
        "sample_p": snap["sample_p"],
        "chunks": snap["count"],
        "queries": report["context"].get("queries"),
        "query_source": report["context"].get("query_source"),
        "checks": [
            {
                "check": c["check"],
                "status": c["status"],
                "headline": c["headline"],
                "labels": c["labels"],
                "findings": len(c["findings"]),
            }
            for c in report["checks"]
        ],
        "fixes": [{"path": f["path"], "count": f["count"]} for f in report["fixes"]],
        "contains_text": report["contains_text"],
    }
