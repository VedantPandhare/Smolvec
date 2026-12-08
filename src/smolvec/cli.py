"""Command-line interface."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeRemainingColumn

from smolvec import __version__
from smolvec.adapters import open_source
from smolvec.config import TEMPLATE, load_config
from smolvec.errors import ConfigError, PreflightStop, SmolvecError
from smolvec.preflight import (
    CONFIRM_SECONDS,
    ModeDecision,
    choose_mode,
    estimate_check_seconds,
    estimate_snapshot,
    human_bytes,
    human_seconds,
    machine_resources,
    pinecone_fit,
    pinecone_read_units,
)
from smolvec.preflight import check as preflight_check
from smolvec.shrink.run import estimate_shrink_seconds
from smolvec.snapshot import DEFAULT_ROOT, Snapshot, take_snapshot

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Checkup for RAG vector DBs.")
console = Console()
F = TypeVar("F", bound=Callable[..., Any])


def _handle_errors(fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except SmolvecError as e:
            console.print(f"[red]error:[/red] {e}")
            raise typer.Exit(e.exit_code) from None

    return wrapper  # type: ignore[return-value]


def _version(value: bool) -> None:
    if value:
        console.print(f"smolvec {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True),
) -> None:
    """SmolVec: shrink your vector index and find broken, duplicate and unreachable chunks."""


@app.command()
@_handle_errors
def init(force: bool = typer.Option(False, help="Overwrite an existing smolvec.toml.")) -> None:
    """Write a smolvec.toml template and keep .smolvec/ out of git."""
    config = Path("smolvec.toml")
    if config.exists() and not force:
        raise ConfigError("smolvec.toml already exists (use --force to overwrite)")
    config.write_text(TEMPLATE, encoding="utf-8")
    gitignore = Path(".gitignore")
    lines = gitignore.read_text(encoding="utf-8").splitlines() if gitignore.exists() else []
    if ".smolvec/" not in lines:
        with gitignore.open("a", encoding="utf-8") as f:
            if lines and lines[-1].strip():
                f.write("\n")
            f.write("# smolvec snapshots contain your data\n.smolvec/\n")
    console.print(
        "Wrote smolvec.toml. Edit the [source] section, then run: smolvec snapshot", markup=False
    )


@app.command()
@_handle_errors
def snapshot(
    config: Path = typer.Option(Path("smolvec.toml"), help="Config file."),
    source: str | None = typer.Option(None, help="files | chroma | qdrant | pgvector | pinecone"),
    collection: str | None = typer.Option(None),
    path: str | None = typer.Option(None, help="Local DB folder."),
    url: str | None = typer.Option(None, help="DB server URL."),
    mode: str | None = typer.Option(None, help="auto | full | within"),
    name: str | None = typer.Option(None, help="Snapshot name (default: collection + time)."),
    out: Path = typer.Option(DEFAULT_ROOT, help="Where snapshots are stored."),
    batch_size: int = typer.Option(1000, min=1),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask; hard stops still apply."),
) -> None:
    """Copy an index into a local snapshot (read-only)."""
    cfg = load_config(config if config.exists() else None)
    overrides = {"type": source, "collection": collection, "path": path, "url": url}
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

    console.print(
        f"Pre-flight: {info.count:,} chunks x {info.dim} dims, metric {info.metric} "
        f"({info.source_type}: {info.collection})"
    )
    console.print(f"  Mode:  {decision.mode} ({decision.reason}), p = {decision.sample_p:.2%}")
    for line in pf.lines():
        console.print(f"  {line}")
    for warning in pf.warnings:
        console.print(f"  [yellow]! {warning}[/yellow]")
    if pf.stop:
        raise PreflightStop(pf.stop)
    if pf.needs_confirm and not yes and not typer.confirm("Continue?", default=False):
        console.print("Cancelled.")
        raise typer.Exit(0)

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Reading", total=info.count)
        snap = take_snapshot(
            adapter,
            root=out,
            name=name,
            mode=decision.mode,
            sample_p=decision.sample_p,
            batch_size=pf.batch_size,
            progress=lambda n: progress.update(task, completed=n),
        )
    if hasattr(adapter, "close"):
        adapter.close()
    console.print(f"[green]Snapshot written:[/green] {snap.path} ({snap.meta.count:,} chunks)")
    if not snap.meta.complete:
        console.print(f"[yellow]! {snap.meta.note}[/yellow]")


def _open_snapshot(ref: str, root: Path) -> Snapshot:
    path = Path(ref)
    if not (path / "meta.json").exists():
        path = root / ref
    if not (path / "meta.json").exists():
        raise ConfigError(f"no snapshot {ref!r} (looked in . and {root})")
    return Snapshot.open(path)


_MAX_ROWS_SHOWN = 8


def _print_checkup(checkup) -> None:
    from rich.table import Table

    c = checkup.context
    console.print(
        f"\n[bold]Checkup: {checkup.snapshot}[/bold]  {c['usable_chunks']:,} usable chunks, "
        f"metric {c['metric']}, mode {c['mode']}, {c['queries']:,} queries ({c['query_source']})"
    )
    for result in checkup.results:
        problems = [f for f in result.findings if f.kind != "popular_chunk"]
        colour = "yellow" if problems else "green"
        console.print(f"\n[bold {colour}]{result.check}[/bold {colour}]  ", end="")
        console.print(
            ", ".join(
                f"{k}={v}" for k, v in result.summary.items() if not isinstance(v, (dict, list))
            ),
            markup=False,
        )
        if result.check == "shrink":
            _print_shrink_table(result)
        if result.check == "reachability" and "unreachable" in result.summary:
            sm = result.summary
            console.print(
                f"  unreachable {sm['unreachable']['count']} ({sm['unreachable']['rate']:.1%}), "
                f"crowded out {sm['crowded_out']['count']} ({sm['crowded_out']['rate']:.1%}) of "
                f"{sm['sampled']} sampled chunks; own-question hit@{sm['k']} "
                f"{sm['own_question_hit_rate']:.1%}",
                markup=False,
            )
        if result.findings:
            table = Table(show_header=True, header_style="bold")
            for col in ("kind", "chunks", "confidence", "evidence", "fix"):
                table.add_column(col, overflow="fold")
            for f in result.findings[:_MAX_ROWS_SHOWN]:
                ids = ", ".join(f.chunk_ids[:3]) + (" ..." if len(f.chunk_ids) > 3 else "")
                ev = "; ".join(f"{k}={v}" for k, v in f.evidence.items() if v not in (None, [], ""))
                table.add_row(f.kind, f"{len(f.chunk_ids)}: {ids}", f.confidence, ev, f.fix)
            console.print(table)
            if len(result.findings) > _MAX_ROWS_SHOWN:
                console.print(f"  ... and {len(result.findings) - _MAX_ROWS_SHOWN} more")
        for note in result.notes:
            console.print(f"  [dim]{escape(note)}[/dim]", markup=True, highlight=False)


def _progress_bar():
    return Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    )


def _updater(progress: Progress) -> Callable[[str, int, int], None]:
    tasks: dict[str, Any] = {}

    def update(stage: str, done: int, total: int) -> None:
        if stage not in tasks:
            tasks[stage] = progress.add_task(stage, total=total)
        progress.update(tasks[stage], completed=done)

    return update


def _confirm_time(seconds: float, yes: bool) -> None:
    if seconds > CONFIRM_SECONDS and not yes and not typer.confirm("Continue?", default=False):
        console.print("Cancelled.")
        raise typer.Exit(0)


def _shrink_options(cfg, queries: int | None, max_block_mb: int | None, target: float | None):
    from smolvec.shrink.run import ShrinkOptions

    return ShrinkOptions(
        queries=queries or cfg.sample.shrink_queries,
        target_overlap=target if target is not None else cfg.thresholds.target_overlap,
        overlap_tolerance=cfg.thresholds.overlap_tolerance,
        max_block_mb=max_block_mb or cfg.sample.max_block_mb,
    )


def _write_fixes(checkup, outcome, cfg, out: Path) -> list[dict]:
    """fixes/: id lists and compression configs, replacing an earlier run's files."""
    from smolvec.fixes.writers import clear_fixes, write_fixes

    clear_fixes(out)
    configs = _write_shrink_configs(outcome, cfg, out) if outcome is not None else []
    entries = write_fixes(out, checkup.results, configs)
    lists = [e for e in entries if e["count"]]
    if lists:
        console.print("Fix lists (review, then apply yourself; smolvec never changes your DB):")
        for e in lists:
            console.print(f"  {out / e['path']}  ({e['count']} ids)", markup=False, highlight=False)
    return entries


def _write_shrink_configs(outcome, cfg, out: Path) -> list[Path]:
    import dataclasses

    from smolvec.shrink.configs import write_configs

    target = outcome.target
    if cfg.source.type == target.source_type:
        target = dataclasses.replace(
            target,
            collection=cfg.source.collection or target.collection,
            vector_name=cfg.source.vector_name or "",
            vector_field=cfg.source.vector_field or target.vector_field,
        )
    paths = write_configs(out / "fixes", outcome.recommendation.row, target)
    console.print("Config files (review before applying; smolvec never changes your DB):")
    for path in paths:
        console.print(f"  {path}", markup=False, highlight=False)
    return paths


def _print_shrink_table(result) -> None:
    from rich.table import Table

    table = Table(show_header=True, header_style="bold", title="Pareto set (cheapest first)")
    for col in ("setting", "oversample", "overlap@10", "strict", "memory", "size"):
        table.add_column(col)
    keep = set(result.summary["pareto"])
    for r in sorted(result.summary["grid"], key=lambda r: r["memory_bytes"]):
        label = f"{r['dims']}d {r['precision']}"
        if f"{label} x{r['oversample']}" not in keep:
            continue
        table.add_row(
            label,
            str(r["oversample"]),
            f"{r['overlap_at_10']:.3f}",
            f"{r['overlap_at_10_strict']:.3f}",
            human_bytes(r["memory_bytes"]),
            f"{r['relative_size']:.1%}",
        )
    console.print(table)
    rec = result.summary["recommended"]
    verdict = "meets" if rec["met_target"] else "no setting meets"
    console.print(
        f"Recommended: {rec['dims']}d {rec['precision']}, oversample {rec['oversample']} "
        f"(overlap@10 {rec['overlap_at_10']:.3f}, {verdict} the "
        f"{result.summary['target_overlap']:.0%} target)",
        markup=False,
    )


def _report_dir(out: Path | None, snapshot_name: str) -> Path:
    return out if out is not None else Path(".smolvec") / "reports" / snapshot_name


def _open_in_browser(path: Path) -> None:
    import webbrowser

    webbrowser.open(path.resolve().as_uri())


def _preview_texts(checkup, snap: Snapshot) -> dict[str, str | None]:
    """Stored text of the chunks a finding lists first (the report previews a few each)."""
    from smolvec.report.build import PREVIEW_CHUNKS

    wanted = {
        cid
        for r in checkup.results
        for f in r.findings
        for cid in f.chunk_ids[: 2 * PREVIEW_CHUNKS]
    }
    texts = snap.texts() if wanted else None
    if not texts:
        return {}
    return {cid: texts[i] for i, cid in enumerate(snap.ids) if cid in wanted}


def _write_report(
    checkup,
    snap: Snapshot,
    out: Path,
    fixes: list[dict],
    *,
    no_text: bool,
    json_out: Path | None,
    open_report: bool,
) -> Path:
    """report.json + report.html in `out`; returns the HTML path."""
    from smolvec.report.build import build_report

    texts = None if no_text else _preview_texts(checkup, snap)
    report = build_report(checkup, snap.meta, texts=texts, fixes=fixes)
    return _save_report(report, out, json_out=json_out, open_report=open_report)


def _save_report(report: dict, out: Path, *, json_out: Path | None, open_report: bool) -> Path:
    import json

    from smolvec.report.render import render_html

    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "report.json").write_text(body, encoding="utf-8")
    html = out / "report.html"
    html.write_text(render_html(report), encoding="utf-8")
    if json_out is not None:
        json_out.write_text(body, encoding="utf-8")
    console.print(f"\nReport: {html}", markup=False, highlight=False)
    if report["contains_text"]:
        console.print(
            "  It contains chunk text. For a copy to share: smolvec report "
            f"{out / 'report.json'} --no-text --out <folder>",
            markup=False,
            highlight=False,
        )
    if open_report:
        _open_in_browser(html)
    return html


@app.command("check")
@_handle_errors
def check_command(
    snapshot_ref: str = typer.Argument(..., metavar="SNAPSHOT", help="Snapshot name or path."),
    config: Path = typer.Option(Path("smolvec.toml"), help="Config file (thresholds)."),
    root: Path = typer.Option(DEFAULT_ROOT, help="Where snapshots are stored."),
    queries: int | None = typer.Option(
        None, "--sample-queries", min=1, help="How many chunks to use as queries (default: auto)."
    ),
    full_dedup: bool = typer.Option(False, help="Compare every chunk for duplicates."),
    shrink: bool = typer.Option(True, help="Also run Shrink (compression advice)."),
    max_block_mb: int | None = typer.Option(None, min=1, help="Memory per search block."),
    out: Path | None = typer.Option(
        None, help="Report folder (default .smolvec/reports/<snapshot>)."
    ),
    json_out: Path | None = typer.Option(
        None, "--json", help="Also write a copy of report.json here."
    ),
    no_text: bool = typer.Option(
        False, "--no-text", help="Leave chunk text out of the report (ids only), for sharing."
    ),
    open_report: bool = typer.Option(False, "--open", help="Open report.html when done."),
    query_log: Path | None = typer.Option(
        None, "--queries", help="Your query log (JSONL: query, optional vector, retrieved_ids)."
    ),
    embedder: str | None = typer.Option(
        None, help="Model that built the index: st:<model> | gemini:<model> | none."
    ),
    questions: str | None = typer.Option(
        None, help="Question writer: auto | local:<model> | gemini:<model> | sentence."
    ),
    allow_remote: bool = typer.Option(
        False, "--allow-remote", help="Allow sending chunk text to a remote model API."
    ),
    trust_embedder: bool = typer.Option(
        False, "--trust-embedder", help="Skip the embedder verification gate."
    ),
    text_only: bool = typer.Option(
        False, "--text-only", help="Only the text-based checks (own-question test)."
    ),
    manifest: Path | None = typer.Option(
        None, help="Source manifest (smolvec manifest): find stale/orphan/missing chunks."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before long runs."),
) -> None:
    """Run the checks: broken vectors, duplicates, hubs, mixed models, reachability, Shrink."""

    import numpy as np

    from smolvec.checks.run import (
        VectorCheckOptions,
        auto_queries,
        run_vector_checks,
        search_passes,
    )
    from smolvec.checks.staleness import check_staleness
    from smolvec.checks.text import TextCheckOptions, run_reachability
    from smolvec.cli_text import plan_text_checks
    from smolvec.manifest import read_manifest
    from smolvec.querylog import hit_counts
    from smolvec.shrink.run import run_shrink

    cfg = load_config(config if config.exists() else None)
    snap = _open_snapshot(snapshot_ref, root)
    meta = snap.meta
    t = cfg.thresholds
    opts = VectorCheckOptions(
        queries=queries,
        max_block_mb=max_block_mb or cfg.sample.max_block_mb,
        full_dedup=full_dedup,
        duplicate_cosine=t.duplicate_cosine,
        hub_p_value=t.hub_p_value,
        hub_min_count=t.hub_min_count,
        hub_ratio=t.hub_ratio,
    )
    shrink_opts = _shrink_options(cfg, None, max_block_mb, None)
    n_q = auto_queries(meta.count, meta.dim, queries)
    seconds = estimate_check_seconds(meta.count, meta.dim, n_q, search_passes(meta.metric))
    if shrink:
        seconds += estimate_shrink_seconds(
            meta.count, meta.dim, shrink_opts.queries, meta.source_type, reuse=True
        )
    console.print(f"Pre-flight: {meta.count:,} chunks x {meta.dim} dims, {n_q:,} queries")
    setup = plan_text_checks(
        snap,
        cfg,
        embedder_kind=embedder,
        questions_kind=questions,
        allow_remote=allow_remote,
        trust_embedder=trust_embedder,
        queries_path=query_log,
        reachability_chunks=cfg.sample.reachability_chunks,
        yes=yes,
        confirm=lambda q: typer.confirm(q, default=False),
        say=lambda line: console.print(line, markup=False, highlight=False),
        cache_dir=Path(".smolvec") / "cache",
        notify=lambda line: console.print(f"  {line}", markup=False, highlight=False),
    )
    verification = setup.verification
    if text_only and (setup.embedder is None or not (verification and verification.usable)):
        why = verification.causes if verification else setup.notes
        console.print("Text-based checks can't run: " + "; ".join(why or ["no embedder"]))
        raise typer.Exit(2)
    seconds += setup.seconds
    console.print(f"  Estimated time: ~{human_seconds(seconds)}")
    _confirm_time(seconds, yes)
    opts.log_queries = setup.log_vectors

    with _progress_bar() as progress:
        update = _updater(progress)
        checkup = run_vector_checks(snap, opts, update)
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
            verification=verification,
            plan=setup.plan,
            factory=setup.factory,
            log_hits=log_hits,
            opts=TextCheckOptions(
                reachability_chunks=setup.chunks or cfg.sample.reachability_chunks,
                duplicate_cosine=t.duplicate_cosine,
                max_block_mb=opts.max_block_mb,
            ),
            cache_dir=Path(".smolvec") / "cache",
            progress=update,
        )
        reach.result.notes.extend(setup.notes + (setup.log.notes if setup.log else []))
        if text_only:
            checkup.results = []
        checkup.results.append(reach.result)
        stale = None
        if manifest is not None and not text_only:
            stale = check_staleness(
                snap.ids,
                snap.metadata(),
                read_manifest(manifest),
                source_field=cfg.source.source_id_field,
                hash_field=cfg.source.content_hash_field,
                mode=meta.mode,
                sample_p=meta.sample_p,
            )
            checkup.results.append(stale)
        outcome = None
        if shrink and not text_only:
            sq, targets = None, None
            if setup.log_vectors is not None and np.isfinite(setup.log_vectors).all(1).sum():
                sq, shrink_opts.query_source = setup.log_vectors, "log"
            elif reach.question_vectors is not None and reach.query_source:
                sq, targets = reach.question_vectors, reach.rows
                shrink_opts.query_source = reach.query_source
            outcome = run_shrink(
                snap, shrink_opts, checkup=checkup, progress=update, queries=sq, targets=targets
            )
            checkup.results.append(outcome.result)
    _print_checkup(checkup)
    report_dir = _report_dir(out, meta.name)
    fixes = _write_fixes(checkup, outcome, cfg, report_dir)
    _write_report(
        checkup,
        snap,
        report_dir,
        fixes,
        no_text=no_text,
        json_out=json_out,
        open_report=open_report,
    )


@app.command("shrink")
@_handle_errors
def shrink_command(
    snapshot_ref: str = typer.Argument(..., metavar="SNAPSHOT", help="Snapshot name or path."),
    config: Path = typer.Option(Path("smolvec.toml"), help="Config file."),
    root: Path = typer.Option(DEFAULT_ROOT, help="Where snapshots are stored."),
    target_overlap: float | None = typer.Option(
        None, min=0.01, max=1.0, help="Share of top-10 results to keep (default 0.95)."
    ),
    queries: int | None = typer.Option(
        None, "--sample-queries", min=1, help="How many chunks to use as queries (default 1,000)."
    ),
    max_block_mb: int | None = typer.Option(None, min=1, help="Memory per search block."),
    out: Path | None = typer.Option(
        None, help="Report folder (default .smolvec/reports/<snapshot>)."
    ),
    json_out: Path | None = typer.Option(
        None, "--json", help="Also write a copy of report.json here."
    ),
    open_report: bool = typer.Option(False, "--open", help="Open report.html when done."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before long runs."),
) -> None:
    """Shrink only: how far the index can be compressed and still keep its results."""
    from smolvec.checks.run import Checkup
    from smolvec.shrink.run import run_shrink

    cfg = load_config(config if config.exists() else None)
    snap = _open_snapshot(snapshot_ref, root)
    meta = snap.meta
    opts = _shrink_options(cfg, queries, max_block_mb, target_overlap)
    n_q = min(opts.queries, meta.count)
    seconds = estimate_shrink_seconds(meta.count, meta.dim, n_q, meta.source_type)
    console.print(
        f"Pre-flight: {meta.count:,} chunks x {meta.dim} dims, {n_q:,} queries, "
        f"~{human_seconds(seconds)}"
    )
    _confirm_time(seconds, yes)
    with _progress_bar() as progress:
        outcome = run_shrink(snap, opts, progress=_updater(progress))
    result = outcome.result
    console.print(f"\n[bold]Shrink: {meta.name}[/bold]  metric {meta.metric}, mode {meta.mode}")
    _print_shrink_table(result)
    for note in result.notes:
        console.print(f"  [dim]{escape(note)}[/dim]", markup=True, highlight=False)
    context = {
        "metric": meta.metric,
        "mode": meta.mode,
        "sample_p": meta.sample_p,
        "chunks": meta.count,
        "queries": n_q,
        "query_source": opts.query_source,
    }
    checkup = Checkup(meta.name, context, [result])
    report_dir = _report_dir(out, meta.name)
    fixes = _write_fixes(checkup, outcome, cfg, report_dir)
    _write_report(
        checkup, snap, report_dir, fixes, no_text=True, json_out=json_out, open_report=open_report
    )


@app.command("demo")
@_handle_errors
def demo_command(
    root: Path = typer.Option(DEFAULT_ROOT, help="Where snapshots are stored."),
    out: Path | None = typer.Option(None, help="Report folder (default .smolvec/reports/demo)."),
    open_report: bool = typer.Option(True, "--open/--no-open", help="Open report.html."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before downloading."),
) -> None:
    """Try smolvec on a ready-made index with planted problems (about 10 MB download)."""
    from smolvec import demo
    from smolvec.adapters.files import FilesAdapter

    console.print(f"Demo data: {demo.DESCRIPTION}.", markup=False, highlight=False)
    data = demo.data_dir()
    folder = demo.ready(data)
    if folder is None:
        free_disk, _ = machine_resources(data)
        need = 3 * demo.DEMO_SIZE  # zip + extracted files + snapshot
        console.print(
            f"  Download: {human_bytes(demo.DEMO_SIZE)} from GitHub ({demo.DEMO_URL}); "
            f"needs about {human_bytes(need)} of disk.",
            markup=False,
            highlight=False,
        )
        if free_disk < need:
            raise PreflightStop(
                f"not enough disk: {human_bytes(free_disk)} free, about {human_bytes(need)} needed"
            )
        if not yes and not typer.confirm("Download it?", default=True):
            console.print("Cancelled.")
            raise typer.Exit(0)
        with _progress_bar() as progress:
            task = progress.add_task("Downloading", total=demo.DEMO_SIZE)
            folder = demo.fetch(data, lambda done, total: progress.update(task, completed=done))
        console.print(f"  Verified and unpacked: {folder}", markup=False, highlight=False)
    if not (root / "demo" / "meta.json").exists():
        adapter = FilesAdapter(folder / "vectors.npy", demo.DEMO_METRIC, folder / "records.jsonl")
        take_snapshot(adapter, root=root, name="demo")
    args = [
        "check",
        "demo",
        "--root",
        str(root),
        "--config",
        str(folder / "smolvec.toml"),
        "--embedder",
        "none",
        "--manifest",
        str(folder / "manifest.json"),
        "--out",
        str(out or Path(".smolvec") / "reports" / "demo"),
        "--yes",
    ]
    if open_report:
        args.append("--open")
    code = typer.main.get_command(app).main(args, standalone_mode=False)
    if code:
        raise typer.Exit(code)
    console.print(
        "\nThe problems were planted on purpose; PLANTED.md lists them: "
        f"{folder / 'PLANTED.md'}\nNext: the own-question test needs the embedding model "
        f"(~130 MB download): smolvec check demo --config {folder / 'smolvec.toml'} "
        "--embedder st:BAAI/bge-small-en-v1.5 --questions sentence\n"
        "On your own index: smolvec init, edit smolvec.toml, smolvec snapshot, smolvec check.",
        markup=False,
        highlight=False,
    )


@app.command("report")
@_handle_errors
def report_command(
    report_json: Path = typer.Argument(..., help="A report.json written by smolvec check."),
    out: Path | None = typer.Option(
        None, help="Folder for the new report (default: next to report.json, replacing it)."
    ),
    no_text: bool = typer.Option(
        False, "--no-text", help="Remove chunk text (ids only), for sharing."
    ),
    open_report: bool = typer.Option(False, "--open", help="Open report.html when done."),
) -> None:
    """Re-render report.html from report.json, e.g. a copy without chunk text to share."""
    import json
    import shutil

    if not report_json.is_file():
        raise ConfigError(f"{report_json}: not found")
    try:
        report = json.loads(report_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"{report_json}: not valid JSON: {e}") from e
    version = str(report.get("schema_version", "")) if isinstance(report, dict) else ""
    if not version.startswith("1.") or "checks" not in report:
        raise ConfigError(f"{report_json}: not a smolvec report (schema 1.x)")
    if no_text:
        for c in report["checks"]:
            for f in c["findings"]:
                f["previews"] = {}
        report["contains_text"] = False
    target = out if out is not None else report_json.parent
    fixes = report_json.parent / "fixes"
    if out is not None and fixes.is_dir() and target.resolve() != report_json.parent.resolve():
        shutil.copytree(fixes, target / "fixes", dirs_exist_ok=True)
    _save_report(report, target, json_out=None, open_report=open_report)


@app.command("manifest")
@_handle_errors
def manifest_command(
    folder: Path = typer.Argument(..., help="Folder with your source documents."),
    out: Path = typer.Option(Path("manifest.json"), help="Where to write the manifest."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before large folders."),
) -> None:
    """Hash every source file: the manifest staleness checks compare against."""
    import json

    from smolvec.manifest import build_manifest, scan_folder

    if not folder.is_dir():
        raise ConfigError(f"not a folder: {folder}")
    n, size = scan_folder(folder)
    console.print(f"Pre-flight: {n:,} files, {human_bytes(size)} to read (nothing is uploaded)")
    if size > 5 * 2**30 and not yes and not typer.confirm("Continue?", default=False):
        console.print("Cancelled.")
        raise typer.Exit(0)
    manifest = build_manifest(folder)
    out.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    console.print(f"Wrote {out} ({len(manifest):,} sources)", markup=False)


@app.command("diff")
@_handle_errors
def diff_command(
    snapshot_a: str = typer.Argument(..., metavar="SNAPSHOT_A", help="Before."),
    snapshot_b: str = typer.Argument(..., metavar="SNAPSHOT_B", help="After."),
    config: Path = typer.Option(Path("smolvec.toml"), help="Config file ([gate] limits)."),
    root: Path = typer.Option(DEFAULT_ROOT, help="Where snapshots are stored."),
    gate: bool = typer.Option(False, "--gate", help="Exit 1 if a [gate] limit is crossed."),
    strict: bool = typer.Option(False, help="With --gate: unmeasured limits fail too."),
    max_hit_drop: float | None = typer.Option(None, min=0, max=1),
    min_overlap: float | None = typer.Option(None, min=0, max=1),
    max_new_hubs: int | None = typer.Option(None, min=0),
    max_new_duplicates: float | None = typer.Option(None, min=0, max=1),
    max_new_broken: int | None = typer.Option(None, min=0),
    queries: int | None = typer.Option(
        None, "--sample-queries", min=1, help="Queries for the checks (default: auto)."
    ),
    embedder: str | None = typer.Option(
        None, help="Also compare own-question hit rates with this embedder (st:/gemini:)."
    ),
    questions: str | None = typer.Option(None, help="Question writer (with --embedder)."),
    allow_remote: bool = typer.Option(False, "--allow-remote"),
    json_out: Path | None = typer.Option(None, "--json", help="Write results as JSON."),
    markdown_out: Path | None = typer.Option(
        None, "--markdown", help="Write a short markdown summary (for a PR comment)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before long runs."),
) -> None:
    """Compare two snapshots: what changed, how results moved, new hubs/duplicates."""
    import json

    from smolvec.checks.run import VectorCheckOptions, auto_queries, search_passes
    from smolvec.diff import DIFF_QUERIES, GateThresholds, markdown, run_diff

    cfg = load_config(config if config.exists() else None)
    a = _open_snapshot(snapshot_a, root)
    b = _open_snapshot(snapshot_b, root)
    g = cfg.gate
    pick = lambda flag, default: default if flag is None else flag  # noqa: E731
    limits = GateThresholds(
        pick(max_hit_drop, g.max_hit_drop),
        pick(min_overlap, g.min_overlap),
        pick(max_new_hubs, g.max_new_hubs),
        pick(max_new_duplicates, g.max_new_duplicates),
        pick(max_new_broken, g.max_new_broken),
    )
    t = cfg.thresholds
    opts = VectorCheckOptions(
        queries=queries,
        max_block_mb=cfg.sample.max_block_mb,
        duplicate_cosine=t.duplicate_cosine,
        hub_p_value=t.hub_p_value,
        hub_min_count=t.hub_min_count,
        hub_ratio=t.hub_ratio,
    )
    seconds = 0.0
    for s in (a, b):
        n_q = auto_queries(s.meta.count, s.meta.dim, queries)
        seconds += estimate_check_seconds(
            s.meta.count, s.meta.dim, n_q, search_passes(s.meta.metric)
        )
        seconds += estimate_check_seconds(s.meta.count, s.meta.dim, DIFF_QUERIES, 1)
    console.print(
        f"Pre-flight: {a.meta.name} ({a.meta.count:,} chunks) vs {b.meta.name} "
        f"({b.meta.count:,}), checks on both, ~{human_seconds(seconds)}"
    )
    hit_rates = _diff_hit_rates(a, b, cfg, embedder, questions, allow_remote, yes)
    _confirm_time(seconds, yes)
    with _progress_bar() as progress:
        result = run_diff(
            a,
            b,
            thresholds=limits,
            strict=strict,
            vector_opts=opts,
            hit_rates=hit_rates(_updater(progress)) if hit_rates else None,
            max_block_mb=cfg.sample.max_block_mb,
            progress=_updater(progress),
        )
    console.print(markdown(result), markup=False, highlight=False)
    if json_out:
        json_out.write_text(json.dumps(result.to_dict(), indent=2, default=str), "utf-8")
        console.print(f"Wrote {json_out}", markup=False)
    if markdown_out:
        markdown_out.write_text(markdown(result), "utf-8")
        console.print(f"Wrote {markdown_out}", markup=False)
    if gate and result.gate_failed:
        failed = [x["threshold"] for x in result.gate if x["status"] == "fail"]
        console.print(f"[red]Gate failed:[/red] {', '.join(failed)}")
        raise typer.Exit(1)


def _diff_hit_rates(a, b, cfg, embedder, questions, allow_remote, yes):
    """A callable giving (hit rate A, hit rate B) on the same matched chunks, or None."""
    if not embedder or embedder == "none":
        return None
    import numpy as np

    from smolvec.checks.reachability import reach_sample
    from smolvec.checks.text import TextCheckOptions, run_reachability
    from smolvec.cli_text import plan_text_checks
    from smolvec.diff import match_snapshots

    say = lambda line: console.print(line, markup=False, highlight=False)  # noqa: E731
    setups = [
        plan_text_checks(
            s,
            cfg,
            embedder_kind=embedder,
            questions_kind=questions,
            allow_remote=allow_remote,
            trust_embedder=False,
            queries_path=None,
            reachability_chunks=cfg.sample.reachability_chunks,
            yes=yes,
            confirm=lambda q: typer.confirm(q, default=False),
            say=say,
            cache_dir=Path(".smolvec") / "cache",
        )
        for s in (a, b)
    ]
    if not all(st.verification and st.verification.usable and st.plan for st in setups):
        say("  Own-question hit rate not compared (embedder unusable on one snapshot).")
        return None

    def run(update):
        m = match_snapshots(a.ids, b.ids, a.texts(), b.texts())
        valid = np.isfinite(np.asarray(a.vectors)[m.a_rows]).all(axis=1)
        ids = [a.ids[r] for r in m.a_rows]
        pick = reach_sample(
            ids, valid, [a.texts()[r] for r in m.a_rows], min(st.chunks for st in setups)
        )
        rates = []
        for snap, st, rows in ((a, setups[0], m.a_rows[pick]), (b, setups[1], m.b_rows[pick])):
            out = run_reachability(
                snap,
                None,
                embedder=st.embedder,
                verification=st.verification,
                plan=st.plan,
                factory=st.factory,
                opts=TextCheckOptions(max_block_mb=cfg.sample.max_block_mb),
                cache_dir=Path(".smolvec") / "cache",
                progress=update,
                rows=rows,
            )
            rates.append(out.result.summary.get("own_question_hit_rate") or 0.0)
        return rates[0], rates[1]

    return run
