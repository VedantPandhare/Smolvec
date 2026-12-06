"""Command-line interface."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import typer
from rich.console import Console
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
    human_seconds,
    machine_resources,
    pinecone_fit,
    pinecone_read_units,
)
from smolvec.preflight import check as preflight_check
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
            ", ".join(f"{k}={v}" for k, v in result.summary.items() if not isinstance(v, dict)),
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
            console.print(f"  [dim]{note}[/dim]", markup=True, highlight=False)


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
    max_block_mb: int | None = typer.Option(None, min=1, help="Memory per search block."),
    json_out: Path | None = typer.Option(None, "--json", help="Also write results as JSON."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before long runs."),
) -> None:
    """Run the vector checks: broken vectors, duplicates, hubs, mixed models."""
    import json

    from smolvec.checks.run import (
        VectorCheckOptions,
        auto_queries,
        run_vector_checks,
        search_passes,
    )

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
    n_q = auto_queries(meta.count, meta.dim, queries)
    seconds = estimate_check_seconds(meta.count, meta.dim, n_q, search_passes(meta.metric))
    console.print(
        f"Pre-flight: {meta.count:,} chunks x {meta.dim} dims, {n_q:,} queries, "
        f"~{human_seconds(seconds)}"
    )
    if seconds > CONFIRM_SECONDS and not yes and not typer.confirm("Continue?", default=False):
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
        tasks: dict[str, Any] = {}

        def update(stage: str, done: int, total: int) -> None:
            if stage not in tasks:
                tasks[stage] = progress.add_task(stage, total=total)
            progress.update(tasks[stage], completed=done)

        checkup = run_vector_checks(snap, opts, update)
    _print_checkup(checkup)
    if json_out:
        json_out.write_text(json.dumps(checkup.to_dict(), indent=2, default=str), "utf-8")
        console.print(f"\nWrote {json_out}")
