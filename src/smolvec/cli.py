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
    ModeDecision,
    check,
    choose_mode,
    estimate_snapshot,
    machine_resources,
    pinecone_fit,
    pinecone_read_units,
)
from smolvec.snapshot import DEFAULT_ROOT, take_snapshot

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
    pf = check(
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
