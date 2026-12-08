"""Pre-flight and setup for the text-based checks: embedder, question writer, query log.

Everything that downloads a model, sends text to a remote API or takes long is listed and
confirmed here before it happens (SPEC §5.6).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smolvec.embedders.base import Embedder
from smolvec.embedders.factory import build_embedder, resolve_kind
from smolvec.embedders.hub import download_size, is_cached
from smolvec.embedders.verify import Verification, verify_embedder
from smolvec.preflight import human_bytes, human_seconds
from smolvec.querylog import QueryLog, log_vectors, read_query_log
from smolvec.questions.local import budget_chunks, local_available, local_seconds
from smolvec.questions.resolve import (
    Factory,
    WriterPlan,
    default_factory,
    gemini_ready,
    plan_writers,
)
from smolvec.remote import FREE_TIER_WARNING, RemoteNotAllowed
from smolvec.snapshot import Snapshot

Confirm = Callable[[str], bool]
Say = Callable[[str], None]


@dataclass
class TextSetup:
    embedder: Embedder | None = None
    verification: Verification | None = None
    plan: WriterPlan | None = None
    factory: Factory | None = None
    log: QueryLog | None = None
    log_vectors: np.ndarray | None = None
    seconds: float = 0.0
    chunks: int = 0  # reachability sample size (smaller for a slow local writer)
    notes: list[str] = field(default_factory=list)


def _download_ok(repo: str, what: str, yes: bool, confirm: Confirm, say: Say) -> bool:
    if is_cached(repo):
        return True
    size = download_size(repo)
    shown = human_bytes(size) if size else "unknown size"
    say(f"  {what} {repo} is not downloaded yet ({shown}, from huggingface.co).")
    return yes or confirm("Download it?")


def _remote_ok(
    what: str, allow_remote: bool, yes: bool, confirm: Confirm, say: Say, by_prompt: bool = True
) -> None:
    """Remote use needs --allow-remote, or an interactive yes; the warning is shown first.
    `by_prompt=False` (MCP): only the user's own config or flag counts, never a prompt."""
    say("  [remote] " + FREE_TIER_WARNING.format(provider="Google (Gemini API)"))
    if allow_remote:
        return
    if not by_prompt:
        raise RemoteNotAllowed(
            f"The {what} sends chunk text to Google. Only the user can allow that: set "
            "[questions] allow_remote = true in smolvec.toml."
        )
    if yes or not confirm(f"Send text to Gemini for the {what}?"):
        raise RemoteNotAllowed(
            f"The {what} sends chunk text to Google: add --allow-remote (or answer yes)."
        )


def plan_text_checks(
    snap: Snapshot,
    cfg: Any,
    *,
    embedder_kind: str | None,
    questions_kind: str | None,
    allow_remote: bool,
    trust_embedder: bool,
    queries_path: Path | None,
    reachability_chunks: int,
    yes: bool,
    confirm: Confirm,
    say: Say,
    cache_dir: Path,
    notify: Say | None = None,
    remote_by_prompt: bool = True,
) -> TextSetup:
    """Decide and confirm what to load; load the embedder; run the verification gate."""
    meta = snap.meta
    ec, qc = cfg.embedder, cfg.questions
    allow_remote = allow_remote or qc.allow_remote
    setup = TextSetup()
    kind = resolve_kind(embedder_kind or ec.kind, meta.embedding_model)
    if kind == "none":
        if (embedder_kind or ec.kind) == "auto":
            setup.notes.append(
                "No embedder: the snapshot doesn't record its model. Set [embedder] kind (or "
                "--embedder st:<model>) for the own-question test."
            )
    elif kind.startswith("st:"):
        model = kind[3:]
        if not _download_ok(model, "Embedding model", yes, confirm, say):
            setup.notes.append(f"Download of {model} declined: text checks skipped.")
            kind = "none"
    else:
        _remote_ok("embedder", allow_remote, yes, confirm, say, remote_by_prompt)
        allow_remote = True

    if queries_path is not None:
        setup.log = read_query_log(queries_path, meta.dim)

    if kind != "none":
        setup.embedder = build_embedder(
            kind,
            preset=ec.preset,
            query_prefix=ec.query_prefix,
            document_prefix=ec.document_prefix,
            output_dimensionality=ec.output_dimensionality,
            trust_remote_code=ec.trust_remote_code,
            rpm=ec.requests_per_minute,
            cache_dir=cache_dir,
            notify=notify,
        )
        warning = setup.embedder.prefixes.warning if setup.embedder else None
        if warning:
            setup.notes.append(warning)
        setup.verification = verify_embedder(
            setup.embedder,  # type: ignore[arg-type]
            snap.ids,
            snap.vectors,
            snap.texts(),
            snap.metadata(),
            template=ec.document_template,
            threshold=cfg.thresholds.embedder_verify_cosine,
            trust=trust_embedder or not ec.verify,
        )
        v = setup.verification
        if v.status == "passed":
            say(
                f"  Embedder {kind}: verified (median cosine {v.median_cosine:.3f} on "
                f"{v.checked} chunks)"
            )
        else:
            say(f"  Embedder {kind}: {v.status}" + (f" - {v.causes[0]}" if v.causes else ""))

    usable = setup.embedder if setup.verification and setup.verification.usable else None
    if setup.log is not None:
        setup.log_vectors = log_vectors(setup.log, meta.dim, usable)

    if usable is not None and snap.texts():
        n = min(reachability_chunks, meta.count)
        local_model = local_model_for(qc, questions_kind)
        n_local = budget_chunks(local_model, n, qc.local_budget_minutes, qc.local_min_chunks)
        local_minutes = local_seconds(local_model, n_local) / 60
        plan = plan_writers(
            questions_kind or qc.kind,
            allow_remote=allow_remote,
            local_installed=local_available(),
            gemini_ready=gemini_ready(),
            local_minutes=local_minutes,
            max_local_minutes=qc.max_local_minutes,
        )
        chain = []
        for spec in plan.chain:
            backend, _, model = spec.partition(":")
            if backend == "local" and not _download_ok(model, "Question model", yes, confirm, say):
                plan.notes.append(f"Download of {model} declined; using the next writer.")
                continue
            if backend == "gemini":
                _remote_ok("question writer", allow_remote, yes, confirm, say, remote_by_prompt)
            chain.append(spec)
        plan.chain = chain
        first = chain[0] if chain else "sentence"
        if first.startswith("local:"):
            n_first = budget_chunks(first[6:], n, qc.local_budget_minutes, qc.local_min_chunks)
            if n_first < n:
                plan.notes.append(
                    f"Local question writer: {n_first} of {n} chunks sampled to fit the "
                    f"{qc.local_budget_minutes:g}-minute budget ([questions] "
                    "local_budget_minutes); the rates have wider intervals."
                )
                n = n_first
            setup.seconds += local_seconds(first[6:], n)
        elif first.startswith("gemini:"):
            requests = -(-n // 10) * 1.2
            setup.seconds += requests * 60 / qc.requests_per_minute
        say(
            f"  Questions: {first} for {n:,} chunks"
            + (f", ~{human_seconds(setup.seconds)}" if setup.seconds else "")
        )
        setup.chunks = n
        setup.plan = plan
        setup.factory = default_factory(rpm=qc.requests_per_minute, notify=notify)
    return setup


def local_model_for(qc: Any, questions_kind: str | None) -> str:
    from smolvec.questions.local import DEFAULT_LOCAL_MODEL

    kind = questions_kind or qc.kind
    return (
        kind.split(":", 1)[1]
        if kind.startswith("local:") and ":" in kind
        else (DEFAULT_LOCAL_MODEL)
    )
