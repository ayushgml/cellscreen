"""Unified Typer + Rich CLI for CellScreen.

Every command operates statelessly on a run directory (`manifest.json` + `results.jsonl`)
so Claude Code, Codex, and Antigravity can start, inspect, resume, and report on any run
without sharing session memory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from cellscreen import __version__
from cellscreen.bundled import (
    EXAMPLE_SPECS,
    install_agent_skills,
    resolve_example_path,
)
from cellscreen.constants import (
    CURRENT_MANIFEST_SCHEMA_VERSION,
    DATASET_REGISTRY,
    DEFAULT_CONCURRENCY,
    DEFAULT_HF_MODEL_ID,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REQUEST_TIMEOUT_S,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    DEFAULT_TEMPERATURE,
)
from cellscreen.fanner import AsyncScreenFanner
from cellscreen.preflight import run_preflight
from cellscreen.quantize import QuantizationSpec, QuantRecipe, quantize_cellgemma
from cellscreen.report import generate_report
from cellscreen.schemas import GenerationConfig, PerturbationSpec, RunManifest, ScreenResultRecord
from cellscreen.server import run_server
from cellscreen.store import RunStore

app = typer.Typer(
    name="cellscreen",
    help="Open-source, Mac-local, stateless cellular perturbation screening with DeepMind CellGemma E4B on Apple MLX.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "screen-run"


@app.command("version")
def version_cmd() -> None:
    """Print CellScreen version."""
    console.print(f"cellscreen {__version__}")


@app.command("list-decoders")
def list_decoders_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON for coding agents"),
) -> None:
    """List all 13 pretrained CellGemma Stage-2 ExpressionDecoders."""
    if as_json:
        typer.echo(json.dumps(DATASET_REGISTRY, indent=2))
        return

    table = Table(title="CellGemma E4B Pretrained ExpressionDecoders")
    table.add_column("Dataset", style="bold cyan")
    table.add_column("Modality", style="magenta")
    table.add_column("Benchmark", style="bold")
    table.add_column("Description")
    for key, info in DATASET_REGISTRY.items():
        table.add_row(key, info["modality"], info["label"], info["description"])
    console.print(table)


@app.command("quantize")
def quantize_cmd(
    hf_path: str = typer.Option(DEFAULT_HF_MODEL_ID, "--model", help="Source Hugging Face repo or local path"),
    output_dir: Path = typer.Option(
        Path("models/cellgemma-e4b-mlx-4bit-ple"),
        "--output",
        "-o",
        help="Destination directory for PLE-safe MLX checkpoint",
    ),
    bits: int = typer.Option(4, "--bits", help="Quantization bit-width for attention/MLP layers (4 or 8)"),
    group_size: int = typer.Option(64, "--group-size", help="Quantization group size"),
    recipe: QuantRecipe = typer.Option(
        "ple_bf16",
        "--recipe",
        help="Quantization recipe: ple_bf16 (recommended, keeps PLE/embeddings in bf16), ple_q8, or uniform",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite destination directory if it exists"),
) -> None:
    """Convert google/cellgemma-e4b to a PLE-safe quantized Apple MLX checkpoint."""
    spec = QuantizationSpec(
        hf_path=hf_path,
        output_dir=str(output_dir),
        bits=bits,
        group_size=group_size,
        recipe=recipe,
    )
    console.print(
        Panel.fit(
            f"[bold]Source:[/bold] {spec.hf_path}\n"
            f"[bold]Output:[/bold] {spec.output_dir}\n"
            f"[bold]Recipe:[/bold] {spec.recipe} ({spec.bits}-bit attn/MLP, group_size={spec.group_size})",
            title="CellScreen PLE-Safe MLX Quantization",
            border_style="cyan",
        )
    )
    out_path = quantize_cellgemma(spec, force=force)
    console.print(f"[green]Quantized MLX checkpoint saved to:[/green] {out_path}")


@app.command("serve")
def serve_cmd(
    model: str = typer.Option(
        DEFAULT_HF_MODEL_ID,
        "--model",
        "-m",
        help="Path to PLE-safe MLX checkpoint directory or HF model id",
    ),
    served_model_name: str | None = typer.Option(
        None,
        "--served-model-name",
        help="Optional model ID advertised on /v1/models (defaults to --model)",
    ),
    host: str = typer.Option(DEFAULT_SERVER_HOST, "--host"),
    port: int = typer.Option(DEFAULT_SERVER_PORT, "--port", "-p"),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Start deterministic mock backend for offline testing without weights",
    ),
) -> None:
    """Start the thin, stateless local Apple MLX inference server."""
    console.print(
        f"[bold cyan]CellScreen Server[/bold cyan] listening on http://{host}:{port} "
        f"([bold]{'mock' if mock else 'mlx'}[/bold] backend · model={served_model_name or model})"
    )
    run_server(model, served_model_name=served_model_name, host=host, port=port, mock=mock)


def _try_json_dict(resp: httpx.Response) -> dict | None:
    if resp.status_code != 200 or not resp.content:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def probe_server_health(
    server_url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 5.0,
) -> dict:
    """Inspect a CellScreen MLX/mock server or fall back to OpenAI-compatible /v1/models (vLLM)."""
    base = server_url.rstrip("/")
    own_client = client is None
    http = client if client is not None else httpx.Client(timeout=timeout)
    try:
        health_resp = http.get(f"{base}/health", timeout=timeout)
        health_json = _try_json_dict(health_resp)

        # Native CellScreen server exposes JSON /health (with "backend") and JSON /metrics.
        if health_json is not None and "backend" in health_json:
            metrics_resp = http.get(f"{base}/metrics", timeout=timeout)
            metrics_json = _try_json_dict(metrics_resp)
            return {"health": health_json, "metrics": metrics_json}

        # vLLM (empty 200 /health + Prometheus text /metrics) or any OpenAI-compatible server.
        models_resp = http.get(f"{base}/v1/models", timeout=timeout)
        models_resp.raise_for_status()
        models_data = models_resp.json()
        entries = models_data.get("data", []) if isinstance(models_data, dict) else []
        model_ids = [str(item["id"]) for item in entries if isinstance(item, dict) and "id" in item]
        owned_by = {
            str(item.get("owned_by", "")).lower() for item in entries if isinstance(item, dict)
        }
        backend = "vllm" if "vllm" in owned_by else "openai-compatible"
        return {
            "health": {
                "status": "ok",
                "backend": backend,
                "model": model_ids[0] if model_ids else "unknown",
                "models": model_ids,
            },
            "metrics": None,
        }
    finally:
        if own_client:
            http.close()


@app.command("health")
def health_cmd(
    server_url: str = typer.Option(
        f"http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}",
        "--server-url",
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Check health of a CellScreen MLX/mock server or an OpenAI-compatible server (e.g. vLLM)."""
    try:
        payload = probe_server_health(server_url)
    except Exception as exc:
        console.print(f"[red]Server unreachable at {server_url}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    health = payload["health"]
    metrics = payload.get("metrics")
    lines = [f"[green]Status:[/green] {health.get('status', 'ok')}"]
    if "metal_available" in health:
        lines.append(
            f"[bold]Backend:[/bold] {health['backend']} (Metal={health['metal_available']})"
        )
    else:
        lines.append(f"[bold]Backend:[/bold] {health.get('backend', 'unknown')}")
    lines.append(f"[bold]Model:[/bold] {health.get('model', 'unknown')}")
    if isinstance(metrics, dict):
        lines.append(
            f"[bold]Requests:[/bold] {metrics['requests_ok']}/{metrics['requests_total']} ok "
            f"(avg {metrics['avg_generation_tps']} tok/s, peak {metrics['peak_memory_gb']} GB)"
        )
    console.print(Panel.fit("\n".join(lines), title=f"CellScreen Server · {server_url}"))


@app.command("init")
def init_cmd(
    run_dir: Path = typer.Argument(..., help="Target directory for the stateless run"),
    spec_file: Path | None = typer.Option(
        None,
        "--from",
        "-f",
        exists=True,
        readable=True,
        help="JSON file defining perturbations (full RunManifest or list of PerturbationSpec)",
    ),
    example: str | None = typer.Option(
        None,
        "--example",
        "-e",
        help="Use a bundled example screen ('tahoe' or 'k562') instead of --from",
    ),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Override decoder dataset"),
    cell_idx: int | None = typer.Option(None, "--cell-idx", help="Override control cell index"),
    server_url: str | None = typer.Option(None, "--server-url", help="Override local MLX server URL"),
    temperature: float | None = typer.Option(None, "--temperature"),
    max_tokens: int | None = typer.Option(None, "--max-tokens"),
    controls_file: Path | None = typer.Option(
        None,
        "--controls-file",
        exists=True,
        readable=True,
        help="Optional custom controls file (.json/.csv/.tsv/.parquet/.h5ad) imported into <run_dir>/controls_pack.json",
    ),
    allow_unvalidated_reference: bool = typer.Option(
        False,
        "--allow-unvalidated-reference",
        help="Explicitly opt into exploratory runs with reference_unavailable custom controls",
    ),
    overwrite: bool = typer.Option(False, "--overwrite"),
    reset_results: bool = typer.Option(
        False,
        "--reset-results",
        help="With --overwrite, clear existing results.jsonl and vectors/*.npz cleanly under lock",
    ),
    archive_existing: bool = typer.Option(
        False,
        "--archive-existing",
        help="With --overwrite, move existing run artifacts into _archive/<timestamp>/",
    ),
) -> None:
    """Initialize a self-contained stateless CellScreen run directory (manifest.json + results.jsonl)."""
    if (spec_file is None) == (example is None):
        raise typer.BadParameter("Specify exactly one of --from <file.json> or --example <name>.")
    if example is not None:
        try:
            spec_file = resolve_example_path(example)
        except KeyError as exc:
            raise typer.BadParameter(str(exc)) from exc
    assert spec_file is not None
    raw = json.loads(spec_file.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        if not dataset:
            raise typer.BadParameter("--dataset is required when --from contains a bare perturbation list")
        manifest = RunManifest(
            schema_version=CURRENT_MANIFEST_SCHEMA_VERSION,
            run_id=_slugify(run_dir.name),
            title=f"CellScreen · {run_dir.name}",
            dataset=dataset.lower(),
            cell_idx=cell_idx if cell_idx is not None else 0,
            server_url=server_url or f"http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}",
            generation=GenerationConfig(
                temperature=temperature if temperature is not None else DEFAULT_TEMPERATURE,
                max_new_tokens=max_tokens if max_tokens is not None else DEFAULT_MAX_NEW_TOKENS,
            ),
            perturbations=[PerturbationSpec.model_validate(item) for item in raw],
        )
    else:
        if "schema_version" not in raw or not raw["schema_version"]:
            raw["schema_version"] = CURRENT_MANIFEST_SCHEMA_VERSION
        if dataset is not None:
            raw["dataset"] = dataset.lower()
        if cell_idx is not None:
            raw["cell_idx"] = cell_idx
        if server_url is not None:
            raw["server_url"] = server_url
        if "run_id" not in raw or not raw["run_id"]:
            raw["run_id"] = _slugify(run_dir.name)
        gen = dict(raw.get("generation") or {})
        if temperature is not None:
            gen["temperature"] = temperature
        if max_tokens is not None:
            gen["max_new_tokens"] = max_tokens
        if gen:
            raw["generation"] = gen
        manifest = RunManifest.model_validate(raw)

    if manifest.dataset not in DATASET_REGISTRY:
        valid = ", ".join(sorted(DATASET_REGISTRY))
        raise typer.BadParameter(f"Unknown dataset '{manifest.dataset}'. Choose from: {valid}")

    store = RunStore(run_dir)
    if controls_file is not None:
        import tempfile

        from cellscreen.controls import (
            import_controls_file,
            is_controls_pack_file,
            load_controls_pack,
        )
        from cellscreen.store import compute_file_sha256, compute_gene_order_sha256

        if is_controls_pack_file(controls_file):
            # Preserve an already-imported controls_pack.json byte-for-byte under lock!
            verified_cells = load_controls_pack(controls_file, expected_dataset=manifest.dataset)
            first_cell = next(iter(verified_cells.values()))
            pack_sha = compute_file_sha256(controls_file)
            genes_sha = compute_gene_order_sha256(first_cell.genes)
            manifest = manifest.model_copy(
                update={
                    "controls_pack_file": "controls_pack.json",
                    "control_pack_sha256": pack_sha,
                    "expected_genes_sha256": genes_sha,
                    "control_qualification_status": first_cell.qualification_status,
                    "allow_unvalidated_reference": allow_unvalidated_reference,
                }
            )
            manifest = RunManifest.model_validate(manifest.model_dump())
            store.init(
                manifest,
                overwrite=overwrite,
                reset_results=reset_results,
                archive_existing=archive_existing,
                staged_controls_pack=controls_file,
            )
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                staged_pack = Path(tmp_dir) / "controls_pack.json"
                pack_info = import_controls_file(
                    controls_file,
                    dataset=manifest.dataset,
                    output_pack_path=staged_pack,
                    load_hf_mean_deltas=True,
                    asset_repo_id=manifest.effective_asset_repo_id(),
                    asset_revision=manifest.asset_revision,
                )
                manifest = manifest.model_copy(
                    update={
                        "controls_pack_file": "controls_pack.json",
                        "control_pack_sha256": pack_info["pack_sha256"],
                        "expected_genes_sha256": pack_info["gene_order_sha256"],
                        "control_qualification_status": pack_info["qualification_status"],
                        "allow_unvalidated_reference": allow_unvalidated_reference,
                    }
                )
                manifest = RunManifest.model_validate(manifest.model_dump())
                store.init(
                    manifest,
                    overwrite=overwrite,
                    reset_results=reset_results,
                    archive_existing=archive_existing,
                    staged_controls_pack=staged_pack,
                )
    else:
        store.init(
            manifest,
            overwrite=overwrite,
            reset_results=reset_results,
            archive_existing=archive_existing,
        )
    console.print(
        f"[green]Initialized run[/green] [bold]{manifest.run_id}[/bold] at {store.run_dir} "
        f"({len(manifest.perturbations)} perturbations, dataset={manifest.dataset})."
    )


@app.command("preflight")
def preflight_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing manifest.json"),
    server_url: str | None = typer.Option(None, "--server-url", help="Override server URL"),
    max_model_len: int | None = typer.Option(
        None,
        "--max-model-len",
        help="Explicit context length limit (e.g. 12992 for 24 GB L4 vLLM)",
    ),
    tokenizer: str | None = typer.Option(
        None,
        "--tokenizer",
        help="Local checkpoint dir, tokenizer.json path, or HF repo id (weights are never loaded)",
    ),
    probe_server: bool = typer.Option(
        True,
        "--probe-server/--no-probe-server",
        help="Send a 1-token /v1/completions wire-compatibility probe",
    ),
    no_top_k: bool = typer.Option(
        False,
        "--no-top-k",
        help="Omit top_k in wire probe (for strict OpenAI proxies)",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON for coding agents"),
) -> None:
    """Run tokenizer-only context-limit (4,800/4,801), wire-field, and PLE RAM preflight checks."""
    report = run_preflight(
        run_dir,
        server_url=server_url,
        max_model_len=max_model_len,
        tokenizer_ref=tokenizer,
        probe_server=probe_server,
        send_top_k=False if no_top_k else None,
    )
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        status_str = "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]"
        max_prompt = max((i.prompt_tokens for i in report.items), default=0)
        lines = [
            f"[bold]Preflight:[/bold] {status_str} (run={report.run_id}, dataset={report.dataset})",
            f"[bold]Backend:[/bold] {report.backend} · wire_probe={report.wire_probe_status}",
            f"[bold]Context:[/bold] max_model_len={report.max_model_len} ({report.max_model_len_source}) · max_prompt_tokens={max_prompt}",
            f"[bold]Tokenizer:[/bold] {report.tokenizer_source}",
            f"[bold]Local RAM / PLE:[/bold] {report.local_ram_gb} GB → {report.recommended_ple_recipe}",
        ]
        for w in report.warnings:
            lines.append(f"[yellow]Warning:[/yellow] {w}")
        for e in report.errors:
            lines.append(f"[red]Error:[/red] {e}")
        console.print(Panel.fit("\n".join(lines), title="CellScreen Preflight"))
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing manifest.json"),
    server_url: str | None = typer.Option(None, "--server-url", help="Override MLX server URL"),
    concurrency: int = typer.Option(DEFAULT_CONCURRENCY, "--concurrency", "-c", min=1),
    retry_errors: bool = typer.Option(False, "--retry-errors", help="Retry previously failed items"),
    allow_mixed_provenance: bool = typer.Option(
        False,
        "--allow-mixed-provenance",
        help="Reuse valid prior completions even if execution_fingerprint changed",
    ),
    no_top_k: bool = typer.Option(
        False,
        "--no-top-k",
        help="Omit top_k from /v1/completions payloads for strict OpenAI proxies",
    ),
    limit: int | None = typer.Option(None, "--limit", help="Process at most N pending perturbations"),
    timeout: float = typer.Option(
        DEFAULT_REQUEST_TIMEOUT_S, "--timeout", help="Per-request HTTP timeout in seconds"
    ),
    no_report: bool = typer.Option(False, "--no-report", help="Skip regenerating report.html after run"),
) -> None:
    """Statelessly run or resume pending perturbations in a run directory and update report.html."""
    import asyncio

    store = RunStore(run_dir)
    manifest = store.load_manifest()
    total_est = len(manifest.perturbations)
    if limit is not None:
        total_est = min(total_est, limit)

    fanner = AsyncScreenFanner(
        store,
        server_url=server_url,
        concurrency=concurrency,
        timeout_s=timeout,
        send_top_k=False if no_top_k else None,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Screening {manifest.run_id}", total=max(1, total_est))

        def _on_progress(rec: ScreenResultRecord, done: int, total: int) -> None:
            tag = "[green]OK[/green]" if rec.status == "ok" else "[red]ERR[/red]"
            progress.update(
                task_id,
                total=total,
                completed=done,
                description=f"{tag} {rec.label[:34]} (+{rec.n_up}/−{rec.n_down})",
            )

        summary = asyncio.run(
            fanner.run(
                retry_errors=retry_errors,
                limit=limit,
                allow_mixed_provenance=allow_mixed_provenance,
                on_progress=_on_progress,
            )
        )

    console.print(
        f"[bold]Run '{summary.run_id}':[/bold] {summary.completed}/{summary.total} completed, "
        f"{summary.failed} failed, {summary.pending} pending."
    )
    if not no_report:
        selected_fps = getattr(fanner, "_last_expected_fingerprints", None)
        selected_ctrls = getattr(fanner, "_last_expected_control_digests", None)
        report_path = generate_report(
            run_dir,
            expected_fingerprints=selected_fps if manifest.schema_version != "1.0" else None,
            expected_control_digests=selected_ctrls if manifest.schema_version != "1.0" else None,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        console.print(f"[cyan]Interactive HTML report:[/cyan] {report_path}")


@app.command("status")
def status_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory to inspect"),
    allow_mixed_provenance: bool = typer.Option(
        False,
        "--allow-mixed-provenance",
        help="Include valid prior completions from other execution fingerprints",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Statelessly inspect a run directory's exact progress from disk."""
    store = RunStore(run_dir)
    summary = store.status(allow_mixed_provenance=allow_mixed_provenance)
    if as_json:
        typer.echo(summary.model_dump_json(indent=2))
        return

    latest = store.load_latest_results(allow_mixed_provenance=allow_mixed_provenance)
    console.print(
        Panel.fit(
            f"[bold]Run ID:[/bold] {summary.run_id}\n"
            f"[bold]Dataset:[/bold] {summary.dataset}\n"
            f"[bold]Progress:[/bold] {summary.completed}/{summary.total} ok · "
            f"{summary.failed} failed · {summary.pending} pending\n"
            f"[bold]Report:[/bold] {'report.html present' if summary.report_exists else 'not generated'}",
            title=summary.title,
            border_style="green" if summary.is_complete else "cyan",
        )
    )

    if latest:
        table = Table(title="Latest Results")
        table.add_column("Label", style="bold")
        table.add_column("Status")
        table.add_column("+DEGs", justify="right", style="red")
        table.add_column("-DEGs", justify="right", style="blue")
        table.add_column("Max |LFC|", justify="right")
        table.add_column("Top Up")
        for rec in sorted(latest.values(), key=lambda r: r.max_abs_lfc, reverse=True):
            st = "[green]ok[/green]" if rec.status == "ok" else "[red]error[/red]"
            top_u = ", ".join(g.gene for g in rec.top_up[:3]) or "—"
            table.add_row(
                rec.label,
                st,
                str(rec.n_up),
                str(rec.n_down),
                f"{rec.max_abs_lfc:.3f}",
                top_u,
            )
        console.print(table)



evidence_app = typer.Typer(no_args_is_help=True, help="Import and compare measured RNA profiles.")
app.add_typer(evidence_app, name="evidence")


@evidence_app.command("import")
def evidence_import_cmd(
    reference: Path = typer.Argument(..., exists=True, readable=True),
    source: str = typer.Option(..., "--source", help="tahoe or sciplex"),
    release: str = typer.Option(..., "--release", help="Source release or accession"),
    cell_line: str | None = typer.Option(None, "--cell-line", help="Cell line for a Tahoe Parquet file"),
    compound: list[str] | None = typer.Option(None, "--compound", help="Limit Tahoe import to these compounds"),
    exposure_hours: float | None = typer.Option(None, "--exposure-hours", min=0, help="Documented Tahoe exposure"),
    mapping: Path | None = typer.Option(None, "--mapping", exists=True, readable=True),
    hgnc: Path | None = typer.Option(None, "--hgnc", exists=True, readable=True),
    output: Path = typer.Option(..., "--output", "-o"),
) -> None:
    """Validate and pin a local set of measured RNA contrasts."""
    from cellscreen.evidence import import_pack

    try:
        pack = import_pack(
            reference, output, source=source, release=release, cell_line=cell_line,
            compounds=compound, exposure_hours=exposure_hours, mapping=mapping, hgnc=hgnc,
        )
    except (OSError, KeyError, SyntaxError, TypeError, ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Imported {len(pack.profiles)} measured profiles to {output}")


@evidence_app.command("compare")
def evidence_compare_cmd(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    evidence: list[Path] = typer.Option(..., "--evidence", exists=True, readable=True),
    allow_mixed_provenance: bool = typer.Option(False, "--allow-mixed-provenance"),
    as_json: bool = typer.Option(False, "--json", help="Print the comparison including per-gene changes"),
) -> None:
    """Compare saved predictions with local measured RNA profiles."""
    from cellscreen.evidence import EVIDENCE_FILE, EvidencePack, compare_evidence

    try:
        packs = [EvidencePack.model_validate_json(path.read_bytes()) for path in evidence]
        payload = compare_evidence(
            RunStore(run_dir), packs, allow_mixed_provenance=allow_mixed_provenance,
        )
        generate_report(run_dir, allow_mixed_provenance=allow_mixed_provenance)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(payload, allow_nan=False))
    else:
        typer.echo(f"Measured evidence saved to {run_dir / EVIDENCE_FILE}")


@app.command("report")
def report_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing manifest.json + results.jsonl"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Custom output HTML path"),
    allow_mixed_provenance: bool = typer.Option(
        False,
        "--allow-mixed-provenance",
        help="Include valid prior completions from other execution fingerprints",
    ),
) -> None:
    """Regenerate the self-contained interactive HTML report for a run directory."""
    path = generate_report(
        run_dir,
        output_path=output,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    console.print(f"[green]Generated interactive report:[/green] {path}")


@app.command("handoff")
def handoff_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory to summarize for another coding agent"),
    write_file: bool = typer.Option(
        False,
        "--write",
        help="Also write HANDOFF.md inside the run directory",
    ),
) -> None:
    """Print (and optionally write) a stateless Markdown handoff brief for switching coding agents mid-task."""
    store = RunStore(run_dir)
    md = store.render_handoff_markdown()
    if write_file:
        target = store.run_dir / "HANDOFF.md"
        target.write_text(md, encoding="utf-8")
        console.print(f"[green]Wrote handoff brief:[/green] {target}")
    else:
        typer.echo(md)


@app.command("learn")
def learn_cmd(
    cancer: str | None = typer.Option(None, "--cancer", help="Cancer to study. Omit to list choices."),
    cell_line: str | None = typer.Option(None, "--cell-line", help="Focus on one example cell line."),
    drug: str | None = typer.Option(None, "--drug", help="Drug to study. Starts with trametinib."),
    gene: str | None = typer.Option(None, "--gene", help="DUSP6 (default), EGR1, or MKI67."),
) -> None:
    """Explore real cancer research measurements without a model or data download."""
    from cellscreen.learn import render_starter_study

    if cancer is None and any(value is not None for value in (cell_line, drug, gene)):
        raise typer.BadParameter("Choose a cancer with --cancer before refining the question.")
    try:
        report = render_starter_study(
            cancer, cell_line=cell_line, drug=drug or "Trametinib", gene=gene or "DUSP6"
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(report)


@app.command("examples")
def examples_cmd(
    show: str | None = typer.Option(
        None,
        "--show",
        help="Print the raw JSON of one bundled example (e.g. 'tahoe' or 'k562')",
    ),
) -> None:
    """List or print bundled example perturbation screens usable with `cellscreen init --example`."""
    if show is not None:
        try:
            path = resolve_example_path(show)
        except KeyError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(path.read_text(encoding="utf-8"), nl=False)
        return

    table = Table(title="Bundled CellScreen Examples")
    table.add_column("Name", style="bold cyan")
    table.add_column("File", style="dim")
    table.add_column("Description")
    for key, (filename, desc) in EXAMPLE_SPECS.items():
        table.add_row(key, filename, desc)
    console.print(table)
    console.print(
        "Initialize directly with: [bold]cellscreen init runs/demo --example tahoe[/bold]"
    )


@app.command("install-skills")
def install_skills_cmd(
    agent: list[str] | None = typer.Option(
        None,
        "--agent",
        help="Install only for specific agent(s): claude, codex, antigravity (repeatable)",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite existing installed skill directories"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be installed without writing"),
) -> None:
    """Install bundled CellScreen skills for Claude Code, Codex, and Antigravity."""
    results = install_agent_skills(agents=agent, force=force, dry_run=dry_run)
    for res in results:
        if res.action == "installed":
            console.print(f"[green]Installed[/green] {res.agent} skill -> {res.destination}")
        elif res.action == "would_install":
            console.print(f"[cyan]Would install[/cyan] {res.agent} skill -> {res.destination}")
        else:
            console.print(f"[yellow]Skipped[/yellow] {res.agent} ({res.destination}): {res.note}")


# ---------------------------------------------------------------------------
# Gate 3 CLI commands: controls import, match, eval, export-h5ad
# ---------------------------------------------------------------------------

controls_app = typer.Typer(
    help="Import and inspect portable same-assay custom control packs (WS-3).",
    no_args_is_help=True,
)
app.add_typer(controls_app, name="controls")


@controls_app.command("import")
def controls_import_cmd(
    source_file: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Input controls file (.json, .csv, .tsv, .parquet, or .h5ad)",
    ),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Target CellGemma decoder dataset"),
    output: Path = typer.Option(
        Path("controls_pack.json"),
        "--output",
        "-o",
        help="Destination portable controls_pack.json path",
    ),
    input_scale: str = typer.Option(
        "auto",
        "--input-scale",
        help="Input expression scale: 'auto', 'raw_counts' (applies Table M.4 pseudobulk+ln1p), or 'pretransformed'",
    ),
    mean_deltas_file: Path | None = typer.Option(
        None,
        "--mean-deltas",
        exists=True,
        readable=True,
        help="Optional explicit mean_delta_global.json (defaults to cached HF decoder asset if available)",
    ),
    hgnc_tsv: Path | None = typer.Option(
        None, "--hgnc-tsv", exists=True, readable=True, help="Optional HGNC TSV for alias normalization"
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON metadata"),
) -> None:
    """Validate and convert custom same-assay controls into a portable controls_pack.json."""
    from cellscreen.controls import import_controls_file
    from cellscreen.priors import HGNCResolver

    if input_scale not in ("auto", "raw_counts", "pretransformed"):
        raise typer.BadParameter("--input-scale must be 'auto', 'raw_counts', or 'pretransformed'.")
    md_map = json.loads(mean_deltas_file.read_text(encoding="utf-8")) if mean_deltas_file else None
    hgnc = HGNCResolver.from_tsv(hgnc_tsv) if hgnc_tsv is not None else None
    info = import_controls_file(
        source_file,
        dataset=dataset,
        output_pack_path=output,
        mean_deltas=md_map,
        load_hf_mean_deltas=(md_map is None),
        hgnc=hgnc,
        input_scale=input_scale,  # type: ignore[arg-type]
    )
    if as_json:
        typer.echo(json.dumps(info, indent=2))
    else:
        console.print(
            f"[green]Imported controls pack:[/green] {info['pack_path']} "
            f"(dataset={info['dataset']}, cells={info['n_cells']}, genes={info['n_genes']}, "
            f"status={info['qualification_status']}, mean_delta={info['mean_delta_source']}, sha256={info['pack_sha256'][:12]})"
        )


@app.command("combinations")
def combinations_cmd(
    measurements: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    source: str = typer.Option(..., "--source", help="emerald-bay or nci-almanac."),
    release: str = typer.Option(..., "--release", help="Pinned study revision."),
    drug_a: str = typer.Option(..., "--drug-a"),
    drug_b: str = typer.Option(..., "--drug-b"),
    cell_lines: list[str] | None = typer.Option(None, "--cell-line", help="Source cell line (repeatable)."),
    cell_metadata: Path | None = typer.Option(None, "--cell-metadata", exists=True, dir_okay=False),
    compound_names: Path | None = typer.Option(None, "--compound-names", exists=True, dir_okay=False),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the full JSON comparison."),
    html_output: Path | None = typer.Option(None, "--html", help="Write an offline HTML comparison."),
    csv_output: Path | None = typer.Option(None, "--csv", help="Write the measured comparisons as CSV."),
    as_json: bool = typer.Option(False, "--json", help="Print the full comparison to stdout."),
) -> None:
    """Compare a measured drug pair against both observed exact-dose single drugs."""
    from zipfile import BadZipFile

    from cellscreen.combinations import combinations_csv, combinations_html, compare_combinations
    from cellscreen.evidence import (
        same_evidence_destination,
        validate_evidence_destination,
        write_evidence_json,
        write_evidence_text,
    )

    if source not in ("emerald-bay", "nci-almanac"):
        raise typer.BadParameter("Combination source must be emerald-bay or nci-almanac.")
    inputs = (measurements, cell_metadata, compound_names)
    try:
        targets = [
            validate_evidence_destination(path, mode="combinations", inputs=inputs)
            if path is not None else None
            for path in (output, html_output, csv_output)
        ]
        files = [path for path in targets if path is not None]
        if any(same_evidence_destination(a, b) for idx, a in enumerate(files) for b in files[:idx]):
            raise ValueError("Use a distinct file for each combination output format.")
        result = compare_combinations(
            measurements, source=source, drugs=(drug_a, drug_b), release=release,  # type: ignore[arg-type]
            cell_lines=cell_lines, cell_metadata=cell_metadata, compound_names=compound_names,
        )
        json_path, html_path, csv_path = targets
        if json_path is not None:
            write_evidence_json(json_path, result)
        if html_path is not None:
            write_evidence_text(html_path, combinations_html(result), mode="combinations")
        if csv_path is not None:
            write_evidence_text(csv_path, combinations_csv(result), mode="combinations")
    except (BadZipFile, OSError, SyntaxError, TypeError, KeyError, ValueError, OverflowError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"{len(result['comparisons'])} observed pairs, "
            f"{result['complete_comparisons']} with both exact-dose single arms."
        )


@app.command("response")
def response_cmd(
    drug: list[str] = typer.Option(..., "--drug", help="Drug name to compare (repeatable)."),
    models: Path = typer.Option(..., "--models", exists=True, dir_okay=False, readable=True),
    depmap_release: str = typer.Option(..., "--depmap-release"),
    prism_matrix: Path | None = typer.Option(None, "--prism-matrix", exists=True, dir_okay=False),
    prism_treatments: Path | None = typer.Option(None, "--prism-treatments", exists=True, dir_okay=False),
    prism_release: str | None = typer.Option(None, "--prism-release"),
    gdsc_wells: Path | None = typer.Option(None, "--gdsc-wells", exists=True, dir_okay=False),
    gdsc_compounds: Path | None = typer.Option(None, "--gdsc-compounds", exists=True, dir_okay=False),
    gdsc_release: str | None = typer.Option(None, "--gdsc-release"),
    mutations: Path | None = typer.Option(None, "--mutations", exists=True, dir_okay=False),
    gene_effects: Path | None = typer.Option(None, "--gene-effects", exists=True, dir_okay=False),
    gene: list[str] | None = typer.Option(None, "--gene", help="DepMap gene symbol (repeatable)."),
    line: list[str] | None = typer.Option(None, "--cell-line", help="Cell line or stable ID (repeatable)."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write a complete JSON comparison."),
    html_path: Path | None = typer.Option(None, "--html", help="Write an offline HTML comparison."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write a CSV of observed dose points."),
    as_json: bool = typer.Option(False, "--json", help="Emit the complete comparison to stdout."),
) -> None:
    """Compare measured drug viability across cell lines with local DepMap context."""
    from cellscreen.evidence import (
        same_evidence_destination,
        validate_evidence_destination,
        write_evidence_json,
        write_evidence_text,
    )
    from cellscreen.response import (
        DepMapInput,
        GdscInput,
        PrismInput,
        compare_responses,
        response_csv,
        response_html,
    )

    prism = None
    if prism_matrix or prism_treatments or prism_release:
        if not prism_matrix or not prism_treatments or not prism_release:
            raise typer.BadParameter("PRISM requires --prism-matrix, --prism-treatments and --prism-release.")
        prism = PrismInput(prism_matrix, prism_treatments, prism_release)
    gdsc = None
    if gdsc_wells or gdsc_compounds or gdsc_release:
        if not gdsc_wells or not gdsc_compounds or not gdsc_release:
            raise typer.BadParameter("GDSC2 requires --gdsc-wells, --gdsc-compounds and --gdsc-release.")
        gdsc = GdscInput(gdsc_wells, gdsc_compounds, gdsc_release)
    inputs = (models, mutations, gene_effects, prism_matrix, prism_treatments, gdsc_wells, gdsc_compounds)
    try:
        destinations = [
            validate_evidence_destination(path, mode="response", inputs=inputs)
            if path is not None else None
            for path in (output, html_path, csv_path)
        ]
        files = [path for path in destinations if path is not None]
        if any(same_evidence_destination(a, b) for idx, a in enumerate(files) for b in files[:idx]):
            raise ValueError("Use a distinct file for each response output format.")
        report = compare_responses(
            drug, depmap=DepMapInput(models, depmap_release, mutations, gene_effects),
            prism=prism, gdsc=gdsc, cell_lines=line, genes=gene,
        )
        json_out, html_out, csv_out = destinations
        if json_out is not None:
            write_evidence_json(json_out, report)
        if html_out is not None:
            write_evidence_text(html_out, response_html(report), mode="response")
        if csv_out is not None:
            write_evidence_text(csv_out, response_csv(report), mode="response")
    except (OSError, TypeError, KeyError, ValueError, OverflowError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        n_points = sum(len(curve["points"]) for curve in report["curves"])
        typer.echo(f"{len(report['curves'])} measured curves with {n_points} observed dose points.")


lincs_app = typer.Typer(help="Prepare local SigCom LINCS chemical signatures.")
app.add_typer(lincs_app, name="lincs")


@lincs_app.command("import")
def lincs_import_cmd(
    metadata: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    profiles: Path = typer.Option(..., "--profiles", exists=True, file_okay=False, readable=True),
    landmarks: Path = typer.Option(..., "--landmarks", exists=True, dir_okay=False, readable=True),
    release: str = typer.Option(..., "--release", help="Pinned public LINCS collection or revision."),
    output: Path = typer.Option(..., "--output", "-o"),
) -> None:
    """Import local SigCom metadata and per-signature CD-coefficient TSV files."""
    from cellscreen.evidence import validate_evidence_destination, write_evidence_json
    from cellscreen.lincs import import_sigcom

    try:
        target = validate_evidence_destination(output, inputs=(metadata, landmarks))
        if target.is_relative_to(profiles.resolve()):
            raise ValueError("Keep the LINCS reference outside the input profiles directory.")
        reference = import_sigcom(metadata, profiles, landmarks, release=release)
        write_evidence_json(target, reference.model_dump())
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"Imported {len(reference.profiles)} LINCS signatures on "
        f"{len(reference.genes)} shared landmark genes to {output}"
    )


@app.command("match")
def match_cmd(
    run_dirs: list[Path] = typer.Argument(..., help="One or more CellScreen run directories"),
    signature: Path | None = typer.Option(
        None,
        "--signature",
        "-s",
        exists=True,
        readable=True,
        help="Directional signature JSON file with up_genes / down_genes",
    ),
    up: list[str] | None = typer.Option(None, "--up", help="Disease-up gene symbol (repeatable)"),
    down: list[str] | None = typer.Option(None, "--down", help="Disease-down gene symbol (repeatable)"),
    name: str = typer.Option("query_signature", "--name", help="Signature name when passing --up/--down"),
    lincs: Path | None = typer.Option(None, "--lincs", exists=True, dir_okay=False, readable=True),
    item_id: str | None = typer.Option(None, "--item-id", help="Saved treatment to query in LINCS."),
    same_cell_line: bool = typer.Option(False, "--same-cell-line", help="Keep same-line LINCS hits."),
    min_genes: int = typer.Option(50, "--min-genes", min=3, help="Minimum shared LINCS genes."),
    top: int = typer.Option(20, "--top", min=1, max=100, help="Maximum reported LINCS signatures."),
    allow_mixed_provenance: bool = typer.Option(False, "--allow-mixed-provenance"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional JSON output path"),
    as_json: bool = typer.Option(False, "--json", help="Emit full JSON to stdout"),
) -> None:
    """Rank directional reversals or compare a saved drug response with measured LINCS."""
    from cellscreen.match import DirectionalSignature, match_signature_across_runs

    if lincs is not None:
        from rich.text import Text

        from cellscreen.evidence import validate_evidence_destination, write_evidence_json
        from cellscreen.lincs import LincsReference, match_lincs_run

        if len(run_dirs) != 1 or not item_id or signature is not None or up or down:
            raise typer.BadParameter("LINCS matching requires one run and --item-id.")
        try:
            reference = LincsReference.model_validate_json(lincs.read_bytes())
            matches = match_lincs_run(
                RunStore(run_dirs[0]), reference, item_id, same_cell_line=same_cell_line,
                min_genes=min_genes, limit=top, allow_mixed_provenance=allow_mixed_provenance,
            )
            if output is not None:
                target = validate_evidence_destination(output, mode="lincs", inputs=(lincs,))
                write_evidence_json(target, matches)
        except (OSError, TypeError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if as_json:
            typer.echo(json.dumps(matches, ensure_ascii=False, allow_nan=False, indent=2))
            return
        table = Table(title=f"LINCS response similarity · {matches['shared_measured_genes']} landmark genes")
        for heading in ("Compound", "Cell line", "Dose (µM)", "Hours", "Spearman", "Contributing genes"):
            table.add_column(heading)
        for hit in matches["hits"]:
            genes = ", ".join(gene["symbol"] for gene in hit["genes"][:5])
            table.add_row(Text(hit["compound"]), Text(hit["cell_line"]), f"{hit['dose_um']:g}",
                          f"{hit['exposure_hours']:g}", f"{hit['spearman']:+.3f}", genes)
        console.print(table)
        if not matches["hits"]:
            typer.echo("No LINCS signatures met the selected filters.")
        return
    if item_id is not None or same_cell_line or min_genes != 50 or top != 20:
        raise typer.BadParameter("LINCS matching options require --lincs.")

    if signature is not None:
        sig = DirectionalSignature.from_json_file(signature)
    elif up or down:
        sig = DirectionalSignature(name=name, up_genes=list(up or []), down_genes=list(down or []))
    else:
        raise typer.BadParameter("Provide either --signature <file.json> or --up / --down genes.")

    res = match_signature_across_runs(
        run_dirs,
        sig,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    if output is not None:
        out_p = output.expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if as_json:
        typer.echo(json.dumps(res, indent=2))
        return

    table = Table(title=f"Signature Reversal Match · {sig.name} (universe={res['shared_measured_universe_size']})")
    table.add_column("Run")
    table.add_column("Label", style="bold")
    table.add_column("Rev(p−b)", justify="right")
    table.add_column("Rev(b−c)", justify="right")
    table.add_column("RGES(p−b)", justify="right")
    table.add_column("Szalai")
    for c in res["candidates"][:20]:
        r_pb = f"{c['reversal_linear_p_minus_b']:+.4f}" if c["reversal_linear_p_minus_b"] is not None else "N/A"
        r_bc = f"{c['reversal_linear_b_minus_c']:+.4f}" if c["reversal_linear_b_minus_c"] is not None else "N/A"
        rges = f"{c['rges_p_minus_b']:+.4f}" if c["rges_p_minus_b"] is not None else "N/A"
        v_st = c["szalai_viability_status"]
        flag = (
            "[yellow]viability[/yellow]"
            if v_st == "flagged"
            else ("[dim]unmeasured[/dim]" if v_st == "coverage_unavailable" else "ok")
        )
        table.add_row(c["run_id"], c["label"], r_pb, r_bc, rges, flag)
    console.print(table)


@app.command("eval")
def eval_cmd(
    run_dirs: list[Path] = typer.Argument(..., help="One or more run directories containing validated predictions"),
    truth: Path | None = typer.Option(None, "--truth", "-t", exists=True, readable=True),
    measured_h5ad: Path | None = typer.Option(None, "--measured-h5ad", exists=True, readable=True),
    control_h5ad: Path | None = typer.Option(None, "--control-h5ad", exists=True, readable=True),
    mapping: Path | None = typer.Option(None, "--mapping", exists=True, readable=True),
    hgnc: Path | None = typer.Option(None, "--hgnc", exists=True, readable=True),
    train: Path | None = typer.Option(
        None, "--train", exists=True, readable=True, help="Training-only JSON for disjoint Ridge baseline"
    ),
    allow_single_dataset: bool = typer.Option(
        False,
        "--allow-single-dataset",
        help="Exploratory single-dataset eval (default requires BOTH tahoe and sciplex + promotion eligibility)",
    ),
    exploratory: bool = typer.Option(
        False,
        "--exploratory",
        help="Allow exploratory numerical pass (exit 0 even when promotion_eligible=False)",
    ),
    allow_mixed_provenance: bool = typer.Option(False, "--allow-mixed-provenance"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional eval.json output path"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Run Section 4A Endpoint 2 measured held-out evaluation against identity, mean-shift, and Ridge."""
    if (truth is None) == (measured_h5ad is None):
        raise typer.BadParameter("Choose either --truth or --measured-h5ad.")
    if measured_h5ad is not None:
        if mapping is None or len(run_dirs) != 1:
            raise typer.BadParameter("Measured AnnData requires --mapping and one run directory.")
        if allow_single_dataset or exploratory:
            raise typer.BadParameter("These benchmark options apply to --truth.")
        from cellscreen.evidence import (
            LAB_EVIDENCE_FILE,
            compare_evidence,
            validate_evidence_destination,
            write_evidence_json,
        )
        from cellscreen.measured import load_lab_profiles

        try:
            store = RunStore(run_dirs[0])
            inputs = (measured_h5ad, mapping, control_h5ad, hgnc, train)
            validate_evidence_destination(
                store.run_dir / LAB_EVIDENCE_FILE, mode="lab_validation", inputs=inputs,
            )
            if output is not None:
                validate_evidence_destination(output, mode="lab_validation", inputs=inputs)
            dataset, pack = load_lab_profiles(
                measured_h5ad, mapping, control_path=control_h5ad, hgnc_path=hgnc,
            )
            if dataset != store.load_manifest().dataset:
                raise ValueError("The mapping assay must match the run dataset.")
            payload = compare_evidence(
                store, [pack], mode="lab_validation", allow_mixed_provenance=allow_mixed_provenance,
                train_path=train,
            )
            if output is not None:
                write_evidence_json(output, payload)
            generate_report(store.run_dir, allow_mixed_provenance=allow_mixed_provenance)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if as_json:
            typer.echo(json.dumps(payload, allow_nan=False))
        else:
            typer.echo(
                f"{payload['comparisons_scored']} scored comparisons in {store.run_dir / LAB_EVIDENCE_FILE}"
            )
        if not payload["comparisons_scored"]:
            raise typer.Exit(code=1)
        return
    if mapping is not None or control_h5ad is not None or hgnc is not None:
        raise typer.BadParameter("AnnData options require --measured-h5ad.")

    from cellscreen.eval import DEFAULT_ENDPOINT2_DATASETS, evaluate_run_against_truth

    is_exploratory_mode = bool(allow_single_dataset or exploratory)
    report = evaluate_run_against_truth(
        run_dirs,
        truth,
        train_file=train,
        required_datasets=None if allow_single_dataset else DEFAULT_ENDPOINT2_DATASETS,
        allow_single_dataset=allow_single_dataset,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    if output is not None:
        out_p = output.expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        if report["promotion_eligible"]:
            badge = "[green]PASS (promotion_eligible=True)[/green]"
        elif is_exploratory_mode and report.get("exploratory_passed"):
            badge = "[yellow]EXPLORATORY PASS (promotion_eligible=False)[/yellow]"
        else:
            badge = "[red]FAIL (promotion_eligible=False)[/red]"
        console.print(f"[bold]CellScreen Eval ({report['run_id']}):[/bold] {badge}")
        for ds, ds_rep in report["datasets"].items():
            console.print(f"  - {ds}: status={ds_rep['status']} (n_units={ds_rep['n_units']})")
            for reason in ds_rep.get("reasons", []):
                console.print(f"    [yellow]•[/yellow] {reason}")
        if not report["promotion_eligible"] and report.get("promotion_blockers"):
            console.print("  [bold yellow]Promotion blockers:[/bold yellow]")
            for blocker in report["promotion_blockers"]:
                console.print(f"    [red]•[/red] {blocker}")
    ok_exit = bool(report["promotion_eligible"]) or (
        is_exploratory_mode and bool(report.get("exploratory_passed"))
    )
    if not ok_exit:
        raise typer.Exit(code=1)


@app.command("export-h5ad")
def export_h5ad_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory to export"),
    output: Path = typer.Option(..., "--output", "-o", help="Output .h5ad path"),
    no_controls: bool = typer.Option(False, "--no-controls", help="Omit explicit control rows"),
    allow_mixed_provenance: bool = typer.Option(False, "--allow-mixed-provenance"),
) -> None:
    """Export validated run vectors and layers to AnnData .h5ad (requires `[anndata]` extra)."""
    from cellscreen.export import export_run_h5ad

    out_path = export_run_h5ad(
        run_dir,
        output,
        include_controls=not no_controls,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    console.print(f"[green]Exported AnnData .h5ad:[/green] {out_path}")


@app.command("triage")
def triage_cmd(
    short_run_dir: Path = typer.Argument(..., help="Short-cap triage run directory"),
    full_run: Path | None = typer.Option(
        None, "--full-run", exists=True, help="Full-cap (8192) reference run for Endpoint 5 calibration"
    ),
    measured_json: Path | None = typer.Option(
        None,
        "--measured-json",
        exists=True,
        readable=True,
        help="JSON mapping item_id -> measured program shift (required with --full-run)",
    ),
    top_k: int = typer.Option(10, "--top-k", help="Stage-1 shortlist size (Endpoint 5 default: 10)"),
    short_cap: int = typer.Option(2048, "--short-cap", help="Candidate short token cap (default: 2048)"),
    full_cap: int = typer.Option(8192, "--full-cap", help="Validated full token cap (default: 8192)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output shortlist.json path"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Export Stage-1 shortlist.json or run Section 4A Endpoint 5 stratified short-cap calibration."""
    from cellscreen.triage import build_stage1_shortlist, calibrate_triage_runs

    if full_run is not None:
        if measured_json is None:
            raise typer.BadParameter("--measured-json is required when --full-run is provided.")
        measured_raw = json.loads(measured_json.read_text(encoding="utf-8"))
        if not isinstance(measured_raw, dict):
            raise typer.BadParameter("--measured-json must contain a JSON object {item_id: float}.")
        result = calibrate_triage_runs(
            short_run_dir,
            full_run,
            measured_raw,
            short_cap=short_cap,
            full_cap=full_cap,
            stage1_top_k=top_k,
            output_path=output,
        )
        if as_json:
            typer.echo(json.dumps(result, indent=2))
        else:
            badge = (
                "[green]PASS (fast_max_tokens_promoted=True)[/green]"
                if result["promotion_eligible"]
                else f"[yellow]{result['status'].upper()} (fast_max_tokens_promoted=False)[/yellow]"
            )
            console.print(f"[bold]Triage Calibration:[/bold] {badge}")
            for sname, sdata in result["strata"].items():
                console.print(
                    f"  - {sname}: status={sdata['status']} n={sdata['n']} "
                    f"ratio={sdata['two_pass_token_ratio']} rho={sdata['spearman_2048_vs_8192']} "
                    f"recall={sdata['top10_hit_recall']} rej_hit={sdata['rejected_hit_fraction']}"
                )
            console.print(f"[green]Wrote shortlist:[/green] {result['shortlist_path']}")
        if not result["promotion_eligible"]:
            raise typer.Exit(code=1)
        return

    result = build_stage1_shortlist(
        short_run_dir,
        top_k=top_k,
        expected_short_cap=short_cap,
        output_path=output,
    )
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        console.print(
            f"[green]Wrote uncalibrated Stage-1 shortlist ({len(result['shortlist'])} items):[/green] "
            f"{result['shortlist_path']}"
        )


@app.command("expand-panel")
def expand_panel_cmd(
    run_dir: Path = typer.Argument(..., help="Base run directory containing manifest.json"),
    output_run_dir: Path = typer.Option(..., "--out", "-o", help="Destination expanded run directory"),
    cell_indices: str | None = typer.Option(
        None, "--cell-indices", help="Comma-separated control cell indices (e.g. 0,1,2)"
    ),
    seeds: str | None = typer.Option(
        None, "--seeds", help="Comma-separated sampling seeds (e.g. 0,1,2,3,4)"
    ),
    temperature: float | None = typer.Option(
        None, "--temperature", help="Optional per-item temperature override (e.g. 0.7 or 0.0)"
    ),
    preflight: bool = typer.Option(
        False, "--preflight", help="Run WS-4 tokenizer preflight immediately on the expanded run"
    ),
    max_model_len: int | None = typer.Option(
        None, "--max-model-len", help="Optional context limit for --preflight"
    ),
    overwrite: bool = typer.Option(False, "--overwrite"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Expand a manifest across control cell indices and/or sampling seeds (WS-5)."""
    from cellscreen.panels import expand_panel_manifest
    from cellscreen.preflight import run_preflight

    base_store = RunStore(run_dir)
    base_manifest = base_store.load_manifest()
    parsed_cells = (
        [int(x.strip()) for x in cell_indices.split(",") if x.strip()]
        if cell_indices is not None
        else None
    )
    parsed_seeds = (
        [int(x.strip()) for x in seeds.split(",") if x.strip()]
        if seeds is not None
        else None
    )
    cell_meta: dict[int, dict[str, object]] = {}
    src_pack: Path | None = None
    if base_manifest.controls_pack_file:
        src_pack = (base_store.run_dir / base_manifest.controls_pack_file).resolve()
        pack_cells = base_store.load_controls_pack_cells(base_manifest)
        for cidx, cc in pack_cells.items():
            cell_meta[cidx] = {
                "cell_line": cc.cell_line,
                "cell_line_id": cc.cell_line_id,
                "bio_prep_id": cc.bio_prep_id,
                "cell_id": cc.cell_id,
                "control_digest": cc.compute_digest(),
            }

    out_dir = output_run_dir.expanduser().resolve()
    expanded, summary = expand_panel_manifest(
        base_manifest,
        cell_indices=parsed_cells,
        seeds=parsed_seeds,
        cell_metadata=cell_meta,
        temperature=temperature,
        run_id=out_dir.name,
    )
    out_store = RunStore(out_dir)
    # Pass source controls pack through RunStore.init staged_controls_pack so locking & overwrite rules apply
    out_store.init(
        expanded,
        overwrite=overwrite,
        staged_controls_pack=src_pack,
    )
    summary["output_run_dir"] = str(out_dir)
    if preflight:
        pf = run_preflight(out_dir, max_model_len=max_model_len, probe_server=False)
        summary["preflight"] = pf.to_dict()
        if not pf.passed:
            if as_json:
                typer.echo(json.dumps(summary, indent=2))
            else:
                console.print(f"[red]Preflight failed on expanded panel {out_dir}[/red]")
            raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(summary, indent=2))
    else:
        console.print(
            f"[green]Expanded panel run:[/green] {out_dir} "
            f"({summary['total_expanded_items']} items, unit_type={summary['panel_unit_type']})"
        )
        if summary.get("technical_vs_biological_warning"):
            console.print(f"[yellow]Note:[/yellow] {summary['technical_vs_biological_warning']}")


@app.command("stability")
def stability_cmd(
    run_dirs: list[Path] = typer.Argument(..., help="One or more seeded run directories"),
    k: int = typer.Option(5, "--k", help="Required seeds per condition (Endpoint 3 default: 5)"),
    min_conditions: int = typer.Option(
        10, "--min-conditions", help="Minimum valid conditions per frozen config (default: 10)"
    ),
    backend: str | None = typer.Option(
        None, "--backend", help="Verified backend provenance override for external servers (e.g. vllm)"
    ),
    checkpoint_sha256: str | None = typer.Option(
        None, "--checkpoint-sha256", help="Verified 64-hex checkpoint SHA-256 for external vLLM runs"
    ),
    exploratory: bool = typer.Option(
        False, "--exploratory", help="Exit 0 on metric pass even when promotion_eligible=False"
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate Section 4A Endpoint 3 sampling stability per frozen (backend, checkpoint, control)."""
    from cellscreen.panels import evaluate_run_sampling_stability

    report = evaluate_run_sampling_stability(
        run_dirs,
        required_k=k,
        min_valid_conditions=min_conditions,
        backend_override=backend,
        checkpoint_sha256_override=checkpoint_sha256,
    )
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        console.print(
            f"[bold]Sampling Stability ({report['n_frozen_configurations']} frozen config(s)):[/bold] "
            f"status={report['status']} stability_high={report['all_configurations_stability_high']}"
        )
        for cfg in report["configurations"]:
            fc = cfg["frozen_configuration"]
            t07 = cfg["temperature_0_7"]
            console.print(
                f"  - {fc['backend']} / {fc['checkpoint_sha256'][:12]} / {fc['control_cell_id']}: "
                f"status={cfg['status']} valid={t07['n_valid_conditions']} "
                f"med={t07['across_condition_median']} iqr={t07['across_condition_iqr']} "
                f"ci95={t07['bootstrap_ci_95']} stability_high={cfg['stability_high']}"
            )
    ok_exit = bool(report["all_configurations_stability_high"]) or (
        exploratory and bool(report["overall_metric_passed"])
    )
    if not ok_exit:
        raise typer.Exit(code=1)


@app.command("epistasis")
def epistasis_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing matched single & combinatorial arms"),
    top_k: int = typer.Option(20, "--top-k", help="Top interaction genes to include per combination"),
    eval_truth: Path | None = typer.Option(
        None,
        "--eval-truth",
        exists=True,
        readable=True,
        help="Optional measured arms JSON for Section 4A Endpoint 4 Norman evaluation",
    ),
    split_manifest: Path | None = typer.Option(
        None,
        "--split-manifest",
        exists=True,
        readable=True,
        help="Optional frozen NormanSplitManifest JSON required for Endpoint 4 promotion",
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional epistasis.json output path"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Compute signed prior-corrected transcriptional epistasis or evaluate Endpoint 4 Norman split."""
    from cellscreen.epistasis import (
        NormanSplitManifest,
        analyze_run_epistasis,
        evaluate_run_norman_epistasis,
        write_epistasis_json,
    )

    if eval_truth is not None:
        raw_truth = json.loads(eval_truth.read_text(encoding="utf-8"))
        measured_map = {
            tuple(k.split("+")): v for k, v in raw_truth.items() if isinstance(k, str) and "+" in k
        }
        sm_obj: NormanSplitManifest | None = None
        if split_manifest is not None:
            raw_sm = json.loads(split_manifest.read_text(encoding="utf-8"))
            raw_pv = raw_sm.get("provenance_verified", False)
            if not isinstance(raw_pv, bool):
                raise typer.BadParameter(
                    f"split_manifest.provenance_verified must be a JSON boolean, got {type(raw_pv).__name__}."
                )
            sm_obj = NormanSplitManifest(
                unique_singles=tuple(raw_sm["unique_singles"]),
                expected_combos=tuple((p[0], p[1]) for p in raw_sm["expected_combos"]),
                manifest_sha256=str(raw_sm["manifest_sha256"]),
                source_accession=str(raw_sm.get("source_accession", "Norman2019")),
                heldout_fraction=float(raw_sm.get("heldout_fraction", 0.25)),
                split_seed=int(raw_sm.get("split_seed", 42)),
                provenance_verified=raw_pv,
            )
        report = evaluate_run_norman_epistasis(run_dir, measured_map, split_manifest=sm_obj)
    else:
        report = analyze_run_epistasis(run_dir, top_k=top_k)

    if output is not None:
        write_epistasis_json(report, output)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    elif eval_truth is not None:
        console.print(
            f"[bold]Epistasis Endpoint 4 ({report['run_id']}):[/bold] "
            f"status={report['status']} disposition={report['disposition']}"
        )
    else:
        console.print(
            f"[bold]Epistasis ({report['run_id']}):[/bold] "
            f"{report['n_matched_combinations']} matched, {report['n_unmatched_combinations']} unmatched"
        )
        for inter in report["interactions"]:
            console.print(
                f"  - {inter['label']}: max|Delta_corr|={inter['max_abs_delta_corrected']:.4f}, "
                f"L2(Delta_corr)={inter['l2_delta_corrected']:.4f}, "
                f"any_arm_at_cap={inter['any_arm_at_token_cap']}"
            )


@app.command("plate-read")
def plate_read_cmd(
    run_dir: Path = typer.Argument(..., help="Run with its saved plate plan and map."),
    readings: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    reader_format: str = typer.Option("long", "--format", help="CSV layout: long or matrix."),
    well_column: str = typer.Option("well", "--well-column", help="Well column in a long CSV."),
    signal_column: str = typer.Option("signal", "--signal-column", help="Signal column in a long CSV."),
    as_json: bool = typer.Option(False, "--json", help="Print the full plate result."),
) -> None:
    """Import plate-reader measurements and refresh the saved run report."""
    from cellscreen.plate_readings import import_plate_readings

    if reader_format not in ("long", "matrix"):
        raise typer.BadParameter("Reader format must be long or matrix.")
    try:
        result = import_plate_readings(
            RunStore(run_dir), readings, reader_format=reader_format,  # type: ignore[arg-type]
            well_column=well_column, signal_column=signal_column,
        )
        generate_report(run_dir)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(result, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"Imported {len(result['candidates'])} candidates with "
            f"{len(result['missing_wells'])} missing candidate or control wells."
        )


@app.command("plate")
def plate_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory with validated vectors/*.npz"),
    plate_format: str = typer.Option("96-well", "--format", "-f", help="Plate format: 96-well or 24-well"),
    stability_json: Path | None = typer.Option(
        None,
        "--stability-json",
        exists=True,
        readable=True,
        help="Optional stability JSON output to enable (0.5, 0.2, 0.3) frozen weights",
    ),
    n_candidates: int | None = typer.Option(None, "--n-candidates", help="Override candidate count"),
    replicates: int | None = typer.Option(None, "--replicates", help="Technical well replicates per candidate"),
    vehicle_wells: int | None = typer.Option(None, "--vehicle-wells", help="Reserved DMSO vehicle wells"),
    pos_ctrl_wells: int | None = typer.Option(None, "--pos-ctrl-wells", help="Reserved positive control wells"),
    seed: int = typer.Option(42, "--seed", help="Randomization seed for batch blocks"),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory for plate_plan.json & plate_map.csv (default: run_dir)"
    ),
    no_refresh_report: bool = typer.Option(
        False, "--no-refresh-report", help="Do not auto-refresh existing report.html dossier"
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Build a CPU mechanism-diverse 96-well or 24-well plate layout (plate_plan.json + plate_map.csv)."""
    from cellscreen.plate import select_plate_for_run

    if plate_format not in ("96-well", "24-well"):
        raise typer.BadParameter("--format must be '96-well' or '24-well'.")
    plan, json_path, csv_path = select_plate_for_run(
        run_dir,
        plate_format=plate_format,  # type: ignore[arg-type]
        stability_json_path=stability_json,
        n_candidates=n_candidates,
        replicates=replicates,
        vehicle_wells=vehicle_wells,
        positive_control_wells=pos_ctrl_wells,
        seed=seed,
        output_dir=output_dir,
        refresh_report=not no_refresh_report,
    )
    if as_json:
        typer.echo(json.dumps(plan, indent=2))
    else:
        g = plan["geometry"]
        console.print(
            f"[green]Plate plan ready ({plan['plate_format']}):[/green] "
            f"{g['selected_candidates']} candidates x {g['replicates_per_candidate']} reps, "
            f"{g['vehicle_control_wells']} vehicle + {g['positive_control_wells']} pos ctrl, "
            f"{g['perimeter_pbs_wells']} perimeter PBS"
        )
        console.print(f"  JSON: {json_path}")
        console.print(f"  CSV:  {csv_path}")
