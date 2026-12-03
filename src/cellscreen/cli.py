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
from cellscreen.fanner import run_fanner_sync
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
        f"([bold]{'mock' if mock else 'mlx'}[/bold] backend · model={model})"
    )
    run_server(model, host=host, port=port, mock=mock)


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
    overwrite: bool = typer.Option(False, "--overwrite"),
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
    store.init(manifest, overwrite=overwrite)
    console.print(
        f"[green]Initialized run[/green] [bold]{manifest.run_id}[/bold] at {store.run_dir} "
        f"({len(manifest.perturbations)} perturbations, dataset={manifest.dataset})."
    )


@app.command("run")
def run_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing manifest.json"),
    server_url: str | None = typer.Option(None, "--server-url", help="Override MLX server URL"),
    concurrency: int = typer.Option(DEFAULT_CONCURRENCY, "--concurrency", "-c", min=1),
    retry_errors: bool = typer.Option(False, "--retry-errors", help="Retry previously failed items"),
    limit: int | None = typer.Option(None, "--limit", help="Process at most N pending perturbations"),
    timeout: float = typer.Option(
        DEFAULT_REQUEST_TIMEOUT_S, "--timeout", help="Per-request HTTP timeout in seconds"
    ),
    no_report: bool = typer.Option(False, "--no-report", help="Skip regenerating report.html after run"),
) -> None:
    """Statelessly run or resume pending perturbations in a run directory and update report.html."""
    store = RunStore(run_dir)
    pre = store.status()
    pending = store.pending_perturbations(retry_errors=retry_errors)
    if limit is not None:
        pending = pending[:limit]

    if not pending:
        console.print(
            f"[green]Run '{pre.run_id}' already complete[/green] "
            f"({pre.completed}/{pre.total} ok, {pre.failed} failed)."
        )
        if not no_report:
            report_path = generate_report(run_dir)
            console.print(f"[cyan]Report ready:[/cyan] {report_path}")
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Screening {pre.run_id}", total=len(pending))

        def _on_progress(rec: ScreenResultRecord, done: int, total: int) -> None:
            tag = "[green]OK[/green]" if rec.status == "ok" else "[red]ERR[/red]"
            progress.update(
                task_id,
                completed=done,
                description=f"{tag} {rec.label[:34]} (+{rec.n_up}/−{rec.n_down})",
            )

        summary = run_fanner_sync(
            run_dir,
            server_url=server_url,
            concurrency=concurrency,
            retry_errors=retry_errors,
            limit=limit,
            timeout_s=timeout,
            on_progress=_on_progress,
        )

    console.print(
        f"[bold]Run '{summary.run_id}':[/bold] {summary.completed}/{summary.total} completed, "
        f"{summary.failed} failed, {summary.pending} pending."
    )
    if not no_report:
        report_path = generate_report(run_dir)
        console.print(f"[cyan]Interactive HTML report:[/cyan] {report_path}")


@app.command("status")
def status_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory to inspect"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Statelessly inspect a run directory's exact progress from disk."""
    store = RunStore(run_dir)
    summary = store.status()
    if as_json:
        typer.echo(summary.model_dump_json(indent=2))
        return

    latest = store.load_latest_results()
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


@app.command("report")
def report_cmd(
    run_dir: Path = typer.Argument(..., help="Run directory containing manifest.json + results.jsonl"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Custom output HTML path"),
) -> None:
    """Regenerate the self-contained interactive HTML report for a run directory."""
    path = generate_report(run_dir, output_path=output)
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
