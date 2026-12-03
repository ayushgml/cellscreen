"""Tokenizer-only preflight, context-limit boundary checks, and wire-compatibility probe (WS-4).

Prevents 4,800-input-token vLLM overflows, catches OpenAI proxies that reject required
`stop_token_ids` or `add_special_tokens=False` wire fields, checks conditional `top_k`
handling, and provides Apple Silicon PLE RAM guidance — without loading 8–16 GB weights.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from cellscreen.assets import CellGemmaAssetManager, ControlCellData
from cellscreen.constants import (
    GEMMA4_EOS_TOKEN_ID,
    GEMMA4_TURN_END,
    GEMMA4_TURN_END_TOKEN_ID,
)
from cellscreen.prompts import (
    build_cellgemma_prompt,
    format_perturbation_text,
    wrap_gemma4_turn,
)
from cellscreen.schemas import RunManifest
from cellscreen.store import RunStore

TokenCounter = Callable[[str], int]


@dataclass
class PreflightItemResult:
    """Per-perturbation token count & context boundary status."""

    item_id: str
    label: str
    prompt_tokens: int
    max_new_tokens: int
    total_required_tokens: int
    available_input_tokens: int | None
    overflow: bool
    prompt_sha256: str


@dataclass
class PreflightReport:
    """Complete preflight verification report for a CellScreen run directory."""

    run_id: str
    dataset: str
    server_url: str
    passed: bool
    backend: str
    max_model_len: int | None
    max_model_len_source: str
    tokenizer_source: str
    tokenizer_sha256: str | None
    wire_probe_status: str  # "passed" | "failed" | "skipped" | "unreachable"
    required_wire_fields_ok: bool | None
    top_k_sent: bool
    top_k_rejected: bool = False
    local_ram_gb: float | str = "unknown"
    recommended_ple_recipe: str = "unknown"
    remote_memory_gb: str = "unknown"
    remote_tokenizer_capability: str = "unknown"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    items: list[PreflightItemResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_local_ram_gb() -> float | None:
    """Best-effort detection of local system RAM in GB (macOS / Linux)."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(out) / (1024**3), 2)
    except Exception:  # noqa: BLE001
        return None


def _is_local_url(server_url: str) -> bool:
    host = (urlparse(server_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def load_lightweight_token_counter(
    tokenizer_ref: str,
    *,
    local_files_only: bool = False,
    revision: str | None = None,
) -> tuple[TokenCounter, str, str | None]:
    """Load ONLY tokenizer.json (never model weights) and return (counter, source, sha256)."""
    ref_path = Path(tokenizer_ref).expanduser()
    tok_json: Path | None = None
    if ref_path.is_file() and ref_path.name.endswith(".json"):
        tok_json = ref_path
    elif ref_path.is_dir() and (ref_path / "tokenizer.json").is_file():
        tok_json = ref_path / "tokenizer.json"
    else:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=tokenizer_ref,
                filename="tokenizer.json",
                local_files_only=local_files_only,
                revision=revision,
            )
            tok_json = Path(downloaded)
        except Exception:  # noqa: BLE001
            tok_json = None

    if tok_json is not None and tok_json.is_file():
        sha = _sha256_file(tok_json)
        with contextlib.suppress(Exception):
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_json))

            def _count(text: str) -> int:
                return len(tok.encode(text, add_special_tokens=False).ids)

            return _count, str(tok_json), sha

    # Fallback: transformers AutoTokenizer (fast/slow) without loading weights
    try:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(
            tokenizer_ref,
            local_files_only=local_files_only,
            revision=revision,
        )

        def _count_hf(text: str) -> int:
            return len(hf_tok.encode(text, add_special_tokens=False))

        sha = _sha256_file(tok_json) if (tok_json and tok_json.is_file()) else None
        return _count_hf, f"transformers:{tokenizer_ref}", sha
    except Exception as exc:
        raise RuntimeError(
            f"Could not load lightweight tokenizer from '{tokenizer_ref}': {exc}. "
            "Pass --tokenizer <local_model_dir_or_tokenizer.json>."
        ) from exc


def _probe_models_and_wire(
    server_url: str,
    manifest: RunManifest,
    *,
    effective_top_k_values: list[int | None],
    client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Probe /health, /v1/models (strict requested-model match), and 1-token /v1/completions
    across every distinct effective top_k payload shape used by the manifest."""
    base = server_url.rstrip("/")
    own_client = client is None
    http = client if client is not None else httpx.Client(timeout=timeout)
    info: dict[str, Any] = {
        "backend": "unknown",
        "max_model_len": None,
        "wire_probe_status": "unreachable",
        "required_wire_fields_ok": None,
        "top_k_rejected": False,
        "errors": [],
        "warnings": [],
    }
    try:
        # 1. Discover backend + max_model_len (strict match on manifest.model_id only!)
        try:
            h_resp = http.get(f"{base}/health", timeout=timeout)
            if h_resp.status_code == 200 and h_resp.content:
                try:
                    hj = h_resp.json()
                    if isinstance(hj, dict) and "backend" in hj:
                        info["backend"] = str(hj["backend"])
                except ValueError:
                    pass
        except (httpx.HTTPError, httpx.TimeoutException):
            pass

        try:
            m_resp = http.get(f"{base}/v1/models", timeout=timeout)
            m_resp.raise_for_status()
            m_data = m_resp.json()
            entries = m_data.get("data", []) if isinstance(m_data, dict) else []
            exact_match = next(
                (e for e in entries if isinstance(e, dict) and e.get("id") == manifest.model_id),
                None,
            )
            if exact_match is not None:
                if info["backend"] == "unknown":
                    owned = str(exact_match.get("owned_by", "")).lower()
                    info["backend"] = "vllm" if "vllm" in owned else "openai-compatible"
                if exact_match.get("max_model_len") is not None:
                    info["max_model_len"] = int(exact_match["max_model_len"])
            else:
                if info["backend"] == "unknown" and entries and isinstance(entries[0], dict):
                    owned = str(entries[0].get("owned_by", "")).lower()
                    info["backend"] = "vllm" if "vllm" in owned else "openai-compatible"
                avail_ids = [str(e.get("id")) for e in entries if isinstance(e, dict) and e.get("id")]
                info["errors"].append(
                    f"Requested model '{manifest.model_id}' not found in /v1/models "
                    f"(available: {', '.join(avail_ids) or 'none'}); cannot certify server context limit."
                )
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            info["errors"].append(f"Server unreachable at {base}/v1/models: {exc}")
            return info

        # 2. 1-token wire compatibility probe for EVERY distinct effective payload shape
        probe_prompt = wrap_gemma4_turn("Preflight wire check.\nTarget: ")
        base_payload: dict[str, Any] = {
            "model": manifest.model_id,
            "prompt": probe_prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop": [GEMMA4_TURN_END],
            "stop_token_ids": [GEMMA4_EOS_TOKEN_ID, GEMMA4_TURN_END_TOKEN_ID],
            "add_special_tokens": False,
        }
        probe_values = effective_top_k_values or [None]
        all_ok = True
        any_required_failed = False
        any_required_ok = False
        for tk_val in probe_values:
            payload = dict(base_payload)
            if tk_val is not None:
                payload["top_k"] = tk_val

            try:
                resp = http.post(f"{base}/v1/completions", json=payload, timeout=timeout)
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                info["wire_probe_status"] = "unreachable"
                info["required_wire_fields_ok"] = None
                info["errors"].append(f"Wire probe to {base}/v1/completions failed: {exc}")
                return info

            if resp.status_code == 200:
                any_required_ok = True
                continue

            all_ok = False
            err_body = resp.text[:400]
            low = err_body.lower()
            rejected_required = "stop_token_ids" in low or "add_special_tokens" in low
            if "top_k" in low and tk_val is not None and not rejected_required:
                try:
                    retry_resp = http.post(f"{base}/v1/completions", json=base_payload, timeout=timeout)
                except (httpx.HTTPError, httpx.TimeoutException) as exc:
                    info["wire_probe_status"] = "unreachable"
                    info["required_wire_fields_ok"] = None
                    info["errors"].append(f"Retry wire probe without top_k failed: {exc}")
                    return info
                info["top_k_rejected"] = True
                if retry_resp.status_code == 200:
                    any_required_ok = True
                    info["errors"].append(
                        f"Server rejected `top_k={tk_val}` (required stop_token_ids and "
                        "add_special_tokens=False succeeded without top_k). Fix the invalid "
                        "top_k value or re-run with --no-top-k / send_top_k=false."
                    )
                    continue

            any_required_failed = True
            if "stop_token_ids" in low:
                info["errors"].append(
                    f"Server/proxy rejected required `stop_token_ids` field (HTTP {resp.status_code}): {err_body}"
                )
            elif "add_special_tokens" in low:
                info["errors"].append(
                    f"Server/proxy rejected required `add_special_tokens` field (HTTP {resp.status_code}): {err_body}"
                )
            else:
                info["errors"].append(
                    f"Server/proxy rejected CellGemma wire payload (top_k={tk_val}, HTTP {resp.status_code}): {err_body}"
                )

        if all_ok:
            info["wire_probe_status"] = "passed"
            info["required_wire_fields_ok"] = True
        else:
            info["wire_probe_status"] = "failed"
            info["required_wire_fields_ok"] = False if any_required_failed else bool(any_required_ok)
        return info
    finally:
        if own_client:
            http.close()


def run_preflight(
    run_dir: str | Path,
    *,
    server_url: str | None = None,
    max_model_len: int | None = None,
    tokenizer_ref: str | None = None,
    probe_server: bool = True,
    send_top_k: bool | None = None,
    assets: CellGemmaAssetManager | None = None,
    control_cells: dict[int, ControlCellData] | None = None,
    kg_sentences: dict[str, str] | None = None,
    token_counter: TokenCounter | None = None,
    http_client: httpx.Client | None = None,
    local_files_only: bool = False,
) -> PreflightReport:
    """Run tokenizer-only context-limit, wire-compatibility, and PLE RAM preflight checks."""
    store = RunStore(run_dir)
    manifest = store.load_manifest()
    target_url = server_url or manifest.server_url
    effective_send_top_k = send_top_k if send_top_k is not None else manifest.send_top_k
    eff_manifest = manifest.model_copy(update={"send_top_k": effective_send_top_k})

    # Collect EVERY distinct effective top_k wire value across all manifest items
    distinct_top_k_values: list[int | None] = []
    if eff_manifest.perturbations:
        for spec in eff_manifest.perturbations:
            tk = eff_manifest.effective_generation_for(spec).top_k if effective_send_top_k else None
            if tk not in distinct_top_k_values:
                distinct_top_k_values.append(tk)
    else:
        tk = eff_manifest.generation.top_k if effective_send_top_k else None
        distinct_top_k_values.append(tk)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Server & wire probe across every distinct effective wire payload
    backend = "unknown"
    resolved_max_len: int | None = max_model_len
    max_len_source = "cli" if max_model_len is not None else "unknown"
    wire_status = "skipped"
    req_wire_ok: bool | None = None
    top_k_rejected = False

    if probe_server:
        probe = _probe_models_and_wire(
            target_url,
            eff_manifest,
            effective_top_k_values=distinct_top_k_values,
            client=http_client,
        )
        backend = probe["backend"]
        wire_status = probe["wire_probe_status"]
        req_wire_ok = probe["required_wire_fields_ok"]
        top_k_rejected = bool(probe["top_k_rejected"])
        errors.extend(probe["errors"])
        warnings.extend(probe["warnings"])
        if resolved_max_len is None and probe["max_model_len"] is not None:
            resolved_max_len = int(probe["max_model_len"])
            max_len_source = "server:/v1/models"

    # 2. Local Apple Silicon PLE RAM guidance scoped strictly to local Apple Silicon + MLX context
    #    (never emit on remote servers, Intel Darwin, vLLM, or unknown backends without an MLX recipe!)
    if manifest.quant_recipe == "uniform":
        errors.append(
            "Uniform quantization is forbidden for real CellGemma screens; use ple_q8 or ple_bf16."
        )
    is_local_host = _is_local_url(target_url)
    is_apple_silicon = (
        platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    )
    is_explicit_mlx_context = backend == "mlx" or (
        backend == "unknown" and manifest.quant_recipe in ("ple_bf16", "ple_q8")
    )
    is_mlx_local_context = is_local_host and is_apple_silicon and is_explicit_mlx_context
    local_ram: float | str = "unknown"
    ple_rec = "unknown"
    if is_mlx_local_context:
        ram_gb = _detect_local_ram_gb()
        if ram_gb is not None:
            local_ram = ram_gb
            ple_rec = "ple_q8" if ram_gb <= 20.0 else "ple_bf16"
            if ram_gb <= 20.0 and manifest.quant_recipe == "ple_bf16":
                warnings.append(
                    f"Detected {ram_gb} GB local RAM; recommend --recipe ple_q8 instead of ple_bf16 on 16 GB Macs."
                )

    # 3. Tokenizer-only counter (never loads model weights); try served model_id then asset_repo_id
    tok_source = "injected"
    tok_sha: str | None = None
    counter: TokenCounter | None = token_counter
    if counter is None:
        tok_refs = [tokenizer_ref] if tokenizer_ref else [manifest.model_id]
        if not tokenizer_ref and manifest.effective_asset_repo_id() not in tok_refs:
            tok_refs.append(manifest.effective_asset_repo_id())
        last_tok_err: Exception | None = None
        for ref in tok_refs:
            try:
                counter, tok_source, tok_sha = load_lightweight_token_counter(
                    ref,
                    local_files_only=local_files_only,
                    revision=manifest.asset_revision,
                )
                last_tok_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_tok_err = exc
        if counter is None and last_tok_err is not None:
            errors.append(str(last_tok_err))

    # 4. Build exact wrapped prompts & verify 4,800 / 4,801 context boundary
    items_out: list[PreflightItemResult] = []
    if counter is not None:
        am = assets or CellGemmaAssetManager(
            model_id=manifest.effective_asset_repo_id(),
            local_files_only=local_files_only,
            revision=manifest.asset_revision,
        )
        ctrl_cache: dict[int, ControlCellData] = dict(control_cells or {})
        pack_cells: dict[int, ControlCellData] | None = None
        if manifest.controls_pack_file:
            # Pinned controls pack ALWAYS takes precedence over injected caches!
            pack_cells = store.load_controls_pack_cells(manifest)
            if pack_cells is None:
                raise RuntimeError(
                    f"Manifest declares controls_pack_file='{manifest.controls_pack_file}' "
                    "but controls pack could not be loaded."
                )
        kg_cache = kg_sentences
        sort_mode = manifest.effective_prompt_sort_mode()
        dir_mode = manifest.effective_crispr_direction_mode()

        for spec in manifest.perturbations:
            cidx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
            if pack_cells is not None:
                if cidx not in pack_cells:
                    raise KeyError(
                        f"cell_idx={cidx} for item '{spec.item_id}' not found in portable controls pack "
                        f"'{manifest.controls_pack_file}' (refusing to fall back to built-in HF controls)."
                    )
                cell = pack_cells[cidx]
                if (
                    cell.qualification_status != "scale_validated"
                    and not manifest.allow_unvalidated_reference
                ):
                    errors.append(
                        f"Controls pack '{manifest.controls_pack_file}' has qualification_status="
                        f"'{cell.qualification_status}' (not 'scale_validated') for item '{spec.item_id}'. "
                        "Pass --allow-unvalidated-reference (or set allow_unvalidated_reference=True) for exploratory runs."
                    )
            else:
                if cidx not in ctrl_cache:
                    ctrl_cache[cidx] = am.load_control_cell(manifest.dataset, cidx)
                cell = ctrl_cache[cidx]
            if kg_cache is None and any(
                c.modality in ("crispr", "cytokine") and not c.kg_sentence
                for c in spec.as_components()
            ):
                kg_cache = am.load_kg_sentences()

            pert_text = format_perturbation_text(
                spec,
                kg_sentences=kg_cache,
                dataset=manifest.dataset,
                direction_mode=dir_mode,
            )
            inner = build_cellgemma_prompt(
                pert_text,
                cell.genes,
                cell.ctrl_expr,
                cell.baseline,
                sort_mode=sort_mode,
            )
            wrapped = wrap_gemma4_turn(inner)
            n_prompt = int(counter(wrapped))
            eff_gen = manifest.effective_generation_for(spec)
            total_req = n_prompt + eff_gen.max_new_tokens
            avail_in = (
                resolved_max_len - eff_gen.max_new_tokens
                if resolved_max_len is not None
                else None
            )
            overflow = avail_in is not None and n_prompt > avail_in
            if overflow:
                errors.append(
                    f"Prompt overflow on '{spec.item_id}': {n_prompt} input tokens > "
                    f"{avail_in} available (max_model_len={resolved_max_len}, "
                    f"max_new_tokens={eff_gen.max_new_tokens})."
                )
            items_out.append(
                PreflightItemResult(
                    item_id=spec.item_id,
                    label=spec.label,
                    prompt_tokens=n_prompt,
                    max_new_tokens=eff_gen.max_new_tokens,
                    total_required_tokens=total_req,
                    available_input_tokens=avail_in,
                    overflow=overflow,
                    prompt_sha256=hashlib.sha256(wrapped.encode("utf-8")).hexdigest(),
                )
            )

    if resolved_max_len is None:
        warnings.append(
            "max_model_len is unknown (not exposed by server and --max-model-len not supplied); "
            "context-overflow check skipped."
        )

    passed = len(errors) == 0
    return PreflightReport(
        run_id=manifest.run_id,
        dataset=manifest.dataset,
        server_url=target_url,
        passed=passed,
        backend=backend,
        max_model_len=resolved_max_len,
        max_model_len_source=max_len_source,
        tokenizer_source=tok_source,
        tokenizer_sha256=tok_sha,
        wire_probe_status=wire_status,
        required_wire_fields_ok=req_wire_ok,
        top_k_sent=any(v is not None for v in distinct_top_k_values),
        top_k_rejected=top_k_rejected,
        local_ram_gb=local_ram,
        recommended_ple_recipe=ple_rec,
        remote_memory_gb="unknown",
        remote_tokenizer_capability="unknown",
        errors=errors,
        warnings=warnings,
        items=items_out,
    )
