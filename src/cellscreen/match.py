"""Zero-LLM directional signature reversal (`cellscreen match`, WS-2 Gate 3).

Matches an external directional disease/resistance signature `(up_genes, down_genes)`
against saved perturbation `p - b` model-increment vectors across one or more run
directories in two bounded-memory streaming passes:
- Pass 1: intersect verified measured-feature universes across all candidates so
  every ranked candidate is scored on ONE shared measured-feature universe.
- Pass 2: stream one NPZ archive at a time and score:
  1. Full-precision linearly decomposable directional reversal `R(v) = mean(v_down) - mean(v_up)`
     preserving exact additivity `R(p - c) == R(p - b) + R(b - c)`.
  2. Tie-invariant Chen et al. (2017) RGES (`ES_up - ES_down`, where negative RGES indicates
     stronger signature reversal, computed with exact average ranks so zero/tied vectors never
     depend on storage order) plus explicit positive-reversal transform `reversal_ks = -rges / 2`.
  3. Szalai (2019) death/proliferation viability status (`"flagged" | "ok" | "coverage_unavailable"`)
     and overlap-excluded sensitivity check (`T \\ D`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import (
    DEFAULT_DEATH_SIGNATURE,
    DEFAULT_PROLIFERATION_SIGNATURE,
    SIGNATURE_SYMBOL_ALIASES,
    LinearSignature,
    score_linear_signature,
)
from cellscreen.eval import average_ranks
from cellscreen.priors import HGNCResolver
from cellscreen.store import RunStore


@dataclass(frozen=True)
class DirectionalSignature:
    """External disease or resistance transcriptional signature to reverse."""

    name: str
    up_genes: list[str] = field(default_factory=list)
    down_genes: list[str] = field(default_factory=list)
    source: str = "user"
    description: str = ""

    @classmethod
    def from_json_file(cls, path: str | Path) -> DirectionalSignature:
        p = Path(path).expanduser().resolve()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"Expected JSON object in signature file {p}")
        return cls(
            name=str(raw.get("name") or p.stem),
            up_genes=[str(g).strip().upper() for g in raw.get("up_genes", []) if str(g).strip()],
            down_genes=[str(g).strip().upper() for g in raw.get("down_genes", []) if str(g).strip()],
            source=str(raw.get("source") or p.name),
            description=str(raw.get("description") or ""),
        )


def _ks_enrichment(ranks_1based: np.ndarray, n_total: int) -> float:
    """Tie-invariant one-sided signed KS enrichment score in [-1, 1] per Lamb 2006 / Chen 2017."""
    t = len(ranks_1based)
    if t == 0 or n_total <= 0:
        return 0.0
    v = np.sort(ranks_1based.astype(np.float64))
    j = np.arange(1, t + 1, dtype=np.float64)
    a = float(np.max(j / t - v / n_total))
    b = float(np.max(v / n_total - (j - 1.0) / t))
    if abs(a - b) <= 1e-15:
        return 0.0
    return a if a > b else -b


def _compute_chen_rges_and_reversal(
    values: np.ndarray,
    up_indices: list[int],
    down_indices: list[int],
) -> tuple[float | None, float | None]:
    """Compute tie-invariant Chen et al. (2017) RGES (`ES_up - ES_down`) and positive reversal transform.

    Uses exact average ranks (`average_ranks(-values)`) so tied/zero expression vectors are
    strictly invariant to gene storage order (e.g. an all-zero vector always gives `RGES = 0.0`).

    - `rges` (published Chen et al. 2017 convention): `ES_up - ES_down` in `[-2, 2]` (for two-sided)
      or `ES_up` / `-ES_down` in `[-1, 1]` (one-sided); **negative RGES = stronger reversal**.
    - `reversal_ks` (positive-is-reversal normalized transform in `[-1, 1]`): `-rges / 2` (two-sided)
      or `-rges` (one-sided); **positive = stronger reversal**.
    """
    n_total = len(values)
    if n_total == 0 or (not up_indices and not down_indices):
        return None, None
    # Constant vector (e.g. all-zero model increment) has no rank ordering -> exact 0.0
    if float(np.ptp(values)) == 0.0:
        return 0.0, 0.0

    # Descending average ranks: highest positive perturbation shift gets lowest rank (1.0)
    ranks = average_ranks(-values)
    es_up = _ks_enrichment(ranks[np.asarray(up_indices, dtype=np.int64)], n_total) if up_indices else 0.0
    es_dn = _ks_enrichment(ranks[np.asarray(down_indices, dtype=np.int64)], n_total) if down_indices else 0.0

    # Published Chen et al. (2017) contract consistently for two-sided & one-sided:
    # rges = ES_up - ES_down (with missing arm = 0.0), reversal_ks = -0.5 * rges.
    rges = es_up - es_dn
    rev = -0.5 * rges
    return float(rges), float(rev)


def _compute_linear_reversal(
    values: np.ndarray,
    up_indices: list[int],
    down_indices: list[int],
) -> float | None:
    """Full-precision linearly decomposable reversal score: mean(down_genes) - mean(up_genes).

    Positive score reverses the query signature; zero coverage returns None (never 0.0).
    Retains full float64 precision so `R(p - c) == R(p - b) + R(b - c)` holds without rounding drift.
    """
    if not up_indices and not down_indices:
        return None
    up_mean = float(np.mean(values[up_indices])) if up_indices else 0.0
    dn_mean = float(np.mean(values[down_indices])) if down_indices else 0.0
    if up_indices and down_indices:
        return float(dn_mean - up_mean)
    if up_indices:
        return float(-up_mean)
    return float(dn_mean)


@dataclass
class MatchCandidateResult:
    """Single perturbation reversal match scored over the global shared measured-feature universe."""

    run_id: str
    run_dir: str
    item_id: str
    label: str
    modality: str
    dataset: str
    cell_line: str | None
    cell_idx: int
    execution_fingerprint: str | None
    provenance_status: str
    n_measured_universe: int
    n_up_matched: int
    n_down_matched: int
    n_up_query: int
    n_down_query: int
    reversal_linear_p_minus_b: float | None
    reversal_linear_b_minus_c: float | None
    reversal_linear_p_minus_c: float | None
    rges_p_minus_b: float | None
    rges_b_minus_c: float | None
    reversal_ks_p_minus_b: float | None
    reversal_ks_b_minus_c: float | None
    reversal_linear_p_minus_b_no_death_prolif: float | None
    szalai_death_p_minus_b: float | None
    szalai_prolif_p_minus_b: float | None
    szalai_overlap_count: int
    szalai_overlap_genes: list[str]
    szalai_viability_status: str  # "flagged" | "ok" | "coverage_unavailable"
    szalai_viability_flag: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonicalize_symbol(symbol: str, hgnc: HGNCResolver | None = None) -> str:
    s = str(symbol).strip().upper()
    if not s:
        return ""
    if hgnc is not None:
        res = hgnc.resolve(s)
        if res.resolved_symbol is not None:
            s = res.resolved_symbol
    return SIGNATURE_SYMBOL_ALIASES.get(s, s)


def _normalize_gene_list(genes: Iterable[str], hgnc: HGNCResolver | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for g in genes:
        s = _canonicalize_symbol(g, hgnc=hgnc)
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def match_signature_across_runs(
    run_dirs: Sequence[str | Path],
    signature: DirectionalSignature,
    *,
    hgnc: HGNCResolver | None = None,
    allow_mixed_provenance: bool = False,
    death_signature: LinearSignature = DEFAULT_DEATH_SIGNATURE,
    proliferation_signature: LinearSignature = DEFAULT_PROLIFERATION_SIGNATURE,
    szalai_flag_threshold: float = 0.05,
    shared_measured_genes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Stream validated NPZ vectors across one or more runs and rank directional reversals.

    Executes two bounded-memory streaming passes:
    1. Pass 1 validates records, loads verified control-pack masks via `RunStore.load_controls_pack_cells`,
       and intersects measured-feature universes across ALL valid candidates so rankings are
       strictly comparable on ONE shared measured universe.
    2. Pass 2 loads one NPZ archive at a time and computes full-precision linear reversal,
       tie-invariant Chen et al. RGES, positive-reversal KS score, and Szalai viability status.
    """
    up_query = _normalize_gene_list(signature.up_genes, hgnc=hgnc)
    dn_query = _normalize_gene_list(signature.down_genes, hgnc=hgnc)
    both = set(up_query) & set(dn_query)
    if both:
        up_query = [g for g in up_query if g not in both]
        dn_query = [g for g in dn_query if g not in both]

    explicit_shared = (
        {g.strip().upper() for g in shared_measured_genes if g.strip()}
        if shared_measured_genes is not None
        else None
    )
    death_prolif_genes = {
        c
        for g in (*death_signature.weights, *proliferation_signature.weights)
        for c in (
            str(g).strip().upper(),
            _canonicalize_symbol(g, hgnc=hgnc),
        )
        if c
    }

    skipped_invalid: list[dict[str, str]] = []
    run_paths: list[Path] = [Path(r).expanduser().resolve() for r in run_dirs]
    # Store compact (item_id, vector_file, vector_sha256) tuples so Pass 2 verifies exact Pass-1 publication!
    valid_pins_by_run: dict[int, list[tuple[str, str | None, str | None]]] = {}
    global_shared: set[str] | None = set(explicit_shared) if explicit_shared is not None else None

    # Pass 1: validate records & compute the exact global shared measured-feature universe
    for run_idx, rdir in enumerate(run_paths):
        store = RunStore(rdir)
        manifest = store.load_manifest()
        require_sha = manifest.schema_version != "1.0"
        latest = store.load_latest_results(
            require_valid_vectors=False,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        # Always use verified RunStore control-pack loader (never bypass path containment or swallow errors!)
        pack_masks: dict[int, set[str]] = {}
        if manifest.controls_pack_file:
            pack_cells = store.load_controls_pack_cells(manifest)
            if pack_cells is None:
                raise RuntimeError(
                    f"Run '{manifest.run_id}' declares controls_pack_file='{manifest.controls_pack_file}' "
                    "but controls pack could not be loaded."
                )
            for cidx, cell in pack_cells.items():
                if cell.measured_mask is not None:
                    pack_masks[cidx] = {
                        g.upper()
                        for g, m in zip(cell.genes, cell.measured_mask, strict=True)
                        if bool(m)
                    }
                else:
                    pack_masks[cidx] = {g.upper() for g in cell.genes}

        run_valid_pins: list[tuple[str, str | None, str | None]] = []
        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None or rec.status != "ok":
                continue
            val, payload = store.load_and_validate_record_vectors(
                rec, require_sha256=require_sha
            )
            if not val.is_valid or payload is None:
                skipped_invalid.append(
                    {"run_id": manifest.run_id, "item_id": rec.item_id, "error": val.error or "invalid"}
                )
                continue
            if manifest.controls_pack_file and rec.cell_idx not in pack_masks:
                raise KeyError(
                    f"cell_idx={rec.cell_idx} for item '{rec.item_id}' missing from controls pack "
                    f"'{manifest.controls_pack_file}'."
                )
            genes = payload["genes"]
            item_mask = pack_masks.get(rec.cell_idx)
            item_measured = {
                g.upper() for g in genes if (item_mask is None or g.upper() in item_mask)
            }
            if global_shared is None:
                global_shared = set(item_measured)
            else:
                global_shared &= item_measured
            run_valid_pins.append((rec.item_id, rec.vector_file, val.sha256))
        if run_valid_pins:
            valid_pins_by_run[run_idx] = run_valid_pins
        # Release per-run masks & result maps so peak memory stays bounded across runs
        pack_masks.clear()
        latest.clear()

    shared_universe = sorted(global_shared) if global_shared is not None else []
    shared_canon_map = {g: _canonicalize_symbol(g, hgnc=hgnc) for g in shared_universe}

    # Pass 2: stream one NPZ archive at a time and decode from the EXACT verified Pass-1 bytes (single read!)
    candidates: list[MatchCandidateResult] = []
    for run_idx, item_pins in valid_pins_by_run.items():
        store = RunStore(run_paths[run_idx])
        manifest = store.load_manifest()
        require_sha = manifest.schema_version != "1.0"
        latest = store.load_latest_results(
            require_valid_vectors=False,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        for item_id, pinned_vec_file, pinned_sha in item_pins:
            rec = latest.get(item_id)
            if rec is None or rec.status != "ok":
                raise RuntimeError(
                    f"Concurrent run mutation detected in '{manifest.run_id}': item '{item_id}' disappeared between match passes."
                )
            if rec.vector_file != pinned_vec_file:
                raise RuntimeError(
                    f"Concurrent run mutation detected in '{manifest.run_id}' for item '{item_id}': "
                    f"vector_file changed between match passes ({pinned_vec_file} -> {rec.vector_file})."
                )
            val2, payload2 = store.load_and_validate_record_vectors(
                rec,
                require_sha256=require_sha,
                expected_sha256=pinned_sha,
            )
            if not val2.is_valid or payload2 is None or val2.sha256 != pinned_sha:
                raise RuntimeError(
                    f"Concurrent vector file swap or corruption detected for '{item_id}' in '{manifest.run_id}': "
                    f"{val2.error or 'validation failed'} (expected SHA-256 {pinned_sha}, got {val2.sha256})."
                )
            genes = payload2["genes"]
            ctrl = payload2["ctrl_expr"].astype(np.float64)
            base = payload2["baseline"].astype(np.float64)
            pred = payload2["predicted_expr"].astype(np.float64)

            p_minus_b = pred - base
            b_minus_c = base - ctrl
            p_minus_c = pred - ctrl

            g_pos = {g.upper(): idx for idx, g in enumerate(genes)}
            if shared_universe:
                idx_arr = np.asarray([g_pos[g] for g in shared_universe], dtype=np.int64)
                pb_u = p_minus_b[idx_arr]
                bc_u = b_minus_c[idx_arr]
                pc_u = p_minus_c[idx_arr]
                g2i: dict[str, int] = {}
                for i, g in enumerate(shared_universe):
                    g2i[g] = i
                    canon = shared_canon_map[g]
                    if canon not in g2i:
                        g2i[canon] = i
            else:
                pb_u = np.array([], dtype=np.float64)
                bc_u = np.array([], dtype=np.float64)
                pc_u = np.array([], dtype=np.float64)
                g2i = {}

            up_idx = [g2i[g] for g in up_query if g in g2i]
            dn_idx = [g2i[g] for g in dn_query if g in g2i]

            rev_lin_pb = _compute_linear_reversal(pb_u, up_idx, dn_idx)
            rev_lin_bc = _compute_linear_reversal(bc_u, up_idx, dn_idx)
            rev_lin_pc = _compute_linear_reversal(pc_u, up_idx, dn_idx)
            rges_pb, rev_ks_pb = _compute_chen_rges_and_reversal(pb_u, up_idx, dn_idx)
            rges_bc, rev_ks_bc = _compute_chen_rges_and_reversal(bc_u, up_idx, dn_idx)

            matched_query_genes = {g for g in (*up_query, *dn_query) if g in g2i}
            overlap_genes = sorted(
                g for g in matched_query_genes
                if g in death_prolif_genes or _canonicalize_symbol(g, hgnc=hgnc) in death_prolif_genes
            )
            up_idx_nod = [
                g2i[g]
                for g in up_query
                if g in g2i and g not in death_prolif_genes and _canonicalize_symbol(g, hgnc=hgnc) not in death_prolif_genes
            ]
            dn_idx_nod = [
                g2i[g]
                for g in dn_query
                if g in g2i and g not in death_prolif_genes and _canonicalize_symbol(g, hgnc=hgnc) not in death_prolif_genes
            ]
            rev_lin_pb_nod = _compute_linear_reversal(pb_u, up_idx_nod, dn_idx_nod)

            death_res = score_linear_signature(shared_universe, pb_u, bc_u, death_signature)
            prolif_res = score_linear_signature(shared_universe, pb_u, bc_u, proliferation_signature)
            d_pb = death_res["score_model_increment"]
            pr_pb = prolif_res["score_model_increment"]
            if d_pb is None and pr_pb is None:
                viability_status = "coverage_unavailable"
                viability_flag = False
            elif (d_pb is not None and abs(d_pb) >= szalai_flag_threshold) or (
                pr_pb is not None and abs(pr_pb) >= szalai_flag_threshold
            ):
                viability_status = "flagged"
                viability_flag = True
            else:
                viability_status = "ok"
                viability_flag = False

            candidates.append(
                MatchCandidateResult(
                    run_id=manifest.run_id,
                    run_dir=str(store.run_dir),
                    item_id=rec.item_id,
                    label=rec.label,
                    modality=rec.modality,
                    dataset=rec.dataset,
                    cell_line=rec.cell_line,
                    cell_idx=rec.cell_idx,
                    execution_fingerprint=rec.execution_fingerprint,
                    provenance_status=rec.provenance_status,
                    n_measured_universe=len(shared_universe),
                    n_up_matched=len(up_idx),
                    n_down_matched=len(dn_idx),
                    n_up_query=len(up_query),
                    n_down_query=len(dn_query),
                    reversal_linear_p_minus_b=rev_lin_pb,
                    reversal_linear_b_minus_c=rev_lin_bc,
                    reversal_linear_p_minus_c=rev_lin_pc,
                    rges_p_minus_b=rges_pb,
                    rges_b_minus_c=rges_bc,
                    reversal_ks_p_minus_b=rev_ks_pb,
                    reversal_ks_b_minus_c=rev_ks_bc,
                    reversal_linear_p_minus_b_no_death_prolif=rev_lin_pb_nod,
                    szalai_death_p_minus_b=d_pb,
                    szalai_prolif_p_minus_b=pr_pb,
                    szalai_overlap_count=len(overlap_genes),
                    szalai_overlap_genes=overlap_genes,
                    szalai_viability_status=viability_status,
                    szalai_viability_flag=viability_flag,
                )
            )
        latest.clear()

    candidates.sort(
        key=lambda c: (
            0 if c.reversal_linear_p_minus_b is not None else 1,
            -(c.reversal_linear_p_minus_b if c.reversal_linear_p_minus_b is not None else -1e9),
            c.run_id,
            c.item_id,
        )
    )
    return {
        "signature": {
            "name": signature.name,
            "source": signature.source,
            "description": signature.description,
            "n_up_query": len(up_query),
            "n_down_query": len(dn_query),
            "dropped_contradictory_genes": sorted(both),
        },
        "shared_measured_universe_size": len(shared_universe),
        "rges_convention": "Chen et al. (2017): RGES = ES_up - ES_down (negative = stronger reversal); reversal_ks = -RGES/2 (positive = stronger reversal).",
        "n_runs": len(run_dirs),
        "n_candidates": len(candidates),
        "skipped_invalid": skipped_invalid,
        "candidates": [c.to_dict() for c in candidates],
    }
