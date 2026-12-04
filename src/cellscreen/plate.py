"""WS-6 CPU 24/96-well plate selector, Decision Dossier builder & Endpoint 6 pilot benchmark.

Runs 100% on CPU from saved ``analysis.json`` + ``vectors/*.npz``, publishing paired
``plate_plan.json`` and RFC-4180 Unicode-NFKC formula-safe ``plate_map.csv`` under lock
with a shared ``layout_sha256`` and manifest/vector digest binding.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cellscreen.analytics import (
    DEFAULT_DEATH_SIGNATURE,
    DEFAULT_PROLIFERATION_SIGNATURE,
    DEFAULT_TARGET_SIGNATURE,
    TRANSLATIONAL_READOUT_NOTE,
    LinearSignature,
    cosine_similarity_safe,
    decompose_linear_program,
)
from cellscreen.panels import (
    _compute_execution_policy_key,
    _resolve_control_cell_id,
    compute_seedless_condition_key,
)
from cellscreen.schemas import RunManifest, ScreenResultRecord
from cellscreen.store import RunStore, acquire_path_lock, compute_gene_order_sha256

PlateFormat = Literal["96-well", "24-well"]

PLATE_GEOMETRIES: dict[PlateFormat, dict[str, Any]] = {
    "96-well": {
        "rows": 8,
        "cols": 12,
        "perimeter_buffer": True,
        "perimeter_wells": 36,
        "eligible_wells": 60,
        "default_vehicle_wells": 6,
        "default_positive_control_wells": 4,
        "default_replicates": 2,
        "default_candidates": 25,
    },
    "24-well": {
        "rows": 4,
        "cols": 6,
        "perimeter_buffer": False,
        "perimeter_wells": 0,
        "eligible_wells": 24,
        "default_vehicle_wells": 4,
        "default_positive_control_wells": 2,
        "default_replicates": 2,
        "default_candidates": 9,
    },
}

FROZEN_WEIGHTS_WITH_STABILITY = (0.5, 0.2, 0.3)
FROZEN_WEIGHTS_NO_STABILITY = (0.6, 0.0, 0.4)

DEFAULT_PILOT_SPLITS = 20
DEFAULT_PILOT_BOOTSTRAP_N = 1000
DEFAULT_PILOT_SEED = 42

_CSV_FORMULA_RE = re.compile(r"^[\t\r\n ]*[=+\-@]|^[\t\r\n]")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")

PLATE_CSV_COLUMNS: tuple[str, ...] = (
    "well",
    "row",
    "col",
    "block",
    "role",
    "item_id",
    "label",
    "replicate_index",
    "well_replicate_role",
    "bio_prep_id",
    "score",
    "stability",
    "diversity_gain",
    "composite_score",
    "zero_residual",
)


def _is_valid_sha256(value: str | None) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value.strip().lower()) is not None


def spreadsheet_csv_cell(val: Any) -> str:
    """RFC-4180 + Unicode-NFKC spreadsheet-formula-safe CSV cell formatting.

    Checks NFKC-normalized prefix so full-width formula glyphs (e.g. U+FF1D '＝') are
    neutralized with a leading apostrophe while preserving the original display string.
    """
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(float(val)) if math.isfinite(float(val)) else ""
    s = str(val)
    nfkc = unicodedata.normalize("NFKC", s)
    if _CSV_FORMULA_RE.search(s) or _CSV_FORMULA_RE.search(nfkc):
        s = "'" + s
    if any(ch in s for ch in ('"', ",", "\r", "\n")):
        return '"' + s.replace('"', '""') + '"'
    return s


def _render_plate_csv_text(wells: list[dict[str, Any]]) -> str:
    lines = [",".join(spreadsheet_csv_cell(c) for c in PLATE_CSV_COLUMNS)]
    for w in wells:
        lines.append(",".join(spreadsheet_csv_cell(w.get(c)) for c in PLATE_CSV_COLUMNS))
    return "\r\n".join(lines) + "\r\n"


def compute_plate_layout_sha256(wells: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 over the exact serialized plate_map.csv content."""
    return hashlib.sha256(_render_plate_csv_text(wells).encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def _require_strict_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    return ival


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fval


@dataclass(frozen=True)
class PlateCandidate:
    """One physical perturbation candidate for WS-6 mechanism-diverse plate selection."""

    item_id: str
    label: str
    score: float
    p_minus_b: np.ndarray
    stability: float | None = None
    compound_id: str | None = None
    bio_prep_id: str | None = None
    cell_line: str | None = None
    cell_line_id: str | None = None
    measured_mask: np.ndarray | None = None
    gene_order_sha256: str | None = None
    source_item_ids: tuple[str, ...] | None = None
    metadata: dict[str, Any] | None = None


def _well_name(row_idx: int, col_idx: int) -> str:
    return f"{chr(ord('A') + row_idx)}{col_idx + 1:02d}"


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-12:
        return [0.5 for _ in values]
    return [float((v - lo) / span) for v in values]


def _select_candidates_greedy(
    candidates: list[PlateCandidate],
    n_select: int,
    *,
    weights_override: tuple[float, float, float] | None = None,
    mode: Literal["cellscreen", "top_score", "diversity_only"] = "cellscreen",
) -> tuple[list[dict[str, Any]], tuple[float, float, float], bool]:
    """Select n_select candidates with mode-specific exact sort keys and zero-residual safety."""
    if n_select <= 0:
        raise ValueError(f"n_select must be >= 1, got {n_select}.")
    if n_select > len(candidates):
        raise ValueError(
            f"Infeasible plate budget: requested {n_select} candidates but only {len(candidates)} available."
        )

    seen: set[str] = set()
    vec_len = int(candidates[0].p_minus_b.shape[0])
    ref_gene_sha = candidates[0].gene_order_sha256
    shared_mask: np.ndarray | None = None
    for idx, cand in enumerate(candidates):
        if not cand.item_id or not cand.item_id.strip():
            raise ValueError(f"candidates[{idx}].item_id must be non-empty.")
        if cand.item_id in seen:
            raise ValueError(f"Duplicate candidate item_id '{cand.item_id}'.")
        seen.add(cand.item_id)
        _require_finite_float(cand.score, f"candidates[{idx}].score")
        if cand.stability is not None:
            _require_finite_float(cand.stability, f"candidates[{idx}].stability")
        v = np.asarray(cand.p_minus_b, dtype=np.float64)
        if v.ndim != 1 or v.shape[0] != vec_len:
            raise ValueError(
                f"Candidate '{cand.item_id}' p_minus_b shape {v.shape} != expected ({vec_len},)."
            )
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Candidate '{cand.item_id}' p_minus_b contains non-finite values.")
        if (ref_gene_sha is not None or cand.gene_order_sha256 is not None) and (
            cand.gene_order_sha256 != ref_gene_sha
        ):
                raise ValueError(
                    f"Ordered gene mismatch on candidate '{cand.item_id}': "
                    f"{cand.gene_order_sha256!r} != {ref_gene_sha!r}."
                )
        if cand.measured_mask is not None:
            m = np.asarray(cand.measured_mask, dtype=np.bool_)
            if m.ndim != 1 or m.shape[0] != vec_len:
                raise ValueError(f"Candidate '{cand.item_id}' measured_mask shape mismatch {m.shape}.")
            shared_mask = m if shared_mask is None else (shared_mask & m)

    if shared_mask is not None and not np.any(shared_mask):
        raise ValueError("Shared measured gene mask across plate candidates is empty.")

    ordered = sorted(candidates, key=lambda c: c.item_id)
    has_all_stability = all(c.stability is not None for c in ordered)
    stability_fallback_used = False

    if mode == "top_score":
        weights = (1.0, 0.0, 0.0)
    elif mode == "diversity_only":
        weights = (0.0, 0.0, 1.0)
    elif weights_override is not None:
        weights = weights_override
    elif has_all_stability:
        weights = FROZEN_WEIGHTS_WITH_STABILITY
    else:
        weights = FROZEN_WEIGHTS_NO_STABILITY
        stability_fallback_used = True

    w_score, w_stab, w_div = weights
    norm_scores = _minmax_normalize([float(c.score) for c in ordered])
    norm_stabs = (
        _minmax_normalize([float(c.stability) for c in ordered])  # type: ignore[arg-type]
        if (has_all_stability and w_stab > 0.0)
        else [0.0 for _ in ordered]
    )

    unit_vecs: list[np.ndarray | None] = []
    norms: list[float] = []
    zero_flags: list[bool] = []
    for c in ordered:
        v = np.asarray(c.p_minus_b, dtype=np.float64)
        if shared_mask is not None:
            v = v[shared_mask]
        nrm = float(np.linalg.norm(v))
        norms.append(nrm)
        if nrm == 0.0 or not math.isfinite(nrm):
            unit_vecs.append(None)
            zero_flags.append(True)
        else:
            unit_vecs.append(v / nrm)
            zero_flags.append(False)

    remaining = list(range(len(ordered)))
    selected_records: list[dict[str, Any]] = []
    selected_unit_vecs: list[np.ndarray] = []

    for step in range(n_select):
        best_idx: int | None = None
        best_key: tuple[Any, ...] | None = None
        best_div = 0.0
        best_comp = 0.0

        for idx in remaining:
            if zero_flags[idx]:
                div_gain = 0.0
            elif not selected_unit_vecs:
                div_gain = 1.0 if mode == "diversity_only" else 0.0
            else:
                u = unit_vecs[idx]
                assert u is not None
                max_cos = max(float(np.clip(np.dot(u, su), -1.0, 1.0)) for su in selected_unit_vecs)
                div_gain = float(np.clip(1.0 - max(0.0, max_cos), 0.0, 1.0))

            if mode == "top_score":
                # Exact unrounded predicted score ordering, tie-break item_id asc
                comp = float(ordered[idx].score)
                cand_key: tuple[Any, ...] = (-comp, ordered[idx].item_id)
            elif mode == "diversity_only":
                # Strictly score-independent ordering and tie-break (never leaks target score)
                comp = norms[idx] if step == 0 else div_gain
                cand_key = (-comp, ordered[idx].item_id)
            else:
                comp = w_score * norm_scores[idx] + w_stab * norm_stabs[idx] + w_div * div_gain
                cand_key = (-comp, -float(ordered[idx].score), ordered[idx].item_id)

            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_idx = idx
                best_div = div_gain
                best_comp = comp

        assert best_idx is not None
        remaining.remove(best_idx)
        if unit_vecs[best_idx] is not None:
            selected_unit_vecs.append(unit_vecs[best_idx])  # type: ignore[arg-type]

        c = ordered[best_idx]
        selected_records.append(
            {
                "selection_rank": step + 1,
                "item_id": c.item_id,
                "label": c.label,
                "compound_id": c.compound_id or c.label,
                "score": float(c.score),
                "score_normalized": float(norm_scores[best_idx]),
                "stability": float(c.stability) if c.stability is not None else None,
                "stability_normalized": float(norm_stabs[best_idx]) if w_stab > 0.0 else None,
                "diversity_gain": float(best_div),
                "composite_score": float(best_comp),
                "p_minus_b_l2_norm": float(norms[best_idx]),
                "zero_residual": bool(zero_flags[best_idx]),
                "bio_prep_id": c.bio_prep_id,
                "cell_line": c.cell_line,
                "cell_line_id": c.cell_line_id,
                "source_item_ids": list(c.source_item_ids) if c.source_item_ids else [c.item_id],
            }
        )

    return selected_records, weights, stability_fallback_used


def build_plate_plan(
    candidates: list[PlateCandidate],
    *,
    plate_format: PlateFormat = "96-well",
    n_candidates: int | None = None,
    replicates: int | None = None,
    vehicle_wells: int | None = None,
    positive_control_wells: int | None = None,
    seed: int = DEFAULT_PILOT_SEED,
    vehicle_label: str = "DMSO_VEHICLE",
    positive_control_label: str = "POS_CTRL",
    run_id: str | None = None,
    dataset: str | None = None,
    signature_name: str | None = None,
    manifest_sha256: str | None = None,
    input_vector_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a randomized 96-well or 24-well validation plate plan on CPU."""
    if plate_format not in PLATE_GEOMETRIES:
        raise ValueError(f"Unsupported plate_format {plate_format!r}; choose '96-well' or '24-well'.")
    seed = _require_strict_int(seed, "seed", min_value=0)
    geom = PLATE_GEOMETRIES[plate_format]

    n_rows = int(geom["rows"])
    n_cols = int(geom["cols"])
    use_perimeter = bool(geom["perimeter_buffer"])
    n_rep = (
        _require_strict_int(replicates, "replicates", min_value=1)
        if replicates is not None
        else int(geom["default_replicates"])
    )
    n_veh = (
        _require_strict_int(vehicle_wells, "vehicle_wells", min_value=0)
        if vehicle_wells is not None
        else int(geom["default_vehicle_wells"])
    )
    n_pos = (
        _require_strict_int(positive_control_wells, "positive_control_wells", min_value=0)
        if positive_control_wells is not None
        else int(geom["default_positive_control_wells"])
    )

    perimeter_coords: list[tuple[int, int]] = []
    eligible_coords: list[tuple[int, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if use_perimeter and (r in (0, n_rows - 1) or c in (0, n_cols - 1)):
                perimeter_coords.append((r, c))
            else:
                eligible_coords.append((r, c))

    n_eligible = len(eligible_coords)
    # 1. Reserve control counts FIRST
    reserved_controls = n_veh + n_pos
    usable_wells = n_eligible - reserved_controls
    if usable_wells < n_rep:
        raise ValueError(
            f"Infeasible plate budget for {plate_format}: {n_eligible} eligible wells - "
            f"{reserved_controls} reserved controls = {usable_wells} usable wells < "
            f"{n_rep} replicates."
        )

    # Partition eligible wells into n_rep balanced spatial blocks BEFORE computing per-block candidate cap
    eligible_cols = sorted({c for _, c in eligible_coords})
    blocks: list[list[tuple[int, int]]] = [[] for _ in range(n_rep)]
    if len(eligible_cols) % n_rep == 0:
        stripe = len(eligible_cols) // n_rep
        for r, c in eligible_coords:
            col_pos = eligible_cols.index(c)
            b_idx = col_pos // stripe
            blocks[b_idx].append((r, c))
    else:
        col_major = sorted(eligible_coords, key=lambda rc: (rc[1], rc[0]))
        for pos, rc in enumerate(col_major):
            blocks[(pos * n_rep) // len(col_major)].append(rc)

    min_block_size = min(len(b) for b in blocks)
    max_candidates = min(usable_wells // n_rep, min_block_size)
    if max_candidates < 1 or not candidates:
        raise ValueError("Infeasible plate budget: no candidate capacity or empty candidate list.")

    if n_candidates is not None:
        target_n = _require_strict_int(n_candidates, "n_candidates", min_value=1)
        if target_n > max_candidates:
            raise ValueError(
                f"Infeasible plate budget for {plate_format}: requested {target_n} candidates x "
                f"{n_rep} replicates exceeds available block/usable well capacity ({max_candidates} max)."
            )
        if target_n > len(candidates):
            raise ValueError(
                f"Infeasible plate budget: requested {target_n} candidates but only "
                f"{len(candidates)} available."
            )
    else:
        target_n = min(max_candidates, len(candidates))

    selected, weights, stab_fallback = _select_candidates_greedy(
        candidates, target_n, mode="cellscreen"
    )

    # Reserve 1 slot per selected candidate in every block FIRST, then distribute controls
    # against remaining block capacities (largest remaining capacity first)
    rem_cap = [len(b) - target_n for b in blocks]
    if any(rc < 0 for rc in rem_cap) or sum(rem_cap) < reserved_controls:
        raise ValueError("Infeasible plate budget: insufficient remaining block capacity for controls.")

    veh_per_block = [0 for _ in range(n_rep)]
    pos_per_block = [0 for _ in range(n_rep)]
    for _ in range(n_veh):
        tb = max(range(n_rep), key=lambda b: (rem_cap[b], -veh_per_block[b], -b))
        veh_per_block[tb] += 1
        rem_cap[tb] -= 1
    for _ in range(n_pos):
        tb = max(range(n_rep), key=lambda b: (rem_cap[b], -pos_per_block[b], -b))
        pos_per_block[tb] += 1
        rem_cap[tb] -= 1

    rng = np.random.default_rng(seed)
    wells_layout: list[dict[str, Any]] = []
    for r, c in perimeter_coords:
        wells_layout.append(
            {
                "well": _well_name(r, c),
                "row": chr(ord("A") + r),
                "col": c + 1,
                "block": 0,
                "role": "perimeter_pbs",
                "item_id": "PBS_BUFFER",
                "label": "PBS Perimeter Buffer",
                "replicate_index": None,
                "well_replicate_role": "evaporation_buffer",
                "bio_prep_id": None,
                "score": None,
                "stability": None,
                "diversity_gain": None,
                "composite_score": None,
                "zero_residual": None,
            }
        )

    for b_idx, block_coords in enumerate(blocks):
        block_slots: list[dict[str, Any]] = []
        for vi in range(veh_per_block[b_idx]):
            block_slots.append(
                {
                    "role": "vehicle_control",
                    "item_id": f"{vehicle_label}_B{b_idx + 1}_{vi + 1}",
                    "label": vehicle_label,
                    "replicate_index": b_idx + 1,
                    "well_replicate_role": "matched_vehicle_control",
                    "bio_prep_id": None,
                    "score": None,
                    "stability": None,
                    "diversity_gain": None,
                    "composite_score": None,
                    "zero_residual": None,
                }
            )
        for pi in range(pos_per_block[b_idx]):
            block_slots.append(
                {
                    "role": "positive_control",
                    "item_id": f"{positive_control_label}_B{b_idx + 1}_{pi + 1}",
                    "label": positive_control_label,
                    "replicate_index": b_idx + 1,
                    "well_replicate_role": "positive_control",
                    "bio_prep_id": None,
                    "score": None,
                    "stability": None,
                    "diversity_gain": None,
                    "composite_score": None,
                    "zero_residual": None,
                }
            )
        for sel in selected:
            block_slots.append(
                {
                    "role": "candidate",
                    "item_id": sel["item_id"],
                    "label": sel["label"],
                    "replicate_index": b_idx + 1,
                    "well_replicate_role": "technical_well_replicate",
                    "bio_prep_id": sel["bio_prep_id"],
                    "score": sel["score"],
                    "stability": sel["stability"],
                    "diversity_gain": sel["diversity_gain"],
                    "composite_score": sel["composite_score"],
                    "zero_residual": sel["zero_residual"],
                }
            )
        while len(block_slots) < len(block_coords):
            block_slots.append(
                {
                    "role": "unused_media",
                    "item_id": "",
                    "label": "Unused Media Well",
                    "replicate_index": None,
                    "well_replicate_role": "unused",
                    "bio_prep_id": None,
                    "score": None,
                    "stability": None,
                    "diversity_gain": None,
                    "composite_score": None,
                    "zero_residual": None,
                }
            )

        perm = rng.permutation(len(block_coords))
        for slot_idx, coord_idx in enumerate(perm.tolist()):
            r, c = block_coords[coord_idx]
            slot = block_slots[slot_idx]
            wells_layout.append(
                {
                    "well": _well_name(r, c),
                    "row": chr(ord("A") + r),
                    "col": c + 1,
                    "block": b_idx + 1,
                    **slot,
                }
            )

    wells_layout.sort(key=lambda w: (w["row"], w["col"]))
    layout_sha = compute_plate_layout_sha256(wells_layout)
    distinct_bio_preps = sorted(
        {
            s["bio_prep_id"]
            for s in selected
            if isinstance(s.get("bio_prep_id"), str) and s["bio_prep_id"].strip()
        }
    )

    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "dataset": dataset,
        "signature_name": signature_name,
        "manifest_sha256": manifest_sha256,
        "input_vector_digests": dict(sorted((input_vector_digests or {}).items())),
        "layout_sha256": layout_sha,
        "plate_format": plate_format,
        "geometry": {
            "rows": n_rows,
            "cols": n_cols,
            "total_wells": n_rows * n_cols,
            "perimeter_buffer_enabled": use_perimeter,
            "perimeter_pbs_wells": len(perimeter_coords),
            "eligible_wells": n_eligible,
            "vehicle_control_wells": n_veh,
            "positive_control_wells": n_pos,
            "usable_candidate_wells": usable_wells,
            "replicates_per_candidate": n_rep,
            "selected_candidates": len(selected),
            "unused_wells": usable_wells - len(selected) * n_rep,
        },
        "randomization": {
            "seed": seed,
            "n_batch_blocks": n_rep,
            "controls_and_candidates_randomized_within_blocks": True,
        },
        "selection_weights": {
            "score": weights[0],
            "stability": weights[1],
            "diversity": weights[2],
            "stability_fallback_used": stab_fallback,
        },
        "experimental_unit_note": (
            f"Each selected candidate receives {n_rep} technical well replicates across "
            f"{n_rep} spatial plate blocks (well_replicate_role='technical_well_replicate'). "
            "Technical well replicates are NOT independent biological preparations/donors."
        ),
        "distinct_bio_prep_ids": distinct_bio_preps,
        "orthogonal_confirmation_plan": [
            TRANSLATIONAL_READOUT_NOTE,
            "Confirm top transcriptional hits with orthogonal protein/cell-surface readout and GR growth-rate viability (Hafner et al., 2016).",
            "Replicate across independent biological preparations/passages before clinical/in-vivo claims.",
        ],
        "selected_candidates": selected,
        "wells": wells_layout,
    }


def write_plate_outputs(
    plan: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Publish paired plate_plan.json and plate_map.csv atomically under lock with shared layout_sha256."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "plate_plan.json"
    csv_path = out_dir / "plate_map.csv"

    csv_text = _render_plate_csv_text(plan["wells"])
    layout_sha = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    plan_to_write = dict(plan)
    plan_to_write["layout_sha256"] = layout_sha

    with acquire_path_lock(json_path):
        _atomic_write_text(csv_path, csv_text)
        _atomic_write_text(
            json_path,
            json.dumps(plan_to_write, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    return json_path, csv_path


def verify_plate_artifacts(json_path: str | Path, csv_path: str | Path) -> tuple[bool, str | None]:
    """Verify that plate_plan.json and plate_map.csv share the exact canonical layout_sha256."""
    jp = Path(json_path)
    cp = Path(csv_path)
    if not jp.is_file() or not cp.is_file():
        return False, "Missing plate_plan.json or plate_map.csv."
    try:
        plan = json.loads(jp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"Unreadable plate_plan.json: {exc}"
    if not isinstance(plan, dict) or not isinstance(plan.get("wells"), list):
        return False, "Malformed plate_plan.json schema."
    expected_sha = plan.get("layout_sha256")
    if not _is_valid_sha256(expected_sha):
        return False, "Missing or invalid layout_sha256 in plate_plan.json."
    actual_csv_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    recomputed_sha = compute_plate_layout_sha256(plan["wells"])
    if actual_csv_sha != expected_sha or recomputed_sha != expected_sha:
        return (
            False,
            (
                f"Plate artifact mismatch: json={expected_sha[:12]}, csv={actual_csv_sha[:12]}, "
                f"wells={recomputed_sha[:12]}."
            ),
        )
    return True, None


def validate_plate_plan_for_run(
    plan: Any,
    manifest: RunManifest,
    latest_records: dict[str, ScreenResultRecord],
    *,
    manifest_sha256: str | None = None,
    csv_path: Path | None = None,
    store: RunStore | None = None,
    require_paired_csv: bool = True,
) -> tuple[bool, str | None]:
    """Validate a loaded plate_plan.json against the active run manifest, CSV, wells & NPZ bytes."""
    if not isinstance(plan, dict):
        return False, "plate_plan.json root must be a JSON object."
    pf = plan.get("plate_format")
    if not isinstance(pf, str) or pf not in PLATE_GEOMETRIES:
        return False, f"Invalid plate_format: {pf!r}."
    if not isinstance(plan.get("geometry"), dict) or not isinstance(plan.get("selected_candidates"), list):
        return False, "Malformed geometry or selected_candidates in plate_plan.json."
    wells = plan.get("wells")
    if not isinstance(wells, list) or not all(isinstance(w, dict) for w in wells):
        return False, "Malformed wells list in plate_plan.json."
    if plan.get("run_id") != manifest.run_id:
        return False, f"Stale plate_plan.json: run_id={plan.get('run_id')!r} != {manifest.run_id!r}."
    if manifest_sha256 is not None and (
        not isinstance(plan.get("manifest_sha256"), str) or plan.get("manifest_sha256") != manifest_sha256
    ):
        return False, "Stale plate_plan.json: manifest_sha256 missing or does not match current manifest.json."

    # Validate paired layout_sha256 against BOTH recomputed JSON wells AND plate_map.csv bytes
    expected_lsha = plan.get("layout_sha256")
    if not _is_valid_sha256(expected_lsha):
        return False, "Missing or invalid layout_sha256 in plate_plan.json."
    recomputed_lsha = compute_plate_layout_sha256(wells)
    if recomputed_lsha != expected_lsha:
        return False, "Corrupt plate_plan.json: wells content does not match layout_sha256."
    if csv_path is not None:
        if not csv_path.is_file():
            if require_paired_csv:
                return False, "Missing paired plate_map.csv for plate_plan.json."
        else:
            actual_csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            if actual_csv_sha != expected_lsha:
                return False, "Mismatched plate_plan.json and plate_map.csv layout_sha256."

    # Validate input_vector_digests against actual validated NPZ digests (supporting legacy v1.0 runs
    # whose ScreenResultRecord lacks vector_sha256 by hashing the live NPZ via RunStore)
    input_digests = plan.get("input_vector_digests")
    ok_ids = {iid for iid, rec in latest_records.items() if rec.status == "ok"}
    if not isinstance(input_digests, dict) or (ok_ids and not input_digests):
        return False, "Stale or unbound plate_plan.json: missing input_vector_digests."
    if set(input_digests.keys()) != ok_ids:
        return (
            False,
            f"Stale plate_plan.json: candidate input set ({len(input_digests)}) != active run items ({len(ok_ids)}).",
        )
    require_sha = manifest.schema_version != "1.0"
    for iid, expected_vsha in input_digests.items():
        rec = latest_records.get(iid)
        if rec is None or rec.status != "ok":
            return False, f"Stale plate_plan.json: missing active record for '{iid}'."
        actual_vsha = rec.vector_sha256
        if actual_vsha is None and store is not None:
            val = store.validate_record_vector(rec, require_sha256=require_sha)
            if val.is_valid:
                actual_vsha = val.sha256
        if not actual_vsha or actual_vsha != expected_vsha:
            return (
                False,
                f"Stale plate_plan.json: input publication digest changed or missing for item '{iid}'.",
            )
    return True, None


def _load_stability_store_from_json(
    path: str | Path,
) -> tuple[dict[tuple[str, str, str, str], dict[str, float]], dict[str, float]]:
    """Load per-frozen-configuration stability maps from stability JSON output.

    Returns ``(by_frozen_config, flat_fallback)`` where ``by_frozen_config`` maps
    ``(backend, checkpoint_sha256, control_cell_id, execution_policy_key)`` -> ``{cond_key/item_id: med}``.
    """
    raw = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    by_cfg: dict[tuple[str, str, str, str], dict[str, float]] = {}
    flat: dict[str, float] = {}
    if isinstance(raw, dict) and isinstance(raw.get("configurations"), list):
        for cfg in raw["configurations"]:
            if not isinstance(cfg, dict):
                continue
            fc = cfg.get("frozen_configuration") or {}
            cfg_key = (
                str(fc.get("backend") or "unknown").strip(),
                str(fc.get("checkpoint_sha256") or "unknown").strip(),
                str(fc.get("control_cell_id") or "unknown").strip(),
                str(fc.get("execution_policy_key") or "default").strip(),
            )
            t07 = cfg.get("temperature_0_7")
            if not isinstance(t07, dict):
                continue
            cfg_map = by_cfg.setdefault(cfg_key, {})
            for pc in t07.get("per_condition") or []:
                if not isinstance(pc, dict):
                    continue
                med = pc.get("median_pairwise_cos")
                if not isinstance(med, (int, float)) or isinstance(med, bool) or not math.isfinite(float(med)):
                    continue
                ck = pc.get("condition_key")
                if isinstance(ck, str) and ck.strip():
                    cfg_map[ck.strip()] = float(med)
                for iid in pc.get("item_ids") or []:
                    if isinstance(iid, str) and iid.strip():
                        cfg_map[iid.strip()] = float(med)
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[k] = float(v)
    return by_cfg, flat


_BUILTIN_SIGNATURES_BY_NAME: dict[str, LinearSignature] = {
    DEFAULT_TARGET_SIGNATURE.name: DEFAULT_TARGET_SIGNATURE,
    DEFAULT_DEATH_SIGNATURE.name: DEFAULT_DEATH_SIGNATURE,
    DEFAULT_PROLIFERATION_SIGNATURE.name: DEFAULT_PROLIFERATION_SIGNATURE,
}


def select_plate_for_run(
    run_dir: str | Path,
    *,
    plate_format: PlateFormat = "96-well",
    signature: LinearSignature | None = None,
    stability_by_item: dict[str, float] | None = None,
    stability_json_path: str | Path | None = None,
    n_candidates: int | None = None,
    replicates: int | None = None,
    vehicle_wells: int | None = None,
    positive_control_wells: int | None = None,
    seed: int = DEFAULT_PILOT_SEED,
    output_dir: str | Path | None = None,
    refresh_report: bool = True,
) -> tuple[dict[str, Any], Path, Path]:
    """Build and write paired plate_plan.json + plate_map.csv purely on CPU from a saved run.

    Aggregates multi-seed sampling repeats by physical biological condition (so one physical
    treatment consumes ONE candidate slot, never multiple slots), joins condition-level
    stability when available, verifies ordered genes and shared measured coverage, binds
    manifest and input publication digests, and refreshes an existing report.html dossier.
    """
    store = RunStore(run_dir)
    stab_by_cfg: dict[tuple[str, str, str, str], dict[str, float]] = {}
    stab_flat: dict[str, float] = {}
    if stability_json_path is not None:
        stab_by_cfg, stab_flat = _load_stability_store_from_json(stability_json_path)
    if stability_by_item is not None:
        stab_flat.update({str(k): float(v) for k, v in stability_by_item.items()})

    eff_sig = signature or DEFAULT_TARGET_SIGNATURE
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else store.run_dir

    with store.acquire_lock():
        manifest_sha = hashlib.sha256(store.manifest_path.read_bytes()).hexdigest()
        manifest = store.load_manifest()

        # Consume saved analysis.json target_signature_spec (or recognized built-in name);
        # fail explicitly on unrecognized name-only custom sidecars instead of silently substituting default!
        analysis_path = store.run_dir / "analysis.json"
        if signature is None and analysis_path.is_file():
            an_obj = json.loads(analysis_path.read_text(encoding="utf-8"))
            if isinstance(an_obj, dict):
                saved_spec = an_obj.get("target_signature_spec")
                saved_name = an_obj.get("target_signature")
                if isinstance(saved_spec, dict) and isinstance(saved_spec.get("weights"), dict):
                    eff_sig = LinearSignature(
                        name=str(saved_spec.get("name") or saved_name or DEFAULT_TARGET_SIGNATURE.name),
                        weights={str(k).upper(): float(v) for k, v in saved_spec["weights"].items()},
                    )
                elif isinstance(saved_name, str) and saved_name.strip():
                    if saved_name.strip() in _BUILTIN_SIGNATURES_BY_NAME:
                        eff_sig = _BUILTIN_SIGNATURES_BY_NAME[saved_name.strip()]
                    else:
                        raise ValueError(
                            f"Saved analysis.json references custom target_signature={saved_name!r} "
                            "without embedded target_signature_spec weights; pass an explicit signature "
                            "or regenerate analysis.json."
                        )

        eff_fps = (
            store.resolve_expected_fingerprints(manifest)
            if manifest.schema_version != "1.0"
            else None
        )
        eff_ctrls = (
            store.resolve_expected_control_digests(manifest)
            if manifest.schema_version != "1.0"
            else None
        )
        latest = store.load_latest_results(
            require_valid_vectors=True,
            expected_fingerprints=eff_fps,
            expected_control_digests=eff_ctrls,
        )
        spec_by_id = {s.item_id: s for s in manifest.perturbations}
        pack_cells = (
            store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
        )
        require_sha = manifest.schema_version != "1.0"

        # Group validated items by physical biological condition (excluding sampling seed)
        # so multi-seed repeats aggregate into ONE physical wet-lab candidate slot
        grouped_phys: dict[str, list[dict[str, Any]]] = {}
        input_vector_digests: dict[str, str] = {}
        ref_gene_sha: str | None = None

        for iid, rec in sorted(latest.items()):
            if rec.status != "ok":
                continue
            val, arrays = store.load_and_validate_record_vectors(rec, require_sha256=require_sha)
            if not val.is_valid or arrays is None:
                continue
            genes = arrays["genes"]
            gene_sha = rec.gene_order_sha256 or compute_gene_order_sha256(genes)
            if ref_gene_sha is None:
                ref_gene_sha = gene_sha
            elif gene_sha != ref_gene_sha:
                raise ValueError(
                    f"Gene order mismatch on item '{iid}': {gene_sha!r} != {ref_gene_sha!r}."
                )

            measured_mask: np.ndarray | None = None
            bio_prep_id: str | None = None
            cell_line = rec.cell_line
            cell_line_id = rec.cell_line_id
            if pack_cells is not None:
                if rec.cell_idx not in pack_cells:
                    raise ValueError(
                        f"cell_idx={rec.cell_idx} missing from controls pack in '{store.run_dir}'."
                    )
                cc = pack_cells[rec.cell_idx]
                bio_prep_id = cc.bio_prep_id
                cell_line = cell_line or cc.cell_line
                cell_line_id = cell_line_id or cc.cell_line_id
                if cc.measured_mask is not None:
                    m_set = {
                        g.upper()
                        for g, keep in zip(cc.genes, cc.measured_mask, strict=True)
                        if bool(keep)
                    }
                    measured_mask = np.asarray([g.upper() in m_set for g in genes], dtype=np.bool_)

            spec = spec_by_id.get(iid)
            if bio_prep_id is None and spec is not None:
                bp = (spec.metadata or {}).get("bio_prep_id")
                if isinstance(bp, str) and bp.strip():
                    bio_prep_id = bp.strip()

            prog = decompose_linear_program(
                arrays["ctrl_expr"],
                arrays["baseline"],
                arrays["predicted_expr"],
                genes,
                eff_sig,
                measured_mask=measured_mask,
            )
            if prog.score_model_increment is None:
                continue

            p_minus_b = (
                arrays["predicted_expr"].astype(np.float64) - arrays["baseline"].astype(np.float64)
            )
            cond_key = (
                compute_seedless_condition_key(
                    manifest.dataset,
                    spec,
                    cell_idx=rec.cell_idx,
                    control_digest=rec.control_sha256 or manifest.control_pack_sha256,
                    bio_prep_id=bio_prep_id,
                )
                if spec is not None
                else iid
            )
            cfg_key = (
                (rec.server_backend or "unknown").strip(),
                (rec.checkpoint_sha256 or "unknown").strip(),
                _resolve_control_cell_id(manifest, rec, spec, pack_cells),
                _compute_execution_policy_key(manifest, spec, rec) if spec is not None else "default",
            )
            cid = (
                str((spec.metadata or {}).get("compound_id"))
                if (spec is not None and (spec.metadata or {}).get("compound_id"))
                else (spec.drug_name if spec and spec.drug_name else rec.label)
            )
            if val.sha256:
                input_vector_digests[iid] = val.sha256
            grouped_phys.setdefault(cond_key, []).append(
                {
                    "item_id": iid,
                    "cond_key": cond_key,
                    "cfg_key": cfg_key,
                    "label": rec.label or iid,
                    "compound_id": cid,
                    "score": float(prog.score_model_increment),
                    "p_minus_b": p_minus_b,
                    "measured_mask": measured_mask,
                    "gene_order_sha256": gene_sha,
                    "bio_prep_id": bio_prep_id,
                    "cell_line": cell_line,
                    "cell_line_id": cell_line_id,
                }
            )

        candidates: list[PlateCandidate] = []
        for cond_key in sorted(grouped_phys):
            entries = sorted(grouped_phys[cond_key], key=lambda e: e["item_id"])
            rep_entry = entries[0]
            mean_score = float(np.mean([e["score"] for e in entries]))
            mean_pb = np.mean(np.stack([e["p_minus_b"] for e in entries], axis=0), axis=0)
            comb_mask: np.ndarray | None = None
            for e in entries:
                if e["measured_mask"] is not None:
                    comb_mask = (
                        e["measured_mask"]
                        if comb_mask is None
                        else (comb_mask & e["measured_mask"])
                    )
            # Join stability STRICTLY against the matching active frozen configuration (never flattened!)
            active_cfg_map = stab_by_cfg.get(rep_entry["cfg_key"], {})
            stab_val: float | None = active_cfg_map.get(cond_key)
            if stab_val is None:
                cfg_item_stabs = [active_cfg_map[e["item_id"]] for e in entries if e["item_id"] in active_cfg_map]
                if cfg_item_stabs:
                    stab_val = float(np.mean(cfg_item_stabs))
            if stab_val is None and stab_flat:
                stab_val = stab_flat.get(cond_key)
                if stab_val is None:
                    flat_item_stabs = [stab_flat[e["item_id"]] for e in entries if e["item_id"] in stab_flat]
                    if flat_item_stabs:
                        stab_val = float(np.mean(flat_item_stabs))
            if stab_val is None and len(entries) >= 2:
                pair_cos: list[float] = []
                all_valid = True
                for i in range(len(entries)):
                    for j in range(i + 1, len(entries)):
                        vi = entries[i]["p_minus_b"]
                        vj = entries[j]["p_minus_b"]
                        if comb_mask is not None:
                            vi = vi[comb_mask]
                            vj = vj[comb_mask]
                        cval = cosine_similarity_safe(vi, vj)
                        if cval is None:
                            all_valid = False
                            break
                        pair_cos.append(float(cval))
                    if not all_valid:
                        break
                if all_valid and pair_cos:
                    stab_val = float(np.median(np.asarray(pair_cos, dtype=np.float64)))

            candidates.append(
                PlateCandidate(
                    item_id=rep_entry["item_id"] if len(entries) == 1 else f"cond-{cond_key}",
                    label=rep_entry["label"],
                    score=mean_score,
                    p_minus_b=mean_pb,
                    stability=stab_val,
                    compound_id=rep_entry["compound_id"],
                    bio_prep_id=rep_entry["bio_prep_id"],
                    cell_line=rep_entry["cell_line"],
                    cell_line_id=rep_entry["cell_line_id"],
                    measured_mask=comb_mask,
                    gene_order_sha256=rep_entry["gene_order_sha256"],
                    source_item_ids=tuple(e["item_id"] for e in entries),
                )
            )

        plan = build_plate_plan(
            candidates,
            plate_format=plate_format,
            n_candidates=n_candidates,
            replicates=replicates,
            vehicle_wells=vehicle_wells,
            positive_control_wells=positive_control_wells,
            seed=seed,
            run_id=manifest.run_id,
            dataset=manifest.dataset,
            signature_name=eff_sig.name,
            manifest_sha256=manifest_sha,
            input_vector_digests=input_vector_digests,
        )
        json_path, csv_path = write_plate_outputs(plan, out_dir)

    # Refresh existing report.html dossier automatically so it never goes stale
    if refresh_report and out_dir == store.run_dir and store.report_path.is_file():
        from cellscreen.report import generate_report

        generate_report(store.run_dir)

    return plan, json_path, csv_path


# ---------------------------------------------------------------------------
# Section 4A Endpoint 6: Plate Selection Pilot Benchmark Evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PilotPoolItem:
    """One compound x dose item in the held-out SciPlex 3 pilot benchmark pool."""

    item_id: str
    compound_id: str
    label: str
    predicted_score: float
    measured_score: float
    dmso_mean: float
    dmso_sd: float
    p_minus_b: np.ndarray
    dose_um: float | None = None
    stability: float | None = None
    chembl_v34_mechanism: str | None = None
    sciplex_pathway: str | None = None
    measured_mask: np.ndarray | None = None
    gene_order_sha256: str | None = None
    server_backend: str | None = None
    server_model: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class PilotBenchmarkManifest:
    """Frozen input manifest required for Endpoint 6 scientific promotion."""

    dataset: str  # must be "sciplex"
    accession: str  # must be "GSM4150378"
    pool_sha256: str
    dmso_reference_sha256: str
    moa_table_source: str
    moa_table_sha256: str
    training_compounds_source: str
    training_compounds_sha256: str
    predictions_provenance_verified: bool = False
    canonical_splits_sha256: str | None = None


def compute_pilot_pool_sha256(pool: list[PilotPoolItem]) -> str:
    """Canonical SHA-256 binding ALL selection-driving inputs (scores, vectors, masks, stability, genes, provenance)."""
    rows: list[dict[str, Any]] = []
    for x in sorted(pool, key=lambda it: it.item_id):
        vec_bytes = np.ascontiguousarray(x.p_minus_b, dtype="<f8").tobytes()
        mask_sha = (
            hashlib.sha256(np.ascontiguousarray(x.measured_mask, dtype=np.bool_).tobytes()).hexdigest()
            if x.measured_mask is not None
            else None
        )
        rows.append(
            {
                "item_id": x.item_id,
                "compound_id": x.compound_id.strip().lower(),
                "dose_um": round(float(x.dose_um), 9) if x.dose_um is not None else None,
                "predicted_score": float(x.predicted_score),
                "measured_score": float(x.measured_score),
                "dmso_mean": float(x.dmso_mean),
                "dmso_sd": float(x.dmso_sd),
                "stability": float(x.stability) if x.stability is not None else None,
                "p_minus_b_sha256": hashlib.sha256(vec_bytes).hexdigest(),
                "p_minus_b_len": int(np.asarray(x.p_minus_b).size),
                "measured_mask_sha256": mask_sha,
                "gene_order_sha256": x.gene_order_sha256,
                "chembl_v34_mechanism": x.chembl_v34_mechanism,
                "sciplex_pathway": x.sciplex_pathway,
                "server_backend": x.server_backend,
                "server_model": x.server_model,
                "checkpoint_sha256": x.checkpoint_sha256,
            }
        )
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def compute_splits_sha256(splits: list[list[str]]) -> str:
    """Canonical SHA-256 digest of a sequence of split item_id lists."""
    norm = [sorted(str(x) for x in sp) for sp in splits]
    return hashlib.sha256(
        json.dumps(norm, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def resolve_moa_labels(
    pool: list[PilotPoolItem],
) -> tuple[dict[str, str | None], list[dict[str, Any]]]:
    """Deterministic MoA mapping preferring ChEMBL v34 primary mechanism, falling back to SciPlex."""
    moa_by_id: dict[str, str | None] = {}
    conflicts: list[dict[str, Any]] = []
    for item in sorted(pool, key=lambda x: x.item_id):
        ch = (
            item.chembl_v34_mechanism.strip()
            if isinstance(item.chembl_v34_mechanism, str) and item.chembl_v34_mechanism.strip()
            else None
        )
        sp = (
            item.sciplex_pathway.strip()
            if isinstance(item.sciplex_pathway, str) and item.sciplex_pathway.strip()
            else None
        )
        if ch is not None and sp is not None and ch.lower() != sp.lower():
            conflicts.append(
                {
                    "item_id": item.item_id,
                    "compound_id": item.compound_id,
                    "chembl_v34_mechanism": ch,
                    "sciplex_pathway": sp,
                    "chosen_source": "chembl_v34",
                    "chosen_moa": ch,
                }
            )
        moa_by_id[item.item_id] = ch if ch is not None else sp
    return moa_by_id, conflicts


def _bootstrap_relative_or_zero_fallback(
    cs_vals: np.ndarray,
    ref_vals: np.ndarray,
    *,
    min_rel_margin: float,
    zero_fallback_abs_margin: float = 0.10,
    n_bootstrap: int = DEFAULT_PILOT_BOOTSTRAP_N,
    seed: int = DEFAULT_PILOT_SEED,
) -> dict[str, Any]:
    """Evaluate relative improvement (with Endpoint 6 zero-comparator & >5% invalid draw rules)."""
    m_cs = float(np.mean(cs_vals))
    m_ref = float(np.mean(ref_vals))
    rng = np.random.default_rng(seed)
    n = cs_vals.shape[0]
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_cs = np.mean(cs_vals[idx], axis=1)
    boot_ref = np.mean(ref_vals[idx], axis=1)

    if m_ref == 0.0:
        abs_diff = float(m_cs - m_ref)
        boot_diff = boot_cs - boot_ref
        ci_low, ci_high = [float(x) for x in np.percentile(boot_diff, [2.5, 97.5])]
        passed = (abs_diff >= zero_fallback_abs_margin) and (ci_low > 0.0)
        return {
            "mode": "absolute_zero_comparator_fallback",
            "cellscreen_mean": m_cs,
            "comparator_mean": m_ref,
            "margin": abs_diff,
            "threshold": zero_fallback_abs_margin,
            "ci_95": [ci_low, ci_high],
            "invalid_bootstrap_fraction": 0.0,
            "passed": passed,
            "inconclusive": False,
        }

    rel_margin = float((m_cs - m_ref) / m_ref)
    valid_mask = boot_ref > 0.0
    invalid_frac = float(1.0 - np.mean(valid_mask))
    if invalid_frac > 0.05:
        return {
            "mode": "relative",
            "cellscreen_mean": m_cs,
            "comparator_mean": m_ref,
            "margin": rel_margin,
            "threshold": min_rel_margin,
            "ci_95": None,
            "invalid_bootstrap_fraction": invalid_frac,
            "passed": False,
            "inconclusive": True,
        }
    boot_rel = (boot_cs[valid_mask] - boot_ref[valid_mask]) / boot_ref[valid_mask]
    ci_low, ci_high = [float(x) for x in np.percentile(boot_rel, [2.5, 97.5])]
    passed = (rel_margin >= min_rel_margin) and (ci_low > 0.0)
    return {
        "mode": "relative",
        "cellscreen_mean": m_cs,
        "comparator_mean": m_ref,
        "margin": rel_margin,
        "threshold": min_rel_margin,
        "ci_95": [ci_low, ci_high],
        "invalid_bootstrap_fraction": invalid_frac,
        "passed": passed,
        "inconclusive": False,
    }


def _bootstrap_non_inferiority(
    cs_vals: np.ndarray,
    ref_vals: np.ndarray,
    *,
    min_delta: float,
    min_ci_low: float,
    zero_fallback_abs_margin: float = 0.10,
    n_bootstrap: int = DEFAULT_PILOT_BOOTSTRAP_N,
    seed: int = DEFAULT_PILOT_SEED,
) -> dict[str, Any]:
    """Non-inferiority bootstrap applying Endpoint 6 zero-comparator substitution when ref mean == 0."""
    m_cs = float(np.mean(cs_vals))
    m_ref = float(np.mean(ref_vals))
    diff = cs_vals - ref_vals
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_diff = np.mean(diff[idx], axis=1)
    ci_low, ci_high = [float(x) for x in np.percentile(boot_diff, [2.5, 97.5])]

    if m_ref == 0.0:
        # Exact Endpoint 6 rule: comparator mean == 0.0 -> substitute absolute >= +0.10 (95% CI > 0)
        passed = (mean_diff >= zero_fallback_abs_margin) and (ci_low > 0.0)
        return {
            "mode": "absolute_zero_comparator_fallback",
            "cellscreen_mean": m_cs,
            "comparator_mean": m_ref,
            "delta": mean_diff,
            "threshold_delta": zero_fallback_abs_margin,
            "threshold_ci_low": 0.0,
            "ci_95": [ci_low, ci_high],
            "passed": passed,
        }

    passed = (mean_diff >= min_delta) and (ci_low >= min_ci_low)
    return {
        "mode": "non_inferiority_absolute",
        "cellscreen_mean": m_cs,
        "comparator_mean": m_ref,
        "delta": mean_diff,
        "threshold_delta": min_delta,
        "threshold_ci_low": min_ci_low,
        "ci_95": [ci_low, ci_high],
        "passed": passed,
    }


def _generate_canonical_pilot_splits(
    sorted_ids: list[str],
    *,
    n_splits: int,
    split_fraction: float,
    k_select: int,
    seed: int,
) -> list[list[str]]:
    split_size = math.floor(float(split_fraction) * len(sorted_ids))
    if split_size < k_select:
        raise ValueError(
            f"Pool size {len(sorted_ids)} with split_fraction={split_fraction} yields "
            f"split_size={split_size} < budget k={k_select}."
        )
    split_rng = np.random.default_rng(seed)
    out: list[list[str]] = []
    for _ in range(n_splits):
        chosen = split_rng.choice(sorted_ids, size=split_size, replace=False).tolist()
        out.append(sorted(str(x) for x in chosen))
    return out


def evaluate_plate_pilot(
    pool: list[PilotPoolItem],
    *,
    plate_format: PlateFormat = "96-well",
    splits: list[list[str]] | None = None,
    n_splits: int = DEFAULT_PILOT_SPLITS,
    split_fraction: float = 0.80,
    training_compounds: set[str] | list[str] | None = None,
    training_compounds_source: str | None = None,
    benchmark_manifest: PilotBenchmarkManifest | None = None,
    n_bootstrap: int = DEFAULT_PILOT_BOOTSTRAP_N,
    seed: int = DEFAULT_PILOT_SEED,
) -> dict[str, Any]:
    """Evaluate Section 4A Endpoint 6 plate selection pilot benchmark for one plate format.

    Uses independent RNG streams for split generation and per-split random comparator draws so
    replaying splits yields bit-identical random yields. Rejects duplicate splits and requires
    a verified ``PilotBenchmarkManifest`` (SciPlex 3 ``GSM4150378``, canonical splits, verified
    training-compound overlap digest, and non-mock prediction provenance) for promotion.
    """
    if plate_format not in PLATE_GEOMETRIES:
        raise ValueError(f"Unsupported plate_format {plate_format!r}.")
    n_splits = _require_strict_int(n_splits, "n_splits", min_value=1)
    n_bootstrap = _require_strict_int(n_bootstrap, "n_bootstrap", min_value=10)
    seed = _require_strict_int(seed, "seed", min_value=0)

    k_select = int(PLATE_GEOMETRIES[plate_format]["default_candidates"])
    if not pool:
        raise ValueError("pool must be non-empty.")

    by_id: dict[str, PilotPoolItem] = {}
    pool_compounds: set[str] = set()
    seen_compound_doses: set[tuple[str, float]] = set()
    for idx, it in enumerate(pool):
        if not it.item_id or not it.item_id.strip():
            raise ValueError(f"pool[{idx}].item_id must be non-empty.")
        if it.item_id in by_id:
            raise ValueError(f"Duplicate item_id '{it.item_id}' in pilot pool.")
        if not it.compound_id or not it.compound_id.strip():
            raise ValueError(f"pool[{idx}].compound_id must be non-empty.")
        _require_finite_float(it.predicted_score, f"pool[{idx}].predicted_score")
        _require_finite_float(it.measured_score, f"pool[{idx}].measured_score")
        _require_finite_float(it.dmso_mean, f"pool[{idx}].dmso_mean")
        sd = _require_finite_float(it.dmso_sd, f"pool[{idx}].dmso_sd")
        if sd < 0.0:
            raise ValueError(f"pool[{idx}].dmso_sd must be >= 0, got {sd}.")
        cid_norm = it.compound_id.strip().lower()
        if it.dose_um is not None:
            d_val = round(_require_finite_float(it.dose_um, f"pool[{idx}].dose_um"), 9)
            if (cid_norm, d_val) in seen_compound_doses:
                raise ValueError(
                    f"Duplicate compound x dose unit ({cid_norm!r}, {d_val}) in pilot pool."
                )
            seen_compound_doses.add((cid_norm, d_val))
        by_id[it.item_id] = it
        pool_compounds.add(cid_norm)

    # 1. Compound-level training overlap verification
    overlap_compounds: list[str] = []
    eff_train_source = (
        training_compounds_source
        or (benchmark_manifest.training_compounds_source if benchmark_manifest else None)
    )
    train_norm: set[str] = set()
    if training_compounds is None or not eff_train_source or not eff_train_source.strip():
        compound_overlap_status = "unknown"
    else:
        train_norm = {str(c).strip().lower() for c in training_compounds if str(c).strip()}
        if not train_norm:
            compound_overlap_status = "unknown"
        else:
            overlap_compounds = sorted(pool_compounds & train_norm)
            compound_overlap_status = (
                "overlap_detected" if overlap_compounds else "zero_overlap_verified"
            )

    # 2. Deterministic MoA resolution & pre-scoring conflict logging
    moa_by_id, moa_conflicts = resolve_moa_labels(pool)

    # 3. Canonical split generation or verification (rejecting repeated/duplicate splits!)
    sorted_ids = sorted(by_id.keys())
    canonical_splits = _generate_canonical_pilot_splits(
        sorted_ids,
        n_splits=n_splits,
        split_fraction=split_fraction,
        k_select=k_select,
        seed=seed,
    )
    canonical_splits_sha = compute_splits_sha256(canonical_splits)

    if splits is not None:
        resolved_splits: list[list[str]] = []
        for s_idx, sp in enumerate(splits):
            if len(set(sp)) != len(sp):
                raise ValueError(f"Duplicate item_id in splits[{s_idx}].")
            missing = [iid for iid in sp if iid not in by_id]
            if missing:
                raise ValueError(f"Unknown item_id(s) in splits[{s_idx}]: {missing[:5]}.")
            if len(sp) < k_select:
                raise ValueError(
                    f"splits[{s_idx}] has {len(sp)} items < {plate_format} budget k={k_select}."
                )
            resolved_splits.append(sorted(str(x) for x in sp))
    else:
        resolved_splits = canonical_splits

    actual_splits_sha = compute_splits_sha256(resolved_splits)
    n_unique_splits = len({tuple(sp) for sp in resolved_splits})
    # Actual splits MUST match independent canonical default_rng(42) regeneration AND,
    # whenever benchmark_manifest supplies canonical_splits_sha256, agree with it too!
    splits_match_canonical = actual_splits_sha == canonical_splits_sha
    manifest_splits_mismatch = (
        benchmark_manifest is not None
        and benchmark_manifest.canonical_splits_sha256 is not None
        and benchmark_manifest.canonical_splits_sha256.strip().lower() != actual_splits_sha
    )
    if manifest_splits_mismatch:
        splits_match_canonical = False

    # 4. Evaluate all 4 selectors on each split with INDEPENDENT per-split random comparator RNG
    metrics: dict[str, dict[str, list[float]]] = {
        name: {"hit_yield": [], "moa_coverage": []}
        for name in ("cellscreen", "random", "top_score", "diversity_only")
    }
    per_split_records: list[dict[str, Any]] = []
    inconclusive_splits: list[int] = []
    weights_used: tuple[float, float, float] | None = None
    stab_fallback_any = False

    for sp_idx, sp_ids in enumerate(resolved_splits):
        sp_items = [by_id[iid] for iid in sp_ids]
        n_pool = len(sp_items)
        top15_n = math.floor(0.15 * n_pool)
        ranked_meas = sorted(sp_items, key=lambda x: (-x.measured_score, x.item_id))
        top15_ids = {x.item_id for x in ranked_meas[:top15_n]}

        confirmed_hits = {
            x.item_id
            for x in sp_items
            if (x.item_id in top15_ids) and (x.measured_score >= x.dmso_mean + 1.5 * x.dmso_sd)
        }
        pool_hit_moas = {
            moa_by_id[iid].strip().lower()
            for iid in confirmed_hits
            if moa_by_id.get(iid) is not None
        }
        moa_denom = len(pool_hit_moas)
        if moa_denom == 0:
            inconclusive_splits.append(sp_idx)
            continue

        cands = [
            PlateCandidate(
                item_id=x.item_id,
                label=x.label,
                score=x.predicted_score,
                p_minus_b=x.p_minus_b,
                stability=x.stability,
                compound_id=x.compound_id,
                measured_mask=x.measured_mask,
            )
            for x in sp_items
        ]
        cs_sel, w_used, fb_used = _select_candidates_greedy(cands, k_select, mode="cellscreen")
        weights_used = w_used
        stab_fallback_any = stab_fallback_any or fb_used
        top_sel, _, _ = _select_candidates_greedy(cands, k_select, mode="top_score")
        div_sel, _, _ = _select_candidates_greedy(cands, k_select, mode="diversity_only")

        # Independent reproducible RNG stream per split (identical on generation and replay!)
        comp_rng = np.random.default_rng(np.random.SeedSequence([seed, 100003, sp_idx]))
        rand_ids = [str(x) for x in comp_rng.choice(sp_ids, size=k_select, replace=False).tolist()]

        picks_by_method = {
            "cellscreen": [x["item_id"] for x in cs_sel],
            "random": rand_ids,
            "top_score": [x["item_id"] for x in top_sel],
            "diversity_only": [x["item_id"] for x in div_sel],
        }
        split_outcomes: dict[str, dict[str, Any]] = {}
        for mname, picked in picks_by_method.items():
            picked_hits = [iid for iid in picked if iid in confirmed_hits]
            hit_yield = float(len(picked_hits) / k_select)
            sel_moas = {
                moa_by_id[iid].strip().lower()
                for iid in picked_hits
                if moa_by_id.get(iid) is not None
            }
            moa_cov = float(len(sel_moas) / moa_denom)
            metrics[mname]["hit_yield"].append(hit_yield)
            metrics[mname]["moa_coverage"].append(moa_cov)
            split_outcomes[mname] = {
                "selected_item_ids": picked,
                "hit_yield": hit_yield,
                "moa_coverage": moa_cov,
            }
        per_split_records.append(
            {
                "split_index": sp_idx,
                "pool_size": n_pool,
                "confirmed_hits_count": len(confirmed_hits),
                "moa_pool_denominator": moa_denom,
                "split_item_ids": sp_ids,
                "outcomes": split_outcomes,
            }
        )

    if inconclusive_splits:
        return {
            "schema_version": "1.0",
            "endpoint": "4A.6_plate_selection_pilot",
            "plate_format": plate_format,
            "candidates_per_plate": k_select,
            "status": "inconclusive",
            "metric_passed": False,
            "promotion_eligible": False,
            "promotion_blockers": [
                f"moa_coverage_denominator_zero_in_{len(inconclusive_splits)}_splits"
            ],
            "compound_overlap_status": compound_overlap_status,
            "overlap_compounds": overlap_compounds,
            "n_splits_total": len(resolved_splits),
            "n_unique_splits": n_unique_splits,
            "splits_sha256": actual_splits_sha,
            "inconclusive_split_indices": inconclusive_splits,
            "moa_conflicts_count": len(moa_conflicts),
            "moa_conflicts": moa_conflicts,
            "comparisons": {},
            "per_split": per_split_records,
        }

    cs_y = np.asarray(metrics["cellscreen"]["hit_yield"], dtype=np.float64)
    cs_m = np.asarray(metrics["cellscreen"]["moa_coverage"], dtype=np.float64)
    rd_y = np.asarray(metrics["random"]["hit_yield"], dtype=np.float64)
    rd_m = np.asarray(metrics["random"]["moa_coverage"], dtype=np.float64)
    ts_y = np.asarray(metrics["top_score"]["hit_yield"], dtype=np.float64)
    ts_m = np.asarray(metrics["top_score"]["moa_coverage"], dtype=np.float64)
    dv_y = np.asarray(metrics["diversity_only"]["hit_yield"], dtype=np.float64)
    dv_m = np.asarray(metrics["diversity_only"]["moa_coverage"], dtype=np.float64)

    comparisons = {
        "vs_random_hit_yield": _bootstrap_relative_or_zero_fallback(
            cs_y, rd_y, min_rel_margin=0.10, n_bootstrap=n_bootstrap, seed=seed
        ),
        "vs_random_moa_coverage": _bootstrap_relative_or_zero_fallback(
            cs_m, rd_m, min_rel_margin=0.15, n_bootstrap=n_bootstrap, seed=seed
        ),
        "vs_top_score_moa_coverage": _bootstrap_relative_or_zero_fallback(
            cs_m, ts_m, min_rel_margin=0.15, n_bootstrap=n_bootstrap, seed=seed
        ),
        "vs_top_score_hit_yield_non_inferiority": _bootstrap_non_inferiority(
            cs_y, ts_y, min_delta=-0.03, min_ci_low=-0.05, n_bootstrap=n_bootstrap, seed=seed
        ),
        "vs_diversity_only_hit_yield": _bootstrap_relative_or_zero_fallback(
            cs_y, dv_y, min_rel_margin=0.10, n_bootstrap=n_bootstrap, seed=seed
        ),
        "vs_diversity_only_moa_coverage_non_inferiority": _bootstrap_non_inferiority(
            cs_m, dv_m, min_delta=-0.05, min_ci_low=-0.08, n_bootstrap=n_bootstrap, seed=seed
        ),
    }

    any_boot_inconclusive = any(bool(c.get("inconclusive", False)) for c in comparisons.values())
    all_comp_passed = all(bool(c["passed"]) for c in comparisons.values())

    promotion_blockers: list[str] = []
    if compound_overlap_status != "zero_overlap_verified":
        promotion_blockers.append(f"compound_overlap_status={compound_overlap_status}")
    if len(resolved_splits) != DEFAULT_PILOT_SPLITS:
        promotion_blockers.append(
            f"n_splits={len(resolved_splits)} != required {DEFAULT_PILOT_SPLITS}"
        )
    if n_unique_splits != len(resolved_splits):
        promotion_blockers.append(
            f"duplicate_splits_detected: {n_unique_splits} unique out of {len(resolved_splits)}"
        )
    if not splits_match_canonical:
        promotion_blockers.append("splits_do_not_match_canonical_default_rng42_sequence")
    if n_bootstrap != DEFAULT_PILOT_BOOTSTRAP_N or seed != DEFAULT_PILOT_SEED:
        promotion_blockers.append(
            f"non_canonical_bootstrap (got B={n_bootstrap}, seed={seed}; requires B=1000, seed=42)"
        )
    if benchmark_manifest is None:
        promotion_blockers.append(
            "missing_frozen_benchmark_manifest (promotion requires pinned SciPlex 3 GSM4150378 manifest)"
        )
    else:
        if benchmark_manifest.dataset.strip().lower() != "sciplex":
            promotion_blockers.append(f"unexpected_dataset={benchmark_manifest.dataset!r} (requires 'sciplex')")
        if benchmark_manifest.accession.strip().upper() != "GSM4150378":
            promotion_blockers.append(
                f"unexpected_accession={benchmark_manifest.accession!r} (requires 'GSM4150378')"
            )
        if not isinstance(benchmark_manifest.predictions_provenance_verified, bool) or not benchmark_manifest.predictions_provenance_verified:
            promotion_blockers.append("predictions_provenance_unverified")
        actual_pool_sha = compute_pilot_pool_sha256(pool)
        if not _is_valid_sha256(benchmark_manifest.pool_sha256) or benchmark_manifest.pool_sha256.lower() != actual_pool_sha:
            promotion_blockers.append("pool_sha256_mismatch")
        if not _is_valid_sha256(benchmark_manifest.dmso_reference_sha256):
            promotion_blockers.append("invalid_dmso_reference_sha256")
        if not benchmark_manifest.moa_table_source.strip() or not _is_valid_sha256(benchmark_manifest.moa_table_sha256):
            promotion_blockers.append("invalid_moa_table_provenance")
        if train_norm:
            train_sha = hashlib.sha256(
                json.dumps(sorted(train_norm), separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if not _is_valid_sha256(benchmark_manifest.training_compounds_sha256) or benchmark_manifest.training_compounds_sha256.lower() != train_sha:
                promotion_blockers.append("training_compounds_sha256_mismatch")
        else:
            promotion_blockers.append("missing_training_compounds_for_manifest_verification")
        if any(it.dose_um is None for it in pool):
            promotion_blockers.append("missing_dose_um_for_compound_x_dose_uniqueness")

    for cname, cres in comparisons.items():
        if not cres["passed"]:
            promotion_blockers.append(f"failed_{cname}")

    if any_boot_inconclusive:
        status = "inconclusive"
    elif all_comp_passed and compound_overlap_status == "zero_overlap_verified":
        status = "pass"
    else:
        status = "fail"

    promotion_eligible = status == "pass" and len(promotion_blockers) == 0

    return {
        "schema_version": "1.0",
        "endpoint": "4A.6_plate_selection_pilot",
        "plate_format": plate_format,
        "candidates_per_plate": k_select,
        "status": status,
        "metric_passed": all_comp_passed,
        "promotion_eligible": promotion_eligible,
        "promotion_blockers": promotion_blockers,
        "compound_overlap_status": compound_overlap_status,
        "training_compounds_source": eff_train_source,
        "overlap_compounds": overlap_compounds,
        "n_splits_total": len(resolved_splits),
        "n_unique_splits": n_unique_splits,
        "splits_sha256": actual_splits_sha,
        "splits_match_canonical": splits_match_canonical,
        "bootstrap_n": n_bootstrap,
        "bootstrap_seed": seed,
        "selection_weights": {
            "score": weights_used[0] if weights_used else None,
            "stability": weights_used[1] if weights_used else None,
            "diversity": weights_used[2] if weights_used else None,
            "stability_fallback_used": stab_fallback_any,
        },
        "moa_conflicts_count": len(moa_conflicts),
        "moa_conflicts": moa_conflicts,
        "method_means": {
            mname: {
                "hit_yield": float(np.mean(mvals["hit_yield"])),
                "moa_coverage": float(np.mean(mvals["moa_coverage"])),
            }
            for mname, mvals in metrics.items()
        },
        "comparisons": comparisons,
        "per_split": per_split_records,
    }
