"""Comprehensive Gate 4 verification suite (WS-4 Triage, WS-5 Panels/Stability/Epistasis, WS-6 Plate).

Covers Section 4A Endpoints 3, 4, 5, and 6, CLI integration, report.html context row labels
and Wet-Lab Decision Dossier validation, Unicode-NFKC CSV formula safety, and all Codex CLI
hardening invariants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.analytics import LinearSignature
from cellscreen.cli import app
from cellscreen.controls import import_controls_file
from cellscreen.epistasis import (
    EpistasisComboEvalRecord,
    NormanSplitManifest,
    analyze_run_epistasis,
    compute_interaction_contrast,
    compute_norman_manifest_sha256,
    evaluate_norman_epistasis,
    evaluate_run_norman_epistasis,
    generate_norman_epistasis_split,
    propagate_three_arm_uncertainty,
)
from cellscreen.panels import (
    StabilityObservation,
    evaluate_run_sampling_stability,
    evaluate_sampling_stability,
)
from cellscreen.plate import (
    FROZEN_WEIGHTS_WITH_STABILITY,
    PilotBenchmarkManifest,
    PilotPoolItem,
    PlateCandidate,
    _select_candidates_greedy,
    build_plate_plan,
    compute_pilot_pool_sha256,
    evaluate_plate_pilot,
    resolve_moa_labels,
    select_plate_for_run,
    verify_plate_artifacts,
    write_plate_outputs,
)
from cellscreen.report import generate_report, render_report_html
from cellscreen.schemas import (
    GenerationConfig,
    PerturbationComponent,
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
)
from cellscreen.server import compute_checkpoint_sha256
from cellscreen.store import RunStore, compute_gene_order_sha256
from cellscreen.triage import (
    TriageCalibrationItem,
    build_stage1_shortlist,
    calibrate_triage_runs,
    evaluate_short_cap_triage,
)

VALID_CKPT_SHA = "a" * 64
VALID_CKPT_SHA_B = "b" * 64
VALID_DMSO_SHA = "c" * 64
VALID_MOA_SHA = "d" * 64


def _write_validated_run(
    run_dir: Path,
    *,
    dataset: str = "tahoe",
    specs: list[PerturbationSpec],
    genes: list[str],
    ctrl: np.ndarray,
    base: np.ndarray,
    preds_by_idx: list[np.ndarray],
    completion_tokens_by_idx: list[int] | None = None,
    finish_reasons_by_idx: list[str | None] | None = None,
    max_new_tokens: int = 8192,
    temperature: float = 0.7,
    server_backend: str = "mlx",
    server_model: str = "cellgemma-e4b-q8",
    checkpoint_sha256: str = VALID_CKPT_SHA,
    cell_line: str = "A549",
    cell_line_id: str = "CVCL_0023",
    control_digest: str = "e" * 64,
    decoder_sha256: str = "f" * 64,
) -> tuple[RunStore, RunManifest]:
    manifest = RunManifest(
        run_id=run_dir.name,
        dataset=dataset,
        asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        generation=GenerationConfig(max_new_tokens=max_new_tokens, temperature=temperature),
        perturbations=specs,
    )
    store = RunStore(run_dir)
    store.init(manifest, overwrite=True)

    for idx, (spec, pred) in enumerate(zip(manifest.perturbations, preds_by_idx, strict=True)):
        eff_gen = manifest.effective_generation_for(spec)
        eff_cap = eff_gen.max_new_tokens
        comp_toks = (
            completion_tokens_by_idx[idx]
            if completion_tokens_by_idx is not None
            else min(512, eff_cap)
        )
        fr = (
            finish_reasons_by_idx[idx]
            if finish_reasons_by_idx is not None
            else ("length" if comp_toks == eff_cap else "stop")
        )
        cfg_fp = compute_config_fingerprint(manifest, spec)
        cond_sha = compute_condition_digest(manifest, spec)
        p_c = (pred - ctrl).astype(np.float32)
        p_b = (pred - base).astype(np.float32)
        rel_path = store.allocate_immutable_vector_path(spec.item_id, cfg_fp)
        rel_v, v_sha = store.save_vectors_with_digest(
            spec.item_id,
            genes=genes,
            ctrl_expr=ctrl.astype(np.float32),
            baseline=base.astype(np.float32),
            predicted_expr=pred.astype(np.float32),
            predicted_lfc=p_c,
            rel_path=rel_path,
            allow_overwrite=False,
        )
        rec = ScreenResultRecord(
            item_id=spec.item_id,
            label=spec.label,
            modality=spec.modality,
            dataset=dataset,
            cell_idx=spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx,
            cell_line=cell_line,
            cell_line_id=cell_line_id,
            expression_scale="ln_cp1543",
            status="ok",
            perturbation_text=spec.label,
            raw_text="",
            n_up=int(np.sum(p_b > 0)),
            n_down=int(np.sum(p_b < 0)),
            max_abs_lfc=float(np.max(np.abs(p_c))),
            l2_lfc=float(np.linalg.norm(p_c)),
            max_abs_model_increment=float(np.max(np.abs(p_b))),
            l2_model_increment=float(np.linalg.norm(p_b)),
            vector_file=rel_v,
            vector_sha256=v_sha,
            condition_sha256=cond_sha,
            control_sha256=spec.control_digest or control_digest,
            gene_order_sha256=compute_gene_order_sha256(genes),
            decoder_sha256=decoder_sha256,
            mean_delta_sha256="1" * 64,
            config_fingerprint=cfg_fp,
            execution_fingerprint=cfg_fp,
            effective_seed=eff_gen.seed,
            effective_temperature=eff_gen.temperature,
            effective_max_tokens=eff_cap,
            prompt_tokens=1200,
            completion_tokens=comp_toks,
            finish_reason=fr,
            at_token_cap=(comp_toks == eff_cap),
            server_backend=server_backend,
            server_model=server_model,
            checkpoint_sha256=checkpoint_sha256,
            provenance_status="recorded",
            parse_mode=manifest.effective_parse_mode(),
            collision_policy=manifest.effective_collision_policy(),
        )
        store.append_result(rec)
    return store, manifest


# ===========================================================================
# 1. Endpoint 5 (WS-4): Short-Cap Triage Calibration & shortlist.json
# ===========================================================================


def _make_passing_triage_items(
    *,
    n_per_stratum: int = 30,
    short_backend: str = "mlx",
    full_backend: str = "mlx",
    short_model: str = "cellgemma-e4b-q8",
    full_model: str = "cellgemma-e4b-q8",
    short_ckpt: str = VALID_CKPT_SHA,
    full_ckpt: str = VALID_CKPT_SHA,
) -> list[TriageCalibrationItem]:
    items: list[TriageCalibrationItem] = []
    for i in range(n_per_stratum):
        score = float(n_per_stratum - i)
        items.append(
            TriageCalibrationItem(
                item_id=f"es-{i:02d}",
                compound_id=f"CMP_ES_{i:02d}",
                short_cap_score=score + 0.01 * (i % 2),
                full_cap_score=score,
                measured_score=score,
                short_cap_tokens=900,
                full_cap_tokens=6000,
                short_server_backend=short_backend,
                full_server_backend=full_backend,
                short_server_model=short_model,
                full_server_model=full_model,
                short_checkpoint_sha256=short_ckpt,
                full_checkpoint_sha256=full_ckpt,
                short_execution_fingerprint="fp-short-2048",
                full_execution_fingerprint="fp-full-8192",
                short_policy_signature="policy-canon-v1",
                full_policy_signature="policy-canon-v1",
            )
        )
    for i in range(n_per_stratum):
        score = float(n_per_stratum - i)
        items.append(
            TriageCalibrationItem(
                item_id=f"cap-{i:02d}",
                compound_id=f"CMP_CAP_{i:02d}",
                short_cap_score=score + 0.01 * (i % 2),
                full_cap_score=score,
                measured_score=score,
                short_cap_tokens=1200,
                full_cap_tokens=8192,
                full_at_token_cap=True,
                short_server_backend=short_backend,
                full_server_backend=full_backend,
                short_server_model=short_model,
                full_server_model=full_model,
                short_checkpoint_sha256=short_ckpt,
                full_checkpoint_sha256=full_ckpt,
                short_execution_fingerprint="fp-short-2048",
                full_execution_fingerprint="fp-full-8192",
                short_policy_signature="policy-canon-v1",
                full_policy_signature="policy-canon-v1",
            )
        )
    return items


def test_endpoint5_triage_pass_mismatch_incomplete_and_shortlist_cap(tmp_path: Path) -> None:
    # 1. Clean pass across both strata with matched real checkpoint/model provenance
    items = _make_passing_triage_items(n_per_stratum=30)
    res = evaluate_short_cap_triage(items)
    assert res["status"] == "pass"
    assert res["overall_passed"] is True
    assert res["promotion_eligible"] is True
    assert res["fast_max_tokens_promoted"] is True
    assert "calibration_evidence_by_stratum" in res
    assert len(res["operational_prospective_shortlist"]) == 10
    for sname in ("early_stop", "at_cap"):
        st = res["strata"][sname]
        assert st["passed"] is True
        assert st["n"] == 30
        assert st["total_stratum_hits"] == 6
        assert st["two_pass_token_ratio"] <= 0.50
        assert st["spearman_2048_vs_8192"] >= 0.85
        assert st["top10_hit_recall"] == pytest.approx(1.0)
        assert st["rejected_hit_fraction"] == pytest.approx(0.0)
        assert len(st["rejected_sample_item_ids"]) == 15

    # 2. Cross-model / cross-checkpoint / unknown provenance / exploratory bypass ALL block promotion
    assert evaluate_short_cap_triage(
        _make_passing_triage_items(short_model="model-A", full_model="model-B")
    )["promotion_eligible"] is False
    assert evaluate_short_cap_triage(
        _make_passing_triage_items(short_ckpt=VALID_CKPT_SHA, full_ckpt=VALID_CKPT_SHA_B)
    )["promotion_eligible"] is False
    assert evaluate_short_cap_triage(
        _make_passing_triage_items(short_backend="unknown", full_backend="unknown")
    )["promotion_eligible"] is False
    assert evaluate_short_cap_triage(
        items, require_real_backend_for_promotion=False
    )["promotion_eligible"] is False

    # 3. Underpowered stratum (n=24 < 25) -> inconclusive
    inc_res = evaluate_short_cap_triage(_make_passing_triage_items(n_per_stratum=24))
    assert inc_res["status"] == "inconclusive"
    assert inc_res["promotion_eligible"] is False

    # 4. Run-pair calibration: frozen universe completeness & Stage-1 cap enforcement
    genes = ["IFIT1", "MX1", "ISG15", "STAT1"]
    sig = LinearSignature.uniform(name="MINI_IFN", genes=("IFIT1", "MX1"))
    ctrl = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    base = np.array([1.2, 1.2, 1.0, 1.0], dtype=np.float32)

    specs: list[PerturbationSpec] = []
    preds: list[np.ndarray] = []
    short_toks: list[int] = []
    full_toks: list[int] = []
    measured_map: dict[str, float] = {}
    for i in range(50):
        specs.append(
            PerturbationSpec(
                label=f"Drug_{i:02d}",
                modality="small_molecule",
                drug_name=f"Drug_{i:02d}",
                smiles="CC(=O)O",
                concentration="1 uM",
                metadata={"compound_id": f"CMP_{i:02d}"},
            )
        )
        shift = float(50 - i) * 0.05
        preds.append(base + np.array([shift, shift, 0.0, 0.0], dtype=np.float32))
        if i < 25:
            short_toks.append(500)
            full_toks.append(6000)
        else:
            short_toks.append(800)
            full_toks.append(8192)

    short_dir = tmp_path / "run-short"
    full_dir = tmp_path / "run-full"
    _, short_manifest = _write_validated_run(
        short_dir,
        specs=specs,
        genes=genes,
        ctrl=ctrl,
        base=base,
        preds_by_idx=preds,
        completion_tokens_by_idx=short_toks,
        max_new_tokens=2048,
    )
    _write_validated_run(
        full_dir,
        specs=specs,
        genes=genes,
        ctrl=ctrl,
        base=base,
        preds_by_idx=preds,
        completion_tokens_by_idx=full_toks,
        max_new_tokens=8192,
    )
    for i, sp in enumerate(short_manifest.perturbations):
        measured_map[sp.item_id] = float(50 - i)

    calib = calibrate_triage_runs(short_dir, full_dir, measured_map, signature=sig)
    assert calib["promotion_eligible"] is True
    assert Path(calib["shortlist_path"]).is_file()

    # Incomplete frozen universe (extra missing item in measured_map) blocks promotion
    incomplete_map = dict(measured_map)
    incomplete_map["missing-item-id"] = 10.0
    calib_inc = calibrate_triage_runs(short_dir, full_dir, incomplete_map, signature=sig)
    assert calib_inc["promotion_eligible"] is False
    assert "missing-item-id" in calib_inc["missing_by_source"]["short_run"]

    # build_stage1_shortlist enforces expected_short_cap (rejects full-cap 8192 run!)
    with pytest.raises(ValueError, match="uniform max_new_tokens=2048"):
        build_stage1_shortlist(full_dir, top_k=5, expected_short_cap=2048, signature=sig)
    sl = build_stage1_shortlist(
        short_dir, top_k=5, expected_short_cap=2048, signature=sig, output_path=tmp_path / "sl.json"
    )
    assert sl["triage_calibration_status"] == "uncalibrated"
    assert len(sl["shortlist"]) == 5


# ===========================================================================
# 2. Endpoint 3 (WS-5): Panels Expansion, Checkpoint Digest & Stability
# ===========================================================================


def test_ws5_panel_expansion_cli_portable_pack_exposure_and_report_labels(tmp_path: Path) -> None:
    # 1. Verify compute_checkpoint_sha256 produces deterministic 64-hex SHA-256 on checkpoint dir
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
    digest1 = compute_checkpoint_sha256(str(ckpt_dir))
    digest2 = compute_checkpoint_sha256(str(ckpt_dir))
    assert digest1 is not None and len(digest1) == 64 and digest1 == digest2

    # 2. Import portable controls pack with 2 distinct biological cells and test CLI expand-panel
    raw_pack_src = tmp_path / "controls_in.json"
    raw_pack_src.write_text(
        json.dumps(
            {
                "dataset": "tahoe",
                "genes": ["TP53", "MYC", "CDKN1A"],
                "cells": [
                    {
                        "cell_idx": 0,
                        "cell_id": "A549_prepA",
                        "cell_line": "A549",
                        "cell_line_id": "CVCL_0023",
                        "bio_prep_id": "donor-A",
                        "expression": [1.0, 1.0, 1.0],
                    },
                    {
                        "cell_idx": 1,
                        "cell_id": "MCF7_prepB",
                        "cell_line": "MCF7",
                        "cell_line_id": "CVCL_0031",
                        "bio_prep_id": "donor-B",
                        "expression": [1.5, 0.8, 1.2],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_dir = tmp_path / "base-pack-run"
    base_dir.mkdir()
    pack_out = base_dir / "controls_pack.json"
    imp_res = import_controls_file(
        raw_pack_src,
        dataset="tahoe",
        output_pack_path=pack_out,
        mean_deltas={"TP53": 0.0, "MYC": 0.0, "CDKN1A": 0.0},
    )
    pack_sha = imp_res["pack_sha256"]
    # Include numeric-string exposure_hours ("24") and cell_0 metadata to verify clean cell_idx clearing
    base_manifest = RunManifest(
        schema_version="1.0",  # verify expand-panel upgrades to current schema_version (1.1)!
        run_id="base-pack-run",
        dataset="tahoe",
        asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json",
        control_pack_sha256=pack_sha,
        perturbations=[
            PerturbationSpec(
                label="VeryLongPerturbationNameTrametinib",
                modality="small_molecule",
                drug_name="Trametinib",
                smiles="CC",
                concentration="0.5 uM",
                cell_idx=0,
                metadata={"exposure_hours": "24", "cell_line": "A549", "bio_prep_id": "donor-A"},
            )
        ],
    )
    RunStore(base_dir).init(base_manifest, overwrite=True, staged_controls_pack=pack_out)

    # Pre-create destination run WITHOUT --overwrite: rejected expansion must NOT overwrite dest pack!
    dest_dir = tmp_path / "expanded-run"
    RunStore(dest_dir).init(
        RunManifest(run_id="expanded-run", dataset="tahoe", perturbations=[]), overwrite=True
    )
    sentinel = b'{"sentinel":"untouched"}'
    (dest_dir / "controls_pack.json").write_bytes(sentinel)
    runner = CliRunner()
    rej = runner.invoke(
        app,
        ["expand-panel", str(base_dir), "--out", str(dest_dir), "--cell-indices", "0,1", "--seeds", "0,1"],
    )
    assert rej.exit_code != 0
    assert (dest_dir / "controls_pack.json").read_bytes() == sentinel

    # Now expand cleanly to a fresh destination via CLI
    fresh_dest = tmp_path / "expanded-fresh"
    ok_res = runner.invoke(
        app,
        [
            "expand-panel",
            str(base_dir),
            "--out",
            str(fresh_dest),
            "--cell-indices",
            "0,1",
            "--seeds",
            "0,1",
            "--temperature",
            "0.7",
            "--json",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    summary = json.loads(ok_res.output)
    assert summary["schema_version"] == "1.1"
    assert summary["panel_unit_type"] == "independent_biological_unit"
    assert summary["total_expanded_items"] == 4
    exp_manifest = RunStore(fresh_dest).load_manifest()
    assert exp_manifest.schema_version == "1.1"
    # Cell 1 items MUST have MCF7/donor-B metadata (never inherited A549/donor-A!)
    cell1_specs = [s for s in exp_manifest.perturbations if s.cell_idx == 1]
    assert len(cell1_specs) == 2
    assert all(s.metadata["cell_line"] == "MCF7" and s.metadata["bio_prep_id"] == "donor-B" for s in cell1_specs)

    # Verify report.py row labels preserve context suffix even for long labels
    genes = ["TP53", "MYC", "CDKN1A"]
    ctrl = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    base = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    preds = [np.array([2.0 - 0.1 * i, 0.5, 1.2], dtype=np.float32) for i in range(4)]
    rep_dir = tmp_path / "panel-report"
    _write_validated_run(
        rep_dir,
        specs=[s.model_copy(update={"control_digest": None}) for s in exp_manifest.perturbations],
        genes=genes,
        ctrl=ctrl,
        base=base,
        preds_by_idx=preds,
        temperature=0.7,
    )
    html_text = generate_report(rep_dir).read_text(encoding="utf-8")
    assert "cell #0, A549, seed=0" in html_text
    assert "cell #1, A549, seed=1" in html_text
    assert "row.display_label || row.label" in html_text


def test_endpoint3_stability_frozen_policy_t0_fault_isolation_and_ckpt_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    obs: list[StabilityObservation] = []
    for ci in range(10):
        base_dir = rng.normal(0.0, 1.0, size=64)
        for s in range(5):
            obs.append(
                StabilityObservation(
                    item_id=f"c{ci}-s{s}",
                    condition_key=f"cond-{ci:02d}",
                    seed=s,
                    temperature=0.7,
                    p_minus_b=base_dir + rng.normal(0.0, 0.15, size=64),
                    backend="mlx",
                    checkpoint_sha256=VALID_CKPT_SHA,
                    control_cell_id="tahoe:A549@" + "e" * 64,
                    server_model="cellgemma-e4b-q8",
                    execution_fingerprint="fp-valid",
                )
            )
    # Add duplicate seed in descriptive T=0.0 slice: MUST NOT crash or suppress valid T=0.7 stability_high!
    obs.append(
        StabilityObservation(
            item_id="t0-dup-1",
            condition_key="cond-00",
            seed=0,
            temperature=0.0,
            p_minus_b=np.ones(64),
            backend="mlx",
            checkpoint_sha256=VALID_CKPT_SHA,
            control_cell_id="tahoe:A549@" + "e" * 64,
            server_model="cellgemma-e4b-q8",
            execution_fingerprint="fp-valid",
        )
    )
    obs.append(
        StabilityObservation(
            item_id="t0-dup-2",
            condition_key="cond-00",
            seed=0,
            temperature=0.0,
            p_minus_b=np.ones(64),
            backend="mlx",
            checkpoint_sha256=VALID_CKPT_SHA,
            control_cell_id="tahoe:A549@" + "e" * 64,
            server_model="cellgemma-e4b-q8",
            execution_fingerprint="fp-valid",
        )
    )

    res = evaluate_sampling_stability(obs)
    assert res["all_configurations_stability_high"] is True
    cfg = res["configurations"][0]
    assert cfg["stability_high"] is True
    assert cfg["temperature_0_descriptive"]["status"] == "diagnostic_error"
    assert cfg["temperature_0_descriptive"]["gates_promotion"] is False

    # Short/invalid checkpoint ("xx") or missing execution_fingerprint MUST block stability_high!
    bad_ckpt_obs = [
        StabilityObservation(
            item_id=o.item_id,
            condition_key=o.condition_key,
            seed=o.seed,
            temperature=o.temperature,
            p_minus_b=o.p_minus_b,
            backend="mlx",
            checkpoint_sha256="xx",
            control_cell_id=o.control_cell_id,
            server_model=o.server_model,
            execution_fingerprint=o.execution_fingerprint,
        )
        for o in obs
        if o.temperature == 0.7
    ]
    assert evaluate_sampling_stability(bad_ckpt_obs)["all_configurations_stability_high"] is False

    # 10 different policies on 1 perturbation -> 10 configs of 1 condition each -> inconclusive!
    one_pert_ten_policies = [
        StabilityObservation(
            item_id=f"p{pi}-s{s}",
            condition_key="same-drug-1",
            seed=s,
            temperature=0.7,
            p_minus_b=np.ones(64) + rng.normal(0.0, 0.01, size=64),
            backend="mlx",
            checkpoint_sha256=VALID_CKPT_SHA,
            control_cell_id="tahoe:A549@" + "e" * 64,
            execution_policy_key=f"policy-{pi}",
            server_model="cellgemma-e4b-q8",
            execution_fingerprint="fp-valid",
        )
        for pi in range(10)
        for s in range(5)
    ]
    pol_res = evaluate_sampling_stability(one_pert_ten_policies)
    assert pol_res["status"] == "inconclusive"
    assert pol_res["all_configurations_stability_high"] is False

    # Run-backed stability CLI with verified --checkpoint-sha256 override path
    genes = [f"G{i}" for i in range(16)]
    ctrl = np.ones(16, dtype=np.float32)
    base = np.ones(16, dtype=np.float32)
    specs: list[PerturbationSpec] = []
    preds: list[np.ndarray] = []
    for ci in range(10):
        direction = np.zeros(16, dtype=np.float32)
        direction[ci % 16] = 2.0
        direction[(ci + 1) % 16] = -1.5
        for s in range(5):
            specs.append(
                PerturbationSpec(
                    label=f"Drug_{ci}",
                    modality="small_molecule",
                    drug_name=f"Drug_{ci}",
                    smiles="CC",
                    concentration="1 uM",
                    seed=s,
                )
            )
            preds.append(base + direction + rng.normal(0.0, 0.05, size=16).astype(np.float32))
    stab_dir = tmp_path / "stab-run"
    _write_validated_run(stab_dir, specs=specs, genes=genes, ctrl=ctrl, base=base, preds_by_idx=preds)
    run_res = evaluate_run_sampling_stability(stab_dir)
    assert run_res["all_configurations_stability_high"] is True
    cli_out = CliRunner().invoke(app, ["stability", str(stab_dir), "--json"])
    assert cli_out.exit_code == 0, cli_out.output
    assert json.loads(cli_out.output)["all_configurations_stability_high"] is True


# ===========================================================================
# 3. Endpoint 4 (WS-5): Signed Epistasis, Replicate Validation & Norman Split
# ===========================================================================


def test_ws5_epistasis_algebra_preaverage_zero_floor_cap_reconcile_and_quadruple_match(tmp_path: Path) -> None:
    genes = ["G1", "G2", "G3", "G4"]
    ctrl = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    base = np.array([0.5, 1.5, 2.5, 2.0], dtype=np.float64)

    # 1. Prior-only cancellation & additive zero check
    prior_only = compute_interaction_contrast(genes, ctrl, base, base, base, base)
    assert np.allclose(prior_only["delta_raw"], ctrl - base)
    assert np.allclose(prior_only["delta_corrected"], 0.0)

    # 2. Pre-average zero-floor detection: rep 1 hits 0.0 on G2, rep 2 is 2.0 (mean=1.0 > 0) -> STILL FLAGGED!
    y_a_reps = np.array([[0.5, 0.0, 2.5, 2.0], [0.5, 2.0, 2.5, 2.0]])
    y_b_reps = np.array([[0.5, 1.5, 2.5, 2.0], [0.5, 1.5, 2.5, 2.0]])
    y_ab_reps = np.array([[0.5, 1.5, 2.5, 2.0], [0.5, 1.5, 2.5, 2.0]])
    inter = compute_interaction_contrast(
        genes,
        ctrl,
        base,
        np.mean(y_a_reps, axis=0),
        np.mean(y_b_reps, axis=0),
        np.mean(y_ab_reps, axis=0),
        y_a_reps=y_a_reps,
        y_b_reps=y_b_reps,
        y_ab_reps=y_ab_reps,
        r_a_reps=y_a_reps - base,
        r_b_reps=y_b_reps - base,
        r_ab_reps=y_ab_reps - base,
        arm_meta={
            # Token count == cap MUST override stale at_token_cap=False!
            "A": {"at_token_cap": False, "completion_tokens": 8192, "effective_max_new_tokens": 8192, "finish_reason": None},
            "B": {"at_token_cap": False, "completion_tokens": 500, "effective_max_new_tokens": 8192, "finish_reason": "stop"},
            "AB": {"at_token_cap": None, "completion_tokens": None, "effective_max_new_tokens": 8192, "finish_reason": None},
        },
    )
    s = inter["summary"]
    assert s["zero_floor_flags"]["computed_before_replicate_averaging"] is True
    assert s["zero_floor_flags"]["arm_A_clamped_from_positive_baseline_count"] == 1
    assert s["arm_token_cap_flags"]["A"]["at_token_cap"] is True
    assert s["arm_token_cap_flags"]["A"]["finish_reason"] == "unknown"
    assert s["arm_token_cap_flags"]["AB"]["at_token_cap"] is None
    assert s["any_arm_cap_evidence_unknown"] is True

    # Invalid replicate design disables SE
    inv_u = propagate_three_arm_uncertainty(
        y_a_reps - base, y_b_reps - base, y_ab_reps - base, replicate_design_valid=False
    )
    assert inv_u["available"] is False and inv_u["se_vector"] is None

    # 3. Vehicle mismatch rejected in analyze_run_epistasis
    spec_a = PerturbationSpec(
        label="DrugA", modality="small_molecule", drug_name="DrugA", smiles="CC", concentration="500 nM",
        metadata={"exposure_hours": 24, "vehicle": "DMSO"},
    )
    spec_b = PerturbationSpec(
        label="DrugB", modality="small_molecule", drug_name="DrugB", smiles="CCC", concentration="1 uM",
        metadata={"exposure_hours": 24, "vehicle": "DMSO"},
    )
    spec_ab_ok = PerturbationSpec(
        item_id="ab-dmso",
        label="AB_DMSO", modality="combinatorial",
        components=[
            PerturbationComponent(modality="small_molecule", drug_name="DrugA", smiles="CC", concentration="0.5 uM"),
            PerturbationComponent(modality="small_molecule", drug_name="DrugB", smiles="CCC", concentration="1 uM"),
        ],
        metadata={"exposure_hours": 24, "vehicle": "DMSO"},
    )
    spec_ab_bad_veh = PerturbationSpec(
        item_id="ab-pbs",
        label="AB_PBS", modality="combinatorial",
        components=[
            PerturbationComponent(modality="small_molecule", drug_name="DrugA", smiles="CC", concentration="0.5 uM"),
            PerturbationComponent(modality="small_molecule", drug_name="DrugB", smiles="CCC", concentration="1 uM"),
        ],
        metadata={"exposure_hours": 24, "vehicle": "PBS"},
    )
    epi_dir = tmp_path / "epi-veh"
    _write_validated_run(
        epi_dir,
        specs=[spec_a, spec_b, spec_ab_ok, spec_ab_bad_veh],
        genes=genes,
        ctrl=ctrl.astype(np.float32),
        base=base.astype(np.float32),
        preds_by_idx=[base.astype(np.float32)] * 4,
    )
    epi_rep = analyze_run_epistasis(epi_dir)
    assert epi_rep["n_matched_combinations"] == 1
    assert epi_rep["n_unmatched_combinations"] == 1
    assert epi_rep["unmatched_combinations"][0]["label"] == "AB_PBS"


def test_endpoint4_norman_frozen_manifest_nan_guard_and_run_to_truth(tmp_path: Path) -> None:
    singles = [f"GENE{i:02d}" for i in range(20)]
    all_pairs = [(singles[i], singles[j]) for i in range(20) for j in range(i + 1, 20)]
    split1 = generate_norman_epistasis_split(singles, all_pairs)
    expected_subset = list(split1["seen1"][:12]) + list(split1["seen2"])
    # Create frozen NormanSplitManifest over all 20 singles and exact expected combos
    m_sha = compute_norman_manifest_sha256(singles, expected_subset)
    frozen_manifest = NormanSplitManifest(
        unique_singles=tuple(singles),
        expected_combos=tuple(expected_subset),
        manifest_sha256=m_sha,
        provenance_verified=True,
    )

    rng = np.random.default_rng(7)
    records: list[EpistasisComboEvalRecord] = []
    for idx, (g1, g2) in enumerate(expected_subset):
        dm = np.zeros(40, dtype=np.float64)
        dm[:20] = rng.normal(0.0, 1.0, size=20)
        dp = 0.7 * dm + rng.normal(0.0, 0.25, size=40)
        dp[20:] = 0.0
        records.append(
            EpistasisComboEvalRecord(
                combo_id=f"c-{idx:02d}",
                gene_a=g1,
                gene_b=g2,
                delta_pred=dp,
                delta_meas=dm,
                arm_a_at_token_cap=False,
                arm_b_at_token_cap=False,
                arm_ab_at_token_cap=False,
                server_backend="mlx",
                server_model="cellgemma-e4b-q8",
                checkpoint_sha256=VALID_CKPT_SHA,
                execution_fingerprint="fp-norman",
            )
        )

    # 1. With verified frozen manifest + real provenance -> promoted!
    res = evaluate_norman_epistasis(records, split_manifest=frozen_manifest)
    assert res["status"] == "pass"
    assert res["promotion_eligible"] is True
    assert res["disposition"] == "promoted"

    # 2. Without frozen manifest (caller-supplied heldout_singles) -> ALWAYS exploratory_only!
    expl = evaluate_norman_epistasis(records, heldout_singles=split1["heldout_singles"])
    assert expl["overall_metric_passed"] is True
    assert expl["promotion_eligible"] is False
    assert expl["disposition"] == "exploratory_only"

    # 3. Dropping 2 expected combos from seen2 -> missing expected combos block promotion & mark inconclusive!
    missing_res = evaluate_norman_epistasis(records[:-2], split_manifest=frozen_manifest)
    assert missing_res["subgroups"]["seen2"]["status"] == "inconclusive"
    assert missing_res["subgroups"]["seen2"]["n_missing_expected_combos"] == 2
    assert missing_res["disposition"] == "exploratory_only"

    # 4. NaN min_valid_rate MUST raise ValueError (never bypass checks!)
    with pytest.raises(ValueError, match="finite"):
        evaluate_norman_epistasis(records, split_manifest=frozen_manifest, min_valid_rate=float("nan"))

    # 5. Missing cap flag (None) cannot pass as False!
    unknown_cap_recs = [
        EpistasisComboEvalRecord(
            combo_id=r.combo_id,
            gene_a=r.gene_a,
            gene_b=r.gene_b,
            delta_pred=r.delta_pred,
            delta_meas=r.delta_meas,
            arm_a_at_token_cap=None,  # unknown!
            arm_b_at_token_cap=False,
            arm_ab_at_token_cap=False,
            server_backend="mlx",
            server_model="cellgemma-e4b-q8",
            checkpoint_sha256=VALID_CKPT_SHA,
            execution_fingerprint="fp-norman",
        )
        for r in records
    ]
    unk_res = evaluate_norman_epistasis(unknown_cap_recs, split_manifest=frozen_manifest)
    assert unk_res["subgroups"]["seen1"]["n_excluded_unknown_cap_evidence"] == 12
    assert unk_res["disposition"] == "exploratory_only"

    # 6. End-to-end reproducible run-to-truth evaluate_run_norman_epistasis
    genes = [f"T{i:02d}" for i in range(20)]
    ctrl = np.ones(20, dtype=np.float32)
    base = np.ones(20, dtype=np.float32)
    small_singles = sorted({g for pair in expected_subset[:2] for g in pair})
    run_specs: list[PerturbationSpec] = []
    run_preds: list[np.ndarray] = []
    for g in small_singles:
        run_specs.append(PerturbationSpec(label=f"{g} act", modality="crispr", gene=g))
        run_preds.append(base + 0.1)
    truth_arms: dict[tuple[str, str], dict[str, object]] = {}
    for g1, g2 in expected_subset[:2]:
        run_specs.append(
            PerturbationSpec(
                label=f"{g1}+{g2}",
                modality="combinatorial",
                components=[
                    PerturbationComponent(modality="crispr", gene=g1),
                    PerturbationComponent(modality="crispr", gene=g2),
                ],
            )
        )
        delta_vec = np.linspace(-1.0, 1.0, 20, dtype=np.float32)
        run_preds.append(base + 0.2 + delta_vec)
        truth_arms[(g1, g2)] = {
            "genes": genes,
            "c_meas": ctrl.tolist(),
            "y_meas_A": (ctrl + 0.1).tolist(),
            "y_meas_B": (ctrl + 0.1).tolist(),
            "y_meas_AB": (ctrl + 0.2 + delta_vec).tolist(),
        }
    nrun = tmp_path / "norman-eval-run"
    _write_validated_run(
        nrun,
        dataset="norman",
        specs=run_specs,
        genes=genes,
        ctrl=ctrl,
        base=base,
        preds_by_idx=run_preds,
    )
    r2t = evaluate_run_norman_epistasis(nrun, truth_arms, heldout_singles=split1["heldout_singles"])
    assert r2t["subgroups"]["seen1"]["n_valid_combos"] == 2
    assert r2t["subgroups"]["seen1"]["mean_pearson"] == pytest.approx(1.0)
    assert r2t["disposition"] == "exploratory_only"


# ===========================================================================
# 4. Endpoint 6 (WS-6): CPU 96/24-Well Plate Selector, Integrity & Pilot
# ===========================================================================


def test_ws6_plate_geometry_blocks_nfkc_csv_aggregation_and_stale_dossier(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    cands: list[PlateCandidate] = []
    for i in range(30):
        vec = np.zeros(32, dtype=np.float64) if i == 29 else rng.normal(0.0, 1.0, size=32)
        # Include full-width Unicode equals U+FF1D ('＝') AND <script> XSS
        lbl = "\uff1dSUM(A1)<script>alert(1)</script>" if i == 0 else f"Drug_{i:02d}"
        cands.append(
            PlateCandidate(
                item_id=f"item-{i:02d}",
                label=lbl,
                score=float(30 - i),
                p_minus_b=vec,
                stability=0.85 + 0.002 * i,
                bio_prep_id="prep-A",
            )
        )

    # 1. 96-well geometry & block randomization of controls
    plan96 = build_plate_plan(cands, plate_format="96-well", seed=42)
    assert plan96["geometry"]["perimeter_pbs_wells"] == 36
    assert plan96["geometry"]["selected_candidates"] == 25
    assert plan96["selection_weights"]["score"] == FROZEN_WEIGHTS_WITH_STABILITY[0]

    # 2. Capacity-aware control distribution: 24-well with 3 candidates x 7 reps + 2 vehicle = 23 <= 24!
    plan_tight = build_plate_plan(
        cands[:5],
        plate_format="24-well",
        n_candidates=3,
        replicates=7,
        vehicle_wells=2,
        positive_control_wells=0,
        seed=42,
    )
    assert plan_tight["geometry"]["selected_candidates"] == 3
    assert sum(1 for w in plan_tight["wells"] if w["role"] == "vehicle_control") == 2

    # 3. diversity_only MUST break ties score-independently (never leaking target score!)
    ident_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tie_cands = [
        PlateCandidate(item_id="cand-a", label="A", score=1.0, p_minus_b=ident_vec),
        PlateCandidate(item_id="cand-b", label="B", score=999.0, p_minus_b=ident_vec),
        PlateCandidate(item_id="cand-c", label="C", score=500.0, p_minus_b=ident_vec),
    ]
    div_sel, _, _ = _select_candidates_greedy(tie_cands, 2, mode="diversity_only")
    assert [x["item_id"] for x in div_sel] == ["cand-a", "cand-b"]

    # 4. Unicode-NFKC CSV formula neutralization & shared layout_sha256 verification
    jpath, cpath = write_plate_outputs(plan96, tmp_path / "plate-out")
    ok_pair, err_pair = verify_plate_artifacts(jpath, cpath)
    assert ok_pair is True and err_pair is None
    csv_text = cpath.read_text(encoding="utf-8")
    assert "'\uff1dSUM(A1)" in csv_text

    # 5. Multi-seed physical treatment aggregation & auto-refresh + stale dossier rejection
    genes = ["IFIT1", "MX1", "ISG15", "STAT1"]
    ctrl = np.ones(4, dtype=np.float32)
    base = np.ones(4, dtype=np.float32)
    # 5 physical drugs x 2 seeds each = 10 records -> MUST aggregate into 5 physical candidates with stability!
    specs: list[PerturbationSpec] = []
    preds: list[np.ndarray] = []
    for d in range(5):
        for s in (0, 1):
            specs.append(
                PerturbationSpec(
                    label=f"PhysDrug_{d}",
                    modality="small_molecule",
                    drug_name=f"PhysDrug_{d}",
                    smiles="CC",
                    concentration="1 uM",
                    seed=s,
                )
            )
            preds.append(
                base + np.array([float(5 - d) * 0.3 + 0.01 * s, float(d % 2) * 0.2, 0.1, 0.0], dtype=np.float32)
            )
    run_dir = tmp_path / "agg-plate-run"
    _write_validated_run(run_dir, specs=specs, genes=genes, ctrl=ctrl, base=base, preds_by_idx=preds)
    # Generate initial report BEFORE plate so select_plate_for_run auto-refreshes it
    rep_path = generate_report(run_dir)
    assert "Wet-Lab Decision Dossier" not in rep_path.read_text(encoding="utf-8")

    sig = LinearSignature.uniform(name="MINI_IFN", genes=("IFIT1", "MX1"))
    plan_run, pj, _ = select_plate_for_run(run_dir, plate_format="24-well", signature=sig)
    assert plan_run["geometry"]["selected_candidates"] == 5  # aggregated from 10 seeded rows!
    assert plan_run["selection_weights"]["stability_fallback_used"] is False  # stability computed across seeds!
    assert plan_run["selection_weights"]["score"] == FROZEN_WEIGHTS_WITH_STABILITY[0]
    refreshed_html = rep_path.read_text(encoding="utf-8")
    assert "Wet-Lab Decision Dossier (24-well)" in refreshed_html
    assert 'normalize("NFKC")' in refreshed_html

    # Corrupt/stale plate_plan.json (wrong run_id) -> report shows explicit stale warning without crashing!
    stale_obj = json.loads(pj.read_text(encoding="utf-8"))
    stale_obj["run_id"] = "different-run"
    pj.write_text(json.dumps(stale_obj), encoding="utf-8")
    stale_html = generate_report(run_dir).read_text(encoding="utf-8")
    assert "Wet-Lab Decision Dossier (Unavailable / Stale)" in stale_html
    assert "Stale plate_plan.json" in stale_html

    # Malformed nested fields never crash render_report_html
    malformed_html = render_report_html(
        RunStore(run_dir).load_manifest(),
        [],
        plate_plan={"plate_format": "24-well", "geometry": {"selected_candidates": "bad"}, "selected_candidates": ["not-dict"]},
    )
    assert "Wet-Lab Decision Dossier (24-well)" in malformed_html


def test_endpoint6_plate_pilot_manifest_replay_duplicate_splits_and_zero_ref() -> None:
    rng = np.random.default_rng(2026)
    dim = 48
    moa_bases = [np.zeros(dim, dtype=np.float64) for _ in range(6)]
    for m in range(6):
        moa_bases[m][m * 4 : (m + 1) * 4] = 3.0

    pool: list[PilotPoolItem] = []
    idx = 0
    for m in range(6):
        for r in range(3):
            vec = moa_bases[m] + rng.normal(0.0, 0.05, size=dim)
            pred_s = (9.6 + 0.1 * r) if m == 0 else (8.6 - 0.05 * m + 0.01 * r)
            ch_moa = f"MoA_{m}" if not (m == 5 and r == 2) else None
            sp_moa = f"SciPlex_Conflict_{m}" if (m == 0 and r == 0) else f"MoA_{m}"
            pool.append(
                PilotPoolItem(
                    item_id=f"hit-{idx:03d}",
                    compound_id=f"UNSEEN_HIT_{idx:03d}",
                    label=f"Hit_{idx:03d}",
                    predicted_score=pred_s,
                    measured_score=5.0 + 0.05 * m + 0.01 * r,
                    dmso_mean=0.0,
                    dmso_sd=1.0,
                    p_minus_b=vec,
                    dose_um=1.0,
                    stability=0.90,
                    chembl_v34_mechanism=ch_moa,
                    sciplex_pathway=sp_moa,
                )
            )
            idx += 1
    for d in range(12):
        pool.append(
            PilotPoolItem(
                item_id=f"decoy-{d:03d}",
                compound_id=f"UNSEEN_DECOY_{d:03d}",
                label=f"Decoy_{d:03d}",
                predicted_score=9.1 + 0.03 * d,
                measured_score=0.5,
                dmso_mean=0.0,
                dmso_sd=1.0,
                p_minus_b=moa_bases[0] + rng.normal(0.0, 0.05, size=dim),
                dose_um=1.0,
                stability=0.88,
                chembl_v34_mechanism="MoA_0",
                sciplex_pathway="MoA_0",
            )
        )
    for n in range(90):
        vec = np.zeros(dim, dtype=np.float64)
        vec[24 + (n % 24)] = 4.0 + 0.01 * n
        vec += rng.normal(0.0, 0.1, size=dim)
        pool.append(
            PilotPoolItem(
                item_id=f"nonhit-{n:03d}",
                compound_id=f"UNSEEN_BG_{n:03d}",
                label=f"BG_{n:03d}",
                predicted_score=1.0 + 0.01 * (n % 10),
                measured_score=0.1,
                dmso_mean=0.0,
                dmso_sd=1.0,
                p_minus_b=vec,
                dose_um=1.0,
                stability=0.50,
                chembl_v34_mechanism=f"BG_MoA_{n % 10}",
                sciplex_pathway=f"BG_MoA_{n % 10}",
            )
        )

    moa_map, conflicts = resolve_moa_labels(pool)
    assert moa_map["hit-000"] == "MoA_0" and moa_map["hit-017"] == "MoA_5"
    assert len(conflicts) == 1

    train_set = {"TRAIN_DRUG_A", "TRAIN_DRUG_B"}
    # 1. Synthetic pool WITHOUT frozen benchmark manifest -> metric_passed=True, promotion_eligible=False!
    res_syn = evaluate_plate_pilot(
        pool,
        plate_format="24-well",
        training_compounds=train_set,
        training_compounds_source="synthetic_label",
    )
    assert res_syn["metric_passed"] is True
    assert res_syn["promotion_eligible"] is False
    assert any("missing_frozen_benchmark_manifest" in b for b in res_syn["promotion_blockers"])

    # 2. Replaying the exact same 20 generated splits produces BIT-IDENTICAL random yields!
    saved_splits = [sp["split_item_ids"] for sp in res_syn["per_split"]]
    res_replay = evaluate_plate_pilot(
        pool,
        plate_format="24-well",
        splits=saved_splits,
        training_compounds=train_set,
        training_compounds_source="synthetic_label",
    )
    assert res_replay["method_means"]["random"]["hit_yield"] == res_syn["method_means"]["random"]["hit_yield"]
    assert res_replay["method_means"]["random"]["moa_coverage"] == res_syn["method_means"]["random"]["moa_coverage"]

    # 3. Verified frozen PilotBenchmarkManifest unlocks promotion_eligible=True
    train_sha = hashlib.sha256(
        json.dumps(sorted(c.lower() for c in train_set), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    verified_manifest = PilotBenchmarkManifest(
        dataset="sciplex",
        accession="GSM4150378",
        pool_sha256=compute_pilot_pool_sha256(pool),
        dmso_reference_sha256=VALID_DMSO_SHA,
        moa_table_source="ChEMBL_v34+SciPlex3",
        moa_table_sha256=VALID_MOA_SHA,
        training_compounds_source="cellgemma_training_manifest_v1",
        training_compounds_sha256=train_sha,
        predictions_provenance_verified=True,
    )
    res_verified = evaluate_plate_pilot(
        pool,
        plate_format="24-well",
        training_compounds=train_set,
        benchmark_manifest=verified_manifest,
    )
    assert res_verified["promotion_eligible"] is True

    # 4. Repeating ONE favorable split 20 times MUST block promotion!
    dup_splits = [saved_splits[0]] * 20
    res_dup = evaluate_plate_pilot(
        pool,
        plate_format="24-well",
        splits=dup_splits,
        training_compounds=train_set,
        benchmark_manifest=verified_manifest,
    )
    assert res_dup["promotion_eligible"] is False
    assert any("duplicate_splits_detected" in b for b in res_dup["promotion_blockers"])

    # 5. Non-inferiority with comparator mean == 0.0 fails when both means are 0.0
    from cellscreen.plate import _bootstrap_non_inferiority

    zero_ni = _bootstrap_non_inferiority(
        np.zeros(20), np.zeros(20), min_delta=-0.03, min_ci_low=-0.05
    )
    assert zero_ni["mode"] == "absolute_zero_comparator_fallback"
    assert zero_ni["passed"] is False


def test_codex_round2_regressions_all_13_invariants(tmp_path: Path) -> None:
    """Explicit regression coverage for all 13 findings from Codex CLI Gate 4 Round 2 audit."""
    from cellscreen.epistasis import _merge_arm_cap_strict
    from cellscreen.panels import compute_seedless_condition_key
    from cellscreen.plate import compute_splits_sha256, validate_plate_plan_for_run

    # #1. Same-size weight value change in .safetensors MUST alter compute_checkpoint_sha256
    ckpt = tmp_path / "ckpt-weights"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    prefix = len(header).to_bytes(8, "little") + header
    (ckpt / "model.safetensors").write_bytes(prefix + np.float32(1.0).tobytes())
    sha_v1 = compute_checkpoint_sha256(str(ckpt))
    (ckpt / "model.safetensors").write_bytes(prefix + np.float32(2.0).tobytes())
    sha_v2 = compute_checkpoint_sha256(str(ckpt))
    assert sha_v1 is not None and sha_v2 is not None and sha_v1 != sha_v2

    # #3. Descriptive-only T=0.0 config under different policy MUST NOT turn passing T=0.7 into inconclusive
    rng = np.random.default_rng(7)
    obs = [
        StabilityObservation(
            item_id=f"c{ci}-s{s}",
            condition_key=f"cond-{ci:02d}",
            seed=s,
            temperature=0.7,
            p_minus_b=np.ones(16) * (ci + 1) + rng.normal(0.0, 0.02, size=16),
            backend="mlx",
            checkpoint_sha256=VALID_CKPT_SHA,
            control_cell_id="tahoe:cell_0@" + "e" * 64,
            execution_policy_key="pol-gate",
            server_model="cellgemma-e4b-q8",
            execution_fingerprint="fp-ok",
        )
        for ci in range(10)
        for s in range(5)
    ]
    obs.append(
        StabilityObservation(
            item_id="t0-only-other-policy",
            condition_key="cond-00",
            seed=0,
            temperature=0.0,
            p_minus_b=np.ones(16),
            backend="mlx",
            checkpoint_sha256=VALID_CKPT_SHA,
            control_cell_id="tahoe:cell_0@" + "e" * 64,
            execution_policy_key="pol-other-t0",
            server_model="cellgemma-e4b-q8",
            execution_fingerprint="fp-t0",
        )
    )
    stab_rep = evaluate_sampling_stability(obs)
    assert stab_rep["all_configurations_stability_high"] is True
    assert stab_rep["n_descriptive_only_configurations"] == 1

    # #4. Merged arm cap with [500, None] MUST keep completion_tokens=None and at_token_cap=None
    merged = _merge_arm_cap_strict(
        [
            {"meta": {"at_token_cap": False, "completion_tokens": 500, "effective_max_new_tokens": 8192, "finish_reason": "stop"}},
            {"meta": {"at_token_cap": None, "completion_tokens": None, "effective_max_new_tokens": 8192, "finish_reason": None}},
        ]
    )
    assert merged["at_token_cap"] is None
    assert merged["completion_tokens"] is None

    # #5 & #6. Norman source_accession validation + 11/12 (91.67% >= 90%) missing 1 expected combo passes!
    singles = [f"G{i:02d}" for i in range(20)]
    all_pairs = [(singles[i], singles[j]) for i in range(20) for j in range(i + 1, 20)]
    sp = generate_norman_epistasis_split(singles, all_pairs)
    expected_subset = list(sp["seen1"][:12]) + list(sp["seen2"])
    bad_src_sha = compute_norman_manifest_sha256(singles, expected_subset, source_accession="unrelated-source")
    bad_src_manifest = NormanSplitManifest(
        unique_singles=tuple(singles),
        expected_combos=tuple(expected_subset),
        manifest_sha256=bad_src_sha,
        source_accession="unrelated-source",
        provenance_verified=True,
    )
    good_src_sha = compute_norman_manifest_sha256(singles, expected_subset, source_accession="Norman2019")
    good_src_manifest = NormanSplitManifest(
        unique_singles=tuple(singles),
        expected_combos=tuple(expected_subset),
        manifest_sha256=good_src_sha,
        source_accession="Norman2019",
        provenance_verified=True,
    )
    recs = []
    for idx, (g1, g2) in enumerate(expected_subset):
        dm = np.zeros(40)
        dm[:20] = rng.normal(0.0, 1.0, size=20)
        dp = 0.7 * dm + rng.normal(0.0, 0.2, size=40)
        dp[20:] = 0.0
        recs.append(
            EpistasisComboEvalRecord(
                combo_id=f"c-{idx:02d}",
                gene_a=g1,
                gene_b=g2,
                delta_pred=dp,
                delta_meas=dm,
                arm_a_at_token_cap=False,
                arm_b_at_token_cap=False,
                arm_ab_at_token_cap=False,
                server_backend="mlx",
                server_model="cellgemma-e4b-q8",
                checkpoint_sha256=VALID_CKPT_SHA,
                execution_fingerprint="fp-1",
            )
        )
    assert evaluate_norman_epistasis(recs, split_manifest=bad_src_manifest)["disposition"] == "exploratory_only"
    # Drop 1 of 12 in seen1 -> 11/12 = 91.67% >= 90% and >= 10 valid -> still promotes!
    res_11_12 = evaluate_norman_epistasis(recs[1:], split_manifest=good_src_manifest)
    assert res_11_12["subgroups"]["seen1"]["n_missing_expected_combos"] == 1
    assert res_11_12["subgroups"]["seen1"]["valid_rate"] == pytest.approx(11 / 12)
    assert res_11_12["disposition"] == "promoted"

    # #7. Triage rejects duplicate biological conditions (6 treatments x 5 seeds != 30 perturbations)
    # and requires affirmative policy signature for promotion!
    dup_bio_items = [
        TriageCalibrationItem(
            item_id=f"es-{i}",
            compound_id=f"CMP_{i % 6}",
            short_cap_score=float(30 - i),
            full_cap_score=float(30 - i),
            measured_score=float(30 - i),
            short_cap_tokens=800,
            full_cap_tokens=6000,
        )
        for i in range(30)
    ]
    with pytest.raises(ValueError, match="Duplicate biological perturbation"):
        evaluate_short_cap_triage(dup_bio_items)

    no_pol = [
        TriageCalibrationItem(
            item_id=it.item_id,
            compound_id=it.compound_id,
            short_cap_score=it.short_cap_score,
            full_cap_score=it.full_cap_score,
            measured_score=it.measured_score,
            short_cap_tokens=it.short_cap_tokens,
            full_cap_tokens=it.full_cap_tokens,
            full_at_token_cap=it.full_at_token_cap,
            short_server_backend=it.short_server_backend,
            full_server_backend=it.full_server_backend,
            short_server_model=it.short_server_model,
            full_server_model=it.full_server_model,
            short_checkpoint_sha256=it.short_checkpoint_sha256,
            full_checkpoint_sha256=it.full_checkpoint_sha256,
            short_execution_fingerprint=it.short_execution_fingerprint,
            full_execution_fingerprint=it.full_execution_fingerprint,
            short_policy_signature=None,
            full_policy_signature=None,
        )
        for it in _make_passing_triage_items()
    ]
    assert evaluate_short_cap_triage(no_pol)["promotion_eligible"] is False

    # #9 & #10. Reversed splits rejected even if manifest carries reversed digest; pool_sha256 binds scores/vectors!
    p_item1 = PilotPoolItem(
        item_id="i1", compound_id="c1", label="L1", predicted_score=1.0, measured_score=1.0,
        dmso_mean=0.0, dmso_sd=1.0, p_minus_b=np.array([1.0, 0.0]), dose_um=1.0, stability=0.9,
    )
    p_item1_mod = PilotPoolItem(
        item_id="i1", compound_id="c1", label="L1", predicted_score=2.0, measured_score=1.0,
        dmso_mean=0.0, dmso_sd=1.0, p_minus_b=np.array([1.0, 0.0]), dose_um=1.0, stability=0.9,
    )
    p_item1_vec = PilotPoolItem(
        item_id="i1", compound_id="c1", label="L1", predicted_score=1.0, measured_score=1.0,
        dmso_mean=0.0, dmso_sd=1.0, p_minus_b=np.array([2.0, 0.0]), dose_um=1.0, stability=0.9,
    )
    assert compute_pilot_pool_sha256([p_item1]) != compute_pilot_pool_sha256([p_item1_mod])
    assert compute_pilot_pool_sha256([p_item1]) != compute_pilot_pool_sha256([p_item1_vec])
    assert compute_splits_sha256([["a", "b"], ["c", "d"]]) != compute_splits_sha256([["c", "d"], ["a", "b"]])

    # #11. Canonical physical treatment key: 1 uM == 1000 nM, and different vehicle produces different key!
    s_1um = PerturbationSpec(
        label="D1", modality="small_molecule", drug_name="DrugX", smiles="CC", concentration="1 uM",
        metadata={"vehicle": "DMSO"},
    )
    s_1000nm = PerturbationSpec(
        label="D2", modality="small_molecule", drug_name="DrugX", smiles="CC", concentration="1000 nM",
        metadata={"vehicle": "DMSO"},
    )
    s_pbs = PerturbationSpec(
        label="D3", modality="small_molecule", drug_name="DrugX", smiles="CC", concentration="1 uM",
        metadata={"vehicle": "PBS"},
    )
    assert compute_seedless_condition_key("tahoe", s_1um, cell_idx=0) == compute_seedless_condition_key("tahoe", s_1000nm, cell_idx=0)
    assert compute_seedless_condition_key("tahoe", s_1um, cell_idx=0) != compute_seedless_condition_key("tahoe", s_pbs, cell_idx=0)

    # #13. JSON array in plate_format returns (False, ...) instead of raising TypeError!
    dummy_m = RunManifest(run_id="r", dataset="tahoe", perturbations=[])
    ok_pf, err_pf = validate_plate_plan_for_run({"plate_format": ["96-well"]}, dummy_m, {})
    assert ok_pf is False and err_pf is not None

