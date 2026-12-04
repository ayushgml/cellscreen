"""Gate 3 verification tests: signature match, .h5ad export, measured eval (Endpoint 2),
Phase A priors (HGNC/GMT/DepMap 24Q4), custom controls portable move/resume & SciPlex
qualification (Endpoint 1), dose-response grouping, and matched-context contrast."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.analytics import (
    LinearSignature,
    compute_matched_context_contrast,
    group_dose_response_series,
    normalize_dose_to_um,
)
from cellscreen.cli import app
from cellscreen.controls import (
    ASSAY_SCALE_CONTRACTS,
    generate_sciplex_heldout_split,
    import_controls_file,
    ks_2samp_statistic,
    load_controls_pack,
    pseudobulk_and_normalize_counts,
    qualify_assay_controls,
)
from cellscreen.decoder import ExpressionDecoder
from cellscreen.eval import (
    HeldOutUnit,
    TrainingUnit,
    average_ranks,
    bootstrap_spearman_diff_ci,
    evaluate_heldout_dataset,
    evaluate_run_against_truth,
    fit_predict_ridge_baseline,
    is_all_equal,
    spearman_average_rank,
)
from cellscreen.export import build_h5ad_payload
from cellscreen.fanner import AsyncScreenFanner
from cellscreen.match import DirectionalSignature, match_signature_across_runs
from cellscreen.preflight import run_preflight
from cellscreen.priors import DepMap24Q4Store, HGNCResolver, parse_gmt_file
from cellscreen.report import render_report_html
from cellscreen.schemas import (
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
)
from cellscreen.store import RunStore, compute_file_sha256, compute_gene_order_sha256


def _make_decoder() -> ExpressionDecoder:
    rng = np.random.default_rng(13)
    d = 13
    weights = {
        "bn0.weight": np.ones(d, dtype=np.float32),
        "bn0.bias": np.zeros(d, dtype=np.float32),
        "bn0.running_mean": np.zeros(d, dtype=np.float32),
        "bn0.running_var": np.ones(d, dtype=np.float32),
        "mlp.1.weight": rng.normal(0, 0.25, size=(16, d)).astype(np.float32),
        "mlp.1.bias": np.zeros(16, dtype=np.float32),
        "mlp.3.weight": rng.normal(0, 0.25, size=(1, 16)).astype(np.float32),
        "mlp.3.bias": np.array([0.2], dtype=np.float32),
    }
    return ExpressionDecoder(12, [16], weights)


def _write_synthetic_item(
    store: RunStore,
    manifest: RunManifest,
    spec: PerturbationSpec,
    genes: list[str],
    ctrl: np.ndarray,
    base: np.ndarray,
    pred: np.ndarray,
    *,
    cell_idx: int = 0,
    cell_line: str = "A549",
    cell_line_id: str = "CVCL_0023",
    expression_scale: str = "ln_cp1543",
    control_sha: str | None = None,
) -> ScreenResultRecord:
    lfc = (pred - ctrl).astype(np.float32)
    cfg_fp = compute_config_fingerprint(manifest, spec)
    cond_sha = compute_condition_digest(manifest, spec)
    rel_path = store.allocate_immutable_vector_path(spec.item_id, cfg_fp)
    rel, sha = store.save_vectors_with_digest(
        spec.item_id, genes, ctrl, base, pred, lfc, rel_path=rel_path, allow_overwrite=False
    )
    rec = ScreenResultRecord(
        item_id=spec.item_id,
        label=spec.label,
        modality=spec.modality,
        dataset=manifest.dataset,
        cell_idx=cell_idx,
        status="ok",
        raw_text="+ISG15",
        up_genes=["ISG15"],
        down_genes=[],
        n_up=1,
        n_down=0,
        max_abs_lfc=float(np.max(np.abs(lfc))),
        max_abs_model_increment=float(np.max(np.abs(pred - base))),
        condition_sha256=cond_sha,
        execution_fingerprint=cfg_fp,
        config_fingerprint=cfg_fp,
        control_sha256=control_sha,
        gene_order_sha256=compute_gene_order_sha256(genes),
        vector_file=rel,
        vector_sha256=sha,
        provenance_status="recorded",
        cell_line=cell_line,
        cell_line_id=cell_line_id,
        expression_scale=expression_scale,
    )
    store.append_result(rec)
    return rec


def test_ws2_match_shared_universe_tie_invariant_rges_full_precision_and_viability(
    tmp_path: Path,
) -> None:
    genes = ["MYC", "CCND1", "ISG15", "STAT1", "BAX", "CASP3", "MKI67", "GAPDH", "ACTB", "B2M"]
    ctrl = np.full(len(genes), 1.5, dtype=np.float32)
    base = np.array([1.7, 1.6, 1.4, 1.4, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5], dtype=np.float32)

    spec_rev = PerturbationSpec(
        label="Reverser Drug", modality="small_molecule", drug_name="Rev", smiles="CCO", concentration="1 uM"
    )
    spec_mim = PerturbationSpec(
        label="Mimicker Drug", modality="small_molecule", drug_name="Mim", smiles="CCC", concentration="1 uM"
    )
    spec_zero = PerturbationSpec(
        label="Zero Increment Drug", modality="small_molecule", drug_name="Zero", smiles="CCCC", concentration="1 uM"
    )
    r1 = tmp_path / "run1"
    m1 = RunManifest(
        run_id="r1",
        dataset="tahoe",
        asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[spec_rev, spec_mim, spec_zero],
    )
    spec_rev, spec_mim, spec_zero = m1.perturbations
    st1 = RunStore(r1)
    st1.init(m1)

    pred_rev = base.copy()
    pred_rev[0] -= 0.9
    pred_rev[1] -= 0.7
    pred_rev[2] += 0.8
    pred_rev[3] += 0.6
    pred_rev[4] += 0.5
    pred_rev[6] -= 0.8

    pred_mim = base.copy()
    pred_mim[0] += 0.9
    pred_mim[1] += 0.7
    pred_mim[2] -= 0.8
    pred_mim[3] -= 0.6

    _write_synthetic_item(st1, m1, spec_rev, genes, ctrl, base, pred_rev)
    _write_synthetic_item(st1, m1, spec_mim, genes, ctrl, base, pred_mim)
    _write_synthetic_item(st1, m1, spec_zero, genes, ctrl, base, base.copy())

    sig = DirectionalSignature(
        name="ResistantTumor",
        up_genes=["MYC", "CCND1", "MKI67"],
        down_genes=["ISG15", "STAT1"],
    )
    res = match_signature_across_runs([r1], sig)
    assert res["n_candidates"] == 3
    by_label = {c["label"]: c for c in res["candidates"]}
    top = by_label["Reverser Drug"]
    bot = by_label["Mimicker Drug"]
    zero_c = by_label["Zero Increment Drug"]

    # Chen et al. (2017) RGES convention: negative = stronger reversal; reversal_ks = -RGES / 2
    assert top["rges_p_minus_b"] < 0.0 and top["reversal_ks_p_minus_b"] > 0.0
    assert pytest.approx(top["reversal_ks_p_minus_b"]) == -0.5 * top["rges_p_minus_b"]
    assert bot["rges_p_minus_b"] > 0.0 and bot["reversal_ks_p_minus_b"] < 0.0
    # Tie-invariant zero vector MUST yield exact 0.0 RGES (never storage-order artifact!)
    assert zero_c["rges_p_minus_b"] == 0.0
    assert zero_c["reversal_ks_p_minus_b"] == 0.0
    # Full-precision linear additivity without rounding drift
    assert pytest.approx(top["reversal_linear_p_minus_c"], abs=1e-12) == (
        top["reversal_linear_p_minus_b"] + top["reversal_linear_b_minus_c"]
    )
    assert top["szalai_viability_status"] == "flagged"

    # Multi-run shared measured universe intersection + coverage_unavailable viability status!
    # Run 2 only measures [GAPDH, ACTB, B2M, ISG15] (zero Szalai death/prolif coverage!)
    r2_genes = ["GAPDH", "ACTB", "B2M", "ISG15"]
    r2_dir = tmp_path / "run2"
    sp2 = PerturbationSpec(label="Run2 Drug", modality="raw", raw_text="R2")
    m2 = RunManifest(
        run_id="r2", dataset="tahoe", asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(r2_genes), perturbations=[sp2],
    )
    st2 = RunStore(r2_dir)
    st2.init(m2)
    c2 = np.ones(4, dtype=np.float32)
    b2 = c2 + np.array([0.0, 0.0, 0.0, 4e-7], dtype=np.float32)
    p2 = b2 + np.array([0.0, 0.0, 0.0, 4e-7], dtype=np.float32)
    _write_synthetic_item(st2, m2, m2.perturbations[0], r2_genes, c2, b2, p2)

    res_multi = match_signature_across_runs([r1, r2_dir], sig)
    # Single shared universe across BOTH runs = 4 genes!
    assert res_multi["shared_measured_universe_size"] == 4
    assert all(c["n_measured_universe"] == 4 for c in res_multi["candidates"])
    # Zero death/prolif coverage MUST report 'coverage_unavailable' (never 'ok')!
    assert all(c["szalai_viability_status"] == "coverage_unavailable" for c in res_multi["candidates"])
    # Full precision preserves exact additivity for 4e-7 + 4e-7 == 8e-7!
    r2_entry = next(c for c in res_multi["candidates"] if c["run_id"] == "r2")
    assert pytest.approx(r2_entry["reversal_linear_p_minus_c"], abs=1e-12) == (
        r2_entry["reversal_linear_p_minus_b"] + r2_entry["reversal_linear_b_minus_c"]
    )

    # CLI invocation
    sig_file = tmp_path / "sig.json"
    sig_file.write_text(
        json.dumps({"name": "ResistantTumor", "up_genes": ["MYC", "CCND1"], "down_genes": ["ISG15", "STAT1"]}),
        encoding="utf-8",
    )
    runner = CliRunner()
    cli_res = runner.invoke(app, ["match", str(r1), "--signature", str(sig_file), "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    assert json.loads(cli_res.output)["candidates"][0]["label"] == "Reverser Drug"

    # Item 11: One-sided RGES contract (reversal_ks == -0.5 * rges) & Szalai alias canonicalization (NUCLEOLIN -> NCL)
    from cellscreen.match import _compute_chen_rges_and_reversal

    rges_1, rev_1 = _compute_chen_rges_and_reversal(np.array([1.0, 2.0, 3.0]), [2], [])
    assert rges_1 is not None and rev_1 is not None
    assert pytest.approx(rev_1, abs=1e-12) == -0.5 * rges_1

    ncl_genes = ["NCL", "TP53", "GAPDH", "ACTB"]
    ncl_dir = tmp_path / "run-ncl"
    sp_ncl = PerturbationSpec(label="NCL Drug", modality="raw", raw_text="ncl")
    m_ncl = RunManifest(
        run_id="r-ncl", dataset="tahoe", asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(ncl_genes), perturbations=[sp_ncl],
    )
    st_ncl = RunStore(ncl_dir)
    st_ncl.init(m_ncl)
    c_n = np.ones(4, dtype=np.float32)
    b_n = c_n.copy()
    p_n = b_n + np.array([-0.8, -0.4, 0.0, 0.0], dtype=np.float32)
    _write_synthetic_item(st_ncl, m_ncl, m_ncl.perturbations[0], ncl_genes, c_n, b_n, p_n)
    sig_ncl = DirectionalSignature(name="NCLSig", up_genes=["NCL", "TP53"], down_genes=[])
    res_ncl = match_signature_across_runs([ncl_dir], sig_ncl)
    cand_ncl = res_ncl["candidates"][0]
    # NCL is aliased as NUCLEOLIN in HALLMARK_G2M_CHECKPOINT -> MUST be detected & excluded!
    assert "NCL" in cand_ncl["szalai_overlap_genes"]
    assert pytest.approx(cand_ncl["reversal_linear_p_minus_b_no_death_prolif"], abs=1e-6) == 0.4


def test_ws2_export_h5ad_preserves_masks_control_bioprep_and_rejects_mixed_gene_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    genes = ["MYC", "ISG15", "TP53", "GAPDH"]
    ctrl = np.array([1.0, 0.5, 2.0, 3.0], dtype=np.float32)
    base = np.array([1.1, 0.6, 1.9, 3.0], dtype=np.float32)
    pred = np.array([0.8, 1.4, 2.2, 3.0], dtype=np.float32)

    # Custom controls pack with 2 cells having DIFFERENT measured masks & distinct bio_prep_id!
    pack_src = tmp_path / "two_cells.json"
    pack_src.write_text(
        json.dumps(
            {
                "genes": genes,
                "cells": [
                    {
                        "cell_idx": 0, "cell_id": "ctrl_0", "cell_line": "A549", "control_type": "DMSO",
                        "bio_prep_id": "CTRL_PREP_0", "measured_mask": [True, True, True, False],
                        "expression": ctrl.tolist(),
                    },
                    {
                        "cell_idx": 1, "cell_id": "ctrl_1", "cell_line": "MCF7", "control_type": "DMSO",
                        "bio_prep_id": "CTRL_PREP_1", "measured_mask": [True, False, True, True],
                        "expression": ctrl.tolist(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    staged = tmp_path / "staged.json"
    p_info = import_controls_file(pack_src, dataset="sciplex", output_pack_path=staged)

    s0 = PerturbationSpec(
        label="Drug A0", modality="small_molecule", drug_name="DrugA", smiles="CCO", concentration="1 uM",
        cell_idx=0, metadata={"bio_prep_id": "USER_PERT_TAG_SHOULD_NOT_LEAK_TO_CTRL"},
    )
    s1 = PerturbationSpec(
        label="Drug A1", modality="small_molecule", drug_name="DrugA", smiles="CCO", concentration="1 uM",
        cell_idx=1,
    )
    run_dir = tmp_path / "exp-run"
    manifest = RunManifest(
        run_id="exp-run",
        dataset="sciplex",
        asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json",
        control_pack_sha256=p_info["pack_sha256"],
        expected_genes_sha256=p_info["gene_order_sha256"],
        allow_unvalidated_reference=True,
        perturbations=[s0, s1],
    )
    s0, s1 = manifest.perturbations
    store = RunStore(run_dir)
    store.init(manifest, staged_controls_pack=staged)
    _write_synthetic_item(store, manifest, s0, genes, ctrl, base, pred, cell_idx=0, cell_line="A549", control_sha=p_info["cell_digests"][0])
    _write_synthetic_item(store, manifest, s1, genes, ctrl, base, pred, cell_idx=1, cell_line="MCF7", control_sha=p_info["cell_digests"][1])

    payload = build_h5ad_payload(run_dir, include_controls=True)
    assert payload["genes"] == genes
    assert set(payload["layers"].keys()) == {
        "ctrl_expr", "baseline", "predicted_expr", "predicted_lfc", "model_increment", "measured_mask"
    }
    # var['measured'] = intersection across observations ([True, False, True, False]), NOT hard-coded all True!
    assert payload["var_measured"].tolist() == [True, False, True, False]
    assert payload["var_measured_any"].tolist() == [True, True, True, True]
    # Control row 0 MUST take bio_prep_id from control pack ('CTRL_PREP_0'), NOT perturbation metadata!
    ctrl_obs_0 = next(r for r in payload["obs_rows"] if r["is_control"] and r["cell_idx"] == 0)
    assert ctrl_obs_0["bio_prep_id"] == "CTRL_PREP_0"

    # End-to-end export_run_h5ad assembly verification: use real anndata if installed, else stubbed module
    import importlib.util
    import sys
    import types

    from cellscreen.analytics import analyze_run
    from cellscreen.export import export_run_h5ad

    # Item 12: normal analyze_run / report path MUST apply per-cell control measured_mask!
    an_res = analyze_run(store)
    assert an_res["items"][s0.item_id]["n_measured_genes"] == 3
    assert an_res["items"][s1.item_id]["n_measured_genes"] == 3

    if importlib.util.find_spec("anndata") is not None and importlib.util.find_spec("pandas") is not None:
        import anndata as real_ad

        out_h5 = export_run_h5ad(run_dir, tmp_path / "out_real.h5ad", include_controls=True)
        reopened = real_ad.read_h5ad(out_h5)
        assert reopened.shape == (4, 4)
        # AnnData 0.13 also exposes X through layers[None]; only named layers are serialized.
        assert {name for name in reopened.layers if name is not None} == set(payload["layers"])
        assert reopened.var["measured"].tolist() == [True, False, True, False]
        assert reopened.uns["cellscreen"]["run_id"] == "exp-run"
    else:
        captured: dict[str, Any] = {}

        class _FakeDF:
            def __init__(self, data: Any, index: Any = None) -> None:
                self.data = data
                self.index = index

            def set_index(self, col: str) -> _FakeDF:
                self.index = col
                return self

        class _FakeAnnData:
            def __init__(self, *, X: Any, obs: Any, var: Any, layers: Any, uns: Any) -> None:
                captured.update({"X": X, "obs": obs, "var": var, "layers": layers, "uns": uns})

            def write_h5ad(self, path: Path) -> None:
                captured["written_path"] = Path(path)
                Path(path).write_bytes(b"FAKE_H5AD")

        fake_ad = types.SimpleNamespace(AnnData=_FakeAnnData)
        fake_pd = types.SimpleNamespace(DataFrame=_FakeDF)
        monkeypatch.setitem(sys.modules, "anndata", fake_ad)
        monkeypatch.setitem(sys.modules, "pandas", fake_pd)
        out_h5 = export_run_h5ad(run_dir, tmp_path / "out.h5ad", include_controls=True)
        assert out_h5.is_file()
        assert captured["X"].shape == (4, 4)
        assert set(captured["layers"].keys()) == set(payload["layers"].keys())
        assert captured["obs"].index == "obs_id"
        assert captured["var"].data["measured"].tolist() == [True, False, True, False]
        assert captured["uns"]["cellscreen"]["run_id"] == "exp-run"

    # Item 12: export MUST reject cell_line disagreement between result and control pack!
    bad_line_dir = tmp_path / "bad-line-exp"
    m_bl = RunManifest(
        run_id="bad-line",
        dataset="sciplex",
        asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json",
        control_pack_sha256=p_info["pack_sha256"],
        expected_genes_sha256=p_info["gene_order_sha256"],
        allow_unvalidated_reference=True,
        perturbations=[PerturbationSpec(item_id="x0", label="X0", modality="raw", raw_text="x", cell_idx=0)],
    )
    st_bl = RunStore(bad_line_dir)
    st_bl.init(m_bl, staged_controls_pack=staged)
    _write_synthetic_item(
        st_bl, m_bl, m_bl.perturbations[0], genes, ctrl, base, pred,
        cell_idx=0, cell_line="K562", control_sha=p_info["cell_digests"][0],
    )
    with pytest.raises(ValueError, match="Cell line mismatch"):
        build_h5ad_payload(bad_line_dir)

    # Item 12: current-schema gene-order conflict MUST raise ValueError (never silently skip to partial export!)
    cur_bad_dir = tmp_path / "cur-bad-order"
    m_cb = RunManifest(
        run_id="cur-bad",
        dataset="tahoe",
        asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(["MYC", "TP53"]),
        perturbations=[
            PerturbationSpec(item_id="a", label="A", modality="raw", raw_text="a"),
            PerturbationSpec(item_id="b", label="B", modality="raw", raw_text="b"),
        ],
    )
    st_cb = RunStore(cur_bad_dir)
    st_cb.init(m_cb)
    _write_synthetic_item(st_cb, m_cb, m_cb.perturbations[0], ["MYC", "TP53"], ctrl[:2], base[:2], pred[:2])
    _write_synthetic_item(st_cb, m_cb, m_cb.perturbations[1], ["TP53", "MYC"], ctrl[:2], base[:2], pred[:2])
    with pytest.raises(ValueError, match="Cannot export invalid or gene-order-mismatched"):
        build_h5ad_payload(cur_bad_dir)

    # Mixed gene order across items in legacy v1.0 MUST raise ValueError in build_h5ad_payload
    mix_dir = tmp_path / "mix-order"
    m_mix = RunManifest(
        schema_version="1.0", run_id="mix", dataset="tahoe", asset_repo_id="mock/synthetic",
        perturbations=[
            PerturbationSpec(item_id="a", label="A", modality="raw", raw_text="a"),
            PerturbationSpec(item_id="b", label="B", modality="raw", raw_text="b"),
        ],
    )
    st_mix = RunStore(mix_dir)
    st_mix.init(m_mix)
    _write_synthetic_item(st_mix, m_mix, m_mix.perturbations[0], ["MYC", "TP53"], ctrl[:2], base[:2], pred[:2])
    _write_synthetic_item(st_mix, m_mix, m_mix.perturbations[1], ["TP53", "MYC"], ctrl[:2], base[:2], pred[:2])
    with pytest.raises(ValueError, match="mixed gene orders"):
        build_h5ad_payload(mix_dir)


def test_ws2_eval_section_4a_endpoint2_strict_disjoint_ridge_complete_cohorts_and_finiteness(
    tmp_path: Path,
) -> None:
    np.testing.assert_allclose(average_ranks(np.array([1.0, 2.0, 2.0, 4.0])), [1.0, 2.5, 2.5, 4.0])
    assert spearman_average_rank(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) is None
    # Item 6: constant 18,947-element 0.1 vector MUST return None for pearson_safe (never 1.0!)
    from cellscreen.eval import pearson_safe

    for n_const in (3, 10, 100, 18947):
        v_const = np.full(n_const, 0.1, dtype=np.float64)
        assert pearson_safe(v_const, v_const) is None
    # Exact full-sample equality (1e-13 difference is NOT all-equal!)
    assert is_all_equal(np.array([1.0, 1.0 + 1e-13])) is False
    assert is_all_equal(np.array([1.0, 1.0])) is True

    # Undefined bootstrap Spearman (> 5% invalid draws) MUST mark inconclusive!
    sp_sparse = bootstrap_spearman_diff_ci(np.arange(10, dtype=np.float64), np.array([0.0] * 9 + [1.0]), np.arange(10, dtype=np.float64))
    assert sp_sparse["inconclusive"] is True and sp_sparse["invalid_frac"] > 0.05

    def _build_cohort(ds_name: str, seed_val: int) -> tuple[list[str], LinearSignature, list[TrainingUnit], list[HeldOutUnit]]:
        rng = np.random.default_rng(seed_val)
        sig_genes = ["ISG15", "IFIT2", "MX1", "OAS1", "STAT1", "IRF7"]
        bg_genes = [f"BG{i}" for i in range(24)]
        genes = sig_genes + bg_genes
        n_genes = len(genes)
        eval_sig = LinearSignature(name="TEST_IFN", weights={g: 1.0 for g in sig_genes})
        train_u = [
            TrainingUnit(
                unit_id=f"{ds_name}_tr_{i}",
                dataset=ds_name,
                compound_id=f"TRAIN_CMPD_{i}",
                genes=genes,
                ctrl_expr=(c := rng.uniform(0.5, 2.0, size=n_genes)),
                measured_expr=np.maximum(0.0, c + rng.normal(0.0, 0.15, size=n_genes)),
            )
            for i in range(12)
        ]
        ms_vec = rng.normal(0.0, 0.08, size=n_genes)
        ho_u = []
        for i in range(20):
            c = rng.uniform(0.5, 2.0, size=n_genes)
            td = np.zeros(n_genes, dtype=np.float64)
            td[: len(sig_genes)] = (i - 10) * 0.12
            td[len(sig_genes) :] = rng.normal(0.0, 0.25, size=len(bg_genes))
            ho_u.append(
                HeldOutUnit(
                    unit_id=f"{ds_name}_u_{i}",
                    dataset=ds_name,
                    compound_id=f"HELD_CMPD_{i}",
                    cell_line="A549",
                    genes=genes,
                    ctrl_expr=c,
                    baseline=np.maximum(0.0, c + ms_vec),
                    predicted_expr=np.maximum(0.0, c + 0.85 * td + rng.normal(0.0, 0.04, size=n_genes)),
                    measured_expr=np.maximum(0.0, c + td),
                )
            )
        return genes, eval_sig, train_u, ho_u

    genes, eval_sig, train_t, ho_t = _build_cohort("tahoe", 77)
    _, _, train_s, ho_s = _build_cohort("sciplex", 88)

    # 1. Empty training set MUST FAIL (both directly AND when external ridge_predictions are passed!)
    rep_no_train = evaluate_heldout_dataset("tahoe", ho_t, train_units=(), signature=eval_sig)
    assert rep_no_train.passed is False
    assert any("non-empty train_units" in r for r in rep_no_train.reasons)

    rep_ext_no_train = evaluate_heldout_dataset(
        "tahoe", ho_t, train_units=(), ridge_predictions=[u.ctrl_expr for u in ho_t], signature=eval_sig
    )
    assert rep_ext_no_train.passed is False and rep_ext_no_train.status == "fail"

    # Training row with colliding unit_id, blank compound_id, or missing genes/hash MUST FAIL!
    bad_train_no_gene = [
        TrainingUnit(
            unit_id=ho_t[0].unit_id, dataset="tahoe", compound_id="", genes=None, gene_order_sha256=None,
            ctrl_expr=train_t[0].ctrl_expr, measured_expr=train_t[0].measured_expr,
        )
    ]
    rep_bad_tr = evaluate_heldout_dataset("tahoe", ho_t, train_units=bad_train_no_gene, signature=eval_sig)
    assert rep_bad_tr.passed is False and rep_bad_tr.status == "fail"

    # 2. Compound leakage between train and test (even across cell lines) MUST FAIL!
    leaky_train = list(train_t) + [
        TrainingUnit(
            unit_id="leak", dataset="tahoe", compound_id="HELD_CMPD_0", genes=genes,
            ctrl_expr=train_t[0].ctrl_expr, measured_expr=train_t[0].measured_expr,
        )
    ]
    rep_leak = evaluate_heldout_dataset("tahoe", ho_t, train_units=leaky_train, signature=eval_sig)
    assert rep_leak.passed is False
    assert any("leakage" in r.lower() for r in rep_leak.reasons)

    # 3. Non-finite background gene in prediction MUST FAIL (never pass with NaN RMSE/MAE!)
    bad_pred = ho_t[0].predicted_expr.copy()
    bad_pred[-1] = float("nan")
    ho_nan = [
        HeldOutUnit(
            unit_id=ho_t[0].unit_id, dataset="tahoe", compound_id=ho_t[0].compound_id, cell_line="A549",
            genes=genes, ctrl_expr=ho_t[0].ctrl_expr, baseline=ho_t[0].baseline,
            predicted_expr=bad_pred, measured_expr=ho_t[0].measured_expr,
        ),
        *ho_t[1:],
    ]
    rep_nan = evaluate_heldout_dataset("tahoe", ho_nan, train_units=train_t, signature=eval_sig)
    assert rep_nan.passed is False
    assert any("non-finite" in r.lower() for r in rep_nan.reasons)

    # 4. Duplicate compound x cell_line biological unit MUST FAIL!
    ho_dup = [
        HeldOutUnit(
            unit_id="dup_u", dataset="tahoe", compound_id=ho_t[0].compound_id, cell_line="A549",
            genes=genes, ctrl_expr=ho_t[0].ctrl_expr, baseline=ho_t[0].baseline,
            predicted_expr=ho_t[0].predicted_expr, measured_expr=ho_t[0].measured_expr,
        ),
        *ho_t,
    ]
    rep_dup = evaluate_heldout_dataset("tahoe", ho_dup, train_units=train_t, signature=eval_sig)
    assert rep_dup.passed is False and any("duplicate" in r.lower() for r in rep_dup.reasons)

    # 5. Clean pass with disjoint training set + zero-leakage Ridge check
    rep_pass = evaluate_heldout_dataset("tahoe", ho_t, train_units=train_t, signature=eval_sig)
    assert rep_pass.passed is True, rep_pass.reasons
    r1 = fit_predict_ridge_baseline(train_t, ho_t)
    alt_ho = [
        HeldOutUnit(
            unit_id=u.unit_id, dataset=u.dataset, compound_id=u.compound_id, cell_line=u.cell_line,
            genes=u.genes, ctrl_expr=u.ctrl_expr, baseline=u.baseline, predicted_expr=u.predicted_expr,
            measured_expr=u.measured_expr + 99.0,
        )
        for u in ho_t
    ]
    for a, b_arr in zip(r1, fit_predict_ridge_baseline(train_t, alt_ho), strict=True):
        np.testing.assert_allclose(a, b_arr, atol=1e-12)

    # 6. Paired Tahoe + SciPlex Endpoint 2 cohort check + multi-run cohort assembly + anti-spoofing!
    def _save_run(ds_name: str, ho_list: list[HeldOutUnit], suffix: str = "") -> Path:
        rdir = tmp_path / f"eval-{ds_name}{suffix}"
        specs = [
            PerturbationSpec(
                item_id=u.unit_id, label=u.compound_id, modality="raw", raw_text=u.compound_id,
                metadata={"compound_id": u.compound_id},
            )
            for u in ho_list
        ]
        m = RunManifest(
            run_id=f"ev-{ds_name}{suffix}", dataset=ds_name, asset_repo_id="mock/synthetic",
            expected_genes_sha256=compute_gene_order_sha256(genes), perturbations=specs,
        )
        st = RunStore(rdir)
        st.init(m)
        for sp, u in zip(m.perturbations, ho_list, strict=True):
            _write_synthetic_item(
                st, m, sp, genes, u.ctrl_expr.astype(np.float32), u.baseline.astype(np.float32),
                u.predicted_expr.astype(np.float32), cell_line=u.cell_line,
            )
        return rdir

    # Split tahoe across TWO run directories to verify multi-run same-dataset cohort assembly!
    tahoe_dir_1 = _save_run("tahoe", ho_t[:10], "-p1")
    tahoe_dir_2 = _save_run("tahoe", ho_t[10:], "-p2")
    sciplex_dir = _save_run("sciplex", ho_s)

    # Truth JSON without genes / gene_order_sha256 MUST fail!
    bad_truth = tmp_path / "bad_truth.json"
    bad_truth.write_text(
        json.dumps({"units": [{"item_id": ho_t[0].unit_id, "dataset": "tahoe", "measured_expr": ho_t[0].measured_expr.tolist()}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="gene_order_sha256"):
        evaluate_run_against_truth([tahoe_dir_1], bad_truth, signature=eval_sig)

    # Item 6: Named truth with non-bool mask ["False", ...] MUST fail (never coerce to True!)
    bad_mask_truth = tmp_path / "bad_mask_truth.json"
    bad_mask_truth.write_text(
        json.dumps(
            {
                "genes": genes,
                "units": [
                    {
                        "item_id": ho_t[0].unit_id,
                        "dataset": "tahoe",
                        "compound_id": ho_t[0].compound_id,
                        "cell_line": ho_t[0].cell_line,
                        "measured_expr": ho_t[0].measured_expr.tolist(),
                        "measured_mask": ["False"] * len(genes),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict booleans"):
        evaluate_run_against_truth([tahoe_dir_1], bad_mask_truth, signature=eval_sig)

    # Full paired truth + train files with reversed gene order in truth to verify alignment!
    rev_genes = list(reversed(genes))
    truth_rows = [
        {"item_id": u.unit_id, "dataset": u.dataset, "compound_id": u.compound_id, "cell_line": u.cell_line, "measured_expr": list(reversed(u.measured_expr.tolist()))}
        for u in (*ho_t, *ho_s)
    ]
    train_rows = [
        {"unit_id": tu.unit_id, "dataset": tu.dataset, "compound_id": tu.compound_id, "ctrl_expr": tu.ctrl_expr.tolist(), "measured_expr": tu.measured_expr.tolist()}
        for tu in (*train_t, *train_s)
    ]
    truth_file = tmp_path / "paired_truth.json"
    truth_file.write_text(json.dumps({"genes": rev_genes, "units": truth_rows}), encoding="utf-8")
    train_file = tmp_path / "paired_train.json"
    train_file.write_text(json.dumps({"genes": genes, "units": train_rows}), encoding="utf-8")

    # Item 5: Reusing the same prediction across two truth rows or overriding compound_id MUST fail!
    dup_pred_truth = tmp_path / "dup_pred_truth.json"
    dup_pred_truth.write_text(
        json.dumps({"genes": rev_genes, "units": [truth_rows[0], {**truth_rows[0], "unit_id": "clone"}]}),
        encoding="utf-8",
    )
    ev_dup_pred = evaluate_run_against_truth([tahoe_dir_1], dup_pred_truth, train_file=train_file, signature=eval_sig)
    assert ev_dup_pred["datasets"]["tahoe"]["passed"] is False
    assert any("Duplicate reuse" in r for r in ev_dup_pred["datasets"]["tahoe"]["reasons"])

    spoof_truth = tmp_path / "spoof_truth.json"
    spoof_truth.write_text(
        json.dumps({"genes": rev_genes, "units": [{**truth_rows[0], "compound_id": "SPOOFED"}]}),
        encoding="utf-8",
    )
    ev_spoof = evaluate_run_against_truth([tahoe_dir_1], spoof_truth, train_file=train_file, signature=eval_sig)
    assert ev_spoof["datasets"]["tahoe"]["passed"] is False
    assert any("disagrees with prediction compound" in r for r in ev_spoof["datasets"]["tahoe"]["reasons"])

    # Tahoe-only fails default Endpoint 2 overall_passed & promotion_eligible!
    ev_tahoe_only = evaluate_run_against_truth([tahoe_dir_1, tahoe_dir_2], truth_file, train_file=train_file, signature=eval_sig)
    assert ev_tahoe_only["overall_passed"] is False
    assert ev_tahoe_only["promotion_eligible"] is False

    # CLI --allow-single-dataset on Tahoe-only: exploratory passes, overall_passed=False, promotion_eligible=False!
    tahoe_only_truth = tmp_path / "tahoe_only_truth.json"
    tahoe_only_truth.write_text(
        json.dumps({"genes": rev_genes, "units": [r for r in truth_rows if r["dataset"] == "tahoe"]}),
        encoding="utf-8",
    )
    ev_single_expl = evaluate_run_against_truth(
        [tahoe_dir_1, tahoe_dir_2], tahoe_only_truth, train_file=train_file,
        signature=eval_sig, required_datasets=None, allow_single_dataset=True,
    )
    assert ev_single_expl["exploratory_passed"] is True
    assert ev_single_expl["overall_passed"] is False
    assert ev_single_expl["promotion_eligible"] is False

    # Paired Tahoe (split across 2 dirs!) + SciPlex passes numerically (overall_passed=True),
    # BUT promotion_eligible MUST remain False on synthetic runs / custom 6-gene signature / unverified truth!
    ev_both = evaluate_run_against_truth(
        [tahoe_dir_1, tahoe_dir_2, sciplex_dir], truth_file, train_file=train_file, signature=eval_sig
    )
    assert ev_both["datasets"]["tahoe"]["passed"] is True
    assert ev_both["datasets"]["sciplex"]["passed"] is True
    assert ev_both["overall_passed"] is True, ev_both
    assert ev_both["promotion_eligible"] is False
    assert len(ev_both["promotion_blockers"]) >= 3


def test_ws2_priors_verified_provenance_conflicts_collisions_and_empty_cache_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enforce empty isolated HF cache + offline mode to verify zero network/cache dependency
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf_home"))

    hgnc_tsv = tmp_path / "hgnc.tsv"
    hgnc_tsv.write_text(
        "symbol\tstatus\talias_symbol\tprev_symbol\tensembl_gene_id\n"
        "NCL\tApproved\tNUCLEOLIN|SHARED_ALIAS\tC23\tENSG00000115053\n"
        "MYC\tApproved\tSHARED_ALIAS|c-Myc\t\tENSG00000136997\n"
        "HDAC1\tApproved\tRPD3L1\tGON-10\tENSG00000116478\n"
        "OLDGENE\tEntry Withdrawn\t\t\t\n",
        encoding="utf-8",
    )
    # Unverified file ALWAYS gets provenance_verified=False & release='custom_unverified' (even if caller passes release!)
    hgnc_unver = HGNCResolver.from_tsv(hgnc_tsv, release="CallerFakeRelease")
    assert hgnc_unver.provenance["provenance_verified"] is False
    assert hgnc_unver.provenance["sha256_verified"] is False
    assert hgnc_unver.provenance["release"] == "custom_unverified"
    assert hgnc_unver.provenance["caller_release_label"] == "CallerFakeRelease"

    # Matching caller hash proves file integrity (sha256_verified=True), NOT official release attribution!
    hgnc_sha = compute_file_sha256(hgnc_tsv)
    hgnc = HGNCResolver.from_tsv(hgnc_tsv, expected_sha256=hgnc_sha)
    assert hgnc.provenance["sha256_verified"] is True
    assert hgnc.provenance["provenance_verified"] is False
    assert hgnc.provenance["release"] == "custom_unverified"
    # Official attribution requires matching a trusted release manifest!
    hgnc_official = HGNCResolver.from_tsv(
        hgnc_tsv,
        expected_sha256=hgnc_sha,
        trusted_release_manifest={"hgnc": {hgnc_sha: {"release": "HGNC 2025-Q4 / Ensembl GRCh38.113"}}},
    )
    assert hgnc_official.provenance["provenance_verified"] is True
    assert hgnc_official.provenance["release"] == "HGNC 2025-Q4 / Ensembl GRCh38.113"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        HGNCResolver.from_tsv(hgnc_tsv, expected_sha256="0" * 64)

    assert hgnc.resolve("NCL").status == "approved"
    assert hgnc.resolve("NUCLEOLIN").resolved_symbol == "NCL"
    assert hgnc.resolve("ENSG00000136997.12").resolved_symbol == "MYC"
    assert hgnc.resolve("SHARED_ALIAS").status == "ambiguous"
    assert hgnc.resolve("OLDGENE").status == "withdrawn"

    # GMT parser records hgnc_resolver_sha256 + safely escapes XSS in rendered HTML
    gmt_path = tmp_path / "custom.gmt"
    gmt_path.write_text(
        '<script>alert("xss")</script>\tdesc\tNUCLEOLIN\tSHARED_ALIAS\tOLDGENE\tHDAC1\n',
        encoding="utf-8",
    )
    sigs, gmt_audit = parse_gmt_file(gmt_path, hgnc=hgnc)
    sig_key = '<script>alert("xss")</script>'
    assert gmt_audit["hgnc_resolver_sha256"] == hgnc_sha
    assert set(sigs[sig_key].weights.keys()) == {"NCL", "HDAC1"}

    m_xss = RunManifest(
        run_id="xss-gmt", dataset="tahoe", asset_repo_id="mock/synthetic",
        perturbations=[PerturbationSpec(item_id="p1", label="D", modality="raw", raw_text="x")],
    )
    rec_xss = ScreenResultRecord(item_id="p1", label="D", modality="raw", dataset="tahoe", cell_idx=0, status="ok")
    html_xss = render_report_html(
        m_xss, [rec_xss], analysis={"items": {"p1": {"programs": {"target": {"signature_name": sig_key}}}}}
    )
    assert '<script>alert("xss")</script>' not in html_xss

    # DepMap 24Q4: conflicting ACH vs CVCL, colliding symbol columns (NCL + NUCLEOLIN), SHA verification
    model_csv = tmp_path / "Model.csv"
    model_csv.write_text(
        "ModelID,CellLineName,CellosaurusID,OncotreeLineage\n"
        "ACH-000681,A549,CVCL_0023,Lung\n"
        "ACH-000001,DUP1,CVCL_9999,Skin\n"
        "ACH-000002,DUP2,CVCL_9999,Skin\n",
        encoding="utf-8",
    )
    crispr_csv = tmp_path / "CRISPRGeneEffect.csv"
    crispr_csv.write_text(
        ",HDAC1 (3065),MYC (4609),NCL (4691),NUCLEOLIN (9999)\n"
        "ACH-000681,-0.85,-1.42,-1.10,-0.30\n"
        "ACH-000001,-0.20,-0.50,-0.30,-0.10\n"
        "ACH-000002,-0.25,-0.55,-0.35,-0.15\n",
        encoding="utf-8",
    )
    depmap_unver = DepMap24Q4Store.from_files(
        model_csv=model_csv, crispr_gene_effect_csv=crispr_csv, release="CallerFakeDepMap", hgnc=hgnc
    )
    assert depmap_unver.provenance["provenance_verified"] is False
    assert depmap_unver.provenance["sha256_verified"] is False
    assert depmap_unver.provenance["release"] == "custom_unverified"
    assert depmap_unver.provenance["caller_release_label"] == "CallerFakeDepMap"
    assert depmap_unver.provenance["doi"] is None

    # Caller-hashed synthetic CSV proves file integrity ONLY (never grants official DepMap 24Q4 DOI!)
    m_sha = compute_file_sha256(model_csv)
    g_sha = compute_file_sha256(crispr_csv)
    depmap = DepMap24Q4Store.from_files(
        model_csv=model_csv,
        crispr_gene_effect_csv=crispr_csv,
        expected_model_csv_sha256=m_sha,
        expected_crispr_csv_sha256=g_sha,
        hgnc=hgnc,
    )
    assert depmap.provenance["sha256_verified"] is True
    assert depmap.provenance["provenance_verified"] is False
    assert depmap.provenance["release"] == "custom_unverified"
    assert depmap.provenance["doi"] is None

    # Official DOI granted ONLY when hashes match a trusted release manifest!
    depmap_official = DepMap24Q4Store.from_files(
        model_csv=model_csv,
        crispr_gene_effect_csv=crispr_csv,
        expected_model_csv_sha256=m_sha,
        expected_crispr_csv_sha256=g_sha,
        hgnc=hgnc,
        trusted_release_manifest={
            "depmap_24q4": {
                f"{m_sha}:{g_sha}": {
                    "release": "DepMap Public 24Q4",
                    "doi": "10.25452/figshare.plus.27993248.v1",
                }
            }
        },
    )
    assert depmap_official.provenance["provenance_verified"] is True
    assert "10.25452/figshare.plus.27993248.v1" in depmap_official.provenance["doi"]

    # Item 13: Conflicting duplicate ModelID (ACH) rows in Model.csv MUST raise ValueError!
    dup_ach_csv = tmp_path / "Model_conflict.csv"
    dup_ach_csv.write_text(
        "ModelID,CellLineName,CellosaurusID,OncotreeLineage\n"
        "ACH-000681,A549,CVCL_0023,Lung\n"
        "ACH-000681,OTHER,CVCL_9999,Skin\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting duplicate ModelID"):
        DepMap24Q4Store.from_files(model_csv=dup_ach_csv, crispr_gene_effect_csv=crispr_csv, hgnc=hgnc)

    # Colliding NCL + NUCLEOLIN columns MUST be flagged ambiguous (None), NOT overwritten!
    spec_drug = PerturbationSpec(
        label="Vorinostat", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
        metadata={"target_genes": ["HDAC1", "NCL", "SHARED_ALIAS", "OLDGENE"]},
    )
    joined = depmap.join_perturbation_spec(spec_drug, cell_line_id="CVCL_0023", hgnc=hgnc)
    assert joined.status == "matched"
    assert joined.hgnc_resolver_sha256 == hgnc_sha
    assert joined.target_gene_effects["HDAC1"] == -0.85
    assert joined.target_gene_effects["NCL"] is None
    assert "NCL" in joined.ambiguous_target_columns

    # Conflicting ACH vs CVCL MUST return 'conflicting_model_ids' (never let ACH silently win!)
    conflict = depmap.lookup_targets(
        item_id="x", target_genes=["HDAC1"], cell_line_id="CVCL_9999", ach_model_id="ACH-000681"
    )
    assert conflict.status == "conflicting_model_ids"
    assert conflict.mean_gene_effect is None

    # Hostile GMT / prior string XSS & CSV formula-escape defense in report.html
    from cellscreen.report import generate_report

    hostile = '=HYPERLINK("http://evil")<script>alert(1)</script>'
    hostile_gmt = tmp_path / "hostile.gmt"
    hostile_gmt.write_text(f"{hostile}\thttps://evil.example\tHDAC1\tMYC\n", encoding="utf-8")
    hostile_sigs, _ = parse_gmt_file(hostile_gmt, hgnc=hgnc)
    assert hostile in hostile_sigs
    h_genes = ["HDAC1", "MYC", "ISG15", "GAPDH"]
    h_run = tmp_path / "hostile-report"
    h_spec = PerturbationSpec(label=hostile, modality="raw", raw_text="x")
    h_man = RunManifest(
        run_id="hostile-run",
        title=hostile,
        dataset="tahoe",
        asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(h_genes),
        perturbations=[h_spec],
    )
    h_store = RunStore(h_run)
    h_store.init(h_man)
    _write_synthetic_item(
        h_store,
        h_man,
        h_man.perturbations[0],
        h_genes,
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32) + 0.5,
    )
    html_text = generate_report(h_run).read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "function csvCell(val)" in html_text

    # Fresh-process empty-cache offline report regeneration (zero network/cache!)
    import os
    import subprocess
    import sys

    sub_env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(tmp_path / "fresh_empty_hf_cache"),
    }
    sub_res = subprocess.run(
        [sys.executable, "-c", f"from cellscreen.report import generate_report; generate_report({str(h_run)!r})"],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub_res.returncode == 0, sub_res.stderr

    # If node is installed, execute the exact csvCell() function extracted from report.html on hostile input!
    if shutil.which("node"):
        m_fn = html_text.split("function csvCell(val) {", 1)[1].split("function downloadBlob", 1)[0]
        js_code = (
            "function csvCell(val) {"
            + m_fn
            + "\nconsole.log(csvCell("
            + json.dumps(hostile)
            + "));"
        )
        n_res = subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True)
        escaped_csv_cell = n_res.stdout.strip()
        assert escaped_csv_cell.startswith("\"'=HYPERLINK")


def test_ws3_controls_transform_pack_preservation_validation_move_resume_and_strict_endpoint1(
    tmp_path: Path,
) -> None:
    assert ASSAY_SCALE_CONTRACTS["sciplex"]["target_sum"] == 1063.0
    # Verify Table M.4 raw-UMI pseudobulking + ln(1 + CP_1063)
    raw_umi = np.full((20, 4), 5.0, dtype=np.float64)
    pb_norm = pseudobulk_and_normalize_counts(raw_umi, k=10, target_sum=1063.0)
    assert pb_norm.shape == (2, 4)
    np.testing.assert_allclose(pb_norm, np.log1p(1063.0 / 4.0), rtol=1e-5)

    # CSV dataset column mismatch rejected
    bad_csv_ds = tmp_path / "bad_ds.csv"
    bad_csv_ds.write_text("dataset,cell_id,MYC,TP53\ntahoe,c0,1.0,2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Controls dataset mismatch"):
        import_controls_file(bad_csv_ds, dataset="sciplex", output_pack_path=tmp_path / "p.json")

    # Item 7: JSON per-cell dataset mismatch rejected + JSON raw_counts applies grouped Table M.4!
    bad_json_ds = tmp_path / "bad_json_ds.json"
    bad_json_ds.write_text(
        json.dumps({"genes": ["MYC", "TP53"], "cells": [{"cell_idx": 0, "dataset": "tahoe", "expression": [1.0, 2.0]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Controls dataset mismatch"):
        import_controls_file(bad_json_ds, dataset="sciplex", output_pack_path=tmp_path / "p2.json")

    raw_json_grouped = tmp_path / "raw_grouped.json"
    raw_json_grouped.write_text(
        json.dumps(
            {
                "dataset": "sciplex",
                "genes": ["MYC", "TP53", "ISG15", "GAPDH"],
                "cells": [
                    {
                        "cell_idx": i,
                        "cell_line": "A549" if i < 10 else "MCF7",
                        "control_type": "DMSO",
                        "bio_prep_id": "PREP_A" if i < 10 else "PREP_M",
                        "expression": [5, 5, 5, 5],
                    }
                    for i in range(20)
                ],
            }
        ),
        encoding="utf-8",
    )
    raw_pack_out = tmp_path / "raw_grouped_pack.json"
    import_controls_file(raw_json_grouped, dataset="sciplex", output_pack_path=raw_pack_out, input_scale="raw_counts")
    raw_loaded = load_controls_pack(raw_pack_out, expected_dataset="sciplex")
    assert len(raw_loaded) == 2
    assert {c.cell_line for c in raw_loaded.values()} == {"A549", "MCF7"}
    assert all(c.control_type == "DMSO" for c in raw_loaded.values())
    np.testing.assert_allclose(raw_loaded[0].ctrl_expr, np.log1p(1063.0 / 4.0), rtol=1e-5)

    # Item 8: Strict pack loader rejects schema_version='99', cell_idx=0.5, nested expression,
    # missing control_digest, unverified 'scale_validated', AND inherits global all-false mask!
    for bad_name, payload_obj, err_match in [
        (
            "bad_schema.json",
            {"schema_version": "99", "dataset": "sciplex", "qualification_status": "reference_unavailable", "gene_order_sha256": compute_gene_order_sha256(["MYC"]), "genes": ["MYC"], "cells": [{"cell_idx": 0, "expression": [1.0], "control_digest": "a"}]},
            "schema_version",
        ),
        (
            "bad_float_idx.json",
            {"schema_version": "1.0", "dataset": "sciplex", "qualification_status": "reference_unavailable", "gene_order_sha256": compute_gene_order_sha256(["MYC"]), "genes": ["MYC"], "cells": [{"cell_idx": 0.5, "expression": [1.0], "control_digest": "a"}]},
            "non-integer cell_idx",
        ),
        (
            "bad_nested_expr.json",
            {"schema_version": "1.0", "dataset": "sciplex", "qualification_status": "reference_unavailable", "gene_order_sha256": compute_gene_order_sha256(["MYC", "TP53"]), "genes": ["MYC", "TP53"], "cells": [{"cell_idx": 0, "expression": [[1.0, 2.0], [3.0, 4.0]], "control_digest": "a"}]},
            "flat 1D numeric",
        ),
        (
            "bad_qual_no_ev.json",
            {"schema_version": "1.0", "dataset": "sciplex", "qualification_status": "scale_validated", "gene_order_sha256": compute_gene_order_sha256(["MYC"]), "genes": ["MYC"], "cells": [{"cell_idx": 0, "expression": [1.0], "control_digest": "a"}]},
            "qualification_evidence",
        ),
        (
            "bad_no_digest.json",
            {"schema_version": "1.0", "dataset": "sciplex", "qualification_status": "reference_unavailable", "gene_order_sha256": compute_gene_order_sha256(["MYC"]), "genes": ["MYC"], "cells": [{"cell_idx": 0, "expression": [1.0]}]},
            "Missing required control_digest",
        ),
    ]:
        bp = tmp_path / bad_name
        bp.write_text(json.dumps(payload_obj), encoding="utf-8")
        with pytest.raises((ValueError, TypeError), match=err_match):
            load_controls_pack(bp, expected_dataset="sciplex")

    # Importer refuses caller-supplied scale_validated without passing qualification_report
    with pytest.raises(ValueError, match="AssayQualificationReport"):
        import_controls_file(
            raw_json_grouped, dataset="sciplex", output_pack_path=tmp_path / "nope.json",
            qualification_status="scale_validated",
        )

    # Global all-false mask MUST be inherited when cell omits per-cell measured_mask!
    gfalse_src = tmp_path / "gfalse.json"
    gfalse_src.write_text(
        json.dumps({"genes": ["MYC", "TP53"], "measured_mask": [False, False], "cells": [{"cell_idx": 0, "expression": [1.0, 2.0]}]}),
        encoding="utf-8",
    )
    gfalse_pack = tmp_path / "gfalse_pack.json"
    import_controls_file(gfalse_src, dataset="sciplex", output_pack_path=gfalse_pack)
    raw_gf = json.loads(gfalse_pack.read_text(encoding="utf-8"))
    del raw_gf["cells"][0]["measured_mask"]
    gfalse_pack.write_text(json.dumps(raw_gf), encoding="utf-8")
    loaded_gf = load_controls_pack(gfalse_pack, expected_dataset="sciplex")
    assert loaded_gf[0].measured_mask is not None and loaded_gf[0].measured_mask.tolist() == [False, False]

    # RunManifest MUST require control_pack_sha256 whenever controls_pack_file is set!
    with pytest.raises(ValueError, match="control_pack_sha256"):
        RunManifest(run_id="no-sha", dataset="sciplex", controls_pack_file="controls_pack.json")

    # CLI sequence: controls import -> init --controls-file <imported_pack.json> preserves EXACT pack bytes & SHA!
    genes = ["ISG15", "IFIT2", "MYC", "TP53", "BAX", "MKI67"]
    ctrl_csv = tmp_path / "custom_sciplex_controls.csv"
    ctrl_csv.write_text(
        "cell_idx,cell_id,cell_line,cell_line_id,control_type,source_evidence,bio_prep_id,"
        + ",".join(genes)
        + "\n0,dmso_a549_0,A549,CVCL_0023,DMSO,GSM4150378,PREP_A1,1.2,0.8,2.1,1.7,0.9,1.5\n",
        encoding="utf-8",
    )
    md_file = tmp_path / "mean_deltas.json"
    md_file.write_text(json.dumps({"ISG15": 0.1, "MYC": -0.05}), encoding="utf-8")
    runner = CliRunner()
    pack_cli_out = tmp_path / "exported_pack.json"
    imp_res = runner.invoke(
        app,
        [
            "controls", "import", str(ctrl_csv), "--dataset", "sciplex",
            "--mean-deltas", str(md_file), "--output", str(pack_cli_out), "--json",
        ],
    )
    assert imp_res.exit_code == 0, imp_res.output
    imp_meta = json.loads(imp_res.output)
    assert imp_meta["mean_delta_source"] == "explicit"

    spec_file = tmp_path / "screen.json"
    spec_file.write_text(
        json.dumps(
            [
                {"label": "Drug 1", "modality": "small_molecule", "drug_name": "D1", "smiles": "CCO", "concentration": "1 uM"},
                {"label": "Drug 2", "modality": "small_molecule", "drug_name": "D2", "smiles": "CCC", "concentration": "1 uM"},
            ]
        ),
        encoding="utf-8",
    )
    orig_dir = tmp_path / "orig-portable-run"
    r_init_ok = runner.invoke(
        app,
        [
            "init", str(orig_dir), "--from", str(spec_file), "--dataset", "sciplex",
            "--controls-file", str(pack_cli_out), "--allow-unvalidated-reference",
        ],
    )
    assert r_init_ok.exit_code == 0, r_init_ok.output
    # Exact pack bytes & SHA-256 preserved unchanged through init!
    assert compute_file_sha256(orig_dir / "controls_pack.json") == imp_meta["pack_sha256"]
    assert RunStore(orig_dir).load_manifest().control_pack_sha256 == imp_meta["pack_sha256"]

    # Item 9: CRLF pack bytes preserved verbatim + in-place fresh run pack allowed + active run pack protected!
    crlf_pack = tmp_path / "crlf_pack.json"
    crlf_bytes = pack_cli_out.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    crlf_pack.write_bytes(crlf_bytes)
    crlf_sha = compute_file_sha256(crlf_pack)
    crlf_run = tmp_path / "crlf-run"
    r_crlf = runner.invoke(
        app,
        [
            "init", str(crlf_run), "--from", str(spec_file), "--dataset", "sciplex",
            "--controls-file", str(crlf_pack), "--allow-unvalidated-reference",
        ],
    )
    assert r_crlf.exit_code == 0, r_crlf.output
    assert (crlf_run / "controls_pack.json").read_bytes() == crlf_bytes
    assert compute_file_sha256(crlf_run / "controls_pack.json") == crlf_sha

    # Active run protection: controls import MUST refuse to overwrite an active run's pinned controls_pack.json!
    with pytest.raises(ValueError, match="Refusing to overwrite pinned controls pack"):
        import_controls_file(ctrl_csv, dataset="sciplex", output_pack_path=crlf_run / "controls_pack.json")

    # In-place fresh run directory with pre-imported controls_pack.json succeeds without tripping existing-state guard!
    inplace_run = tmp_path / "inplace-fresh"
    inplace_run.mkdir()
    inplace_pack = inplace_run / "controls_pack.json"
    inplace_pack.write_bytes(crlf_bytes)
    r_inplace = runner.invoke(
        app,
        [
            "init", str(inplace_run), "--from", str(spec_file), "--dataset", "sciplex",
            "--controls-file", str(inplace_pack), "--allow-unvalidated-reference",
        ],
    )
    assert r_inplace.exit_code == 0, r_inplace.output
    assert compute_file_sha256(inplace_pack) == crlf_sha

    # Preflight MUST raise KeyError when spec requests cell_idx absent from controls pack,
    # EVEN IF an injected control_cells cache is passed!
    bad_idx_dir = tmp_path / "bad-idx-pf"
    m_bad_idx = RunStore(orig_dir).load_manifest().model_copy(
        update={
            "asset_repo_id": "mock/synthetic",
            "perturbations": [PerturbationSpec(label="D99", modality="raw", raw_text="x", cell_idx=99)],
        }
    )
    RunStore(bad_idx_dir).init(m_bad_idx, staged_controls_pack=pack_cli_out)
    loaded_cell0 = load_controls_pack(pack_cli_out, expected_dataset="sciplex")[0]
    with pytest.raises(KeyError, match="cell_idx=99"):
        run_preflight(
            bad_idx_dir,
            probe_server=False,
            token_counter=lambda _s: 100,
            control_cells={99: loaded_cell0},
        )

    # Item 10: Fanner with pre-injected _control_cells MUST NOT bypass controls_pack qualification guard!
    unopt_dir = tmp_path / "unopt-run"
    r_unopt = runner.invoke(
        app,
        ["init", str(unopt_dir), "--from", str(spec_file), "--dataset", "sciplex", "--controls-file", str(pack_cli_out)],
    )
    assert r_unopt.exit_code == 0, r_unopt.output
    fanner_injected = AsyncScreenFanner(RunStore(unopt_dir), decoder=_make_decoder(), control_cells={0: loaded_cell0})
    with pytest.raises(RuntimeError, match="qualification_status="):
        fanner_injected._get_control_cell(RunStore(unopt_dir).load_manifest(), 0)

    # Portable move & resume with exact prompt and c, b, p preservation
    st_orig = RunStore(orig_dir)
    m_orig = st_orig.load_manifest().model_copy(update={"asset_repo_id": "mock/synthetic"})
    st_orig._atomic_write_text(st_orig.manifest_path, m_orig.model_dump_json(indent=2) + "\n")
    dec = _make_decoder()
    seen_prompts: list[str] = []

    def _mock_srv(req: httpx.Request) -> httpx.Response:
        seen_prompts.append(json.loads(req.content.decode("utf-8"))["prompt"])
        return httpx.Response(
            200,
            json={"model": "mock-m", "choices": [{"text": "+ISG15 -MYC", "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 2}},
        )

    async def _run_lim(store_obj: RunStore, lim: int | None = None) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_srv)) as client:
            return await AsyncScreenFanner(store_obj, decoder=dec, http_client=client).run(limit=lim)

    assert asyncio.run(_run_lim(st_orig, lim=1)).completed == 1
    first_prompt = seen_prompts[0]
    vec_part1 = st_orig.load_vectors(st_orig.load_results_raw()[-1].item_id, record=st_orig.load_results_raw()[-1])

    moved_dir = tmp_path / "relocated" / "moved-portable-run"
    moved_dir.parent.mkdir(parents=True)
    shutil.move(str(orig_dir), str(moved_dir))
    st_moved = RunStore(moved_dir)
    assert asyncio.run(_run_lim(st_moved, lim=None)).completed == 2
    assert len(seen_prompts) == 2
    assert first_prompt.split("\nSource:", 1)[1] == seen_prompts[1].split("\nSource:", 1)[1]
    vec_part2 = st_moved.load_vectors(st_moved.load_results_raw()[-1].item_id, record=st_moved.load_results_raw()[-1])
    np.testing.assert_allclose(vec_part1["ctrl_expr"], vec_part2["ctrl_expr"], atol=1e-6)
    np.testing.assert_allclose(vec_part1["baseline"], vec_part2["baseline"], atol=1e-6)
    np.testing.assert_allclose(vec_part1["predicted_expr"], vec_part2["predicted_expr"], atol=1e-6)

    # Item 1 & 2: Strict Section 4A Endpoint 1 probes:
    # (a) 1 gene repeated 17,053 times -> unique coverage 1/18947, MUST FAIL!
    dup_genes_17k = ["MYC"] * 17053
    q_dup_g = qualify_assay_controls(
        "sciplex",
        imported_genes=dup_genes_17k,
        reference_genes=dup_genes_17k,
        imported_controls_by_line={ln: np.ones((2, 17053)) for ln in ("A549", "K562", "MCF7")},
        reference_controls_by_line={ln: np.ones((2, 17053)) for ln in ("A549", "K562", "MCF7")},
        measured_mask=np.ones(17053, dtype=bool),
        heldout_units=[],
        train_units=[],
        training_compounds=set(),
    )
    assert q_dup_g.passed is False
    assert q_dup_g.feature_mask_coverage < 0.001
    assert q_dup_g.promotion_eligible is False

    # (b) Held-out units declaring wrong dataset ('tahoe') or wrong cell_line ('OTHER'), empty training_compounds,
    # and missing reference_provenance MUST FAIL (never scale_validated)!
    comp_pathways = {
        f"{pname}_C{j:02d}": pname
        for p_idx, pname in enumerate(("Epigenetic", "Kinase", "CellCycle", "SmallStratum"))
        for j in range(15 if p_idx < 3 else 4)
    }
    sp_a = generate_sciplex_heldout_split(comp_pathways, training_compounds={"Epigenetic_C00", "Kinase_C00"})
    assert sp_a["n_selected"] == 30
    assert sp_a["selected_strata"] == ["CellCycle", "Epigenetic", "Kinase"]

    bad_ho_units = [
        HeldOutUnit(
            unit_id=f"bad_{i}",
            dataset="tahoe",
            compound_id=c,
            cell_line="OTHER",
            genes=["G0", "G1"],
            ctrl_expr=np.array([1.0, 1.0]),
            baseline=np.array([1.0, 1.0]),
            predicted_expr=np.array([1.5, 1.5]),
            measured_expr=np.array([1.5, 1.5]),
        )
        for i, c in enumerate(sp_a["selected_compounds"])
    ]
    q_spoof = qualify_assay_controls(
        "sciplex",
        imported_genes=["G0", "G1"],
        reference_genes=["G0", "G1"],
        imported_controls_by_line={ln: np.ones((2, 2)) for ln in ("A549", "K562", "MCF7")},
        reference_controls_by_line={ln: np.ones((2, 2)) for ln in ("A549", "K562", "MCF7")},
        measured_mask=np.ones(2, dtype=bool),
        heldout_units=bad_ho_units,
        train_units=[],
        training_compounds=set(),
        frozen_split_compounds=set(sp_a["selected_compounds"]),
    )
    assert q_spoof.passed is False
    assert q_spoof.qualification_status == "reference_unavailable"
    assert q_spoof.promotion_eligible is False
    assert any("dataset" in r for r in q_spoof.reasons)
    assert any("empty" in r.lower() for r in q_spoof.reasons)
    assert any("reference_provenance" in r for r in q_spoof.reasons)

    assert ks_2samp_statistic(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])) == 0.0
    assert ks_2samp_statistic(np.array([0.0, 0.1]), np.array([10.0, 11.0])) == 1.0


def test_ws3_dose_response_masked_scoring_and_context_contrast_condition_scale_guards(
    tmp_path: Path,
) -> None:
    assert pytest.approx(normalize_dose_to_um(100.0, "nM")) == 0.1
    assert pytest.approx(normalize_dose_to_um(0.1, "µM")) == 0.1
    assert pytest.approx(normalize_dose_to_um(1.0, "mM")) == 1000.0

    genes = ["ISG15", "MYC", "TP53", "GAPDH"]
    ctrl = np.array([1.0, 2.0, 1.5, 3.0], dtype=np.float32)
    base = np.array([1.0, 2.0, 1.5, 3.0], dtype=np.float32)

    # Custom control pack masks GAPDH=False -> dose-response MUST exclude GAPDH's huge shift (+100.0)!
    pack_t_src = tmp_path / "pack_t.json"
    pack_t_src.write_text(
        json.dumps({"genes": genes, "measured_mask": [True, True, True, False], "cells": [{"cell_idx": 0, "cell_line": "A549", "expression": ctrl.tolist()}]}),
        encoding="utf-8",
    )
    pack_r_src = tmp_path / "pack_r.json"
    pack_r_src.write_text(
        json.dumps({"genes": genes, "measured_mask": [True, False, True, True], "cells": [{"cell_idx": 0, "cell_line": "MCF7", "expression": ctrl.tolist()}]}),
        encoding="utf-8",
    )
    info_t = import_controls_file(pack_t_src, dataset="sciplex", output_pack_path=tmp_path / "pt.json")
    info_r = import_controls_file(pack_r_src, dataset="sciplex", output_pack_path=tmp_path / "pr.json")

    s1 = PerturbationSpec(
        label="Vorinostat 100 nM 24h", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="100 nM",
        metadata={"compound_id": "Vorinostat", "dose_value": 100, "dose_unit": "nM", "exposure_hours": 24},
    )
    s2 = PerturbationSpec(
        label="Vorinostat 1 uM 24h", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
        metadata={"compound_id": "Vorinostat", "dose_value": 1, "dose_unit": "uM", "exposure_hours": 24},
    )
    # Item 14: 24h vs 72h entries with identical drug/SMILES/concentration MUST get distinct auto item_ids
    # WITHOUT needing replicate_tag, while specs without exposure_hours keep their exact existing IDs!
    s3 = PerturbationSpec(
        label="Vorinostat 1 uM 72h", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
        metadata={"compound_id": "Vorinostat", "dose_value": 1, "dose_unit": "uM", "exposure_hours": 72},
    )
    dir_t = tmp_path / "ctx-target"
    m_t = RunManifest(
        run_id="ctx-t", dataset="sciplex", asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json", control_pack_sha256=info_t["pack_sha256"],
        expected_genes_sha256=info_t["gene_order_sha256"], allow_unvalidated_reference=True,
        perturbations=[s1, s2, s3],
    )
    s1, s2, s3 = m_t.perturbations
    st_t = RunStore(dir_t)
    st_t.init(m_t, staged_controls_pack=tmp_path / "pt.json")
    _write_synthetic_item(
        st_t, m_t, s1, genes, ctrl, base, base + np.array([1.0, 5.0, -0.4, 100.0], dtype=np.float32),
        cell_line="A549", expression_scale="ln_cp1063", control_sha=info_t["cell_digests"][0],
    )
    _write_synthetic_item(
        st_t, m_t, s2, genes, ctrl, base, base + np.array([0.6, -0.4, 0.0, 0.0], dtype=np.float32),
        cell_line="A549", expression_scale="ln_cp1063", control_sha=info_t["cell_digests"][0],
    )
    _write_synthetic_item(
        st_t, m_t, s3, genes, ctrl, base, base + np.array([0.9, -0.7, 0.0, 0.0], dtype=np.float32),
        cell_line="A549", expression_scale="ln_cp1063", control_sha=info_t["cell_digests"][0],
    )

    dr = group_dose_response_series(st_t)
    assert dr["n_series"] == 2
    assert len(dr["exposure_mismatch_groups"]) == 1
    s24 = next(s for s in dr["series"] if s["exposure_hours"] == 24.0)
    assert [p["dose_uM"] for p in s24["points"]] == [0.1, 1.0]
    # Unmeasured GAPDH (+100.0) MUST be excluded from dose max_abs_p_minus_b (leaving MYC = 5.0)!
    assert s24["points"][0]["n_measured_genes"] == 3
    assert pytest.approx(s24["points"][0]["max_abs_p_minus_b"], abs=1e-5) == 5.0

    # Ref run with matched condition (Vorinostat 100 nM 24h) + different dose (1 uM)
    dir_r = tmp_path / "ctx-ref"
    sr_match = PerturbationSpec(
        label="Vorinostat 0.1 uM 24h", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="0.1 uM",
        metadata={"compound_id": "Vorinostat", "dose_value": 0.1, "dose_unit": "uM", "exposure_hours": 24},
    )
    sr_diff_dose = PerturbationSpec(
        label="Vorinostat 1 uM 24h", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
        metadata={"compound_id": "Vorinostat", "dose_value": 1, "dose_unit": "uM", "exposure_hours": 24},
    )
    m_r = RunManifest(
        run_id="ctx-r", dataset="sciplex", asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json", control_pack_sha256=info_r["pack_sha256"],
        expected_genes_sha256=info_r["gene_order_sha256"], allow_unvalidated_reference=True,
        perturbations=[sr_match, sr_diff_dose],
    )
    sr_match, sr_diff_dose = m_r.perturbations
    st_r = RunStore(dir_r)
    st_r.init(m_r, staged_controls_pack=tmp_path / "pr.json")
    _write_synthetic_item(
        st_r, m_r, sr_match, genes, ctrl, base, base + np.array([0.2, 0.0, 0.1, 0.0], dtype=np.float32),
        cell_line="MCF7", expression_scale="ln_cp1063", control_sha=info_r["cell_digests"][0],
    )
    _write_synthetic_item(
        st_r, m_r, sr_diff_dose, genes, ctrl, base, base + np.array([0.2, 0.0, 0.1, 0.0], dtype=np.float32),
        cell_line="MCF7", expression_scale="ln_cp1063", control_sha=info_r["cell_digests"][0],
    )

    # Equivalent normalized dose (100 nM == 0.1 uM, both 24h Vorinostat) succeeds over intersected measured mask!
    ctx = compute_matched_context_contrast(st_t, s1.item_id, st_r, sr_match.item_id)
    assert ctx["contrast_available"] is True and ctx["mask_mismatch"] is True
    assert ctx["n_shared_measured"] == 2
    assert ctx["top_selective_up"] == [{"gene": "ISG15", "context_delta": 0.8}]
    assert ctx["top_selective_down"] == [{"gene": "TP53", "context_delta": -0.5}]

    # Different dose (100 nM vs 1 uM) MUST raise condition mismatch!
    with pytest.raises(ValueError, match="condition mismatch"):
        compute_matched_context_contrast(st_t, s1.item_id, st_r, sr_diff_dose.item_id)

    # Unestablished L1000 placeholder scale MUST raise scale mismatch even when both sides share the placeholder!
    l1_dir = tmp_path / "l1000-ctx"
    m_l1 = RunManifest(
        run_id="l1", dataset="l1000", asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[
            PerturbationSpec(
                item_id="d", label="D", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
                metadata={"compound_id": "Vorinostat", "dose_value": 1, "dose_unit": "uM", "exposure_hours": 24},
            )
        ],
    )
    st_l1 = RunStore(l1_dir)
    st_l1.init(m_l1)
    _write_synthetic_item(
        st_l1, m_l1, m_l1.perturbations[0], genes, ctrl, base, base + 0.1,
        expression_scale="bulk_l1000_reference_required",
    )
    with pytest.raises(ValueError, match="unestablished expression scale"):
        compute_matched_context_contrast(st_l1, "d", st_l1, "d")

    # Item 14: Two unrelated raw treatments with (None, None, None) MUST NOT compare equal!
    raw_dir = tmp_path / "raw-ctx"
    m_raw = RunManifest(
        run_id="raw-ctx", dataset="sciplex", asset_repo_id="mock/synthetic",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[
            PerturbationSpec(item_id="r1", label="Raw 1", modality="raw", raw_text="Treat A"),
            PerturbationSpec(item_id="r2", label="Raw 2", modality="raw", raw_text="Treat B"),
        ],
    )
    st_raw = RunStore(raw_dir)
    st_raw.init(m_raw)
    _write_synthetic_item(st_raw, m_raw, m_raw.perturbations[0], genes, ctrl, base, base + 0.2, expression_scale="ln_cp1063")
    _write_synthetic_item(st_raw, m_raw, m_raw.perturbations[1], genes, ctrl, base, base + 0.1, expression_scale="ln_cp1063")
    with pytest.raises(ValueError, match="unestablished"):
        compute_matched_context_contrast(st_raw, "r1", st_raw, "r2")
    expl_raw = compute_matched_context_contrast(st_raw, "r1", st_raw, "r2", allow_condition_mismatch=True)
    assert expl_raw["exploratory_condition_override"] is True

    # Item 14: Conflicting typed dose vs prompted concentration & negative exposure_hours MUST raise ValueError!
    from cellscreen.analytics import _resolve_spec_dose_um

    bad_dose_spec = PerturbationSpec(
        label="Conflict", modality="small_molecule", drug_name="Vorinostat", smiles="CCO", concentration="1 uM",
        metadata={"dose_value": 5, "dose_unit": "uM"},
    )
    with pytest.raises(ValueError, match="Dose metadata conflict"):
        _resolve_spec_dose_um(bad_dose_spec)

    with pytest.raises(ValueError, match="exposure_hours"):
        RunManifest(
            run_id="neg-exp", dataset="sciplex",
            perturbations=[
                PerturbationSpec(
                    label="Neg", modality="small_molecule", drug_name="D", smiles="CCO", concentration="1 uM",
                    metadata={"exposure_hours": -5},
                )
            ],
        )


def test_gate3_codex_review2_regressions(tmp_path: Path) -> None:
    """Targeted regression tests for every Review #2 probe: numeric schema_version,
    passed=False evidence, JSON parent defaults & mask intersection in raw_counts,
    preflight qualification guard, leading-decimal dose conflict, real_weights_verified='false',
    report heatmap masking, and treatment-row pack cell_line propagation."""
    from cellscreen.analytics import _resolve_spec_dose_um, parse_concentration_string
    from cellscreen.report import _build_report_payload

    # 1. Leading decimal '.5 uM' parsed & conflicts with typed '1 uM'; unparseable prompted dose fails closed!
    assert parse_concentration_string(".5 uM") == (0.5, "uM")
    sp_lead = PerturbationSpec(
        label="LeadDec", modality="small_molecule", drug_name="D", smiles="CCO", concentration=".5 uM",
        metadata={"dose_value": 1.0, "dose_unit": "uM"},
    )
    with pytest.raises(ValueError, match="Dose metadata conflict"):
        _resolve_spec_dose_um(sp_lead)
    sp_unp = PerturbationSpec(
        label="Unp", modality="small_molecule", drug_name="D", smiles="CCO", concentration="high dose",
        metadata={"dose_value": 1.0, "dose_unit": "uM"},
    )
    with pytest.raises(ValueError, match="Cannot reconcile typed dose"):
        _resolve_spec_dose_um(sp_unp)

    # 2. JSON parent defaults (control_type='positive', global measured_mask=[False, True]) resolved BEFORE pseudobulking!
    raw_p = tmp_path / "raw_parent_defaults.json"
    raw_p.write_text(
        json.dumps(
            {
                "dataset": "sciplex",
                "control_type": "positive",
                "measured_mask": [False, True],
                "genes": ["MYC", "TP53"],
                "cells": [
                    {"cell_idx": i, "cell_line": "A549", "expression": [5, 5], **({"measured_mask": [True, True]} if i == 0 else {})}
                    for i in range(10)
                ],
            }
        ),
        encoding="utf-8",
    )
    out_p = tmp_path / "out_parent_pack.json"
    import_controls_file(raw_p, dataset="sciplex", output_pack_path=out_p, input_scale="raw_counts")
    loaded_p = load_controls_pack(out_p, expected_dataset="sciplex")
    assert loaded_p[0].control_type == "positive"
    assert loaded_p[0].measured_mask is not None and loaded_p[0].measured_mask.tolist() == [False, True]

    # 3. Numeric schema_version=1.0 and passed=False qualification_evidence rejected!
    raw_num = json.loads(out_p.read_text(encoding="utf-8"))
    raw_num["schema_version"] = 1.0
    p_num = tmp_path / "num_sv.json"
    p_num.write_text(json.dumps(raw_num), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_controls_pack(p_num, expected_dataset="sciplex")

    raw_pf = json.loads(out_p.read_text(encoding="utf-8"))
    raw_pf["qualification_status"] = "scale_validated"
    raw_pf["qualification_evidence"] = {
        "dataset": "sciplex", "passed": False, "qualification_status": "scale_validated", "promotion_eligible": True
    }
    p_pf = tmp_path / "passed_false.json"
    p_pf.write_text(json.dumps(raw_pf), encoding="utf-8")
    with pytest.raises(ValueError, match="qualification_evidence"):
        load_controls_pack(p_pf, expected_dataset="sciplex")

    # 4. Preflight enforces fanner qualification rule (reference_unavailable without allow_unvalidated_reference -> passed=False!)
    pf_dir = tmp_path / "pf-unopt"
    m_pf = RunManifest(
        run_id="pf-unopt", dataset="sciplex", asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json", control_pack_sha256=compute_file_sha256(out_p),
        expected_genes_sha256=compute_gene_order_sha256(["MYC", "TP53"]),
        allow_unvalidated_reference=False,
        perturbations=[PerturbationSpec(label="D1", modality="raw", raw_text="x", cell_idx=0)],
    )
    RunStore(pf_dir).init(m_pf, staged_controls_pack=out_p)
    pf_res = run_preflight(pf_dir, probe_server=False, token_counter=lambda _s: 100)
    assert pf_res.passed is False
    assert any("qualification_status=" in e for e in pf_res.errors)

    # 5. Export propagates pack cell_line to treatment row when rec.cell_line is None, AND report heatmap masks unmeasured MYC!
    hm_dir = tmp_path / "hm-mask"
    m_hm = RunManifest(
        run_id="hm-mask", dataset="sciplex", asset_repo_id="mock/synthetic",
        controls_pack_file="controls_pack.json", control_pack_sha256=compute_file_sha256(out_p),
        expected_genes_sha256=compute_gene_order_sha256(["MYC", "TP53"]),
        allow_unvalidated_reference=True,
        perturbations=[PerturbationSpec(label="D1", modality="raw", raw_text="x", cell_idx=0)],
    )
    st_hm = RunStore(hm_dir)
    st_hm.init(m_hm, staged_controls_pack=out_p)
    # MYC is unmeasured ([False, True]) with huge +99 shift; TP53 is measured with +0.5 shift!
    _write_synthetic_item(
        st_hm, m_hm, m_hm.perturbations[0], ["MYC", "TP53"],
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([100.0, 1.5], dtype=np.float32),
        cell_idx=0, cell_line=None, control_sha=loaded_p[0].compute_digest(),
    )
    exp_p = build_h5ad_payload(hm_dir, include_controls=True)
    treat_row = next(r for r in exp_p["obs_rows"] if not r["is_control"])
    assert treat_row["cell_line"] == "A549"
    rep_p = _build_report_payload(m_hm, list(st_hm.load_latest_results().values()), store=st_hm)
    assert rep_p["heatmap"]["genes"] == ["TP53"]

    # 6. Endpoint 1 rejects string real_weights_verified='false' and non-string pseudobulk ID [None]
    q_str_bool = qualify_assay_controls(
        "sciplex",
        imported_genes=["MYC"],
        reference_genes=["MYC"],
        imported_controls_by_line={"A549": np.ones((1, 1)), "K562": np.ones((1, 1)), "MCF7": np.ones((1, 1))},
        reference_controls_by_line={"A549": np.ones((100, 1)), "K562": np.ones((100, 1)), "MCF7": np.ones((100, 1))},
        measured_mask=[True],
        heldout_units=[],
        train_units=[],
        training_compounds={"C1"},
        reference_provenance={
            "accession": "GSE139944",
            "sample_accession": "GSM4150378",
            "provenance_verified": True,
            "pseudobulk_ids_by_line": {ln: [f"r_{i}" for i in range(100)] for ln in ("A549", "K562", "MCF7")},
            "imported_pseudobulk_ids_by_line": {"A549": [None], "K562": ["i1"], "MCF7": ["i2"]},
        },
        real_weights_verified="false",  # type: ignore[arg-type]
    )
    assert q_str_bool.promotion_eligible is False
    assert any("real_weights_verified=True" in r for r in q_str_bool.reasons)
    assert any("non-empty strings" in r for r in q_str_bool.reasons)

    # 7. Whitespace-only prompted concentration ' ' MUST fail closed against typed dose metadata!
    sp_ws = PerturbationSpec(
        label="WS", modality="small_molecule", drug_name="D", smiles="CCO", concentration=" ",
        metadata={"dose_value": 1.0, "dose_unit": "uM"},
    )
    with pytest.raises(ValueError, match="Cannot reconcile typed dose"):
        _resolve_spec_dose_um(sp_ws)

    # 8. Nested pinned controls pack (packs/controls.json) protected by upward run-root resolution!
    nested_run = tmp_path / "nested-run"
    nested_pack_dir = nested_run / "packs"
    nested_pack_dir.mkdir(parents=True)
    nested_pack = nested_pack_dir / "controls.json"
    nested_pack.write_bytes(out_p.read_bytes())
    m_nested = RunManifest(
        run_id="nested-run", dataset="sciplex", asset_repo_id="mock/synthetic",
        controls_pack_file="packs/controls.json", control_pack_sha256=compute_file_sha256(nested_pack),
        expected_genes_sha256=compute_gene_order_sha256(["MYC", "TP53"]),
        allow_unvalidated_reference=True,
        perturbations=[PerturbationSpec(label="D1", modality="raw", raw_text="x", cell_idx=0)],
    )
    RunStore(nested_run).init(m_nested)
    with pytest.raises(ValueError, match="Refusing to overwrite pinned controls pack"):
        import_controls_file(raw_p, dataset="sciplex", output_pack_path=nested_pack, input_scale="raw_counts")

    # 9. Training JSON with non-string unit_id=[] MUST raise ValueError!
    bad_tr_json = tmp_path / "bad_tr_uid.json"
    bad_tr_json.write_text(
        json.dumps({"genes": ["MYC", "TP53"], "units": [{"unit_id": [], "dataset": "sciplex", "compound_id": "C", "ctrl_expr": [1, 1], "measured_expr": [1, 1]}]}),
        encoding="utf-8",
    )
    tr_truth = tmp_path / "dummy_tr_truth.json"
    tr_truth.write_text(json.dumps({"genes": ["MYC", "TP53"], "units": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty string 'unit_id'"):
        evaluate_run_against_truth([hm_dir], tr_truth, train_file=bad_tr_json)

    # 10. Default CLI `cellscreen eval` exits 1 when promotion_eligible=False!
    ev_cli = CliRunner().invoke(app, ["eval", str(hm_dir), "--truth", str(tr_truth)])
    assert ev_cli.exit_code == 1
    assert "FAIL (promotion_eligible=False)" in ev_cli.output
