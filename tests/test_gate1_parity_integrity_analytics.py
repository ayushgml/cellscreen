"""Gate 1 verification tests: prompt/parser/decoder parity, vector integrity, Q8 replay, WS-2 analytics, and report repair."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.analytics import (
    DEFAULT_DEATH_SIGNATURE,
    DEFAULT_PROLIFERATION_SIGNATURE,
    DEFAULT_TARGET_SIGNATURE,
    LinearSignature,
    analyze_run,
    compute_szalai_sensitivity,
    cosine_similarity_safe,
    decompose_linear_program,
    score_linear_program,
)
from cellscreen.assets import CellGemmaAssetManager, ControlCellData
from cellscreen.cli import app
from cellscreen.decoder import ExpressionDecoder, within_sign_rank_percentile
from cellscreen.prompts import (
    build_cellgemma_prompt,
    format_perturbation_text,
    format_top_genes,
    parse_residual_genes_detailed,
)
from cellscreen.report import (
    MAX_REPORT_BYTES_100_ITEMS,
    _build_report_payload,
    generate_report,
    render_report_html,
)
from cellscreen.schemas import (
    GeneEffect,
    PerturbationComponent,
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
)
from cellscreen.store import RunStore, compute_gene_order_sha256, validate_vector_archive

runner = CliRunner()


def _make_deterministic_decoder() -> ExpressionDecoder:
    d = 13
    weights = {
        "bn0.weight": np.ones(d, dtype=np.float32),
        "bn0.bias": np.zeros(d, dtype=np.float32),
        "bn0.running_mean": np.zeros(d, dtype=np.float32),
        "bn0.running_var": np.ones(d, dtype=np.float32),
        "mlp.1.weight": np.zeros((4, d), dtype=np.float32),
        "mlp.1.bias": np.zeros(4, dtype=np.float32),
        "mlp.3.weight": np.zeros((1, 4), dtype=np.float32),
        "mlp.3.bias": np.zeros(1, dtype=np.float32),
    }
    weights["mlp.1.weight"][0, 0] = 1.0  # is_up
    weights["mlp.1.weight"][1, 0] = -1.0  # triggers when is_up == 0 with bias 1.0
    weights["mlp.1.bias"][1] = 1.0
    weights["mlp.3.weight"][0, 0] = 0.8
    weights["mlp.3.weight"][0, 1] = -0.8
    return ExpressionDecoder(12, [4], weights)


def test_cli_init_defaults_to_schema_v1_1_and_v1_0_binding_preserved(tmp_path: Path) -> None:
    run_dir = tmp_path / "new-v11-run"
    res = runner.invoke(
        app,
        ["init", str(run_dir), "--example", "tahoe", "--dataset", "norman"],
    )
    assert res.exit_code == 0, res.output
    manifest = RunStore(run_dir).load_manifest()
    assert manifest.schema_version == "1.1"
    assert manifest.effective_prompt_sort_mode() == "upstream_parity"
    assert manifest.effective_parse_mode() == "upstream_repeats"
    assert manifest.effective_collision_policy() == "first_occurrence"
    assert manifest.effective_crispr_direction_mode() == "dataset_aware"

    # Legacy v1.0 manifest binds strictly to v1.0 behavior including knockdown default for Norman
    v10 = RunManifest(schema_version="1.0", run_id="legacy-norman", dataset="norman")
    assert v10.effective_prompt_sort_mode() == "legacy_v1"
    assert v10.effective_parse_mode() == "legacy_dedup_v1"
    assert v10.effective_collision_policy() == "legacy_last_write"
    assert v10.effective_crispr_direction_mode() == "legacy_knockdown_v1"

    # Python RunManifest(...) defaults to 1.1; legacy manifest.json without schema_version loads as 1.0
    py_manifest = RunManifest(run_id="py-new", dataset="norman")
    assert py_manifest.schema_version == "1.1"
    legacy_dir = tmp_path / "legacy-no-version"
    legacy_dir.mkdir()
    (legacy_dir / "manifest.json").write_text(
        json.dumps({"run_id": "old", "dataset": "norman", "perturbations": []}),
        encoding="utf-8",
    )
    loaded_legacy = RunStore(legacy_dir).load_manifest()
    assert loaded_legacy.schema_version == "1.0"
    assert loaded_legacy.effective_crispr_direction_mode() == "legacy_knockdown_v1"


def test_format_top_genes_upstream_parity_vs_legacy_on_ties() -> None:
    genes = [f"G{i}" for i in range(12)]
    vals = np.array([0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)

    upstream = format_top_genes(vals, genes, k=6, sort_mode="upstream_parity")
    expected_upstream = " ".join(
        [genes[int(i)] for i in np.argsort(vals)[::-1] if vals[i] > 0][:6]
    )
    assert upstream == expected_upstream

    legacy = format_top_genes(vals, genes, k=6, sort_mode="legacy_v1")
    pos = np.flatnonzero(vals > 0)
    expected_legacy = " ".join(genes[int(i)] for i in pos[np.argsort(vals[pos])[::-1]][:6])
    assert legacy == expected_legacy

    prompt = build_cellgemma_prompt("Drug name: X\nDrug SMILES: C\nConcentration: 1 uM", genes, vals, vals)
    assert prompt.endswith("\nTarget: ")


def test_norman_crispra_direction_wiring_single_combinatorial_and_v10_resume() -> None:
    kg = {
        "MYC": "MYC regulates proliferation.",
        "CEBPA": "CEBPA is a lineage transcription factor.",
    }
    single = PerturbationSpec(label="CEBPA", modality="crispr", gene="CEBPA")
    assert (
        format_perturbation_text(
            single, kg_sentences=kg, dataset="norman", direction_mode="dataset_aware"
        )
        == "Gene activation: CEBPA is a lineage transcription factor."
    )
    # v1.0 resume binding preserves legacy knockdown default on Norman
    assert (
        format_perturbation_text(
            single, kg_sentences=kg, dataset="norman", direction_mode="legacy_knockdown_v1"
        )
        == "Gene knockdown: CEBPA is a lineage transcription factor."
    )
    assert (
        format_perturbation_text(single, kg_sentences=kg, dataset="k562")
        == "Gene knockdown: CEBPA is a lineage transcription factor."
    )

    explicit = PerturbationSpec(
        label="MYC act", modality="crispr", gene="MYC", direction="activation"
    )
    assert (
        format_perturbation_text(explicit, kg_sentences=kg, dataset="k562")
        == "Gene activation: MYC regulates proliferation."
    )

    combo = PerturbationSpec(
        label="MYC+CEBPA",
        modality="combinatorial",
        components=[
            PerturbationComponent(modality="crispr", gene="MYC"),
            PerturbationComponent(modality="crispr", gene="CEBPA", direction="knockdown"),
        ],
    )
    assert format_perturbation_text(combo, kg_sentences=kg, dataset="norman") == (
        "Gene activation: MYC regulates proliferation.\n"
        "Gene knockdown: CEBPA is a lineage transcription factor."
    )


def test_parser_modes_and_decoder_collision_policies() -> None:
    dec = _make_deterministic_decoder()
    genes = ["MYC", "TP53", "CDKN1A", "GAPDH"]
    g2i = {g: i for i, g in enumerate(genes)}
    ctrl = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    base = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)

    raw = "+MYC -TP53 -TP53 -MYC +FAKE garbage"
    p_dedup = parse_residual_genes_detailed(raw, g2i, parse_mode="legacy_dedup_v1")
    assert p_dedup.up == ["MYC"]
    assert p_dedup.down == ["TP53", "MYC"]
    assert p_dedup.repeated_tokens_ignored == 1
    assert p_dedup.dual_sign_genes == ["MYC"]
    assert p_dedup.unknown_tokens == ["+FAKE", "garbage"]

    p_rep = parse_residual_genes_detailed(raw, g2i, parse_mode="upstream_repeats")
    assert p_rep.down == ["TP53", "TP53", "MYC"]
    assert p_rep.repeated_tokens_ignored == 0

    r_first = dec.reconstruct(
        raw, genes, ctrl, base, parse_mode="legacy_dedup_v1", collision_policy="first_occurrence"
    )
    r_drop = dec.reconstruct(
        raw, genes, ctrl, base, parse_mode="legacy_dedup_v1", collision_policy="drop_ambiguous"
    )
    r_legacy = dec.reconstruct(
        raw, genes, ctrl, base, parse_mode="legacy_dedup_v1", collision_policy="legacy_last_write"
    )

    assert r_first.residual_vec[0] > 0.0
    assert r_legacy.residual_vec[0] < 0.0
    assert r_drop.residual_vec[0] == 0.0
    assert r_drop.residual_vec[1] < 0.0


def test_within_sign_rank_percentile_bounds() -> None:
    assert within_sign_rank_percentile(0, 1) == 1.0
    assert within_sign_rank_percentile(0, 10) == 1.0
    assert within_sign_rank_percentile(9, 10) == 0.0
    assert within_sign_rank_percentile(0, 0) is None
    for n in (1, 2, 5, 50, 2000):
        for r in (0, n // 2, n - 1):
            p = within_sign_rank_percentile(r, n)
            assert p is not None and 0.0 <= p <= 1.0


def test_vector_validation_edge_cases_path_containment_and_unified_validity_gate(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    spec = PerturbationSpec(
        label="Drug A",
        modality="small_molecule",
        drug_name="DrugA",
        smiles="CCO",
        concentration="1 uM",
    )
    long_gene = "ENSG_LONG_FEATURE_IDENTIFIER_EXCEEDING_32_CHARS"
    genes = [long_gene, "MYC", "TP53"]
    manifest = RunManifest(
        schema_version="1.1",
        run_id="integrity-test",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[spec],
    )
    spec = manifest.perturbations[0]
    store = RunStore(run_dir)
    store.init(manifest)

    # Path containment rejects traversal in BOTH record.vector_file and legacy item_id
    with pytest.raises(ValueError, match="Unsafe"):
        store.resolve_vector_path("../../escape", require_vector_file=False)
    bad_rec = ScreenResultRecord(
        item_id="safe-id",
        label="Escape",
        modality="small_molecule",
        dataset="tahoe",
        cell_idx=0,
        status="ok",
        vector_file="../escape.npz",
    )
    with pytest.raises(ValueError, match="Unsafe vector path"):
        store.resolve_vector_path("safe-id", record=bad_rec)

    # Complex array rejected
    complex_npz = tmp_path / "complex.npz"
    np.savez(
        complex_npz,
        genes=np.array(["MYC", "TP53"]),
        ctrl_expr=np.array([1.0 + 1.0j, 2.0 + 0.0j]),
        baseline=np.array([1.0, 2.0], dtype=np.float32),
        predicted_expr=np.array([1.0, 2.0], dtype=np.float32),
        predicted_lfc=np.array([0.0, 0.0], dtype=np.float32),
    )
    assert not validate_vector_archive(complex_npz).is_valid

    # Float64 -> Float32 overflow (1e39 -> inf -> NaN diff) rejected
    overflow_npz = tmp_path / "overflow.npz"
    big = np.array([1e39, 1.0], dtype=np.float64)
    np.savez(
        overflow_npz,
        genes=np.array(["MYC", "TP53"]),
        ctrl_expr=big,
        baseline=big,
        predicted_expr=big,
        predicted_lfc=np.zeros(2, dtype=np.float64),
    )
    assert not validate_vector_archive(overflow_npz).is_valid

    # Duplicate gene symbols rejected
    dup_npz = tmp_path / "dup.npz"
    np.savez(
        dup_npz,
        genes=np.array(["MYC", "myc"]),
        ctrl_expr=np.array([1.0, 2.0], dtype=np.float32),
        baseline=np.array([1.0, 2.0], dtype=np.float32),
        predicted_expr=np.array([1.0, 2.0], dtype=np.float32),
        predicted_lfc=np.array([0.0, 0.0], dtype=np.float32),
    )
    assert not validate_vector_archive(dup_npz).is_valid

    # UTF-8 byte-string (S dtype) genes decode cleanly
    bytes_npz = tmp_path / "bytes.npz"
    np.savez(
        bytes_npz,
        genes=np.array([b"MYC", b"TP53"], dtype="S8"),
        ctrl_expr=np.array([1.0, 2.0], dtype=np.float32),
        baseline=np.array([1.0, 2.0], dtype=np.float32),
        predicted_expr=np.array([1.5, 2.0], dtype=np.float32),
        predicted_lfc=np.array([0.5, 0.0], dtype=np.float32),
    )
    assert validate_vector_archive(bytes_npz, expected_genes=["MYC", "TP53"]).is_valid

    # Dynamic gene dtype (>32 chars), audit, and unified validity gate
    ctrl = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    base = np.array([1.2, 1.8, 3.1], dtype=np.float32)
    pred = np.array([1.5, 1.4, 3.1], dtype=np.float32)
    lfc = (pred - ctrl).astype(np.float32)

    rel, sha = store.save_vectors_with_digest(spec.item_id, genes, ctrl, base, pred, lfc)
    val = validate_vector_archive(run_dir / rel, expected_genes=genes, expected_sha256=sha)
    assert val.is_valid
    loaded_direct = store.load_vectors(
        spec.item_id,
        record=ScreenResultRecord(
            item_id=spec.item_id, label=spec.label, modality=spec.modality,
            dataset="tahoe", cell_idx=0, status="ok", vector_file=rel,
        ),
    )
    assert str(loaded_direct["genes"][0]) == long_gene

    cfg_fp = compute_config_fingerprint(manifest, spec)
    rec = ScreenResultRecord(
        item_id=spec.item_id,
        label=spec.label,
        modality=spec.modality,
        dataset="tahoe",
        cell_idx=0,
        status="ok",
        condition_sha256=compute_condition_digest(manifest, spec),
        execution_fingerprint=cfg_fp,
        config_fingerprint=cfg_fp,
        vector_file=rel,
        vector_sha256=sha,
        provenance_status="recorded",
    )
    with store.results_path.open("w", encoding="utf-8") as fh:
        fh.write("{bad-middle-json}\n")
        fh.write(rec.model_dump_json() + "\n")
        fh.write('{"item_id": "truncated-tail')

    orphan_rel = store.save_vectors("orphan-id", genes, ctrl, base, pred, lfc)
    audit = store.audit_storage()
    assert audit.malformed_middle_lines == [1]
    assert audit.truncated_tail_line == 3
    assert audit.invalid_vector_records == {}
    assert orphan_rel in audit.orphan_vector_files
    assert store.status().completed == 1
    assert store.pending_perturbations() == []

    # Corrupting the NPZ MUST fail status(), pending_perturbations(), analyze_run(), and report!
    (run_dir / rel).write_bytes(b"corrupted-not-a-zip")
    st = store.status()
    assert st.completed == 0
    assert st.pending == 1
    assert spec.item_id in st.invalid_vector_ids
    assert len(store.pending_perturbations()) == 1
    assert analyze_run(store, write_sidecar=False)["items"] == {}
    rep_html = generate_report(run_dir).read_text(encoding="utf-8")
    assert "Invalid vector archive" in rep_html


def test_replay_v1_record_verifies_all_five_arrays_and_truthful_provenance(tmp_path: Path) -> None:
    dec = _make_deterministic_decoder()
    genes = ["MYC", "TP53", "CDKN1A", "GAPDH"]
    ctrl = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    base = np.array([1.2, 2.1, 2.9, 4.0], dtype=np.float32)
    cell = ControlCellData(
        dataset="tahoe",
        cell_idx=0,
        genes=genes,
        ctrl_expr=ctrl,
        baseline=base,
        mean_delta=(base - ctrl).astype(np.float32),
        cell_metadata={},
        cell_line="A549",
        cell_line_id="CVCL_0023",
        expression_scale="ln_cp1543",
    )
    raw = "+MYC -TP53"
    recon = dec.reconstruct(
        raw, genes, ctrl, base, parse_mode="legacy_dedup_v1", collision_policy="legacy_last_write"
    )

    run_dir = tmp_path / "v10-run"
    spec = PerturbationSpec(label="Legacy Drug", modality="small_molecule", drug_name="D", smiles="C", concentration="1 uM")
    manifest = RunManifest(
        schema_version="1.0",
        run_id="v10-replay",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[spec],
    )
    store = RunStore(run_dir)
    store.init(manifest)
    rel = store.save_vectors(spec.item_id, genes, ctrl, base, recon.predicted_expr, recon.predicted_lfc)
    rec = ScreenResultRecord(
        item_id=spec.item_id,
        label=spec.label,
        modality=spec.modality,
        dataset="tahoe",
        cell_idx=0,
        status="ok",
        raw_text=raw,
        up_genes=recon.up_genes,
        down_genes=recon.down_genes,
        top_up=recon.top_up,
        top_down=recon.top_down,
        n_up=len(recon.up_genes),
        n_down=len(recon.down_genes),
        vector_file=rel,
    )
    store.append_result(rec)

    # Without verified replay, digestless v1.0 NPZ MUST be labeled 'unknown' (not 'reconstructed')
    an_unreplayed = analyze_run(store, write_sidecar=False)
    assert an_unreplayed["items"][spec.item_id]["provenance_status"] == "unknown"
    assert an_unreplayed["items"][spec.item_id]["digest_source"] == "computed_from_disk_unreplayed"

    # With verified replay, all 5 arrays pass and provenance becomes 'reconstructed'
    rep = store.replay_v1_record(rec, dec, cell, tol=1e-6)
    assert rep.passed
    assert rep.provenance_status == "reconstructed"
    assert rep.max_ctrl_diff <= 1e-6
    assert rep.max_baseline_diff <= 1e-6
    an_replayed = analyze_run(store, verified_replays={spec.item_id: rep}, write_sidecar=False)
    assert an_replayed["items"][spec.item_id]["provenance_status"] == "reconstructed"
    assert an_replayed["items"][spec.item_id]["digest_source"] == "reconstructed_verified"

    # Tampering baseline (while keeping predicted_lfc == predicted_expr - ctrl_expr) MUST fail replay
    tampered_base = base + 0.5
    store.save_vectors(spec.item_id, genes, ctrl, tampered_base, recon.predicted_expr, recon.predicted_lfc)
    rep_tampered = store.replay_v1_record(rec, dec, cell, tol=1e-6)
    assert not rep_tampered.passed
    assert rep_tampered.max_baseline_diff >= 0.49

    # Mismatched replay item_id or digest MUST NOT grant reconstructed_verified;
    # nor may an unverified provenance_status string on a digestless record
    store.save_vectors(spec.item_id, genes, ctrl, base, recon.predicted_expr, recon.predicted_lfc)
    wrong_id_replay = type(rep)(
        item_id="other-item",
        passed=True,
        provenance_status="reconstructed",
        vector_sha256=rep.vector_sha256,
        max_ctrl_diff=0.0,
        max_baseline_diff=0.0,
        max_expr_diff=0.0,
        max_lfc_diff=0.0,
        max_decomp_diff=0.0,
    )
    an_wrong = analyze_run(store, verified_replays={spec.item_id: wrong_id_replay}, write_sidecar=False)
    assert an_wrong["items"][spec.item_id]["provenance_status"] == "unknown"
    assert an_wrong["items"][spec.item_id]["digest_source"] == "computed_from_disk_unreplayed"

    claimed_rec = rec.model_copy(update={"provenance_status": "reconstructed", "vector_sha256": None})
    store.results_path.write_text(claimed_rec.model_dump_json() + "\n", encoding="utf-8")
    an_claimed = analyze_run(store, write_sidecar=False)
    assert an_claimed["items"][spec.item_id]["provenance_status"] == "unknown"


def test_codex_followup_integrity_edge_cases(tmp_path: Path) -> None:
    """Verify U+2028/U+2029 JSONL safety, auxiliary object NPZ isolation, float64 L2, alias T∩D, scale mix, and missing-vector state."""
    from cellscreen.report import _safe_json_for_script

    run_dir = tmp_path / "edge-run"
    spec1 = PerturbationSpec(label="sample\u2028one\u2029two", modality="small_molecule", drug_name="A", smiles="C", concentration="1 uM")
    spec2 = PerturbationSpec(label="Drug Two", modality="small_molecule", drug_name="B", smiles="CC", concentration="1 uM")
    genes = ["NCL", "MYC"]
    manifest = RunManifest(
        schema_version="1.1",
        run_id="edge-test",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=[spec1, spec2],
    )
    store = RunStore(run_dir)
    store.init(manifest)

    # 1. NPZ with auxiliary pickled object array + huge finite float32 (1e20)
    npz_path = store.vectors_dir / f"{spec1.item_id}.npz"
    np.savez(
        npz_path,
        genes=np.array(genes),
        ctrl_expr=np.array([0.0, 0.0], dtype=np.float32),
        baseline=np.array([0.0, 0.0], dtype=np.float32),
        predicted_expr=np.array([1e20, 0.0], dtype=np.float32),
        predicted_lfc=np.array([1e20, 0.0], dtype=np.float32),
        extra_obj=np.array([{"untrusted": 1}], dtype=object),
    )
    from cellscreen.store import compute_file_sha256

    sha1 = compute_file_sha256(npz_path)
    cfg_fp1 = compute_config_fingerprint(manifest, spec1)
    rec1 = ScreenResultRecord(
        item_id=spec1.item_id, label=spec1.label, modality=spec1.modality,
        dataset="tahoe", cell_idx=0, status="ok", raw_text="+NCL",
        up_genes=["NCL"], down_genes=[], n_up=1, n_down=0,
        condition_sha256=compute_condition_digest(manifest, spec1),
        execution_fingerprint=cfg_fp1, config_fingerprint=cfg_fp1,
        vector_file=f"vectors/{spec1.item_id}.npz", vector_sha256=sha1,
        provenance_status="recorded", expression_scale="custom_scale",
    )
    rec2 = ScreenResultRecord(
        item_id=spec2.item_id, label=spec2.label, modality=spec2.modality,
        dataset="tahoe", cell_idx=0, status="ok", raw_text="",
        up_genes=[], down_genes=[], n_up=0, n_down=0,
        expression_scale=None,
    )
    store.append_result(rec1)

    # U+2028/U+2029 inside JSONL must NOT split into malformed lines
    audit = store.audit_storage()
    assert audit.malformed_middle_lines == []
    assert audit.truncated_tail_line is None
    assert len(audit.valid_records) == 1

    # load_vectors loads only the 5 required arrays (never failing on extra_obj)
    loaded = store.load_vectors(spec1.item_id, record=rec1)
    assert set(loaded.keys()) == {"genes", "ctrl_expr", "baseline", "predicted_expr", "predicted_lfc"}

    # Float64 L2 norm stays finite and _safe_json_for_script never emits Infinity/NaN
    payload = _build_report_payload(manifest, [rec1], store=store)
    assert np.isfinite(payload["items"][0]["l2_p_minus_b"])
    assert "Infinity" not in _safe_json_for_script(payload)
    assert payload["items"][0]["parse_diagnostics"]["n_up_parsed"] == 1
    assert payload["items"][0]["parse_diagnostics"]["empty_completion"] is False
    assert payload["items"][0]["parse_diagnostics"]["zero_valid_tokens"] is False

    # Mixed scale records (custom_scale + None->ln_cp1543) report BOTH scales
    mixed_payload = _build_report_payload(manifest, [rec1, rec2], store=None)
    assert "custom_scale" in mixed_payload["expression_scale"]
    assert "ln_cp1543" in mixed_payload["expression_scale"]

    # store=None with no summary effects marks vectors_unavailable (NOT zero_increment_only) and None metrics
    unavail_payload = _build_report_payload(manifest, [rec2], store=None)
    assert unavail_payload["heatmap"]["vectors_unavailable"] is True
    assert unavail_payload["heatmap"]["zero_increment_only"] is False
    assert unavail_payload["items"][0]["max_abs_p_minus_b"] is None
    assert unavail_payload["items"][0]["l2_p_minus_b"] is None
    assert unavail_payload["items"][0]["parse_diagnostics"]["empty_completion"] is True
    assert unavail_payload["items"][0]["parse_diagnostics"]["zero_valid_tokens"] is False

    # Alias-aware T ∩ D overlap: target={"NCL"} overlaps G2M's NUCLEOLIN -> NCL
    ncl_target = LinearSignature.uniform("NCL_ONLY", ["NCL"])
    sz = compute_szalai_sensitivity(
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([2.0, 1.0], dtype=np.float32),
        ["NCL", "MYC"],
        target_signature=ncl_target,
    )
    assert "NCL" in sz["overlap_with_death_prolif_genes"]
    assert sz["target_overlap_excluded"]["coverage_n"] == 0
    assert sz["target_overlap_excluded"]["score_model_increment"] is None

    # Bare CR whitespace inside a JSONL line is NOT split when reading with newline=""
    cr_line = rec1.model_dump_json().replace(",", ",\r", 1) + "\n"
    with store.results_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(cr_line)
    audit_cr = store.audit_storage()
    assert audit_cr.malformed_middle_lines == []
    assert audit_cr.truncated_tail_line is None
    assert len(audit_cr.valid_records) == 1

    # Independent max_abs_model_increment & l2_model_increment resolution when store=None
    rec_l2_only = rec2.model_copy(update={"l2_model_increment": 5.0, "max_abs_model_increment": None})
    rec_max_only = rec2.model_copy(
        update={"item_id": "max-only", "l2_model_increment": 0.0, "max_abs_model_increment": 4.0}
    )
    ind_payload = _build_report_payload(manifest, [rec_l2_only, rec_max_only], store=None)
    ind_by_id = {i["item_id"]: i for i in ind_payload["items"]}
    assert ind_by_id[rec_l2_only.item_id]["l2_p_minus_b"] == 5.0
    assert ind_by_id[rec_l2_only.item_id]["max_abs_p_minus_b"] is None
    assert ind_by_id["max-only"]["max_abs_p_minus_b"] == 4.0
    assert ind_by_id["max-only"]["l2_p_minus_b"] == 0.0

    # Full-precision active-contrast inspector ranking: 1.00004 beats 6 genes at 1.00001
    seven_effs = [
        GeneEffect(
            gene=g, direction="up", rank=i, control_expr=1.0, baseline_expr=1.0,
            predicted_expr=1.0 + v, lfc=v, residual_delta=v,
        )
        for i, (g, v) in enumerate(
            [("A", 1.00001), ("B", 1.00001), ("C", 1.00001), ("D", 1.00001),
             ("E", 1.00001), ("F", 1.00001), ("G", 1.00004)]
        )
    ]
    rec_prec = rec2.model_copy(update={"item_id": "prec", "top_up": seven_effs, "n_up": 7})
    prec_payload = _build_report_payload(manifest, [rec_prec], store=None)
    assert prec_payload["items"][0]["top_up"][0]["gene"] == "G"

    # Per-item overlap overrides preserved in compact programs
    two_item_an = {
        "items": {
            spec1.item_id: {"programs": {**sz, "overlap_with_death_prolif_count": 1, "overlap_with_death_prolif_genes": ["NCL"]}},
            spec2.item_id: {"programs": {**sz, "overlap_with_death_prolif_count": 0, "overlap_with_death_prolif_genes": []}},
        }
    }
    ov_payload = _build_report_payload(manifest, [rec1, rec2], store=None, analysis=two_item_an)
    ov_by_id = {i["item_id"]: i for i in ov_payload["items"]}
    assert ov_payload["program_meta"]["overlap_genes"] == ["NCL"]
    assert ov_by_id[spec2.item_id]["programs"]["overlap_count"] == 0
    assert ov_by_id[spec2.item_id]["programs"]["overlap_genes"] == []

    # Per-item overlap overrides preserved even with overlap-only program dicts (no signatures)
    ov_only_an = {
        "items": {
            spec1.item_id: {"programs": {"overlap_with_death_prolif_count": 1, "overlap_with_death_prolif_genes": ["AAA"]}},
            spec2.item_id: {"programs": {"overlap_with_death_prolif_count": 0, "overlap_with_death_prolif_genes": []}},
        }
    }
    ov_only_payload = _build_report_payload(manifest, [rec1, rec2], store=None, analysis=ov_only_an)
    ov_only_by_id = {i["item_id"]: i for i in ov_only_payload["items"]}
    assert ov_only_payload["program_meta"]["overlap_count"] == 1
    assert ov_only_payload["program_meta"]["overlap_genes"] == ["AAA"]
    assert ov_only_by_id[spec2.item_id]["programs"]["overlap_count"] == 0
    assert ov_only_by_id[spec2.item_id]["programs"]["overlap_genes"] == []

    # Contradictory manifest expected_genes_sha256 fails EVEN when expected_genes is passed
    bad_digest_manifest = manifest.model_copy(update={"expected_genes_sha256": "0" * 64})
    store._atomic_write_text(
        store.manifest_path,
        bad_digest_manifest.model_dump_json(indent=2) + "\n",
    )
    assert not store.validate_record_vector(rec1, expected_genes=genes).is_valid


def test_ws2_linear_program_additivity_alias_zero_coverage_and_szalai() -> None:
    assert len(DEFAULT_TARGET_SIGNATURE.weights) == 97
    assert len(DEFAULT_DEATH_SIGNATURE.weights) == 161
    assert len(DEFAULT_PROLIFERATION_SIGNATURE.weights) == 200

    # Include canonical HGNC symbol NCL so MSigDB G2M alias NUCLEOLIN -> NCL resolves cleanly
    genes = list(DEFAULT_TARGET_SIGNATURE.weights.keys())[:20] + [
        "BAX", "CASP3", "MKI67", "CDK1", "NCL", "GAPDH"
    ]
    rng = np.random.default_rng(123)
    ctrl = rng.uniform(0.5, 3.0, size=len(genes)).astype(np.float32)
    base = np.maximum(0.0, ctrl + rng.normal(0.0, 0.2, size=len(genes))).astype(np.float32)
    pred = np.maximum(0.0, base + rng.normal(0.1, 0.3, size=len(genes))).astype(np.float32)

    decomp = decompose_linear_program(ctrl, base, pred, genes, DEFAULT_TARGET_SIGNATURE)
    assert decomp.coverage_n == 20
    assert len(decomp.missing_genes) == 97 - 20  # Full missing list (never truncated to 15)
    assert decomp.score_total is not None
    assert decomp.score_model_increment is not None
    assert decomp.score_baseline_shift is not None
    assert pytest.approx(decomp.score_total, abs=1e-12) == (
        decomp.score_model_increment + decomp.score_baseline_shift
    )

    g2m = decompose_linear_program(ctrl, base, pred, genes, DEFAULT_PROLIFERATION_SIGNATURE)
    assert g2m.resolved_aliases == {"NUCLEOLIN": "NCL"}
    assert "NUCLEOLIN" not in g2m.missing_genes

    unmapped_sig = LinearSignature.uniform("UNMAPPED", ["NO_SUCH_GENE_1", "NO_SUCH_GENE_2"])
    s_none, cov, missing = score_linear_program(pred - ctrl, genes, unmapped_sig)
    assert s_none is None
    assert cov == 0
    assert len(missing) == 2

    assert cosine_similarity_safe(np.zeros(5), np.ones(5)) is None
    assert cosine_similarity_safe(np.ones(5), np.ones(5)) == pytest.approx(1.0)

    sz = compute_szalai_sensitivity(
        ctrl,
        base,
        pred,
        genes,
        target_signature=DEFAULT_TARGET_SIGNATURE,
        death_signature=DEFAULT_DEATH_SIGNATURE,
        proliferation_signature=DEFAULT_PROLIFERATION_SIGNATURE,
        n_degs=42,
    )
    expected_overlap = sorted(
        set(DEFAULT_TARGET_SIGNATURE.weights)
        & (set(DEFAULT_DEATH_SIGNATURE.weights) | set(DEFAULT_PROLIFERATION_SIGNATURE.weights))
    )
    assert sz["overlap_with_death_prolif_genes"] == expected_overlap
    assert sz["target_overlap_excluded"]["signature_size"] == 97 - len(expected_overlap)
    assert "GR growth-rate" in sz["caveat"]


def test_report_realistic_100_item_ceiling_states_zero_increment_and_xss_safety(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "size-run"
    n_genes = 2000
    genes = [f"GENE{i}" for i in range(n_genes)]
    # Plant Hallmark genes at the front for rich program contributors
    planted = list(DEFAULT_TARGET_SIGNATURE.weights.keys())[:25] + ["BAX", "CASP3", "MKI67", "NCL"]
    for i, g in enumerate(planted):
        genes[i] = g

    specs = [
        PerturbationSpec(
            label=f"Compound {i}" if i > 0 else 'Hostile <img src=x onerror=alert(1)> =CMD|"/C calc"!A0',
            modality="small_molecule",
            drug_name=f"Comp{i}",
            smiles="CCO",
            concentration=f"{i + 1} uM",
        )
        for i in range(100)
    ]
    manifest = RunManifest(
        schema_version="1.1",
        run_id="hundred-item-ceiling",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        collision_policy="drop_ambiguous",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=specs,
    )
    specs = list(manifest.perturbations)
    store = RunStore(run_dir)
    store.init(manifest)

    ctrl = np.linspace(0.5, 2.5, n_genes, dtype=np.float32)
    base = np.maximum(0.0, ctrl + 0.12).astype(np.float32)

    for idx, spec in enumerate(specs):
        pred = base.copy()
        if idx == 98:
            # Non-empty completion with 0 valid assay gene tokens
            raw_text = "+NOT_A_GENE -FAKE_SYMBOL garbage"
            up_list, down_list, top_up, top_down = [], [], [], []
        elif idx == 99:
            # True empty completion
            raw_text = ""
            up_list, down_list, top_up, top_down = [], [], [], []
        else:
            # Realistic Q8 density: 44 parsed genes (22 up + 22 down) + 1 dual-sign gene on item 0
            up_idxs = list(range(22))
            dn_idxs = list(range(22, 44))
            up_list = [genes[i] for i in up_idxs]
            down_list = [genes[i] for i in dn_idxs]
            for j, gi in enumerate(up_idxs):
                pred[gi] = base[gi] + 0.55 - 0.015 * j + 0.0005 * idx
            for j, gi in enumerate(dn_idxs):
                pred[gi] = max(0.0, base[gi] - 0.45 + 0.01 * j)
            toks = [f"+{g}" for g in up_list] + [f"-{g}" for g in down_list]
            if idx == 0:
                # Dual-sign collision on genes[0] -> dropped under drop_ambiguous -> rank N/A
                # Keep genes[1] highest overall so item 0 stays in the top-28 heatmap rows
                toks.append(f"-{genes[0]}")
                pred[0] = base[0]
                pred[1] = base[1] + 1.25
            raw_text = " ".join(toks)
            top_up = [
                GeneEffect(
                    gene=genes[gi],
                    direction="up",
                    rank=j,
                    control_expr=float(ctrl[gi]),
                    baseline_expr=float(base[gi]),
                    predicted_expr=float(pred[gi]),
                    lfc=float(pred[gi] - ctrl[gi]),
                    residual_delta=float(pred[gi] - base[gi]),
                )
                for j, gi in enumerate(up_idxs[:12])
            ]
            top_down = [
                GeneEffect(
                    gene=genes[gi],
                    direction="down",
                    rank=j,
                    control_expr=float(ctrl[gi]),
                    baseline_expr=float(base[gi]),
                    predicted_expr=float(pred[gi]),
                    lfc=float(pred[gi] - ctrl[gi]),
                    residual_delta=float(pred[gi] - base[gi]),
                )
                for j, gi in enumerate(dn_idxs[:12])
            ]
        lfc = (pred - ctrl).astype(np.float32)
        rel, sha = store.save_vectors_with_digest(spec.item_id, genes, ctrl, base, pred, lfc)
        cfg_fp = compute_config_fingerprint(manifest, spec)
        store.append_result(
            ScreenResultRecord(
                item_id=spec.item_id,
                label=spec.label,
                modality=spec.modality,
                dataset="tahoe",
                cell_idx=0,
                status="ok",
                raw_text=raw_text,
                up_genes=up_list,
                down_genes=down_list,
                top_up=top_up,
                top_down=top_down,
                n_up=len(up_list),
                n_down=len(down_list),
                max_abs_lfc=float(np.max(np.abs(lfc))),
                max_abs_model_increment=float(np.max(np.abs(pred - base))),
                l2_lfc=float(np.linalg.norm(lfc)),
                l2_model_increment=float(np.linalg.norm(pred - base)),
                condition_sha256=compute_condition_digest(manifest, spec),
                execution_fingerprint=cfg_fp,
                config_fingerprint=cfg_fp,
                vector_file=rel,
                vector_sha256=sha,
                provenance_status="recorded",
                cell_line="A549",
                cell_line_id="CVCL_0023",
                expression_scale="custom_log2_tpm",
            )
        )

    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence

    profiles = [
        MeasuredProfile(
            id=f"record-{i}-{reference}", compound=spec.drug_name, cell_line="A549",
            dose=i + 1, dose_unit="uM", exposure_hours=24, replicates=2,
            genes=genes[:3], delta=[0.2, 0.4, -0.1],
        )
        for i, spec in enumerate(specs)
        for reference in range(3)
    ]
    compare_evidence(store, [
        EvidencePack(source="tahoe", release="test", input_sha256="0" * 64, profiles=profiles),
    ])
    report_path = generate_report(run_dir)
    raw_bytes = report_path.read_bytes()
    assert b"Measured evidence" in raw_bytes
    assert raw_bytes.count(b"unknown exposure") >= 300
    assert len(raw_bytes) <= MAX_REPORT_BYTES_100_ITEMS, (
        f"100 realistic Q8-density items exceeded ceiling: {len(raw_bytes)} > {MAX_REPORT_BYTES_100_ITEMS}"
    )

    html_text = raw_bytes.decode("utf-8")
    assert "Top |p − b| Model-Increment Genes" in html_text
    assert "Within-Sign Rank Percentile [0, 1]" in html_text
    assert "empty completion" in html_text
    assert "0 valid gene tokens" in html_text
    assert "custom_log2_tpm" in html_text  # Per-record expression_scale overrides registry
    assert "szalai-scatter-container" in html_text
    assert "export-genes-csv-btn" in html_text
    assert "<img src=x onerror=alert(1)>" not in html_text

    # Extract embedded JSON payload and inspect invariants
    m = re.search(
        r'<script id="cellscreen-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert m is not None
    assert "<" not in m.group(1) and ">" not in m.group(1)
    payload = json.loads(m.group(1))
    by_id = {i["item_id"]: i for i in payload["items"]}
    assert by_id[specs[99].item_id]["parse_state"] == "empty_completion"
    assert by_id[specs[98].item_id]["parse_state"] == "zero_valid_tokens"
    assert payload["items"][-1]["parse_state"] in ("empty_completion", "zero_valid_tokens")
    assert payload["items"][-2]["parse_state"] in ("empty_completion", "zero_valid_tokens")

    # Dropped dual-sign gene on item 0 must have direction='ambiguous' and rank=None (N/A)
    hm_row0 = next(r for r in payload["heatmap"]["rows"] if r["item_id"] == specs[0].item_id)
    cell_g0 = next((c for c in hm_row0["cells"] if c["gene"] == genes[0]), None)
    if cell_g0 is not None:
        assert cell_g0["direction"] == "ambiguous"
        assert cell_g0["rank"] is None
        assert cell_g0["rank_percentile"] is None

    for item in payload["items"]:
        for pt in item["volcano"]:
            # Tuple format: [gene, dir_code, rank, rank_pct, ...]
            assert 0.0 <= pt[3] <= 1.0

    # Zero-increment run must NOT silently fall back to p-c under the |p-b| heading
    z_specs = [specs[99]]
    z_manifest = RunManifest(schema_version="1.1", run_id="zero-inc", dataset="tahoe", perturbations=z_specs)
    z_latest = store.load_latest_results()
    z_payload = _build_report_payload(z_manifest, [z_latest[specs[99].item_id]], store=store)
    assert z_payload["heatmap"]["genes"] == []
    assert z_payload["heatmap"]["zero_increment_only"] is True

    # Two-arg render_report_html (store=None) never emits fabricated 0.0 for missing cells
    two_arg_payload = _build_report_payload(
        manifest,
        [z_latest[specs[0].item_id], z_latest[specs[1].item_id]],
        store=None,
        forced_heatmap_genes=["GENE999"],
    )
    assert two_arg_payload["heatmap"]["rows"][0]["cells"][0]["state"] == "vector_unavailable"
    assert two_arg_payload["heatmap"]["rows"][0]["cells"][0]["p_minus_b"] is None

    # Hostile caller-supplied analysis fields must be escaped in embedded JSON
    hostile_analysis = {
        "items": {
            specs[0].item_id: {
                "provenance_status": "recorded",
                "programs": {
                    "target": {
                        "signature_name": '</script><script>alert("xss")</script>',
                        "signature_size": '<img src=x onerror=alert(1)>',
                        "coverage_n": '<svg onload=alert(1)>',
                        "score_total": 0.1,
                        "score_model_increment": 0.1,
                        "score_baseline_shift": 0.0,
                        "missing_genes": ["<script>bad()</script>"],
                    },
                    "overlap_with_death_prolif_count": 0,
                    "overlap_with_death_prolif_genes": [],
                    "covariates": {"n_degs": 1, "l2_model_increment": 0.1},
                    "caveat": "note",
                },
            }
        }
    }
    hostile_html = render_report_html(
        manifest, [z_latest[specs[0].item_id]], store=store, analysis=hostile_analysis
    )
    assert '</script><script>alert("xss")</script>' not in hostile_html
    assert '<svg onload=alert(1)>' not in hostile_html


def test_synthetic_ci_96_legacy_heatmap_coordinates_within_1e_6(tmp_path: Path) -> None:
    """Redistributable CI-safe 96-coordinate (4 drugs x 24 genes) exact NPZ heatmap regression test."""
    run_dir = tmp_path / "ci-96"
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(60)]
    specs = [
        PerturbationSpec(label=f"Drug {i}", modality="small_molecule", drug_name=f"D{i}", smiles="C", concentration="1 uM")
        for i in range(4)
    ]
    manifest = RunManifest(
        schema_version="1.0",
        run_id="ci-96-legacy",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=specs,
    )
    store = RunStore(run_dir)
    store.init(manifest)

    ctrl = rng.uniform(0.2, 3.0, size=len(genes)).astype(np.float32)
    base = np.maximum(0.0, ctrl + rng.normal(0.0, 0.25, size=len(genes))).astype(np.float32)
    recs: list[ScreenResultRecord] = []

    for i, spec in enumerate(specs):
        pred = base.copy()
        # Only perturb 6 genes per drug so most of the 24 union genes are outside top-25 / baseline-only
        active = list(range(i * 6, (i + 1) * 6))
        for gi in active:
            pred[gi] = max(0.0, base[gi] + (0.65 if gi % 2 == 0 else -0.55))
        lfc = (pred - ctrl).astype(np.float32)
        rel = store.save_vectors(spec.item_id, genes, ctrl, base, pred, lfc)
        top_up = [
            GeneEffect(
                gene=genes[gi], direction="up", rank=0,
                control_expr=float(ctrl[gi]), baseline_expr=float(base[gi]),
                predicted_expr=float(pred[gi]), lfc=float(lfc[gi]),
                residual_delta=float(pred[gi] - base[gi]),
            )
            for gi in active if gi % 2 == 0
        ]
        top_dn = [
            GeneEffect(
                gene=genes[gi], direction="down", rank=0,
                control_expr=float(ctrl[gi]), baseline_expr=float(base[gi]),
                predicted_expr=float(pred[gi]), lfc=float(lfc[gi]),
                residual_delta=float(pred[gi] - base[gi]),
            )
            for gi in active if gi % 2 == 1
        ]
        rec = ScreenResultRecord(
            item_id=spec.item_id, label=spec.label, modality=spec.modality, dataset="tahoe",
            cell_idx=0, status="ok",
            raw_text=" ".join(f"+{e.gene}" for e in top_up) + " " + " ".join(f"-{e.gene}" for e in top_dn),
            up_genes=[e.gene for e in top_up], down_genes=[e.gene for e in top_dn],
            top_up=top_up, top_down=top_dn, n_up=len(top_up), n_down=len(top_dn),
            max_abs_lfc=float(np.max(np.abs(lfc))), vector_file=rel,
        )
        store.append_result(rec)
        recs.append(rec)

    legacy_top24 = [f"G{i}" for i in range(24)]
    payload = _build_report_payload(
        manifest, recs, store=store, forced_heatmap_genes=legacy_top24
    )
    assert len(payload["heatmap"]["rows"]) == 4
    assert len(payload["heatmap"]["genes"]) == 24
    checked = 0
    for row in payload["heatmap"]["rows"]:
        vecs = store.load_vectors(row["item_id"])
        g2i = {str(g).upper(): idx for idx, g in enumerate(vecs["genes"].tolist())}
        for c in row["cells"]:
            idx = g2i[c["gene"]]
            assert abs(c["p_minus_c"] - float(vecs["predicted_expr"][idx] - vecs["ctrl_expr"][idx])) <= 1e-6
            assert abs(c["p_minus_b"] - float(vecs["predicted_expr"][idx] - vecs["baseline"][idx])) <= 1e-6
            assert abs(c["b_minus_c"] - float(vecs["baseline"][idx] - vecs["ctrl_expr"][idx])) <= 1e-6
            checked += 1
    assert checked == 96


def test_real_q8_tahoe_offline_replay_and_96_legacy_heatmap_coordinates() -> None:
    """Gate 1 offline verification on saved local runs/tahoe-local-q8 (skipped cleanly if absent in CI)."""
    repo_root = Path(__file__).resolve().parent.parent
    q8_dir = repo_root / "runs" / "tahoe-local-q8"
    if not (q8_dir / "manifest.json").is_file():
        pytest.skip("Local runs/tahoe-local-q8 not present in this checkout")

    am = CellGemmaAssetManager(local_files_only=True)
    try:
        cfg, weights_path, _ = am.load_decoder_artifacts("tahoe")
        cell = am.load_control_cell("tahoe", 0)
    except Exception:  # noqa: BLE001
        pytest.skip("Local HF cache for google/cellgemma-e4b tahoe assets not present")

    assert cell.cell_line == "A549"
    assert cell.cell_line_id == "CVCL_0023"
    assert cell.expression_scale == "ln_cp1543"

    decoder = ExpressionDecoder.from_safetensors(cfg, weights_path)
    store = RunStore(q8_dir)
    manifest = store.load_manifest()
    assert manifest.effective_prompt_sort_mode() == "legacy_v1"
    assert manifest.effective_parse_mode() == "legacy_dedup_v1"
    assert manifest.effective_collision_policy() == "legacy_last_write"

    latest = store.load_latest_results()
    ok_records = [latest[s.item_id] for s in manifest.perturbations if latest[s.item_id].status == "ok"]
    assert len(ok_records) == 4

    # 1. All 4 Q8 completions replay ALL 5 arrays within 1e-6 without mutating original records/NPZs
    replays = {}
    for rec in ok_records:
        rep = store.replay_v1_record(rec, decoder, cell, tol=1e-6)
        assert rep.passed, f"{rec.item_id} replay failed: {rep.error}"
        assert rep.provenance_status == "reconstructed"
        assert rep.vector_sha256 is not None
        assert rep.max_ctrl_diff <= 1e-6
        assert rep.max_baseline_diff <= 1e-6
        assert rep.max_expr_diff <= 1e-6
        assert rep.max_lfc_diff <= 1e-6
        assert rep.max_decomp_diff <= 1e-6
        replays[rec.item_id] = rep

    # 2. Verify all 96 legacy heatmap coordinates through _build_report_payload within 1e-6
    legacy_gene_scores: dict[str, float] = {}
    for rec in ok_records:
        for eff in (*rec.top_up, *rec.top_down):
            legacy_gene_scores[eff.gene] = max(legacy_gene_scores.get(eff.gene, 0.0), abs(eff.lfc))
    legacy_top24 = [
        g for g, _ in sorted(legacy_gene_scores.items(), key=lambda kv: kv[1], reverse=True)[:24]
    ]
    assert len(legacy_top24) == 24

    analysis_unreplayed = analyze_run(store, write_sidecar=False)
    for item_id in replays:
        assert analysis_unreplayed["items"][item_id]["provenance_status"] == "unknown"

    analysis = analyze_run(store, verified_replays=replays, write_sidecar=False)
    legacy_payload = _build_report_payload(
        manifest, ok_records, store=store, analysis=analysis, forced_heatmap_genes=legacy_top24
    )
    checked_96 = 0
    for row in legacy_payload["heatmap"]["rows"]:
        vecs = store.load_vectors(row["item_id"])
        g2i = {str(g).upper(): i for i, g in enumerate(vecs["genes"].tolist())}
        for c in row["cells"]:
            idx = g2i[c["gene"]]
            assert abs(c["p_minus_c"] - float(vecs["predicted_expr"][idx] - vecs["ctrl_expr"][idx])) <= 1e-6
            assert abs(c["p_minus_b"] - float(vecs["predicted_expr"][idx] - vecs["baseline"][idx])) <= 1e-6
            assert abs(c["b_minus_c"] - float(vecs["baseline"][idx] - vecs["ctrl_expr"][idx])) <= 1e-6
            checked_96 += 1
    assert checked_96 == 96

    # 3. Verify default repaired report payload has exact NPZ values, legacy parse_diagnostics & additivity
    payload = _build_report_payload(manifest, ok_records, store=store, analysis=analysis)
    assert len(payload["heatmap"]["rows"]) == 4
    assert len(payload["heatmap"]["genes"]) == 24
    for item in payload["items"]:
        assert item["provenance_status"] == "reconstructed"
        assert item["parse_diagnostics"]["n_up_parsed"] > 0
        assert item["parse_diagnostics"]["n_down_parsed"] > 0
        for pt in item["volcano"]:
            assert 0.0 <= pt[3] <= 1.0
        pr = item["programs"]["target"]
        assert pr["coverage_n"] > 80
        assert pytest.approx(pr["score_total"], abs=1e-4) == (
            pr["score_model_increment"] + pr["score_baseline_shift"]
        )
        # Death & proliferation contributors are also disclosed
        assert len(item["programs"]["death"]["top_contributors"]) > 0
        assert len(item["programs"]["proliferation"]["top_contributors"]) > 0
        # Verify G2M alias resolution on real Tahoe gene universe
        g2m_meta = payload["program_meta"]["signatures"]["proliferation"]
        assert g2m_meta["resolved_aliases"].get("NUCLEOLIN") == "NCL"

    # Active-contrast inspector: Panobinostat's strongest p-b up-gene (TFPI2) is #1 in top_up
    pano = next(i for i in payload["items"] if "Panobinostat" in i["label"])
    assert pano["top_up"][0]["gene"] == "TFPI2"

    html_fallback = render_report_html(manifest, ok_records)
    assert "Top |p − b| Model-Increment Genes" in html_fallback
