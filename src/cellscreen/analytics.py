"""Fixed-universe linearly decomposable cancer program scoring and contrast analytics (WS-2).

Provides:
- Exact linear program scoring S(v) = (1 / |G_avail|) * sum_{g in G_avail} w_g * v_g over
  a single fixed measured gene universe, guaranteeing S(p - c) == S(p - b) + S(b - c)
  and returning None (never 0.0) when coverage is zero.
- Pinned canonical MSigDB v2024.1.Hs Hallmark cancer-immunology & Szalai death/proliferation sets
  (Liberzon et al., 2015, DOI: 10.1016/j.cels.2015.12.004):
    * HALLMARK_INTERFERON_ALPHA_RESPONSE (97 genes, uniform +1.0)
    * HALLMARK_APOPTOSIS (161 genes, uniform +1.0)
    * HALLMARK_G2M_CHECKPOINT (200 genes, uniform +1.0; explicit audited alias NUCLEOLIN -> NCL)
- Szalai (2019) program-vs-death/proliferation view with exact T ∩ D overlap reporting and
  overlap-excluded T \\ D sensitivity checks alongside n_up + n_down and ||p - b||_2 covariates.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from cellscreen.constants import DATASET_REGISTRY
from cellscreen.schemas import RunManifest, ScreenResultRecord
from cellscreen.store import LegacyReplayResult, RunStore, decode_gene_array

MSIGDB_RELEASE = "MSigDB v2024.1.Hs (Liberzon et al., 2015)"

TRANSLATIONAL_READOUT_NOTE = (
    "Transcriptional signature scores only — require orthogonal protein and GR growth-rate "
    "validation (Hafner et al., 2016; Szalai et al., 2019)."
)

# Auditable official HGNC symbol aliases for legacy MSigDB entries when the primary
# assay symbol matches the canonical HGNC symbol (e.g. MSigDB G2M lists NUCLEOLIN for NCL).
SIGNATURE_SYMBOL_ALIASES: dict[str, str] = {
    "NUCLEOLIN": "NCL",
}

# Canonical MSigDB Human Hallmark gene sets (Liberzon et al., Cell Systems 2015)
HALLMARK_INTERFERON_ALPHA_RESPONSE_GENES: tuple[str, ...] = (
    "ADAR", "B2M", "BATF2", "BST2", "C1S", "CASP1", "CASP8", "CCRL2", "CD47", "CD74",
    "CMPK2", "CMTR1", "CNP", "CSF1", "CXCL10", "CXCL11", "DDX60", "DHX58", "EIF2AK2", "ELF1",
    "EPSTI1", "GBP2", "GBP4", "GMPR", "HELZ2", "HERC6", "HLA-C", "IFI27", "IFI30", "IFI35",
    "IFI44", "IFI44L", "IFIH1", "IFIT2", "IFIT3", "IFITM1", "IFITM2", "IFITM3", "IL15", "IL4R",
    "IL7", "IRF1", "IRF2", "IRF7", "IRF9", "ISG15", "ISG20", "LAMP3", "LAP3", "LGALS3BP",
    "LPAR6", "LY6E", "MOV10", "MVB12A", "MX1", "NCOA7", "NMI", "NUB1", "OAS1", "OASL",
    "OGFR", "PARP12", "PARP14", "PARP9", "PLSCR1", "PNPT1", "PROCR", "PSMA3", "PSMB8", "PSMB9",
    "PSME1", "PSME2", "RIPK2", "RNF31", "RSAD2", "RTP4", "SAMD9", "SAMD9L", "SELL", "SLC25A28",
    "SP110", "STAT2", "TAP1", "TDRD7", "TENT5A", "TMEM140", "TRAFD1", "TRIM14", "TRIM21", "TRIM25",
    "TRIM26", "TRIM5", "TXNIP", "UBA7", "UBE2L6", "USP18", "WARS1",
)

HALLMARK_APOPTOSIS_GENES: tuple[str, ...] = (
    "ADD1", "AIFM3", "ANKH", "ANXA1", "APP", "ATF3", "AVPR1A", "BAX", "BCAP31", "BCL10",
    "BCL2L1", "BCL2L10", "BCL2L11", "BCL2L2", "BGN", "BID", "BIK", "BIRC3", "BMF", "BMP2",
    "BNIP3L", "BRCA1", "BTG2", "BTG3", "CASP1", "CASP2", "CASP3", "CASP4", "CASP6", "CASP7",
    "CASP8", "CASP9", "CAV1", "CCNA1", "CCND1", "CCND2", "CD14", "CD2", "CD38", "CD44",
    "CD69", "CDC25B", "CDK2", "CDKN1A", "CDKN1B", "CFLAR", "CLU", "CREBBP", "CTH", "CTNNB1",
    "CYLD", "DAP", "DAP3", "DCN", "DDIT3", "DFFA", "DIABLO", "DNAJA1", "DNAJC3", "DNM1L",
    "DPYD", "EBP", "EGR3", "EMP1", "ENO2", "ERBB2", "ERBB3", "EREG", "ETF1", "F2",
    "F2R", "FAS", "FASLG", "FDXR", "FEZ1", "GADD45A", "GADD45B", "GCH1", "GNA15", "GPX1",
    "GPX3", "GPX4", "GSN", "GSR", "GSTM1", "GUCY2D", "H1-0", "HGF", "HMGB2", "HMOX1",
    "HSPB1", "IER3", "IFITM3", "IFNB1", "IFNGR1", "IGF2R", "IGFBP6", "IL18", "IL1A", "IL1B",
    "IL6", "IRF1", "ISG20", "JUN", "KRT18", "LEF1", "LGALS3", "LMNA", "LUM", "MADD",
    "MCL1", "MGMT", "MMP2", "NEDD9", "NEFH", "PAK1", "PDCD4", "PDGFRB", "PEA15", "PLAT",
    "PLCB2", "PLPPR4", "PMAIP1", "PPP2R5B", "PPP3R1", "PPT1", "PRF1", "PSEN1", "PSEN2", "PTK2",
    "RARA", "RELA", "RETSAT", "RHOB", "RHOT2", "RNASEL", "ROCK1", "SAT1", "SATB1", "SC5D",
    "SLC20A1", "SMAD7", "SOD1", "SOD2", "SPTAN1", "SQSTM1", "TAP1", "TGFB2", "TGFBR3", "TIMP1",
    "TIMP2", "TIMP3", "TNF", "TNFRSF12A", "TNFSF10", "TOP2A", "TSPO", "TXNIP", "VDAC2", "WEE1",
    "XIAP",
)

HALLMARK_G2M_CHECKPOINT_GENES: tuple[str, ...] = (
    "ABL1", "AMD1", "ARID4A", "ATF5", "ATRX", "AURKA", "AURKB", "BARD1", "BCL3", "BIRC5",
    "BRCA2", "BUB1", "BUB3", "CASP8AP2", "CBX1", "CCNA2", "CCNB2", "CCND1", "CCNF", "CCNT1",
    "CDC20", "CDC25A", "CDC25B", "CDC27", "CDC45", "CDC6", "CDC7", "CDK1", "CDK4", "CDKN1B",
    "CDKN2C", "CDKN3", "CENPA", "CENPE", "CENPF", "CHAF1A", "CHEK1", "CHMP1A", "CKS1B", "CKS2",
    "CTCF", "CUL1", "CUL3", "CUL4A", "CUL5", "DBF4", "DDX39A", "DKC1", "DMD", "DR1",
    "DTYMK", "E2F1", "E2F2", "E2F3", "E2F4", "EFNA5", "EGF", "ESPL1", "EWSR1", "EXO1",
    "EZH2", "FANCC", "FBXO5", "FOXN3", "G3BP1", "GINS2", "GSPT1", "H2AX", "H2AZ1", "H2AZ2",
    "H2BC12", "HIF1A", "HIRA", "HMGA1", "HMGB3", "HMGN2", "HMMR", "HNRNPD", "HNRNPU", "HOXC10",
    "HSPA8", "HUS1", "ILF3", "INCENP", "JPT1", "KATNA1", "KIF11", "KIF15", "KIF20B", "KIF22",
    "KIF23", "KIF2C", "KIF4A", "KIF5B", "KMT5A", "KNL1", "KPNA2", "KPNB1", "LBR", "LIG3",
    "LMNB1", "MAD2L1", "MAP3K20", "MAPK14", "MARCKS", "MCM2", "MCM3", "MCM5", "MCM6", "MEIS1",
    "MEIS2", "MKI67", "MNAT1", "MT2A", "MTF2", "MYBL2", "MYC", "NASP", "NDC80", "NEK2",
    "NOLC1", "NOTCH2", "NSD2", "NUCLEOLIN", "NUMA1", "NUP50", "NUP98", "NUSAP1", "ODC1", "ODF2",
    "ORC5", "ORC6", "PAFAH1B1", "PBK", "PDS5B", "PLK1", "PLK4", "PML", "POLA2", "POLE",
    "POLQ", "PRC1", "PRIM2", "PRMT5", "PRP4K", "PTTG1", "PTTG3P", "PURA", "RACGAP1", "RAD21",
    "RAD23B", "RAD54L", "RASAL2", "RBL1", "RBM14", "RPA2", "RPS6KA5", "SAP30", "SFPQ", "SLC12A2",
    "SLC38A1", "SLC7A1", "SLC7A5", "SMAD3", "SMARCC1", "SMC1A", "SMC2", "SMC4", "SNRPD1", "SQLE",
    "SRSF1", "SRSF10", "SRSF2", "SS18", "STAG1", "STIL", "STMN1", "SUV39H1", "SYNCRIP", "TACC3",
    "TENT4A", "TFDP1", "TGFB1", "TLE3", "TMPO", "TNPO2", "TOP1", "TOP2A", "TPX2", "TRA2B",
    "TRAIP", "TROAP", "TTK", "UBE2C", "UBE2S", "UCK2", "UPF1", "WRN", "XPO1", "YTHDC1",
)


@dataclass(frozen=True)
class LinearSignature:
    """Weighted linear transcriptional program over uppercase HGNC gene symbols."""

    name: str
    weights: dict[str, float]
    description: str = ""
    source_url: str = ""
    release: str = MSIGDB_RELEASE
    role: Literal["target", "death", "proliferation", "custom"] = "target"

    @classmethod
    def uniform(
        cls,
        name: str,
        genes: tuple[str, ...] | list[str],
        *,
        weight: float = 1.0,
        description: str = "",
        source_url: str = "",
        release: str = MSIGDB_RELEASE,
        role: Literal["target", "death", "proliferation", "custom"] = "target",
    ) -> LinearSignature:
        return cls(
            name=name,
            weights={g.strip().upper(): float(weight) for g in genes if g.strip()},
            description=description,
            source_url=source_url,
            release=release,
            role=role,
        )


DEFAULT_TARGET_SIGNATURE = LinearSignature.uniform(
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    HALLMARK_INTERFERON_ALPHA_RESPONSE_GENES,
    weight=1.0,
    description="MSigDB Hallmark Interferon-Alpha Response (97 genes, upregulated).",
    source_url="https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_INTERFERON_ALPHA_RESPONSE.html",
    role="target",
)

DEFAULT_DEATH_SIGNATURE = LinearSignature.uniform(
    "HALLMARK_APOPTOSIS",
    HALLMARK_APOPTOSIS_GENES,
    weight=1.0,
    description="MSigDB Hallmark Apoptosis death/stress covariate (161 genes).",
    source_url="https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_APOPTOSIS.html",
    role="death",
)

DEFAULT_PROLIFERATION_SIGNATURE = LinearSignature.uniform(
    "HALLMARK_G2M_CHECKPOINT",
    HALLMARK_G2M_CHECKPOINT_GENES,
    weight=1.0,
    description="MSigDB Hallmark G2M Checkpoint proliferation covariate (200 genes).",
    source_url="https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_G2M_CHECKPOINT.html",
    role="proliferation",
)


@dataclass(frozen=True)
class ProgramContributor:
    """Single gene contribution to a linearly decomposable program score."""

    gene: str
    weight: float
    total_lfc: float
    model_increment: float
    baseline_shift: float
    weighted_increment: float


@dataclass(frozen=True)
class LinearProgramDecomposition:
    """Exact additive decomposition S(p - c) = S(p - b) + S(b - c) over one fixed gene universe."""

    signature_name: str
    role: str
    source_url: str
    release: str
    signature_size: int
    coverage_n: int
    score_total: float | None  # S(p - c)
    score_model_increment: float | None  # S(p - b)
    score_baseline_shift: float | None  # S(b - c)
    missing_genes: list[str] = field(default_factory=list)
    resolved_aliases: dict[str, str] = field(default_factory=dict)
    top_contributors: list[ProgramContributor] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature_name": self.signature_name,
            "role": self.role,
            "source_url": self.source_url,
            "release": self.release,
            "signature_size": self.signature_size,
            "coverage_n": self.coverage_n,
            "score_total": self.score_total,
            "score_model_increment": self.score_model_increment,
            "score_baseline_shift": self.score_baseline_shift,
            "missing_count": len(self.missing_genes),
            "missing_genes": list(self.missing_genes),
            "resolved_aliases": dict(self.resolved_aliases),
            "top_contributors": [
                {
                    "gene": c.gene,
                    "weight": c.weight,
                    "p_minus_c": c.total_lfc,
                    "p_minus_b": c.model_increment,
                    "b_minus_c": c.baseline_shift,
                    "weighted_increment": c.weighted_increment,
                }
                for c in self.top_contributors
            ],
        }


def cosine_similarity_safe(u: np.ndarray, v: np.ndarray) -> float | None:
    """Cosine similarity returning None (never NaN or fake 0.0) on zero-norm or non-finite inputs."""
    ua = np.asarray(u, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    if ua.shape != va.shape or ua.size == 0:
        return None
    if not (np.all(np.isfinite(ua)) and np.all(np.isfinite(va))):
        return None
    nu = float(np.linalg.norm(ua))
    nv = float(np.linalg.norm(va))
    if nu == 0.0 or nv == 0.0:
        return None
    val = float(np.dot(ua, va) / (nu * nv))
    if not math.isfinite(val):
        return None
    return max(-1.0, min(1.0, val))


def _resolve_available_genes(
    genes: list[str],
    signature: LinearSignature,
    *,
    measured_mask: np.ndarray | None = None,
    symbol_aliases: Mapping[str, str] | None = SIGNATURE_SYMBOL_ALIASES,
) -> tuple[list[tuple[str, int, float]], list[str], dict[str, str]]:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    if measured_mask is not None and len(measured_mask) != len(genes):
        raise ValueError(
            f"measured_mask length ({len(measured_mask)}) must match genes length ({len(genes)})"
        )
    available: list[tuple[str, int, float]] = []
    missing: list[str] = []
    resolved_aliases: dict[str, str] = {}
    used_indices: set[int] = set()

    for g in sorted(signature.weights):
        idx = gene_to_idx.get(g)
        resolved_sym = g
        if idx is None and symbol_aliases and g in symbol_aliases:
            alias_sym = symbol_aliases[g].upper()
            alias_idx = gene_to_idx.get(alias_sym)
            if alias_idx is not None and alias_idx not in used_indices:
                idx = alias_idx
                resolved_sym = alias_sym
                resolved_aliases[g] = alias_sym
        if idx is None or (measured_mask is not None and not bool(measured_mask[idx])):
            missing.append(g)
        elif idx not in used_indices:
            used_indices.add(idx)
            available.append((resolved_sym, idx, float(signature.weights[g])))
    return available, missing, resolved_aliases


def score_linear_program(
    vector: np.ndarray,
    genes: list[str],
    signature: LinearSignature,
    *,
    measured_mask: np.ndarray | None = None,
    symbol_aliases: Mapping[str, str] | None = SIGNATURE_SYMBOL_ALIASES,
) -> tuple[float | None, int, list[str]]:
    """Compute S(v) = (1/|G_avail|) * sum_{g in G_avail} w_g * v_g; zero coverage -> None."""
    vec = np.asarray(vector, dtype=np.float64)
    if vec.ndim != 1 or len(vec) != len(genes):
        raise ValueError(f"vector length ({len(vec)}) must match genes length ({len(genes)})")
    available, missing, _ = _resolve_available_genes(
        genes, signature, measured_mask=measured_mask, symbol_aliases=symbol_aliases
    )
    if not available:
        return None, 0, missing
    total = sum(w * float(vec[idx]) for _, idx, w in available)
    return total / len(available), len(available), missing


def decompose_linear_program(
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    predicted_expr: np.ndarray,
    genes: list[str],
    signature: LinearSignature,
    *,
    measured_mask: np.ndarray | None = None,
    symbol_aliases: Mapping[str, str] | None = SIGNATURE_SYMBOL_ALIASES,
    top_k_contributors: int = 8,
) -> LinearProgramDecomposition:
    """Compute exact additive S(p - c) = S(p - b) + S(b - c) over one fixed measured universe."""
    c = np.asarray(ctrl_expr, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    p = np.asarray(predicted_expr, dtype=np.float64)
    if not (c.shape == b.shape == p.shape == (len(genes),)):
        raise ValueError("ctrl_expr, baseline, predicted_expr must match genes length")

    available, missing, resolved_aliases = _resolve_available_genes(
        genes, signature, measured_mask=measured_mask, symbol_aliases=symbol_aliases
    )
    if not available:
        return LinearProgramDecomposition(
            signature_name=signature.name,
            role=signature.role,
            source_url=signature.source_url,
            release=signature.release,
            signature_size=len(signature.weights),
            coverage_n=0,
            score_total=None,
            score_model_increment=None,
            score_baseline_shift=None,
            missing_genes=missing,
            resolved_aliases=resolved_aliases,
            top_contributors=[],
        )

    p_minus_b = p - b
    b_minus_c = b - c
    p_minus_c = p - c

    n_avail = len(available)
    s_inc = sum(w * float(p_minus_b[idx]) for _, idx, w in available) / n_avail
    s_base = sum(w * float(b_minus_c[idx]) for _, idx, w in available) / n_avail
    s_tot = sum(w * float(p_minus_c[idx]) for _, idx, w in available) / n_avail

    contributors = [
        ProgramContributor(
            gene=g,
            weight=w,
            total_lfc=float(p_minus_c[idx]),
            model_increment=float(p_minus_b[idx]),
            baseline_shift=float(b_minus_c[idx]),
            weighted_increment=w * float(p_minus_b[idx]),
        )
        for g, idx, w in available
    ]
    contributors.sort(key=lambda item: (-abs(item.weighted_increment), item.gene))

    return LinearProgramDecomposition(
        signature_name=signature.name,
        role=signature.role,
        source_url=signature.source_url,
        release=signature.release,
        signature_size=len(signature.weights),
        coverage_n=n_avail,
        score_total=s_tot,
        score_model_increment=s_inc,
        score_baseline_shift=s_base,
        missing_genes=missing,
        resolved_aliases=resolved_aliases,
        top_contributors=contributors[:top_k_contributors],
    )


def compute_szalai_sensitivity(
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    predicted_expr: np.ndarray,
    genes: list[str],
    *,
    target_signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    death_signature: LinearSignature = DEFAULT_DEATH_SIGNATURE,
    proliferation_signature: LinearSignature = DEFAULT_PROLIFERATION_SIGNATURE,
    measured_mask: np.ndarray | None = None,
    n_degs: int = 0,
) -> dict[str, Any]:
    """Compute target program vs. Szalai death/proliferation covariates and T \\ D sensitivity."""
    target_decomp = decompose_linear_program(
        ctrl_expr, baseline, predicted_expr, genes, target_signature, measured_mask=measured_mask
    )
    death_decomp = decompose_linear_program(
        ctrl_expr, baseline, predicted_expr, genes, death_signature, measured_mask=measured_mask
    )
    prolif_decomp = decompose_linear_program(
        ctrl_expr,
        baseline,
        predicted_expr,
        genes,
        proliferation_signature,
        measured_mask=measured_mask,
    )

    gene_set = {g.upper() for g in genes}

    def _canon(sym: str) -> str:
        u = sym.upper()
        if u in gene_set:
            return u
        alias = SIGNATURE_SYMBOL_ALIASES.get(u)
        if alias and alias.upper() in gene_set:
            return alias.upper()
        return u

    confounder_raw = set(death_signature.weights) | set(proliferation_signature.weights)
    confounder_canon = {_canon(g) for g in confounder_raw}
    overlap_genes = sorted(
        g for g in target_signature.weights if g in confounder_raw or _canon(g) in confounder_canon
    )
    overlap_set = set(overlap_genes)
    reduced_weights = {
        g: w for g, w in target_signature.weights.items() if g not in overlap_set
    }
    reduced_sig = LinearSignature(
        name=f"{target_signature.name}_EXCL_DEATH_PROLIF",
        weights=reduced_weights,
        description=f"{target_signature.name} excluding genes overlapping death/proliferation modules.",
        source_url=target_signature.source_url,
        release=target_signature.release,
        role="target",
    )
    reduced_decomp = decompose_linear_program(
        ctrl_expr, baseline, predicted_expr, genes, reduced_sig, measured_mask=measured_mask
    )

    p_minus_b = np.asarray(predicted_expr, dtype=np.float64) - np.asarray(
        baseline, dtype=np.float64
    )
    l2_increment = float(np.linalg.norm(p_minus_b))

    return {
        "target": target_decomp.to_dict(),
        "target_overlap_excluded": reduced_decomp.to_dict(),
        "death": death_decomp.to_dict(),
        "proliferation": prolif_decomp.to_dict(),
        "overlap_with_death_prolif_count": len(overlap_genes),
        "overlap_with_death_prolif_genes": overlap_genes,
        "covariates": {
            "n_degs": int(n_degs),
            "l2_model_increment": l2_increment,
        },
        "caveat": TRANSLATIONAL_READOUT_NOTE,
    }


def analyze_run(
    store: RunStore,
    *,
    target_signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    death_signature: LinearSignature = DEFAULT_DEATH_SIGNATURE,
    proliferation_signature: LinearSignature = DEFAULT_PROLIFERATION_SIGNATURE,
    verified_replays: Mapping[str, LegacyReplayResult] | None = None,
    expected_fingerprints: Mapping[str, str] | None = None,
    expected_control_digests: Mapping[str, str] | None = None,
    allow_mixed_provenance: bool = False,
    records_snapshot: Mapping[str, ScreenResultRecord] | None = None,
    write_sidecar: bool = False,
) -> dict[str, Any]:
    """Run offline CPU contrast & linear-program analysis from validated NPZ vectors.

    Provenance truthfulness:
    - ``recorded`` when ``record.vector_sha256`` was persisted at publication time and matched.
    - ``reconstructed`` ONLY when an item has a verified completion replay in ``verified_replays``
      matching both ``item_id`` and ``vector_sha256``.
    - ``unknown`` with ``digest_source="computed_from_disk_unreplayed"`` for digestless legacy
      NPZs that passed structural validation without a completion replay.
    """
    manifest: RunManifest = store.load_manifest()
    # Select rows BEFORE filtering invalid vectors so storage_audit accurately reports every
    # invalid vector archive on the exact same snapshot used for item scoring.
    selected = (
        dict(records_snapshot)
        if records_snapshot is not None
        else store.load_latest_results(
            require_valid_vectors=False,
            expected_fingerprints=expected_fingerprints,
            expected_control_digests=expected_control_digests,
            allow_mixed_provenance=allow_mixed_provenance,
        )
    )
    audit = store.audit_storage(records_snapshot=selected)
    ds_info = DATASET_REGISTRY.get(manifest.dataset, {})
    require_sha = manifest.schema_version != "1.0"

    item_analyses: dict[str, dict[str, Any]] = {}
    for spec in manifest.perturbations:
        rec: ScreenResultRecord | None = selected.get(spec.item_id)
        if rec is None or rec.status != "ok":
            continue
        val = store.validate_record_vector(rec, require_sha256=require_sha)
        if not val.is_valid:
            continue

        vecs = store.load_vectors(rec.item_id, record=rec)
        genes = decode_gene_array(vecs["genes"])
        ctrl = vecs["ctrl_expr"].astype(np.float64)
        base = vecs["baseline"].astype(np.float64)
        pred = vecs["predicted_expr"].astype(np.float64)

        p_minus_c = pred - ctrl
        p_minus_b = pred - base
        b_minus_c = base - ctrl

        exact_zero_frac = float(np.mean(p_minus_b == 0.0)) if p_minus_b.size else 1.0
        cos_total_vs_baseline = cosine_similarity_safe(p_minus_c, b_minus_c)

        replay = verified_replays.get(rec.item_id) if verified_replays else None
        replay_matches = (
            replay is not None
            and replay.passed
            and replay.item_id == rec.item_id
            and replay.vector_sha256 is not None
            and replay.vector_sha256 == val.sha256
        )
        if rec.vector_sha256:
            provenance = (
                rec.provenance_status if rec.provenance_status != "unknown" else "recorded"
            )
            digest_source = "recorded"
        elif replay_matches:
            provenance = "reconstructed"
            digest_source = "reconstructed_verified"
        else:
            provenance = "unknown"
            digest_source = "computed_from_disk_unreplayed"

        szalai = compute_szalai_sensitivity(
            ctrl,
            base,
            pred,
            genes,
            target_signature=target_signature,
            death_signature=death_signature,
            proliferation_signature=proliferation_signature,
            n_degs=rec.n_up + rec.n_down,
        )

        item_analyses[rec.item_id] = {
            "item_id": rec.item_id,
            "label": rec.label,
            "provenance_status": provenance,
            "digest_source": digest_source,
            "vector_sha256": val.sha256,
            "n_genes": len(genes),
            "cell_line": rec.cell_line,
            "cell_line_id": rec.cell_line_id,
            "expression_scale": rec.expression_scale or ds_info.get("expression_scale"),
            "contrasts": {
                "max_abs_p_minus_c": float(np.max(np.abs(p_minus_c))),
                "max_abs_p_minus_b": float(np.max(np.abs(p_minus_b))),
                "max_abs_b_minus_c": float(np.max(np.abs(b_minus_c))),
                "l2_p_minus_c": float(np.linalg.norm(p_minus_c)),
                "l2_p_minus_b": float(np.linalg.norm(p_minus_b)),
                "l2_b_minus_c": float(np.linalg.norm(b_minus_c)),
                "p_minus_b_exact_zero_fraction": exact_zero_frac,
                "cos_p_minus_c_vs_b_minus_c": cos_total_vs_baseline,
                "max_decomp_err": val.max_decomp_err,
            },
            "programs": szalai,
        }

    result = {
        "schema_version": manifest.schema_version,
        "run_id": manifest.run_id,
        "dataset": manifest.dataset,
        "expression_scale": ds_info.get("expression_scale"),
        "scale_formula": ds_info.get("scale_formula"),
        "signature_release": target_signature.release,
        "storage_audit": {
            "malformed_middle_lines": audit.malformed_middle_lines,
            "truncated_tail_line": audit.truncated_tail_line,
            "invalid_vector_records": audit.invalid_vector_records,
            "orphan_vector_files": audit.orphan_vector_files,
        },
        "target_signature": target_signature.name,
        "caveat": TRANSLATIONAL_READOUT_NOTE,
        "items": item_analyses,
    }

    if write_sidecar:
        RunStore._atomic_write_text(
            store.analysis_path,
            json.dumps(result, indent=2) + "\n",
        )
    return result
