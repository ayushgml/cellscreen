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


def score_linear_signature(
    genes: list[str],
    p_minus_b: np.ndarray,
    b_minus_c: np.ndarray,
    signature: LinearSignature,
    *,
    measured_mask: np.ndarray | None = None,
    symbol_aliases: Mapping[str, str] | None = SIGNATURE_SYMBOL_ALIASES,
) -> dict[str, Any]:
    """Convenience wrapper returning `decompose_linear_program(...).to_dict()` from `(p-b, b-c)`."""
    zeros = np.zeros(len(genes), dtype=np.float64)
    b = np.asarray(b_minus_c, dtype=np.float64)
    p = b + np.asarray(p_minus_b, dtype=np.float64)
    return decompose_linear_program(
        zeros,
        b,
        p,
        genes,
        signature,
        measured_mask=measured_mask,
        symbol_aliases=symbol_aliases,
    ).to_dict()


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
    if measured_mask is not None:
        m = np.asarray(measured_mask, dtype=np.bool_)
        l2_increment = float(np.linalg.norm(p_minus_b[m])) if np.any(m) else 0.0
    else:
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
    pack_cells = store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None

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

        item_mask_arr: np.ndarray | None = None
        if manifest.controls_pack_file:
            if pack_cells is None or rec.cell_idx not in pack_cells:
                raise KeyError(
                    f"cell_idx={rec.cell_idx} for item '{rec.item_id}' missing from controls pack "
                    f"'{manifest.controls_pack_file}'."
                )
            ctrl_cell = pack_cells[rec.cell_idx]
            if ctrl_cell.measured_mask is not None:
                measured_set = {
                    g.upper()
                    for g, keep in zip(ctrl_cell.genes, ctrl_cell.measured_mask, strict=True)
                    if bool(keep)
                }
                item_mask_arr = np.asarray([g.upper() in measured_set for g in genes], dtype=np.bool_)

        p_minus_c = pred - ctrl
        p_minus_b = pred - base
        b_minus_c = base - ctrl
        if item_mask_arr is not None:
            p_minus_c_m = p_minus_c[item_mask_arr]
            p_minus_b_m = p_minus_b[item_mask_arr]
            b_minus_c_m = b_minus_c[item_mask_arr]
        else:
            p_minus_c_m = p_minus_c
            p_minus_b_m = p_minus_b
            b_minus_c_m = b_minus_c

        exact_zero_frac = float(np.mean(p_minus_b_m == 0.0)) if p_minus_b_m.size else 1.0
        cos_total_vs_baseline = cosine_similarity_safe(p_minus_c_m, b_minus_c_m)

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
            measured_mask=item_mask_arr,
            n_degs=rec.n_up + rec.n_down,
        )

        item_analyses[rec.item_id] = {
            "item_id": rec.item_id,
            "label": rec.label,
            "provenance_status": provenance,
            "digest_source": digest_source,
            "vector_sha256": val.sha256,
            "n_genes": len(genes),
            "n_measured_genes": int(np.sum(item_mask_arr)) if item_mask_arr is not None else len(genes),
            "cell_line": rec.cell_line,
            "cell_line_id": rec.cell_line_id,
            "expression_scale": rec.expression_scale or ds_info.get("expression_scale"),
            "contrasts": {
                "max_abs_p_minus_c": float(np.max(np.abs(p_minus_c_m))) if p_minus_c_m.size else 0.0,
                "max_abs_p_minus_b": float(np.max(np.abs(p_minus_b_m))) if p_minus_b_m.size else 0.0,
                "max_abs_b_minus_c": float(np.max(np.abs(b_minus_c_m))) if b_minus_c_m.size else 0.0,
                "l2_p_minus_c": float(np.linalg.norm(p_minus_c_m)) if p_minus_c_m.size else 0.0,
                "l2_p_minus_b": float(np.linalg.norm(p_minus_b_m)) if p_minus_b_m.size else 0.0,
                "l2_b_minus_c": float(np.linalg.norm(b_minus_c_m)) if b_minus_c_m.size else 0.0,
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
        "target_signature_spec": {
            "name": target_signature.name,
            "weights": dict(sorted(target_signature.weights.items())),
            "description": target_signature.description,
            "source_url": target_signature.source_url,
            "release": target_signature.release,
            "role": target_signature.role,
        },
        "caveat": TRANSLATIONAL_READOUT_NOTE,
        "items": item_analyses,
    }

    if write_sidecar:
        RunStore._atomic_write_text(
            store.analysis_path,
            json.dumps(result, indent=2) + "\n",
        )
    return result


# ---------------------------------------------------------------------------
# WS-3 Gate 3: Offline Dose-Response Series Grouping & Matched-Context Contrast
# ---------------------------------------------------------------------------

_DOSE_UNIT_TO_UM: dict[str, float] = {
    "pm": 1e-6,
    "nm": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "mm": 1e3,
    "m": 1e6,
}


def normalize_dose_to_um(value: float, unit: str) -> float:
    """Convert molar concentration units (pM/nM/uM/µM/mM/M) to canonical micromolar (uM)."""
    u_key = unit.strip().lower()
    if u_key not in _DOSE_UNIT_TO_UM:
        raise ValueError(
            f"Unsupported dose unit '{unit}'. Supported molar units: pM, nM, uM/µM, mM, M."
        )
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"Dose value must be finite and non-negative (got {value}).")
    return val * _DOSE_UNIT_TO_UM[u_key]


def parse_concentration_string(text: str | None) -> tuple[float, str] | None:
    """Parse a concentration string like '100 nM', '0.1 uM', '.5 uM', '5 µM', or '1 mM'."""
    import re

    if not text:
        return None
    m = re.match(
        r"^\s*((?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*(pM|nM|uM|µM|μM|mM|M)\s*$",
        text,
        re.IGNORECASE,
    )
    if m is None:
        return None
    return float(m.group(1)), m.group(2)


def group_dose_response_series(
    store: RunStore,
    *,
    target_signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    death_signature: LinearSignature = DEFAULT_DEATH_SIGNATURE,
    proliferation_signature: LinearSignature = DEFAULT_PROLIFERATION_SIGNATURE,
    allow_mixed_provenance: bool = False,
) -> dict[str, Any]:
    """Group completed perturbations offline into dose-response curves.

    Normalizes equivalent concentration units (e.g. `100 nM` == `0.1 uM`) and strictly
    partitions series by `(dataset, cell_idx, cell_line_id, compound_id, exposure_hours)` so
    mismatched exposure durations are NEVER silently merged into one dose curve.
    """
    manifest = store.load_manifest()
    require_sha = manifest.schema_version != "1.0"
    latest = store.load_latest_results(
        require_valid_vectors=False,
        allow_mixed_provenance=allow_mixed_provenance,
    )

    series_buckets: dict[tuple[str, int, str | None, str, float | None], list[dict[str, Any]]] = {}
    exposures_by_compound_ctx: dict[tuple[str, int, str | None, str], set[float | None]] = {}
    unparsed_items: list[str] = []

    for spec in manifest.perturbations:
        rec = latest.get(spec.item_id)
        if rec is None or rec.status != "ok":
            continue
        val = store.validate_record_vector(rec, require_sha256=require_sha)
        if not val.is_valid:
            continue

        meta = spec.metadata
        compound_id = str(meta.get("compound_id") or spec.drug_name or "").strip()
        if not compound_id:
            continue

        dose_um = _resolve_spec_dose_um(spec)
        if dose_um is None:
            unparsed_items.append(spec.item_id)
            continue

        exposure_h = _validate_exposure_hours(meta.get("exposure_hours"))

        vecs = store.load_vectors(rec.item_id, record=rec)
        genes = decode_gene_array(vecs["genes"])
        ctrl = vecs["ctrl_expr"].astype(np.float64)
        base = vecs["baseline"].astype(np.float64)
        pred = vecs["predicted_expr"].astype(np.float64)
        measured_set = _load_item_measured_mask(store, rec.cell_idx, genes)
        mask_arr = np.asarray([g.upper() in measured_set for g in genes], dtype=np.bool_)
        pb = pred - base
        bc = base - ctrl
        pb_masked = pb[mask_arr]
        t_res = score_linear_signature(genes, pb, bc, target_signature, measured_mask=mask_arr)
        d_res = score_linear_signature(genes, pb, bc, death_signature, measured_mask=mask_arr)
        pr_res = score_linear_signature(genes, pb, bc, proliferation_signature, measured_mask=mask_arr)

        ctx_key = (manifest.dataset, rec.cell_idx, rec.cell_line_id, compound_id.upper())
        exposures_by_compound_ctx.setdefault(ctx_key, set()).add(exposure_h)
        bucket_key = (*ctx_key, exposure_h)
        series_buckets.setdefault(bucket_key, []).append(
            {
                "item_id": rec.item_id,
                "label": rec.label,
                "compound_id": compound_id,
                "dose_uM": dose_um,
                "exposure_hours": exposure_h,
                "n_measured_genes": int(np.sum(mask_arr)),
                "l2_p_minus_b": float(np.linalg.norm(pb_masked)) if pb_masked.size else None,
                "max_abs_p_minus_b": float(np.max(np.abs(pb_masked))) if pb_masked.size else None,
                "target_score_p_minus_b": t_res["score_model_increment"],
                "death_score_p_minus_b": d_res["score_model_increment"],
                "prolif_score_p_minus_b": pr_res["score_model_increment"],
            }
        )

    exposure_mismatches = [
        {
            "dataset": k[0],
            "cell_idx": k[1],
            "cell_line_id": k[2],
            "compound_id": k[3],
            "distinct_exposures": sorted(v for v in exps if v is not None)
            + ([None] if None in exps else []),
        }
        for k, exps in sorted(exposures_by_compound_ctx.items())
        if len(exps) > 1
    ]

    series_out: list[dict[str, Any]] = []
    for key, pts in sorted(
        series_buckets.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "", kv[0][3], -1.0 if kv[0][4] is None else kv[0][4]),
    ):
        pts.sort(key=lambda p: (p["dose_uM"], p["item_id"]))
        distinct_doses = sorted({p["dose_uM"] for p in pts})
        series_out.append(
            {
                "dataset": key[0],
                "cell_idx": key[1],
                "cell_line_id": key[2],
                "compound_id": pts[0]["compound_id"],
                "exposure_hours": key[4],
                "n_points": len(pts),
                "n_distinct_doses": len(distinct_doses),
                "note": "Exposure metadata groups predictions offline; Stage-1 prompt text uses drug/SMILES/concentration.",
                "points": pts,
            }
        )

    return {
        "run_id": manifest.run_id,
        "dataset": manifest.dataset,
        "n_series": len(series_out),
        "exposure_mismatch_groups": exposure_mismatches,
        "unparsed_dose_items": unparsed_items,
        "series": series_out,
    }


def _load_item_measured_mask(store: RunStore, cell_idx: int, genes: list[str]) -> set[str]:
    """Resolve measured-feature set for an item from custom controls_pack.json if present (fail-closed)."""
    manifest = store.load_manifest()
    if manifest.controls_pack_file:
        cells = store.load_controls_pack_cells(manifest)
        if cells is None or cell_idx not in cells:
            raise KeyError(
                f"cell_idx={cell_idx} missing from controls pack '{manifest.controls_pack_file}'."
            )
        cell = cells[cell_idx]
        if cell.measured_mask is not None:
            return {
                g.upper()
                for g, keep in zip(cell.genes, cell.measured_mask, strict=True)
                if bool(keep)
            }
    return {g.upper() for g in genes}


def _validate_exposure_hours(raw_exp: Any) -> float | None:
    if raw_exp is None:
        return None
    if isinstance(raw_exp, bool):
        raise TypeError("exposure_hours must be a finite non-negative number, not bool.")
    try:
        val = float(raw_exp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"exposure_hours must be numeric, got {raw_exp!r}.") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"exposure_hours must be finite and >= 0, got {val!r}.")
    return val


def _resolve_spec_dose_um(spec: Any) -> float | None:
    """Resolve normalized dose in uM, rejecting conflicting typed metadata vs prompted concentration."""
    if spec is None:
        return None
    meta = spec.metadata or {}
    typed_um: float | None = None
    raw_val = meta.get("dose_value")
    raw_unit = meta.get("dose_unit")
    if raw_val is not None or raw_unit is not None:
        if raw_val is None or raw_unit is None:
            raise ValueError(f"Item '{spec.item_id}' must supply both dose_value and dose_unit.")
        if isinstance(raw_val, bool):
            raise ValueError(f"Item '{spec.item_id}' dose_value must be numeric, not bool.")
        typed_um = normalize_dose_to_um(float(raw_val), str(raw_unit))
        if typed_um is None:
            raise ValueError(
                f"Item '{spec.item_id}' has unsupported or invalid typed dose: {raw_val!r} {raw_unit!r}."
            )

    prompted_um: float | None = None
    raw_conc = getattr(spec, "concentration", None)
    if raw_conc is not None:
        conc_str = str(raw_conc)
        parsed = parse_concentration_string(conc_str)
        if parsed is not None:
            prompted_um = normalize_dose_to_um(parsed[0], parsed[1])
        elif typed_um is not None:
            raise ValueError(
                f"Cannot reconcile typed dose ({typed_um} uM) with blank or unparseable prompted concentration "
                f"{raw_conc!r} on item '{spec.item_id}'."
            )

    if typed_um is not None and prompted_um is not None:
        tol = max(1e-9, 1e-6 * max(abs(typed_um), abs(prompted_um)))
        if abs(typed_um - prompted_um) > tol:
            raise ValueError(
                f"Dose metadata conflict on item '{spec.item_id}': metadata dose={typed_um} uM "
                f"disagrees with prompted concentration '{spec.concentration}' ({prompted_um} uM)."
            )
    return typed_um if typed_um is not None else prompted_um


def _extract_treatment_signature(spec: Any) -> tuple[str | None, float | None, float | None]:
    """Extract canonical (compound_id, normalized_dose_uM, exposure_hours) from a PerturbationSpec."""
    if spec is None:
        return None, None, None
    meta = spec.metadata or {}
    comp = str(meta.get("compound_id") or spec.drug_name or spec.gene or spec.treatment or "").strip().upper() or None
    dose_um = _resolve_spec_dose_um(spec)
    exp_h = _validate_exposure_hours(meta.get("exposure_hours"))
    return comp, dose_um, exp_h


_UNESTABLISHED_SCALES = frozenset({"bulk_l1000_reference_required", "ln_cp_scrna", "unknown", ""})


def compute_matched_context_contrast(
    store_target: RunStore,
    item_id_target: str,
    store_ref: RunStore,
    item_id_ref: str,
    *,
    target_signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    death_signature: LinearSignature = DEFAULT_DEATH_SIGNATURE,
    proliferation_signature: LinearSignature = DEFAULT_PROLIFERATION_SIGNATURE,
    allow_mixed_provenance: bool = False,
    allow_scale_mismatch: bool = False,
    allow_condition_mismatch: bool = False,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute matched-mask context selectivity contrast `(p_target - b_target) - (p_ref - b_ref)`.

    Verifies compatible established expression scales (rejecting placeholder scales such as
    `bulk_l1000_reference_required`), matching treatment conditions `(compound_id, dose_uM,
    exposure_hours)`, and strictly intersects measured-feature masks (never filling missing genes
    with 0.0).
    """
    m_t = store_target.load_manifest()
    m_r = store_ref.load_manifest()
    lat_t = store_target.load_latest_results(
        require_valid_vectors=False, allow_mixed_provenance=allow_mixed_provenance
    )
    lat_r = store_ref.load_latest_results(
        require_valid_vectors=False, allow_mixed_provenance=allow_mixed_provenance
    )
    rec_t = lat_t.get(item_id_target)
    rec_r = lat_r.get(item_id_ref)
    if rec_t is None or rec_t.status != "ok":
        raise KeyError(f"Target item '{item_id_target}' not found or not ok in {store_target.run_dir}")
    if rec_r is None or rec_r.status != "ok":
        raise KeyError(f"Reference item '{item_id_ref}' not found or not ok in {store_ref.run_dir}")

    val_t = store_target.validate_record_vector(rec_t, require_sha256=m_t.schema_version != "1.0")
    val_r = store_ref.validate_record_vector(rec_r, require_sha256=m_r.schema_version != "1.0")
    if not val_t.is_valid:
        raise ValueError(f"Target item '{item_id_target}' failed vector validation: {val_t.error}")
    if not val_r.is_valid:
        raise ValueError(f"Reference item '{item_id_ref}' failed vector validation: {val_r.error}")

    spec_t = next((s for s in m_t.perturbations if s.item_id == item_id_target), None)
    spec_r = next((s for s in m_r.perturbations if s.item_id == item_id_ref), None)
    comp_t, dose_t, exp_t = _extract_treatment_signature(spec_t)
    comp_r, dose_r, exp_r = _extract_treatment_signature(spec_r)
    condition_mismatches: list[str] = []
    if comp_t is None or comp_r is None:
        condition_mismatches.append(f"unestablished compound_id ({comp_t} vs {comp_r})")
    elif comp_t != comp_r:
        condition_mismatches.append(f"compound_id ({comp_t} != {comp_r})")
    if dose_t is None or dose_r is None:
        condition_mismatches.append(f"unestablished dose_uM ({dose_t} vs {dose_r})")
    elif abs(dose_t - dose_r) > max(1e-9, 1e-6 * max(abs(dose_t), abs(dose_r))):
        condition_mismatches.append(f"dose_uM ({dose_t} != {dose_r})")
    if exp_t is None or exp_r is None:
        condition_mismatches.append(f"unestablished exposure_hours ({exp_t} vs {exp_r})")
    elif abs(exp_t - exp_r) > 1e-9:
        condition_mismatches.append(f"exposure_hours ({exp_t} != {exp_r})")
    if condition_mismatches and not allow_condition_mismatch:
        raise ValueError(
            f"Context contrast condition mismatch ({', '.join(condition_mismatches)}); "
            "pass allow_condition_mismatch=True only for exploratory cross-condition comparisons."
        )

    scale_t = rec_t.expression_scale or DATASET_REGISTRY.get(m_t.dataset, {}).get("expression_scale") or ""
    scale_r = rec_r.expression_scale or DATASET_REGISTRY.get(m_r.dataset, {}).get("expression_scale") or ""
    scale_unestablished = (scale_t in _UNESTABLISHED_SCALES) or (scale_r in _UNESTABLISHED_SCALES)
    scale_mismatch = bool(scale_t != scale_r or scale_unestablished)
    if scale_mismatch and not allow_scale_mismatch:
        raise ValueError(
            f"Incompatible or unestablished expression scale between target ('{scale_t}') and "
            f"reference ('{scale_r}'); establish compatible release-specific units or pass allow_scale_mismatch=True."
        )

    vt = store_target.load_vectors(rec_t.item_id, record=rec_t)
    vr = store_ref.load_vectors(rec_r.item_id, record=rec_r)
    genes_t = decode_gene_array(vt["genes"])
    genes_r = decode_gene_array(vr["genes"])
    mask_t = _load_item_measured_mask(store_target, rec_t.cell_idx, genes_t)
    mask_r = _load_item_measured_mask(store_ref, rec_r.cell_idx, genes_r)

    g2i_t = {g.upper(): i for i, g in enumerate(genes_t) if g.upper() in mask_t}
    g2i_r = {g.upper(): i for i, g in enumerate(genes_r) if g.upper() in mask_r}
    shared_genes = sorted(set(g2i_t) & set(g2i_r))
    target_only = sorted(set(g2i_t) - set(g2i_r))
    ref_only = sorted(set(g2i_r) - set(g2i_t))
    union_n = len(set(g2i_t) | set(g2i_r))

    if not shared_genes:
        return {
            "contrast_available": False,
            "target_item_id": item_id_target,
            "ref_item_id": item_id_ref,
            "target_scale": scale_t,
            "ref_scale": scale_r,
            "scale_mismatch": scale_mismatch,
            "exploratory_scale_override": bool(scale_mismatch and allow_scale_mismatch),
            "exploratory_condition_override": bool(condition_mismatches and allow_condition_mismatch),
            "condition_mismatches": condition_mismatches,
            "n_shared_measured": 0,
            "n_target_only_measured": len(target_only),
            "n_ref_only_measured": len(ref_only),
            "jaccard_measured": 0.0,
            "mask_mismatch": bool(target_only or ref_only),
            "l2_context_contrast": None,
            "programs": None,
            "top_selective_up": [],
            "top_selective_down": [],
        }

    idx_t = np.asarray([g2i_t[g] for g in shared_genes], dtype=np.int64)
    idx_r = np.asarray([g2i_r[g] for g in shared_genes], dtype=np.int64)
    pb_t = vt["predicted_expr"].astype(np.float64)[idx_t] - vt["baseline"].astype(np.float64)[idx_t]
    pb_r = vr["predicted_expr"].astype(np.float64)[idx_r] - vr["baseline"].astype(np.float64)[idx_r]
    delta_ctx = pb_t - pb_r
    zeros = np.zeros_like(delta_ctx)

    sig_target = score_linear_signature(shared_genes, delta_ctx, zeros, target_signature)
    sig_death = score_linear_signature(shared_genes, delta_ctx, zeros, death_signature)
    sig_prolif = score_linear_signature(shared_genes, delta_ctx, zeros, proliferation_signature)

    order_desc = np.argsort(-delta_ctx, kind="mergesort")
    order_asc = np.argsort(delta_ctx, kind="mergesort")
    top_up = [
        {"gene": shared_genes[int(i)], "context_delta": round(float(delta_ctx[int(i)]), 6)}
        for i in order_desc[:top_n]
        if delta_ctx[int(i)] > 0.0
    ]
    top_down = [
        {"gene": shared_genes[int(i)], "context_delta": round(float(delta_ctx[int(i)]), 6)}
        for i in order_asc[:top_n]
        if delta_ctx[int(i)] < 0.0
    ]

    return {
        "contrast_available": True,
        "target_item_id": item_id_target,
        "ref_item_id": item_id_ref,
        "target_cell_line": rec_t.cell_line,
        "ref_cell_line": rec_r.cell_line,
        "target_scale": scale_t,
        "ref_scale": scale_r,
        "scale_mismatch": scale_mismatch,
        "exploratory_scale_override": bool(scale_mismatch and allow_scale_mismatch),
        "exploratory_condition_override": bool(condition_mismatches and allow_condition_mismatch),
        "condition_mismatches": condition_mismatches,
        "n_shared_measured": len(shared_genes),
        "n_target_only_measured": len(target_only),
        "n_ref_only_measured": len(ref_only),
        "jaccard_measured": round(len(shared_genes) / union_n, 6) if union_n else 0.0,
        "mask_mismatch": bool(target_only or ref_only),
        "l2_context_contrast": round(float(np.linalg.norm(delta_ctx)), 6),
        "max_abs_context_contrast": round(float(np.max(np.abs(delta_ctx))), 6),
        "programs": {
            "target": sig_target,
            "death": sig_death,
            "proliferation": sig_prolif,
        },
        "top_selective_up": top_up,
        "top_selective_down": top_down,
    }
