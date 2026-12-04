"""Phase A auditable biological prior integration (WS-2 Gate 3).

Provides offline, license-documented, provenance-verified joins against:
1. HGNC symbol, alias, previous-symbol, and Ensembl tables (verifying optional release-manifest
   SHA-256 digests rather than blindly stamping pinned release tags onto arbitrary files, and
   flagging ambiguous aliases and withdrawn symbols).
2. User-imported GMT gene-set files (recording file SHA-256 and HGNC resolver SHA-256).
3. DepMap Public 24Q4 (`CRISPRGeneEffect.csv` + `Model.csv` `CVCL` <-> `ACH` crosswalk,
   DOI: 10.25452/figshare.plus.27993248.v1), detecting conflicting `CVCL`/`ACH` identities,
   flagging duplicate columns resolving to the same HGNC symbol, and returning explicit
   `N/A` (`None`) for unmapped/ambiguous/conflicting entries.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cellscreen.analytics import LinearSignature
from cellscreen.schemas import PerturbationSpec

PRIOR_LICENSE_REGISTRY: dict[str, dict[str, str]] = {
    "hgnc": {
        "release": "HGNC 2025-Q4 / Ensembl GRCh38.113",
        "license": "CC0 1.0 Universal (Public Domain)",
        "url": "https://www.genenames.org/",
    },
    "depmap_24q4": {
        "release": "DepMap Public 24Q4",
        "doi": "10.25452/figshare.plus.27993248.v1",
        "license": "CC BY 4.0 (Broad Institute DepMap Portal)",
        "url": "https://doi.org/10.25452/figshare.plus.27993248.v1",
    },
    "msigdb": {
        "release": "MSigDB v2024.1.Hs",
        "license": (
            "CC BY 4.0 for MSigDB Hallmark (H) and core Broad collections; "
            "collection-specific upstream terms apply to third-party subcollections "
            "(e.g. KEGG Legacy, BioCarta, Reactome — see https://gsea-msigdb.org/gsea/msigdb_license_terms.jsp)"
        ),
        "url": "https://gsea-msigdb.org/gsea/msigdb_license_terms.jsp",
    },
    "oncokb": {
        "release": "OncoKB (gated Phase B — user-licensed)",
        "license": "Academic research free / commercial license required (MSKCC)",
        "url": "https://www.oncokb.org/terms",
    },
}

# Trusted release manifest mapping pinned SHA-256 digests of official upstream files to their
# authoritative release metadata. Matching a caller-supplied `expected_sha256` proves file
# integrity (`sha256_verified=True`) ONLY; official release attribution (`provenance_verified=True`,
# official release label, and DepMap 24Q4 DOI) requires matching an entry in this trusted manifest
# (or an explicitly supplied `trusted_release_manifest` verified by the operator).
TRUSTED_PRIOR_RELEASE_MANIFEST: dict[str, dict[str, Any]] = {
    "hgnc": {},
    "depmap_24q4": {},
}

_DEPMAP_COL_RE = re.compile(r"^(.+?)\s*\((\d+)\)\s*$")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SymbolResolution:
    """Auditable HGNC resolution outcome for a single query identifier."""

    query: str
    status: str  # "approved" | "prev_symbol" | "alias" | "ensembl" | "ambiguous" | "withdrawn" | "unmapped"
    resolved_symbol: str | None
    candidates: tuple[str, ...] = ()
    ensembl_id: str | None = None


class HGNCResolver:
    """Offline HGNC symbol/alias/previous-symbol/Ensembl resolver with provenance & ambiguity tracking."""

    def __init__(
        self,
        *,
        approved_symbols: set[str],
        prev_to_approved: dict[str, set[str]],
        alias_to_approved: dict[str, set[str]],
        ensembl_to_approved: dict[str, set[str]],
        withdrawn_symbols: set[str],
        provenance: dict[str, Any] | None = None,
    ) -> None:
        self.approved_symbols = {s.strip().upper() for s in approved_symbols if s.strip()}
        self.prev_to_approved = {
            k.strip().upper(): {v.strip().upper() for v in vals}
            for k, vals in prev_to_approved.items()
        }
        self.alias_to_approved = {
            k.strip().upper(): {v.strip().upper() for v in vals}
            for k, vals in alias_to_approved.items()
        }
        self.ensembl_to_approved = {
            k.strip().upper(): {v.strip().upper() for v in vals}
            for k, vals in ensembl_to_approved.items()
        }
        self.withdrawn_symbols = {s.strip().upper() for s in withdrawn_symbols if s.strip()}
        self.provenance = provenance or {
            "release": "in_memory_unverified",
            "provenance_verified": False,
            "sha256": None,
            "reference_license": PRIOR_LICENSE_REGISTRY["hgnc"]["license"],
        }

    @property
    def sha256(self) -> str | None:
        val = self.provenance.get("sha256")
        return str(val) if val is not None else None

    @classmethod
    def from_tsv(
        cls,
        path: str | Path,
        *,
        release: str | None = None,
        expected_sha256: str | None = None,
        trusted_release_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> HGNCResolver:
        """Load an HGNC TSV with file-integrity SHA-256 verification and trusted-manifest release binding."""
        p = Path(path).expanduser().resolve()
        actual_sha = _file_sha256(p)
        if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
            raise ValueError(
                f"HGNC TSV SHA-256 mismatch for {p.name}: expected {expected_sha256}, got {actual_sha}."
            )
        sha256_verified = expected_sha256 is not None
        manifest_map = (
            trusted_release_manifest.get("hgnc", {})
            if trusted_release_manifest is not None
            else TRUSTED_PRIOR_RELEASE_MANIFEST.get("hgnc", {})
        )
        matched_official = manifest_map.get(actual_sha) if isinstance(manifest_map, Mapping) else None
        official_verified = isinstance(matched_official, Mapping)

        approved: set[str] = set()
        prev_map: dict[str, set[str]] = {}
        alias_map: dict[str, set[str]] = {}
        ens_map: dict[str, set[str]] = {}
        withdrawn: set[str] = set()

        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                sym = (row.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                status = (row.get("status") or "Approved").strip().lower()
                if "withdrawn" in status:
                    withdrawn.add(sym)
                    continue
                approved.add(sym)
                for raw_prev in re.split(r"[|,;\s]+", (row.get("prev_symbol") or "").strip('" ')):
                    tok = raw_prev.strip().upper()
                    if tok:
                        prev_map.setdefault(tok, set()).add(sym)
                for raw_alias in re.split(r"[|,;\s]+", (row.get("alias_symbol") or "").strip('" ')):
                    tok = raw_alias.strip().upper()
                    if tok:
                        alias_map.setdefault(tok, set()).add(sym)
                ens = (row.get("ensembl_gene_id") or row.get("ensembl_id") or "").strip().upper()
                if ens:
                    ens_base = ens.split(".", 1)[0]
                    ens_map.setdefault(ens_base, set()).add(sym)

        prov = {
            "release": (
                str(matched_official.get("release") or PRIOR_LICENSE_REGISTRY["hgnc"]["release"])
                if official_verified and matched_official is not None
                else "custom_unverified"
            ),
            "caller_release_label": release,
            "sha256_verified": sha256_verified,
            "provenance_verified": official_verified,
            "expected_reference": PRIOR_LICENSE_REGISTRY["hgnc"],
            "license": PRIOR_LICENSE_REGISTRY["hgnc"]["license"],
            "source_file": p.name,
            "sha256": actual_sha,
        }
        return cls(
            approved_symbols=approved,
            prev_to_approved=prev_map,
            alias_to_approved=alias_map,
            ensembl_to_approved=ens_map,
            withdrawn_symbols=withdrawn,
            provenance=prov,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
        trusted_release_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> HGNCResolver:
        """Load an HGNC JSON mapping pack with integrity SHA-256 and trusted-manifest release binding."""
        p = Path(path).expanduser().resolve()
        actual_sha = _file_sha256(p)
        if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
            raise ValueError(
                f"HGNC JSON SHA-256 mismatch for {p.name}: expected {expected_sha256}, got {actual_sha}."
            )
        sha256_verified = expected_sha256 is not None
        manifest_map = (
            trusted_release_manifest.get("hgnc", {})
            if trusted_release_manifest is not None
            else TRUSTED_PRIOR_RELEASE_MANIFEST.get("hgnc", {})
        )
        matched_official = manifest_map.get(actual_sha) if isinstance(manifest_map, Mapping) else None
        official_verified = isinstance(matched_official, Mapping)

        raw = json.loads(p.read_text(encoding="utf-8"))
        entries = raw.get("entries", raw) if isinstance(raw, dict) else raw
        approved: set[str] = set()
        prev_map: dict[str, set[str]] = {}
        alias_map: dict[str, set[str]] = {}
        ens_map: dict[str, set[str]] = {}
        withdrawn: set[str] = set()
        for entry in entries:
            sym = str(entry.get("symbol", "")).strip().upper()
            if not sym:
                continue
            status = str(entry.get("status", "Approved")).strip().lower()
            if "withdrawn" in status:
                withdrawn.add(sym)
                continue
            approved.add(sym)
            for ps in entry.get("prev_symbols", []) or []:
                t = str(ps).strip().upper()
                if t:
                    prev_map.setdefault(t, set()).add(sym)
            for al in entry.get("aliases", []) or []:
                t = str(al).strip().upper()
                if t:
                    alias_map.setdefault(t, set()).add(sym)
            ens = str(entry.get("ensembl_id") or "").strip().upper()
            if ens:
                ens_map.setdefault(ens.split(".", 1)[0], set()).add(sym)

        declared_rel = raw.get("release") if isinstance(raw, dict) else None
        prov = {
            "release": (
                str(matched_official.get("release") or PRIOR_LICENSE_REGISTRY["hgnc"]["release"])
                if official_verified and matched_official is not None
                else "custom_unverified"
            ),
            "caller_release_label": declared_rel,
            "sha256_verified": sha256_verified,
            "provenance_verified": official_verified,
            "expected_reference": PRIOR_LICENSE_REGISTRY["hgnc"],
            "license": PRIOR_LICENSE_REGISTRY["hgnc"]["license"],
            "source_file": p.name,
            "sha256": actual_sha,
        }
        return cls(
            approved_symbols=approved,
            prev_to_approved=prev_map,
            alias_to_approved=alias_map,
            ensembl_to_approved=ens_map,
            withdrawn_symbols=withdrawn,
            provenance=prov,
        )

    def resolve(self, query: str) -> SymbolResolution:
        """Resolve one symbol/alias/Ensembl ID without silently guessing on ambiguity."""
        q = query.strip().upper()
        if not q:
            return SymbolResolution(query=query, status="unmapped", resolved_symbol=None)
        if q in self.approved_symbols:
            return SymbolResolution(query=query, status="approved", resolved_symbol=q)

        q_base = q.split(".", 1)[0]
        if q_base in self.ensembl_to_approved:
            cands = tuple(sorted(self.ensembl_to_approved[q_base]))
            if len(cands) == 1:
                return SymbolResolution(
                    query=query, status="ensembl", resolved_symbol=cands[0], ensembl_id=q_base
                )
            return SymbolResolution(
                query=query,
                status="ambiguous",
                resolved_symbol=None,
                candidates=cands,
                ensembl_id=q_base,
            )

        if q in self.prev_to_approved:
            cands = tuple(sorted(self.prev_to_approved[q]))
            if len(cands) == 1:
                return SymbolResolution(query=query, status="prev_symbol", resolved_symbol=cands[0])
            return SymbolResolution(
                query=query, status="ambiguous", resolved_symbol=None, candidates=cands
            )

        if q in self.alias_to_approved:
            cands = tuple(sorted(self.alias_to_approved[q]))
            if len(cands) == 1:
                return SymbolResolution(query=query, status="alias", resolved_symbol=cands[0])
            return SymbolResolution(
                query=query, status="ambiguous", resolved_symbol=None, candidates=cands
            )

        if q in self.withdrawn_symbols:
            return SymbolResolution(query=query, status="withdrawn", resolved_symbol=None)

        return SymbolResolution(query=query, status="unmapped", resolved_symbol=None)


def parse_gmt_file(
    gmt_path: str | Path,
    *,
    hgnc: HGNCResolver | None = None,
    direction: str = "up",
) -> tuple[dict[str, LinearSignature], dict[str, Any]]:
    """Parse a user-imported `.gmt` file into LinearSignature objects with file & resolver provenance."""
    p = Path(gmt_path).expanduser().resolve()
    file_sha = _file_sha256(p)
    signatures: dict[str, LinearSignature] = {}
    audit: dict[str, Any] = {
        "source_file": p.name,
        "sha256": file_sha,
        "hgnc_resolver_sha256": hgnc.sha256 if hgnc is not None else None,
        "hgnc_provenance_verified": (
            bool(hgnc.provenance.get("provenance_verified")) if hgnc is not None else False
        ),
        "license": (
            "User-imported GMT (verify upstream collection-specific license terms; "
            "MSigDB terms: https://gsea-msigdb.org/gsea/msigdb_license_terms.jsp)"
        ),
        "sets": {},
    }

    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"Malformed GMT line {line_no} in {p.name}: expected >=3 tab-separated fields."
                )
            set_name = parts[0].strip()
            description = parts[1].strip()
            raw_genes = [g.strip() for g in parts[2:] if g.strip()]
            resolved_weights: dict[str, float] = {}
            resolved_aliases: dict[str, str] = {}
            ambiguous: dict[str, list[str]] = {}
            withdrawn: list[str] = []
            unmapped: list[str] = []

            for raw_g in raw_genes:
                if hgnc is not None:
                    res = hgnc.resolve(raw_g)
                    if res.resolved_symbol is not None:
                        resolved_weights[res.resolved_symbol] = 1.0
                        if res.resolved_symbol != raw_g.strip().upper():
                            resolved_aliases[raw_g.strip().upper()] = res.resolved_symbol
                    elif res.status == "ambiguous":
                        ambiguous[raw_g] = list(res.candidates)
                    elif res.status == "withdrawn":
                        withdrawn.append(raw_g)
                    else:
                        resolved_weights[raw_g.strip().upper()] = 1.0
                        unmapped.append(raw_g)
                else:
                    resolved_weights[raw_g.strip().upper()] = 1.0

            w_val = -1.0 if direction == "down" else 1.0
            sig = LinearSignature(
                name=set_name,
                weights={g: w_val for g in resolved_weights},
                description=description,
                release=f"GMT:{p.name} (sha256:{file_sha[:12]})",
                role="custom",
            )
            signatures[set_name] = sig
            audit["sets"][set_name] = {
                "n_raw_genes": len(raw_genes),
                "n_unique_resolved": len(resolved_weights),
                "resolved_aliases": resolved_aliases,
                "ambiguous_genes": ambiguous,
                "withdrawn_genes": withdrawn,
                "unmapped_genes": unmapped,
            }
    return signatures, audit


@dataclass(frozen=True)
class DepMapModelRecord:
    """One row from DepMap Public 24Q4 `Model.csv`."""

    model_id: str  # ACH-xxxxxx
    cell_line_name: str
    cellosaurus_id: str | None  # CVCL_xxxx
    oncotree_lineage: str | None = None
    oncotree_primary_disease: str | None = None
    sanger_model_id: str | None = None
    cosmic_id: str | None = None


def load_depmap_models(path: Path) -> dict[str, DepMapModelRecord]:
    """Read the authoritative crosswalk for DepMap, Cellosaurus, and GDSC model IDs."""
    models: dict[str, DepMapModelRecord] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if "ModelID" not in (reader.fieldnames or []):
            raise ValueError(f"{path.name} has no DepMap ModelID column.")
        for row in reader:
            ach = (row.get("ModelID") or "").strip().upper()
            if not ach:
                continue
            cvcl_raw = (row.get("CellosaurusID") or row.get("RRID") or "").strip().upper()
            cvcl = cvcl_raw if cvcl_raw and cvcl_raw not in ("NA", "N/A", "NONE") else None
            rec = DepMapModelRecord(
                model_id=ach,
                cell_line_name=(row.get("CellLineName") or row.get("StrippedCellLineName") or "").strip(),
                cellosaurus_id=cvcl,
                oncotree_lineage=(row.get("OncotreeLineage") or "").strip() or None,
                oncotree_primary_disease=(row.get("OncotreePrimaryDisease") or "").strip() or None,
                sanger_model_id=(row.get("SangerModelID") or "").strip().upper() or None,
                cosmic_id=(row.get("COSMICID") or "").strip() or None,
            )
            if ach in models and models[ach] != rec:
                raise ValueError(f"Conflicting duplicate ModelID {ach!r} in {path.name}.")
            models[ach] = rec
    return models


def load_depmap_gene_effects(
    path: Path, *, hgnc: HGNCResolver | None = None,
    model_ids: set[str] | None = None, genes: set[str] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, list[str]]]:
    """Read all or selected Chronos gene effects, excluding ambiguous columns."""
    gene_effects: dict[str, dict[str, float]] = {}
    raw_cols_by_sym: dict[str, list[str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Malformed DepMap CRISPRGeneEffect.csv header in {path.name}")
        selected = {}
        for idx, col in enumerate(header[1:], start=1):
            raw_col = col.strip()
            match = _DEPMAP_COL_RE.match(raw_col)
            sym = (match.group(1) if match else raw_col).strip().upper()
            if hgnc is not None:
                res = hgnc.resolve(sym)
                if res.status == "ambiguous" or res.status == "withdrawn":
                    continue
                sym = res.resolved_symbol or sym
            if sym and (genes is None or sym in genes):
                raw_cols_by_sym.setdefault(sym, []).append(raw_col)
                selected[idx] = sym
        duplicates = {sym: cols for sym, cols in raw_cols_by_sym.items() if len(cols) > 1}
        columns = [(idx, sym) for idx, sym in selected.items() if sym not in duplicates]
        for row in reader:
            if not row:
                continue
            ach = row[0].strip().upper()
            if model_ids is not None and ach not in model_ids:
                continue
            effect = {}
            for idx, sym in columns:
                if idx >= len(row):
                    break
                try:
                    val = float(row[idx])
                except ValueError:
                    continue
                if math.isfinite(val):
                    effect[sym] = val
            if ach:
                gene_effects[ach] = effect
    return gene_effects, duplicates


@dataclass
class DepMapJoinResult:
    """Auditable DepMap gene-effect lookup result for one perturbation in one cell line."""

    item_id: str
    cell_line_id: str | None
    ach_model_id: str | None
    status: str  # "matched" | "ambiguous_model" | "conflicting_model_ids" | "unmapped_cell_line" | "no_targets" | "unmapped_targets"
    candidate_models: list[str] = field(default_factory=list)
    target_gene_effects: dict[str, float | None] = field(default_factory=dict)
    ambiguous_target_columns: dict[str, list[str]] = field(default_factory=dict)
    mean_gene_effect: float | None = None
    symbol_resolutions: dict[str, dict[str, Any]] = field(default_factory=dict)
    hgnc_resolver_sha256: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DepMap24Q4Store:
    """Offline loader & joiner over DepMap `Model.csv` + `CRISPRGeneEffect.csv` with manifest verification."""

    def __init__(
        self,
        *,
        models_by_ach: dict[str, DepMapModelRecord],
        cvcl_to_achs: dict[str, list[str]],
        gene_effects: dict[str, dict[str, float]],
        duplicate_symbol_columns: dict[str, list[str]],
        provenance: dict[str, Any],
    ) -> None:
        self.models_by_ach = models_by_ach
        self.cvcl_to_achs = cvcl_to_achs
        self.gene_effects = gene_effects
        self.duplicate_symbol_columns = duplicate_symbol_columns
        self.provenance = provenance

    @classmethod
    def from_files(
        cls,
        *,
        model_csv: str | Path,
        crispr_gene_effect_csv: str | Path,
        release: str | None = None,
        expected_model_csv_sha256: str | None = None,
        expected_crispr_csv_sha256: str | None = None,
        hgnc: HGNCResolver | None = None,
        trusted_release_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> DepMap24Q4Store:
        """Load DepMap `Model.csv` and `CRISPRGeneEffect.csv` strictly offline.

        Matching caller-supplied `expected_*_sha256` proves file integrity (`sha256_verified=True`).
        Official release attribution (`provenance_verified=True`, official release label, and
        DepMap 24Q4 DOI) is granted ONLY when both file digests match an entry in
        `trusted_release_manifest` (or `TRUSTED_PRIOR_RELEASE_MANIFEST["depmap_24q4"]`).
        """
        m_path = Path(model_csv).expanduser().resolve()
        g_path = Path(crispr_gene_effect_csv).expanduser().resolve()
        if not m_path.is_file():
            raise FileNotFoundError(f"DepMap Model.csv not found: {m_path}")
        if not g_path.is_file():
            raise FileNotFoundError(f"DepMap CRISPRGeneEffect.csv not found: {g_path}")

        model_sha = _file_sha256(m_path)
        crispr_sha = _file_sha256(g_path)
        if expected_model_csv_sha256 is not None and model_sha != expected_model_csv_sha256.strip().lower():
            raise ValueError(
                f"DepMap Model.csv SHA-256 mismatch: expected {expected_model_csv_sha256}, got {model_sha}."
            )
        if expected_crispr_csv_sha256 is not None and crispr_sha != expected_crispr_csv_sha256.strip().lower():
            raise ValueError(
                f"DepMap CRISPRGeneEffect.csv SHA-256 mismatch: expected {expected_crispr_csv_sha256}, got {crispr_sha}."
            )
        sha256_verified = (expected_model_csv_sha256 is not None) and (expected_crispr_csv_sha256 is not None)
        dm_manifest = (
            trusted_release_manifest.get("depmap_24q4", {})
            if trusted_release_manifest is not None
            else TRUSTED_PRIOR_RELEASE_MANIFEST.get("depmap_24q4", {})
        )
        matched_official: Mapping[str, Any] | None = None
        if isinstance(dm_manifest, Mapping):
            pair_key = f"{model_sha}:{crispr_sha}"
            cand = dm_manifest.get(pair_key)
            if isinstance(cand, Mapping):
                matched_official = cand
            elif (
                dm_manifest.get("model_csv_sha256") == model_sha
                and dm_manifest.get("crispr_gene_effect_csv_sha256") == crispr_sha
            ):
                matched_official = dm_manifest
        official_verified = matched_official is not None

        models_by_ach = load_depmap_models(m_path)
        cvcl_to_achs: dict[str, list[str]] = {}
        for ach, model in models_by_ach.items():
            if model.cellosaurus_id is not None:
                cvcl_to_achs.setdefault(model.cellosaurus_id, []).append(ach)

        for cvcl, achs in cvcl_to_achs.items():
            cvcl_to_achs[cvcl] = sorted(set(achs))

        gene_effects, duplicate_symbol_columns = load_depmap_gene_effects(g_path, hgnc=hgnc)

        provenance = {
            "release": (
                str(matched_official.get("release") or PRIOR_LICENSE_REGISTRY["depmap_24q4"]["release"])
                if official_verified and matched_official is not None
                else "custom_unverified"
            ),
            "caller_release_label": release,
            "sha256_verified": sha256_verified,
            "provenance_verified": official_verified,
            "doi": (
                str(matched_official.get("doi") or PRIOR_LICENSE_REGISTRY["depmap_24q4"]["doi"])
                if official_verified and matched_official is not None
                else None
            ),
            "expected_reference": PRIOR_LICENSE_REGISTRY["depmap_24q4"],
            "license": PRIOR_LICENSE_REGISTRY["depmap_24q4"]["license"],
            "model_csv": m_path.name,
            "model_csv_sha256": model_sha,
            "crispr_gene_effect_csv": g_path.name,
            "crispr_gene_effect_csv_sha256": crispr_sha,
            "load_hgnc_resolver_sha256": hgnc.sha256 if hgnc is not None else None,
            "duplicate_symbol_columns": duplicate_symbol_columns,
            "n_models": len(models_by_ach),
            "n_crispr_profiles": len(gene_effects),
        }
        return cls(
            models_by_ach=models_by_ach,
            cvcl_to_achs=cvcl_to_achs,
            gene_effects=gene_effects,
            duplicate_symbol_columns=duplicate_symbol_columns,
            provenance=provenance,
        )

    def lookup_targets(
        self,
        *,
        item_id: str,
        target_genes: Iterable[str],
        cell_line_id: str | None = None,
        ach_model_id: str | None = None,
        hgnc: HGNCResolver | None = None,
    ) -> DepMapJoinResult:
        """Join target genes + cell line (`CVCL_xxxx` / `ACH-xxxxxx`) to DepMap Chronos effects.

        Detects conflicts when BOTH `ach_model_id` and `cell_line_id` are supplied and disagree,
        flags colliding DepMap columns, records resolver SHA-256, and returns `None` (never 0.0)
        for ambiguous, conflicting, withdrawn, or unmapped entries.
        """
        raw_targets = [str(g).strip() for g in target_genes if str(g).strip()]
        resolved_ach: str | None = None
        candidates: list[str] = []
        resolver_sha = hgnc.sha256 if hgnc is not None else None

        if ach_model_id and cell_line_id:
            ach_up = ach_model_id.strip().upper()
            cvcl_up = cell_line_id.strip().upper()
            model_rec = self.models_by_ach.get(ach_up)
            cvcl_achs = self.cvcl_to_achs.get(cvcl_up, [])
            if (
                model_rec is None
                or (model_rec.cellosaurus_id is not None and model_rec.cellosaurus_id != cvcl_up)
                or (cvcl_achs and ach_up not in cvcl_achs)
            ):
                return DepMapJoinResult(
                    item_id=item_id,
                    cell_line_id=cvcl_up,
                    ach_model_id=ach_up,
                    status="conflicting_model_ids",
                    candidate_models=sorted(set(cvcl_achs + ([ach_up] if ach_up in self.models_by_ach else []))),
                    hgnc_resolver_sha256=resolver_sha,
                    provenance=self.provenance,
                )

        if ach_model_id:
            ach_up = ach_model_id.strip().upper()
            if ach_up in self.gene_effects:
                resolved_ach = ach_up
                candidates = [ach_up]
            else:
                return DepMapJoinResult(
                    item_id=item_id,
                    cell_line_id=cell_line_id,
                    ach_model_id=ach_up,
                    status="unmapped_cell_line",
                    hgnc_resolver_sha256=resolver_sha,
                    provenance=self.provenance,
                )
        elif cell_line_id:
            cvcl_up = cell_line_id.strip().upper()
            matched_achs = self.cvcl_to_achs.get(cvcl_up, [])
            profiled_achs = [a for a in matched_achs if a in self.gene_effects]
            if len(profiled_achs) == 0:
                return DepMapJoinResult(
                    item_id=item_id,
                    cell_line_id=cvcl_up,
                    ach_model_id=None,
                    status="unmapped_cell_line",
                    candidate_models=matched_achs,
                    hgnc_resolver_sha256=resolver_sha,
                    provenance=self.provenance,
                )
            if len(profiled_achs) > 1:
                return DepMapJoinResult(
                    item_id=item_id,
                    cell_line_id=cvcl_up,
                    ach_model_id=None,
                    status="ambiguous_model",
                    candidate_models=profiled_achs,
                    hgnc_resolver_sha256=resolver_sha,
                    provenance=self.provenance,
                )
            resolved_ach = profiled_achs[0]
            candidates = profiled_achs
        else:
            return DepMapJoinResult(
                item_id=item_id,
                cell_line_id=None,
                ach_model_id=None,
                status="unmapped_cell_line",
                hgnc_resolver_sha256=resolver_sha,
                provenance=self.provenance,
            )

        if not raw_targets:
            return DepMapJoinResult(
                item_id=item_id,
                cell_line_id=cell_line_id,
                ach_model_id=resolved_ach,
                status="no_targets",
                candidate_models=candidates,
                hgnc_resolver_sha256=resolver_sha,
                provenance=self.provenance,
            )

        profile = self.gene_effects.get(resolved_ach, {})
        effects: dict[str, float | None] = {}
        ambig_cols: dict[str, list[str]] = {}
        res_meta: dict[str, dict[str, Any]] = {}
        finite_vals: list[float] = []

        for raw_g in raw_targets:
            sym = raw_g.upper()
            if hgnc is not None:
                sr = hgnc.resolve(raw_g)
                res_meta[raw_g] = asdict(sr)
                if sr.resolved_symbol is None:
                    effects[raw_g] = None
                    continue
                sym = sr.resolved_symbol
            if sym in self.duplicate_symbol_columns:
                effects[raw_g] = None
                ambig_cols[raw_g] = list(self.duplicate_symbol_columns[sym])
                continue
            val = profile.get(sym)
            effects[raw_g] = float(val) if val is not None else None
            if val is not None:
                finite_vals.append(float(val))

        if not finite_vals:
            return DepMapJoinResult(
                item_id=item_id,
                cell_line_id=cell_line_id,
                ach_model_id=resolved_ach,
                status="unmapped_targets",
                candidate_models=candidates,
                target_gene_effects=effects,
                ambiguous_target_columns=ambig_cols,
                mean_gene_effect=None,
                symbol_resolutions=res_meta,
                hgnc_resolver_sha256=resolver_sha,
                provenance=self.provenance,
            )

        return DepMapJoinResult(
            item_id=item_id,
            cell_line_id=cell_line_id,
            ach_model_id=resolved_ach,
            status="matched",
            candidate_models=candidates,
            target_gene_effects=effects,
            ambiguous_target_columns=ambig_cols,
            mean_gene_effect=float(sum(finite_vals) / len(finite_vals)),
            symbol_resolutions=res_meta,
            hgnc_resolver_sha256=resolver_sha,
            provenance=self.provenance,
        )

    def join_perturbation_spec(
        self,
        spec: PerturbationSpec,
        *,
        cell_line_id: str | None = None,
        ach_model_id: str | None = None,
        hgnc: HGNCResolver | None = None,
    ) -> DepMapJoinResult:
        """Extract target genes from CRISPR components or `spec.metadata['target_genes']` and join."""
        targets: list[str] = []
        for comp in spec.as_components():
            if comp.modality == "crispr" and comp.gene:
                targets.append(comp.gene)
        meta_targets = spec.metadata.get("target_genes")
        if isinstance(meta_targets, list):
            targets.extend(str(g) for g in meta_targets if g)
        elif isinstance(meta_targets, str) and meta_targets.strip():
            targets.extend(t.strip() for t in re.split(r"[,;\s]+", meta_targets) if t.strip())
        seen: set[str] = set()
        unique_targets = []
        for t in targets:
            up = t.strip().upper()
            if up and up not in seen:
                seen.add(up)
                unique_targets.append(t.strip())
        return self.lookup_targets(
            item_id=spec.item_id,
            target_genes=unique_targets,
            cell_line_id=cell_line_id or spec.metadata.get("cell_line_id"),
            ach_model_id=ach_model_id or spec.metadata.get("ach_model_id"),
            hgnc=hgnc,
        )
