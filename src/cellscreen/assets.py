"""Hugging Face asset loader and local cache for CellGemma decoders, controls, and KG sentences."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from cellscreen.constants import DATASET_REGISTRY, DEFAULT_HF_MODEL_ID


@dataclass(frozen=True)
class ControlCellData:
    """Baseline control expression, mean-shift prediction, and cell-line/preparation provenance."""

    dataset: str
    cell_idx: int
    genes: list[str]
    ctrl_expr: np.ndarray
    mean_delta: np.ndarray
    baseline: np.ndarray
    cell_metadata: dict[str, Any]
    cell_line: str | None = None
    cell_line_id: str | None = None
    expression_scale: str | None = None
    measured_mask: np.ndarray | None = None
    cell_id: str | None = None
    control_type: str | None = None
    source_evidence: str | None = None
    bio_prep_id: str | None = None
    qualification_status: str | None = None

    def compute_digest(self) -> str:
        """Deterministic SHA-256 digest over ordered genes, ctrl_expr, mean_delta (+ measured_mask if custom)."""
        h = hashlib.sha256()
        h.update(self.dataset.strip().lower().encode("utf-8"))
        h.update(b"\x00")
        h.update("\n".join(g.strip().upper() for g in self.genes).encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(self.ctrl_expr, dtype="<f4").tobytes())
        h.update(b"\x00")
        h.update(np.ascontiguousarray(self.mean_delta, dtype="<f4").tobytes())
        if self.measured_mask is not None:
            h.update(b"\x00mask:")
            h.update(np.ascontiguousarray(self.measured_mask, dtype=np.bool_).tobytes())
        return h.hexdigest()


_PARSED_JSON_CACHE: dict[tuple[str, int, int], Any] = {}


def _load_json_cached(path: Path) -> Any:
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if key in _PARSED_JSON_CACHE:
        return _PARSED_JSON_CACHE[key]
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    # Keep cache bounded
    if len(_PARSED_JSON_CACHE) > 32:
        _PARSED_JSON_CACHE.clear()
    _PARSED_JSON_CACHE[key] = data
    return data


class CellGemmaAssetManager:
    """Downloads and caches CellGemma auxiliary assets (decoders, controls_sample, kg_sentences)."""

    def __init__(
        self,
        model_id: str = DEFAULT_HF_MODEL_ID,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        asset_repo_id: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.asset_repo_id = asset_repo_id
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.local_files_only = local_files_only
        self.revision = revision
        self._controls_cache: dict[str, Any] | None = None
        self._kg_cache: dict[str, str] | None = None
        self._mean_delta_cache: dict[str, dict[str, float]] = {}

    def _effective_hf_repo_id(self) -> str:
        if self.asset_repo_id:
            return self.asset_repo_id
        p = Path(self.model_id).expanduser()
        if p.exists() or self.model_id.startswith(("/", "./", "../", "~")):
            return DEFAULT_HF_MODEL_ID
        return self.model_id

    def download_file(self, filename: str) -> Path:
        """Resolve a file from a local model directory first, then fall back to the auxiliary HF repo."""
        local_candidate = Path(self.model_id).expanduser() / filename
        if local_candidate.exists():
            return local_candidate

        path = hf_hub_download(
            repo_id=self._effective_hf_repo_id(),
            filename=filename,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            revision=self.revision,
        )
        return Path(path)

    def load_json(self, filename: str) -> Any:
        path = self.download_file(filename)
        return _load_json_cached(path)

    def load_decoder_artifacts(self, dataset: str) -> tuple[dict[str, Any], Path, dict[str, float]]:
        """Return (decoder_config, weights_safetensors_path, mean_delta_global)."""
        ds = dataset.strip().lower()
        if ds not in DATASET_REGISTRY:
            valid = ", ".join(sorted(DATASET_REGISTRY))
            raise ValueError(f"Unknown dataset decoder '{dataset}'. Valid datasets: {valid}")

        cfg = self.load_json(f"decoders/{ds}/config.json")
        weights_path = self.download_file(f"decoders/{ds}/model.safetensors")
        mean_deltas = self.load_mean_deltas(ds)
        return cfg, weights_path, mean_deltas

    def load_decoder_digests(
        self,
        dataset: str,
        *,
        tokenizer_model_id: str | None = None,
    ) -> dict[str, str | None]:
        """Compute deterministic SHA-256 digests for decoder, mean_delta, tokenizer, and HF revision."""
        ds = dataset.strip().lower()
        cfg_path = self.download_file(f"decoders/{ds}/config.json")
        weights_path = self.download_file(f"decoders/{ds}/model.safetensors")
        md_path = self.download_file(f"decoders/{ds}/mean_delta_global.json")

        def _sha_single_file(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        def _sha_pair(p1: Path, p2: Path) -> str:
            h = hashlib.sha256()
            h.update(_sha_single_file(p1).encode("ascii"))
            h.update(b":")
            h.update(_sha_single_file(p2).encode("ascii"))
            return h.hexdigest()

        # Always prefer the actual resolved HF snapshot commit hash over a mutable branch ref (e.g. 'main')
        resolved_rev: str | None = None
        for candidate in (weights_path, cfg_path, md_path):
            parts = candidate.parts
            if "snapshots" in parts:
                s_idx = parts.index("snapshots")
                if s_idx + 1 < len(parts):
                    resolved_rev = parts[s_idx + 1]
                    break
        if resolved_rev is None:
            resolved_rev = self.revision

        tok_sha: str | None = None
        tok_candidates: list[str] = []
        if tokenizer_model_id and tokenizer_model_id != self.model_id:
            tok_candidates.append(tokenizer_model_id)
        tok_candidates.append(self.model_id)
        for tok_src in tok_candidates:
            try:
                local_tok = Path(tok_src).expanduser() / "tokenizer.json"
                if local_tok.is_file():
                    tok_sha = _sha_single_file(local_tok)
                    break
                if tok_src == self.model_id:
                    tok_path = self.download_file("tokenizer.json")
                else:
                    tok_path = Path(
                        hf_hub_download(
                            repo_id=tok_src,
                            filename="tokenizer.json",
                            cache_dir=self.cache_dir,
                            local_files_only=self.local_files_only,
                            revision=self.revision,
                        )
                    )
                if tok_path.is_file():
                    tok_sha = _sha_single_file(tok_path)
                    break
            except Exception:  # noqa: BLE001, S112
                continue

        return {
            "decoder_sha256": _sha_pair(cfg_path, weights_path),
            "mean_delta_sha256": _sha_single_file(md_path),
            "tokenizer_sha256": tok_sha,
            "asset_revision": resolved_rev,
        }

    def load_mean_deltas(self, dataset: str) -> dict[str, float]:
        ds = dataset.strip().lower()
        if ds not in self._mean_delta_cache:
            raw = self.load_json(f"decoders/{ds}/mean_delta_global.json")
            self._mean_delta_cache[ds] = {k.upper(): float(v) for k, v in raw.items()}
        return self._mean_delta_cache[ds]

    def load_kg_sentences(self) -> dict[str, str]:
        if self._kg_cache is None:
            raw = self.load_json("kg_sentences.json")
            self._kg_cache = {k.upper(): str(v).strip() for k, v in raw.items()}
        return self._kg_cache

    def load_controls_all(self) -> dict[str, Any]:
        if self._controls_cache is None:
            self._controls_cache = self.load_json("controls_sample.json")
        return self._controls_cache

    def load_control_cell(self, dataset: str, cell_idx: int = 0) -> ControlCellData:
        """Load baseline control expression, mean-shift baseline, and dataset-level provenance."""
        ds = dataset.strip().lower()
        controls_all = self.load_controls_all()
        if ds not in controls_all:
            raise KeyError(
                f"Dataset '{ds}' not present in controls_sample.json. "
                f"Available: {', '.join(sorted(controls_all))}"
            )
        ds_controls = controls_all[ds]
        cells = ds_controls["cells"]
        if cell_idx < 0 or cell_idx >= len(cells):
            raise IndexError(
                f"cell_idx={cell_idx} out of range for dataset '{ds}' (0..{len(cells) - 1})"
            )

        genes = [str(g).upper() for g in ds_controls["genes"]]
        cell = cells[cell_idx]
        ctrl_expr = np.asarray(cell["expression"], dtype=np.float32)
        mean_deltas = self.load_mean_deltas(ds)
        mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)

        # Propagate dataset-level provenance (e.g. A549 / CVCL_0023, K562 / CVCL_0004)
        # alongside per-cell metadata without letting cell keys erase parent identity.
        parent_meta = {
            k: v for k, v in ds_controls.items() if k not in ("genes", "cells")
        }
        cell_meta = {**parent_meta, **{k: v for k, v in cell.items() if k != "expression"}}
        cell_line = str(cell_meta["cell_line"]) if cell_meta.get("cell_line") is not None else None
        cell_line_id = (
            str(cell_meta["cell_line_id"]) if cell_meta.get("cell_line_id") is not None else None
        )
        expression_scale = DATASET_REGISTRY.get(ds, {}).get("expression_scale")

        return ControlCellData(
            dataset=ds,
            cell_idx=cell_idx,
            genes=genes,
            ctrl_expr=ctrl_expr,
            mean_delta=mean_vec,
            baseline=baseline,
            cell_metadata=cell_meta,
            cell_line=cell_line,
            cell_line_id=cell_line_id,
            expression_scale=expression_scale,
        )
