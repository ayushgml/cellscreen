"""Hugging Face asset loader and local cache for CellGemma decoders, controls, and KG sentences."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from cellscreen.constants import DATASET_REGISTRY, DEFAULT_HF_MODEL_ID


@dataclass(frozen=True)
class ControlCellData:
    """Baseline control expression, mean-shift prediction, and cell-line provenance."""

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


class CellGemmaAssetManager:
    """Downloads and caches CellGemma auxiliary assets (decoders, controls_sample, kg_sentences)."""

    def __init__(
        self,
        model_id: str = DEFAULT_HF_MODEL_ID,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.local_files_only = local_files_only
        self.revision = revision
        self._controls_cache: dict[str, Any] | None = None
        self._kg_cache: dict[str, str] | None = None
        self._mean_delta_cache: dict[str, dict[str, float]] = {}

    def download_file(self, filename: str) -> Path:
        """Resolve a file from a local model directory or download via Hugging Face Hub."""
        local_candidate = Path(self.model_id) / filename
        if local_candidate.exists():
            return local_candidate

        path = hf_hub_download(
            repo_id=self.model_id,
            filename=filename,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            revision=self.revision,
        )
        return Path(path)

    def load_json(self, filename: str) -> Any:
        path = self.download_file(filename)
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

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
