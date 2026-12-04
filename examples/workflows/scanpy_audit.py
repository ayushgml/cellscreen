"""Round-trip a lab AnnData file through CellScreen, Scanpy, and pertpy's data interface."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import scanpy as sc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("measured", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()

    measured = sc.read_h5ad(args.measured)
    try:
        assert measured.obs_names.is_unique and measured.var_names.is_unique
    finally:
        if measured.isbacked:
            measured.file.close()
    subprocess.run([
        "cellscreen", "eval", str(args.run), "--measured-h5ad", str(args.measured),
        "--mapping", str(args.mapping),
    ], check=True)
    subprocess.run(["cellscreen", "export-h5ad", str(args.run), "-o", str(args.export)], check=True)
    profiles = sc.read_h5ad(args.export)
    assert profiles.var_names.is_unique and profiles.obs_names.is_unique
    expected = profiles.layers["predicted_expr"] - profiles.layers["ctrl_expr"]
    np.testing.assert_allclose(profiles.layers["predicted_lfc"], expected, atol=1e-6)

    # pertpy uses AnnData, with a perturbation label supplied using the obs column name.
    treated = profiles[~profiles.obs["is_control"]]
    print(treated.obs[["perturbation", "cell_line", "item_id"]].to_string(index=False))
    print("Use obs['perturbation'] for pertpy labels and layers['predicted_lfc'] for effect sizes.")


if __name__ == "__main__":
    main()
