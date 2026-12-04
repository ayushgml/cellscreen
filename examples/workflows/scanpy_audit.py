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
    parser.add_argument("--pertpy", action="store_true", help="Check an expression distance with pertpy")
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
    if args.pertpy:
        import pertpy as pt

        item = treated.obs.iloc[0]
        matched = profiles.obs[
            profiles.obs["is_control"]
            & (profiles.obs["cell_idx"] == item["cell_idx"])
            & (profiles.obs["control_sha256"] == item["control_sha256"])
        ]
        assert len(matched) == 1, "Expected one matching control expression row"
        predicted = profiles[[item.name]].layers["predicted_expr"]
        control = profiles[matched.index].layers["ctrl_expr"]
        distance = pt.tl.Distance("euclidean")
        value = distance(predicted, control)
        np.testing.assert_allclose(value, np.linalg.norm(predicted - control), atol=1e-6)
        print(f"pertpy matched-control expression distance for {item['perturbation']}: {value:.6g}")


if __name__ == "__main__":
    main()
