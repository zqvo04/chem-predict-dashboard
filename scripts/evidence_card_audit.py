"""The reproduction path for section 2 of the evidence-card design.

Every count the design leans on, printed from the committed assets. Read-only:
nothing under `assets/` is written, no model is fitted, no sealed population is
read or scored. Run it and compare the output against the design's table; when
they disagree, the document is what gets corrected.

    python scripts/evidence_card_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evidence import _training_keys  # noqa: E402
from src.panels import get_panel  # noqa: E402

RDLogger.DisableLog("rdApp.*")
PANEL = get_panel("jak")
EVIDENCE = PANEL.root / "assets" / "evidence"


def _activity() -> pd.DataFrame:
    act = pd.read_parquet(EVIDENCE / "activity.parquet")
    assay = pd.read_parquet(EVIDENCE / "assay.parquet")[["assay_chembl_id", "assay_type"]]
    return act.merge(assay, on="assay_chembl_id", how="left")


def main() -> None:
    manifest = json.loads((EVIDENCE / "manifest.json").read_text())
    print(f"release (manifest sources): {manifest['sources']}")

    for name in ("activity", "assay", "molecule", "target", "library_member"):
        path = EVIDENCE / f"{name}.parquet"
        print(f"{name:<15} rows={len(pd.read_parquet(path)):>7}  "
              f"{path.stat().st_size / 1e6:.2f} MB")

    act = _activity()
    print("\nactivity rows per target")
    print(act.groupby("target_chembl_id").size().to_string())

    print("\nstandard_relation")
    print(act["standard_relation"].value_counts(dropna=False).to_string())
    print(f"relation != '=' : {(act['standard_relation'] != '=').mean():.4f}")

    print("\nassay_type over activity rows")
    print(act["assay_type"].value_counts(dropna=False).to_string())

    for column in ("pchembl_value", "document_year", "standard_units"):
        print(f"\n{column}: null frac {act[column].isna().mean():.4f}", end="")
        if column == "document_year":
            print(f"  range {act[column].min():.0f}-{act[column].max():.0f}", end="")
        print()
    print("\nstandard_units (top 6)")
    print(act["standard_units"].value_counts(dropna=False).head(6).to_string())

    jak = act[act["target_chembl_id"].isin(PANEL.chembl_ids.values())]
    per_pair = jak.groupby(["target_chembl_id", "inchikey"]).size()
    print("\nrows per (molecule, target), JAK targets")
    print(per_pair.quantile([.5, .75, .9, .95, .99, 1.0]).to_string())

    print("\nper isoform")
    for isoform, target in PANEL.chembl_ids.items():
        frame = pd.read_parquet(PANEL.root / "assets" / PANEL.name / f"{isoform}.parquet")
        # The card's own key path, so the audit measures what the screen shows: the
        # parent InChIKey (D13), not `MolToInchiKey` of the frame's spelling.
        keys = list(_training_keys(PANEL, isoform))
        on_target = act[act["target_chembl_id"] == target]
        have = set(on_target["inchikey"])
        hit = sum(1 for k in keys if k in have)
        sub = on_target[on_target["inchikey"].isin(set(keys))]
        with np.load(PANEL.ad_bundled / f"{isoform}.npz") as z:
            n_fps = z["fps"].shape[0]
        print(f"  {isoform}: train_rows={len(frame)} unique_inchikey={len(set(keys))} "
              f"with_row_on_target={hit} ({hit / len(frame):.4f}) "
              f"censored_frac={(sub['standard_relation'] != '=').mean():.4f} "
              f"multi_assay_type={(sub.groupby('inchikey')['assay_type'].nunique() > 1).sum()} "
              f"multi_standard_type={(sub.groupby('inchikey')['standard_type'].nunique() > 1).sum()} "
              f"npz_fps={n_fps} aligned={n_fps == len(frame)}")


if __name__ == "__main__":
    main()
