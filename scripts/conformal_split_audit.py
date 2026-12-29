#!/usr/bin/env python3
"""R1 step 0: where did the bundled conformal half-widths come from, and does that
population touch the sealed evaluation fold?

PLAN.md §3 names this as R1's blocking question. The deployed intervals read their
half-widths from the committed `assets/jak/conformal_quantiles.json`, and R1 intends
to measure conditional coverage **on the sealed eval fold**
(`assets/jak/eval_split.parquet`, the round-0 time split, G9). If the molecules that
*set* those half-widths also sit in that fold, the resulting coverage is a number
measured on its own calibration population and must not be quoted (CLAUDE.md §5).

Two things are checked, in this order, and both are read-only:

1. **Provenance, proved rather than assumed.** `src/conformal.py:halfwidth` computes
   its quantile from the `cal` fold of a *scaffold* split (seed 0) of the full
   per-isoform dataset. This script reproduces that split and recomputes the
   quantile, then compares it to the committed value. Only a match establishes that
   the committed table came from this code path; a mismatch means the table's
   provenance is unknown and is itself the finding.

2. **Overlap with the sealed fold**, on **InChIKey** — never SMILES (CLAUDE.md §5).
   Reported as both the full key and the 14-character skeleton, because the deployed
   fingerprint (ECFP4, chirality off) cannot tell enantiomers apart, so a calibration
   molecule's mirror image is effectively calibrated too.

The gap calibration in the same file is calibrated on a different pool
(`cross_measured`), so that pool is counted against the sealed fold as well.

**Pre-registered stop condition (PLAN §3, written before this ran): a non-zero
overlap stops R1 and goes back to the owner.** This script does not decide; it
counts and prints.

Writes nothing. Reads only committed assets; every `build_*` call uses the cache,
which is the committed parquet.

    python scripts/conformal_split_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal                                           # noqa: E402
from src.data import panel_data                                     # noqa: E402
from src.models.features import morgan_matrix                       # noqa: E402
from src.models.isoform_regressor import fit_regressor              # noqa: E402
from src.models.scaffold_split import scaffold_split                # noqa: E402
from src.panels import DEFAULT_PANEL                                # noqa: E402

RDLogger.DisableLog("rdApp.*")

ALPHA = 0.10
SEED = 0


def inchikeys(smiles) -> set[str]:
    """InChIKeys for a list of SMILES. Identity is the InChIKey, not the SMILES."""
    out = set()
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            out.add(Chem.MolToInchiKey(mol))
    return out


def skeletons(keys) -> set[str]:
    return {k[:14] for k in keys}


def isoform_calibration(panel, isoform: str) -> tuple[list[str], float]:
    """The molecules whose residuals set this isoform's half-width, and that width.

    Mirrors `src/conformal.py:_seed_errors` line for line: the same mask, the same
    two scaffold splits with the same seed, the same regressor. Recomputing the
    quantile here is what proves the committed table came from this path.
    """
    data = panel_data.build_isoform_dataset(panel, isoform, use_cache=True)
    smiles = data["smi"].tolist()
    X, mask = morgan_matrix(smiles)
    y = data["pchembl"].to_numpy()[mask]
    kept = [s for s, keep in zip(smiles, mask) if keep]

    trpool, _test = scaffold_split(kept, test_frac=0.2, seed=SEED)
    ptr_rel, cal_rel = scaffold_split([kept[i] for i in trpool], test_frac=0.25, seed=SEED)
    ptr, cal = trpool[ptr_rel], trpool[cal_rel]

    model = fit_regressor(X[ptr], y[ptr])
    cal_res = np.abs(y[cal] - model.predict(X[cal]))
    return [kept[i] for i in cal], conformal.conformal_quantile(cal_res, ALPHA)


def main() -> int:
    panel = DEFAULT_PANEL
    table = json.loads(conformal.bundled_quantiles(panel).read_text(encoding="utf-8"))

    eval_split = panel_data.load_eval_split(panel)
    eval_fold = eval_split.loc[eval_split["fold"] == "eval", "smi"].tolist()
    eval_keys = inchikeys(eval_fold)
    eval_skel = skeletons(eval_keys)

    print(f"panel {panel.name} · alpha={ALPHA} · seed={SEED}")
    print(f"sealed eval fold: {len(eval_split)} rows, "
          f"{len(eval_fold)} in fold 'eval', {len(eval_keys)} unique InChIKeys\n")

    print("1. provenance — does the committed half-width come from this code path?")
    print(f"  {'isoform':8} {'committed':>12} {'recomputed':>12} {'match':>7} {'n_cal':>7}")
    calibration: dict[str, list[str]] = {}
    drift = []
    for isoform in panel.isoforms:
        committed = table.get(f"{isoform}|alpha={ALPHA}|seed={SEED}")
        cal_smiles, recomputed = isoform_calibration(panel, isoform)
        calibration[isoform] = cal_smiles
        match = committed is not None and abs(float(committed) - recomputed) < 1e-9
        if not match:
            drift.append(isoform)
        print(f"  {isoform:8} {float(committed):12.6f} {recomputed:12.6f} "
              f"{str(match):>7} {len(cal_smiles):7d}")
    if drift:
        print(f"\n  MISMATCH on {drift}: the committed table did not come from this "
              "path, so its calibration population is unknown. That is the finding — "
              "do not substitute the recomputed value.")

    print("\n2. overlap — calibration molecules inside the sealed eval fold")
    print(f"  {'isoform':8} {'n_cal_keys':>11} {'full':>6} {'skeleton':>9} {'%full':>7}")
    totals = {}
    for isoform, cal_smiles in calibration.items():
        keys = inchikeys(cal_smiles)
        full = len(keys & eval_keys)
        skel = len(skeletons(keys) & eval_skel)
        totals[isoform] = (len(keys), full, skel)
        pct = 100.0 * full / len(keys) if keys else 0.0
        print(f"  {isoform:8} {len(keys):11d} {full:6d} {skel:9d} {pct:6.1f}%")

    union = set()
    for cal_smiles in calibration.values():
        union |= inchikeys(cal_smiles)
    union_full = len(union & eval_keys)
    union_skel = len(skeletons(union) & eval_skel)
    print(f"  {'union':8} {len(union):11d} {union_full:6d} {union_skel:9d} "
          f"{100.0 * union_full / len(union) if union else 0.0:6.1f}%")

    print("\n3. gap calibration pool (cross_measured) against the same fold")
    cross = panel_data.build_cross_measured(panel, use_cache=True)
    cross_keys = inchikeys(cross["smi"].tolist())
    print(f"  cross_measured: {len(cross)} rows, {len(cross_keys)} unique InChIKeys, "
          f"full-key overlap {len(cross_keys & eval_keys)}, "
          f"skeleton overlap {len(skeletons(cross_keys) & eval_skel)}")
    print("  (the gap half-width is calibrated on a sub-split of this pool, so this "
          "is an upper bound on its overlap, not the overlap itself)")

    print("\nverdict (pre-registered in PLAN §3 before this ran):")
    if union_full == 0 and union_skel == 0:
        print("  overlap is 0 — R1 may score the sealed eval fold with the committed "
              "half-widths.")
        return 0
    print(f"  overlap is NOT 0 (full {union_full}, skeleton {union_skel}) — R1 stops "
          "here and returns to the owner. Coverage measured on this fold with the "
          "committed half-widths would be scored on part of its own calibration "
          "population.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
