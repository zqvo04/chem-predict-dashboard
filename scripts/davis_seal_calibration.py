"""Reproduce design §6's calibration comparison from committed assets alone.

Two independent upper bounds on the same molecule-isoform pairs: this repository's
sealed non-binder bounds (`assets/jak/sealed_negatives.parquet`, censored ChEMBL
records — measured upper bounds, not assumed inactives) and Davis 2011's no-binding
floor (`assets/kinase_audit/JAK{1,2,3}.parquet`). Nothing is written and nothing is
fetched: the comparison has to hold on a fresh clone, which is the whole reason it is
committed rather than quoted from the scratch script that first produced it
(CLAUDE.md §5).

Design §6, carried over verbatim in substance:

    **Before this design was written, during the feasibility check, the 14-molecule
    comparison had already been run and its result seen.** So this comparison's pass
    criterion cannot be pre-registered — writing the criterion knowing the answer is
    the garden of forking paths that CLAUDE.md §5 forbids. **The calibration
    comparison is therefore reported as exploratory descriptive statistics, not as a
    gate.** Only the unseen §5d and the ten-target seal are properly pre-registered.

    **Limit of interpretation:** the 38 cells of "no contradiction" are **two upper
    bounds agreeing**, and two agreeing upper bounds do not pin the value down. What
    these 40 cells say is "Davis did not overturn the seal", not "the seal is right".

Identity is the full InChIKey, and the join is `(inchikey, seal target == sealed
negative isoform)`; the output calls that column `isoform`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kinase_audit_seal import REPORT_DIR                   # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
SEALED_NEGATIVES = _ROOT / "assets" / "jak" / "sealed_negatives.parquet"
ISOFORMS = ("JAK1", "JAK2", "JAK3")


def calibration() -> pd.DataFrame:
    """The 40 cells, one row per molecule-isoform pair the two seals share."""
    seals = pd.concat(
        [pd.read_parquet(REPORT_DIR / f"{isoform}.parquet") for isoform in ISOFORMS],
        ignore_index=True,
    ).rename(columns={"target": "isoform", "pkd": "davis_pkd",
                      "is_censored": "davis_censored"})
    negatives = pd.read_parquet(SEALED_NEGATIVES)

    cells = negatives.merge(
        seals[["inchikey", "isoform", "davis_pkd", "davis_censored"]],
        on=["inchikey", "isoform"], how="inner")
    cells["verdict"] = [
        "davis_exceeds_bound" if davis > bound else "no_contradiction"
        for davis, bound in zip(cells["davis_pkd"], cells["pchembl_upper"])
    ]
    return cells[[
        "inchikey", "isoform", "pchembl_upper", "davis_pkd", "davis_censored",
        "verdict",
    ]]


def main() -> None:
    cells = calibration()
    counts = cells["verdict"].value_counts()
    print(f"{len(cells)} cells / {cells.inchikey.nunique()} molecules  "
          f"({cells.isoform.value_counts().to_dict()})")
    print(f"  no contradiction    {counts.get('no_contradiction', 0):>3}")
    print(f"  Davis exceeds bound {counts.get('davis_exceeds_bound', 0):>3}")
    exceeding = cells[cells.verdict == "davis_exceeds_bound"]
    for row in exceeding.itertuples():
        print(f"    {row.inchikey}  {row.isoform}  "
              f"davis pKd {row.davis_pkd:.3f} vs bound {row.pchembl_upper:.3f}")
    print("Exploratory, not a gate (design §6): the comparison was run before its "
          "criterion was written, and agreeing upper bounds do not pin the value.")


if __name__ == "__main__":
    main()
