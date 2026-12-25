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

**How weak the 38 are, in counts.** 36 of the 38 "no contradiction" cells are censored
on the Davis side (`davis_censored`, `davis_pkd` exactly 5.0 — the no-binding floor),
so they are two assays independently reporting nothing measurable at their own
detection limits, and 17 of the 38 are the identical floor 5.0 on both sides, where
the agreement is definitional rather than evidential. The 38 may not be quoted without
these two counts. Both counts are taken over the 38, not over the 40: today no
exceeding cell is censored, so the totals coincide, but the paragraph below says
exactly when they would not.

**The verdict reads `davis_pkd` as a value, and for a censored cell it is a bound.**
A censored Davis cell says the true pKd is <= 5.0, so it cannot contradict a sealed
bound at or above 5.0, and the `>` comparison is sound for those cells only because
of that. For a sealed bound *below* 5.0 the verdict is undefined — a censored 5.0
against a bound of 4.52 would be labelled `davis_exceeds_bound` when both statements
are "<=" and nothing is contradicted. No such bound occurs in the current 40 (the
minimum `pchembl_upper` among the censored cells is exactly 5.0), but
`assets/jak/sealed_negatives.parquet` holds 65 rows below 5.0, so extending this
comparison to another target or a later seal has to settle the censored case first.

Identity is the full InChIKey, and the join is `(inchikey, seal target == sealed
negative isoform)`; the output calls that column `isoform`. The granularity is
load-bearing and the 40 is not invariant to it: joining on the 14-character InChIKey
skeleton — the granularity this repository subtracts on, because the deployed
fingerprint is stereo-blind — admits 6 further cells and 2 further molecules, 46 / 16
rather than 40 / 14. A sealed bound was measured on the exact stereoisomer, so the
comparison is on the full key.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kinase_audit_seal import REPORT_DIR                   # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
SEALED_NEGATIVES = _ROOT / "assets" / "jak" / "sealed_negatives.parquet"
ISOFORMS = ("JAK1", "JAK2", "JAK3")


def calibration(key_chars: int | None = None) -> pd.DataFrame:
    """The 40 cells, one row per molecule-isoform pair the two seals share.

    `key_chars=14` joins on the InChIKey skeleton instead of the full key — the
    granularity this repository subtracts on — and is how the 46 / 16 in the module
    docstring is computed rather than asserted. The published comparison is the full
    key; the skeleton run exists so a reader can see that the 40 is not invariant to
    the identity key, which is the whole reason the key is named every time.
    """
    seals = pd.concat(
        [pd.read_parquet(REPORT_DIR / f"{isoform}.parquet") for isoform in ISOFORMS],
        ignore_index=True,
    ).rename(columns={"target": "isoform", "pkd": "davis_pkd",
                      "is_censored": "davis_censored"})
    negatives = pd.read_parquet(SEALED_NEGATIVES)

    right = seals[["inchikey", "isoform", "davis_pkd", "davis_censored"]]
    if key_chars is None:
        cells = negatives.merge(right, on=["inchikey", "isoform"], how="inner")
    else:
        key = f"key{key_chars}"
        # The joined identity *is* the skeleton on this branch, so it is what the
        # returned `inchikey` column carries. Keeping the negatives side's full key
        # instead would count molecules at the granularity this branch exists to vary
        # — one reading is distinct skeletons, the other distinct full keys of one
        # frame. Both are 16 today, which is why the published figure is unambiguous
        # and why the column still has to be the key that was joined on.
        cells = (negatives.assign(**{key: negatives.inchikey.str[:key_chars]})
                 .drop(columns="inchikey")
                 .merge(right.assign(**{key: right.inchikey.str[:key_chars]})
                        .drop(columns="inchikey"),
                        on=[key, "isoform"], how="inner")
                 .rename(columns={key: "inchikey"}))
    cells["verdict"] = [
        "davis_exceeds_bound" if davis > bound else "no_contradiction"
        for davis, bound in zip(cells["davis_pkd"], cells["pchembl_upper"])
    ]
    return cells[[
        "inchikey", "isoform", "pchembl_upper", "davis_pkd", "davis_censored",
        "verdict",
    ]]


def exceedance_identity(cells: pd.DataFrame | None = None) -> list[dict]:
    """Structural identity of each exceeding molecule, from the two committed SMILES.

    §17e's claim that an exceedance is not a join artifact rests on more than the
    InChIKey match: the seal and the sealed negative have to be the same *structure*,
    not two things that happen to share a key — one fragment (a free base, not a salt
    whose parent was keyed), no stereocentre the key could have flattened, and the
    same canonical SMILES once each is read by RDKit. §17 promises every figure in it
    reproduces from committed code, so the three are computed here rather than quoted
    from the ad-hoc check that first produced them (CLAUDE.md §5).
    """
    cells = calibration() if cells is None else cells
    seal_smiles = {}
    for isoform in ISOFORMS:
        rows = pd.read_parquet(REPORT_DIR / f"{isoform}.parquet")
        seal_smiles.update(zip(rows["inchikey"], rows["smi"]))
    negatives = pd.read_parquet(SEALED_NEGATIVES)
    bound_smiles = dict(zip(negatives["inchikey"], negatives["smi"]))

    out = []
    for key in sorted(set(cells.loc[cells.verdict == "davis_exceeds_bound", "inchikey"])):
        davis, bound = Chem.MolFromSmiles(seal_smiles[key]), Chem.MolFromSmiles(bound_smiles[key])
        canonical = Chem.MolToSmiles(davis)
        out.append({
            "inchikey": key,
            "n_fragments": len(Chem.GetMolFrags(davis)),
            "n_stereocentres": len(Chem.FindMolChiralCenters(
                davis, includeUnassigned=True, useLegacyImplementation=False)),
            "canonical_match": canonical == Chem.MolToSmiles(bound),
            "canonical_smiles": canonical,
        })
    return out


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
    for ident in exceedance_identity(cells):
        print(f"    {ident['inchikey']}  not a join artifact: "
              f"{ident['n_fragments']} fragment(s) · "
              f"{ident['n_stereocentres']} stereocentre(s) · canonical SMILES "
              f"{'identical' if ident['canonical_match'] else 'DIFFERENT'} "
              f"({ident['canonical_smiles']})")
    # Scoped to the non-contradicting cells, because that is what the closing line
    # calls them. The two quantities coincide on today's 40 — no exceeding cell is
    # censored — but on a sealed bound below 5.0 (the undefined case this module's
    # docstring warns about) a censored cell would be labelled `davis_exceeds_bound`,
    # and a count taken over all 40 would then describe cells it had not counted.
    settled = cells[cells.verdict == "no_contradiction"]
    censored = int(settled.davis_censored.sum())
    ties = int(((settled.davis_pkd == 5.0) & (settled.pchembl_upper == 5.0)).sum())
    print(f"  of those, censored on the Davis side: {censored}/{len(settled)}; "
          f"both sides at the floor 5.0: {ties}/{len(settled)}")
    skeleton = calibration(14)
    print(f"  on the 14-character skeleton instead: {len(skeleton)} cells / "
          f"{skeleton.inchikey.nunique()} molecules — the published comparison is the "
          "full key, and this line is why the key has to be named with the count")
    print("Exploratory, not a gate (design §6): the comparison was run before its "
          "criterion was written, and agreeing upper bounds do not pin the value. "
          f"{censored} of the non-contradicting cells are a Davis censoring floor "
          f"and {ties} are the same floor on both sides, so their agreement is "
          "largely definitional rather than evidential.")


if __name__ == "__main__":
    main()
