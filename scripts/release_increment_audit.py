#!/usr/bin/env python3
"""Phase 0A: how many molecules would a pre-registered ranking get scored on per year?

ROADMAP section 12, open question 6 — "릴리스당 라이브러리 분자 몇 개가 새 JAK 측정을
얻는가". Stage 7 (prediction pre-registration) is only worth building if that number
is not ~0: a ranking committed with a hash and a date earns its keep by being scored
against measurements that arrived *after* it, and if no measurements arrive there is
nothing to score.

**This is a publication-year proxy, not a release count.** The evidence store holds
one release (chembl_37), so release-over-release deltas are not computable from it.
What is computable is `document_year`: the year a measurement's paper was published.
A 2019 paper can enter ChEMBL in a 2024 release, so this bounds the *rate* at which
new panel measurements appear, never the release they appear in. A real release
delta needs two releases ingested side by side (Stage 1 work, not this script).

Three quantities, because one point estimate would hide the assumption that produces
it:

  upper bound   molecules receiving their first quantified panel measurement in year Y,
                over the whole store. No library restriction — this is the ceiling for
                *any* registered ranking, however the library is drawn.
  measured floor of those, the ones already in the committed wide library. Biased low
                on purpose: the library was built to exclude the panel's own actives
                (`_gate_training_smiles`), so a molecule that becomes a panel active
                is partly screened out of this count by construction.
  prior-presence of those, the ones already carrying a measurement on some *other*
                target in the store before year Y. This is the fraction that pre-
                registration actually depends on — a molecule nobody had ever assayed
                cannot be in a library that was built from assayed molecules.

The censored arm is counted the same way, because the falsification audit's negative
population (the sealed 414) has the same question hanging over it.

Offline and deterministic: reads only assets/evidence/*.parquet.

    python scripts/release_increment_audit.py [panel]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.panel_data import CENSORED_RELATIONS  # noqa: E402
from src.panels import PANELS, PanelSpec, get_panel  # noqa: E402

RECENT_YEARS = 5


def _evidence(panel: PanelSpec, name: str) -> pd.DataFrame:
    return pd.read_parquet(panel.root / "assets" / "evidence" / f"{name}.parquet")


def audit(panel: PanelSpec) -> tuple[pd.DataFrame, dict]:
    act = _evidence(panel, "activity")
    library = set(_evidence(panel, "library_member")["inchikey"])
    ids = set(panel.chembl_ids.values())

    on_panel = act["target_chembl_id"].isin(ids)
    quantified = act[on_panel & act["pchembl_value"].notna()]
    censored = act[on_panel
                   & act["pchembl_value"].isna()
                   & act["standard_relation"].isin(CENSORED_RELATIONS)]

    first_q = quantified.groupby("inchikey")["document_year"].min()
    # Censored-only: a molecule with a quantified record anywhere in the panel is a
    # binder with a number, not a non-binder, whatever else was also measured on it.
    censored_only = censored[~censored["inchikey"].isin(set(first_q.index))]
    first_c = censored_only.groupby("inchikey")["document_year"].min()

    # Earliest year this molecule was measured on a target that is NOT in the panel.
    # The store holds 7 targets, so for the JAK panel "other" means PI3K and nothing
    # else — a floor on prior presence, not an estimate of it.
    other = act[~on_panel]
    first_other = other.groupby("inchikey")["document_year"].min()

    def _rows(first: pd.Series, label: str) -> pd.DataFrame:
        frame = first.rename("year").reset_index()
        frame["in_library"] = frame["inchikey"].isin(library)
        prior = frame["inchikey"].map(first_other)
        frame["prior_other"] = prior.notna() & (prior < frame["year"])
        out = (frame.groupby("year")
                    .agg(n=("inchikey", "size"),
                         in_library=("in_library", "sum"),
                         prior_other=("prior_other", "sum"))
                    .astype(int))
        out.columns = pd.MultiIndex.from_product([[label], out.columns])
        return out

    table = _rows(first_q, "quantified").join(_rows(first_c, "censored_only"),
                                              how="outer").fillna(0).astype(int)
    table.index = table.index.astype(int)

    recent = table.tail(RECENT_YEARS)
    totals = {
        "molecules_first_quantified": int(len(first_q)),
        "molecules_censored_only": int(len(first_c)),
        "library_size": len(library),
        "years_spanned": f"{table.index.min()}-{table.index.max()}",
        "recent_years": RECENT_YEARS,
        "recent_quantified_per_year": round(
            float(recent[("quantified", "n")].mean()), 1),
        "recent_quantified_in_library_per_year": round(
            float(recent[("quantified", "in_library")].mean()), 1),
        "recent_censored_in_library_per_year": round(
            float(recent[("censored_only", "in_library")].mean()), 1),
    }

    # Internal consistency: every molecule is counted once, in exactly one arm, and
    # the rows that carry no publication year are reported rather than silently
    # dropped by the groupby — a count that quietly loses molecules is the failure
    # this whole audit exists to catch elsewhere.
    overlap = set(first_q.index) & set(first_c.index)
    unknown_q = int(first_q.isna().sum())
    unknown_c = int(first_c.isna().sum())
    totals["molecules_without_year"] = f"{unknown_q} quantified / {unknown_c} censored"
    totals["arms_disjoint"] = not overlap
    totals["table_sums_match"] = (
        int(table[("quantified", "n")].sum()) + unknown_q == len(first_q)
        and int(table[("censored_only", "n")].sum()) + unknown_c == len(first_c))
    return table, totals


def prior_presence(panel: PanelSpec, since: int, sample: int) -> dict:
    """Of molecules first measured on the panel since `since`, how many pre-existed?

    The offline table's `in_library` column cannot answer ROADMAP question 6, and the
    reason is structural rather than a bug: the wide library drops anything in the
    binder gate's training classes by SMILES, so a molecule carrying a quantified
    panel measurement in chembl_37 was excluded from the library *at build time*. The
    column therefore measures leakage residue, not arrival rate.

    `prior_other` has the mirror-image problem: the store holds 7 targets, so "some
    other target" means PI3K and nothing else.

    What pre-registration actually needs is the fraction of newly-measured molecules
    that already existed in ChEMBL as bioactive on *any* target before that
    measurement — those are the ones a library built from assayed molecules could
    have contained. That is one query per molecule against the live API, so it is
    sampled, seeded and reported with its n.

    Needs network. Returns counts only; the molecules are not cached, because this
    estimates a rate and is not an input to any model.
    """
    from src.data.chembl_client import _get                      # noqa: PLC0415

    act = _evidence(panel, "activity")
    ids = set(panel.chembl_ids.values())
    rows = act[act["target_chembl_id"].isin(ids) & act["pchembl_value"].notna()]
    first = rows.groupby("inchikey")["document_year"].min()
    recent = first[first >= since].dropna()

    # The export's `mol_chembl_id` column is entirely null (measured), so the join
    # back to ChEMBL goes through the InChIKey the store is actually keyed on. That
    # costs one extra request per molecule and is why this is sampled.
    drawn = (pd.Series(sorted(recent.index), name="inchikey")
             .sample(n=min(sample, len(recent)), random_state=0))

    earlier, same_or_later, no_answer = 0, 0, 0
    for key in drawn:
        try:
            found = _get("molecule.json", {
                "molecule_structures__standard_inchi_key": key,
                "only": "molecule_chembl_id",
                "limit": 1})
            hits = found.get("molecules", [])
            if not hits:
                no_answer += 1
                continue
            payload = _get("activity.json", {
                "molecule_chembl_id": hits[0]["molecule_chembl_id"],
                "pchembl_value__isnull": "false",
                "only": "target_chembl_id",
                "limit": 1000})
        except Exception:                                        # noqa: BLE001
            no_answer += 1
            continue
        others = {a.get("target_chembl_id") for a in payload.get("activities", [])}
        others.discard(None)
        # "Pre-existed" is judged on target identity, not year: a molecule with a
        # quantified measurement on a target outside the panel is one a library built
        # from assayed molecules could have held, whenever that paper appeared. Year
        # ordering would need per-activity dates for every record and does not change
        # whether the molecule was reachable.
        if others - ids:
            earlier += 1
        else:
            same_or_later += 1

    answered = earlier + same_or_later
    return {
        "since_year": since,
        "population_first_measured_since": int(len(recent)),
        "sampled": int(len(drawn)),
        "answered": answered,
        "no_answer": no_answer,
        "had_other_target_activity": earlier,
        "panel_only": same_or_later,
        "fraction_pre_existing": (round(earlier / answered, 3) if answered else None),
    }


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    want_sample = "--sample" in sys.argv
    names = args or list(PANELS)
    for name in names:
        panel = get_panel(name)
        table, totals = audit(panel)
        print(f"\n{'=' * 72}\nPanel {panel.name} — {panel.label}"
              f"\n{'=' * 72}")
        print("\nFirst panel measurement by publication year "
              "(in_library = already in the committed wide library;\n"
              " prior_other = already measured on a non-panel store target "
              "before that year)\n")
        print(table.to_string())
        print("\nsummary")
        for key, value in totals.items():
            print(f"  {key:42} {value}")
        print("\n  document_year is a publication-year proxy, not a ChEMBL release. "
              "It bounds the rate,\n  not the release a measurement lands in.")
        print("  in_library is near-zero by construction, not by measurement: the "
              "library drops the\n  panel's gate-training molecules by SMILES at "
              "build time. Run --sample for the\n  quantity pre-registration "
              "actually turns on.")
        if want_sample:
            print("\nprior presence of newly-measured molecules (live ChEMBL, "
                  "seeded sample)")
            for key, value in prior_presence(panel, since=2021, sample=120).items():
                print(f"  {key:42} {value}")


if __name__ == "__main__":
    main()
