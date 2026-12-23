#!/usr/bin/env python3
"""Phase 0B: which target families could this funnel's selectivity claim be tested on?

ROADMAP section 12, open question 7 — "적합성 스크린의 후보 패밀리 범위: JAK·PI3K 외
CDK·PDE·HDAC 등 — 스크린을 돌려 정한다". `scripts/suitability_screen.py` answers this for
a panel that is already registered in `src/panels.py`; registering a panel costs assets
(STATE.md section 6a) and network minutes (6b), so the screen cannot be the thing that
decides whether a family is worth registering. This script is the cheaper pass that
runs first: it fetches activities and counts, and registers nothing.

**Which columns this reports, and which it refuses to.**

The registered screen reports five counts, two of which are joins against the wide
library (`censored_in_library`, `library_leakage`). Those two are **not comparable
across families** and are therefore left out here: the library was built from 20
targets with the JAK gate's training molecules dropped by SMILES, so it is JAK-shaped
by construction (STATE.md section 6c measured pi3k gate positives inside it at 16.8x
the JAK rate). A catalogue column that means a different thing in every row is worse
than a missing column.

What replaces them is panel-intrinsic: `censored_only`, the molecules whose only
measurement anywhere in the panel is a right-censored non-binding. That is the
population the falsification audit's negative arm is drawn *from*, before any library
is chosen, so it ranks families on the same scale.

**Molecule identity is `molecule_chembl_id`, not a standardised parent SMILES.** The
committed `cross_measured.parquet` joins on canonical SMILES, and ChEMBL issues
separate ids to a salt and its parent, so this count can run *below* the committed one
for the same panel. jak and pi3k are included as controls precisely so that gap is
visible rather than assumed: the controls also pull from whatever release is live now,
while the committed sets are chembl_37.

Network on first run, cached to `data/cache/` afterwards (gitignored).

    python scripts/panel_catalogue.py [family ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.campaign import MIN_CROSS_MEASURED                       # noqa: E402
from src.data.chembl_client import (DEFAULT_ACTIVITY_TYPES, _get,  # noqa: E402
                                    fetch_activities_evidence,
                                    search_targets)
from src.data.panel_data import CENSORED_RELATIONS                # noqa: E402

RDLogger.DisableLog("rdApp.*")

# My call, not the user's: seven families, two of them controls. The five candidates
# are families where isoform/paralog selectivity is a stated problem in the
# literature and where ChEMBL has a plausible depth of records — the two conditions
# ROADMAP section 6 requires before a target is even eligible ("선례 추종"). Whether
# they clear the funnel's own bar is what this script measures; nothing here asserts
# that they do.
CANDIDATES: dict[str, list[str]] = {
    "jak": ["JAK1", "JAK2", "JAK3"],                      # control: expect ~3624
    "pi3k": ["PIK3CD", "PIK3CA", "PIK3CB", "PIK3CG"],     # control: expect ~1500
    "aurora": ["AURKA", "AURKB", "AURKC"],
    "cdk": ["CDK1", "CDK2", "CDK4", "CDK6", "CDK9"],
    "p38": ["MAPK14", "MAPK11", "MAPK12", "MAPK13"],
    "hdac": ["HDAC1", "HDAC2", "HDAC3", "HDAC6", "HDAC8"],
    "pde": ["PDE4B", "PDE4D", "PDE5A", "PDE3A"],
}
CONTROLS = {"jak": 3624, "pi3k": 1500}
MIN_CENSORED = 100          # the screen's own threshold for the negative arm


def _activity_count(chembl_id: str) -> int:
    """How many typed activities ChEMBL holds for a target. One cheap request."""
    page = _get("activity", {"target_chembl_id": chembl_id,
                             "standard_type__in": ",".join(DEFAULT_ACTIVITY_TYPES),
                             "only": "activity_id", "limit": 1})
    return int(page.get("page_meta", {}).get("total_count") or 0)


def resolve(symbols: list[str], candidates: int = 4) -> dict[str, str]:
    """Gene symbol -> the ChEMBL SINGLE PROTEIN id that actually carries the data.

    `resolve_target` takes the top of a relevance re-ranking, and that is not enough
    here: searching AURKA returns a SINGLE PROTEIN entry (CHEMBL5910) holding **3**
    activities, while the family's real Aurora-A record holds thousands. A relevance
    score cannot tell those apart, and a panel built on the empty one reports
    "cross-measured 1" as though it were biology.

    So resolution is decided by record count among the top SINGLE PROTEIN candidates,
    and every candidate is printed with its count — the resolution becomes an
    auditable line in the output rather than a hidden choice.
    """
    out: dict[str, str] = {}
    for symbol in symbols:
        try:
            found = [t for t in search_targets(symbol)
                     if t.target_type == "SINGLE PROTEIN"][:candidates]
        except Exception as exc:                                  # noqa: BLE001
            print(f"    ! {symbol}: search failed ({exc})")
            continue
        if not found:
            print(f"    ! {symbol}: no SINGLE PROTEIN entry")
            continue
        scored = [(t, _activity_count(t.chembl_id)) for t in found]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best, n = scored[0]
        shown = ", ".join(f"{t.chembl_id}:{c}" for t, c in scored)
        print(f"    {symbol:8} -> {best.chembl_id} ({n} activities)   [{shown}]")
        out[symbol] = best.chembl_id
    return out


def _activities(ids: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Fetch every member, reporting which ones failed rather than dropping them.

    A single read timeout used to abort the whole catalogue and lose the families
    already fetched. Worse than the lost time: a member that silently returned
    nothing would make the intersection read 0 and look like a finding, which is the
    same failure mode as the AURKA resolution bug. So a failed member is *named* and
    its family is reported as incomplete, never counted.

    Completed members stay in `data/cache/`, so a re-run resumes without re-fetching.
    """
    frames, failed = [], []
    for symbol, chembl_id in ids.items():
        try:
            df = fetch_activities_evidence(chembl_id)
        except Exception as exc:                                  # noqa: BLE001
            print(f"    ! {symbol} ({chembl_id}) fetch failed: "
                  f"{type(exc).__name__} — family reported incomplete")
            failed.append(symbol)
            continue
        if df.empty:
            continue
        df = df.assign(member=symbol)
        frames.append(df)
    joined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return joined, failed


def counts(acts: pd.DataFrame, ids: dict[str, str]) -> dict:
    if acts.empty:
        return {"n_members": len(ids), "cross_measured": 0, "best_pair": 0,
                "thinnest_member": 0, "censored_only": 0, "scaffolds": 0,
                "n_activities": 0}

    quantified = acts[acts["pchembl_value"].notna()]
    per_member = (quantified.groupby(["molecule_chembl_id", "member"])
                            .size().unstack(fill_value=0))
    present = [m for m in ids if m in per_member.columns]
    complete = per_member.index[(per_member[list(ids)] > 0).all(axis=1)] \
        if set(ids).issubset(per_member.columns) else pd.Index([])

    # A three-way intersection collapses when one member is barely assayed, and the
    # repo already has a pairwise fallback for exactly that (Gate 0). Reporting the
    # thinnest member and the best pair separates "this family has no data" from
    # "one paralog has no data" — different verdicts, different next step.
    thinnest = min((int((per_member[m] > 0).sum()) for m in present), default=0)
    best_pair = 0
    for i, left in enumerate(present):
        for right in present[i + 1:]:
            both = int(((per_member[left] > 0) & (per_member[right] > 0)).sum())
            best_pair = max(best_pair, both)

    censored = acts[acts["pchembl_value"].isna()
                    & acts["standard_relation"].isin(CENSORED_RELATIONS)]
    censored_only = set(censored["molecule_chembl_id"]) - set(
        quantified["molecule_chembl_id"])

    smiles = (quantified[quantified["molecule_chembl_id"].isin(set(complete))]
              .drop_duplicates("molecule_chembl_id")["canonical_smiles"])
    scaffolds = set()
    for smi in smiles.dropna():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))

    return {"n_members": len(ids), "cross_measured": len(complete),
            "best_pair": best_pair, "thinnest_member": thinnest,
            "censored_only": len(censored_only), "scaffolds": len(scaffolds),
            "n_activities": len(acts)}


def verdict(row: dict) -> list[str]:
    out = []
    if row["n_members"] < 3:
        out.append("fewer than 3 members")
    if row["cross_measured"] < MIN_CROSS_MEASURED:
        note = (f" (best pair {row['best_pair']} — pairwise fallback may hold)"
                if row["best_pair"] >= MIN_CROSS_MEASURED else "")
        out.append(f"cross-measured {row['cross_measured']} "
                   f"< {MIN_CROSS_MEASURED}{note}")
    if row["censored_only"] < MIN_CENSORED:
        out.append(f"censored population {row['censored_only']} < {MIN_CENSORED}")
    return out


def main() -> None:
    wanted = sys.argv[1:] or list(CANDIDATES)
    rows = []
    for family in wanted:
        if family not in CANDIDATES:
            print(f"unknown family {family!r}; known: {', '.join(CANDIDATES)}")
            continue
        print(f"\n[{family}] resolving {', '.join(CANDIDATES[family])}")
        ids = resolve(CANDIDATES[family])
        acts, failed = _activities(ids)
        row = {"family": family, **counts(acts, ids)}
        if failed:
            # Counts computed without a member are not a measurement of this family.
            row["suitable"] = False
            row["why_not"] = f"incomplete fetch: {', '.join(failed)} — re-run"
            rows.append(row)
            print(f"    {row}")
            continue
        problems = verdict(row)
        row["suitable"] = not problems
        row["why_not"] = "; ".join(problems)
        if family in CONTROLS:
            row["committed"] = CONTROLS[family]
        rows.append(row)
        print(f"    {row}")

    table = pd.DataFrame(rows).set_index("family")
    out = Path("data/catalogue")
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "panel_catalogue.parquet")

    print(f"\n{'=' * 78}\nPanel catalogue\n{'=' * 78}")
    print(table.to_string())
    print(f"\nwrote {out / 'panel_catalogue.parquet'}")
    print("\n  Identity is molecule_chembl_id, so a salt and its parent count twice; "
          "the committed\n  cross_measured joins on canonical SMILES and came from "
          "chembl_37. Control rows carry\n  both numbers so that difference is read, "
          "not assumed.")
    print("  Library-dependent columns are deliberately absent — see this script's "
          "docstring.")


if __name__ == "__main__":
    main()
