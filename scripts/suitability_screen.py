#!/usr/bin/env python3
"""Stage 0.5: what is countable about a panel before any biology is argued.

Five counts, all offline. **One of them is a gate; the other four are numbers.**

  cross-measured     THE GATE. Molecules measured on every member. Below
                     MIN_CROSS_MEASURED (src/campaign.py) a split-conformal gap
                     interval cannot be formed at all — there is no calibration set
                     to take a quantile of. That is arithmetic, not a preference,
                     which is why it is the only threshold here.

  members            paralogs in the panel
  censored in lib    measured non-binders inside the wide library — the negative arm
                     of the falsification audit. STATE.md section 6d measured 491 for
                     JAK and 39 for PI3K, so this does not transfer between panels
  library leakage    library molecules that are this panel's own actives; a leak turns
                     prediction into recall
  scaffolds          Murcko diversity of the cross-measured set

The four counts used to carry thresholds of their own (100 censored molecules, zero
leakage, three members) and the script printed "NOT suitable" when one was missed.
None of those numbers was derived from anything: they were the JAK values rounded
down. A number with no derivation behind it is a reader's judgement to make, so the
counts are now printed beside JAK's own values and the verdict is gone.

A count over the evidence store is reported as "not measured" when none of the
panel's targets is in that store — it is otherwise indistinguishable from a real
zero, and a panel nobody has ingested would have read as a clean one.

The leakage join is computed from the committed parquets rather than through
`panels.library_molecule_overlap`, which answers the same question but needs the
duckdb store restored — that is a dev-only dependency, and a screen that silently
returns "not checked" in CI is worse than no screen.

Deliberately blind to safety evidence, so there is no circularity with Stage 0: the
screen says whether a panel is *computable*, the Program card says whether it is
*worth computing*.

    python scripts/suitability_screen.py [panel]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.campaign import MIN_CROSS_MEASURED                         # noqa: E402
from src.data import panel_data                                     # noqa: E402
from src.panels import (JAK, PANELS, PanelSpec,                     # noqa: E402
                        disjointness_report, get_panel)

RDLogger.DisableLog("rdApp.*")

ACTIVE_PCHEMBL = 6.0


def _library_leakage(panel: PanelSpec) -> int:
    """Library molecules carrying an uncensored panel measurement at pchembl >= 6.

    The molecule-level version of the check. `disjointness_report` compares target
    identifiers, which is necessary and not sufficient: a library drawn from other
    targets can still contain molecules separately assayed on this panel.
    """
    root = panel.root / "assets" / "evidence"
    act = pd.read_parquet(root / "activity.parquet")
    member = pd.read_parquet(root / "library_member.parquet")
    hits = act[act["target_chembl_id"].isin(panel.chembl_ids.values())
               & (act["pchembl_value"] >= ACTIVE_PCHEMBL)
               & (act["standard_relation"].isna() | (act["standard_relation"] == "="))]
    return int(member["inchikey"].isin(set(hits["inchikey"])).sum())


def evidence_counts(panel: PanelSpec) -> dict:
    """The two counts that come from the evidence store, or None where it is silent.

    A panel whose targets were never ingested produces zero censored molecules and
    zero leaks for the same reason a clean panel does — nothing was found. The two
    are different facts, so an un-ingested panel reports None rather than 0.
    """
    root = panel.root / "assets" / "evidence"
    measured = set(pd.read_parquet(root / "activity.parquet",
                                   columns=["target_chembl_id"])["target_chembl_id"])
    covered = sorted(set(panel.chembl_ids.values()) & measured)
    if not covered:
        return {"targets_with_evidence": 0, "censored_in_library": None,
                "library_leakage": None}
    return {
        "targets_with_evidence": len(covered),
        "censored_in_library":
            int(panel_data.censored_library_molecules(panel)["inchikey"].nunique()),
        "library_leakage": _library_leakage(panel),
    }


def screen(panel: PanelSpec) -> dict:
    cross = panel_data.build_cross_measured(panel)
    scaffolds = set()
    for smi in cross["smi"]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
    conflicts = disjointness_report(panel)
    return {
        "n_members": len(panel.isoforms),
        "n_targets": len(panel.chembl_ids),
        "n_cross_measured": len(cross),
        **evidence_counts(panel),
        "target_conflicts": (conflicts["gate_negative_conflicts"]
                             + conflicts["library_conflicts"]),
        "n_scaffolds": len(scaffolds),
    }


def calibration_blocked(result: dict) -> bool:
    """The one hard gate: can a conformal gap interval exist for this panel at all?

    Everything else this script counts is a judgement about whether a panel is worth
    the effort. This one is not: below MIN_CROSS_MEASURED there is no calibration
    set, so there is no interval to quote, whatever anyone decides.
    """
    return result["n_cross_measured"] < MIN_CROSS_MEASURED


def _cell(value) -> str:
    return "not measured" if value is None else str(value)


def report(panel: PanelSpec, result: dict, reference: dict | None) -> None:
    """Print the gate's verdict and then the counts, with JAK's values beside them."""
    print(f"\n{'=' * 72}\nPanel {panel.name} — {panel.label}\n{'=' * 72}")

    blocked = calibration_blocked(result)
    print(f"  GATE  cross-measured {result['n_cross_measured']} "
          f"(needs >= {MIN_CROSS_MEASURED}): "
          + ("BLOCKED — no calibration set, so no conformal gap interval exists "
             "for this panel" if blocked else
             "clear — a gap interval can be calibrated"))

    ref = reference or {}
    print(f"\n  {'count':44} {'this panel':>12}  {'JAK (reference)':>16}")
    rows = [
        ("members in the panel", "n_members"),
        ("cross-measured molecules", "n_cross_measured"),
        ("censored non-binders in the library", "censored_in_library"),
        ("library molecules that are panel actives", "library_leakage"),
        ("Murcko scaffolds in the cross-measured set", "n_scaffolds"),
        ("panel targets found in the evidence store", "targets_with_evidence"),
    ]
    for label, key in rows:
        print(f"  {label:44} {_cell(result[key]):>12}  "
              f"{(_cell(ref[key]) if ref else '—'):>16}")
    print(f"  {'panel members in gate/library targets':44} "
          f"{str(result['target_conflicts'] or 'none'):>12}  "
          f"{(str(ref['target_conflicts'] or 'none') if ref else '—'):>16}")

    if result["targets_with_evidence"] < result["n_targets"]:
        print(f"\n  {result['n_targets'] - result['targets_with_evidence']} of this "
              f"panel's {result['n_targets']} targets are not in the evidence store; "
              "the counts above see only the rest.")
    print("\n  No verdict is computed from the counts: only the gate above is derived.")


def main() -> None:
    names = [sys.argv[1]] if len(sys.argv) > 1 else list(PANELS)
    reference = screen(JAK)
    for name in names:
        panel = get_panel(name)
        report(panel, screen(panel) if panel is not JAK else reference,
               None if panel is JAK else reference)


if __name__ == "__main__":
    main()
