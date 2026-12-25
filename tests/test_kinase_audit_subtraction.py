"""Design §5c's subtraction, pinned offline against the committed assets.

The counts were measured in a pre-flight on 2026-12-25 and could not be quoted while
no committed code reproduced them (§17g said so, and said it for the wrong reason:
subtraction performs no scoring, so no scoring script was ever needed). This is that
committed code's test — the seal under `assets/kinase_audit/` and the gate's own
committed populations, with no network (the autouse guard in `tests/conftest.py` fails
any test that reaches `requests.get`) and no model.

One test, not three: the work is keying ~27,000 SMILES through RDKit — the same work
`src/data/overlap.py` does for every overlap figure this repository publishes — and it
is not worth paying twice.
"""
from __future__ import annotations

from scripts import kinase_audit_subtraction as sub


def test_the_surviving_jak_cells_are_the_design_5c_counts():
    """24 molecules · 72 cells · 67 censored · 5 measured.

    The five measured cells are the positive arm a future JAK scoring run would have
    (design §8's limitation 2). Pinned here rather than in the manifest, which records
    the rule and never a deducted count — nine of the thirteen targets have no model.
    """
    cells = sub.surviving_cells()
    censored = int(cells.is_censored.sum())
    assert cells.inchikey.nunique() == 24
    assert len(cells) == 72
    assert censored == 67
    assert len(cells) - censored == 5
