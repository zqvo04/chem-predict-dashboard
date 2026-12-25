"""Design §5c's subtraction, computed offline from committed assets alone.

The seal under `assets/kinase_audit/` is all 68 rows per target, undeducted
(§17c/§17d): what a model may be scored on is what survives removing the populations
that model has seen. The manifest records the *rule*, never a deducted count, because
nine of the thirteen targets have no model yet.

**Subtraction is not scoring.** Counting which audit cells survive needs no
predictions, no model and no network — only the two sides' keys — so the count this
module prints is reproducible from the committed seal and the committed gate assets,
which is the condition CLAUDE.md §5 puts on quoting a figure at all. What it is *not*
is a verdict: §5d's judgement rule stays pre-registered in the design document, and
the surviving positive arm being five measured cells is design §8's limitation 2, not
a result.

The gate is one model trained on the union of the three isoform sets, so for it the
subtracted populations are `train_JAK1 ∪ train_JAK2 ∪ train_JAK3` plus the gate's
positives and presumed negatives (manifest `subtraction_rule`, verbatim). Matching is
on the **InChIKey skeleton, its first 14 characters**: the deployed fingerprint (ECFP4,
chirality off) cannot tell enantiomers apart, so a trained molecule's mirror image is
trained. Both the raw and the standardised key of each population are subtracted — a
molecule the overlap engine can key either way is a molecule the gate saw.

Nothing is written. Reading the seal is what it is for.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kinase_audit_seal import REPORT_DIR                   # noqa: E402
from src.data import overlap                                       # noqa: E402
from src.panels import get_panel                                   # noqa: E402

ISOFORMS = ("JAK1", "JAK2", "JAK3")
# The gate's own populations, as the manifest's subtraction rule names them.
GATE_POPULATIONS = (
    "train_JAK1", "train_JAK2", "train_JAK3",
    "gate_positives", "gate_presumed_negatives",
)


def subtracted_skeletons(panel_name: str = "jak") -> set[str]:
    """The 14-character skeletons of everything the gate has seen."""
    panel = get_panel(panel_name)
    keys: set[str] = set()
    for name in GATE_POPULATIONS:
        ks = overlap.population_keys(name, panel)
        keys |= {k[:14] for k in ks.raw} | {k[:14] for k in ks.standardised}
    return keys


def surviving_cells(panel_name: str = "jak") -> pd.DataFrame:
    """The JAK audit cells left after design §5c's subtraction, one row per cell."""
    seal = pd.concat(
        [pd.read_parquet(REPORT_DIR / f"{isoform}.parquet") for isoform in ISOFORMS],
        ignore_index=True,
    )
    seen = subtracted_skeletons(panel_name)
    return seal[~seal["inchikey"].str[:14].isin(seen)]


def main() -> None:
    cells = surviving_cells()
    censored = int(cells.is_censored.sum())
    print(f"after design §5c's subtraction (gate, JAK1-3): "
          f"{cells.inchikey.nunique()} molecules · {len(cells)} cells · "
          f"{censored} censored · {len(cells) - censored} measured")
    print("Design §8 limitation 2, not a result: the positive arm of a future JAK "
          "scoring run is that measured count. §5d's judgement rule stays "
          "pre-registered in the design document.")


if __name__ == "__main__":
    sys.exit(main())
