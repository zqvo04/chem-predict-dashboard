"""R4: the applicability-domain candidates, measured — never the deployed rule itself.

Design: `docs/superpowers/specs/2026-12-30-r4-ad-candidate-design.md`
(pre-registered in commit `8317780`, before this module existed).

`src/applicability.py` holds the rule this repository ships, and nothing here
touches it (G0). Nor does anything here read the committed AD references in
`assets/jak/*.npz`: they are built from the **whole** isoform dataset, so every
sealed-fold molecule is its own nearest neighbour and in-domain by construction
(design §6a). That may be the right answer in production for "have we seen this
molecule"; it cannot measure how well the domain check performs.

Two rules shape this module:

* **A threshold is never chosen on the population it is scored on** (G15). The
  calibration fold is halved by scaffold: one half sets the conformal `q`, the
  other sets thresholds and is where coverage is read. The design's first draft
  used the whole calibration fold for both, which pins coverage near 0.90 by
  construction and would have returned "0 % rejection" for every candidate.
* **Every score points the same way** — larger means more uncertain — or a
  comparison at a matched rejection rate compares nothing.
"""
from __future__ import annotations


from .models.scaffold_split import scaffold_split

CAL_SPLIT_FRAC = 0.5      # design §3a: half sets q, half sets thresholds


def split_calibration(cal_smiles: list[str],
                      seed: int = 0) -> tuple[list[str], list[str]]:
    """Halve the calibration fold by scaffold: `(q_half, dev_half)`.

    By scaffold rather than at random because an analogue of a `q`-half molecule
    sitting in the dev half would make the threshold fit the width it is measured
    against. Duplicate SMILES are collapsed first, order preserved, so a molecule
    cannot land on both sides.
    """
    unique = list(dict.fromkeys(cal_smiles))
    q_idx, dev_idx = scaffold_split(unique, test_frac=CAL_SPLIT_FRAC, seed=seed)
    return [unique[i] for i in q_idx], [unique[i] for i in dev_idx]
