"""R4 candidate scores: the eight must point the same way, and the split must hold.

Design: `docs/superpowers/specs/2026-12-30-r4-ad-candidate-design.md`
(pre-registered in commit `8317780`, before any of this code existed).

The load-bearing test here is the split: R4 chooses AD thresholds, and a threshold
chosen on the population it is then scored on is the leakage G15 names. The
calibration fold is halved so that the half setting `q` is not the half the
thresholds and coverage are read on — the first draft of the design got that wrong
and would have returned "0 % rejection" for every candidate.
"""
from __future__ import annotations


from src import applicability_candidates as candidates
from src.models.scaffold_split import _scaffold


def test_split_calibration_is_disjoint_and_covers_the_fold():
    smiles = ["c1ccccc1C", "C1CCCCC1C", "c1ccncc1C", "CCOC(=O)C"] * 8
    q_half, dev_half = candidates.split_calibration(smiles)
    assert set(q_half) & set(dev_half) == set()
    assert len(q_half) + len(dev_half) == len(set(smiles))


def test_split_calibration_separates_scaffolds():
    """A scaffold must not appear on both sides, or q leaks into dev."""
    smiles = ["c1ccccc1C", "c1ccccc1CC", "C1CCCCC1C", "C1CCCCC1CC"]
    q_half, dev_half = candidates.split_calibration(smiles)
    def scaf(ss):
        return {_scaffold(s) for s in ss}
    assert scaf(q_half) & scaf(dev_half) == set()
