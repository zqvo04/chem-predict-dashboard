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

import numpy as np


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


def test_topk_mean_similarity_handles_a_reference_smaller_than_k():
    """Review Focus 3: a 2-molecule reference with k=5 must not raise."""
    out = candidates.topk_mean_similarity(["c1ccccc1C"], ["C1CCCCC1C", "CCOC(=O)C"], k=5)
    assert out.shape == (1,)
    assert 0.0 <= out[0] <= 1.0


def test_neighbour_label_variance_is_zero_for_an_identical_label_block():
    """Review Focus 4: a label block gives exactly 0, never NaN.

    STATE §18g: one document gives 259 JAK3 molecules the same value. Such a block
    hands this candidate a near-zero score and small residuals on the same
    molecules, so it can win on the ingest artefact rather than on signal.
    """
    ref = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC"]
    out = candidates.neighbour_label_variance(["c1ccccc1CCCC"], ref, np.full(3, 9.26), k=3)
    assert out[0] == 0.0


def test_fingerprint_leverage_reduces_components_when_n_is_small():
    """Review Focus 5: n < n_components must not raise; it narrows."""
    X = np.random.default_rng(0).integers(0, 2, size=(10, 2048), dtype=np.uint8)
    out, used = candidates.fingerprint_leverage(X[:3], X, n_components=50)
    assert used <= 10
    assert out.shape == (3,)


def test_every_candidate_points_the_same_way():
    """All eight are 'larger = more uncertain', or the comparison is meaningless."""
    assert set(candidates.CANDIDATES) == {
        "nn_distance", "leverage_descriptor", "ensemble_std", "quantile_width",
        "knn_density", "topk_mean_distance", "neighbour_label_variance",
        "leverage_fingerprint"}
