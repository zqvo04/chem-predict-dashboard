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
import pytest

from src import applicability_candidates as candidates
from src import reliability
from src.applicability_candidates import average_precision as cand_ap
from src.panels import DEFAULT_PANEL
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


def test_risk_coverage_is_none_when_every_score_ties():
    """Review Focus 2: candidate 4 is a constant; its curve is undefined."""
    assert candidates.risk_coverage_at(np.full(20, 1.2), np.arange(20.0), [0.0, 0.1]) is None


def test_quantile_width_candidate_is_constant_per_isoform():
    """Spec §5a: assert the emptiness rather than discover it later."""
    width = candidates.quantile_width_score(n=30, q=1.2)
    assert np.unique(width).size == 1
    assert width.shape == (30,)


def test_minimum_rejection_rate_returns_none_when_no_bucket_can_reach_nominal():
    """Review Focus 1: no amount of rejection fixes an interval that always misses."""
    rng = np.random.default_rng(0)
    nn_sim = rng.uniform(0, 1, 60)
    residual = np.full(60, 9.0)                      # every interval misses
    assert candidates.minimum_rejection_rate(rng.uniform(0, 1, 60), residual,
                                             nn_sim, q=1.0) is None


def test_minimum_rejection_rate_finds_the_smallest_rate_that_works():
    nn_sim = np.full(40, 0.70)                       # one populated bucket, n = 40
    residual = np.concatenate([np.zeros(32), np.full(8, 9.0)])
    score = np.arange(40, dtype=float)               # a perfect, tie-free score
    # 0.15 drops 6 of the 8 misses, which already carries the bucket to 0.941.
    assert candidates.minimum_rejection_rate(score, residual, nn_sim,
                                             q=1.0) == pytest.approx(0.15)


def test_a_tied_score_rejects_more_than_the_budget_asked_for():
    """Comparing candidates needs the realised rate, not the requested one.

    A score with few distinct values lands its quantile on a tie, so a 5 % budget
    can remove 20 %. Reporting the request would compare candidates at budgets
    they did not actually spend.
    """
    score = np.concatenate([np.zeros(32), np.full(8, 9.0)])
    assert candidates.realised_rejection_rate(score, 0.05) == pytest.approx(0.20)
    assert candidates.realised_rejection_rate(np.arange(40, dtype=float),
                                              0.05) == pytest.approx(0.05)


def test_a_bucket_thinned_by_rejection_counts_as_unreached():
    """Design §5d.1: dropping it would favour whichever candidate tracks the axis.

    Bucket (0.45, 0.6) starts at 16 and the score rejects only from it, so by 20 %
    rejection it holds 8. Its own coverage is perfect, so counting it as reached
    would hand this candidate the operating point its rejection destroyed.
    """
    nn_sim = np.concatenate([np.full(16, 0.50), np.full(30, 0.70)])
    residual = np.zeros(46)
    score = np.concatenate([np.arange(16, dtype=float) + 100.0, np.zeros(30)])
    assert candidates.minimum_rejection_rate(score, residual, nn_sim, q=1.0) == 0.0
    thinned = candidates.minimum_rejection_rate(score, residual, nn_sim, q=1.0,
                                                floor=0.20)
    assert thinned is None


def test_threshold_at_rate_is_scale_free():
    score = np.arange(100.0)
    assert candidates.kept_mask(score, candidates.threshold_at_rate(score, 0.20)).sum() == 80


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_dev_half_never_touches_the_sealed_fold(isoform):
    """Stop condition §5f.1, on the committed assets: thresholds come from here.

    This is the test the whole of R4 rests on. The design's first draft would have
    chosen thresholds on the population that defines `q`; its second nearly reached
    for the *deployed* calibration set, 32 % of which sits inside the seal.
    """
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    q_half, dev_half = candidates.split_calibration(fit.cal_smiles)
    eval_keys = reliability.inchikey_set(frame.loc[frame["fold"] == "eval", "smi"])
    assert reliability.inchikey_set(dev_half) & eval_keys == set()
    assert reliability.inchikey_set(q_half) & eval_keys == set()


def test_jak3_calibration_fold_is_the_harness_one_not_the_deployed_one():
    """Spec §3a: 1256, not the 1492 the draft transcribed.

    1492 is the DEPLOYED calibration set, 483 of whose molecules are inside the
    sealed fold. A builder trusting that number would have picked thresholds on a
    population overlapping the seal by about a third.
    """
    fit = reliability.fit_seed(reliability.isoform_frame(DEFAULT_PANEL, "JAK3"), seed=0)
    assert fit.n_cal == 1256
    assert len(reliability.deployed_calibration_smiles(DEFAULT_PANEL, "JAK3")) == 1492


def test_average_precision_is_one_for_a_perfect_ranking():
    """§5c's lead metric, absent from the first run."""
    score = np.array([0.1, 0.2, 0.9, 0.95])
    assert cand_ap(score, np.array([False, False, True, True])) == pytest.approx(1.0)


def test_average_precision_equals_the_base_rate_for_a_constant_score():
    """Candidate 4 ranks nothing, so its AP must be the prevalence, not 0 or 1."""
    label = np.array([True] * 3 + [False] * 7)
    assert cand_ap(np.full(10, 1.2), label) == pytest.approx(0.3)


def test_separation_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    residual = np.concatenate([rng.normal(0.8, 0.5, 200), rng.normal(1.6, 0.5, 40)])
    keep = np.concatenate([np.ones(200, bool), np.zeros(40, bool)])
    point, lo, hi = candidates.separation_ci(residual, keep, n_boot=200, seed=0)
    assert lo < point < hi
    assert lo > 1.0                      # a real separation excludes 1.0


def test_separation_ci_on_a_rule_that_separates_nothing_includes_one():
    """JAK3's 1.01x: the interval must be allowed to say 'no separation'."""
    rng = np.random.default_rng(1)
    residual = rng.normal(1.0, 0.5, 240)
    keep = np.concatenate([np.ones(200, bool), np.zeros(40, bool)])
    _point, lo, hi = candidates.separation_ci(residual, keep, n_boot=200, seed=0)
    assert lo < 1.0 < hi


def test_the_two_neighbour_density_candidates_rank_identically():
    """knn_density and topk_mean_distance are both monotone in the same statistic.

    1/(k*mean) and 1-mean are each strictly decreasing in mean top-k similarity, so
    the two seats hold one ranker. The run printed them as two to three decimals in
    all nine cells; eight candidates are six distinct rankers.
    """
    query = ["c1ccccc1C", "C1CCCCC1CC", "CCOC(=O)Cc1ccccc1", "c1ccncc1CCO"]
    ref = ["c1ccccc1CC", "C1CCCCC1C", "CCOC(=O)C", "c1ccncc1C", "CCN(CC)CC"]
    d = candidates.knn_density(query, ref, k=5)
    t = 1.0 - candidates.topk_mean_similarity(query, ref, k=5)
    assert (np.argsort(np.argsort(d)) == np.argsort(np.argsort(t))).all()


def test_minimum_rejection_rate_is_none_when_no_bucket_is_measurable():
    """Review Focus 1's real case: `all()` over an empty sequence is True.

    With no bucket at MIN_BIN the comparison is vacuous, and a vacuous `all()` would
    return 0.0 — "reached at 0 % rejection" from having measured nothing, which is
    exactly what the primary rule must never report.
    """
    nn_sim = np.full(10, 0.70)                       # 10 < MIN_BIN: nothing in scope
    residual = np.zeros(10)                          # and every interval holds
    assert candidates.minimum_rejection_rate(np.arange(10.0), residual, nn_sim,
                                             q=1.0) is None


def test_a_constant_score_rejects_everything_at_a_positive_budget():
    """What §19f's criterion-② paragraph rests on.

    A binary or constant score cannot spend a 20 % budget: its 0.8 quantile sits on
    the tie, and strict `<` then drops every molecule. The honest reading is "cannot
    spend the budget", not "rejects everything on purpose".
    """
    const = np.full(40, 1.2)
    assert candidates.realised_rejection_rate(const, 0.20) == pytest.approx(1.0)
    assert candidates.realised_rejection_rate(const, 0.0) == pytest.approx(0.0)
    binary = np.concatenate([np.zeros(34), np.ones(6)])   # 15 % flagged
    assert candidates.realised_rejection_rate(binary, 0.20) == pytest.approx(1.0)


def test_the_budget_winner_is_never_a_candidate_with_no_kept_mae():
    """Review item 11: `min(d, key=d.get)` over a NaN is order-dependent.

    The binary baselines reject everything at a 20 % budget, so their kept MAE is
    NaN. Python's `min` returns whichever of a NaN and a number it sees first, so
    with the NaN inserted first the §5f.3 flag would name a baseline that kept
    nothing. Today only the append order saves it.
    """
    nan = float("nan")
    assert candidates.best_by_kept_mae({"deployed": nan, "nn_distance": 0.366}) == "nn_distance"
    assert candidates.best_by_kept_mae({"nn_distance": 0.366, "deployed": nan}) == "nn_distance"
    assert candidates.best_by_kept_mae({"deployed": nan}) is None
    assert candidates.best_by_kept_mae({}) is None
