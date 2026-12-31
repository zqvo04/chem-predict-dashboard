"""Tests for the L3 verdict core: signed constants and the pure grading function.

The constants are copied from the signed design
(docs/superpowers/specs/2026-12-31-verdict-and-stop-condition.md) and STATE §18d / §20d.
A test here that disagrees with a constant means the constant is wrong, not the test.
"""
import math

import pytest

from src import verdict


def test_vocabulary_is_exactly_three():
    assert {verdict.COVERED, verdict.EVIDENCE_BESIDE, verdict.INSUFFICIENT} == {
        "covered", "evidence_beside", "insufficient"}


def test_isoform_table_matches_the_signed_design():
    assert verdict.BEATS_LOOKUP == {"JAK1": True, "JAK2": True, "JAK3": False}


def test_band_coverage_table_matches_state_18d():
    assert verdict.BAND_COVERAGE == {
        "JAK1": (0.662, 0.637, 0.675, 0.778),
        "JAK2": (0.524, 0.590, 0.738, 0.699),
        "JAK3": (0.629, 0.386, 0.524, 0.672)}


@pytest.mark.parametrize("nn_sim,expected", [
    (0.00, 0.629), (0.349, 0.629),          # [0.00,0.35)
    (0.35, 0.386), (0.449, 0.386),          # [0.35,0.45)  — boundary belongs upward
    (0.45, 0.524), (0.599, 0.524),          # [0.45,0.60)
    (0.60, 0.672), (1.00, 0.672),           # [0.60,1.01)
])
def test_band_boundaries_follow_sim_buckets(nn_sim, expected):
    assert verdict.band_coverage("JAK3", nn_sim) == expected


@pytest.mark.parametrize("nn_sim", [float("nan"), -0.1, 1.5])
def test_band_coverage_is_none_outside_the_buckets(nn_sim):
    assert verdict.band_coverage("JAK3", nn_sim) is None


def test_default_is_insufficient_without_evidence():
    assert verdict.grade("JAK1", 0.95, has_evidence=False,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_sealed_negative_refutation_is_insufficient_even_when_memorised():
    """Review Focus 4 — the fixed order puts insufficient first."""
    assert verdict.grade("JAK1", 1.0, has_evidence=True,
                         refuted_by_seal=True) == verdict.INSUFFICIENT


def test_nan_similarity_never_reaches_covered():
    """Review Focus 3."""
    assert verdict.grade("JAK1", float("nan"), has_evidence=True,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_unknown_isoform_never_reaches_covered():
    """Review Focus 5 — the constants are JAK-only by design."""
    assert verdict.grade("PI3Kalpha", 0.95, has_evidence=True,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_jak3_has_no_promotion_path():
    """No nn_sim lifts a cell above its isoform grade."""
    for nn_sim in (0.0, 0.2, 0.35, 0.5, 0.62, 0.9, 1.0):
        assert verdict.grade("JAK3", nn_sim, has_evidence=True,
                             refuted_by_seal=False) == verdict.EVIDENCE_BESIDE


@pytest.mark.parametrize("isoform,nn_sim,expected", [
    ("JAK1", 0.10, "covered"),           # 0.662 >= L
    ("JAK1", 0.40, "covered"),           # 0.637 >= L
    ("JAK2", 0.10, "evidence_beside"),   # 0.524 < L
    ("JAK2", 0.40, "evidence_beside"),   # 0.590 < L
    ("JAK2", 0.50, "covered"),           # 0.738 >= L
    ("JAK2", 0.80, "covered"),           # 0.699 >= L
])
def test_l_suppresses_exactly_the_designed_bands(isoform, nn_sim, expected):
    assert verdict.grade(isoform, nn_sim, has_evidence=True,
                         refuted_by_seal=False) == expected


def test_l_suppression_set_matches_the_design_table():
    """DoD: JAK1 none / JAK2 two / JAK3 two — on the (b) axis alone.

    This is the table in the signed design §결정 2. It is separate from the grade:
    JAK3 shows no interval in any band because it fails (a), and these two bands
    are the ones *L* suppresses. Asserting it here keeps the design's own table
    checkable without claiming JAK3 ever shows an interval.
    """
    suppressed = {iso: tuple(i for i, cov in enumerate(cells) if cov < verdict.L)
                  for iso, cells in verdict.BAND_COVERAGE.items()}
    assert suppressed == {"JAK1": (), "JAK2": (0, 1), "JAK3": (1, 2)}


def test_interval_is_shown_only_for_covered():
    assert verdict.shows_interval(verdict.COVERED)
    assert not verdict.shows_interval(verdict.EVIDENCE_BESIDE)
    assert not verdict.shows_interval(verdict.INSUFFICIENT)


def test_module_never_says_the_lookup_wins():
    from pathlib import Path
    text = Path(verdict.__file__).read_text(encoding="utf-8")
    assert "lookup_better" not in text
    for banned in ("1-NN이 모델을 이긴다", "beats the model", "lookup wins"):
        assert banned not in text
