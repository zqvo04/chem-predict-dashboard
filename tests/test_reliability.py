"""R1 harness: the split must be disjoint, and the metrics must say "undefined" out loud.

The disjointness test is the one that matters. Everything the harness reports is a
claim about a population the model has not seen, and the only thing standing between
that claim and `scripts/conformal_split_audit.py`'s finding — 1 358 of the sealed
fold's molecules set the committed half-widths — is that the harness calibrates inside
the train fold. So that property is tested against the committed assets rather than a
fixture.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import conformal, reliability
from src.panels import DEFAULT_PANEL


# --- the pre-registered constants are imported, not re-chosen --------------- #
def test_constants_come_from_the_existing_modules():
    """A bin edge re-chosen here would be a new degree of freedom (design §4)."""
    assert reliability.MIN_BIN == 15
    assert reliability.CAL_FRAC == 0.25
    assert conformal.SIM_BUCKETS == ((0.0, 0.35), (0.35, 0.45), (0.45, 0.60), (0.60, 1.01))
    assert reliability.TAU == 1.0


# --- identity is the InChIKey, never the SMILES ----------------------------- #
def test_inchikey_set_collapses_two_spellings_of_one_molecule():
    keys = reliability.inchikey_set(["c1ccccc1", "C1=CC=CC=C1"])
    assert len(keys) == 1


def test_inchikey_set_skips_unparseable_smiles():
    assert reliability.inchikey_set(["not_a_molecule", "CCO"]) == reliability.inchikey_set(["CCO"])


# --- coverage ---------------------------------------------------------------- #
def test_binned_coverage_reports_thin_bins_as_nan_with_their_n():
    """A dropped bin reads as a bin that passed, so a thin one keeps its count."""
    residual = np.array([0.1, 0.1, 5.0])
    nn_sim = np.array([0.10, 0.20, 0.70])        # two in the first bin, one in the last
    out = reliability.binned_coverage(residual, nn_sim, q=1.0)
    cov_low, n_low = out[(0.0, 0.35)]
    assert n_low == 2 and np.isnan(cov_low)      # 2 < MIN_BIN
    assert out[(0.60, 1.01)][1] == 1


def test_binned_coverage_counts_the_covered_fraction():
    residual = np.concatenate([np.zeros(14), np.array([5.0])])
    nn_sim = np.full(15, 0.1)
    cov, n = reliability.binned_coverage(residual, nn_sim, q=1.0)[(0.0, 0.35)]
    assert n == 15
    assert cov == pytest.approx(14 / 15)


def test_binned_coverage_accepts_a_per_molecule_width():
    residual = np.full(15, 0.5)
    width = np.concatenate([np.full(14, 1.0), np.array([0.1])])
    cov, _ = reliability.binned_coverage(residual, np.full(15, 0.1), q=width)[(0.0, 0.35)]
    assert cov == pytest.approx(14 / 15)


def test_scaffold_coverage_filters_small_clusters_and_sorts_worst_first():
    smiles = ["c1ccccc1C" * 1] * 3 + ["C1CCCCC1C"] * 3
    residual = np.array([0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
    rows = reliability.scaffold_coverage(smiles, residual, q=1.0, min_size=3)
    assert len(rows) == 2
    assert rows[0][1] == 0.0 and rows[-1][1] == 1.0
    assert reliability.scaffold_coverage(smiles, residual, q=1.0, min_size=4) == []


# --- error ranking ------------------------------------------------------------ #
def test_auroc_is_one_when_the_score_ranks_every_large_error_first():
    score = np.array([0.1, 0.2, 0.8, 0.9])
    flag = np.array([False, False, True, True])
    assert reliability.auroc(score, flag) == pytest.approx(1.0)
    assert reliability.auroc(-score, flag) == pytest.approx(0.0)


def test_auroc_is_nan_when_a_class_is_empty():
    """Undefined, not 0.5: a number that looks like chance hides a missing class."""
    assert np.isnan(reliability.auroc(np.array([0.1, 0.2]), np.array([False, False])))


def test_risk_coverage_shrinks_the_kept_set_and_follows_a_perfect_score():
    residual = np.array([0.0, 0.0, 0.0, 9.0])
    score = residual.copy()                       # a perfect uncertainty score
    curve = reliability.risk_coverage(score, residual, steps=4)
    assert [n for _, _, n in curve] == [4, 3, 2, 1]
    assert curve[0][1] > curve[1][1]              # rejecting the worst lowers MAE
    assert curve[-1][1] == pytest.approx(0.0)


def test_risk_coverage_is_flat_for_a_score_that_knows_nothing():
    residual = np.array([1.0, 1.0, 1.0, 1.0])
    curve = reliability.risk_coverage(np.arange(4.0), residual, steps=4)
    assert {round(mae, 9) for _, mae, _ in curve} == {1.0}


# --- the load-bearing property, against the committed assets ------------------ #
@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_harness_calibration_never_touches_the_sealed_eval_fold(isoform):
    """Design §4a stop conditions 1 and 2, on the real split.

    `scripts/conformal_split_audit.py` measured the committed half-widths' calibration
    set overlapping this fold by 1 358 molecules. This test is the reason the harness
    does not repeat that.
    """
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    assert set(frame["fold"]) <= {"train", "eval"}
    assert (frame["fold"] == "eval").sum() >= reliability.MIN_EVAL_LABELS

    fit = reliability.fit_seed(frame, seed=0)
    eval_keys = reliability.inchikey_set(frame.loc[frame["fold"] == "eval", "smi"])
    assert reliability.inchikey_set(fit.proper_train_smiles) & eval_keys == set()
    assert reliability.inchikey_set(fit.cal_smiles) & eval_keys == set()
    assert set(fit.proper_train_smiles) & set(fit.cal_smiles) == set()
    n_eval = int((frame["fold"] == "eval").sum())
    assert len(fit.pred) == len(fit.residual) == len(fit.nn_sim) == n_eval
    assert fit.q > 0


def test_deployed_calibration_set_does_overlap_the_sealed_fold():
    """The opposite property, asserted so it cannot quietly stop being true.

    `scripts/conformal_split_audit.py` measured this overlap at 1 358 molecules. If it
    ever became zero the deployed half-width could score the fold directly — and this
    test failing is how that would be noticed.
    """
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK1")
    eval_keys = reliability.inchikey_set(frame.loc[frame["fold"] == "eval", "smi"])
    dep = reliability.inchikey_set(
        reliability.deployed_calibration_smiles(DEFAULT_PANEL, "JAK1"))
    assert len(dep & eval_keys) > 0


def test_repeated_label_share_finds_a_value_block():
    y = np.concatenate([np.full(80, 9.26), np.arange(20, dtype=float)])
    share, head = reliability.repeated_label_share(y, top=1)
    assert head[0] == (9.26, 80)
    assert share == pytest.approx(0.8)
