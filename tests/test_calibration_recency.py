"""R3-0: the calibration-recency measurement's load-bearing properties.

Design: `docs/superpowers/specs/2026-12-30-r3-0-calibration-recency-design.md`
(approach C, closed in §3c at commit `17dd6e8`).

What these pin down is the difference between approach C and the approach it
replaced. C filters `fit_seed`'s **calibration quarter** by year and leaves
proper-train alone, so the three windows share one model and differ only in which
molecules set `q`. Splitting the train fold by year instead — approach A — was
rejected in design §3b after its half-widths came out 1.3x to 2.2x R1's.
"""
import numpy as np
import pytest

from src import conformal, reliability
from src.panels import DEFAULT_PANEL


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_isoform_frame_carries_year_first_for_every_row(isoform):
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    assert "year_first" in frame.columns
    assert frame["year_first"].notna().all()
    train = frame[frame["fold"] == "train"]
    evalf = frame[frame["fold"] == "eval"]
    assert train["year_first"].max() <= 2020
    assert evalf["year_first"].min() >= 2021


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_windows_partition_the_calibration_quarter(isoform):
    """Review Focus 2: a year that fails to join would shrink every window silently."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    assert len(fit.cal_residual) == len(fit.cal_smiles) == len(fit.cal_years)
    counts = [int(((fit.cal_years >= lo) & (fit.cal_years <= hi)).sum())
              for _name, lo, hi in reliability.WINDOWS]
    assert sum(counts) == len(fit.cal_smiles)


def test_keeping_the_calibration_residuals_does_not_move_q():
    """The new fields are additive: R1's half-width is unchanged."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK1")
    fit = reliability.fit_seed(frame, seed=0)
    assert fit.q == conformal.conformal_quantile(
        fit.cal_residual, conformal.DEFAULT_ALPHA)
    assert np.all(fit.cal_residual >= 0)
