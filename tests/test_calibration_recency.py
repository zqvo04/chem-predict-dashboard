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


def test_window_quantile_returns_nan_below_the_floor():
    """Review Focus 1: a thin window is 측정 불가, never a fallback to W0's q."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK1")
    fit = reliability.fit_seed(frame, seed=0)
    q, n = reliability.window_quantile(fit, 1900, 1901)      # no molecule is this old
    assert n == 0
    assert np.isnan(q)
    assert reliability.MIN_CAL == 100


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_the_full_quarter_window_reproduces_r1s_half_width(isoform):
    """Review Focus 4: W0 is the baseline arm and must be R1's own number."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    q, n = reliability.window_quantile(fit, 0, 2020)
    assert n == len(fit.cal_residual)
    assert q == pytest.approx(fit.q)


@pytest.mark.parametrize("seed", list(conformal.SEEDS))
def test_calibration_quarter_is_scaffold_disjoint_from_proper_train(seed):
    """Design §3c's load-bearing property: approach C keeps this at 0, A broke it."""
    from src.models.scaffold_split import _scaffold
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK3")
    fit = reliability.fit_seed(frame, seed=seed)
    ptr = {_scaffold(s) for s in fit.proper_train_smiles}
    assert [s for s in fit.cal_smiles if _scaffold(s) in ptr] == []


def test_script_refuses_a_cache_that_shadows_a_committed_asset(tmp_path):
    """Review Focus 3: data/jak/ wins over assets/jak/ and asset_freeze cannot see it.

    The shadow is planted under tmp_path, never under the repository's own data/jak/.
    `load_eval_split` is uncached and `panel_data._cached` prefers data/jak/, so a file
    planted there is read by every other xdist worker that loads the split for as long
    as it exists — a cross-worker failure that does not reproduce on re-run.
    """
    import dataclasses
    import scripts.calibration_recency as cr
    panel = dataclasses.replace(DEFAULT_PANEL, root=tmp_path)
    shadow = panel.data_cache / "eval_split.parquet"
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_bytes(b"not a parquet")
    with pytest.raises(SystemExit, match="shadow"):
        cr._refuse_asset_shadow(panel)


def test_script_refuses_when_a_sealed_asset_does_not_resolve_under_assets(tmp_path):
    """Design §5 deliverable 3's other half, which `_refuse_asset_shadow` did not do.

    If a sealed parquet were absent, `_cached` returns None and `build_isoform_dataset`
    fetches from ChEMBL and writes under data/, which is the network path the design says
    to stop at — reached silently, while the run still stamps code_version.
    """
    import dataclasses
    import scripts.calibration_recency as cr
    panel = dataclasses.replace(DEFAULT_PANEL, root=tmp_path)
    with pytest.raises(SystemExit, match="does not resolve"):
        cr._refuse_unsealed_assets(panel)
    cr._refuse_unsealed_assets(DEFAULT_PANEL)        # the real panel must pass


def test_thin_bins_surface_as_nan_with_their_n():
    """Review Focus 5: an omitted bin reads as a bin that passed."""
    residual = np.zeros(20)
    nn_sim = np.full(20, 0.40)              # every molecule in one bin
    out = reliability.binned_coverage(residual, nn_sim, 1.0)
    thin = [(cov, n) for (lo, _hi), (cov, n) in out.items() if n < reliability.MIN_BIN]
    assert thin, "expected at least one bin below MIN_BIN"
    assert all(np.isnan(cov) for cov, _n in thin)
    assert len(out) == len(conformal.SIM_BUCKETS)


@pytest.mark.parametrize("isoform,expected", [
    ("JAK1", 1.0553125509252066),
    ("JAK2", 1.2003274376004507),
    ("JAK3", 1.2087874647850123),
])
def test_deployed_reference_line_reads_the_committed_half_width(isoform, expected):
    """§4f's reference line was printing nan: the key is isoform|alpha=..|seed=..

    The values are STATE §18b's deployed q. A reference line that silently reads nan
    is worse than no reference line, because the table still has a row for it.
    """
    import scripts.calibration_recency as cr
    assert cr._deployed_q(DEFAULT_PANEL, isoform) == pytest.approx(expected)


def test_calibration_label_block_share_is_computed_on_labels_not_residuals():
    """§6.4 and §4d rest on the window's LABEL blocks, which residuals cannot show.

    Residuals are continuous, so `repeated_label_share` over them returns ~0 and the
    column reads as though no window had a block — the opposite of §3b④, which is the
    reason the cluster bootstrap is the honest interval.
    """
    import scripts.calibration_recency as cr
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK3")
    fit = reliability.fit_seed(frame, seed=0)
    lo, hi = 2017, 2018
    sel = (fit.cal_years >= lo) & (fit.cal_years <= hi)

    by_smiles = dict(zip(frame["smi"], frame["pchembl"]))
    expected = reliability.repeated_label_share(
        np.array([by_smiles[s] for s, k in zip(fit.cal_smiles, sel) if k]))[0]

    assert cr._cal_label_share(frame, fit, lo, hi) == pytest.approx(expected)
    assert expected > reliability.repeated_label_share(fit.cal_residual[sel])[0]


def test_paired_difference_interval_is_taken_on_the_paired_draws():
    """§4d.1: the shared index sets exist so the DIFFERENCE carries an interval.

    Reading overlap between two per-arm intervals as a difference test is what §4d.1
    calls invalid. The paired interval is the percentile of the elementwise difference,
    which for correlated arms is far narrower than the per-arm intervals suggest.
    """
    import scripts.calibration_recency as cr
    base = [0.60 + 0.01 * i for i in range(100)]          # the two arms move together
    arm = [b + 0.02 for b in base]
    lo, hi = cr._paired_ci(arm, base)
    assert lo == pytest.approx(0.02, abs=1e-9)
    assert hi == pytest.approx(0.02, abs=1e-9)
    per_arm_gap = np.percentile(arm, 5) - np.percentile(base, 95)
    assert per_arm_gap < lo, "the per-arm reading must be the looser, wrong one"


@pytest.mark.parametrize("isoform", ["JAK1", "JAK3"])
def test_cal_years_are_aligned_with_cal_smiles(isoform):
    """The one silent failure mode W0 cannot see (red-team, 2026-12-30).

    W0 reads no years, so it reproduces R1 even if `cal_years` were permuted — and the
    windows would still partition the quarter. Only this pins the alignment that every
    window number depends on.
    """
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    by_smiles = dict(zip(frame["smi"], frame["year_first"]))
    expected = np.array([by_smiles[s] for s in fit.cal_smiles])
    assert np.array_equal(fit.cal_years, expected)


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_the_scaffold_audit_script_still_builds_its_train_frame(isoform):
    """Task 1 added `year_first` to isoform_frame and broke this script's own merge.

    STATE's reproduction table marks `calibration_window_scaffold_audit.py` ✅ for §3b.
    A reader who runs it got a KeyError on the line after the merge, because pandas
    suffixed the colliding column to year_first_x / year_first_y. This repository's
    claim is that a reader can name the population, the seal and the script without
    asking, so a ✅ script that raises is the one failure it cannot survive.
    """
    import scripts.calibration_window_scaffold_audit as audit
    train = audit._train_frame(DEFAULT_PANEL, isoform)
    assert "year_first" in train.columns
    assert "year_first_x" not in train.columns
    assert train["year_first"].notna().all()
    assert (train["year_first"] <= 2020).all()
    assert (train["fold"] == "train").all()
