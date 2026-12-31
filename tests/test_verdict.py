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


# --- the cell input adapter: evidence and sealed-negative refutation ------- #


def test_sealed_negatives_loads_with_isoform_rows():
    from src.data.panel_data import load_sealed_negatives
    from src.panels import JAK
    frame = load_sealed_negatives(JAK)
    assert {"inchikey", "isoform", "pchembl_upper"} <= set(frame.columns)
    assert len(frame) > 0


def test_unparsable_smiles_is_insufficient_for_every_isoform():
    """Review Focus 1."""
    from src.panels import JAK
    out = verdict.grade_isoforms("not-a-smiles", {"JAK1": 0.9, "JAK2": 0.9, "JAK3": 0.9}, JAK)
    assert {c.grade for c in out.values()} == {verdict.INSUFFICIENT}
    assert {c.reason for c in out.values()} == {verdict.REASON_NO_EVIDENCE}


def test_a_sealed_negative_molecule_is_refuted_on_its_sealed_isoform():
    from src.data.panel_data import load_sealed_negatives
    from src.panels import JAK
    row = load_sealed_negatives(JAK).iloc[0]
    out = verdict.grade_isoforms(row["smi"], {i: 0.9 for i in JAK.isoforms}, JAK)
    cell = out[row["isoform"]]
    assert cell.grade == verdict.INSUFFICIENT
    assert cell.reason == verdict.REASON_SEALED_NEGATIVE


RUXOLITINIB = "CC[C@@H](CC#N)n1cc(-c2ncnc3[nH]ccc23)cn1"   # tests/test_app_smoke.py's probe


def test_a_training_set_molecule_grades_per_isoform():
    """nn_sim 1.000 sits in [0.60,1.01): JAK1 0.778 and JAK2 0.699 clear L, JAK3
    fails (a). No reason code, because none of the three is insufficient."""
    from src.panels import JAK
    out = verdict.grade_isoforms(RUXOLITINIB, {i: 1.0 for i in JAK.isoforms}, JAK)
    assert {i: c.grade for i, c in out.items()} == {
        "JAK1": verdict.COVERED, "JAK2": verdict.COVERED,
        "JAK3": verdict.EVIDENCE_BESIDE}
    assert all(c.reason is None for c in out.values())


def test_show_interval_tracks_the_grade():
    from src.panels import JAK
    out = verdict.grade_isoforms(RUXOLITINIB, {i: 1.0 for i in JAK.isoforms}, JAK)
    assert {i: c.show_interval for i, c in out.items()} == {
        "JAK1": True, "JAK2": True, "JAK3": False}


@pytest.mark.parametrize("nn_sims", [
    {"JAK1": 1.0},                            # JAK2 absent from the mapping
    {"JAK1": 1.0, "JAK2": None, "JAK3": None},   # JAK2 present, carrying None
])
def test_a_missing_similarity_is_insufficient_and_never_raises(nn_sims):
    """`grade` calls math.isnan, which raises on None: no cell may hand it one.

    A caller that could not compute a similarity may say so either way — by
    leaving the isoform out or by mapping it to None — and both have to grade
    rather than raise.
    """
    from src.panels import JAK
    out = verdict.grade_isoforms(RUXOLITINIB, nn_sims, JAK)
    assert out["JAK2"].grade == verdict.INSUFFICIENT
    assert out["JAK2"].coverage is None
    assert out["JAK1"].grade == verdict.COVERED


def test_a_panel_without_a_seal_raises_and_names_its_script(tmp_path):
    import dataclasses
    from src.data.panel_data import load_sealed_negatives
    from src.panels import JAK
    elsewhere = dataclasses.replace(JAK, root=tmp_path)
    with pytest.raises(FileNotFoundError, match="funnel_falsification_audit"):
        load_sealed_negatives(elsewhere)


def test_a_panel_without_a_seal_is_not_refuted(monkeypatch):
    """Absence of a seal is not evidence — the cells grade on evidence alone."""
    from src.data import panel_data
    from src.panels import JAK

    def _missing(panel):
        raise FileNotFoundError("no seal for this panel")

    monkeypatch.setattr(panel_data, "load_sealed_negatives", _missing)
    out = verdict.grade_isoforms(RUXOLITINIB, {i: 1.0 for i in JAK.isoforms}, JAK)
    assert out["JAK1"].grade == verdict.COVERED
    assert all(c.reason is None for c in out.values())


# --- string tripwires on app.py ------------------------------------------- #

def _app_text() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")


def test_app_never_names_the_rejected_vocabulary():
    """Global Constraints / STATE §18f: the screen may not claim the lookup wins."""
    text = _app_text()
    assert "lookup_better" not in text
    for banned in ("beats the model", "lookup wins", "1-NN beats"):
        assert banned not in text, banned


def test_app_holds_no_coverage_constants():
    """Global Constraints — the §18d figures live in src/verdict.py only.

    Generated from BAND_COVERAGE rather than listed, so every band figure is
    guarded and a change to the table cannot leave one uncovered. The sibling
    tripwire `test_app_carries_no_reconstruction_figures` bans the substring
    "0.78", which does not match "0.778" — that cell is only guarded here.
    """
    text = _app_text()
    figures = {f"{cov:.3f}" for cells in verdict.BAND_COVERAGE.values() for cov in cells}
    assert len(figures) == 11            # 12 cells, JAK2[0] and JAK3[2] both 0.524
    for fig in figures:
        assert fig not in text, fig
