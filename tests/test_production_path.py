"""CI smoke for the asset-*producing* path (ROADMAP G11).

STATE.md section 1a: two rename breakages — `negatives.jak_positive_smiles` inside
`library._gate_training_smiles`, and `src.data.jak` inside `scripts/gate0_audit.py`
— sat undetected while 176 tests passed, because the unit tests monkeypatch the
exact symbols that were broken (`tests/test_library.py:26` replaces
`_gate_training_smiles` itself; `test_binder_gate.py` and `test_loop_integration.py`
do the same one layer down). The real call chain was therefore never executed.

These tests patch nothing. Both breakages were name-resolution failures, so simply
running the real chain against the committed assets raises ImportError or
AttributeError before any assertion is reached — which is the whole class of bug.

Deliberately not covered: the network rebuild (`use_cache=False`). CI is offline,
and neither breakage was in the fetch loop.
"""
import importlib

from src.data import library


def test_gate_training_smiles_runs_the_real_chain():
    # library._gate_training_smiles -> negatives.positive_smiles + build_negatives
    # -> panel_data.build_isoform_dataset -> committed assets/jak/*.parquet.
    # STATE.md's own reproduction command only *references* the attribute; the
    # broken import was in the function body, so it has to be called.
    smiles = library._gate_training_smiles(use_cache=True)
    assert len(smiles) > 10_000        # ~27.6k from the committed JAK assets


def test_gate0_audit_module_imports():
    importlib.import_module("scripts.gate0_audit")


def test_suitability_screen_runs_offline_for_both_panels():
    """Stage 0.5 crosses the production path STATE.md section 1a found broken."""
    from scripts.suitability_screen import screen
    from src.panels import JAK, PI3K

    jak = screen(JAK)
    assert jak["n_members"] == 3
    assert jak["n_cross_measured"] > 3000
    assert jak["censored_in_library"] == 414        # matches STATE.md section 5
    assert jak["library_leakage"] == 8              # matches STATE.md section 6c

    pi3k = screen(PI3K)
    assert pi3k["n_members"] == 4
    assert pi3k["censored_in_library"] < jak["censored_in_library"]
    assert pi3k["library_leakage"] > jak["library_leakage"]


def test_only_the_calibration_count_is_a_gate():
    """Cross-measured is arithmetic; the other counts are the reader's call.

    Below MIN_CROSS_MEASURED there is no set to take a conformal quantile of, so
    that one blocks. The censored / leakage / member / scaffold counts carried
    thresholds that were only JAK's values rounded down, and no longer decide
    anything.
    """
    from scripts.suitability_screen import calibration_blocked
    from src.campaign import MIN_CROSS_MEASURED

    assert calibration_blocked({"n_cross_measured": MIN_CROSS_MEASURED - 1})
    assert not calibration_blocked({"n_cross_measured": MIN_CROSS_MEASURED})


def test_a_panel_the_evidence_store_never_saw_reads_as_not_measured():
    """Zero leaks found and nothing ingested are different facts.

    A panel nobody has ingested produces the same zeros a clean panel does, which
    is the cheapest way to read a new panel as safe. `None` says 'not measured'.
    """
    from scripts.suitability_screen import evidence_counts
    from src.panels import PanelSpec

    ghost = PanelSpec(name="ghost", target="A", offs=("B",),
                      members=(("A", "CHEMBL00000000"), ("B", "CHEMBL00000001")))
    assert evidence_counts(ghost) == {"targets_with_evidence": 0,
                                      "censored_in_library": None,
                                      "library_leakage": None}
