"""R3: the nominal level must say what it was verified against (design §3 goal 1).

These tests do not check that coverage is good. They check that every claim the
repository makes about coverage names its population, and that no figure it quotes
stands without a committed source.
"""
from __future__ import annotations

import re
from pathlib import Path

from src import conformal

REPO = Path(__file__).resolve().parent.parent


def test_claims_carry_no_figures():
    """Owner decision (a): the sentence the app renders carries no figures."""
    for claim in (conformal.ISOFORM_CLAIM, conformal.GAP_CLAIM):
        assert not re.search(r"\d\.\d", claim), claim


def test_isoform_evidence_states_the_population_and_what_is_unmeasured():
    e = conformal.ISOFORM_EVIDENCE
    assert "0.888" in e and "0.905" in e      # what was verified
    assert "2021" in e                         # the calibration includes the scored years
    assert "35.8" in e                         # the STATE §18a overlap
    assert "0.54" in e and "0.69" in e         # the reconstruction's figures
    assert "0.39" in e and "0.78" in e         # G14: the per-bin range rides along


def test_gap_evidence_says_it_was_never_scored_prospectively():
    assert "0.896" in conformal.GAP_EVIDENCE


def test_every_evidence_figure_exists_in_a_committed_document():
    """No quoted figure stands without a source (CLAUDE.md §5)."""
    sources = "".join((REPO / p).read_text(encoding="utf-8")
                      for p in ("docs/STATE.md", "docs/VALIDATION.md"))
    for e in (conformal.ISOFORM_EVIDENCE, conformal.GAP_EVIDENCE):
        for fig in re.findall(r"\d+\.\d+", e):
            assert fig in sources, fig


def test_evidence_carries_the_label_block_caveat():
    """Review Focus 3 — §18g's ±5-7 points bound every figure quoted here."""
    assert "블록" in conformal.ISOFORM_EVIDENCE
