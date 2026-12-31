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
    assert "label block" in conformal.ISOFORM_EVIDENCE


APP = (REPO / "app.py").read_text(encoding="utf-8")


def test_no_bare_nominal_label_remains_in_the_app():
    """Review Focus 1 — the known literals are all in a qualified form now."""
    for bare in ('"90% CI"', '"gap 90% CI"', '"conformal 90%"'):
        assert bare not in APP, bare


def test_each_object_kind_gets_a_disclosure_call():
    """Review Focus 1 and 5 — the alpha-rendered surfaces are included too."""
    for call in ('interval_disclosure(("gap",))',
                 'interval_disclosure(("isoform",))',
                 'interval_disclosure(("isoform", "gap"))'):
        assert call in APP, call


def test_app_carries_no_reconstruction_figures():
    """Anti-goal 1's tripwire. Not a proof -- a string test cannot catch framing."""
    for fig in ("0.54", "0.69", "0.39", "0.78"):
        assert fig not in APP, fig


def test_the_bucket_claim_names_its_band():
    """A pre-existing error in three places: 0.889 is the numerically worst bucket,
    not the least similar one. Scaling lifts the low band 0.460 -> 0.921; the
    familiar "0.460 to 0.889" crosses one arm's low band with the other's high."""
    for path in ("README.md", "docs/VALIDATION.md", "docs/ROADMAP.md"):
        text = (REPO / path).read_text(encoding="utf-8")
        assert "worst-similarity bucket" not in text, path
        assert "바닥 구간 커버리지가 0.460 → 0.889" not in text, path
        assert "from **0.460 to 0.889**" not in text, path


def test_readme_states_the_population_on_the_line_that_carries_the_figure():
    """Review Focus 4 — the qualifier sits on the figure's own line, not in a caption."""
    row = next(l for l in (REPO / "README.md").read_text(encoding="utf-8").splitlines()
               if "0.89" in l and "conformal" in l.lower())
    assert "2021" in row or "time" in row.lower(), row


def test_docs_duplicate_matches_the_constant():
    """Review Focus 2 — the documents' copy does not drift from the constants."""
    v = (REPO / "docs/VALIDATION.md").read_text(encoding="utf-8")
    for fig in ("0.888", "0.905", "35.8"):
        assert fig in v, fig
