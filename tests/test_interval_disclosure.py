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


def test_the_key_figures_reach_validation():
    """Not a drift check: VALIDATION paraphrases rather than copies, so there is no
    string to compare. Review Focus 2 is unaddressed and ledgered as such."""
    v = (REPO / "docs/VALIDATION.md").read_text(encoding="utf-8")
    for fig in ("0.888", "0.905", "35.8"):
        assert fig in v, fig


# --- fix pass, from the whole-branch review ------------------------------- #

_NOMINAL = re.compile(r"90 ?%")


def _app_lines():
    return APP.splitlines()


def test_every_scope_below_label_has_a_disclosure_below_it():
    """Review finding 1 and 9: a label that promises a scope must be followed by
    one. The shortlist table's only gap caption rendered *above* it, from a
    lead_card guarded by `if not in_domain_rows.empty` -- so a shortlist with no
    in-domain molecule and no row selected showed the promise and no scope at all."""
    lines = _app_lines()
    for i, line in enumerate(lines):
        if "scope below" not in line:
            continue
        window = "\n".join(lines[i + 1:i + 41])
        assert "interval_disclosure(" in window, f"app.py:{i + 1} promises a scope"


def test_every_nominal_token_in_the_app_is_qualified_or_disclosed():
    """Review finding 3: Review Focus 1 asked for a token scan and the enumeration
    of three literals shipped instead, which an f-string renders straight past."""
    lines = _app_lines()
    for i, line in enumerate(lines):
        if not _NOMINAL.search(line) or '"' not in line and "'" not in line:
            continue
        if line.lstrip().startswith("#"):
            continue
        if "nominal" in line or "scope below" in line:
            continue
        window = "\n".join(lines[i + 1:i + 41])
        assert "interval_disclosure(" in window, f"app.py:{i + 1} is unqualified"


def test_the_label_block_bound_is_scoped_to_what_was_measured():
    """Review finding 2: §18g measures the label-block share on the sealed eval
    fold. Saying it bounds "every figure here" sweeps in 0.888-0.905, which came
    from the all-years split where the share was never measured -- the sibling-
    population transfer CLAUDE.md §5 forbids."""
    e = conformal.ISOFORM_EVIDENCE
    assert "every figure here sits under that bound" not in e
    assert "sealed" in e.split("label block")[1][:400]


def test_the_low_band_figure_carries_its_seed_support():
    """Review finding 5: 0.921 is the [0.00,0.35) scaled cell, and VALIDATION's
    own honest-limits note says the two low-similarity buckets clear the
    15-molecule floor in only 2 of 5 seeds -- fewer than the 0.889 it replaced."""
    assert "2 of 5" in conformal.GAP_EVIDENCE
    for path, token in (("README.md", "2 of 5"), ("docs/ROADMAP.md", "5개 시드 중 2개"),
                        ("docs/PLAN.md", "5개 시드 중 2개")):
        text = (REPO / path).read_text(encoding="utf-8")
        row = next(l for l in text.splitlines() if "0.921" in l)
        assert token in row, f"{path}: {row[:90]}"


def test_gap_evidence_says_it_is_recomputed_rather_than_deployed():
    """Review finding 6: evaluate_gap_coverage recalibrates per seed and the
    committed file holds gap|alpha=0.1|seed=0 alone, so the gap interval has no
    stronger provenance than the isoform one and must not read as if it does."""
    assert "not the deployed" in conformal.GAP_EVIDENCE


def test_the_per_bin_range_cites_its_actual_source():
    """Review finding 10: the per-bin range comes from STATE §18d's table
    (0.386-0.778), which the constant did not cite."""
    e = conformal.ISOFORM_EVIDENCE
    assert "§18d" in e.split("0.39-0.78")[1][:120]


def test_readme_gap_row_names_its_population():
    """Review finding 13: design §2's gap row requires the population, and the
    cross-measured set's selection bias is the point of STATE §14."""
    row = next(l for l in (REPO / "README.md").read_text(encoding="utf-8").splitlines()
               if "0.896" in l)
    assert "cross-measured" in row
