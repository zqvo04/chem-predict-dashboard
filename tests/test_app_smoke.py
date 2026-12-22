"""UI smoke: the dashboard's three modes actually execute (ROADMAP G11).

`app.py` is 844 lines, is the only thing a user ever touches, and until now no
test referenced it. That is the same hole STATE.md section 1a recorded one layer
down: the renames that broke `library._gate_training_smiles` and
`scripts/gate0_audit.py` survived 176 passing tests because nothing ran the real
call chain. Every `render_*` function here imports its dependencies **inside the
function body** (`from src.funnel import screen_to_contract`, ...) to keep the
cold start down, so a rename in `src/` resolves at render time and nowhere
earlier — `import app` alone would not catch it, and neither does anything else
in this suite.

`streamlit.testing.v1.AppTest` runs the script in a simulated runtime, which is
what makes those bodies execute. These tests assert no exception and that the
mode rendered its own distinguishing element; they are not layout tests, so they
do not pin wording that the dashboard is free to rewrite.

Offline by design: the single-molecule case is driven with a SMILES, not a name,
so it never calls PubChem (a name lookup would fail in CI, which the app itself
reports as a handled error rather than a crash).

Deliberately not covered: the export path. It needs a dataframe row *selection*,
which AppTest cannot simulate, so `screen_to_contract` / `colab_handoff` stay
unexercised from here — `tests/test_loop_contract.py` covers them directly.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

# Absolute, derived from this file: `AppTest.from_file` resolves a relative path
# against the working directory, so a bare "app.py" passes from the repo root and
# fails from anywhere else.
APP = str(Path(__file__).resolve().parents[1] / "app.py")

# The wide screen takes ~12 s end to end against the committed assets; AppTest's
# own default is 3 s, which would read as a timeout rather than a pass.
TIMEOUT = 300

# Ruxolitinib — the same SMILES the loop contract's probe set pins, so it is
# already known to parse. A name here would need the network.
RUXOLITINIB = "CC[C@@H](CC#N)n1cc(-c2ncnc3[nH]ccc23)cn1"


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def test_funnel_mode_lands_without_screening():
    """The landing mode renders, and does not spend minutes doing it.

    The cost gate is the assertion: `render_funnel` must stop at "Run the funnel"
    rather than screening the library because someone opened the page. That
    regressed once already (see the sidebar note in app.py), and the cheap way to
    notice it again is that no shortlist table exists yet.
    """
    at = _app()
    assert not at.exception
    assert "Run the funnel" in [b.label for b in at.button]
    assert not at.dataframe


def test_funnel_mode_screens_and_renders_the_shortlist():
    """Press the button: the whole Stage-B cascade runs and the table appears."""
    at = _app()
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert len(at.dataframe) == 1
    # The export section is reached only after a non-empty shortlist rendered.
    assert any("No rows selected" in i.value for i in at.info)


def test_single_molecule_mode_scores_a_smiles_offline():
    at = _app()
    at.sidebar.segmented_control[0].set_value("Single molecule").run()
    at.sidebar.text_input[0].set_value(RUXOLITINIB)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    # "parsed as SMILES" is `resolve_input`'s own provenance label: it proves the
    # local path ran rather than a PubChem lookup.
    assert any("parsed as SMILES" in c.value for c in at.caption)
    assert any("Selectivity gap" in m.value for m in at.markdown)


def test_campaign_mode_opens_a_panel():
    at = _app()
    at.sidebar.segmented_control[0].set_value("Campaigns").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    # The campaign card is what this mode exists for: its round history comes from
    # the registry, and the funnel it delegates to lands on its own cost gate.
    assert any(c.value.startswith("Round history") for c in at.caption)
    assert "Run the funnel" in [b.label for b in at.button]
