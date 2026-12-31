"""UI smoke: the dashboard's two modes actually execute (ROADMAP G11).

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


def _texts(at) -> list[str]:
    """Every rendered string, warnings and the `note()` HTML callouts alike.

    The leakage notice renders as `st.warning` when it has something to report and
    as an `st.html` callout when the check passed, so an assertion that reads only
    one of the two passes for the wrong reason.
    """
    return ([w.value for w in at.warning]
            + [e.proto.body for e in at.get("html")])


def test_campaign_mode_lands_without_screening():
    """The landing mode renders, and does not spend minutes doing it.

    The cost gate is the assertion: nothing screens because someone opened the
    page. That regressed once already (see the sidebar note in app.py), and the
    cheap way to notice it again is that no shortlist table exists yet.
    """
    at = _app()
    assert not at.exception
    assert "Open campaign" in [b.label for b in at.sidebar.button]
    assert not at.dataframe


def test_campaign_mode_opens_a_panel_then_screens_it():
    """One mode: the campaign card first, the funnel inside it, same submit chain."""
    at = _app()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    # The campaign card is what this mode exists for: its round history comes from
    # the registry, and the funnel it delegates to lands on its own cost gate.
    # The registry is gitignored runtime state, so a clean checkout has no rounds
    # yet and the card says so instead -- either caption proves the card rendered.
    # Asserting "Round history" alone made this pass only on a machine that had
    # already run the funnel (STATE.md section 15f) and kept CI red from then on.
    assert any(c.value.startswith(("Round history", "No rounds recorded yet"))
               for c in at.caption)
    assert "Run the funnel" in [b.label for b in at.button]

    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    # One table is the shortlist; the campaign card's round history is the other.
    assert len(at.dataframe) >= 1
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


def test_both_modes_show_the_leakage_check():
    """The leakage question belongs to the models, not to one mode's card."""
    at = _app()
    at.sidebar.button[0].click().run()
    assert any("leakage" in text.lower() for text in _texts(at))

    at = _app()
    at.sidebar.segmented_control[0].set_value("Single molecule").run()
    at.sidebar.text_input[0].set_value(RUXOLITINIB)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("leakage" in text.lower() for text in _texts(at))


def test_single_molecule_mode_grades_every_isoform_cell():
    """Ruxolitinib's nearest training neighbour sits in the top similarity band on
    all three isoforms (0.815 on JAK1/JAK2, 0.661 on JAK3 against the committed
    assets), so JAK1 and JAK2 land `covered` and JAK3 `evidence_beside` — JAK3
    fails the per-isoform check and no similarity can lift it past that."""
    at = _app()
    at.sidebar.segmented_control[0].set_value("Single molecule").run()
    at.sidebar.text_input[0].set_value(RUXOLITINIB)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    grades = at.dataframe[0].value["verdict"].tolist()
    assert grades == ["covered", "covered", "evidence_beside"]


# A molecule the sealed non-binder set names on JAK2 and JAK3 (assets/.../
# sealed_negatives.parquet). Its two refuted cells are what `insufficient` is for.
SEALED_NEGATIVE = "COc1ccc(-c2ccc(NC(=O)Nc3ccc(F)c(C)c3)cc2)c2c(N)noc12"


def test_a_refuted_cell_withholds_its_number_and_names_its_reason():
    """`insufficient` is "no number *and* the reason code" — both halves.

    The reason reads under the matrix rather than as a column in it: as a seventh
    column the grid clipped it mid-word at 1500 px and dropped it entirely at
    1280 px, which is a reason the layout ate rather than a reason given. This
    test pins the two halves and the vocabulary; it cannot see a layout, so the
    width check is a render check, not this.
    """
    at = _app()
    at.sidebar.segmented_control[0].set_value("Single molecule").run()
    at.sidebar.text_input[0].set_value(SEALED_NEGATIVE)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error

    matrix = at.dataframe[0].value
    refuted = matrix[matrix["verdict"] == "insufficient"]
    assert refuted["isoform"].tolist() == ["JAK2", "JAK3"]
    assert set(refuted["pred pChEMBL"]) == {"—"}
    assert "why not" not in matrix.columns          # it moved out of the grid

    from src.verdict import REASON_SEALED_NEGATIVE
    assert any(REASON_SEALED_NEGATIVE in m.value and "JAK2, JAK3" in m.value
               for m in at.markdown)

    # Owner ruling: the evidence card answers "what supports this prediction", and a
    # refuted cell has no prediction for it to support — so `insufficient` alone does
    # not open it. `evidence_beside` does; this molecule has no such cell.
    assert not any(e.proto.expanded for e in at.get("expander"))
