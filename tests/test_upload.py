"""The user's own list: what gets screened, what gets refused, what is already measured.

The dashboard's upload box is a `st.file_uploader`, which `streamlit.testing` cannot
drive, so the logic behind it lives in `src.upload` and is tested here directly.
"""
import pandas as pd

from src.panels import get_panel
from src.upload import MAX_UPLOAD, measured_overlap, parse_list

ETHANOL = "CCO"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_accepts_one_smiles_per_line_and_keeps_the_trailing_label():
    accepted, rejected = parse_list(f"{ETHANOL} first\n{ASPIRIN},aspirin\n")
    assert rejected.empty
    assert list(accepted["id"]) == ["first", "aspirin"]
    assert list(accepted["line"]) == [1, 2]


def test_unparseable_lines_are_reported_not_dropped():
    accepted, rejected = parse_list(f"{ETHANOL}\nnot-a-molecule\n")
    assert list(accepted["smi"]) == [ETHANOL]
    assert len(rejected) == 1
    assert rejected.iloc[0]["line"] == 2
    assert "could not read" in rejected.iloc[0]["why"]


def test_a_header_row_is_reported_rather_than_screened_as_a_structure():
    accepted, rejected = parse_list(f"smiles,id\n{ETHANOL},a\n")
    assert list(accepted["smi"]) == [ETHANOL]
    assert "header" in rejected.iloc[0]["why"]


def test_duplicates_after_standardisation_are_reported_once():
    # Sodium acetate and acetic acid are the same molecule to the pipeline: the
    # standardiser keeps the largest fragment and neutralises it.
    accepted, rejected = parse_list("CC(=O)O\nCC(=O)[O-].[Na+]\n")
    assert len(accepted) == 1
    assert "same molecule as line 1" in rejected.iloc[0]["why"]


def test_blank_lines_are_neither_accepted_nor_reported():
    accepted, rejected = parse_list(f"\n{ETHANOL}\n\n")
    assert len(accepted) == 1
    assert rejected.empty


def test_measured_overlap_reports_measured_values_for_a_known_molecule():
    panel = get_panel("jak")
    known = pd.read_parquet(panel.data_bundled / f"{panel.target}.parquet")["smi"].iloc[0]
    out = measured_overlap(panel, [known, ETHANOL])
    assert list(out["smi"]) == [known]
    assert out.iloc[0][panel.target] > 0


def test_measured_overlap_is_empty_for_molecules_the_panel_never_measured():
    out = measured_overlap(get_panel("jak"), [ETHANOL])
    assert out.empty
    assert "gap" in out.columns


def test_upload_cap_is_the_documented_two_thousand():
    assert MAX_UPLOAD == 2000
