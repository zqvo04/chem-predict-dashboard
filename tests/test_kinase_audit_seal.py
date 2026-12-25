"""The Davis kinase audit seal: the column table, the undeducted 68 rows, two refusals.

Most of this is offline. Three groups of tests are not stubbed, for three different
reasons, and the distinction matters more here than anywhere else in the suite:

- `external.fetch_proteins("davis")` reads the committed cache under `data/external/`
  when it is present, so the column-existence test touches no network in practice.
- The two tests that call `davis_matrix.matrix_frame()` are marked
  `live_network`. `fetch_matrix` has no cache by design (its module docstring says
  why), so a stub is the only alternative — and a stub would delete the test: 68 rows
  and SRC's 31 censored cells are assertions about the *pinned payload*, not about
  this repository's arithmetic. They skip themselves when the host is unreachable.
- The tests that read `assets/kinase_audit/` read committed assets, which is the
  point: from here on these figures reproduce from committed code alone.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
import requests

from scripts import kinase_audit_seal as seal
from src.data import davis_matrix, external
from src.data import overlap
from src.panels import get_panel

DEFAULT_PANEL = get_panel("jak")

COLUMNS_EXPECTED = {
    "SRC": "SRC", "p38a": "p38-alpha", "ABL1": "ABL1", "VEGFR2": "VEGFR2",
    "BTK": "BTK", "AURKA": "AURKA", "MET": "MET", "ALK": "ALK",
    "PIM1": "PIM1", "GSK3B": "GSK3B",
    "JAK1": "JAK1(JH1domain-catalytic)",
    "JAK2": "JAK2(JH1domain-catalytic)",
    "JAK3": "JAK3(JH1domain-catalytic)"}


def _src_seal():
    """`build_seal` over the pinned payload, or a skip if the host is unreachable."""
    try:
        frame = davis_matrix.matrix_frame()
    except (requests.RequestException, OSError) as err:  # pragma: no cover - network
        pytest.skip(f"the pinned DeepDTA payload is unreachable: {err}")
    return seal.build_seal(frame, "SRC")


def test_the_column_table_is_the_authority_not_a_derivation():
    assert seal.COLUMNS == COLUMNS_EXPECTED


def test_no_mutant_or_phospho_or_pseudokinase_column_is_used():
    for col in seal.COLUMNS.values():
        assert not col.endswith("p")
        assert "JH2" not in col
        assert col in ("p38-alpha",) or "(" not in col or "JH1domain-catalytic" in col


def test_flt1_is_not_vegfr2():
    assert "FLT1" not in seal.COLUMNS.values()


def test_each_column_exists_exactly_once_in_the_protein_keys():
    keys = list(external.fetch_proteins("davis")[0])
    for col in seal.COLUMNS.values():
        assert keys.count(col) == 1


@pytest.mark.live_network
def test_the_seal_is_all_68_rows_undeducted():
    frame = _src_seal()
    assert len(frame) == 68
    assert frame.assay.unique().tolist() == ["Kd"]


@pytest.mark.live_network
def test_censored_rows_are_the_floor_and_carry_pkd_five():
    frame = _src_seal()
    cens = frame[frame.is_censored]
    assert len(cens) == 31
    assert (cens.kd_nm == 10000.0).all() and (cens.pkd == 5.0).all()


def test_the_sealed_keys_carry_the_gate_overlap_section_5c_rests_on():
    """Moved here from Task 2: these are the first committed assets that hold the
    Davis InChIKeys, so this is the first point the figures reproduce from
    committed code alone — no network, no stub, no gitignored cache."""
    davis = set(pd.read_parquet(seal.REPORT_DIR / "SRC.parquet")["inchikey"])
    assert len(davis) == 68
    neg = overlap.population_keys("gate_presumed_negatives", DEFAULT_PANEL)
    pos = overlap.population_keys("gate_positives", DEFAULT_PANEL)
    assert len(davis & neg.standardised) == 12
    assert len(davis & pos.standardised) == 14


def test_the_skeleton_granularity_is_not_cosmetic():
    """Global constraint: the fingerprint is stereo-blind, so a mirror image of a
    trained molecule is trained. The full key understates the gate-positive
    overlap by 8 molecules -- that gap is why skeleton is the rule."""
    davis = {k[:14] for k in pd.read_parquet(seal.REPORT_DIR / "SRC.parquet")["inchikey"]}
    pos = overlap.population_keys("gate_positives", DEFAULT_PANEL)
    assert len(davis & {k[:14] for k in pos.standardised}) == 22


def test_refuses_to_overwrite_an_existing_seal(tmp_path):
    (tmp_path / "SRC.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="already"):
        seal.write_seal(pd.DataFrame(), "SRC", tmp_path, dirty=())


def test_refuses_a_dirty_working_tree(tmp_path):
    with pytest.raises(SystemExit, match="dirty|uncommitted"):
        seal.write_seal(pd.DataFrame(), "SRC", tmp_path, dirty=("src/foo.py",))


def test_manifest_records_the_rule_not_the_deducted_counts():
    m = json.loads((seal.REPORT_DIR / "manifest.json").read_text())
    assert m["commit"] == external.DEEPDTA_COMMIT
    assert set(m["sha256"]) == {"ligands", "proteins", "matrix"}
    assert m["columns"] == COLUMNS_EXPECTED
    assert "skeleton" in m["subtraction_rule"]
    assert "n_after_subtraction" not in m
