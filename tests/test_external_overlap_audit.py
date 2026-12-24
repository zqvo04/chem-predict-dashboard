"""The overlap audit script: the report it builds and the overwrite it refuses.

Offline. `external.ligand_frame` and `external.target_coverage` are the two things
here that would touch the network, and they are replaced by `_stub_frame` and
`_stub_coverage` — the stubs carry the same three columns and two `attrs`, and one
boolean per panel member, as the real calls, so what is exercised is the report the
script builds out of them, not a mock of the fetch.

The refusal test is the one with teeth. `.claude/hooks/asset_freeze.py` cannot see a
write made from inside a Python script (its own docstring says so), so for anything
written under `assets/` from this script the refusal has to live in the script: a
re-run that silently replaced a committed measurement is exactly the failure the
seal scripts exist to prevent, one directory over.
"""
from __future__ import annotations

import pandas as pd
import pytest

from scripts import external_overlap_audit as audit
from src.data import overlap as overlap_mod
from src.panels import get_panel


def _stub_frame(name: str, root=None) -> pd.DataFrame:
    """Stand-in for `external.ligand_frame`: three real columns, two real `attrs`.

    Ibuprofen and caffeine, with their real InChIKeys written out as literals so the
    stub derives nothing; neither needs to be in any population for the report's
    *shape* to be the thing under test.
    """
    frame = pd.DataFrame({
        "dataset_id": ["CHEMBL521", "CHEMBL113"],
        "smi": ["CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
        "inchikey": ["HEFNNWSXXWATRW-UHFFFAOYSA-N", "RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
    })
    frame.attrs = {"n_rows_before_collapse": 2, "n_unparsed": 0}
    return frame


def _stub_coverage(name: str, panel_ids, root=None) -> dict[str, bool]:
    """Stand-in for `external.target_coverage`: one boolean per member, shape only.

    Which members come back true is this stub's invention — the JAK members, so that
    a report built here has both a present and an absent target — and says nothing
    about what either dataset contains. The real answer is a protein-list fetch.
    """
    return {member: member.startswith("JAK") for member in panel_ids}


def test_write_report_refuses_to_overwrite(tmp_path):
    path = tmp_path / "kiba.json"
    audit.write_report({"dataset": "kiba"}, path)
    with pytest.raises(SystemExit, match="already exists"):
        audit.write_report({"dataset": "kiba"}, path)


def test_report_carries_the_committed_release_and_both_id_joins(monkeypatch):
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_coverage", _stub_coverage)
    report = audit.build_report("kiba", get_panel("jak"))
    assert report["committed_release"] == "ChEMBL_37"
    assert set(report["id_join"]) == {"n_matched_by_dataset_id", "n_matched_by_inchikey"}
    assert {row["population"] for row in report["populations"]} == set(overlap_mod.POPULATIONS)


def test_an_unrunnable_id_join_is_none_rather_than_zero(monkeypatch):
    """A 0 would read as "no molecule of this dataset is in the store" — a finding.

    Not having the store is not a finding, and the distance between the two is the
    whole reason this report exists, so the absent case has to come out as `None`
    with the reason attached rather than as the most consequential number available.
    """
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_coverage", _stub_coverage)
    monkeypatch.setattr(audit.db, "exists", lambda path=None: False)
    report = audit.build_report("kiba", get_panel("jak"))

    assert report["id_join"] == {"n_matched_by_dataset_id": None,
                                 "n_matched_by_inchikey": None}
    assert "store absent" in report["id_join_note"]


def test_davis_states_its_id_kind_whatever_the_store_holds(monkeypatch):
    """Davis's ids are PubChem CIDs, so its id-level match is 0 by construction.

    The plan requires the script to *state* that rather than omit the row, and the
    statement has to survive every branch of the store check — it was at one point
    emitted only on the branch where the store carries non-null ChEMBL ids, which is
    a branch this repo's store has never had.
    """
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_coverage", _stub_coverage)
    for store_present in (True, False):
        monkeypatch.setattr(audit.db, "exists", lambda path=None, p=store_present: p)
        note = audit.build_report("davis", get_panel("jak"))["id_join_note"]
        assert note.startswith("davis ids are pubchem_cid, not ChEMBL ids")


def test_targets_block_covers_every_modelled_protein_and_names_the_matching_limit(
        monkeypatch):
    """The coverage question is per dataset, not per panel, and a KIBA false is not absence.

    Both halves matter. Scoping the block to the run's panel would have left PI3K
    unanswered by a `jak` run when the same two file reads answer it, and reporting
    KIBA's gene-name-against-accession misses as absence would retire D1 for targets
    that may well be in the dataset.
    """
    monkeypatch.setattr(audit.external, "target_coverage", _stub_coverage)
    davis = audit._targets_block("davis")
    kiba = audit._targets_block("kiba")

    assert set(davis["coverage"]) == {"JAK1", "JAK2", "JAK3",
                                      "PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"}
    assert (davis["n_covered"], davis["n_members"]) == (3, 7)
    assert davis["panel_ids"]["JAK1"] == "CHEMBL2835"
    assert "absence from the dataset" in davis["target_coverage_note"]
    assert "not proof of absence" in kiba["target_coverage_note"]
