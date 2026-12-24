"""The overlap audit script: the report it builds and the overwrite it refuses.

Offline. `external.ligand_frame` is the one thing here that would touch the network,
and it is replaced by `_stub_frame` — the stub carries the same three columns and the
same two `attrs` as the real frame, so what is exercised is the report the script
builds out of them, not a mock of the fetch.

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

    Ibuprofen and caffeine, neither of which needs to be in any population for the
    report's *shape* to be the thing under test.
    """
    frame = pd.DataFrame({
        "dataset_id": ["CHEMBL521", "CHEMBL113"],
        "smi": ["CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
        "inchikey": ["HEFNNWSXXWATRW-UHFFFAOYSA-N", "RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
    })
    frame.attrs = {"n_rows_before_collapse": 2, "n_unparsed": 0}
    return frame


def test_write_report_refuses_to_overwrite(tmp_path):
    path = tmp_path / "kiba.json"
    audit.write_report({"dataset": "kiba"}, path)
    with pytest.raises(SystemExit, match="already exists"):
        audit.write_report({"dataset": "kiba"}, path)


def test_report_carries_the_committed_release_and_both_id_joins(monkeypatch):
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    report = audit.build_report("kiba", get_panel("jak"))
    assert report["committed_release"] == "ChEMBL_37"
    assert set(report["id_join"]) == {"n_matched_by_dataset_id", "n_matched_by_inchikey"}
    assert {row["population"] for row in report["populations"]} == set(overlap_mod.POPULATIONS)
