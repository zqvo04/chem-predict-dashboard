"""The external ligand lists: fetch, cache, and collapse to molecules.

Every test here is offline. `external._download` is the single seam that touches
the network, and every test replaces it with `monkeypatch.setattr` — the suite
must pass with no network at all, so there is deliberately no test that hits the
real DeepDTA URLs, not even a slow one.

The two assertions the plan pinned here: the external set carries its own
duplicates (a salt and its parent are two ChEMBL ids and one molecule, so
collapsing before any join is what makes a count mean molecules rather than
rows), and an empty payload must raise rather than report an empty set — zero
overlap is the most consequential finding this plan can emit and it must be
impossible to produce it by not having the data.
"""
import pytest

from src.data import external


def test_external_rows_collapse_to_unique_inchikeys(tmp_path, monkeypatch):
    payload = {"CHEMBL1": "CC(=O)O", "CHEMBL2": "CC(=O)O.[Na+]", "CHEMBL3": "nonsense"}
    monkeypatch.setattr(external, "_download", lambda url: payload)
    frame = external.ligand_frame("kiba", root=tmp_path)
    assert len(frame) == 1                                  # salt and parent are one molecule
    assert frame.attrs["n_rows_before_collapse"] == 2
    assert frame.attrs["n_unparsed"] == 1


def test_empty_payload_raises_rather_than_returning_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "_download", lambda url: {})
    with pytest.raises(RuntimeError, match="empty"):
        external.fetch_ligands("davis", root=tmp_path)


def test_cache_hit_does_not_download(tmp_path, monkeypatch):
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"1": "CCO"}')
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    assert external.fetch_ligands("davis", root=tmp_path) == {"1": "CCO"}
