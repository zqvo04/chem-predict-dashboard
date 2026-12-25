"""The pinned Davis affinity matrix: one download, one digest, one restricted unpickle.

Every test here is offline. `external._download` is the single seam that touches the
network — `tests/conftest.py` fails any test that reaches the real `requests.get` — so
each test replaces it with a stub keyed by URL, and the matrix payload the stubs serve
is a pickle this test module makes itself.

**Why the payload is synthetic.** The real Davis `Y` exercises neither of the two
counting paths: all 68 ligands parse to an InChIKey and all 68 keys are distinct, so
`n_unparsed` and `n_collapsed` are both zero against it. A test that asserted them
against real bytes would pass while counting nothing. The stubs below therefore name
the salt-and-parent case and the unparseable case explicitly.

The row-order test is the one the plan's Review Focus 1 asks for, and it is also the
one real bytes cannot be borrowed for: it needs a ligand mapping whose parse order is
*not* its sorted order, and a `Y` whose every cell says which row it came from, so
that a reordering shows up as a wrong value rather than a right shape.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pytest

from src.data import davis_matrix, external
from src.standardize import inchikey_of

_SMILES = {"L1": "CCO", "L2": "c1ccccc1"}
_PROTEINS = {"SRC": "MSEQ", "ABL1": "MSEQ"}


def _stub(monkeypatch, smiles: dict, proteins: dict, matrix: np.ndarray) -> list[str]:
    """Replace the one seam, dispatching on URL. Returns the list of URLs asked for."""
    served = {
        davis_matrix.MATRIX_URL: pickle.dumps(matrix),
        external.SOURCES["davis"]["url"]: json.dumps(smiles).encode(),
        external.SOURCES["davis"]["protein_url"]: json.dumps(proteins).encode(),
    }
    calls: list[str] = []

    def _download(url: str) -> bytes:
        calls.append(url)
        return served[url]

    monkeypatch.setattr(external, "_download", _download)
    return calls


def _stub_frame(monkeypatch, tmp_path, *, smiles=None, proteins=None, kd=None):
    """A `matrix_frame` over a synthetic payload: every cell 100 nM unless `kd` says."""
    smiles = _SMILES if smiles is None else smiles
    proteins = _PROTEINS if proteins is None else proteins
    matrix = np.full((len(smiles), len(proteins)), 100.0)
    for (ligand, protein), value in (kd or {}).items():
        matrix[list(smiles).index(ligand), list(proteins).index(protein)] = value
    _stub(monkeypatch, smiles, proteins, matrix)
    return davis_matrix.matrix_frame(root=tmp_path)


def _build(monkeypatch, tmp_path, *, n_ligands: int, y_shape: tuple[int, int]):
    smiles = {f"L{i}": "CCO" for i in range(n_ligands)}
    proteins = {f"P{i}": "MSEQ" for i in range(y_shape[1])}
    _stub(monkeypatch, smiles, proteins, np.full(y_shape, 100.0))
    return davis_matrix.matrix_frame(root=tmp_path)


def test_floor_is_censored_and_pkd_is_five(monkeypatch, tmp_path):
    frame = _stub_frame(monkeypatch, tmp_path, kd={("L1", "SRC"): 10000.0})
    row = frame[(frame.dataset_id == "L1") & (frame.protein_key == "SRC")].iloc[0]
    assert row.is_censored
    assert row.pkd == 5.0
    assert frame.is_censored.dtype == np.dtype(bool)
    assert frame.pkd.dtype == np.dtype(float)


def test_measured_value_is_not_censored(monkeypatch, tmp_path):
    assert davis_matrix._pkd(49.0) == pytest.approx(7.309, abs=1e-3)
    frame = _stub_frame(monkeypatch, tmp_path, kd={("L1", "SRC"): 49.0})
    row = frame[(frame.dataset_id == "L1") & (frame.protein_key == "SRC")].iloc[0]
    assert not row.is_censored


def test_shape_mismatch_against_the_json_keys_refuses(monkeypatch, tmp_path):
    # Y claims 2 ligands, the ligand JSON has 3
    with pytest.raises(RuntimeError, match="does not match"):
        _build(monkeypatch, tmp_path, n_ligands=3, y_shape=(2, 1))


def test_the_refusal_names_both_counts(monkeypatch, tmp_path):
    """A bare "does not match" sends its reader back to the pickle to find out which."""
    with pytest.raises(RuntimeError, match=r"\(2, 1\).*3 ligands.*1 protein"):
        _build(monkeypatch, tmp_path, n_ligands=3, y_shape=(2, 1))


def test_unpickling_a_non_numpy_global_refuses():
    payload = pickle.dumps(os.getcwd)          # names the os module
    with pytest.raises(RuntimeError, match="refuses"):
        davis_matrix._loads(payload)


def test_unpickling_a_numpy_array_is_allowed():
    """The allowlist is three globals wide for a reason; narrower and nothing loads."""
    matrix = np.arange(6.0).reshape(2, 3)
    assert davis_matrix._loads(pickle.dumps(matrix)).tolist() == matrix.tolist()


def test_unparsed_ligands_are_counted_then_dropped(monkeypatch, tmp_path):
    frame = _stub_frame(
        monkeypatch, tmp_path, smiles={"L1": "c1ccccc1", "L2": "not-a-smiles"}
    )
    assert frame.attrs["n_unparsed"] == 1
    assert set(frame.dataset_id) == {"L1"}


def test_two_ids_one_inchikey_are_kept_as_rows_and_counted(monkeypatch, tmp_path):
    # a salt and its parent: one InChIKey, two Davis rows — the seal is row-level
    frame = _stub_frame(monkeypatch, tmp_path, smiles={"L1": "CCO", "L2": "CCO"})
    assert frame.attrs["n_collapsed"] == 1
    assert len(frame[frame.protein_key == "SRC"]) == 2


def test_identity_is_the_inchikey_of_the_rows_own_smiles(monkeypatch, tmp_path):
    """Identity is InChIKey, and the column has to be that key rather than any other."""
    frame = _stub_frame(monkeypatch, tmp_path)
    assert frame.inchikey.tolist() == [inchikey_of(smi) for smi in frame.smi]


def test_rows_follow_the_ligand_jsons_parse_order_not_a_sorted_one(
    monkeypatch, tmp_path
):
    """Review Focus 1: a shape assert catches 68-vs-3, never a reordering.

    The ids are PubChem CIDs as Davis gives them, and their parse order is not their
    sorted order — `"10"` sorts before `"9"`. Each row of `Y` carries its own row
    index as the affinity, so a frame built off a sorted or deduplicated index puts
    the wrong number against the wrong ligand instead of merely looking different.
    """
    smiles = {"9": "CCO", "10": "c1ccccc1", "7": "CCC"}
    assert list(smiles) != sorted(smiles)
    matrix = np.array([[100.0 * (row + 1)] for row in range(len(smiles))])
    _stub(monkeypatch, smiles, {"SRC": "MSEQ"}, matrix)

    frame = davis_matrix.matrix_frame(root=tmp_path)
    first = frame[frame.protein_key == "SRC"].sort_values("davis_row")
    assert first.dataset_id.tolist() == list(smiles)
    assert first.davis_row.tolist() == list(range(len(smiles)))
    assert first.kd_nm.tolist() == [100.0, 200.0, 300.0]


def test_the_only_network_call_is_externals_download(monkeypatch):
    # conftest's autouse guard already fails any unstubbed requests.get
    calls = _stub(monkeypatch, _SMILES, _PROTEINS, np.full((2, 2), 100.0))
    matrix, digest = davis_matrix.fetch_matrix()
    assert calls == [davis_matrix.MATRIX_URL]
    assert external.DEEPDTA_COMMIT in davis_matrix.MATRIX_URL
    assert matrix.shape == (2, 2)
    assert len(digest) == 64


def test_the_digest_is_of_the_served_bytes(monkeypatch):
    """Not of a re-serialisation: the seal's provenance is the bytes the URL gave."""
    import hashlib

    raw = pickle.dumps(np.full((2, 2), 100.0))
    monkeypatch.setattr(external, "_download", lambda url: raw)
    _, digest = davis_matrix.fetch_matrix()
    assert digest == hashlib.sha256(raw).hexdigest()


def test_the_frame_carries_the_digest_and_the_commit(monkeypatch, tmp_path):
    """The seal's manifest quotes these two, and one assignment is all that carries them."""
    import hashlib

    matrix = np.full((2, 2), 100.0)
    _stub(monkeypatch, _SMILES, _PROTEINS, matrix)
    frame = davis_matrix.matrix_frame(root=tmp_path)
    assert frame.attrs["sha256"] == hashlib.sha256(pickle.dumps(matrix)).hexdigest()
    assert frame.attrs["commit"] == external.DEEPDTA_COMMIT
