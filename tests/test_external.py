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
import hashlib
import json

import pytest

from src.data import external


def _served(payload: dict) -> bytes:
    """What `_download` now returns: the raw bytes a URL served, not a parsed dict.

    The seam moved to bytes so the digest can be taken of what was served, before
    any parse. Every stub therefore hands back bytes, and the digest a test expects
    is `sha256` of exactly these.
    """
    return json.dumps(payload).encode()


def _envelope(payload: dict) -> str:
    """A cache file as this module writes one: the digest beside the payload."""
    raw = _served(payload)
    return json.dumps({"sha256": hashlib.sha256(raw).hexdigest(),
                       "payload": json.loads(raw)})


def test_external_rows_collapse_to_unique_inchikeys(tmp_path, monkeypatch):
    payload = {"CHEMBL1": "CC(=O)O", "CHEMBL2": "CC(=O)O.[Na+]", "CHEMBL3": "nonsense"}
    monkeypatch.setattr(external, "_download", lambda url: _served(payload))
    frame = external.ligand_frame("kiba", root=tmp_path)
    assert len(frame) == 1                                  # salt and parent are one molecule
    assert frame.attrs["n_rows_before_collapse"] == 2
    assert frame.attrs["n_unparsed"] == 1


def test_empty_payload_raises_rather_than_returning_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "_download", lambda url: _served({}))
    with pytest.raises(RuntimeError, match="empty"):
        external.fetch_ligands("davis", root=tmp_path)


def test_empty_cache_raises_like_an_empty_download(tmp_path, monkeypatch):
    """The refusal has to be true of the disk as well as of the network.

    A cache holding `{}` is valid JSON, so without this the empty set walks in by the
    other door and `ligand_frame` yields a zero-row frame — a zero overlap produced by
    not having the data, which is the one result this module may not produce quietly.
    """
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match="empty"):
        external.fetch_ligands("davis", root=tmp_path)


def test_corrupt_cache_raises_naming_the_path(tmp_path, monkeypatch):
    """An interrupted write leaves a truncated file; the refusal must say which file."""
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"1": "CC')
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match=str(path)):
        external.fetch_ligands("davis", root=tmp_path)


def test_undecodable_cache_raises_naming_the_path(tmp_path, monkeypatch):
    """Not every corrupt cache is still UTF-8.

    A truncated `json.dumps` always decodes, so the JSON-parse refusal alone leaves a
    file corrupted into non-UTF-8 bytes raising a bare UnicodeDecodeError that names
    neither the dataset nor the file. Same corruption to the caller, same refusal.
    """
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe\x00not json")
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match=str(path)):
        external.fetch_ligands("davis", root=tmp_path)


def test_unknown_dataset_raises(tmp_path):
    with pytest.raises(RuntimeError, match="unknown"):
        external.fetch_ligands("bindingdb", root=tmp_path)


def test_cache_hit_does_not_download(tmp_path, monkeypatch):
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text(_envelope({"1": "CCO"}))
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    payload, digest = external.fetch_ligands("davis", root=tmp_path)
    assert payload == {"1": "CCO"}
    assert digest == hashlib.sha256(_served({"1": "CCO"})).hexdigest()


def test_target_coverage_reports_every_panel_member(tmp_path, monkeypatch):
    """One boolean per panel member, including the members that are absent.

    `root=tmp_path` is not in the plan's sketch and is the difference between a
    hermetic test and one that reads whatever `data/external/davis/proteins.json`
    the audit last cached — Davis really does contain JAK1 *and* JAK2, so the
    sketch as written passes before the audit has ever run and fails afterwards.
    """
    monkeypatch.setattr(
        external, "_download", lambda url: _served({"JAK1": "SEQ", "ABL1": "SEQ"}))
    out = external.target_coverage(
        "davis", {"JAK1": "CHEMBL2835", "JAK2": "CHEMBL2971"}, root=tmp_path)
    assert out == {"JAK1": True, "JAK2": False}


def test_target_coverage_matches_case_insensitively(tmp_path, monkeypatch):
    """Protein lists are not spelled in one case; a case miss would read as absence."""
    monkeypatch.setattr(external, "_download", lambda url: _served({"jak1": "SEQ"}))
    out = external.target_coverage("davis", {"JAK1": "CHEMBL2835"}, root=tmp_path)
    assert out == {"JAK1": True}


def test_empty_protein_payload_raises_rather_than_reporting_absence(tmp_path, monkeypatch):
    """An empty protein list makes every target read 'absent' — the same false
    negative the ligand path already refuses, and the one that would wrongly rule
    out injecting the external matrix for every target at once."""
    monkeypatch.setattr(external, "_download", lambda url: _served({}))
    with pytest.raises(RuntimeError, match="empty"):
        external.fetch_proteins("davis", root=tmp_path)


def test_target_coverage_sees_through_a_construct_annotation(tmp_path, monkeypatch):
    """Davis spells its keys `JAK1(JH1domain-catalytic)`, never a bare `JAK1`.

    Measured, not supposed: the real Davis list holds JAK1, JAK2 and JAK3 only under
    domain-annotated keys, so an exact-key match reported all three absent from the
    one dataset D1 would use for the JAK panel. That is a false negative on this
    measurement's headline question, and the committed report would have carried it.
    """
    payload = {"JAK1(JH1domain-catalytic)": "SEQ", "ABL1(F317I)p": "SEQ"}
    monkeypatch.setattr(external, "_download", lambda url: _served(payload))
    out = external.target_coverage(
        "davis", {"JAK1": "CHEMBL2835", "JAK2": "CHEMBL2971"}, root=tmp_path)
    assert out == {"JAK1": True, "JAK2": False}


def test_target_matches_lists_the_keys_behind_each_result(tmp_path, monkeypatch):
    """The evidence, not just the verdict: which keys matched, and nothing near-missing.

    Both halves are real. Davis holds JAK1 only as two domain constructs, so a bare
    `true` understates how narrow "present" is; and its list also holds PIK3C2B, which
    folds to `pik3c2b` and must never answer for PIK3CB — the comparison after the
    annotation is dropped is equality, not a prefix test.
    """
    payload = {"JAK1(JH1domain-catalytic)": "SEQ", "JAK1(JH2domain-pseudokinase)": "SEQ",
               "PIK3C2B": "SEQ"}
    monkeypatch.setattr(external, "_download", lambda url: _served(payload))
    out, digest = external.target_matches(
        "davis", {"JAK1": "CHEMBL2835", "PIK3CB": "CHEMBL3145"}, root=tmp_path)
    assert digest == hashlib.sha256(_served(payload)).hexdigest()
    assert out == {"JAK1": ["JAK1(JH1domain-catalytic)",
                            "JAK1(JH2domain-pseudokinase)"],
                   "PIK3CB": []}


def test_the_reported_digest_is_of_the_served_bytes_not_of_the_cache(tmp_path, monkeypatch):
    """The one ordering that makes the digest reproducible from the URL.

    Measured, not supposed: the real Davis ligand file ends in a newline and the
    cache write-back is `json.dumps`, which does not reproduce it — 5,306 bytes
    served against 5,305 cached. A digest taken of the cache would therefore record a
    number no reader can get from the pinned URL, while the two payloads parse to the
    same data. So the download digests the served bytes, stores that digest in the
    cache beside the payload, and the second run reports the same number as the first.
    """
    served = b'{"1": "CCO"}\n'                       # the trailing newline is the point
    monkeypatch.setattr(external, "_download", lambda url: served)
    first = external.fetch_ligands("davis", root=tmp_path)[1]
    assert first == hashlib.sha256(served).hexdigest()

    cache = tmp_path / "data" / "external" / "davis" / "ligands.json"
    assert cache.read_bytes() != served               # the cache really is re-serialised
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    assert external.fetch_ligands("davis", root=tmp_path)[1] == first


def test_a_cache_without_a_digest_refuses_rather_than_reporting_none(tmp_path, monkeypatch):
    """A cache written before the digest existed is not a cache this module may use.

    Reporting "no digest" for the population every published number rests on is the
    defect the field was added to close, so the pre-digest envelope is a refusal that
    names the path and says to re-fetch — not a silent `None` in the report.
    """
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"1": "CCO"}')
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match=str(path)):
        external.fetch_ligands("davis", root=tmp_path)


def test_every_source_url_is_pinned_to_the_recorded_commit():
    """`master` moves; a report that named it would rest on bytes nothing pins.

    Both URLs of both datasets, and the commit each entry records, have to be the one
    commit — a half-pinned pair is the defect with one of its two halves fixed.
    """
    for name, source in external.SOURCES.items():
        assert source["commit"] == external.DEEPDTA_COMMIT, name
        for field in ("url", "protein_url"):
            assert external.DEEPDTA_COMMIT in source[field], (name, field)
            assert "/master/" not in source[field], (name, field)
