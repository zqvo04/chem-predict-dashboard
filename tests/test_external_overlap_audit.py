"""The overlap audit script: the report it builds and the overwrite it refuses.

Offline. `external.ligand_frame` and `external.target_matches` are the two things
here that would touch the network, and they are replaced by `_stub_frame` and
`_stub_matches` — the stubs carry the same three columns and two `attrs`, and one
key list per panel member, as the real calls, so what is exercised is the report the
script builds out of them, not a mock of the fetch. `tests/conftest.py` fails any
test that gets past a seam to the real `requests.get`, so a stub that stopped being
applied would be a failure here rather than a silent download.

The refusal test is the one with teeth. `.claude/hooks/asset_freeze.py` cannot see a
write made from inside a Python script (its own docstring says so), so for anything
written under `assets/` from this script the refusal has to live in the script: a
re-run that silently replaced a committed measurement is exactly the failure the
seal scripts exist to prevent, one directory over.
"""
from __future__ import annotations

from types import SimpleNamespace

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
    frame.attrs = {"n_rows_before_collapse": 2, "n_unparsed": 0,
                   "sha256": "0" * 64}
    return frame


def _stub_matches(name: str, panel_ids, root=None) -> tuple[dict[str, list[str]], str]:
    """Stand-in for `external.target_matches`: one key list per member, shape only.

    Which members come back matched is this stub's invention — the JAK members, each
    against a construct-shaped key so the report has a present target whose evidence
    is a construct and an absent one — and says nothing about what either dataset
    contains. The real answer is a protein-list fetch.
    """
    return ({member: ([f"{member}(JH1domain-catalytic)"] if member.startswith("JAK")
                      else []) for member in panel_ids}, "1" * 64)


def test_write_report_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_dirty_paths", list)
    path = tmp_path / "kiba.json"
    audit.write_report({"dataset": "kiba"}, path)
    with pytest.raises(SystemExit, match="already exists"):
        audit.write_report({"dataset": "kiba"}, path)


def test_write_report_refuses_a_dirty_tree(tmp_path, monkeypatch):
    """`code_version` is HEAD at run time, so a dirty tree makes the report lie.

    The two-commit order — code, then regenerate, then artifact — was kept by hand
    once. This is what keeps it when nobody remembers: committing first becomes the
    only way to produce a report at all, and the refusal names what is uncommitted
    rather than writing a file that records its own untrustworthiness.
    """
    monkeypatch.setattr(audit, "_dirty_paths", lambda: [" M src/data/external.py"])
    path = tmp_path / "kiba.json"
    with pytest.raises(SystemExit, match="src/data/external.py"):
        audit.write_report({"dataset": "kiba"}, path)
    assert not path.exists()


def test_the_dirty_check_ignores_the_reports_it_is_about_to_write(monkeypatch):
    """Regenerating *is* what makes `assets/overlap/` dirty, so it cannot count.

    Deleting the old report, and on the second dataset having just rewritten the
    first one, would otherwise refuse every regeneration there is.
    """
    porcelain = " M src/data/external.py\n D assets/overlap/davis.json\n?? assets/overlap/\n"
    monkeypatch.setattr(
        audit.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=porcelain, returncode=0))
    assert audit._dirty_paths() == [" M src/data/external.py"]


def test_report_carries_the_committed_release_and_both_id_joins(monkeypatch):
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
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
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
    monkeypatch.setattr(audit.db, "exists", lambda path=None: False)
    report = audit.build_report("kiba", get_panel("jak"))

    assert report["id_join"] == {"n_matched_by_dataset_id": None,
                                 "n_matched_by_inchikey": None}
    assert "store absent" in report["id_join_note"]


def _stub_session(n_ids: int):
    """Stand-in for `db.session`: the three reads `_id_join` makes, nothing else.

    `data/chem.duckdb` is gitignored (it rebuilds from the committed evidence export),
    so a test that lets the store-present branch open it for real passes only where an
    earlier run happened to leave one behind, and fails on a fresh clone. The store is
    a seam like the two fetches above, and it is stubbed like them.
    """
    class _Con:
        def execute(self, sql: str):
            if "count(mol_chembl_id)" in sql:
                return SimpleNamespace(fetchone=lambda: (n_ids,))
            return SimpleNamespace(fetchall=list)

    class _Session:
        def __enter__(self):
            return _Con()

        def __exit__(self, *exc):
            return False

    return lambda *a, **k: _Session()


def test_davis_states_its_id_kind_whatever_the_store_holds(monkeypatch):
    """Davis's ids are PubChem CIDs, so its id-level match is 0 by construction.

    The plan requires the script to *state* that rather than omit the row, and the
    statement has to survive every branch of the store check — it was at one point
    emitted only on the branch where the store carries non-null ChEMBL ids, which is
    a branch this repo's store has never had. All three are walked through `_id_join`
    itself, which is where the branching lives: store absent, store present with an
    all-NULL `mol_chembl_id` column (what this repo's own export holds), and store
    present with ids in it. The report is then built once, because the statement has
    to reach the artifact and not only the helper.
    """
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
    for store_present, n_ids in ((False, 0), (True, 0), (True, 2)):
        monkeypatch.setattr(audit.db, "exists", lambda path=None, p=store_present: p)
        monkeypatch.setattr(audit.db, "session", _stub_session(n_ids))
        _, note = audit._id_join("davis", _stub_frame("davis"))
        assert note.startswith("davis ids are pubchem_cid, not ChEMBL ids")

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
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
    davis = audit._targets_block("davis")
    kiba = audit._targets_block("kiba")

    assert set(davis["coverage"]) == {"JAK1", "JAK2", "JAK3",
                                      "PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"}
    assert (davis["n_covered"], davis["n_members"]) == (3, 7)
    assert davis["panel_ids"]["JAK1"] == "CHEMBL2835"
    assert "absence from the dataset" in davis["target_coverage_note"]
    assert "not proof of absence" in kiba["target_coverage_note"]


def test_every_true_carries_the_keys_it_stands_on(monkeypatch):
    """A boolean whose evidence is not in the artifact is a claim nobody can check.

    Davis holds JAK2 and JAK3 only as single-domain constructs, so "present" there is
    a narrower fact than it looks and the reader must be able to see which keys each
    true rests on without re-fetching the protein list.
    """
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
    block = audit._targets_block("davis")

    assert block["matched_keys"]["JAK2"] == ["JAK2(JH1domain-catalytic)"]
    assert block["matched_keys"]["PIK3CA"] == []
    assert set(block["matched_keys"]) == set(block["coverage"])
    assert all(bool(block["matched_keys"][m]) == seen
               for m, seen in block["coverage"].items())
    assert "matched_keys" in block["target_coverage_note"]


def test_two_panels_sharing_a_member_name_refuse_rather_than_merge(monkeypatch):
    """Last-wins would answer for one panel's member while counting both.

    The block merges every registered panel's members into one mapping keyed by name,
    which is right while the panels are disjoint and silently lossy the day a third
    panel reuses a name: `n_members` would undercount the targets the block claims to
    have answered for, and one panel's member would carry the other's id.
    """
    collide = {"a": SimpleNamespace(members=(("JAK1", "CHEMBL2835"),)),
               "b": SimpleNamespace(members=(("JAK1", "CHEMBL9999"),))}
    monkeypatch.setattr(audit, "PANELS", collide)
    monkeypatch.setattr(
        audit.external, "target_matches",
        lambda *a, **k: pytest.fail("matched before noticing the collision"))

    with pytest.raises(SystemExit, match="share a member name"):
        audit._targets_block("davis")


def test_the_dirty_check_anchors_on_the_path_not_on_the_line(monkeypatch):
    """A substring test drops lines it has no business dropping.

    Both of these contain `assets/overlap/` and neither is a report: a rename whose
    source side is a report but whose destination is not, and a path that merely has
    the directory inside it. Dropping either leaves a dirty file that the report would
    then be stamped over, which is the one thing the refusal exists to stop.
    """
    porcelain = ("R  assets/overlap/davis.json -> docs/davis.json\n"
                 " M docs/assets/overlap/notes.md\n"
                 "R  assets/overlap/davis.json -> assets/overlap/old.json\n"
                 " M assets/overlap/kiba.json\n")
    monkeypatch.setattr(
        audit.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=porcelain, returncode=0))
    assert audit._dirty_paths() == [
        "R  assets/overlap/davis.json -> docs/davis.json",
        " M docs/assets/overlap/notes.md",
    ]


def test_report_names_the_external_bytes_by_commit_and_digest(monkeypatch):
    """`master` moves, so a URL alone does not name the population a number came from.

    The committed half of this report already meets the CLAUDE.md §5 test — release,
    committed parquet, named seal script. The external half did not: the commit and
    the two payload digests are what make it checkable, and the commit is its own
    field so a reader does not have to parse it out of a path.
    """
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    monkeypatch.setattr(audit.external, "target_matches", _stub_matches)
    # The populations are not what this test is about, and re-keying the 38,594-row
    # library for a field that never touches it is minutes of RDKit per run.
    monkeypatch.setattr(audit, "_population_row",
                        lambda name, keys, panel: {"population": name})
    report = audit.build_report("davis", get_panel("jak"))

    assert report["source_commit"] == audit.external.DEEPDTA_COMMIT
    assert report["source_commit"] in report["source_url"]
    assert report["source_sha256"] == _stub_frame("davis").attrs["sha256"]
    assert report["targets"]["protein_sha256"] == _stub_matches("davis", {})[1]


def test_every_population_row_publishes_the_raw_key_figures(monkeypatch):
    """`KeySet.raw` is computed for every row of every population; it has to be read.

    The committed SMILES are ~0.5 % un-standardised, so the raw-derived and
    standardised-derived keys disagree and which overlaps more is a finding about
    provenance. Publishing neither left half the engine's work producing a value only
    the tests could see. The matching still goes through `standardised` —
    tests/test_overlap.py pins that, and this row is about the unused half.
    """
    # One real population, not a whole report: `sealed_negatives` is 744 committed
    # rows against the library's 38,594, and the row is built by the same function
    # for every population in the report.
    row = audit._population_row("sealed_negatives", {"HEFNNWSXXWATRW-UHFFFAOYSA-N"},
                                get_panel("jak"))

    assert row["n_population_raw"] > 0
    assert row["n_overlap_full_raw"] == 0        # ibuprofen is not a sealed negative
    assert {"n_population_raw", "n_overlap_full_raw"} <= set(row)
