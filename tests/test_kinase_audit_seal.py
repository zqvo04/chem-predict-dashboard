"""The Davis kinase audit seal: the column table, the undeducted 68 rows, two refusals.

**Everything that checks the seal itself is offline**, and reads the committed parquet
under `assets/kinase_audit/`: all thirteen row counts, all thirteen censored counts
against design §7's table, the floor and the literal assay. That is the half CLAUDE.md
§5 asks for — the committed check a reader can name — and it has to hold on a fresh
clone with no network and no cache, because the manifest's digests are of the
*upstream* payload and bind nothing about the parquet.

Two groups are deliberately live, and both **supplement** the offline tests rather than
standing in for them:

- `matrix_frame()` under `live_network`: `fetch_matrix` has no cache by design (its
  module docstring says why), and a stub would delete the test — 68 rows and SRC's 31
  censored cells are assertions about the *pinned bytes*, which no stub can make.
- the same for the protein keys against the real mapping. Its offline twin stubs
  `external._download` with a mapping that carries the decoys the real one does
  (mutants, phospho forms, the JH2 pseudokinase, `FLT1`), because key uniqueness is
  the one check standing between this seal and a different protein, so it is the last
  thing that may be skippable.

Every test here that touches the fetchers passes `root=tmp_path`. `data/external/` is
gitignored (`.gitignore:17`), and a test that let a fetch use the default root would
*plant* that cache on its first run — after which it reads a file nothing pins, on a
tree that no longer looks like a fresh clone.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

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


def _src_seal(root):
    """`build_seal` over the pinned payload, or a skip if the host is unreachable.

    `root` is a tmp_path: with the default root these tests write the repository's
    gitignored fetcher cache under `data/external/davis/`, which both plants an
    unpinned file and makes the module docstring's claim about a fresh clone false
    after the first run.

    An `HTTPError` is **not** caught. A 404 at a pinned-commit URL means the payload
    moved, which is a finding about this seal's provenance; reporting it as
    "unreachable, skipped" would file the finding under the one outcome nobody reads.
    """
    try:
        frame = davis_matrix.matrix_frame(root=root)
    except requests.HTTPError:                           # pragma: no cover - network
        raise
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


# A protein mapping shaped like the real one: every design §5a key once, and beside
# them the decoys the real Davis list carries — ABL1's mutants and phospho forms (14
# keys in all upstream), MET's variants (3), the JH2 pseudokinase JAK1 column design
# §5a excludes, and `FLT1`, which is VEGFR1 and not VEGFR2. A bare `JAK1`/`JAK2`/`JAK3`
# is absent here exactly as it is upstream, which is what forces the JH1 construct.
_PROTEIN_DECOYS = [
    "ABL1(T315I)", "ABL1(F317I)-nonphosphorylated", "ABL1-phosphorylated",
    "MET(M1250T)", "MET(Y1235D)", "FLT1", "FLT3", "p38-beta", "p38-gamma",
    "JAK1(JH2domain-pseudokinase)", "AURKB", "AURKC", "GSK3A", "PIM2", "PIM3",
    "SRMS", "BTK(fake-decoy)", "ALK(C1156Y)", "VEGFR2-phosphorylated",
]


def _stub_proteins(monkeypatch) -> None:
    """Serve a Davis-shaped protein mapping through the one network seam."""
    payload = {key: "MSEQ" for key
               in [*COLUMNS_EXPECTED.values(), *_PROTEIN_DECOYS]}
    monkeypatch.setattr(
        external, "_download", lambda url: json.dumps(payload).encode())


def test_each_column_exists_exactly_once_in_the_protein_keys(monkeypatch, tmp_path):
    """The column table against a Davis-shaped mapping, offline, `root=tmp_path` so no
    run of this test reads or writes the repository's gitignored fetcher cache.

    What this half can prove is narrower than its name suggests: `_stub_proteins`
    builds its payload as a dict comprehension, so `keys.count(col) == 1` holds by
    dict semantics whatever the stub lists, and the decoys are inert here. Offline this
    fails only if two copies of the column table disagree — that `seal.COLUMNS` and
    `COLUMNS_EXPECTED` agree is `test_the_column_table_is_the_authority_not_a_derivation`
    already — and if a column were missing from the stub's own list. **The real guard
    on key uniqueness is the `live_network` twin below**, which asks the pinned bytes.
    """
    _stub_proteins(monkeypatch)
    keys = list(external.fetch_proteins("davis", root=tmp_path)[0])
    for col in seal.COLUMNS.values():
        assert keys.count(col) == 1


@pytest.mark.live_network
def test_each_column_exists_exactly_once_in_the_real_protein_keys(tmp_path):
    """The same claim against the pinned bytes, which the stub above cannot make.

    Supplements the offline test rather than replacing it: `data/external/` is
    gitignored, so this is the only test here that can need a network, and it skips
    itself rather than failing when the host is unreachable.
    """
    try:
        keys = list(external.fetch_proteins("davis", root=tmp_path)[0])
    except (requests.RequestException, OSError) as err:  # pragma: no cover - network
        pytest.skip(f"the pinned DeepDTA payload is unreachable: {err}")
    for col in seal.COLUMNS.values():
        assert keys.count(col) == 1
    for bare in ("JAK1", "JAK2", "JAK3"):
        assert bare not in keys


@pytest.mark.live_network
def test_the_seal_is_all_68_rows_undeducted(tmp_path):
    frame = _src_seal(tmp_path)
    assert len(frame) == 68
    assert frame.assay.unique().tolist() == ["Kd"]


@pytest.mark.live_network
def test_censored_rows_are_the_floor_and_carry_pkd_five(tmp_path):
    frame = _src_seal(tmp_path)
    cens = frame[frame.is_censored]
    assert len(cens) == 31
    assert (cens.kd_nm == 10000.0).all() and (cens.pkd == 5.0).all()


# The supply table the seal is checked against. Censored means the 10,000 nM no-binding
# floor; the measured count is 68 minus it. Since commit 80a30ef design §7 tables all
# thirteen, but the two halves do not have the same provenance: the ten kinases come
# from the design-time feasibility check, and the three JAK rows from a pre-flight
# measurement of the pinned payload (§17g's last row says so).
CENSORED_EXPECTED = {
    "SRC": 31, "p38a": 58, "ABL1": 27, "VEGFR2": 35, "BTK": 45, "AURKA": 49,
    "MET": 38, "ALK": 40, "PIM1": 57, "GSK3B": 53,
    "JAK1": 49, "JAK2": 41, "JAK3": 36}


@pytest.mark.parametrize("target", sorted(COLUMNS_EXPECTED))
def test_every_committed_seal_is_68_undeducted_rows_of_one_davis_column(target):
    """Offline, over the committed parquet — the check a reader can name.

    The manifest's digests are of the upstream payload, so nothing in it binds the
    parquet; without this, a seal built from the wrong column, or one whose floor was
    edited, passes an offline run. One read per target, all thirteen.
    """
    rows = pd.read_parquet(seal.REPORT_DIR / f"{target}.parquet")
    assert len(rows) == 68
    assert rows["inchikey"].nunique() == 68
    assert rows["target"].unique().tolist() == [target]
    assert rows["davis_column"].unique().tolist() == [COLUMNS_EXPECTED[target]]
    assert rows["assay"].unique().tolist() == ["Kd"]
    assert sorted(rows["davis_row"]) == list(range(68))


@pytest.mark.parametrize("target", sorted(CENSORED_EXPECTED))
def test_every_committed_seal_matches_the_section_7_supply_table(target):
    """The censored count, and that every censored cell is the floor at pKd 5.0."""
    rows = pd.read_parquet(seal.REPORT_DIR / f"{target}.parquet")
    cens = rows[rows.is_censored]
    assert len(cens) == CENSORED_EXPECTED[target]
    assert len(rows) - len(cens) == 68 - CENSORED_EXPECTED[target]
    assert (cens.kd_nm == 10000.0).all() and (cens.pkd == 5.0).all()
    measured = rows[~rows.is_censored]
    assert (measured.kd_nm < 10000.0).all() and (measured.pkd > 5.0).all()


def test_the_ten_kinases_sum_to_the_section_7_total():
    """433 censored of 680 cells. The sum is in design §7 and in the plan's own table,
    so it is checked as a sum rather than left to thirteen separate reads."""
    kinases = [t for t in CENSORED_EXPECTED if not t.startswith("JAK")]
    total = sum(
        int(pd.read_parquet(seal.REPORT_DIR / f"{t}.parquet").is_censored.sum())
        for t in kinases)
    assert len(kinases) == 10
    assert total == 433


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


def test_the_dirty_check_ignores_the_seals_it_is_about_to_write(monkeypatch):
    """Writing *is* what makes `assets/kinase_audit/` dirty, so it cannot count.

    The thirteenth target would otherwise be refused on account of the first twelve.
    Copied from `tests/test_external_overlap_audit.py` with the directory changed —
    same parser, same trap.
    """
    porcelain = (" M src/data/external.py\n"
                 " D assets/kinase_audit/SRC.parquet\n"
                 "?? assets/kinase_audit/\n")
    monkeypatch.setattr(
        seal.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=porcelain, returncode=0))
    assert seal._dirty_paths() == [" M src/data/external.py"]


def test_the_dirty_check_anchors_on_the_path_not_on_the_line(monkeypatch):
    """A substring test drops lines it has no business dropping.

    All four below contain `assets/kinase_audit/` and the first two are not seals: a
    rename whose source side is a seal but whose destination is not, and a path that
    merely has the directory inside it. Dropping either leaves a dirty file the seal
    would then be stamped over while claiming a `code_version` that did not produce
    it — the one thing the refusal exists to stop.
    """
    porcelain = ("R  assets/kinase_audit/SRC.parquet -> docs/SRC.parquet\n"
                 " M docs/assets/kinase_audit/notes.md\n"
                 "R  assets/kinase_audit/SRC.parquet -> assets/kinase_audit/old.parquet\n"
                 " M assets/kinase_audit/manifest.json\n")
    monkeypatch.setattr(
        seal.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=porcelain, returncode=0))
    assert seal._dirty_paths() == [
        "R  assets/kinase_audit/SRC.parquet -> docs/SRC.parquet",
        " M docs/assets/kinase_audit/notes.md",
    ]


def test_refuses_a_seal_short_of_the_68_ligands(monkeypatch, tmp_path):
    """A ligand dropped for an unparseable SMILES would otherwise seal 67 rows, and
    say so only in the manifest and on stdout, which nobody rereads."""
    rows = [
        {"inchikey": f"KEY{i}", "dataset_id": str(i), "davis_row": i,
         "protein_key": column, "kd_nm": 100.0, "pkd": 7.0, "is_censored": False,
         "smi": "CCO"}
        for i in range(67) for column in COLUMNS_EXPECTED.values()]
    frame = pd.DataFrame(rows)
    frame.attrs = {"sha256": "x", "n_unparsed": 1, "n_collapsed": 0, "commit": "c"}

    monkeypatch.setattr(seal, "REPORT_DIR", tmp_path / "kinase_audit")
    monkeypatch.setattr(seal, "_dirty_paths", list)
    monkeypatch.setattr(seal.davis_matrix, "matrix_frame", lambda: frame)
    monkeypatch.setattr(seal.external, "fetch_ligands",
                        lambda name: ({}, seal.EXPECTED_SHA256["ligands"]))
    monkeypatch.setattr(seal.external, "fetch_proteins",
                        lambda name: ({}, seal.EXPECTED_SHA256["proteins"]))

    with pytest.raises(SystemExit, match="68"):
        seal.main()
    assert not (tmp_path / "kinase_audit").exists()


def test_manifest_records_the_rule_not_the_deducted_counts():
    m = json.loads((seal.REPORT_DIR / "manifest.json").read_text())
    assert m["commit"] == external.DEEPDTA_COMMIT
    assert set(m["sha256"]) == {"ligands", "proteins", "matrix"}
    assert m["columns"] == COLUMNS_EXPECTED
    assert "skeleton" in m["subtraction_rule"]
    assert "n_after_subtraction" not in m


def test_the_pinned_digests_are_the_ones_the_committed_manifest_stamps():
    """`EXPECTED_SHA256` is only a guard if it is the committed seal's own digests."""
    m = json.loads((seal.REPORT_DIR / "manifest.json").read_text())
    assert {k: m["sha256"][k] for k in seal.EXPECTED_SHA256} == seal.EXPECTED_SHA256


def test_refuses_a_payload_whose_digest_is_not_the_pinned_one(monkeypatch, tmp_path):
    """A later seal must not stamp a digest a gitignored cache asserts about itself.

    `fetch_ligands`/`fetch_proteins` read `data/external/davis/*.json` once it exists,
    and `external._cached_payload` returns the digest stored in that envelope rather
    than recomputing it, so without this refusal the manifest's provenance stamp could
    come from the cache it is supposed to vouch for.
    """
    monkeypatch.setattr(seal, "REPORT_DIR", tmp_path / "kinase_audit")
    monkeypatch.setattr(seal, "_dirty_paths", list)
    monkeypatch.setattr(seal.davis_matrix, "matrix_frame", lambda: pd.DataFrame())
    monkeypatch.setattr(seal.external, "fetch_ligands",
                        lambda name: ({}, seal.EXPECTED_SHA256["ligands"]))
    monkeypatch.setattr(seal.external, "fetch_proteins", lambda name: ({}, "0" * 64))

    with pytest.raises(SystemExit, match="sha256"):
        seal.main()
    assert not (tmp_path / "kinase_audit").exists()
