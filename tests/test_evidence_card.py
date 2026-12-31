"""E1 근거 카드 — 조회 · 측정 행 · 회상 · 렌더.

설계: docs/superpowers/specs/2026-12-31-e1-evidence-card-design.md
"""
import pandas as pd
import pytest

from src import evidence
from src.panels import get_panel

PANEL = get_panel("jak")
# assets/jak/JAK1.parquet 행 9. 실제 학습 분자다 (pchembl 6.915, n_meas 4).
TRAIN_SMI = "Cc1[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c(C)c1C(=O)NC[C@H](O)CN1CCOCC1"


def test_neighbours_returns_k_rows_with_identity():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    assert ev.unavailable is None
    assert len(ev.neighbours) == 3
    first = ev.neighbours[0]
    assert first.similarity == pytest.approx(1.0)
    assert len(first.inchikey) == 27 and first.inchikey[14] == "-"
    assert first.train_pchembl == pytest.approx(6.915)
    assert first.n_meas == 4


def test_neighbours_are_sorted_by_descending_similarity():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    sims = [n.similarity for n in ev.neighbours]
    assert sims == sorted(sims, reverse=True)


def test_misaligned_assets_give_the_empty_state_not_an_exception(monkeypatch):
    short = evidence.panel_data.build_isoform_dataset(PANEL, "JAK1").iloc[:5]
    monkeypatch.setattr(evidence.panel_data, "build_isoform_dataset",
                        lambda *a, **k: short)
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    assert ev.neighbours == ()
    assert ev.unavailable == evidence.UNAVAILABLE_MISALIGNED


def test_unparsable_smiles_gives_the_empty_state():
    ev = evidence.neighbours("not a molecule", "JAK1", PANEL)
    assert ev.neighbours == () and ev.unavailable is not None


def test_fragment_input_is_deterministic_and_does_not_crash():
    # Review Focus 1: an input whose fingerprint shares almost no bits makes every
    # similarity ~0, so ties decide the order. Two calls must agree.
    a = evidence.neighbours("C", "JAK1", PANEL)
    b = evidence.neighbours("C", "JAK1", PANEL)
    assert [n.inchikey for n in a.neighbours] == [n.inchikey for n in b.neighbours]
    assert a.neighbours[0].similarity <= 0.2


def test_release_comes_from_the_manifest():
    assert evidence.evidence_release(PANEL) == "chembl_37"


def test_every_measurement_carries_the_six_G17_fields():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    rows = [m for n in ev.neighbours for m in n.measurements]
    assert rows, "the training molecule's own target must have rows"
    for m in rows:
        assert m.inchikey and m.standard_type and m.assay_chembl_id
        assert m.assay_type in {"B", "F", "A", "T", None}


def test_a_missing_year_is_said_not_blank():
    m = evidence.Measurement(inchikey="X", standard_type="IC50", standard_relation="=",
                             standard_value=12.0, standard_units="nM", pchembl_value=7.92,
                             assay_type="B", assay_chembl_id="CHEMBL1",
                             document_chembl_id=None, document_year=None)
    assert evidence.format_year(m) == "year not recorded"


def test_a_missing_relation_is_not_rendered_as_equals():
    m = evidence.Measurement(inchikey="X", standard_type="IC50", standard_relation=None,
                             standard_value=450.0, standard_units=None, pchembl_value=None,
                             assay_type="B", assay_chembl_id="CHEMBL1",
                             document_chembl_id=None, document_year=2015)
    rendered = evidence.format_value(m)
    assert "=" not in rendered
    assert "not reported" in rendered
    assert evidence.format_pchembl(m) == "pChEMBL not reported"


def test_censored_values_keep_their_relation_and_units_verbatim():
    m = evidence.Measurement(inchikey="X", standard_type="Ki", standard_relation=">",
                             standard_value=100.0, standard_units="10^2 uM",
                             pchembl_value=None, assay_type="B", assay_chembl_id="CHEMBL1",
                             document_chembl_id="CHEMBL2", document_year=2015)
    rendered = evidence.format_value(m)
    assert rendered.startswith(">")
    assert "10^2 uM" in rendered          # no conversion to nM


def test_measurements_are_scoped_to_one_target():
    ev1 = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    key = ev1.neighbours[0].inchikey
    rows1, _ = evidence.measurements(key, PANEL.chembl_ids["JAK1"], PANEL)
    rows2, _ = evidence.measurements(key, PANEL.chembl_ids["JAK2"], PANEL)
    assert {m.assay_chembl_id for m in rows1}.isdisjoint({m.assay_chembl_id for m in rows2})


def test_mixed_standard_types_are_listed_not_averaged():
    # 한 분자·한 타깃에 standard_type이 둘 이상인 경우가 JAK1에 222건 있다.
    act = evidence._activity(PANEL)
    tid = PANEL.chembl_ids["JAK1"]
    counts = act[act["target_chembl_id"] == tid].groupby("inchikey")["standard_type"].nunique()
    key = counts[counts > 1].index[0]
    rows, total = evidence.measurements(key, tid, PANEL)
    assert len({m.standard_type for m in rows}) > 1
    assert len(rows) == min(total, evidence.MEASUREMENT_LIMIT)


def test_no_rows_on_the_target_gives_the_empty_state():
    # 학습 분자의 99.7 %가 자기 타깃에 행을 갖기 때문에 실제 데이터로는 거의 못 만든다.
    # 조건 자체는 실재하므로(JAK1 16 / JAK2 37 / JAK3 21 분자) 조회를 비워서 재현한다.
    import src.evidence as E
    original = E.measurements
    try:
        E.measurements = lambda *a, **k: ((), 0)
        ev = E.neighbours(TRAIN_SMI, "JAK1", PANEL)
        assert ev.unavailable == E.UNAVAILABLE_NO_ROWS
    finally:
        E.measurements = original


def test_truncation_reports_the_total():
    act = evidence._activity(PANEL)
    tid = PANEL.chembl_ids["JAK1"]
    counts = act[act["target_chembl_id"] == tid].groupby("inchikey").size()
    key = counts[counts > evidence.MEASUREMENT_LIMIT].index[0]
    rows, total = evidence.measurements(key, tid, PANEL)
    assert len(rows) == evidence.MEASUREMENT_LIMIT
    assert total > evidence.MEASUREMENT_LIMIT


# TRAIN_SMI의 거울상. 동일 Morgan 지문(유사도 1.000), 다른 InChIKey, 학습셋에 없음.
MIRROR_SMI = "Cc1[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c(C)c1C(=O)NC[C@@H](O)CN1CCOCC1"


def test_recall_fires_for_a_training_molecule():
    r = evidence.recall(TRAIN_SMI, PANEL)
    assert r is not None
    assert "JAK1" in r.isoforms
    assert r.measurements["JAK1"]


def test_recall_does_not_fire_for_the_mirror_image():
    # 지문은 1.000이지만 InChIKey가 다르다. 배지가 붙으면 거울상이 동일 분자로 둔갑한다.
    from rdkit import Chem, DataStructs

    from src.applicability import _GEN
    fps = [_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in (TRAIN_SMI, MIRROR_SMI)]
    assert DataStructs.TanimotoSimilarity(*fps) == 1.0
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(TRAIN_SMI)) != \
           Chem.MolToInchiKey(Chem.MolFromSmiles(MIRROR_SMI))

    r = evidence.recall(MIRROR_SMI, PANEL)
    assert r is None or "JAK1" not in r.isoforms


def test_the_mirror_image_is_reported_as_chiral_blindness():
    r = evidence.recall(MIRROR_SMI, PANEL)
    assert r is not None
    assert "JAK1" in r.mirror_image_isoforms
    assert r.isoforms == () or "JAK1" not in r.isoforms


def test_recall_excludes_the_molecule_from_its_own_neighbours():
    key = evidence.recall(TRAIN_SMI, PANEL).inchikey
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL, exclude_inchikey=key)
    assert len(ev.neighbours) == 3
    assert key not in {n.inchikey for n in ev.neighbours}
    assert all(n.similarity < 1.0 for n in ev.neighbours)
