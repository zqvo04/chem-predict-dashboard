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
