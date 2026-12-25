"""The calibration comparison, checked offline against the committed seals.

Design §6's 40-cell table came from a scratch script that was never committed, so
under CLAUDE.md §5 it may not be quoted. These tests are the other half of that rule:
the comparison has to come out of `assets/kinase_audit/JAK{1,2,3}.parquet` and
`assets/jak/sealed_negatives.parquet` alone, on a fresh clone with no network and no
fetcher cache — `data/external/` is gitignored, so a check that reached it would be
green here and red there.

The first test fails on any fetch twice over: the autouse guard in `tests/conftest.py`
replaces `requests.get`, and `external._download` is replaced here as well, so a call
that reached the network through either name names itself.
"""
from __future__ import annotations

import pytest

from scripts import davis_seal_calibration as cal
from src.data import external


def _fail(*args: object, **kwargs: object) -> None:
    raise AssertionError(
        "the calibration comparison fetched something; it must read the committed "
        f"seals alone (args={args!r})")


def test_calibration_reads_only_committed_assets(monkeypatch):
    monkeypatch.setattr(external, "_download", _fail)      # any fetch is a bug
    assert len(cal.calibration()) == 40


def test_forty_cells_from_fourteen_molecules():
    df = cal.calibration()
    assert len(df) == 40 and df.inchikey.nunique() == 14
    assert df.isoform.value_counts().to_dict() == {"JAK2": 14, "JAK3": 14, "JAK1": 12}


def test_the_split_is_thirty_eight_and_two():
    df = cal.calibration()
    assert (df.verdict == "no_contradiction").sum() == 38
    assert (df.verdict == "davis_exceeds_bound").sum() == 2


def test_the_two_exceedances_are_one_molecule_at_jak2_and_jak3():
    df = cal.calibration()
    bad = df[df.verdict == "davis_exceeds_bound"]
    assert bad.inchikey.nunique() == 1
    assert set(bad.isoform) == {"JAK2", "JAK3"}
    assert bad[bad.isoform == "JAK2"].davis_pkd.iloc[0] == pytest.approx(6.387, abs=1e-3)
