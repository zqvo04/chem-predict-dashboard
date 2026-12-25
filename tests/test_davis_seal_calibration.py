"""The calibration comparison, checked offline against the committed seals.

Design §6's 40-cell table came from a scratch script that was never committed, so
under CLAUDE.md §5 it may not be quoted. These tests are the other half of that rule:
the comparison has to come out of `assets/kinase_audit/JAK{1,2,3}.parquet` and
`assets/jak/sealed_negatives.parquet`, both committed, with no network.

What these tests pin is exactly that — **no fetch**, twice over: the autouse guard in
`tests/conftest.py` replaces `requests.get`, and `external._download` is replaced here
as well, so a call that reached the network through either name names itself. They do
**not** pin which files are read. A read of the gitignored fetcher cache under
`data/external/` is a plain `pd.read_parquet` and would pass here while failing on a
fresh clone; that `calibration()` reads only the two committed seals is a property of
the implementation, which a reader has to check there.
"""
from __future__ import annotations

import pytest

from scripts import davis_seal_calibration as cal
from src.data import external


def _fail(*args: object, **kwargs: object) -> None:
    raise AssertionError(
        "the calibration comparison fetched something; it must read the committed "
        f"seals alone (args={args!r})")


def test_the_calibration_fetches_nothing(monkeypatch):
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


def test_the_skeleton_join_admits_six_more_cells_and_two_more_molecules():
    """The granularity figure STATE §17e publishes, computed rather than asserted.

    The published comparison joins on the full InChIKey, because a sealed bound was
    measured on the exact stereoisomer. Joining on the 14-character skeleton — the
    granularity this repository subtracts on, since the deployed fingerprint is
    stereo-blind — is a different population, and the point of the number is that it
    is a different one: 46 / 16 against 40 / 14.
    """
    full = cal.calibration()
    skeleton = cal.calibration(14)
    assert len(skeleton) == 46 and skeleton.inchikey.nunique() == 16
    assert len(skeleton) - len(full) == 6
    assert skeleton.inchikey.nunique() - full.inchikey.nunique() == 2
    # The 16 is distinct *skeletons*: on this branch the joined identity is the
    # 14-character key, so that is what the column carries.
    assert skeleton.inchikey.str.len().unique().tolist() == [14]


def test_the_exceeding_molecule_is_one_structure_not_a_shared_key():
    """§17e's "not a join artifact": one fragment, no stereocentre, same canonical.

    The full-InChIKey match is what the join already guarantees; these three are the
    rest of the claim, and they are computed off the two committed `smi` columns
    rather than read off an ad-hoc check.
    """
    idents = cal.exceedance_identity()
    assert [i["inchikey"] for i in idents] == ["WINHZLLDWRZWRT-UHFFFAOYSA-N"]
    assert idents[0]["n_fragments"] == 1
    assert idents[0]["n_stereocentres"] == 0
    assert idents[0]["canonical_match"] is True
