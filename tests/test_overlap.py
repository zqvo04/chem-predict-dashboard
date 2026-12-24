"""The overlap engine: how much of an external molecule set this repo has seen.

Every test here is offline and reads only committed parquet. The two that matter
most are the ones the plan's review focus pinned: a reject must be counted rather
than dropped (dropping one understates the set being measured and overstates the
non-overlap), and the enantiomer pair must be caught by the skeleton block even
though the full keys differ — reporting the full key alone would be the
fingerprint's stereo blindness (STATE §3d) one layer up.
"""
from src.data import overlap as overlap_mod
from src.panels import get_panel
from src.standardize import inchikey_of


def test_skeleton_overlap_catches_enantiomer_full_key_misses():
    r, s = inchikey_of("C[C@H](N)C(=O)O"), inchikey_of("C[C@@H](N)C(=O)O")
    pop = overlap_mod.KeySet("t", 1, {r}, {r}, 0)
    out = overlap_mod.overlap({s}, pop)
    assert out["n_overlap_full"] == 0
    assert out["n_overlap_skeleton"] == 1


def test_rejects_are_counted_not_dropped():
    pop = overlap_mod._keys_from_smiles(["CCO", "nonsense"])
    assert pop.n_unparsed == 1
    assert len(pop.standardised) == 1


def test_population_keys_reported_raw_and_standardised():
    pop = overlap_mod._keys_from_smiles(["CC(=O)O.[Na+]"])
    assert pop.raw != pop.standardised          # salt vs parent
    assert len(pop.standardised) == 1


def test_every_population_name_has_a_description():
    assert set(overlap_mod.POPULATIONS) >= {
        "train_JAK1", "train_JAK2", "train_JAK3", "cross_measured",
        "eval_split_eval", "sealed_negatives", "measured_negatives_eval", "library"}


def test_population_keys_reads_the_committed_sealed_negatives():
    ks = overlap_mod.population_keys("sealed_negatives", get_panel("jak"))
    assert ks.n_rows == 744 and len(ks.standardised) > 0
