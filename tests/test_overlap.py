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


def test_overlap_matches_the_standardised_keys_not_the_raw_ones():
    """Matching on `raw` would be matching on provenance instead of identity.

    The salt gives a key no standardisation would ever produce, so an external set
    carrying it has not been seen — the molecule this repo holds is the parent. The
    module's central decision is that `overlap` compares like with like, and nothing
    else in the suite would fail if it quietly switched to `raw`.
    """
    salt = overlap_mod._keys_from_smiles(["CC(=O)O.[Na+]"])
    raw_only, = salt.raw
    parent, = salt.standardised
    pop = overlap_mod.KeySet("t", 1, salt.raw, salt.standardised, 0)

    assert overlap_mod.overlap({raw_only}, pop)["n_overlap_full"] == 0
    assert overlap_mod.overlap({parent}, pop)["n_overlap_full"] == 1


def test_rejects_are_counted_not_dropped():
    pop = overlap_mod._keys_from_smiles(["CCO", "nonsense"])
    assert pop.n_unparsed == 1
    assert len(pop.standardised) == 1


def test_population_keys_reported_raw_and_standardised():
    pop = overlap_mod._keys_from_smiles(["CC(=O)O.[Na+]"])
    assert pop.raw != pop.standardised          # salt vs parent
    assert len(pop.standardised) == 1


def test_every_population_name_has_a_seal_sentence():
    """Exactly these ten, each described.

    Equality rather than containment: a further population — in particular one read
    from the optional evidence store — would make Task 4's report depend on whether
    duckdb and the store happen to be present in the environment. And a name whose
    description is blank is a number with no named population, which the plan's
    constraints keep out of the report.
    """
    assert set(overlap_mod.POPULATIONS) == {
        "train_JAK1", "train_JAK2", "train_JAK3", "cross_measured",
        "eval_split_eval", "sealed_negatives", "measured_negatives_eval",
        "library", "gate_positives", "gate_presumed_negatives"}
    for name, description in overlap_mod.POPULATIONS.items():
        assert isinstance(description, str) and description.strip(), name


def test_population_keys_reads_the_committed_sealed_negatives():
    ks = overlap_mod.population_keys("sealed_negatives", get_panel("jak"))
    assert ks.n_rows == 744 and len(ks.standardised) > 0


def test_overlap_publishes_the_raw_key_counts_beside_the_standardised_ones():
    """Both halves of `KeySet` are reported; only the standardised half is matched.

    `_raw_key` runs over every row of every population, and a value computed for
    every row and published nowhere is a claim nobody can check — the committed
    SMILES are ~0.5 % un-standardised, so which of the two keys overlaps more is a
    finding about provenance. The salt stands for exactly that disagreement: its raw
    key is in `raw` only, so the raw overlap sees it and the matched overlap does not.
    """
    salt = overlap_mod._keys_from_smiles(["CC(=O)O.[Na+]"])
    raw_only, = salt.raw
    pop = overlap_mod.KeySet("t", 1, salt.raw, salt.standardised, 0)
    out = overlap_mod.overlap({raw_only}, pop)

    assert out["n_population_raw"] == len(salt.raw)
    assert out["n_overlap_full_raw"] == 1
    assert out["n_overlap_full"] == 0            # matching is still on standardised


def test_gate_populations_are_known_and_nonempty():
    for name in ("gate_positives", "gate_presumed_negatives"):
        ks = overlap_mod.population_keys(name, get_panel("jak"))
        assert ks.n_rows > 0 and ks.standardised


def test_the_gate_populations_are_the_committed_assets():
    """The counts a reader can check against the committed parquet, by hand.

    `gate_positives` is the union over the three isoforms of `assets/jak/{iso}.parquet`
    at `pchembl >= 6.0` — `negatives.POSITIVE_PCHEMBL` and the isoform union are the
    whole of `positive_smiles`, so the committed copies give the same set without the
    ChEMBL fetch that `positive_smiles` would do and without the runtime cache that
    fetch would plant over the committed assets (G0).

    The gap between 15,453 stored SMILES and 15,446 distinct keys is not a drop:
    `n_unparsed` is 0 and nothing vanishes. 14 of the stored strings meet at 7 keys —
    7 pairs, and in each pair exactly one member is a form `standardize()` would
    rewrite (30 of the 15,453 are, 0.19 %). Two stored SMILES, one molecule.
    `gate_presumed_negatives` has no such pair.
    """
    panel = get_panel("jak")
    pos = overlap_mod.population_keys("gate_positives", panel)
    neg = overlap_mod.population_keys("gate_presumed_negatives", panel)
    assert pos.n_rows == 15453 and len(pos.standardised) == 15446
    assert neg.n_rows == 12144 and len(neg.standardised) == 12144
