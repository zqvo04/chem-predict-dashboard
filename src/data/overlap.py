"""Overlap engine: how much of an external molecule set already sits in this repo.

The question this module answers is a leakage question, so it is phrased as one:
given a set of InChIKeys from somewhere else, how many of them are already inside a
*named* population of this repo — a training set, a sealed evaluation population,
or the wide library. Nothing here decides what that means for an experiment; it
counts, and names what it counted, so the decision is made on a number.

**What this module may not do.** It reads committed parquet under `assets/` and
never writes one. It does no network I/O and imports nothing that trains or
rebuilds an asset — importing `src.data.panel_data` would be enough to reach a
rebuild path, and its `_cached()` helper prefers the gitignored `data/<panel>/`
cache over the committed asset, so a stale cache could silently shadow a committed
population (STATE §15d). Every read here goes through `panel.data_bundled`, which is
the committed bundle and only the committed bundle.

**Why the sealed populations appear here at all.** `sealed_negatives.parquet`,
`eval_split.parquet` and `measured_negatives.parquet` are read-only under G6 — they
are scored against, never trained on, never filtered into training. Counting an
external set against them is exactly what they are for: if an external dataset
overlaps the sealed evaluation population, any number measured on that external set
after training on it would be a lookup, and that is the finding. Reading them is not
a G6 violation; writing them would be.

**Two keys per molecule, deliberately.** The committed `assets/jak/*.parquet` SMILES
predate `standardize()` and are ~0.5 % un-standardised (`panel_data._canonical`), so
the key derived from the stored string and the key derived from the standardised
parent disagree on some rows. Both are reported: `raw` is what the repo literally
stores, `standardised` is what the repo's identity function (`inchikey_of`) says the
molecule is. Which of the two overlaps more with an external set is a finding about
provenance, not a detail to collapse.

**Two granularities per key, also deliberately.** The full InChIKey separates
enantiomers; the 14-character skeleton block does not. ECFP4 cannot tell enantiomers
apart (STATE §3d), so for leakage the skeleton is the honest granularity — a model
featurised on ECFP4 has effectively seen the mirror image. Deduplication, on the
other hand, wants the full key. `overlap()` reports both and lets the caller say
which question it is asking.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd
from rdkit import Chem

from src.panels import PanelSpec
from src.standardize import inchikey_of

# `negatives.POSITIVE_PCHEMBL`, spelled again rather than imported: `src.data.negatives`
# imports both `panel_data` and `chembl_client`, and this module imports neither — for
# `panel_data` the reason the docstring above gives, and `chembl_client` is the live
# fetch itself. Reaching for the constant would reach a rebuild path with it. Two
# spellings of one threshold can drift, so the gap is closed by a test that pins the
# resulting population size against the committed parquet rather than by the import.
GATE_POSITIVE_PCHEMBL = 6.0

# Report name -> one line saying what the population is and what seals it. This is
# the complete set of populations the engine knows; a name outside it is an error
# rather than an empty result, so a typo in a report cannot read as "no overlap".
# Deliberately no entry read from the evidence store: the set has to be the same in
# every environment, whether or not duckdb and the store are present.
POPULATIONS: dict[str, str] = {
    "train_JAK1": "JAK1 regressor training set — committed assets/jak/JAK1.parquet",
    "train_JAK2": "JAK2 regressor training set — committed assets/jak/JAK2.parquet",
    "train_JAK3": "JAK3 regressor training set — committed assets/jak/JAK3.parquet",
    "cross_measured": (
        "Molecules measured on all three isoforms — committed "
        "assets/jak/cross_measured.parquet; the selectivity-gap population"),
    "eval_split_eval": (
        "Temporal eval fold — committed assets/jak/eval_split.parquet, fold == 'eval', "
        "sealed by scripts/seal_eval_split.py before the models scored on it (G6)"),
    "sealed_negatives": (
        "Censored library molecules sealed as the falsification audit's negative arm "
        "— committed assets/jak/sealed_negatives.parquet, sealed by "
        "scripts/seal_measured_negatives.py (G6)"),
    "measured_negatives_eval": (
        "Measured-negative eval fold — committed assets/jak/measured_negatives.parquet, "
        "fold == 'eval'; scaffold-disjoint from the train fold, scoring-only (G6)"),
    "library": (
        "Wide screening library — committed assets/library/library.parquet; built "
        "from 20 source targets and JAK-shaped, so it is not a neutral population"),
    "gate_positives": (
        "Binder-gate positive training set — the union over the three isoforms of "
        "committed assets/jak/{JAK1,JAK2,JAK3}.parquet at pchembl >= 6.0, which is "
        "negatives.POSITIVE_PCHEMBL; the gate was TRAINED on these, so an audit set "
        "that keeps them measures recall of a lookup, not prediction"),
    "gate_presumed_negatives": (
        "Binder-gate presumed-negative training set — committed "
        "assets/jak/negatives.parquet, physchem-matched actives of other targets "
        "assumed inactive on JAK; the gate was TRAINED on these too, so a pass rate "
        "quoted over an audit set that keeps them is memorisation"),
}


@dataclass
class KeySet:
    """The InChIKeys of one named population, both ways of deriving them.

    `n_rows` is rows read from the parquet, not molecules: `sealed_negatives` stores
    one row per molecule-isoform bound, so 744 rows are ~414 molecules. Keeping the
    row count honest is what lets a reader check the number against the file.
    `n_unparsed` counts rows whose standardised key could not be derived at all —
    counted, never dropped.

    **`gate_positives` is the one population where `n_rows` is not parquet rows.**
    It is distinct SMILES after a union over the three isoform parquets, which hold
    9,618 + 11,000 + 6,251 = 26,869 rows at `pchembl >= 6.0` against `n_rows ==
    15,453`: a molecule measured on all three isoforms is three rows and one entry.
    The union is what makes the population the same set as `negatives.positive_smiles`,
    which is the point of naming it, so the exception is named here rather than
    removed. A reader checking 15,453 against the files has to union them too.
    """

    name: str
    n_rows: int
    raw: set[str]
    standardised: set[str]
    n_unparsed: int


def skeleton(key: str) -> str:
    """The 14-character skeleton block of an InChIKey — connectivity without stereo."""
    return key[:14]


def _raw_key(smiles: str) -> str | None:
    """InChIKey of the stored string exactly as stored: no standardisation.

    Deliberately not `inchikey_of`: this is the key a naive join on the committed
    column would produce, and the gap between it and the standardised key is the
    ~0.5 % un-standardised rows the report is meant to surface.
    """
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:                  # MolToInchiKey raises on exotica, it does not return None
        return None
    return key or None


def _keys_from_smiles(smiles: Iterable[str]) -> KeySet:
    """Both key sets in one pass over a column of SMILES.

    `n_unparsed` is driven by the standardised key, because that is this repo's
    definition of identity: a row whose parent cannot be derived is a molecule the
    overlap cannot speak about, and it is reported as such rather than vanishing.
    """
    raw: set[str] = set()
    standardised: set[str] = set()
    n_rows = 0
    n_unparsed = 0
    for smi in smiles:
        n_rows += 1
        r = _raw_key(smi)
        if r is not None:
            raw.add(r)
        s = inchikey_of(smi)
        if s is None:
            n_unparsed += 1
        else:
            standardised.add(s)
    return KeySet("", n_rows, raw, standardised, n_unparsed)


def _keys_from_inchikeys(keys: Iterable[str]) -> KeySet:
    """A population that is already keyed: the stored key is both raw and standardised.

    `sealed_negatives` and `measured_negatives` carry a committed `inchikey` column
    produced by this repo's own identity function, so re-deriving a key from their
    `smi` column would measure the derivation, not the population. The sealed column
    is the population.
    """
    stored: set[str] = set()
    n_rows = 0
    n_unparsed = 0
    for k in keys:
        n_rows += 1
        if isinstance(k, str) and k:
            stored.add(k)
        else:
            n_unparsed += 1
    return KeySet("", n_rows, set(stored), set(stored), n_unparsed)


def population_keys(name: str, panel: PanelSpec) -> KeySet:
    """The key set of one named population, read from its committed parquet."""
    if name not in POPULATIONS:
        raise ValueError(
            f"Unknown population {name!r}; known populations are {sorted(POPULATIONS)}.")

    if name.startswith("train_"):
        iso = name.removeprefix("train_")
        ks = _keys_from_smiles(pd.read_parquet(panel.data_bundled / f"{iso}.parquet")["smi"])
    elif name == "cross_measured":
        ks = _keys_from_smiles(
            pd.read_parquet(panel.data_bundled / "cross_measured.parquet")["smi"])
    elif name == "eval_split_eval":
        split = pd.read_parquet(panel.data_bundled / "eval_split.parquet")
        ks = _keys_from_smiles(split[split["fold"] == "eval"]["smi"])
    elif name == "sealed_negatives":
        ks = _keys_from_inchikeys(
            pd.read_parquet(panel.data_bundled / "sealed_negatives.parquet")["inchikey"])
    elif name == "gate_positives":
        # `positive_smiles` is a set of SMILES unioned over the isoforms, so the row
        # count is molecules-as-stored, not parquet rows: a molecule measured on all
        # three isoforms is one entry. Read from the committed bundle and never from
        # `positive_smiles` itself, which fetches ChEMBL and writes `data_cache/`.
        positives: set[str] = set()
        for iso in panel.isoforms:
            frame = pd.read_parquet(panel.data_bundled / f"{iso}.parquet")
            positives |= set(frame.loc[frame["pchembl"] >= GATE_POSITIVE_PCHEMBL, "smi"])
        ks = _keys_from_smiles(sorted(positives))
    elif name == "gate_presumed_negatives":
        ks = _keys_from_smiles(
            pd.read_parquet(panel.data_bundled / "negatives.parquet")["smi"])
    elif name == "measured_negatives_eval":
        negatives = pd.read_parquet(panel.data_bundled / "measured_negatives.parquet")
        ks = _keys_from_inchikeys(negatives[negatives["fold"] == "eval"]["inchikey"])
    else:                                    # "library" — the only name left above
        ks = _keys_from_smiles(
            pd.read_parquet(panel.root / "assets" / "library" / "library.parquet")["smi"])

    return KeySet(name, ks.n_rows, ks.raw, ks.standardised, ks.n_unparsed)


def overlap(external: set[str], population: KeySet) -> dict:
    """Count an external InChIKey set against one population.

    The external set is matched against the population's **standardised** keys: both
    sides then carry the same identity definition, which is the only comparison that
    means anything. `n_overlap_skeleton` repeats the count on 14-character skeleton
    blocks, where an enantiomer of a seen molecule counts as seen — that is the
    leakage-relevant number for an ECFP4 model, and it is always >= the full-key one.

    `n_population_raw` and `n_overlap_full_raw` are the same two counts taken against
    `population.raw` — the keys a naive join on the committed `smi` column would
    produce. They are reported, never matched on: the module docstring says which of
    the two overlaps more is a finding about provenance, and a figure computed for
    every row of every population and published nowhere is a claim nobody can check.
    The matched number stays the standardised one.
    """
    pop_keys = population.standardised
    n_external = len(external)
    n_overlap_full = len(external & pop_keys)
    n_overlap_skeleton = len(
        {skeleton(k) for k in external} & {skeleton(k) for k in pop_keys})
    return {
        "population": population.name,
        "n_population": len(pop_keys),
        "n_population_raw": len(population.raw),
        "n_external": n_external,
        "n_overlap_full": n_overlap_full,
        "n_overlap_full_raw": len(external & population.raw),
        "n_overlap_skeleton": n_overlap_skeleton,
        "frac_external_seen": (n_overlap_full / n_external) if n_external else 0.0,
        "n_unparsed": population.n_unparsed,
    }
