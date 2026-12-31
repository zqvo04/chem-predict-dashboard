"""STEP E1: the evidence card — what measured values support a prediction.

The app has always shown `Tanimoto NN 0.42` and nothing else: which molecule that
0.42 is, what it was measured at, in which assay, in which year are all in the
committed assets and none of them reached the screen. This module reads them.

Two assets, joined by index:

  * `assets/ad_reference/jak/{isoform}.npz` — the fingerprints the applicability
    domain already ships. `_nn_similarity()` takes their `max` and throws the
    `argmax` away, which is why the neighbour's identity was never available.
  * `panel_data.build_isoform_dataset(panel, isoform)` — the training frame those
    fingerprints were built from, in that order (`applicability.py:151`). The frame
    is reached through the *same function*, never through the parquet path: only
    the function guarantees the order the fingerprints were built in.

`build_reference` drops unparsable fingerprints (`if fp is not None`), so the index
alignment holds only while nothing in the frame fails to parse. That is true of the
committed JAK assets today and is not a property this module may assume: a length
mismatch returns the empty state rather than a silently shifted row.

Nothing here scores anything. There is no population, no seal, and no new number —
a neighbour's measured value is true whether or not an interval covers it, which is
the whole reason the card can exist while R1/R3-0/R4 are open (design section 1).

Identity is InChIKey (D13). The deployed fingerprint has chirality switched off, so
a similarity of 1.000 does not mean the same molecule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from rdkit import Chem, DataStructs, RDLogger

from .applicability import _GEN, load_reference
from .data import panel_data
from .panels import PanelSpec

RDLogger.DisableLog("rdApp.*")

NEIGHBOUR_K = 3
MEASUREMENT_LIMIT = 10

UNAVAILABLE_MISALIGNED = (
    "No evidence — the evidence asset and the training asset are not aligned.")
UNAVAILABLE_NO_ROWS = (
    "No evidence — the nearest training molecules have no activity row for this target.")
UNAVAILABLE_UNPARSABLE = (
    "No evidence — this structure could not be read.")


@dataclass(frozen=True)
class Measurement:
    """One activity row, as stored. Nothing here is averaged, pooled or converted."""
    inchikey: str
    standard_type: str
    standard_relation: str | None
    standard_value: float | None
    standard_units: str | None
    pchembl_value: float | None
    assay_type: str | None
    assay_chembl_id: str
    document_chembl_id: str | None
    document_year: int | None


@dataclass(frozen=True)
class Neighbour:
    """A training molecule near the query, and what was measured on it.

    `train_pchembl` is the *aggregated training label* — the one number the model was
    fitted on, collapsed from `n_meas` measurements. `measurements` are the rows that
    label was built from. They come from different fetches (the training set was
    filtered at `PCHEMBL_GTE = 6.0`) and may disagree; the card names them apart.
    """
    inchikey: str
    smi: str
    train_pchembl: float
    n_meas: int
    similarity: float
    measurements: tuple[Measurement, ...] = ()
    total_measurements: int = 0


@dataclass(frozen=True)
class IsoformEvidence:
    isoform: str
    neighbours: tuple[Neighbour, ...]
    unavailable: str | None


def _fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _GEN.GetFingerprint(mol)


@lru_cache(maxsize=None)
def _training_keys(panel: PanelSpec, isoform: str) -> tuple[str | None, ...]:
    """InChIKey per row of the training frame, in the frame's own order."""
    frame = panel_data.build_isoform_dataset(panel, isoform)
    return tuple(_inchikey(s) for s in frame["smi"])


def _inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToInchiKey(mol)


def neighbours(smiles: str, isoform: str, panel: PanelSpec,
               k: int = NEIGHBOUR_K, exclude_inchikey: str | None = None
               ) -> IsoformEvidence:
    """The `k` nearest training molecules for one isoform, with their measurements.

    Ties are real — a stereoisomer pair has identical fingerprints — so the order is
    `(-similarity, inchikey)`, stable, rather than whatever `argsort` happens to give.
    """
    query = _fingerprint(smiles)
    if query is None:
        return IsoformEvidence(isoform, (), UNAVAILABLE_UNPARSABLE)

    frame = panel_data.build_isoform_dataset(panel, isoform)
    reference = load_reference(panel, isoform)
    if len(reference.fps) != len(frame):
        return IsoformEvidence(isoform, (), UNAVAILABLE_MISALIGNED)

    sims = DataStructs.BulkTanimotoSimilarity(query, list(reference.fps))
    keys = _training_keys(panel, isoform)
    order = sorted(range(len(sims)), key=lambda i: (-sims[i], keys[i] or ""))

    picked: list[Neighbour] = []
    for i in order:
        if keys[i] is None or keys[i] == exclude_inchikey:
            continue
        picked.append(Neighbour(inchikey=keys[i], smi=frame["smi"].iloc[i],
                                train_pchembl=float(frame["pchembl"].iloc[i]),
                                n_meas=int(frame["n_meas"].iloc[i]),
                                similarity=float(sims[i])))
        if len(picked) == k:
            break
    return IsoformEvidence(isoform, tuple(picked), None)
