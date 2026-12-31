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

import json
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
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
class Recall:
    """What the training sets hold about the query molecule itself.

    `isoforms` are the training sets this exact molecule is in, decided by InChIKey.
    `mirror_image_isoforms` are the ones where some training molecule has an
    identical fingerprint but a different InChIKey — the deployed fingerprint has
    chirality switched off, so that is the blindness showing itself rather than a
    match. The existing `memorised` block in the app reads the similarity and is
    left alone; this reads identity, which is a different claim.
    """
    inchikey: str
    isoforms: tuple[str, ...]
    measurements: dict[str, tuple[Measurement, ...]]
    totals: dict[str, int]
    mirror_image_isoforms: tuple[str, ...]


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
        rows, total = measurements(keys[i], panel.chembl_ids[isoform], panel)
        picked.append(Neighbour(inchikey=keys[i], smi=frame["smi"].iloc[i],
                                train_pchembl=float(frame["pchembl"].iloc[i]),
                                n_meas=int(frame["n_meas"].iloc[i]),
                                similarity=float(sims[i]),
                                measurements=rows, total_measurements=total))
        if len(picked) == k:
            break

    if picked and not any(n.total_measurements for n in picked):
        return IsoformEvidence(isoform, tuple(picked), UNAVAILABLE_NO_ROWS)
    return IsoformEvidence(isoform, tuple(picked), None)


@lru_cache(maxsize=None)
def _activity(panel: PanelSpec) -> pd.DataFrame:
    """The activity table with each row's assay type attached.

    Same path calculation `panel_data` already uses for the evidence store, and the
    same reason: the deployed image has no duckdb, so the parquet is read directly.
    """
    root = panel.root / "assets" / "evidence"
    activity = pd.read_parquet(root / "activity.parquet")
    assay = pd.read_parquet(root / "assay.parquet")[["assay_chembl_id", "assay_type"]]
    return activity.merge(assay, on="assay_chembl_id", how="left")


@lru_cache(maxsize=None)
def evidence_release(panel: PanelSpec) -> str:
    """The ChEMBL release the evidence store was exported from, per its manifest."""
    manifest = json.loads((panel.root / "assets" / "evidence" / "manifest.json").read_text())
    return ", ".join(manifest["sources"])


def _optional(value):
    return None if pd.isna(value) else value


def measurements(inchikey: str, target_chembl_id: str, panel: PanelSpec,
                 limit: int = MEASUREMENT_LIMIT
                 ) -> tuple[tuple[Measurement, ...], int]:
    """This molecule's rows on this target, newest first, and how many there are.

    Returns the rows *and* the untruncated total, because a card that shows ten of a
    hundred and says nothing has hidden ninety measurements. Rows are returned as
    stored: no pooling across assay types, no averaging across standard types, no
    unit conversion.
    """
    activity = _activity(panel)
    rows = activity[(activity["inchikey"] == inchikey)
                    & (activity["target_chembl_id"] == target_chembl_id)]
    rows = rows.sort_values("document_year", ascending=False, na_position="last")
    kept = tuple(
        Measurement(inchikey=r.inchikey,
                    standard_type=r.standard_type,
                    standard_relation=_optional(r.standard_relation),
                    standard_value=_optional(r.standard_value),
                    standard_units=_optional(r.standard_units),
                    pchembl_value=_optional(r.pchembl_value),
                    assay_type=_optional(r.assay_type),
                    assay_chembl_id=r.assay_chembl_id,
                    document_chembl_id=_optional(r.document_chembl_id),
                    document_year=None if pd.isna(r.document_year) else int(r.document_year))
        for r in rows.head(limit).itertuples())
    return kept, len(rows)


def format_value(measurement: Measurement) -> str:
    """The measured value with its relation in front and its units unconverted.

    A censored row says "greater than 10000 nM", not "10000 nM": printing the number
    alone makes the evidence stronger than it is. 29.3 % of the store is censored.
    Units are printed as stored — most rows are nM but `ug.mL-1` and `10^2 uM` also
    occur, and they do not convert into one another.
    """
    relation = (measurement.standard_relation if measurement.standard_relation
                else "(relation not reported)")
    value = ("(value not reported)" if measurement.standard_value is None
             else f"{measurement.standard_value:g}")
    units = measurement.standard_units or "(units not reported)"
    return f"{relation} {value} {units}"


def format_pchembl(measurement: Measurement) -> str:
    """pChEMBL, or the fact that there isn't one — 30.6 % of the store has none."""
    if measurement.pchembl_value is None:
        return "pChEMBL not reported"
    return f"pChEMBL {measurement.pchembl_value:.2f}"


def format_year(measurement: Measurement) -> str:
    """The document year, or that it is missing — blank would read as unremarkable."""
    if measurement.document_year is None:
        return "year not recorded"
    return str(measurement.document_year)


def recall(smiles: str, panel: PanelSpec) -> Recall | None:
    """Whether this exact molecule is in any of the panel's training sets.

    Decided by InChIKey, never by a similarity of 1.000: the fingerprint discards the
    stereo layer, so an enantiomer of a training molecule scores 1.000 against it and
    is a different compound with, in this repo's own training data, potency differing
    by up to 3.53 log units (STATE section 3a). Returns None when the molecule is
    neither in a training set nor an enantiomer of one.
    """
    key = _inchikey(smiles)
    if key is None:
        return None
    query = _fingerprint(smiles)

    in_training: list[str] = []
    mirrored: list[str] = []
    rows: dict[str, tuple[Measurement, ...]] = {}
    totals: dict[str, int] = {}
    for isoform in panel.isoforms:
        keys = _training_keys(panel, isoform)
        if key in keys:
            in_training.append(isoform)
            rows[isoform], totals[isoform] = measurements(
                key, panel.chembl_ids[isoform], panel)
            continue
        reference = load_reference(panel, isoform)
        if len(reference.fps) != len(keys):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(query, list(reference.fps))) >= 0.999:
            mirrored.append(isoform)

    if not in_training and not mirrored:
        return None
    return Recall(inchikey=key, isoforms=tuple(in_training), measurements=rows,
                  totals=totals, mirror_image_isoforms=tuple(mirrored))
