"""The pinned Davis affinity matrix, read once, digested before it is parsed.

`external.py` says in its own docstring that it fetches the ligand and protein JSON
mappings and nothing else — the matrices are pickles, and unpickling a file off a
third-party host executes whatever it contains, which is a decision that module
declined to take. This module takes it, for one file, under a restricted unpickler:
`Y` is the only thing the audit seal cannot be built without.

**Davis only, and no dataset argument.** KIBA is disqualified (design §1): its label is
a fused score rather than a measured dissociation constant, and its per-column coverage
is 43 % skewed, so a number read off it would not mean what a Kd means. A `name`
parameter would make opening KIBA's pickle a one-word change; there is none, and this
module's URL is a constant.

**What is trusted and what is not.** The allowlist admits `numpy` and its submodules
and refuses everything else. The payload names exactly three globals — `numpy dtype`,
`numpy ndarray`, `numpy.core.multiarray _reconstruct` — and the third is why the
allowlist is a module prefix rather than a list of three names: numpy moved
`multiarray` from `numpy.core` to `numpy._core`, so a pickle written against one path
is unpickled through whichever shim the installed numpy provides. Narrowing to two
globals, or to one module path, means the seal cannot be built at all on some numpy
versions. It was written by python 2, so it needs `encoding="latin1"`. The allowlist is
therefore a guard against the wrong file, not against a hostile one — it admits any
attribute of any `numpy` submodule — and what actually defends this read is that the
URL names a pinned commit and the seal publishes the digest of the bytes it got.

**No cache.** The sealed parquet is the only persistent copy of these numbers; a second
cache format under `data/` would be a second place for them to drift, and a digest
taken of a re-serialisation is a number no reader can reproduce from the URL — which
is the mistake `external._cached_payload` documents having nearly made. `fetch_matrix`
therefore downloads every time and digests the served bytes.

**Rows are the ligand JSON's parse order.** `external.ligand_frame` collapses duplicate
InChIKeys and resets the index, which would silently shift every row of a 68-row
matrix by however many salts Davis carries. `Y`'s row `i` belongs to the `i`-th key of
the ligand mapping and nothing else, so this module indexes by `list(payload)` and
asserts the shape against both JSON lengths before reading a cell. Ligands whose SMILES
gives no InChIKey are counted into `n_unparsed` and dropped; ligands that share an
InChIKey are counted into `n_collapsed` and *kept*, because the seal is row-level —
collapsing them here would decide at read time a weighting that belongs to scoring.
"""
from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import external
from src.standardize import inchikey_of

# Built from `external`'s own pinned base rather than from a second copy of the host,
# the repository and the commit: two spellings of one pin is one pin that can drift.
# `_RAW` is module-private, and reaching across for it is the lesser of the two evils —
# a private name that moves breaks this import loudly, whereas a re-spelled URL that
# stops agreeing with `external`'s breaks nothing until the digests disagree.
MATRIX_URL = f"{external._RAW}/davis/Y"

# Davis reports no-binding as Kd = 10,000 nM rather than as a missing cell, so the
# floor is a censoring threshold and not a measurement: pKd 5.0 means "weaker than
# this", which is why `is_censored` travels beside `pkd` everywhere.
FLOOR_NM = 10000.0


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Admits `numpy` and its submodules; refuses every other module by name."""

    def find_class(self, module: str, name: str):  # noqa: ANN401 - pickle's signature
        if module == "numpy" or module.startswith("numpy."):
            return super().find_class(module, name)
        raise RuntimeError(
            f"the Davis matrix pickle names {module}.{name}; this unpickler refuses "
            "any module outside numpy"
        )


def _loads(raw: bytes) -> np.ndarray:
    """The matrix out of a third-party pickle, or a refusal naming what it asked for."""
    return _NumpyOnlyUnpickler(io.BytesIO(raw), encoding="latin1").load()


def fetch_matrix() -> tuple[np.ndarray, str]:
    """The pinned `Y` and the sha256 of the bytes it was parsed from.

    No `root`: `external`'s fetchers take one because they cache, and this does not.
    """
    raw = external._download(MATRIX_URL)
    return _loads(raw), hashlib.sha256(raw).hexdigest()


def _pkd(kd_nm: float) -> float:
    """Kd in nanomolar to pKd. The floor, 10,000 nM, is exactly 5.0."""
    return float(-np.log10(kd_nm / 1e9))


def matrix_frame(root: Path | None = None) -> pd.DataFrame:
    """One row per (Davis ligand, Davis protein) cell, keyed by InChIKey.

    Columns: `inchikey`, `dataset_id` (the ligand mapping's PubChem CID), `davis_row`
    (its index in that mapping's parse order), `protein_key` (the protein mapping's
    key, verbatim — gene symbols with their construct annotations, which design §5a's
    table is the authority on and which nothing here derives), `kd_nm`, `pkd`,
    `is_censored`, `smi`.

    `attrs` carries `sha256` of the matrix bytes, `commit`, and the two counts a
    reader cannot check the row count without: `n_unparsed` (dropped) and
    `n_collapsed` (kept).
    """
    ligands, _ = external.fetch_ligands("davis", root=root)
    proteins, _ = external.fetch_proteins("davis", root=root)
    matrix, digest = fetch_matrix()

    if matrix.shape != (len(ligands), len(proteins)):
        raise RuntimeError(
            f"the Davis matrix is {matrix.shape} but the JSON mappings give "
            f"{len(ligands)} ligands and {len(proteins)} proteins; its row and column "
            "order does not match the files it is being joined to"
        )

    keys = [inchikey_of(smi) for smi in ligands.values()]
    n_unparsed = sum(key is None for key in keys)
    parsed = [key for key in keys if key is not None]
    n_collapsed = len(parsed) - len(set(parsed))

    protein_keys = list(proteins)
    rows = []
    for row, (dataset_id, smi, key) in enumerate(zip(ligands, ligands.values(), keys)):
        if key is None:
            continue
        for column, protein_key in enumerate(protein_keys):
            kd_nm = float(matrix[row, column])
            rows.append(
                {
                    "inchikey": key,
                    "dataset_id": dataset_id,
                    "davis_row": row,
                    "protein_key": protein_key,
                    "kd_nm": kd_nm,
                    "pkd": _pkd(kd_nm),
                    "is_censored": kd_nm >= FLOOR_NM,
                    "smi": smi,
                }
            )

    frame = pd.DataFrame(
        rows,
        columns=[
            "inchikey", "dataset_id", "davis_row", "protein_key",
            "kd_nm", "pkd", "is_censored", "smi",
        ],
    ).astype({"kd_nm": float, "pkd": float, "is_censored": bool})
    frame.attrs = {
        "sha256": digest,
        "n_unparsed": n_unparsed,
        "n_collapsed": n_collapsed,
        "commit": external.DEEPDTA_COMMIT,
    }
    return frame
