"""Reading a user's own molecule list, and saying what this panel already knows about it.

The dashboard's default entrance is a list the user brings, not the committed wide
library, so two things have to be true of that list before it is screened:

  * **Nothing is dropped silently.** A line RDKit cannot parse, a duplicate, a
    header — each leaves a row saying which line it was and why it will not be
    screened. A list quietly shortened from 500 to 460 is a different experiment
    from the one the user asked for, and they cannot see it happen.

  * **A molecule the panel has already measured is reported as measured.** The
    regressors were fitted on those rows, so their prediction is recall. The
    measured value is the better answer and it is already in the repo.

The overlap is an exact match on the canonical SMILES of the neutral parent. The
committed JAK parquets are canonical but roughly 0.5 % of them are un-standardised
(`src.standardize`, STANDARDIZE_VERSION note), so a salt form in the training file
will not match its parent here: the overlap is a floor, not a count.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from .panels import PanelSpec
from .standardize import standardize

# Upper bound on how many molecules one upload may screen. Tier 2 (conformal
# interval + applicability nearest neighbour) runs per molecule, so this is a wall
# clock bound, not a scientific one.
MAX_UPLOAD = 2000

_HEADERS = {"smiles", "smi", "structure", "canonical_smiles"}


def parse_list(text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an uploaded list into (accepted, rejected).

    One molecule per line. The first comma-, tab- or space-separated field is the
    structure; whatever follows is kept as that row's label, so an id column from
    a CSV survives into the results.

    `accepted` carries `line`, `id`, `smi` (the standardised neutral parent — the
    same form every ingest path uses). `rejected` carries `line`, `text`, `why`.
    """
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen: dict[str, int] = {}

    for number, line in enumerate(text.splitlines(), start=1):
        raw = line.strip()
        if not raw:
            continue
        fields = raw.replace("\t", " ").replace(",", " ").split()
        field, rest = fields[0], " ".join(fields[1:])
        if number == 1 and field.lower() in _HEADERS:
            rejected.append({"line": number, "text": raw, "why": "header row, not a structure"})
            continue
        smiles = standardize(field)
        if smiles is None:
            rejected.append({"line": number, "text": raw,
                             "why": "RDKit could not read this as a structure"})
        elif smiles in seen:
            rejected.append({"line": number, "text": raw,
                             "why": f"same molecule as line {seen[smiles]} once "
                                    f"salts and charges are stripped"})
        else:
            seen[smiles] = number
            accepted.append({"line": number, "id": rest or field, "smi": smiles})

    return (pd.DataFrame(accepted, columns=["line", "id", "smi"]),
            pd.DataFrame(rejected, columns=["line", "text", "why"]))


def measured_overlap(panel: PanelSpec, smiles: Sequence[str]) -> pd.DataFrame:
    """The uploaded molecules this panel already has measurements for.

    One row per matched molecule: the measured pChEMBL on each isoform that has one,
    the number of measurements behind it, and the measured gap where every isoform
    is present. Empty frame (with the columns) when nothing matches.
    """
    wanted = set(smiles)
    rows: dict[str, dict] = {}
    for isoform in panel.isoforms:
        frame = pd.read_parquet(panel.data_bundled / f"{isoform}.parquet")
        frame = frame[frame["smi"].isin(wanted)]
        for smi, pchembl, n_meas in zip(frame["smi"], frame["pchembl"], frame["n_meas"]):
            row = rows.setdefault(smi, {"smi": smi})
            row[isoform] = float(pchembl)
            row[f"n_{isoform}"] = int(n_meas)

    columns = ["smi"] + [c for iso in panel.isoforms for c in (iso, f"n_{iso}")] + ["gap"]
    if not rows:
        return pd.DataFrame(columns=columns)

    out = pd.DataFrame(list(rows.values()))
    for column in columns:
        if column not in out.columns:
            out[column] = pd.NA
    complete = out[list(panel.isoforms)].notna().all(axis=1)
    out["gap"] = pd.NA
    out.loc[complete, "gap"] = (out.loc[complete, panel.target]
                                - out.loc[complete, list(panel.offs)].max(axis=1))
    return out[columns].reset_index(drop=True)
