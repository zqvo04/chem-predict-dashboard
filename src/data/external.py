"""The external affinity benchmarks' ligand lists — the one module that uses the network.

This plan measures how much of a public affinity benchmark already sits inside this
repo's committed training sets and sealed evaluation populations. That needs the
external molecules, and they live outside this repo, so exactly one module fetches
them: this one, for exactly the two files in `SOURCES` and nothing else. Every other
module and every test in the plan is offline.

**What is downloaded.** Despite the `.txt` extension, each `ligands_can.txt` is a
plain JSON object mapping an external id to one canonical SMILES — PubChem CIDs for
Davis, ChEMBL ids for KIBA. `_download` therefore parses `response.text` as JSON.
Nothing unpickled, nothing executed.

**What is deliberately not downloaded.** The affinity matrices (`Y`) of both datasets
are Python pickles, and unpickling a file off a third-party host executes whatever it
contains. D0 is a molecule-identity question — which molecules, not which affinities —
so the matrices are out of scope and are not fetched. A later step that wants the
labels has to decide separately how to read them safely.

**Provenance is not ChEMBL_37.** The committed side of this repo comes from ChEMBL_37
fetched 2026-07-28 (`source.release` in the evidence store, STATE §15c). This side
comes from the DeepDTA repository's committed copy of Davis and KIBA, whose own
provenance is those papers rather than any ChEMBL release. The two are different
provenances and a report must not merge them: KIBA's keys are ChEMBL ids, but they are
ChEMBL ids as DeepDTA recorded them, at whatever release that was.

**Why the cache, and why it is gitignored.** `data/external/` holds the raw payload so
that repeated runs of the audit do not re-fetch, and so the fetch and the measurement
are separable steps. It is a cache of someone else's file, rebuildable by deleting it,
which is why it sits with `data/cache/` in `.gitignore` rather than under `assets/`.
Nothing here writes under `assets/`.

**Identity is InChIKey.** `ligand_frame` maps `inchikey_of` over the SMILES and
collapses on the result. KIBA is keyed by ChEMBL id, and a salt and its parent carry
two ids and one InChIKey — collapsing before any join is what makes a count of the
external set mean molecules rather than rows. Molecules whose key is `None` are
counted into `attrs["n_unparsed"]` before being dropped: a silent drop understates the
external set and so overstates the share of it this repo has never seen.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from src.standardize import inchikey_of

# Dataset name -> where it comes from and what its keys are. Reachability and byte
# counts checked 2026-12-24; both are plain JSON `{id: canonical SMILES}`.
SOURCES: dict[str, dict] = {
    "davis": {
        "url": "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/ligands_can.txt",
        "id_kind": "pubchem_cid",
        "note": (
            "Davis 2011 kinase panel as redistributed by DeepDTA — 68 ligands, the "
            "complete-matrix dataset. Keys are PubChem CIDs, so an id-level join "
            "against this repo's ChEMBL ids is impossible and InChIKey is the only "
            "identity available."
        ),
    },
    "kiba": {
        "url": "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/kiba/ligands_can.txt",
        "id_kind": "chembl_id",
        "note": (
            "KIBA as redistributed by DeepDTA — 2,111 ligands. Keys are ChEMBL ids, "
            "which is what makes the id-vs-InChIKey comparison possible: a salt and "
            "its parent are two ids here and one molecule."
        ),
    },
}


def _download(url: str) -> dict:
    """Fetch one ligand file and parse it as JSON. The only network call in the repo's src.

    This is a seam as much as a function: every test replaces it, which is how the
    suite stays offline. Keep it free of any logic worth testing.
    """
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return json.loads(response.text)


def fetch_ligands(name: str, root: Path | None = None) -> dict[str, str]:
    """Raw `{dataset id: SMILES}` for one dataset, from the cache or the network.

    Raises RuntimeError when `name` is not a known dataset, and when the payload is
    not a non-empty dict. The empty case is a refusal on purpose: zero overlap is the
    most consequential finding this plan can emit, and an empty external set would
    produce it without any measurement having happened. A failed fetch has to look
    like a failure, never like a clean result.

    **The cache is validated exactly as the download is.** Both paths produce one
    `payload` and meet the same check, because a cache holding `{}`, a JSON list, or
    a half-written file left by an interrupted `write_text` would otherwise walk the
    empty set in through the other door — the refusal above would be true of the
    network and false of the disk. A cache that cannot be read back refuses by name
    and path and says to delete it — whether it fails to decode as UTF-8 or fails to
    parse as JSON, since both are the same corruption to the caller — rather than
    surfacing a decode error that names neither.

    `root` defaults to the process's working directory, so the default cache lives at
    `./data/external/<name>/ligands.json`. A call made from a subdirectory therefore
    writes a *second* cache tree rather than reusing the repository's — run the audit
    from the repository root, or pass `root` explicitly.
    """
    if name not in SOURCES:
        raise RuntimeError(f"unknown external dataset {name!r}; known: {sorted(SOURCES)}")
    cache = Path(root or ".") / "data" / "external" / name / "ligands.json"

    cached = cache.exists()
    if cached:
        origin = f"cached ligand list at {cache}"
        try:
            payload = json.loads(cache.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"{name}: {origin} cannot be read back as JSON ({exc}); "
                "delete it and re-fetch"
            ) from exc
    else:
        origin = "downloaded ligand list"
        payload = _download(SOURCES[name]["url"])

    if not isinstance(payload, dict) or not payload:
        raise RuntimeError(f"{name}: {origin} is empty or not a mapping")

    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(payload))
    return payload


def ligand_frame(name: str, root: Path | None = None) -> pd.DataFrame:
    """One row per external molecule: `dataset_id`, `smi`, `inchikey`.

    The frame's `attrs` carry the two numbers a report cannot be written without:
    `n_unparsed`, the molecules whose SMILES gave no InChIKey, and
    `n_rows_before_collapse`, the parseable rows before duplicate keys were
    collapsed. `len(frame)` is then molecules, and the difference against the
    payload's size is accounted for rather than lost.

    `attrs` is assigned to the final object on purpose. pandas does not promise that
    `attrs` survives `drop_duplicates`, so building the frame, filtering it, collapsing
    it and only then setting `attrs` is the order that is correct either way.
    """
    payload = fetch_ligands(name, root=root)
    frame = pd.DataFrame(
        {"dataset_id": list(payload), "smi": list(payload.values())}
    )
    frame["inchikey"] = [inchikey_of(smi) for smi in frame["smi"]]

    parseable = frame[frame["inchikey"].notna()]
    n_unparsed = len(frame) - len(parseable)
    n_rows_before_collapse = len(parseable)

    collapsed = parseable.drop_duplicates("inchikey").reset_index(drop=True)
    collapsed.attrs = {
        "n_rows_before_collapse": n_rows_before_collapse,
        "n_unparsed": n_unparsed,
    }
    return collapsed
