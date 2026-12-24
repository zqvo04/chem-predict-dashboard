"""The external affinity benchmarks' ligand and protein lists — the one module that uses the network.

This plan measures how much of a public affinity benchmark already sits inside this
repo's committed training sets and sealed evaluation populations. That needs the
external molecules, and they live outside this repo, so exactly one module fetches
them: this one, for exactly the files named in `SOURCES` — one ligand list and one
protein list per dataset — and nothing else. Every other module and every test in
the plan is offline.

**What is downloaded.** Despite the `.txt` extension, each `ligands_can.txt` is a
plain JSON object mapping an external id to one canonical SMILES — PubChem CIDs for
Davis, ChEMBL ids for KIBA — and each `proteins.txt` is a plain JSON object mapping
a protein key to its sequence. `_download` therefore parses `response.text` as JSON.
Nothing unpickled, nothing executed.

**Why the protein lists.** D1 wants to inject an external affinity matrix as measured
negatives, which is impossible for any target the external dataset does not contain.
That is two file reads, so it is answered before anything is designed rather than
after (ROADMAP section 4 근거 ①): `target_coverage` reports one boolean per panel
member. The two datasets key their protein lists differently — Davis by gene symbol,
KIBA by UniProt accession — so a miss on KIBA is a miss of the matching scheme and
not proof of absence; every caller of `target_coverage` has to carry that caveat with
the booleans.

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

**The external population is named by a commit and a digest, not by a moving ref.**
`master` moves, so every URL in `SOURCES` names DeepDTA commit `DEEPDTA_COMMIT`
instead, and `_download` returns the raw bytes so that `_cached_payload` can take a
sha256 of *what was served* before anything parses it. The digest is stored in the
cache file beside the payload, which is the ordering that matters: digesting the
cache instead would record a number no reader can reproduce from the URL. The
write-back is `json.dumps`, and Davis's file ends in a newline that `json.dumps` does
not reproduce — 5,306 bytes served against 5,305 cached — so a cache-side digest
would differ from the source's for Davis and agree for KIBA, whose file has no
trailing newline to lose. Both payloads parse to the same data; only the digest would
have lied. A cache written before the digest existed therefore refuses to be read
rather than reporting no digest: delete it and re-fetch.

**Identity is InChIKey.** `ligand_frame` maps `inchikey_of` over the SMILES and
collapses on the result. KIBA is keyed by ChEMBL id, and a salt and its parent carry
two ids and one InChIKey — collapsing before any join is what makes a count of the
external set mean molecules rather than rows. Molecules whose key is `None` are
counted into `attrs["n_unparsed"]` before being dropped: a silent drop understates the
external set and so overstates the share of it this repo has never seen.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from src.standardize import inchikey_of

# The DeepDTA commit the four files below are read at. Pinned rather than `master`,
# which moves: every number either report publishes rests on these bytes, so the
# population has to be nameable by something that cannot change under it. Resolved
# with `git ls-remote https://github.com/hkmztrk/deepdta` on 2026-12-24.
DEEPDTA_COMMIT = "a546a8433a6822e958f36171c4356ad6f414d623"
_RAW = f"https://raw.githubusercontent.com/hkmztrk/DeepDTA/{DEEPDTA_COMMIT}/data"

# Dataset name -> where it comes from and what its keys are. Reachability and byte
# counts checked 2026-12-24 at the pinned commit; the ligand files are plain JSON
# `{id: canonical SMILES}` (davis 5,306 bytes, kiba 165,908 bytes) and the protein
# files plain JSON `{protein key: sequence}` (davis 355,211 bytes, kiba 170,137
# bytes). The digest of each payload travels in the report, not here: a byte count is
# not an identity.
SOURCES: dict[str, dict] = {
    "davis": {
        "url": f"{_RAW}/davis/ligands_can.txt",
        "protein_url": f"{_RAW}/davis/proteins.txt",
        "commit": DEEPDTA_COMMIT,
        "id_kind": "pubchem_cid",
        "protein_key_kind": "gene_symbol",
        "note": (
            "Davis 2011 kinase panel as redistributed by DeepDTA — 68 ligands, the "
            "complete-matrix dataset. Keys are PubChem CIDs, so an id-level join "
            "against this repo's ChEMBL ids is impossible and InChIKey is the only "
            "identity available."
        ),
    },
    "kiba": {
        "url": f"{_RAW}/kiba/ligands_can.txt",
        "protein_url": f"{_RAW}/kiba/proteins.txt",
        "commit": DEEPDTA_COMMIT,
        "id_kind": "chembl_id",
        "protein_key_kind": "uniprot_accession",
        "note": (
            "KIBA as redistributed by DeepDTA — 2,111 ligands. Keys are ChEMBL ids, "
            "which is what makes the id-vs-InChIKey comparison possible: a salt and "
            "its parent are two ids here and one molecule."
        ),
    },
}


def _download(url: str) -> bytes:
    """Fetch one file and return its raw bytes. The only network call in the repo's src.

    This is a seam as much as a function: every test replaces it, which is how the
    suite stays offline. Keep it free of any logic worth testing.

    Bytes rather than a parsed mapping so that the caller can digest exactly what the
    URL served, before any parse or re-serialisation has had a chance to move a byte.
    """
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def _cached_payload(name: str, url: str, cache: Path, kind: str) -> tuple[dict, str]:
    """One JSON mapping and the sha256 of the bytes it came from, or a refusal.

    Both fetchers share this body rather than each carrying its own copy, because the
    refusals below are the point of it: two near-identical validations are two
    validations that can drift, and the one that drifted would let an empty set in
    through its own door. `kind` only names the file in the message.

    The cache file is an envelope, `{"sha256": ..., "payload": ...}`, so a cached run
    reports the digest the downloading run took of the served bytes rather than a
    digest of the cache's own re-serialisation — those differ for Davis by one
    trailing newline. A cache that is not an envelope is refused by name and path:
    reporting "no digest" for a population every published number rests on is the
    thing this field exists to prevent.
    """
    cached = cache.exists()
    if cached:
        origin = f"cached {kind} at {cache}"
        try:
            envelope = json.loads(cache.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"{name}: {origin} cannot be read back as JSON ({exc}); "
                "delete it and re-fetch"
            ) from exc
        if not isinstance(envelope, dict) or not envelope:
            raise RuntimeError(f"{name}: {origin} is empty or not a mapping")
        if set(envelope) != {"sha256", "payload"}:
            raise RuntimeError(
                f"{name}: {origin} is not this module's cache envelope — it carries no "
                "sha256 of the bytes it came from, so a report written from it could "
                "not name the payload it measured; delete it and re-fetch")
        payload, digest = envelope["payload"], envelope["sha256"]
    else:
        origin = f"downloaded {kind}"
        raw = _download(url)
        digest = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw)

    if not isinstance(payload, dict) or not payload:
        raise RuntimeError(f"{name}: {origin} is empty or not a mapping")

    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"sha256": digest, "payload": payload}))
    return payload, digest


def fetch_ligands(name: str, root: Path | None = None) -> tuple[dict[str, str], str]:
    """Raw `{dataset id: SMILES}` and its payload digest, from the cache or the network.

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
    return _cached_payload(name, SOURCES[name]["url"], cache, "ligand list")


def fetch_proteins(name: str, root: Path | None = None) -> tuple[dict[str, str], str]:
    """Raw `{protein key: sequence}` and its payload digest, from the cache or the network.

    Same cache-then-download shape as `fetch_ligands`, down to the refusals, and for
    a sharper reason: an empty or unreadable protein list would make *every* target
    read "absent", and "absent" is the answer that rules out injecting this dataset's
    matrix as measured negatives. A refusal that was skipped here would therefore
    close off D1 for all seven targets at once on the strength of a failed download.

    The keys are not of one kind across datasets — gene symbols for Davis, UniProt
    accessions for KIBA, as `SOURCES[name]["protein_key_kind"]` records — so nothing
    may compare two datasets' keys to each other.
    """
    if name not in SOURCES:
        raise RuntimeError(f"unknown external dataset {name!r}; known: {sorted(SOURCES)}")
    cache = Path(root or ".") / "data" / "external" / name / "proteins.json"
    return _cached_payload(name, SOURCES[name]["protein_url"], cache, "protein list")


def target_matches(
    name: str, panel_ids: dict[str, str], root: Path | None = None
) -> tuple[dict[str, list[str]], str]:
    """Which of this dataset's protein keys each panel member matched, and the digest.

    The sha256 of the protein payload travels out beside the matches because the
    report has to name the bytes this answer was read from, and this is the only call
    that reads them — asking `fetch_proteins` again for the digest would be a second
    read of a file whose first read is what produced the booleans.

    The keys are the evidence a bare boolean cannot carry, and for this measurement
    they are the difference between a fact and a hedge: Davis holds JAK2 and JAK3
    *only* as `JAK2(JH1domain-catalytic)` and `JAK3(JH1domain-catalytic)` — one
    catalytic-domain construct each, not the full-length protein — and JAK1 as its
    catalytic and pseudokinase domain constructs, while PIK3CB, PIK3CD and PIK3CG
    match bare symbols with no annotation at all. Which
    of the two a `true` is cannot be guessed, and a report that said only `true` would
    leave its reader re-fetching the protein list to find out — which is the whole
    point of writing the report down.

    **Why the gene symbol rather than the whole key.** A Davis key is a gene symbol
    that may stand alone (`PIK3CB`) or may name the construct assayed
    (`JAK1(JH1domain-catalytic)`, `PIK3CA(E542K)`, `ABL1(F317I)p` — an optional
    construct or mutant in parentheses, an optional `p` for phosphorylated). Matching
    whole keys reported JAK1, JAK2 and JAK3 absent from
    the real Davis list, which contains all three; that is a false negative on this
    function's whole question, on the one dataset D1 would use for the JAK panel, so
    the annotation is dropped before the comparison. The comparison itself is then
    equality against the member's name, case-folded, not a prefix test — `PIK3C2B`
    folds to `pik3c2b` and must never answer for `PIK3CB`.

    **An empty list is not proof of absence.** Davis keys its protein list by gene
    symbol, so the match is meaningful there; KIBA keys it by UniProt accession,
    against which a gene name cannot match even when the protein is in the dataset. A
    KIBA miss is therefore a miss of the *matching scheme*, and every caller — the
    printed line and the report's `target_coverage_note` — says so where the result is
    read. Resolving it would need a gene-to-accession mapping, which is a new external
    dependency and a separate decision; stating the limit is what this measurement
    owes its reader.

    `panel_ids` maps member name to ChEMBL *target* id, as `PanelSpec.members` gives
    them; the audit passes every registered panel's members merged into one mapping,
    since the answer is a property of the external dataset rather than of one panel.
    Only the names are matched — no external protein list is keyed by a ChEMBL target
    id, so there is nothing to join the ids against. They travel into the report
    beside the result so a reader can see which protein each name means.

    `root` is passed through to `fetch_proteins`, and a test that does not pass one
    reads whatever the audit last cached under the working directory.
    """
    proteins, digest = fetch_proteins(name, root=root)
    matched: dict[str, list[str]] = {member: [] for member in panel_ids}
    folded = {member.casefold(): member for member in panel_ids}
    for key in proteins:
        member = folded.get(key.split("(")[0].casefold())
        if member is not None:
            matched[member].append(key)
    return matched, digest


def target_coverage(
    name: str, panel_ids: dict[str, str], root: Path | None = None
) -> dict[str, bool]:
    """One boolean per panel member: does this dataset's protein list contain it?

    The booleans of `target_matches`, which is what the audit calls — it reports the
    matched keys beside them, because a `true` whose evidence is not written down is a
    claim its reader cannot check. Every caveat on reading these is on that function;
    an empty list, and so a `False`, is not by itself proof of absence.
    """
    matched, _ = target_matches(name, panel_ids, root=root)
    return {member: bool(keys) for member, keys in matched.items()}


def ligand_frame(name: str, root: Path | None = None) -> pd.DataFrame:
    """One row per external molecule: `dataset_id`, `smi`, `inchikey`.

    The frame's `attrs` carry the three things a report cannot be written without:
    `n_unparsed`, the molecules whose SMILES gave no InChIKey,
    `n_rows_before_collapse`, the parseable rows before duplicate keys were
    collapsed, and `sha256`, the digest of the served bytes these rows were parsed
    from. `len(frame)` is then molecules, and the difference against the payload's
    size is accounted for rather than lost.

    `attrs` is assigned to the final object on purpose. pandas does not promise that
    `attrs` survives `drop_duplicates`, so building the frame, filtering it, collapsing
    it and only then setting `attrs` is the order that is correct either way.
    """
    payload, digest = fetch_ligands(name, root=root)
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
        "sha256": digest,
    }
    return collapsed
