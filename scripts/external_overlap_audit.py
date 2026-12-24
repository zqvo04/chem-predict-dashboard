#!/usr/bin/env python3
"""D0: how much of Davis and KIBA has this repo already seen? (expansion plan section 10d/10e, step D0)

D1 and D2 both want an external affinity benchmark — Davis or KIBA — as the
population a single-target binding model is scored on. That is only an honest
population if this repo has not already trained on it. The repo's committed training
sets, its three sealed evaluation populations and its wide library are all molecule
sets with known provenance, so the question is answerable before any model exists:
count the external molecules that are already inside each of them, by InChIKey.

**Why this script is the whole point of asking early.** A number measured on a
dataset the models were trained on is not a measurement, it is a lookup that has to
be retracted after it has been believed (CLAUDE.md section 5). Running this first
means D1 can be scoped or refused on a number instead of a hunch.

**Identity is InChIKey.** Never SMILES, never a ChEMBL id — the panel catalogue
already drifted by 3 and 5 molecules on the salt/parent id split (STATE section 13a).
The id join below exists to show that drift rather than to rely on it.

**What this script may not do.** It writes exactly one file, under `assets/overlap/`,
and refuses to overwrite it: `.claude/hooks/asset_freeze.py` cannot see a write made
from inside a Python script (its own docstring says so), so that refusal has to live
here. Nothing is retrained and no asset is rebuilt; the measuring itself lives in
`src/data/overlap.py` (offline, committed parquet only) and `src/data/external.py`
(the one module that uses the network).

Run from the repository root — `external.fetch_ligands` caches relative to the
process's working directory, so a run from elsewhere builds a second cache tree:

    python scripts/external_overlap_audit.py davis
    python scripts/external_overlap_audit.py kiba [panel]
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import db                                            # noqa: E402
from src.data import external                                      # noqa: E402
from src.data import overlap as overlap_mod                        # noqa: E402
from src.loop_contract import code_version                         # noqa: E402
from src.panels import PanelSpec, get_panel                        # noqa: E402

# The committed side's provenance, pinned rather than read: `source.release` in the
# evidence store says ChEMBL_37 / 2026-07-28 (STATE section 15c), and the store is an
# optional dev artifact, so reading it would make the report's provenance depend on
# whether duckdb happens to be installed. The external side carries its own
# provenance (`source_url`) and the two are never merged — different releases,
# different papers, different fetches.
COMMITTED_RELEASE = "ChEMBL_37"
COMMITTED_RELEASE_RETRIEVED = "2026-07-28"


def _id_join(name: str, frame: pd.DataFrame) -> tuple[dict, str]:
    """`dataset_id` matches vs InChIKey matches against the evidence store.

    The two numbers side by side are what the salt/parent id drift looks like on a
    real external set: the same molecules, counted once through an id and once
    through the identity this repo actually uses.

    Both are `None` — never 0 — whenever the join could not be run at all, with the
    reason returned alongside. Zero overlap is the most consequential thing this
    script can emit and it must be impossible to produce it by not having the data.
    """
    # Stated whatever the store holds: Davis is keyed by PubChem CID, so its id-level
    # match is 0 by construction and the row says so rather than being left out.
    caveat = ""
    if external.SOURCES[name]["id_kind"] != "chembl_id":
        caveat = (f"{name} ids are {external.SOURCES[name]['id_kind']}, not ChEMBL ids, "
                  "so an id-level match is impossible by construction; ")

    if not db.exists():
        return ({"n_matched_by_dataset_id": None, "n_matched_by_inchikey": None},
                caveat + "store absent — not checked")

    with db.session(read_only=True, announce=False) as con:
        n_ids = con.execute(
            "SELECT count(mol_chembl_id) FROM molecule").fetchone()[0]
        stored_keys = {k for (k,) in con.execute("SELECT inchikey FROM molecule").fetchall()}
        stored_ids = {i for (i,) in con.execute(
            "SELECT mol_chembl_id FROM molecule WHERE mol_chembl_id IS NOT NULL"
        ).fetchall()}

    n_by_key = len(set(frame["inchikey"]) & stored_keys)

    # `mol_chembl_id` is written as NULL by `ingest._molecule_rows` and the committed
    # export's column is entirely null (measured; see scripts/release_increment_audit.py).
    # A 0 here would read as total id drift when it is an unpopulated column, so the
    # id side of the join is reported as not-checked instead.
    if n_ids == 0:
        return ({"n_matched_by_dataset_id": None, "n_matched_by_inchikey": n_by_key},
                caveat + "store's mol_chembl_id column is entirely NULL — "
                "id side not checked")

    return ({"n_matched_by_dataset_id": len(set(frame["dataset_id"]) & stored_ids),
             "n_matched_by_inchikey": n_by_key},
            caveat + f"ids joined against molecule.mol_chembl_id ({n_ids} non-null)")


def build_report(name: str, panel: PanelSpec) -> dict:
    """The whole measurement for one external dataset, as a plain dict.

    Pure given a cached download: `ligand_frame` is the only call that can reach the
    network, and `overlap` reads committed parquet only.
    """
    frame = external.ligand_frame(name)
    keys = set(frame["inchikey"])
    id_join, id_join_note = _id_join(name, frame)

    return {
        "dataset": name,
        "source_url": external.SOURCES[name]["url"],
        "id_kind": external.SOURCES[name]["id_kind"],
        "committed_release": COMMITTED_RELEASE,
        "committed_release_retrieved": COMMITTED_RELEASE_RETRIEVED,
        "code_version": code_version(),
        "measured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "panel": panel.name,
        "n_rows_before_collapse": int(frame.attrs["n_rows_before_collapse"]),
        "n_unparsed": int(frame.attrs["n_unparsed"]),
        "n_external": len(frame),
        "id_join": id_join,
        "id_join_note": id_join_note,
        "populations": [
            overlap_mod.overlap(keys, overlap_mod.population_keys(population, panel))
            for population in overlap_mod.POPULATIONS
        ],
    }


def print_report(report: dict) -> None:
    """The table a person reads, in the shape the other audits in scripts/ print."""
    print("=" * 78)
    print(f"D0 — {report['dataset']} against this repo's committed populations, by InChIKey")
    print("=" * 78)
    print(f"  external     {report['source_url']}")
    print(f"  ids          {report['id_kind']}")
    print(f"  committed    {report['committed_release']}, "
          f"retrieved {report['committed_release_retrieved']}")
    print(f"  panel        {report['panel']}")
    print(f"  code         {report['code_version']} at {report['measured_utc']}")
    print(f"  molecules    {report['n_external']} unique InChIKeys from "
          f"{report['n_rows_before_collapse']} parseable rows, "
          f"{report['n_unparsed']} unparsed")

    print(f"\n  {'population':24} {'n_population':>12} {'full':>8} {'skeleton':>9} "
          f"{'frac seen':>10}")
    for row in report["populations"]:
        print(f"  {row['population']:24} {row['n_population']:>12} "
              f"{row['n_overlap_full']:>8} {row['n_overlap_skeleton']:>9} "
              f"{row['frac_external_seen']:>10.4f}")

    def _count(value: object) -> str:
        return str(value) if value is not None else "not checked"

    print("\n  id join against the evidence store (molecule table)")
    print(f"  {'matched by dataset_id':24} "
          f"{_count(report['id_join']['n_matched_by_dataset_id']):>12}")
    print(f"  {'matched by inchikey':24} "
          f"{_count(report['id_join']['n_matched_by_inchikey']):>12}")
    print(f"  {report['id_join_note']}")

    print("\nHow to read this. `frac seen` is the full-key overlap over the external")
    print("molecules; the **skeleton** column is the leakage-relevant one, because the")
    print("deployed fingerprint (ECFP4, chirality off) cannot tell enantiomers apart")
    print("(STATE section 3d) — a model has effectively seen the mirror image of every")
    print("molecule it trained on. Overlap with a **sealed** population")
    print("(eval_split_eval, sealed_negatives, measured_negatives_eval, all G6")
    print("scoring-only) is the number that decides whether D1 may use this dataset at")
    print("all: a benchmark that sits inside the sealed evaluation population cannot")
    print("measure a model this repo trains. Overlap with `library` is not leakage by")
    print("itself — the library is JAK-shaped and built from 20 source targets, so it")
    print("says how much of the external set this repo could already screen.")


def write_report(report: dict, path: Path) -> None:
    """Write the machine-readable report, refusing to replace one that is already there.

    The refusal is this script's own: `.claude/hooks/asset_freeze.py` sees editor and
    shell writes but not a write made from inside a Python script, so a re-run is
    otherwise one `write_text` away from silently replacing a measurement that has
    been quoted. Delete the file deliberately to re-measure.
    """
    path = Path(path)
    if path.exists():
        raise SystemExit(
            f"{path} already exists — a written report is a measurement someone may "
            "already have quoted, and this script will not replace one. Delete it "
            "deliberately if you mean to re-measure.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {path}")


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in external.SOURCES:
        raise SystemExit(
            f"usage: python scripts/external_overlap_audit.py "
            f"<{'|'.join(external.SOURCES)}> [panel]")
    name = argv[0]
    panel = get_panel(argv[1] if len(argv) > 1 else "jak")

    report = build_report(name, panel)
    print_report(report)
    write_report(report, Path("assets") / "overlap" / f"{name}.json")


if __name__ == "__main__":
    main(sys.argv[1:])
