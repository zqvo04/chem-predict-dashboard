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
and refuses twice: to overwrite an existing report, and to write one at all from a
dirty working tree, since `code_version` records HEAD at run time and would otherwise
name a commit that could not have produced the numbers. `.claude/hooks/asset_freeze.py`
cannot see a write made from inside a Python script (its own docstring says so), so
both refusals have to live here. Nothing is retrained and no asset is rebuilt; the measuring itself lives in
`src/data/overlap.py` (offline, committed parquet only) and `src/data/external.py`
(the one module that uses the network).

Run from the repository root — `external.fetch_ligands` caches relative to the
process's working directory, so a run from elsewhere builds a second cache tree:

    python scripts/external_overlap_audit.py davis
    python scripts/external_overlap_audit.py kiba [panel]
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import db                                            # noqa: E402
from src.data import external                                      # noqa: E402
from src.data import overlap as overlap_mod                        # noqa: E402
from src.loop_contract import code_version                         # noqa: E402
from src.panels import PANELS, PanelSpec, get_panel                # noqa: E402

# The committed side's provenance, pinned rather than read: `source.release` in the
# evidence store says ChEMBL_37 / 2026-07-28 (STATE section 15c), and the store is an
# optional dev artifact, so reading it would make the report's provenance depend on
# whether duckdb happens to be installed. The external side carries its own
# provenance (`source_url`) and the two are never merged — different releases,
# different papers, different fetches.
COMMITTED_RELEASE = "ChEMBL_37"
COMMITTED_RELEASE_RETRIEVED = "2026-07-28"

# Anchored on the repository, not on the working directory: the report is a
# measurement of *this* checkout's committed assets, and a run from a subdirectory
# would otherwise write a second `assets/overlap/` tree instead of meeting the
# refusal in `write_report`. Same hazard the fetcher's cache has, same fix.
_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = _ROOT / "assets" / "overlap"
SCRIPT = "scripts/external_overlap_audit.py"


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

    # The store is gitignored, so without this clause `n_matched_by_inchikey` reads
    # as a number off an unreproducible local file. It is not: the store rebuilds
    # from the committed evidence export, and naming the command is what lets a
    # reader get the same population rather than take the figure on trust
    # (CLAUDE.md §5 — population, seal, script).
    restore = ("; the store is gitignored but rebuilds from the committed evidence "
               "export with `python -m src.data.db --restore` (STATE 부록), so the "
               "InChIKey side is reproducible")

    if not db.exists():
        return ({"n_matched_by_dataset_id": None, "n_matched_by_inchikey": None},
                caveat + "store absent — not checked" + restore)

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
                "id side not checked" + restore)

    return ({"n_matched_by_dataset_id": len(set(frame["dataset_id"]) & stored_ids),
             "n_matched_by_inchikey": n_by_key},
            caveat + f"ids joined against molecule.mol_chembl_id ({n_ids} non-null)"
            + restore)


def _population_row(name: str, keys: set[str], panel: PanelSpec) -> dict:
    """One population's counts, with the seal and the two fractions beside them.

    `seal` is `POPULATIONS[name]` carried verbatim: it names the committed file and,
    where there is one, the sealing script and G6. Without it the artifact publishes
    a number whose population a reader cannot name without opening the source — the
    CLAUDE.md section 5 test, word for word, and stdout does not travel with the JSON.

    `n_population_rows` is `KeySet.n_rows`, so `sealed_negatives` (744 rows, ~414
    molecules) can be checked against the file it comes from; the two differing is a
    property of that population rather than noise.

    `frac_population_seen` is the seal-side fraction of the same overlap, and it is
    the one that decides anything: the external-side fraction divides the same
    numerator by the external set, usually much the larger denominator, so it is
    usually much the smaller number, and publishing only it invites exactly the
    misreading this report exists to prevent — what matters is how much of a sealed
    population this dataset contains, because that is what says whether the
    population can still score a model. No new measurement: both operands are
    already in the row, and no figure is quoted here, since a number travels with
    the script that reproduces it rather than with a docstring that goes stale the
    first time a population changes.
    """
    population = overlap_mod.population_keys(name, panel)
    row = overlap_mod.overlap(keys, population)
    row["seal"] = overlap_mod.POPULATIONS[name]
    row["n_population_rows"] = population.n_rows
    row["frac_population_seen"] = (
        row["n_overlap_full"] / row["n_population"] if row["n_population"] else 0.0)
    return row


def _targets_block(name: str) -> dict:
    """Does this dataset's protein list contain the proteins this repo models?

    D1 is "inject the complete matrix as measured negatives", which is impossible for
    any target the external dataset does not contain — so the count comes before the
    design (ROADMAP section 4 근거 ①), and it is two file reads.

    The members come from the registered panels rather than from the `panel`
    argument, and from all of them: the measurement is a property of the external
    dataset, not of the panel this run happens to be scoped to, and the same two file
    reads answer it for every target at once. A hard-coded list would answer it only
    for the panels that existed when this script was written.

    `matched_keys` is why a `true` here is checkable: Davis holds JAK2 and JAK3 only
    as `JAK2(JH1domain-catalytic)` and `JAK3(JH1domain-catalytic)`, and JAK1 as its
    catalytic and pseudokinase domain constructs, so for the three targets the
    injection idea would actually use, "may be a construct" is "is one".
    The keys say which, in the artifact, so the reader does not re-fetch the protein
    list to find out — and `target_coverage_note` then describes the data rather than
    hedging about it.

    A `False` still means two different things in the two reports: an absence in
    Davis, and in KIBA a name that could not have matched an accession in the first
    place. Reporting a KIBA `False` as absence would retire D1 for a target that may
    well be in the dataset, so the note says so where the booleans are read.
    """
    panel_ids = {name_: cid for panel in PANELS.values() for name_, cid in panel.members}
    # Last-wins would silently drop one of two panels' members under a shared name and
    # leave `n_members` undercounting the targets this block claims to have answered
    # for. JAK and PI3K are disjoint today; this is what notices the day they are not.
    declared = sum(len(panel.members) for panel in PANELS.values())
    if len(panel_ids) != declared:
        raise SystemExit(
            f"{declared} panel members across {sorted(PANELS)} collapse to "
            f"{len(panel_ids)} names — two panels share a member name, and this block "
            "would answer for one of them while counting both. Key the coverage by "
            "panel before re-running.")

    matched, protein_sha256 = external.target_matches(name, panel_ids)
    coverage = {member: bool(keys) for member, keys in matched.items()}
    key_kind = external.SOURCES[name]["protein_key_kind"]

    if key_kind == "gene_symbol":
        caveat = ("a key is a gene symbol that may stand alone (PIK3CB) or may name "
                  "the construct or mutant assayed (JAK1(JH1domain-catalytic), "
                  "PIK3CA(E542K)), and members are matched against the symbol before "
                  "any annotation, so a false here is an absence from the dataset "
                  "while `matched_keys` shows what each true stands on — here JAK1 "
                  "rests on its catalytic and pseudokinase domain constructs, JAK2 "
                  "and JAK3 on a catalytic-domain construct each, and none of the "
                  "three on the full-length protein")
    else:
        caveat = ("members are matched against those keys by gene name, which cannot "
                  f"match a {key_kind} even when the protein is in the dataset — a "
                  "false here is a miss of the matching scheme, not proof of absence; "
                  "resolving it needs a gene-to-accession mapping that this "
                  "measurement deliberately does not invent")

    return {
        "protein_url": external.SOURCES[name]["protein_url"],
        "protein_sha256": protein_sha256,
        "protein_key_kind": key_kind,
        "panel_ids": panel_ids,
        "coverage": coverage,
        "matched_keys": matched,
        "n_members": len(panel_ids),
        "n_covered": sum(coverage.values()),
        "target_coverage_note": f"{name} keys its protein list by {key_kind}; {caveat}.",
    }


def build_report(name: str, panel: PanelSpec) -> dict:
    """The whole measurement for one external dataset, as a plain dict.

    Pure given a cached download: `ligand_frame` and `_targets_block` are the only
    calls that can reach the network, and `overlap` reads committed parquet only.
    """
    frame = external.ligand_frame(name)
    keys = set(frame["inchikey"])
    id_join, id_join_note = _id_join(name, frame)

    return {
        "dataset": name,
        "source_url": external.SOURCES[name]["url"],
        # The commit as its own field rather than only inside the URL: a reader
        # should see which state of DeepDTA this is without parsing a path, and the
        # digest is of the bytes that URL served, taken before anything parsed them
        # (src/data/external.py). Together they are what `source_url` alone was not —
        # a name for the external population that cannot move under the numbers.
        "source_commit": external.SOURCES[name]["commit"],
        "source_sha256": frame.attrs["sha256"],
        "id_kind": external.SOURCES[name]["id_kind"],
        "committed_release": COMMITTED_RELEASE,
        "committed_release_retrieved": COMMITTED_RELEASE_RETRIEVED,
        "code_version": code_version(),
        "script": SCRIPT,
        "measured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "panel": panel.name,
        "n_rows_before_collapse": int(frame.attrs["n_rows_before_collapse"]),
        "n_unparsed": int(frame.attrs["n_unparsed"]),
        "n_external": len(frame),
        "id_join": id_join,
        "id_join_note": id_join_note,
        "targets": _targets_block(name),
        "populations": [
            _population_row(population, keys, panel)
            for population in overlap_mod.POPULATIONS
        ],
    }


def print_report(report: dict) -> None:
    """The table a person reads, in the shape the other audits in scripts/ print."""
    print("=" * 78)
    print(f"D0 — {report['dataset']} against this repo's committed populations, by InChIKey")
    print("=" * 78)
    print(f"  external     {report['source_url']}")
    print(f"  commit       {report['source_commit']}")
    print(f"  ligand sha   {report['source_sha256']}")
    print(f"  protein sha  {report['targets']['protein_sha256']}")
    print(f"  ids          {report['id_kind']}")
    print(f"  committed    {report['committed_release']}, "
          f"retrieved {report['committed_release_retrieved']}")
    print(f"  panel        {report['panel']}")
    print(f"  code         {report['code_version']} at {report['measured_utc']}")
    print(f"  molecules    {report['n_external']} unique InChIKeys from "
          f"{report['n_rows_before_collapse']} parseable rows, "
          f"{report['n_unparsed']} unparsed")

    print(f"\n  {'population':23} {'n_pop':>8} {'full':>6} {'skel':>6} "
          f"{'n_raw':>8} {'raw':>6} {'frac ext':>9} {'frac pop':>9} {'unparsed':>8}")
    for row in report["populations"]:
        print(f"  {row['population']:23} {row['n_population']:>8} "
              f"{row['n_overlap_full']:>6} {row['n_overlap_skeleton']:>6} "
              f"{row['n_population_raw']:>8} {row['n_overlap_full_raw']:>6} "
              f"{row['frac_external_seen']:>9.4f} {row['frac_population_seen']:>9.4f} "
              f"{row['n_unparsed']:>8}")

    def _count(value: object) -> str:
        return str(value) if value is not None else "not checked"

    print("\n  id join against the evidence store (molecule table)")
    print(f"  {'matched by dataset_id':24} "
          f"{_count(report['id_join']['n_matched_by_dataset_id']):>12}")
    print(f"  {'matched by inchikey':24} "
          f"{_count(report['id_join']['n_matched_by_inchikey']):>12}")
    print(f"  {report['id_join_note']}")

    targets = report["targets"]
    present = [name for name, seen in targets["coverage"].items() if seen]
    absent = [name for name, seen in targets["coverage"].items() if not seen]
    print(f"\n  targets this repo models, in the {report['dataset']} protein list "
          f"({targets['n_covered']} of {targets['n_members']})")
    print(f"  {'present':24} {', '.join(present) or 'none'}")
    print(f"  {'absent':24} {', '.join(absent) or 'none'}")
    for member in present:
        keys = targets["matched_keys"][member]
        shown = ", ".join(keys[:3])
        if len(keys) > 3:
            shown += f", +{len(keys) - 3} more"
        print(f"    {member:22} {shown}")
    print(f"  {targets['target_coverage_note']}")

    print("\nHow to read this. `frac ext` is the full-key overlap over the external")
    print("molecules and `frac pop` is the same overlap over the population. Read both:")
    print("the seal-side fraction says how much of a sealed population this dataset")
    print("contains, and it can be far the larger of the two. `unparsed` is the")
    print("population's own un-keyable rows, counted not dropped, so an understated")
    print("`n_pop` is visible here rather than silent. `n_raw` and `raw` are the same")
    print("population size and full-key overlap taken against the keys a naive join on")
    print("the committed `smi` column would produce, since those SMILES are ~0.5 %")
    print("un-standardised — reported, never matched on; which of the two is larger is")
    print("a finding about provenance. The **skeleton** column is the")
    print("leakage-relevant one, because the deployed fingerprint (ECFP4, chirality")
    print("off) cannot tell enantiomers apart (STATE section 3d) — a model has")
    print("effectively seen the mirror image of every molecule it trained on.")
    print("Overlap with a **sealed** population")
    print("(eval_split_eval, sealed_negatives, measured_negatives_eval, all G6")
    print("scoring-only) is the number that decides whether D1 may use this dataset at")
    print("all: a benchmark that sits inside the sealed evaluation population cannot")
    print("measure a model this repo trains. Overlap with `library` is not leakage by")
    print("itself — the library is JAK-shaped and built from 20 source targets, so it")
    print("says how much of the external set this repo could already screen.")


def _dirty_paths() -> list[str]:
    """Everything `git status --porcelain` reports, minus this script's own reports.

    `assets/overlap/` is excluded because regenerating is exactly what makes it
    dirty: the old report is deleted and the new one written, and on the second
    dataset the first dataset's freshly written file is a modification. What has to
    be clean is everything that could have *produced* a report, which is everything
    else. Returns the porcelain lines whole, so the refusal can name the paths and
    their status letters rather than a count.
    """
    completed = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=_ROOT, capture_output=True, text=True, check=True)
    prefix = f"{REPORT_DIR.relative_to(_ROOT).as_posix()}/"

    def _is_report(line: str) -> bool:
        """Does this porcelain line name only files under the reports directory?

        Matched against the **path field**, not against the whole line. A substring
        test drops any line that merely contains `assets/overlap/` somewhere — a
        rename whose other side is a report, or an unrelated path such as
        `docs/assets/overlap/notes.md` — and a dropped line is a dirty file the
        report would then be stamped over. Porcelain writes a rename as
        `R  old -> new`; both sides have to be reports for the line to be one.
        """
        return all(part.strip().strip('"').startswith(prefix)
                   for part in line[3:].split(" -> "))

    return [line for line in completed.stdout.splitlines()
            if line.strip() and not _is_report(line)]


def write_report(report: dict, path: Path) -> None:
    """Write the machine-readable report, refusing to replace one or to date a dirty tree.

    Two refusals, both this script's own: `.claude/hooks/asset_freeze.py` sees editor
    and shell writes but not a write made from inside a Python script.

    The first is overwriting. A re-run is otherwise one `write_text` away from
    silently replacing a measurement that has been quoted. Delete the file
    deliberately to re-measure.

    The second is the working tree. `code_version` is `git rev-parse --short HEAD`,
    so a report written from a dirty tree stamps a commit that could not have
    produced it — a reader who checks out that SHA gets different code and cannot
    reproduce the number. Committing the code first is now the only way to get a
    report out of this script, which is the discipline the two-commit order asks for
    without depending on whoever runs it next remembering. A refusal rather than a
    `dirty: true` field on purpose: this repo refuses rather than annotates, the seal
    scripts included, and an artifact that records its own untrustworthiness is still
    one somebody will quote.

    **What the second refusal does not cover.** Git sees tracked files, and two of
    this measurement's inputs are gitignored: the external protein and ligand cache
    under `data/external/` and the evidence store `data/chem.duckdb` (.gitignore).
    The target coverage reads the first and the id join reads the second, so a stale
    or hand-edited cache or store still yields a report that a clean SHA vouches for.
    Closing that needs the inputs' own digests in the report, which is a separate
    decision; the limit is stated here rather than papered over. What the check does
    cover is every tracked file — the script, the overlap engine, the fetcher and the
    committed assets the populations are read from.
    """
    dirty = _dirty_paths()
    if dirty:
        listed = "\n  ".join(dirty)
        raise SystemExit(
            "the working tree is dirty, and `code_version` records HEAD at run time, "
            "so this report would name a commit that could not have written it. "
            f"Commit or stash these first:\n  {listed}")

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
    write_report(report, REPORT_DIR / f"{name}.json")


if __name__ == "__main__":
    main(sys.argv[1:])
