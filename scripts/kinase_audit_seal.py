"""Seal the Davis kinase audit sets — before the models that will be scored on them.

Thirteen targets (design §5a): ten kinases this repository has no model for, and the
three JAK isoforms it does. The nine modelless ones are the reason this runs now:
**now is the only moment they can be sealed**, because a population written down after
the model exists is a population the model may have been chosen against.

**The column table is the authority, not a derivation.** `COLUMNS` is design §5a's
table copied out. No casing or lookup rule produces `p38-alpha` from `p38a`, and
VEGFR2's gene name is KDR, so a derived key would silently seal a different protein.
`FLT1` is VEGFR1 and is not here. JAK has no bare symbol column at all — only
constructs — so the three JAK entries name the JH1 catalytic domain; the JH2
pseudokinase column is excluded (design §5a: one molecule reads 49 nM at JH2 and
6000 nM at JH1, so mixing them manufactures a contradiction that is not there).

**All 68 rows, undeducted.** Davis molecules sit in three training populations and all
three come out at scoring time — but the subtraction belongs to the *model*, and nine
of these targets have no model yet. So the manifest records the subtraction **rule**
(design §5c) and never a subtracted count: baking today's subtraction into the seal is
exactly the leakage this design exists to avoid.

**Two refusals, both this script's own**, in this order and both before any `mkdir`:
a dirty working tree, then an existing file. `.claude/hooks/asset_freeze.py` sees
editor and shell writes but not a write made from inside a Python process, so a script
that writes under `assets/` carries its own. The dirty-tree refusal exists because the
manifest stamps `code_version`: a seal written from a dirty tree names a commit that
could not have produced it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import davis_matrix, external                        # noqa: E402
from src.loop_contract import code_version                         # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = _ROOT / "assets" / "kinase_audit"

# Design §5a's table, verbatim. Nothing here is derived from a gene symbol.
COLUMNS: dict[str, str] = {
    "SRC": "SRC", "p38a": "p38-alpha", "ABL1": "ABL1", "VEGFR2": "VEGFR2",
    "BTK": "BTK", "AURKA": "AURKA", "MET": "MET", "ALK": "ALK",
    "PIM1": "PIM1", "GSK3B": "GSK3B",
    "JAK1": "JAK1(JH1domain-catalytic)",
    "JAK2": "JAK2(JH1domain-catalytic)",
    "JAK3": "JAK3(JH1domain-catalytic)"}

# Design §5c, as a sentence rather than as numbers. The granularity is the load-bearing
# half: the deployed fingerprint is stereo-blind, so a trained molecule's mirror image
# is effectively trained, and a full-key subtraction leaves it in the audit set.
SUBTRACTION_RULE = (
    "Subtract at scoring time, per model, never here: the seal is all 68 rows "
    "undeducted. For a scored model, remove (1) that model's training population — "
    "the union train_JAK1 u JAK2 u JAK3 for the gate, which is one model, and only "
    "train_JAK<i> for an isoform regressor — (2) the gate's presumed negatives "
    "(overlap population gate_presumed_negatives) and (3) the gate's positives "
    "(gate_positives). Match on the InChIKey skeleton, its first 14 characters: the "
    "deployed fingerprint (ECFP4, chirality off) cannot tell enantiomers apart, so "
    "the mirror image of a trained molecule is trained. Full-key counts may be "
    "reported alongside; scoring is on skeleton. Deducted counts are deliberately "
    "absent from this manifest -- nine of these thirteen targets have no model yet, "
    "and a count baked in today is the leakage this design exists to avoid.")

ASSAY = "Kd"

# The digests the committed manifest stamps for the two payloads fetched here, pinned
# so a later seal cannot stamp a digest the cache asserts about itself. `fetch_ligands`
# and `fetch_proteins` read `data/external/davis/*.json` once it exists (gitignored, so
# nothing pins it), and `external._cached_payload` returns the digest stored in that
# envelope rather than recomputing it from the bytes. The ligand digest happens to be
# corroborated by `assets/overlap/davis.json`; the protein digest has no such check,
# which is why both are asserted against these constants before a manifest is written.
EXPECTED_SHA256 = {
    "ligands": "141094d99510a52091d2ea1b05be7c1f66b2c5fcaeeeb261eaf4cbf2128bde6d",
    "proteins": "187cedeee10cd3b58af915a2861a5ed0c4ff42a2d728f4dea5e0b47e3d75b291",
}

# Davis 2011 at the pinned commit is 68 ligands × 442 proteins, and the seal is one row
# per ligand. A seal shorter than this means a ligand was dropped — an unparseable
# SMILES is the live path (`matrix_frame` counts those into `n_unparsed`) — which makes
# the audit set smaller than the one the design pre-registered. `main` refuses it
# rather than leaving the count in the manifest for a reader to notice.
N_LIGANDS = 68


def build_seal(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """One target's 68 rows out of the long matrix frame, in the design §7 column order.

    `assay` is the literal `"Kd"`: Davis `Y` is a dissociation constant throughout, and
    a column saying so is what keeps a later join from pooling it with the mixed assay
    types this repository has already been burned by (CLAUDE.md §5).
    """
    column = COLUMNS[target]
    rows = frame[frame["protein_key"] == column].copy()
    rows["target"] = target
    rows["davis_column"] = column
    rows["assay"] = ASSAY
    return rows[[
        "inchikey", "target", "davis_column", "davis_row", "assay",
        "kd_nm", "pkd", "is_censored", "smi",
    ]].reset_index(drop=True)


def _dirty_paths() -> list[str]:
    """Everything `git status --porcelain` reports, minus this script's own seals.

    `assets/kinase_audit/` is excluded because writing the seals is what makes it
    dirty: the thirteenth target would otherwise be refused on account of the first
    twelve. What has to be clean is everything that could have *produced* a seal.

    Matched against the **path field**, following `external_overlap_audit._is_report`:
    a substring test would drop any line that merely mentions the directory — a rename
    whose other side is a seal, or an unrelated `docs/assets/kinase_audit/notes.md` —
    and a dropped line is a dirty file the seal would then be stamped over. Porcelain
    writes a rename as `R  old -> new`; both sides have to be seals for the line to be
    one.
    """
    completed = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=_ROOT, capture_output=True, text=True, check=True)
    prefix = f"{REPORT_DIR.relative_to(_ROOT).as_posix()}/"

    def _is_seal(line: str) -> bool:
        return all(part.strip().strip('"').startswith(prefix)
                   for part in line[3:].split(" -> "))

    return [line for line in completed.stdout.splitlines()
            if line.strip() and not _is_seal(line)]


def _refuse_dirty(dirty: tuple[str, ...] | list[str]) -> None:
    """The first refusal. The manifest records HEAD, so a dirty tree would stamp a
    commit that could not have written the seal."""
    if dirty:
        listed = "\n  ".join(dirty)
        raise SystemExit(
            "the working tree is dirty, and the manifest records HEAD at run time, so "
            "this seal would name a commit that could not have written it. Commit or "
            f"stash these first:\n  {listed}")


def write_seal(frame: pd.DataFrame, target: str, out_dir: Path,
               dirty: tuple[str, ...] | list[str]) -> Path:
    """Write one target's parquet, refusing a dirty tree first and an overwrite second.

    `dirty` is passed in rather than computed here so that the thirteen writes make one
    `git status` call, and so the refusal is testable without a dirty checkout.

    Both refusals come before `mkdir`: a script that creates its output directory and
    *then* refuses has already changed the tree it was complaining about.
    """
    _refuse_dirty(dirty)

    out_dir = Path(out_dir)
    path = out_dir / f"{target}.parquet"
    if path.exists():
        raise SystemExit(
            f"{path} already exists — a sealed audit set is scoring-only, and a "
            "re-run that replaced one would replace the population a model is "
            "measured against. Delete it deliberately if you mean to re-seal.")

    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def main() -> None:
    # Both refusals first, before the download and before any `mkdir`: dirty tree,
    # then existing seal.
    dirty = _dirty_paths()
    _refuse_dirty(dirty)
    manifest_path = REPORT_DIR / "manifest.json"
    if manifest_path.exists():
        raise SystemExit(
            f"{manifest_path} already exists — the seal is written once. Delete it "
            "deliberately if you mean to re-seal.")

    frame = davis_matrix.matrix_frame()
    _, ligand_digest = external.fetch_ligands("davis")
    _, protein_digest = external.fetch_proteins("davis")

    drifted = {name: got for name, got in (("ligands", ligand_digest),
                                           ("proteins", protein_digest))
               if got != EXPECTED_SHA256[name]}
    if drifted:
        raise SystemExit(
            f"the pinned payload's sha256 is not what this seal expects: {drifted} "
            f"(expected {EXPECTED_SHA256}). Either the upstream bytes at the pinned "
            "commit moved — a finding about the seal's provenance, not a reason to "
            "stamp the new digest — or a gitignored cache under data/external/ is "
            "serving a payload nobody pinned. Investigate before re-sealing.")

    missing = [c for c in COLUMNS.values() if (frame["protein_key"] == c).sum() == 0]
    if missing:
        raise SystemExit(
            "these design §5a columns are not in the Davis protein keys: "
            f"{missing}. The table is the authority — do not substitute a key.")

    seals = {target: build_seal(frame, target) for target in COLUMNS}
    short = {t: len(rows) for t, rows in seals.items() if len(rows) != N_LIGANDS}
    if short:
        raise SystemExit(
            f"the Davis ligand mapping has {N_LIGANDS} molecules and these seals are "
            f"not that long: {short} (n_unparsed={frame.attrs['n_unparsed']}). A seal "
            "short by a dropped ligand is a smaller audit set than the one this "
            "design pre-registered; refusing rather than writing it and noting the "
            "count in the manifest, which nobody rereads.")

    for target, rows in seals.items():
        path = write_seal(rows, target, REPORT_DIR, dirty)
        print(f"{target:>8}  {len(rows):>3} rows  "
              f"{int(rows.is_censored.sum()):>3} censored  "
              f"{int((~rows.is_censored).sum()):>3} measured  -> {path.name}")

    manifest = {
        "commit": external.DEEPDTA_COMMIT,
        "sha256": {
            "ligands": ligand_digest,
            "proteins": protein_digest,
            "matrix": frame.attrs["sha256"],
        },
        "columns": COLUMNS,
        "assay": ASSAY,
        "floor_nm": davis_matrix.FLOOR_NM,
        "n_rows_per_target": {t: len(rows) for t, rows in seals.items()},
        "n_unparsed": frame.attrs["n_unparsed"],
        "n_collapsed": frame.attrs["n_collapsed"],
        "subtraction_rule": SUBTRACTION_RULE,
        "code_version": code_version(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nwrote {manifest_path}")


if __name__ == "__main__":
    sys.exit(main())
