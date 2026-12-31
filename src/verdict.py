"""L3: grade one JAK isoform prediction cell, and say whether its interval may show.

The single-molecule screen used to print a number and an interval for every isoform
cell alike. That is the claim this module takes apart: an interval is a statement
about coverage, and the coverage we have measured is not the same in every isoform
and every similarity band. Each cell therefore gets one of three grades —
`covered`, `evidence_beside`, `insufficient` — and the grade decides whether the
interval is shown. The number itself is not hidden by this module's decisions except
where the app chooses to hide it for `insufficient`.

Two axes, both signed, and they do not share a number:

  (a) BEATS_LOOKUP — per isoform, does the model clearly beat a 1-NN lookup on the
      same molecules? STATE §20d / ROADMAP G18①. JAK1 and JAK2 do; JAK3 does not
      clearly, so JAK3 can never be `covered`. The comparison is not on identical
      training sets (§18f), so the only phrasing this module supports is "the model
      does not clearly beat a lookup on JAK3", never a claim about the lookup winning.

  (b) BAND_COVERAGE — conditional coverage of the 90 % interval, per nearest-neighbour
      similarity band (STATE §18d, G14). The bands are `conformal.SIM_BUCKETS`,
      imported, never redefined. L = 0.60 is the signed threshold below which an
      interval is not shown. L decides only whether an interval is printed; it does not
      lower an isoform grade and it does not hide the number.

Decision order is fixed and the default is `insufficient`:

  1. no usable structure, the molecule named in the sealed non-binder set for that
     isoform, a similarity outside the buckets, or an isoform without a signed
     row  -> `insufficient`
  2. (a) fails, or (b) is below L for the band the molecule sits in -> `evidence_beside`
  3. otherwise -> `covered`

There is no promotion path. (a) caps the cell at its isoform grade; a high nn_sim can
never lift a cell past it. Only `covered` shows an interval.

Spec: docs/superpowers/specs/2026-12-31-verdict-and-stop-condition.md, 결정 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import evidence
from .conformal import SIM_BUCKETS
from .data import panel_data
from .panels import PanelSpec
from .standardize import inchikey_of

COVERED = "covered"
EVIDENCE_BESIDE = "evidence_beside"
INSUFFICIENT = "insufficient"

# Signed design §결정 2, axis (a). Copied, not recomputed.
BEATS_LOOKUP: dict[str, bool] = {"JAK1": True, "JAK2": True, "JAK3": False}

# STATE §18d, axis (b): conditional coverage per SIM_BUCKETS band, in bucket order.
BAND_COVERAGE: dict[str, tuple[float, float, float, float]] = {
    "JAK1": (0.662, 0.637, 0.675, 0.778),
    "JAK2": (0.524, 0.590, 0.738, 0.699),
    "JAK3": (0.629, 0.386, 0.524, 0.672),
}

# Signed design §결정 2: the interval is suppressed in a band whose coverage is below L.
L = 0.60


def band_coverage(isoform: str, nn_sim: float) -> float | None:
    """Coverage of the band `nn_sim` sits in, or None if there is no such band.

    Bands are half-open as in SIM_BUCKETS: [lo, hi). NaN and out-of-range values
    fall through every bucket and return None.
    """
    cells = BAND_COVERAGE.get(isoform)
    if cells is None or math.isnan(nn_sim):
        return None
    for (lo, hi), cov in zip(SIM_BUCKETS, cells):
        if lo <= nn_sim < hi:
            return cov
    return None


def grade(isoform: str, nn_sim: float, *, has_evidence: bool, refuted_by_seal: bool) -> str:
    """Grade one isoform cell. Order is fixed; see the module docstring."""
    if refuted_by_seal or not has_evidence:
        return INSUFFICIENT
    cov = band_coverage(isoform, nn_sim)
    if cov is None:
        return INSUFFICIENT
    if not BEATS_LOOKUP.get(isoform, False) or cov < L:
        return EVIDENCE_BESIDE
    return COVERED


def shows_interval(grade_value: str) -> bool:
    """Only `covered` cells print an interval."""
    return grade_value == COVERED


# --------------------------------------------------------------------------- #
# The cell input adapter: what a real molecule supplies to `grade`
# --------------------------------------------------------------------------- #

# The two reason codes the spec signs. Both strings are fixed; what they mean in
# this code is narrower than they read, and the screen says so rather than the
# strings being rewritten:
#   * `no_similar_training_molecule` — `evidence.neighbours` applies no similarity
#     floor, it returns the k nearest whatever they are, so in practice this fires
#     only where there is no usable structure to search from.
#   * `refuted_by_sealed_negative` — a *membership* fact: this molecule is named in
#     the sealed non-binder records for this isoform. Nothing here compares the
#     prediction to that record's `pchembl_upper`, so no cell is checked against the
#     bound and none is shown to contradict it. Scoring the sealed population is a
#     budgeted act (design decision 3) and this module does not spend it.
REASON_NO_EVIDENCE = "no_similar_training_molecule"
REASON_SEALED_NEGATIVE = "refuted_by_sealed_negative"


@dataclass(frozen=True)
class CellVerdict:
    """One isoform cell's grade, and what the app needs to render it."""
    isoform: str
    grade: str
    reason: str | None
    # Carried for a caller that needs it, and deliberately invisible in the app: it
    # is a §18d figure, and printing one in `app.py` is what the Global Constraints
    # and the tripwires in tests/test_verdict.py forbid. The tripwire matches the
    # `.3f` spelling only, so a rendered "66.2 %" would slip past it — the guard is
    # that no screen reads this field.
    coverage: float | None
    show_interval: bool


def _sealed_isoforms(smiles: str, panel: PanelSpec) -> frozenset[str]:
    """The panel isoforms whose sealed non-binder records name this molecule.

    A membership read for one query molecule, keyed on InChIKey (D13) — not a
    SMILES string and not a ChEMBL id. No statistic is computed over the sealed
    frame, so this does not score the sealed population.

    A panel with no sealed file names nothing: absence of a seal is an absence,
    not evidence, so the lookup returns nothing and the cells grade on their
    evidence alone.
    """
    key = inchikey_of(smiles)
    if key is None:
        return frozenset()
    try:
        frame = panel_data.load_sealed_negatives(panel)
    except FileNotFoundError:
        return frozenset()
    return frozenset(frame.loc[frame["inchikey"] == key, "isoform"])


def grade_isoforms(smiles: str, nn_sims: dict[str, float],
                   panel: PanelSpec) -> dict[str, CellVerdict]:
    """Grade every isoform cell of one molecule, in the panel's own order.

    `has_evidence` is whether any training molecule came back from
    `evidence.neighbours`. That call has no similarity floor — it returns the k
    nearest whatever they are — so the live meaning of a false here is *no usable
    structure*: RDKit could not build a molecule to search from. Such a cell is
    `insufficient` rather than falling through to `covered`.

    A similarity `nn_sims` does not give — the isoform left out, or mapped to
    None — is passed on as NaN, never as None: `grade` reads it with
    `math.isnan`, which raises on None, and NaN then finds no band, which is the
    `insufficient` default. Reason codes attach only to
    `insufficient` cells, and the sealed record is named ahead of absent evidence
    — the same order the grade itself is decided in.
    """
    refuted = _sealed_isoforms(smiles, panel)
    out: dict[str, CellVerdict] = {}
    for isoform in panel.isoforms:
        value = nn_sims.get(isoform)
        nn_sim = float("nan") if value is None else float(value)
        has_evidence = bool(evidence.neighbours(smiles, isoform, panel).neighbours)
        refuted_by_seal = isoform in refuted
        grade_value = grade(isoform, nn_sim, has_evidence=has_evidence,
                            refuted_by_seal=refuted_by_seal)
        # Both causes already force INSUFFICIENT, and the seal is named first.
        reason = None
        if refuted_by_seal:
            reason = REASON_SEALED_NEGATIVE
        elif not has_evidence:
            reason = REASON_NO_EVIDENCE
        out[isoform] = CellVerdict(isoform=isoform, grade=grade_value, reason=reason,
                                   coverage=band_coverage(isoform, nn_sim),
                                   show_interval=shows_interval(grade_value))
    return out
