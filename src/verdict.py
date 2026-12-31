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

  1. no evidence, a refutation by a sealed negative, a similarity outside the buckets,
     or an isoform without a signed row  -> `insufficient`
  2. (a) fails, or (b) is below L for the band the molecule sits in -> `evidence_beside`
  3. otherwise -> `covered`

There is no promotion path. (a) caps the cell at its isoform grade; a high nn_sim can
never lift a cell past it. Only `covered` shows an interval.

Spec: docs/superpowers/specs/2026-12-31-verdict-and-stop-condition.md, 결정 2.
"""
from __future__ import annotations

import math

from .conformal import SIM_BUCKETS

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
