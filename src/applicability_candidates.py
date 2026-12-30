"""R4: the applicability-domain candidates, measured — never the deployed rule itself.

Design: `docs/superpowers/specs/2026-12-30-r4-ad-candidate-design.md`
(pre-registered in commit `8317780`, before this module existed).

`src/applicability.py` holds the rule this repository ships, and nothing here
touches it (G0). Nor does anything here read the committed AD references in
`assets/ad_reference/jak/*.npz`: they are built from the **whole** isoform dataset, so every
sealed-fold molecule is its own nearest neighbour and in-domain by construction
(design §6a). That may be the right answer in production for "have we seen this
molecule"; it cannot measure how well the domain check performs.

Two rules shape this module:

* **A threshold is never chosen on the population it is scored on** (G15). The
  calibration fold is halved by scaffold: one half sets the conformal `q`, the
  other sets thresholds and is where coverage is read. The design's first draft
  used the whole calibration fold for both, which pins coverage near 0.90 by
  construction and would have returned "0 % rejection" for every candidate.
* **Every score points the same way** — larger means more uncertain — or a
  comparison at a matched rejection rate compares nothing.
"""
from __future__ import annotations

import numpy as np
from rdkit.DataStructs import BulkTanimotoSimilarity
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from . import applicability, reliability
from .models.scaffold_split import scaffold_split

CAL_SPLIT_FRAC = 0.5      # design §3a: half sets q, half sets thresholds
K_NEIGHBOURS = 5          # design §5a: one seat above the current rule's k = 1
PCA_COMPONENTS = 50       # design §5a: 2048 bits have no invertible covariance at n < p

#: The eight candidates, in the design's order (§5a). Every one is oriented so that
#: **larger means more uncertain** — similarity-shaped scores enter as `1 - x`.
#: Without that, a comparison at a matched rejection rate compares nothing.
CANDIDATES = (
    "nn_distance",               # 1  the current signal: 1 - max Tanimoto
    "leverage_descriptor",       # 2  hat value over the 7 physchem descriptors
    "ensemble_std",              # 3  spread of five models fitted on proper-train
    "quantile_width",            # 4  constant per isoform — see quantile_width_score
    "knn_density",               # 5  inverse of the summed top-k similarity
    "topk_mean_distance",        # 6  1 - mean of the top-k similarities
    "neighbour_label_variance",  # 7  sd of the top-k neighbours' labels
    "leverage_fingerprint",      # 8  hat value in PCA space of the fingerprint
)


def split_calibration(cal_smiles: list[str],
                      seed: int = 0) -> tuple[list[str], list[str]]:
    """Halve the calibration fold by scaffold: `(q_half, dev_half)`.

    By scaffold rather than at random because an analogue of a `q`-half molecule
    sitting in the dev half would make the threshold fit the width it is measured
    against. Duplicate SMILES are collapsed first, order preserved, so a molecule
    cannot land on both sides.
    """
    unique = list(dict.fromkeys(cal_smiles))
    q_idx, dev_idx = scaffold_split(unique, test_frac=CAL_SPLIT_FRAC, seed=seed)
    return [unique[i] for i in q_idx], [unique[i] for i in dev_idx]


def _top_similarities(query: list[str], reference: list[str], k: int) -> np.ndarray:
    """(n_query, k') matrix of each query's k' highest Tanimoto similarities.

    k' is `min(k, len(reference))`: a reference smaller than k is a real case on a
    small isoform, and it narrows rather than raising. An unparseable query gets a
    row of zeros — maximally far from everything, which is the honest reading of a
    molecule the fingerprint cannot see.
    """
    ref_fps = [fp for fp in applicability._bitvects(reference) if fp is not None]
    width = max(1, min(k, len(ref_fps)))
    rows = []
    for fp in applicability._bitvects(query):
        if fp is None or not ref_fps:
            rows.append(np.zeros(width))
            continue
        sims = np.sort(np.asarray(BulkTanimotoSimilarity(fp, ref_fps)))[::-1]
        rows.append(sims[:width])
    return np.vstack(rows)


def topk_mean_similarity(query: list[str], reference: list[str],
                         k: int = K_NEIGHBOURS) -> np.ndarray:
    """Mean of each query's top-k Tanimoto similarities.

    The current rule is the single maximum, so one lucky neighbour decides it. This
    is the seat directly above that, and k is fixed at 5 by the design rather than
    tried at several values.
    """
    return _top_similarities(query, reference, k).mean(axis=1)


def knn_density(query: list[str], reference: list[str],
                k: int = K_NEIGHBOURS) -> np.ndarray:
    """Inverse of the summed top-k similarity: sparse neighbourhood = large score.

    A query with no similarity at all would divide by zero; those rows take the
    largest finite value in the batch instead, which keeps them ranked last without
    putting an infinity into a quantile.
    """
    total = _top_similarities(query, reference, k).sum(axis=1)
    out = np.divide(1.0, total, out=np.full(len(total), np.nan), where=total > 0)
    if np.isnan(out).any():
        finite = out[~np.isnan(out)]
        out[np.isnan(out)] = finite.max() if finite.size else 1.0
    return out


def neighbour_label_variance(query: list[str], reference: list[str],
                             ref_labels: np.ndarray,
                             k: int = K_NEIGHBOURS) -> np.ndarray:
    """Standard deviation of the top-k neighbours' labels.

    Asks a different question from every other candidate: not "is this molecule far
    from training" but "do the molecules nearest it disagree with each other". Where
    they disagree, the uncertainty is in the data rather than in the extrapolation.

    `ddof=0`, so a single neighbour gives 0.0 rather than NaN — and so does a block
    of identical labels, which is the case STATE §18g warns this candidate can win on.
    """
    ref_fps = applicability._bitvects(reference)
    keep = [i for i, fp in enumerate(ref_fps) if fp is not None]
    fps = [ref_fps[i] for i in keep]
    labels = np.asarray(ref_labels, dtype=float)[keep]
    width = max(1, min(k, len(fps)))
    out = np.zeros(len(query))
    for i, fp in enumerate(applicability._bitvects(query)):
        if fp is None or not fps:
            continue
        order = np.argsort(np.asarray(BulkTanimotoSimilarity(fp, fps)))[::-1][:width]
        out[i] = float(np.std(labels[order]))
    return out


def fingerprint_leverage(X_query: np.ndarray, X_reference: np.ndarray,
                         n_components: int = PCA_COMPONENTS) -> tuple[np.ndarray, int]:
    """Hat values in PCA space of the fingerprint the model actually uses.

    The shipped leverage lives in seven physchem descriptors, which the regressor
    never sees. This is the same statistic in the 2048-bit space it does see,
    reduced to `n_components` because 2048 bits have no invertible covariance at
    n < p. The PCA is fitted on the reference only. Returns the hat values and the
    component count actually used, which narrows when the reference is small.
    """
    used = int(min(n_components, *X_reference.shape))
    pca = PCA(n_components=used, random_state=0).fit(np.asarray(X_reference, dtype=float))
    h, _threshold = applicability.leverage(
        pca.transform(np.asarray(X_query, dtype=float)),
        pca.transform(np.asarray(X_reference, dtype=float)))
    return h, used


def quantile_width_score(n: int, q: float) -> np.ndarray:
    """Candidate 4: the conformal half-width, which is one value for the isoform.

    Kept as a candidate because the design pre-registered it, and reported as what
    it is: split conformal's width does not vary by molecule, so it cannot rank one
    against another. The emptiness of this seat is the measured argument for doing
    R3 (CQR, Mondrian) before expecting an interval width to carry information.
    """
    return np.full(n, float(q))


def score_candidates(query: list[str], reference: list[str], ref_labels: np.ndarray,
                     models: list, X_query: np.ndarray, X_reference: np.ndarray,
                     q: float, k: int = K_NEIGHBOURS,
                     n_components: int = PCA_COMPONENTS) -> dict[str, np.ndarray]:
    """All eight scores for one isoform, every one oriented as "larger = less certain".

    `reference` is seed 0's proper-train and `models` are models fitted on subsets of
    it (design §5a-1). Handing in the whole train fold would make every development
    molecule its own nearest neighbour, collapsing four of the eight; handing in the
    five `conformal.SEEDS` models would deflate candidate 3, because four of them
    fitted the development half.
    """
    nn_sim = applicability.tanimoto_nn_similarity(query, reference)
    h_desc, _ = applicability.leverage(applicability._descriptors(query),
                                       applicability._descriptors(reference))
    h_fp, used = fingerprint_leverage(X_query, X_reference, n_components)
    if used < n_components:
        print(f"    (candidate 8 used {used} PCA components, not {n_components}: "
              f"the reference has {min(X_reference.shape)} usable dimensions)")
    preds = np.vstack([m.predict(X_query) for m in models]) if models else None
    return {
        "nn_distance": 1.0 - nn_sim,
        "leverage_descriptor": h_desc,
        "ensemble_std": (preds.std(axis=0) if preds is not None
                         else np.zeros(len(query))),
        "quantile_width": quantile_width_score(len(query), q),
        "knn_density": knn_density(query, reference, k),
        "topk_mean_distance": 1.0 - topk_mean_similarity(query, reference, k),
        "neighbour_label_variance": neighbour_label_variance(query, reference,
                                                             ref_labels, k),
        "leverage_fingerprint": h_fp,
    }


def threshold_at_rate(score: np.ndarray, rate: float) -> float:
    """The score above which `rate` of the population is rejected.

    A quantile, so the candidates are compared on equal rejection budgets rather
    than on thresholds whose units differ. `rate <= 0` returns infinity, which
    keeps every molecule including those tied at the maximum.
    """
    if rate <= 0:
        return float("inf")
    return float(np.quantile(np.asarray(score, dtype=float), 1.0 - rate))


def kept_mask(score: np.ndarray, threshold: float) -> np.ndarray:
    """Which molecules survive the threshold (strictly below it)."""
    return np.asarray(score, dtype=float) < threshold


def risk_coverage_at(score: np.ndarray, residual: np.ndarray,
                     rates) -> list[tuple[float, float, int]] | None:
    """`[(rate, kept MAE, n kept)]`, or None when the score cannot rank anything.

    None is candidate 4's answer: one value for the whole isoform orders no pair of
    molecules, so there is no curve to draw. Returning a flat line instead would
    read as a score that ranks and happens not to help.
    """
    score = np.asarray(score, dtype=float)
    if np.unique(score).size <= 1:
        return None
    residual = np.asarray(residual, dtype=float)
    out = []
    for rate in rates:
        keep = kept_mask(score, threshold_at_rate(score, rate))
        n = int(keep.sum())
        out.append((float(rate), float(residual[keep].mean()) if n else float("nan"), n))
    return out


def minimum_rejection_rate(score: np.ndarray, residual: np.ndarray, nn_sim: np.ndarray,
                           q: float, nominal: float = 0.90, cap: float = 0.50,
                           grid: float = 0.05, floor: float = 0.0) -> float | None:
    """Smallest rejection rate at which every populated bucket reaches `nominal`.

    The design's primary operating-point rule (§5d.1). Returns None when no rate up
    to `cap` gets there — which STATE §18b makes the likely answer, and which is a
    measured result ("not recoverable by rejection"), not a failure to compute.

    Two rules about buckets, and the difference matters:

    * A bucket that **held at least `MIN_BIN` molecules before any rejection** and
      thins below it afterwards counts as **unreached**. Dropping it would
      structurally favour whichever candidate correlates with the bucket axis — and
      candidate 1 *is* that axis, so the favour would go to the incumbent.
    * A bucket that was **already thin or empty** is not in scope. It was never
      measurable on this population, which is a fact about the population rather
      than about the candidate, and holding it against every candidate equally
      would make the rule unreachable by construction.
    """
    score = np.asarray(score, dtype=float)
    residual = np.asarray(residual, dtype=float)
    nn_sim = np.asarray(nn_sim, dtype=float)
    in_scope = [b for b, (_cov, n) in
                reliability.binned_coverage(residual, nn_sim, q).items()
                if n >= reliability.MIN_BIN]
    if not in_scope:
        return None
    rate = max(0.0, floor)
    while rate <= cap + 1e-9:
        keep = kept_mask(score, threshold_at_rate(score, rate))
        covered = reliability.binned_coverage(residual[keep], nn_sim[keep], q)
        if all(covered[b][1] >= reliability.MIN_BIN and covered[b][0] >= nominal
               for b in in_scope):
            return round(rate, 10)
        rate += grid
    return None


def realised_rejection_rate(score: np.ndarray, rate: float) -> float:
    """The fraction actually rejected at `rate`, which ties can push above it.

    A score with few distinct values lands its quantile on a tie and rejects every
    molecule sharing that value, so a 5 % budget can remove 20 %. The audit reports
    this rather than the requested rate: comparing candidates at budgets they did
    not spend compares nothing, and candidate 4 is the extreme case — one value for
    the isoform rejects all or nothing.
    """
    score = np.asarray(score, dtype=float)
    return float(1.0 - kept_mask(score, threshold_at_rate(score, rate)).mean())


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision for ranking large errors first — design §5c's lead metric.

    AP is put ahead of AUROC because the large-error class is the minority on the
    development half (9–14 %), and AUROC rewards separating the plentiful easy
    negatives. A score that ranks nothing scores the base rate, not zero: that is
    candidate 4's honest value.
    """
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    if not label.any() or label.all():
        return float("nan")
    if np.unique(score).size <= 1:
        return float(label.mean())
    return float(average_precision_score(label, score))


def separation_ci(residual: np.ndarray, keep: np.ndarray, n_boot: int = 1000,
                  seed: int = 0, alpha: float = 0.10
                  ) -> tuple[float, float, float]:
    """`(ratio, lo, hi)` for out-MAE / in-MAE under a keep mask, by the bootstrap.

    A separation ratio whose numerator rests on forty-odd flagged molecules needs an
    interval before anything is concluded from the third decimal. Resampling is over
    molecules, so the flagged count varies between draws exactly as it would under a
    different sample. An interval containing 1.0 means the rule is not shown to
    separate error at all.
    """
    residual = np.asarray(residual, dtype=float)
    keep = np.asarray(keep, dtype=bool)

    def ratio(res: np.ndarray, k: np.ndarray) -> float:
        if k.all() or not k.any():
            return float("nan")
        return float(res[~k].mean() / res[k].mean())

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(residual), len(residual))
        draws.append(ratio(residual[idx], keep[idx]))
    draws = np.asarray(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return ratio(residual, keep), float("nan"), float("nan")
    return (ratio(residual, keep),
            float(np.quantile(draws, alpha / 2)),
            float(np.quantile(draws, 1 - alpha / 2)))


def best_by_kept_mae(kept_at_budget: dict[str, float]) -> str | None:
    """The candidate with the lowest kept MAE, ignoring those that kept nothing.

    `min(d, key=d.get)` returns whichever of a NaN and a number it reaches first, so
    a baseline that rejected everything at the budget — its kept MAE undefined — can
    be named the winner purely by insertion order. Returns None when no candidate
    has a finite value.
    """
    finite = {k: v for k, v in kept_at_budget.items() if np.isfinite(v)}
    return min(finite, key=lambda k: finite[k]) if finite else None
