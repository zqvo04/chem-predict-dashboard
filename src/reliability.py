"""R1: the reliability measuring harness — the ruler, not a new model.

Design: `docs/superpowers/specs/2026-12-29-r1-reliability-harness-design.md`
(pre-registered in commit `1044010`, before any number here was produced).

What this module answers that the repository could not answer before: **where** the
intervals hold, not only whether they hold on average. A 90 % interval that holds
marginally held 46 % in the similarity band where a wide screen actually operates
(CLAUDE.md §5), so a marginal number alone cannot tell an improvement from a
regression.

Three rules shape every function here and none of them is negotiable:

* **Calibration never touches the scored population.** The sealed eval fold
  (`assets/jak/eval_split.parquet`, the round-0 time split, G9) is scoring-only. The
  committed conformal half-widths cannot be used for it: 1 358 of that fold's 3 797
  molecules are the very molecules that set them (`scripts/conformal_split_audit.py`,
  commit `18c360f`). So the harness fits its own model and its own half-width inside
  the **train** fold, and the deployed half-width is printed as a reference line only.
* **The harness's numbers are not the deployed model's numbers.** Same estimator,
  same fingerprint, different training set. Quoting them as the deployed screen's
  reliability would be a different claim than the one measured.
* **Nothing is written.** Every dataset read goes through the committed parquet.

Pre-registered constants live in `src/conformal.py` and `src/applicability.py` and are
imported, not restated: re-choosing a bin edge here would be a new degree of freedom.
`TAU` is the one number this work introduces (design §4).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from . import applicability, conformal
from .data import panel_data
from .models.features import morgan_matrix
from .models.isoform_regressor import fit_regressor
from .models.scaffold_split import _scaffold, scaffold_split
from .panels import PanelSpec

RDLogger.DisableLog("rdApp.*")

TAU = 1.0                 # design §4: a "large error" is one log unit of pchembl
MIN_BIN = 15              # design §4, from conformal.evaluate_gap_coverage
MIN_EVAL_LABELS = 50      # design §4a stop condition 3
CAL_FRAC = 0.25           # conformal.calibrate_gap's split, reused rather than rechosen

# R3-0 design §4a: the three calibration windows, pre-registered in commit `044852e`
# and closed on approach C in `17dd6e8`. They partition the **calibration quarter**
# by the year a molecule first appears; proper-train is not touched. Splitting the
# train fold by year instead is approach A, rejected in design §3b. Re-choosing an
# edge here would be a new degree of freedom, which is why they live beside the
# other pre-registered constants rather than in the script that reads them.
WINDOWS = (("<=2016", 0, 2016), ("2017-18", 2017, 2018), ("2019-20", 2019, 2020))

MIN_CAL = 100             # R3-0 design §4g.3: the floor below which a window is 측정 불가


def inchikey_set(smiles) -> set[str]:
    """InChIKeys for an iterable of SMILES — identity is never the SMILES (CLAUDE.md §5)."""
    keys = set()
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            keys.add(Chem.MolToInchiKey(mol))
    return keys


def isoform_frame(panel: PanelSpec, isoform: str) -> pd.DataFrame:
    """(smi, pchembl, n_meas, fold) for one isoform: its labels joined to the sealed split.

    The inner join is what makes the fold column meaningful per isoform — the split
    is sealed for the panel, but each isoform has labels for only part of it. `n_meas`
    comes along because it is the label-quality axis the stratification uses (design
    §11b): a label averaged over several measurements is not the same kind of number
    as a single reading.

    `year_first` comes along for R3-0: the sealed split already carries the year each
    molecule first appears, so calibration windows need no new ingest and no fetch
    (R3-0 design §0). It is read from the sealed file rather than recomputed, because
    `panel_data.year_first` rebuilds it from the evidence store and two routes to the
    same column are two things to keep in step.
    """
    labels = panel_data.build_isoform_dataset(panel, isoform, use_cache=True)
    split = panel_data.load_eval_split(panel)[["smi", "fold", "year_first"]]
    merged = labels.merge(split, on="smi", how="inner")
    return merged[["smi", "pchembl", "n_meas", "fold", "year_first"]]


def deployed_calibration_smiles(panel: PanelSpec, isoform: str,
                                seed: int = 0) -> list[str]:
    """The molecules whose residuals set the **committed** half-width.

    Mirrors `conformal._seed_errors`' two scaffold splits exactly, minus the fit: the
    split alone names the population, and no model is needed to ask whether it
    intersects the sealed fold. This is design §3's third intersection — reported, not
    asserted, because `scripts/conformal_split_audit.py` already measured it as not
    zero and that is the finding rather than a crash.
    """
    data = panel_data.build_isoform_dataset(panel, isoform, use_cache=True)
    smiles = data["smi"].tolist()
    _X, mask = morgan_matrix(smiles)
    kept = [s for s, keep in zip(smiles, mask) if keep]
    trpool, _test = scaffold_split(kept, test_frac=0.2, seed=seed)
    ptr_rel, cal_rel = scaffold_split([kept[i] for i in trpool], test_frac=0.25, seed=seed)
    return [kept[i] for i in trpool[cal_rel]]


def repeated_label_share(y: np.ndarray, top: int = 5) -> tuple[float, list[tuple[float, int]]]:
    """Share of labels sitting in the `top` most repeated values, and those values.

    Design §11c. The evidence store carries documents that give hundreds of molecules
    the same one or two values — a bin or limit code ingested as an exact measurement.
    One such block moves an isoform's coverage by several points, so the share is
    printed beside every number it could move. It is a diagnostic: nothing is filtered
    on it, because a filter rule chosen after seeing the result is a forking path.
    """
    counts = pd.Series(y).value_counts()
    head = [(float(v), int(n)) for v, n in counts.head(top).items()]
    return float(sum(n for _v, n in head) / len(y)), head


@dataclass
class SeedFit:
    """One seed's model, half-width and eval-fold predictions.

    `nn_sim` is similarity to **this seed's proper-train**, which is what the
    half-width was calibrated against; binning coverage by anything else would
    describe a different population than the one the interval was built for.
    """
    seed: int
    q: float
    pred: np.ndarray
    residual: np.ndarray
    nn_sim: np.ndarray
    n_proper_train: int
    n_cal: int
    cal_smiles: list[str]
    proper_train_smiles: list[str]
    model: object = None
    """The fitted regressor. R4 needs it to score the calibration fold's two halves,
    and refitting there would duplicate this split rather than reuse it."""
    cal_residual: np.ndarray | None = None
    """The calibration residuals `q` was taken from, aligned with `cal_smiles`.

    `fit_seed` always computed these and threw them away once it had the quantile.
    R3-0 keeps them because its whole measurement is that quantile recomputed over
    year slices of this same set (design §3c): one model, one set of eval residuals,
    four half-widths. Recomputing them in the script would refit the model."""
    cal_years: np.ndarray | None = None
    """`year_first` for each calibration molecule, aligned with `cal_residual`.

    The windows are a filter on this array and nothing else — proper-train does not
    move, which is what makes the three windows comparable (design §3c)."""


def fit_seed(frame: pd.DataFrame, seed: int) -> SeedFit:
    """Fit on proper-train, calibrate on a disjoint scaffold split, predict the eval fold.

    Both halves come out of the **train** fold; the eval fold is touched only to
    predict. The scaffold split (rather than a random one) keeps the calibration set
    from being filled with the proper-train's own analogues, which would make the
    half-width optimistic — the same reason `src/conformal.py` splits this way.
    """
    train = frame[frame["fold"] == "train"].reset_index(drop=True)
    evalf = frame[frame["fold"] == "eval"].reset_index(drop=True)

    X_tr, mask_tr = morgan_matrix(train["smi"].tolist())
    y_tr = train["pchembl"].to_numpy()[mask_tr]
    smi_tr = [s for s, k in zip(train["smi"], mask_tr) if k]

    X_ev, mask_ev = morgan_matrix(evalf["smi"].tolist())
    y_ev = evalf["pchembl"].to_numpy()[mask_ev]

    ptr, cal = scaffold_split(smi_tr, test_frac=CAL_FRAC, seed=seed)
    model = fit_regressor(X_tr[ptr], y_tr[ptr])

    cal_res = np.abs(y_tr[cal] - model.predict(X_tr[cal]))
    q = conformal.conformal_quantile(cal_res, conformal.DEFAULT_ALPHA)
    year_tr = train["year_first"].to_numpy()[mask_tr]

    pred = model.predict(X_ev)
    proper_train_smiles = [smi_tr[i] for i in ptr]
    return SeedFit(
        seed=seed, q=float(q), pred=pred, residual=np.abs(y_ev - pred),
        nn_sim=applicability.tanimoto_nn_similarity(
            [s for s, k in zip(evalf["smi"], mask_ev) if k], proper_train_smiles),
        n_proper_train=len(ptr), n_cal=len(cal),
        cal_smiles=[smi_tr[i] for i in cal],
        proper_train_smiles=proper_train_smiles, model=model,
        cal_residual=cal_res, cal_years=year_tr[cal])


def window_quantile(fit: SeedFit, lo: int, hi: int,
                    min_n: int = MIN_CAL) -> tuple[float, int]:
    """The conformal half-width from one year window of `fit`'s calibration quarter.

    Returns `(q, n)`. `n` is how many calibration residuals fall in `[lo, hi]`; `q` is
    `nan` when `n < min_n`, which is R3-0's 측정 불가 (design §4g.3) and never a fallback
    to the full quarter's half-width — a window reported with somebody else's `q` would
    read as a window that was measured.

    The floor is 100, not `MIN_BIN`. `MIN_BIN` is a per-bin *coverage* threshold, and 15
    residuals cannot support a 0.90 quantile at all: `conformal_quantile` needs
    `ceil((n+1)(1-alpha)) <= n`, so the hard floor is `1/alpha - 1 = 9`. 100 is the
    operational floor above it, chosen before the measurement and not from its result.

    `lo` and `hi` are inclusive, matching `WINDOWS`.
    """
    sel = (fit.cal_years >= lo) & (fit.cal_years <= hi)
    n = int(sel.sum())
    if n < min_n:
        return float("nan"), n
    return conformal.conformal_quantile(
        fit.cal_residual[sel], conformal.DEFAULT_ALPHA), n


def binned_coverage(residual: np.ndarray, nn_sim: np.ndarray, q: float | np.ndarray
                    ) -> dict[tuple[float, float], tuple[float, int]]:
    """Coverage per pre-registered similarity bin: {bin: (coverage, n)}.

    Bins with fewer than `MIN_BIN` molecules are returned with their n and a NaN
    coverage rather than dropped: a thin bin is a fact about the population, and
    silently omitting it reads as a bin that passed.
    """
    width = np.full(len(residual), q) if np.isscalar(q) else np.asarray(q)
    out = {}
    for lo, hi in conformal.SIM_BUCKETS:
        sel = (nn_sim >= lo) & (nn_sim < hi)
        n = int(sel.sum())
        out[(lo, hi)] = ((float((residual[sel] <= width[sel]).mean()) if n >= MIN_BIN
                          else float("nan")), n)
    return out


def scaffold_coverage(smiles: list[str], residual: np.ndarray, q: float,
                      min_size: int = MIN_BIN) -> list[tuple[str, float, int]]:
    """Coverage per Murcko scaffold cluster of the scored population, worst first.

    Similarity to training is one axis; a cluster can be close to training and still
    be systematically mispredicted. Returns only clusters of at least `min_size`,
    because a two-molecule cluster at 0.50 coverage is noise presented as a finding.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles):
        groups[_scaffold(smi)].append(i)
    rows = [(scaf, float((residual[idx] <= q).mean()), len(idx))
            for scaf, idx in groups.items() if len(idx) >= min_size]
    return sorted(rows, key=lambda r: r[1])


def auroc(score: np.ndarray, flag: np.ndarray) -> float:
    """AUROC of `score` against a boolean `flag`, by the rank identity (no sklearn import).

    NaN when either class is empty — "undefined" rather than a number that looks like
    chance.
    """
    score, flag = np.asarray(score, dtype=float), np.asarray(flag, dtype=bool)
    n_pos, n_neg = int(flag.sum()), int((~flag).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[flag].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(score: np.ndarray, residual: np.ndarray,
                  steps: int = 10) -> list[tuple[float, float, int]]:
    """Mean |error| among the molecules kept after rejecting the highest scores.

    (rejection_rate, mean_abs_error_of_kept, n_kept). A score that knows nothing
    leaves the curve flat; that flatness is the finding R2's rejection rate would
    otherwise be chosen without.
    """
    order = np.argsort(np.asarray(score))          # ascending: most certain first
    out = []
    for i in range(steps):
        rate = i / steps
        keep = order[: max(1, int(round(len(order) * (1 - rate))))]
        out.append((rate, float(residual[keep].mean()), len(keep)))
    return out


def nn_baseline(eval_smiles: list[str], train_smiles: list[str],
                y_train: np.ndarray, y_eval: np.ndarray) -> dict:
    """The baseline that is allowed to memorise: predict the nearest neighbour's label.

    A standing rule, not a courtesy comparison (ROADMAP G18): 0.779 against 0.782 is
    why a model that cannot beat a lookup is not treated as a model.
    """
    from .applicability import _bitvects                       # same fingerprint as AD
    from rdkit.DataStructs import BulkTanimotoSimilarity

    train_fps = [fp for fp in _bitvects(train_smiles) if fp is not None]
    kept_y = np.asarray(y_train)[[i for i, fp in enumerate(_bitvects(train_smiles))
                                  if fp is not None]]
    pred = []
    for fp in _bitvects(eval_smiles):
        if fp is None:
            pred.append(np.nan)
            continue
        sims = BulkTanimotoSimilarity(fp, train_fps)
        pred.append(float(kept_y[int(np.argmax(sims))]))
    pred = np.asarray(pred, dtype=float)
    ok = ~np.isnan(pred)
    return {"mae": float(np.abs(pred[ok] - y_eval[ok]).mean()),
            "spearman": float(spearmanr(y_eval[ok], pred[ok]).statistic),
            "n": int(ok.sum())}


def leverage_score(eval_smiles: list[str], train_smiles: list[str]) -> np.ndarray:
    """Hat values of the scored molecules against the training descriptors.

    `applicability._descriptors` is reused rather than restated: a second copy of the
    seven-descriptor list is a second thing to keep in step.
    """
    h, _threshold = applicability.leverage(
        applicability._descriptors(eval_smiles), applicability._descriptors(train_smiles))
    return h
