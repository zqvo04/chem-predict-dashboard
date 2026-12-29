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


def inchikey_set(smiles) -> set[str]:
    """InChIKeys for an iterable of SMILES — identity is never the SMILES (CLAUDE.md §5)."""
    keys = set()
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            keys.add(Chem.MolToInchiKey(mol))
    return keys


def isoform_frame(panel: PanelSpec, isoform: str) -> pd.DataFrame:
    """(smi, pchembl, fold) for one isoform: its labels joined to the sealed split.

    The inner join is what makes the fold column meaningful per isoform — the split
    is sealed for the panel, but each isoform has labels for only part of it.
    """
    labels = panel_data.build_isoform_dataset(panel, isoform, use_cache=True)
    split = panel_data.load_eval_split(panel)[["smi", "fold"]]
    return labels.merge(split, on="smi", how="inner")[["smi", "pchembl", "fold"]]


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

    pred = model.predict(X_ev)
    proper_train_smiles = [smi_tr[i] for i in ptr]
    return SeedFit(
        seed=seed, q=float(q), pred=pred, residual=np.abs(y_ev - pred),
        nn_sim=applicability.tanimoto_nn_similarity(
            [s for s, k in zip(evalf["smi"], mask_ev) if k], proper_train_smiles),
        n_proper_train=len(ptr), n_cal=len(cal),
        cal_smiles=[smi_tr[i] for i in cal],
        proper_train_smiles=proper_train_smiles)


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
