#!/usr/bin/env python3
"""R4: compare eight applicability-domain candidates at matched rejection budgets.

Design: `docs/superpowers/specs/2026-12-30-r4-ad-candidate-design.md`, pre-registered
in commit `8317780` — the candidate list, the two baselines, the operating-point
rules, the stop conditions and the three owner decisions all precede this script.
Plan: `docs/superpowers/plans/2026-12-30-r4-ad-candidates.md`.

**What this does not do.** It changes no deployed asset and no threshold (G0). It
chooses nothing on the sealed fold. `src/applicability.py` is read, never written.

**Where each number is measured** (design §3a, §6b):

* Candidates are scored on the **development half** of seed 0's calibration fold.
  The half-width `q` comes from the *other* half. The design's first draft used the
  whole calibration fold for both, which pins coverage near 0.90 by construction and
  returns "0 % rejection" for every candidate — a circular criterion.
* The deployed conjunction (§6) is measured on the **sealed eval fold**, because the
  debt STATE §18e left is a number on that population. Nothing is chosen there.

**The committed AD references are not read** (design §6a). `assets/jak/*.npz` are
built from the whole isoform dataset, so every sealed-fold molecule is its own
nearest neighbour at similarity 1.0 and in-domain by construction. That may be right
in production for "have we seen this molecule"; it cannot measure how well the domain
check performs. §6 rebuilds the reference from seed-0 proper-train instead.

Writes nothing, prints raw tables, refuses a dirty tree.

    python scripts/ad_candidate_audit.py [panel]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import applicability, applicability_candidates as cand      # noqa: E402
from src import conformal, reliability                               # noqa: E402
from src.loop_contract import code_version                           # noqa: E402
from src.models.features import morgan_matrix                        # noqa: E402
from src.models.isoform_regressor import fit_regressor                # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                      # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

SEED = 0                    # design §5a-1: one seed, named, for every neighbour set
N_ENSEMBLE = 5              # candidate 3: five models over proper-train's fifths
REPORT_RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
BUDGET = 0.20               # design §5d.2: the secondary operating point


def _refuse_dirty() -> None:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit(
            "the working tree is dirty and this run stamps code_version, so its "
            "numbers would name a commit that could not have produced them. Commit "
            "first:\n  " + "\n  ".join(out.splitlines()))


def _ensemble(X: np.ndarray, y: np.ndarray) -> list:
    """Five regressors over disjoint fifths of proper-train.

    Not `conformal.SEEDS`: four of those five models fitted the development half, so
    their spread there would be deflated — a leakage-shaped advantage no other
    candidate has (design §5a-1).
    """
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))
    return [fit_regressor(X[part], y[part])
            for part in np.array_split(order, N_ENSEMBLE)]


def _labels_for(frame, smiles: list[str]) -> np.ndarray:
    """Each SMILES' pchembl, averaged where the frame repeats one."""
    by_smi = frame.groupby("smi")["pchembl"].mean()
    return np.array([float(by_smi[s]) for s in smiles])


def _isoform(panel, isoform: str) -> None:
    frame = reliability.isoform_frame(panel, isoform)
    fit = reliability.fit_seed(frame, seed=SEED)
    q_half, dev_half = cand.split_calibration(fit.cal_smiles)
    ptr = fit.proper_train_smiles

    eval_smi = frame.loc[frame["fold"] == "eval", "smi"].tolist()
    eval_keys = reliability.inchikey_set(eval_smi)
    assert reliability.inchikey_set(dev_half) & eval_keys == set(), "dev half leaked"
    assert reliability.inchikey_set(q_half) & eval_keys == set(), "q half leaked"
    assert reliability.inchikey_set(ptr) & eval_keys == set(), "proper-train leaked"
    assert set(q_half) & set(dev_half) == set(), "the halves overlap"

    X_q, mask_q = morgan_matrix(q_half)
    q_smi = [s for s, k in zip(q_half, mask_q) if k]
    y_q = _labels_for(frame, q_smi)
    resid_q = np.abs(y_q - fit.model.predict(X_q))
    q = float(conformal.conformal_quantile(resid_q, conformal.DEFAULT_ALPHA))

    X_dev, mask_dev = morgan_matrix(dev_half)
    dev_smi = [s for s, k in zip(dev_half, mask_dev) if k]
    y_dev = _labels_for(frame, dev_smi)
    residual = np.abs(y_dev - fit.model.predict(X_dev))
    nn_sim = applicability.tanimoto_nn_similarity(dev_smi, ptr)

    X_ptr, mask_ptr = morgan_matrix(ptr)
    ptr_smi = [s for s, k in zip(ptr, mask_ptr) if k]
    y_ptr = _labels_for(frame, ptr_smi)
    models = _ensemble(X_ptr, y_ptr)

    print(f"\n{'=' * 78}\n{isoform}\n{'=' * 78}")
    print(f"  train fold {len(fit.proper_train_smiles) + fit.n_cal}  "
          f"proper-train {fit.n_proper_train}  calibration {fit.n_cal}"
          f"  ->  q-half {len(q_half)}  dev-half {len(dev_half)}")
    print(f"  q from the q-half {q:.6f}   (deployed, reference only: see STATE §18a)")
    print(f"  dev-half scored {len(dev_smi)}   large-error rate (>{reliability.TAU}) "
          f"{float((residual > reliability.TAU).mean()):.3f}")
    share, blocks = reliability.repeated_label_share(y_dev)
    print(f"  repeated-label share of the dev half {share:.3f}  top blocks "
          + ", ".join(f"{v:.2f}x{n}" for v, n in blocks[:3]))
    cov = reliability.binned_coverage(residual, nn_sim, q)
    print("  dev-half coverage by similarity bin at 0 % rejection: "
          + "  ".join(f"[{lo},{hi}) {c:.3f} n={n}" for (lo, hi), (c, n) in cov.items()))

    scores = cand.score_candidates(dev_smi, ptr_smi, y_ptr, models, X_dev, X_ptr, q)
    deployed = applicability.in_domain(dev_smi, reference=applicability.build_reference(ptr_smi))
    scores["deployed_conjunction"] = (~deployed["in_domain"]).astype(float)

    large = residual > reliability.TAU
    print(f"\n  {'candidate':<26}{'AUROC':>8}{'min rej':>10}{'realised':>10}"
          f"{'kept MAE @20%':>15}{'rej @20%':>10}")
    print("  " + "-" * 76)
    for name in list(cand.CANDIDATES) + ["deployed_conjunction"]:
        s = np.asarray(scores[name], dtype=float)
        auroc = reliability.auroc(s, large)
        rate = cand.minimum_rejection_rate(s, residual, nn_sim, q)
        rc = cand.risk_coverage_at(s, residual, [BUDGET])
        kept = f"{rc[0][1]:.3f}" if rc else "undefined"
        realised = (f"{cand.realised_rejection_rate(s, rate):.3f}"
                    if rate is not None else "-")
        print(f"  {name:<26}{auroc:>8.3f}"
              f"{('none' if rate is None else f'{rate:.2f}'):>10}{realised:>10}"
              f"{kept:>15}{cand.realised_rejection_rate(s, BUDGET):>10.3f}")

    print("\n  §6 — the deployed conjunction, on the SEALED eval fold "
          "(diagnosis only; nothing is chosen here)")
    ev_smi = [s for s, k in zip(eval_smi, morgan_matrix(eval_smi)[1]) if k]
    ev_res = np.abs(_labels_for(frame, ev_smi) - fit.model.predict(
        morgan_matrix(eval_smi)[0]))
    ref = applicability.build_reference(ptr_smi)
    dom = applicability.in_domain(ev_smi, reference=ref)
    for rule, keep in (("Tanimoto >= 0.30", dom["tanimoto_ok"]),
                       ("leverage <= 3p/n", dom["leverage_ok"]),
                       ("conjunction", dom["in_domain"]),
                       ("everything (no rule)", np.ones(len(ev_smi), bool))):
        keep = np.asarray(keep, dtype=bool)
        n = int(keep.sum())
        inside = float(ev_res[keep].mean()) if n else float("nan")
        outside = float(ev_res[~keep].mean()) if n < len(keep) else float("nan")
        ratio = outside / inside if inside and not np.isnan(outside) else float("nan")
        print(f"    {rule:<22} in-domain {n:>5}/{len(keep)}  MAE in {inside:.3f}  "
              f"out {outside:.3f}  separation {ratio:.2f}x")


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()
    print(f"code_version={code_version()}  panel={panel.name}  seed={SEED}  "
          f"tau={reliability.TAU}  alpha={conformal.DEFAULT_ALPHA}  k={cand.K_NEIGHBOURS}")
    print("candidates are scored on the development half; §6 on the sealed fold.")
    for isoform in panel.isoforms:
        _isoform(panel, isoform)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
