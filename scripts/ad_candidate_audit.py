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

**§6 does not measure the deployed rule, and says so.** The shipped references at
`assets/ad_reference/jak/*.npz` are built from the whole isoform dataset, so every
sealed-fold molecule is its own nearest neighbour at similarity 1.0 and in-domain by
construction — the run prints that count rather than asserting it (design §6a). §6
therefore rebuilds the reference from seed-0 proper-train, which changes two things,
not one: the neighbour set, and the leverage threshold. `3·p/n` is a formula whose
value tracks the reference size, so the rebuilt threshold is 1.7–2.0x the deployed
one and is printed beside it. The design's §6b claimed "neither 0.30 nor 3p/n is
R4's to set"; that is true of 0.30 and false of 3p/n. What §6 measures is the
deployed rule's two **formulas** on a rebuilt reference, never the deployed rule.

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
from src.data.overlap import skeleton                                 # noqa: E402
from src.models.features import morgan_matrix                        # noqa: E402
from src.models.isoform_regressor import fit_regressor                # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                      # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

SEED = 0                    # design §5a-1: one seed, named, for every neighbour set
N_ENSEMBLE = 5              # candidate 3: five models over proper-train's fifths
REPORT_RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)   # design §5c: the risk-coverage grid
BUDGET = 0.20               # design §5d.2: the secondary operating point
N_BOOT = 1000               # intervals on §6's ratios, which rest on ~40 molecules

#: Candidates 5 and 6 induce the same ranking: `1/(k*mean sim)` and `1 - mean sim`
#: are each strictly decreasing in mean top-k similarity. Both seats were
#: pre-registered, so both are scored, but the eight are six distinct rankers --
#: candidate 4 ranks nothing either.
IDENTICAL_RANKERS = ("knn_density", "topk_mean_distance")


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
    assert (reliability.inchikey_set(q_half)
            & reliability.inchikey_set(dev_half)) == set(), "the halves overlap"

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
    print("  q-half sets q, dev-half sets thresholds — the design named the split but"
          " not\n  which half is which, so this orientation is code order, not"
          " pre-registration.")
    def _skel(smiles):
        return {skeleton(k) for k in reliability.inchikey_set(smiles)}
    skel_dev = len(_skel(dev_half) & _skel(eval_smi))
    skel_q = len(_skel(q_half) & _skel(eval_smi))
    print(f"  InChIKey-disjoint from the seal: asserted. 14-char skeleton overlap with"
          f" the\n  seal, reported not asserted (STATE §18h): dev-half {skel_dev}, "
          f"q-half {skel_q}.")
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
    scores["deployed_formulas_conjunction"] = (~np.asarray(
        deployed["in_domain"], dtype=bool)).astype(float)

    large = residual > reliability.TAU
    base = float(large.mean())
    print(f"\n  AP is reported ahead of AUROC (§5c): large errors are {base:.1%} of this")
    print("  half, and AUROC rewards separating the plentiful easy negatives.")
    print(f"  {'candidate':<26}{'AP':>7}{'AUROC':>8}{'min rej':>9}{'realised':>10}"
          f"{'kept MAE @20%':>15}{'rej @20%':>10}")
    print("  " + "-" * 85)
    reached: dict[str, float] = {}
    kept_at_budget: dict[str, float] = {}
    for name in list(cand.CANDIDATES) + ["deployed_formulas_conjunction"]:
        sc = np.asarray(scores[name], dtype=float)
        rate = cand.minimum_rejection_rate(sc, residual, nn_sim, q)
        rc = cand.risk_coverage_at(sc, residual, [BUDGET])
        if rate is not None:
            reached[name] = rate
        if rc:
            kept_at_budget[name] = rc[0][1]
        realised = (f"{cand.realised_rejection_rate(sc, rate):.3f}"
                    if rate is not None else "-")
        print(f"  {name:<26}{cand.average_precision(sc, large):>7.3f}"
              f"{reliability.auroc(sc, large):>8.3f}"
              f"{('none' if rate is None else f'{rate:.2f}'):>9}{realised:>10}"
              f"{(f'{rc[0][1]:.3f}' if rc else 'undefined'):>15}"
              f"{cand.realised_rejection_rate(sc, BUDGET):>10.3f}")
    print(f"  base rate {base:.3f} is the AP of a score that ranks nothing; "
          f"{' and '.join(IDENTICAL_RANKERS)} are one ranker (§5a note).")

    print("\n  risk-coverage on the pre-registered 10 % grid (§5c), kept MAE:")
    print(f"    {'candidate':<26}" + "".join(f"{r:>9.0%}" for r in REPORT_RATES))
    for name in cand.CANDIDATES:
        rc = cand.risk_coverage_at(scores[name], residual, REPORT_RATES)
        cells = ("".join(f"{mae:>9.3f}" for _r, mae, _n in rc) if rc
                 else f"{'undefined (all ties)':>54}")
        print(f"    {name:<26}{cells}")

    print("\n  G14 — kept coverage by Murcko cluster at the 20 % budget "
          f"(clusters with n >= {reliability.MIN_BIN}):")
    for name in cand.CANDIDATES:
        sc = np.asarray(scores[name], dtype=float)
        keep = cand.kept_mask(sc, cand.threshold_at_rate(sc, BUDGET))
        if keep.sum() < reliability.MIN_BIN:
            print(f"    {name:<26} rejects everything at this budget")
            continue
        clusters = reliability.scaffold_coverage(
            [m for m, k in zip(dev_smi, keep) if k], residual[keep], q)
        vals = [c for _scaf, c, _n in clusters if not np.isnan(c)]
        worst = f"{min(vals):.3f}" if vals else "none n>=15"
        median = f"{float(np.median(vals)):.3f}" if vals else "-"
        print(f"    {name:<26} clusters {len(vals):>3}  worst {worst:>10}  "
              f"median {median}")

    print("\n  the two pre-registered flags:")
    if "neighbour_label_variance" in reached:
        share7, blocks7 = reliability.repeated_label_share(y_dev)
        print(f"    §5a-2 FIRED — candidate 7 reached the primary rule at "
              f"{reached['neighbour_label_variance']:.2f}. Recorded as 'block-dependent "
              f"possible, adoption held': the dev half's repeated-label share is "
              f"{share7:.3f}, top block {blocks7[0][0]:.2f}x{blocks7[0][1]}.")
    best_budget = cand.best_by_kept_mae(kept_at_budget)
    primary = sorted(reached, key=reached.get)[:1]
    if primary and best_budget and best_budget not in primary:
        print(f"    §5f.3 FIRED — the primary rule points at {primary[0]} "
              f"({reached[primary[0]]:.2f}) and the 20 % budget at {best_budget} "
              f"({kept_at_budget[best_budget]:.3f}). Different winners: both are "
              f"recorded, adoption is held, and the owner is asked.")
    elif not primary:
        print("    no candidate reached the primary rule, so §5f.3 cannot disagree; "
              f"the 20 % budget's best is {best_budget} "
              f"({kept_at_budget[best_budget]:.3f}) and is NOT an adoption path (§5e-2).")
    elif "neighbour_label_variance" not in reached:
        print("    both flags silent: the primary rule and the 20 % budget agree, and "
              "candidate 7 did not reach.")
    return {name: reached.get(name) for name in cand.CANDIDATES}

    print("\n  §6 — the deployed rule's two FORMULAS on a rebuilt reference, on the")
    print("       SEALED eval fold. Not the deployed rule: see the threshold line below.")
    ev_smi = [s for s, k in zip(eval_smi, morgan_matrix(eval_smi)[1]) if k]
    ev_res = np.abs(_labels_for(frame, ev_smi) - fit.model.predict(
        morgan_matrix(eval_smi)[0]))
    ref = applicability.build_reference(ptr_smi)
    shipped = applicability.load_reference(panel, isoform)
    ship_dom = applicability.in_domain(ev_smi, reference=shipped)
    print(f"    leverage threshold 3p/n: deployed {shipped.threshold:.6f} "
          f"(n={len(shipped.fps)})  vs rebuilt {ref.threshold:.6f} "
          f"(n={len(ref.fps)})  = {ref.threshold / shipped.threshold:.2f}x looser")
    print(f"    under the SHIPPED reference: in-domain "
          f"{int(np.asarray(ship_dom['in_domain']).sum())}/{len(ev_smi)}, "
          f"min nn_sim {float(np.min(ship_dom['nn_sim'])):.3f} — design §6a, "
          f"the eval fold is inside the reference, so the rule flags nothing")

    dom = applicability.in_domain(ev_smi, reference=ref)
    tan_ok = np.asarray(dom["tanimoto_ok"], dtype=bool)
    lev_ok = np.asarray(dom["leverage_ok"], dtype=bool)
    rules = (("Tanimoto >= 0.30", tan_ok), ("leverage <= 3p/n", lev_ok),
             ("conjunction (AND)", tan_ok & lev_ok), ("union (OR)", tan_ok | lev_ok))
    marginal = float(ev_res.mean())
    print(f"\n    {'rule':<20}{'in-domain':>12}{'rej':>8}{'MAE in':>9}{'MAE out':>9}"
          f"{'separation (90% CI)':>26}{'kept MAE':>10}")
    print("    " + "-" * 94)
    for rule, keep in rules:
        n = int(keep.sum())
        point, lo, hi = cand.separation_ci(ev_res, keep, n_boot=N_BOOT, seed=SEED)
        inside = float(ev_res[keep].mean()) if n else float("nan")
        outside = float(ev_res[~keep].mean()) if n < len(keep) else float("nan")
        print(f"    {rule:<20}{f'{n}/{len(keep)}':>12}{1 - n / len(keep):>8.3f}"
              f"{inside:>9.3f}{outside:>9.3f}"
              f"{f'{point:.2f}x [{lo:.2f}, {hi:.2f}]':>26}{inside:>10.3f}")
    print(f"    {'everything (no rule)':<20}{f'{len(ev_res)}/{len(ev_res)}':>12}"
          f"{0.0:>8.3f}{marginal:>9.3f}{float('nan'):>9.3f}{'-':>26}{marginal:>10.3f}")
    print(f"    the AND rule's whole effect on kept MAE: {marginal:.3f} -> "
          f"{float(ev_res[tan_ok & lev_ok].mean()):.3f} "
          f"({100 * (1 - float(ev_res[tan_ok & lev_ok].mean()) / marginal):+.1f} %) "
          f"for rejecting {100 * (1 - (tan_ok & lev_ok).mean()):.1f} %")


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()
    print(f"code_version={code_version()}  panel={panel.name}  seed={SEED}  "
          f"tau={reliability.TAU}  alpha={conformal.DEFAULT_ALPHA}  k={cand.K_NEIGHBOURS}")
    print("candidates are scored on the development half; §6 on the sealed fold.")
    verdicts = {iso: _isoform(panel, iso) for iso in panel.isoforms}

    print(f"\n{'=' * 78}\nG18 / §5e-1 — the verdict across isoforms\n{'=' * 78}")
    isoforms = list(panel.isoforms)
    print(f"  {'candidate':<26}" + "".join(f"{i:>10}" for i in isoforms) + "   adopt?")
    print("  " + "-" * (26 + 10 * len(isoforms) + 9))
    adopted = []
    for name in cand.CANDIDATES:
        cells = [verdicts[i].get(name) for i in isoforms]
        reached_all = all(c is not None for c in cells)
        if reached_all:
            adopted.append(name)
        note = ("ADOPT" if reached_all else
                "no — reached on " + ", ".join(i for i, c in zip(isoforms, cells)
                                               if c is not None)
                if any(c is not None for c in cells) else "no")
        print(f"  {name:<26}"
              + "".join(f"{('-' if c is None else f'{c:.2f}'):>10}" for c in cells)
              + f"   {note}")
    print()
    if adopted:
        print(f"  §5e-1 VERDICT: {', '.join(adopted)} reached the primary rule on all "
              f"{len(isoforms)} isoforms. Scoring on the sealed fold is now permitted "
              f"for that candidate alone (§5e-3).")
    else:
        print("  §5e-1 VERDICT: NO CANDIDATE IS ADOPTABLE. The rule requires all "
              f"{len(isoforms)} isoforms; nothing reached it on more than one. Per "
              "§5e-2 this is final — the 20 % budget is not an adoption path — and "
              "the sealed fold is NOT used to score any candidate (§5e-3).")
        print("  R4's answer: the selection population produced no adoptable "
              "candidate, which is the pre-registered argument for doing R3 before "
              "R2. 'Not recoverable by rejection' is NOT what was measured.")
    print("\n  Not measured, and not claimed: G18 criterion 2 (beat the deployed "
          "rule) — a\n  binary score cannot spend a 20 % budget. §5e's "
          "non-inferiority limb — its\n  tolerance is one seed sd and this runs one "
          "seed. Candidate 3 is the spread of\n  five one-fifth-data models scored "
          "against a full-data model's residuals (§8\n  limit 3). §6's four rules "
          "are compared at their own rejection rates (0.5–9.3 %),\n  not at a "
          "matched one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
