#!/usr/bin/env python3
"""R1: measure where the intervals hold, not only whether they hold on average.

Design: `docs/superpowers/specs/2026-12-29-r1-reliability-harness-design.md`, with
every bin edge, threshold, score candidate and stop condition pre-registered in
commit `1044010` — **before** this script existed. Commit order is what makes that
claim checkable.

Five things, all on the sealed eval fold (design §5): conditional coverage by
similarity bin, coverage by Murcko cluster, error ranking (AUROC + risk-coverage) for
three uncertainty scores against the deployed binary AD, the 1-NN baseline that is
allowed to memorise, and the deployed AD's own error separation.

**The harness calibrates inside the train fold and asserts it.** The committed
half-widths cannot score this fold — 1 358 of its 3 797 molecules set them
(`scripts/conformal_split_audit.py`) — so the deployed value is printed as a
reference line and never used to score. Two intersections are asserted to be zero on
every run and the third is reported rather than asserted, because it is already known
not to be zero and that is the finding, not a crash.

Writes nothing, reads only committed assets, and refuses a dirty tree: the output is
quoted into `docs/STATE.md`, and a number stamped with a `code_version` that could not
have produced it is a number nobody can reproduce.

    python scripts/reliability_harness.py [panel]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import applicability, conformal, reliability              # noqa: E402
from src.data import panel_data                                    # noqa: E402
from src.loop_contract import code_version                         # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                    # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]


def _refuse_dirty() -> None:
    """Design §4a stop condition 4."""
    out = subprocess.run(["git", "status", "--porcelain"], cwd=_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit(
            "the working tree is dirty and this run stamps code_version, so its "
            "numbers would name a commit that could not have produced them. Commit "
            "first:\n  " + "\n  ".join(out.splitlines()))


def equilibrium_keys(panel, isoform: str) -> set[str]:
    """InChIKeys with a Ki/Kd record for this isoform, from the evidence store.

    The stratification exists to stop a pooled number being quoted alone: pooling
    assay types carried a Spearman from 0.330 to 0.797 without a molecule crossing
    any split (CLAUDE.md §5). It is descriptive — the design pre-registers no
    hypothesis about which stratum should win.
    """
    act = pd.read_parquet(_ROOT / "assets" / "evidence" / "activity.parquet")
    rows = act[(act["target_chembl_id"] == panel.chembl_ids[isoform])
               & act["standard_type"].isin(panel_data.EQUILIBRIUM_TYPES)
               & act["pchembl_value"].notna()]
    return set(rows["inchikey"])


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()

    deployed = json.loads(conformal.bundled_quantiles(panel).read_text(encoding="utf-8"))
    print(f"panel {panel.name} · alpha={conformal.DEFAULT_ALPHA} · "
          f"seeds={conformal.SEEDS} · tau={reliability.TAU} · "
          f"code_version={code_version()}")
    print("scored population: the sealed eval fold (time cut, G9). Calibration is "
          "inside the train fold; the deployed half-width is a reference line only.\n")

    for isoform in panel.isoforms:
        frame = reliability.isoform_frame(panel, isoform)
        n_eval = int((frame["fold"] == "eval").sum())
        print(f"{'=' * 78}\n{isoform}  —  {len(frame)} labelled, {n_eval} in the sealed "
              f"eval fold")
        if n_eval < reliability.MIN_EVAL_LABELS:
            print(f"  STOP (design §4a.3): fewer than {reliability.MIN_EVAL_LABELS} "
                  "eval labels; this isoform cannot be split conditionally.")
            continue

        fits = [reliability.fit_seed(frame, seed) for seed in conformal.SEEDS]
        eval_smiles = frame.loc[frame["fold"] == "eval", "smi"].tolist()
        y_eval = frame.loc[frame["fold"] == "eval", "pchembl"].to_numpy()
        train_smiles = frame.loc[frame["fold"] == "train", "smi"].tolist()
        y_train = frame.loc[frame["fold"] == "train", "pchembl"].to_numpy()

        eval_keys = reliability.inchikey_set(eval_smiles)
        train_keys = reliability.inchikey_set(fits[0].proper_train_smiles)
        cal_keys = reliability.inchikey_set(fits[0].cal_smiles)
        leak_train = len(train_keys & eval_keys)
        leak_cal = len(cal_keys & eval_keys)
        print(f"  seed-0 split: proper-train {fits[0].n_proper_train} · "
              f"calibration {fits[0].n_cal}")
        print(f"  committed check — train n eval = {leak_train} · "
              f"calibration n eval = {leak_cal}  (both must be 0)")
        assert leak_train == 0, "training population touches the sealed fold"
        assert leak_cal == 0, "calibration population touches the sealed fold"

        print(f"  half-width q: harness "
              f"{np.mean([f.q for f in fits]):.4f} ± {np.std([f.q for f in fits]):.4f}"
              f"   deployed (reference only) "
              f"{float(deployed[f'{isoform}|alpha=0.1|seed=0']):.4f}")

        # 1 — conditional coverage, per seed, on that seed's own similarity
        print("\n  1. coverage by nearest-neighbour similarity to training "
              f"(nominal {1 - conformal.DEFAULT_ALPHA:.2f})")
        per_bin: dict = {b: [] for b in conformal.SIM_BUCKETS}
        sizes: dict = {b: [] for b in conformal.SIM_BUCKETS}
        marginal = []
        for fit in fits:
            marginal.append(float((fit.residual <= fit.q).mean()))
            for b, (cov, n) in reliability.binned_coverage(
                    fit.residual, fit.nn_sim, fit.q).items():
                per_bin[b].append(cov)
                sizes[b].append(n)
        print(f"     {'marginal':<18} {np.mean(marginal):7.3f} ± {np.std(marginal):.3f}")
        for b in conformal.SIM_BUCKETS:
            vals = np.array(per_bin[b], dtype=float)
            n_mean = float(np.mean(sizes[b]))
            label = f"[{b[0]:.2f}, {b[1]:.2f})"
            if np.all(np.isnan(vals)):
                print(f"     {label:<18} {'insufficient':>7}        n~{n_mean:.0f} "
                      f"(< {reliability.MIN_BIN})")
            else:
                print(f"     {label:<18} {np.nanmean(vals):7.3f} ± "
                      f"{np.nanstd(vals):.3f}  n~{n_mean:.0f}")

        # 2 — scaffold clusters, seed 0
        clusters = reliability.scaffold_coverage(eval_smiles, fits[0].residual, fits[0].q)
        print(f"\n  2. coverage by Murcko cluster (seed 0, clusters with n >= "
              f"{reliability.MIN_BIN}): {len(clusters)} clusters")
        for scaf, cov, n in clusters[:5]:
            print(f"     {cov:7.3f}  n={n:4d}  {scaf[:52] or '(unparsed scaffold)'}")
        if clusters:
            covs = np.array([c[1] for c in clusters])
            print(f"     worst {covs.min():.3f} · median {np.median(covs):.3f} · "
                  f"best {covs.max():.3f}")

        # 3 — error ranking on the seed-ensemble prediction
        pred_mean = np.mean([f.pred for f in fits], axis=0)
        residual = np.abs(y_eval - pred_mean)
        nn_full = applicability.tanimoto_nn_similarity(eval_smiles, train_smiles)
        scores = {
            "1 - NN similarity": 1.0 - nn_full,
            "seed-ensemble std": np.std([f.pred for f in fits], axis=0),
            "leverage": reliability.leverage_score(eval_smiles, train_smiles),
            "binary AD (0.30)": (nn_full < applicability.TANIMOTO_IN_DOMAIN).astype(float),
        }
        flag = residual > reliability.TAU
        print(f"\n  3. error ranking — AUROC(|error| > {reliability.TAU}), "
              f"{int(flag.sum())}/{len(flag)} large errors ({flag.mean():.1%})")
        for name, score in scores.items():
            print(f"     {name:<20} {reliability.auroc(score, flag):7.3f}")
        print("     risk-coverage on 1 - NN similarity "
              "(reject the most uncertain first):")
        for rate, mae, n_keep in reliability.risk_coverage(
                scores["1 - NN similarity"], residual):
            print(f"       reject {rate:4.0%}   kept {n_keep:5d}   MAE {mae:.3f}")

        # 4 — the baseline allowed to memorise
        base = reliability.nn_baseline(eval_smiles, train_smiles, y_train, y_eval)
        model_mae = float(residual.mean())
        model_rho = float(spearmanr(y_eval, pred_mean).statistic)
        print(f"\n  4. 1-NN baseline (G18)   model MAE {model_mae:.3f} / rho "
              f"{model_rho:.3f}   vs   1-NN MAE {base['mae']:.3f} / rho "
              f"{base['spearman']:.3f}")

        # 5 — the deployed AD's error separation
        out = nn_full < applicability.TANIMOTO_IN_DOMAIN
        if out.any() and (~out).any():
            e_in, e_out = residual[~out].mean(), residual[out].mean()
            print(f"\n  5. deployed AD separation   in {e_in:.3f} (n={int((~out).sum())})"
                  f"  out {e_out:.3f} (n={int(out.sum())})   ratio {e_out / e_in:.2f}x")
        else:
            print(f"\n  5. deployed AD separation   undefined: "
                  f"{int(out.sum())}/{len(out)} out-of-domain")

        # assay-type stratification — pooled numbers are not quoted alone
        eq = equilibrium_keys(panel, isoform)
        keys = [next(iter(reliability.inchikey_set([s])), None) for s in eval_smiles]
        is_eq = np.array([k in eq for k in keys])
        print(f"\n  assay stratification (Ki/Kd record present vs not): "
              f"{int(is_eq.sum())} vs {int((~is_eq).sum())}")
        for label, sel in (("Ki/Kd present", is_eq), ("IC50/EC50 only", ~is_eq)):
            if sel.sum() >= reliability.MIN_BIN:
                cov = float((fits[0].residual[sel] <= fits[0].q).mean())
                print(f"     {label:<16} coverage {cov:7.3f}  MAE "
                      f"{residual[sel].mean():.3f}  AUROC "
                      f"{reliability.auroc(scores['1 - NN similarity'][sel], flag[sel]):.3f}"
                      f"  n={int(sel.sum())}")
            else:
                print(f"     {label:<16} insufficient (n={int(sel.sum())})")

    print(f"\n{'=' * 78}\nnothing was written. The deployed half-widths were printed as "
          "reference lines and never used to score.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
