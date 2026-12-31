#!/usr/bin/env python3
"""R3-0: does calibrating on recent chemistry alone restore the interval's coverage?

Pre-registered in `docs/superpowers/specs/2026-12-30-r3-0-calibration-recency-design.md`,
closed on approach **C** in commit `17dd6e8` — before this script existed. The three
windows, the alpha, the seeds and the stop conditions are read from that document and from
`src/reliability.WINDOWS`; nothing here re-chooses one.

**The windows filter `fit_seed`'s calibration quarter. proper-train is untouched.** That
is what makes the arms comparable: inside one seed all four share the same model, the same
predictions and the same eval-fold residuals, and differ only in which molecules set `q`.
Splitting the *train fold* by year and taking the complement as proper-train is approach
**A**, rejected in design §3b — its half-widths ran 1.3x to 2.2x R1's because the model
changed under it, and only one of its three arms had the deployment shape.

**Nothing is written.** Output is stdout. The sealed eval fold (`assets/jak/eval_split
.parquet`, G9, train 2000-2020 / eval 2021-2025) is read and scored, never rewritten, and
the two intersection assertions below are re-run per seed as a regression on R1's property
that neither proper-train nor the calibration quarter reaches it.

**W0 is R1's own arm, recomputed here rather than quoted.** STATE §18b's 0.693 / 0.647 /
0.537 came from this same construction; recomputing it on the same five seeds makes every
comparison two seed-paired means instead of a point against a mean, and is what lets the
window-minus-baseline differences carry an interval at all.

Refuses a dirty tree, as the R1 scripts do. Refuses a `data/jak/` cache that would shadow a
committed asset — `asset_freeze` cannot see that path.

    python scripts/calibration_recency.py [panel]
"""
from __future__ import annotations

import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import applicability, conformal, reliability              # noqa: E402
from src.loop_contract import code_version                         # noqa: E402
from src.models.scaffold_split import _scaffold                    # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                    # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_BOOT = 1000                      # §19e's precedent, reused rather than re-chosen
_SKEL = 14                        # InChIKey skeleton, reported and never asserted on


def _refuse_dirty() -> None:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit("the working tree is dirty and this run stamps code_version:\n  "
                         + "\n  ".join(out.splitlines()))


def _refuse_asset_shadow(panel) -> None:
    """`panel_data._cached` prefers `data/jak/` over `assets/jak/`.

    A test-planted or stale file there shadows the committed asset without touching
    `assets/`, so `.claude/hooks/asset_freeze.py` never sees it.
    """
    shadows = [panel.data_cache / f"{iso}.parquet" for iso in panel.isoforms]
    shadows.append(panel.data_cache / "eval_split.parquet")
    present = [p for p in shadows if p.exists()]
    if present:
        raise SystemExit(
            "a cache file under data/ would shadow a committed asset; remove it so this "
            "run reads the sealed copy:\n  " + "\n  ".join(str(p) for p in present))


def _refuse_unsealed_assets(panel) -> None:
    """Design §5 deliverable 3's other half: every input must resolve under `assets/`.

    Refusing a `data/` shadow is not enough. If a sealed parquet were simply absent,
    `panel_data._cached` returns None and `build_isoform_dataset` fetches from ChEMBL and
    writes under `data/` — the network path the design says to stop at, taken silently,
    while the run still stamps `code_version` and scores the sealed fold against a
    freshly-fetched training set.
    """
    wanted = [f"{iso}.parquet" for iso in panel.isoforms] + ["eval_split.parquet"]
    missing = [n for n in wanted if not (panel.data_bundled / n).exists()]
    if missing:
        raise SystemExit(
            "a sealed input does not resolve under assets/; this run must read the "
            "committed copy and must not fetch:\n  "
            + "\n  ".join(str(panel.data_bundled / n) for n in missing))


def _ms(values) -> str:
    """Mean ± sd over seeds, or 측정 불가 if ANY seed is missing.

    Averaging over the seeds that happened to clear the floor would report a number
    whose population is "three of five splits", with the omission visible only in the
    per-seed n list. §4g.3 asks for an absence there, and an absence is what this gives.
    """
    v = np.asarray(values, dtype=float)
    if np.isnan(v).any():
        return f"측정 불가 ({int((~np.isnan(v)).sum())}/{len(v)} seeds over the floor)"
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}"


def _paired_ci(arm, base, pct=(5, 95)) -> tuple[float, float]:
    """A 90 % interval on the DIFFERENCE between two arms, from their paired draws.

    §4d.1: the resample index sets are shared across arms precisely so this can be
    computed. Reading the overlap of two per-arm intervals as a difference test is what
    that section calls invalid — the arms score the same eval rows, so their draws are
    strongly positively correlated and the per-arm reading is far too loose.
    """
    d = np.asarray(arm, dtype=float) - np.asarray(base, dtype=float)
    lo, hi = np.percentile(d, list(pct))
    return float(lo), float(hi)


def _deployed_q(panel, isoform: str) -> float:
    """The committed deploy-time half-width, for §4f's reference line.

    Goes through `conformal._bundled_quantile` rather than re-parsing the file: the key
    is `"{isoform}|alpha={alpha}|seed={seed}"`, and a second copy of that format here is
    a second thing to keep in step — the first copy of it printed nan.
    """
    q = conformal._bundled_quantile(panel, isoform, conformal.DEFAULT_ALPHA, 0)
    return float("nan") if q is None else q


def _cal_label_share(frame, fit: reliability.SeedFit, lo: int, hi: int) -> float:
    """The label-block share of one window's calibration molecules (§6.4).

    On their **labels**, never on their residuals: residuals are continuous, so a share
    taken over them is ~0 for every window and the column would read as though no window
    carried a block — the opposite of §3b④, which is why §4d's cluster bootstrap is the
    honest interval rather than the molecule one.

    `cal_smiles` indexes back into the frame this fit came from; the frame holds one row
    per SMILES for this isoform, so the lookup keeps the alignment `cal_years` relies on.
    """
    sel = (fit.cal_years >= lo) & (fit.cal_years <= hi)
    if not sel.any():
        return float("nan")
    by_smiles = dict(zip(frame["smi"], frame["pchembl"]))
    y = np.array([by_smiles[s] for s, keep in zip(fit.cal_smiles, sel) if keep])
    return reliability.repeated_label_share(y)[0]


def _arms() -> list[tuple[str, int, int]]:
    """W0 (the whole quarter = R1's mixed calibration) and the three windows."""
    return [("W0 all", 0, 9999), *[(f"W{i + 1} {n}", lo, hi)
                                   for i, (n, lo, hi) in enumerate(reliability.WINDOWS)]]


def _boot_rows(covered: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
    """Coverage of each arm under one shared resample index set."""
    return {name: float(c[idx].mean()) for name, c in covered.items()}


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()
    _refuse_asset_shadow(panel)
    _refuse_unsealed_assets(panel)
    arms = _arms()

    print(f"panel {panel.name} · alpha={conformal.DEFAULT_ALPHA} · "
          f"seeds={list(conformal.SEEDS)} · code_version={code_version()}", flush=True)
    print("Approach C (design §3c): the windows filter fit_seed's calibration quarter and "
          "leave proper-train alone, so within one seed all four arms share one model, one "
          "set of predictions and one set of eval residuals.", flush=True)
    print("W0 is R1's mixed calibration RECOMPUTED here on the same five seeds, not quoted "
          "from STATE §18b — that is what makes the differences seed-paired.", flush=True)
    print("The PRIMARY interval is the seed spread. The bootstraps below it are secondary "
          "and the cluster one is the honest width (design §4d).\n", flush=True)

    for isoform in panel.isoforms:
        frame = reliability.isoform_frame(panel, isoform)
        n_eval = int((frame["fold"] == "eval").sum())
        print("=" * 78, flush=True)
        if n_eval < reliability.MIN_EVAL_LABELS:            # design §4g.4
            print(f"{isoform}  —  STOP: eval fold holds {n_eval} labels, below "
                  f"MIN_EVAL_LABELS={reliability.MIN_EVAL_LABELS}. 측정 불가, no number.",
                  flush=True)
            continue

        eval_rows = frame[frame["fold"] == "eval"].reset_index(drop=True)
        train_rows = frame[frame["fold"] == "train"].reset_index(drop=True)
        eval_smiles = eval_rows["smi"].tolist()
        y_eval = eval_rows["pchembl"].to_numpy()
        eval_keys = reliability.inchikey_set(eval_smiles)
        eval_skel = {k[:_SKEL] for k in eval_keys}

        print(f"{isoform}  —  train fold {len(train_rows)} · sealed eval fold {n_eval}",
              flush=True)
        share, top = reliability.repeated_label_share(y_eval)
        print(f"  eval-fold label blocks (§18g, one population for all four arms): "
              f"{share:.3f} · top5 {[(round(v, 2), c) for v, c in top]}", flush=True)
        print(f"  deployed q = {_deployed_q(panel, isoform):.4f}  — REFERENCE LINE ONLY: "
              f"its calibration set sits inside this fold (§18a), it cannot score it.",
              flush=True)

        # axis (b): similarity to the WHOLE train fold, seed-invariant (design §4e)
        sim_full = applicability.tanimoto_nn_similarity(
            eval_smiles, train_rows["smi"].tolist())

        cov, qs, ns, cal_share = (defaultdict(list) for _ in range(4))
        unmeasured: set[str] = set()      # any arm thin on ANY seed (design §4g.3)
        covered_by_seed: dict[int, dict[str, np.ndarray]] = {}
        per_seed_bins_a, per_seed_bins_b = defaultdict(list), defaultdict(list)
        seed0 = {}

        for seed in conformal.SEEDS:
            fit = reliability.fit_seed(frame, seed=seed)
            # design §0, inherited from R1 and re-run as a regression
            ptr_keys = reliability.inchikey_set(fit.proper_train_smiles)
            cal_keys = reliability.inchikey_set(fit.cal_smiles)
            assert ptr_keys & eval_keys == set(), "proper-train reaches the sealed fold"
            assert cal_keys & eval_keys == set(), "the calibration quarter reaches it"
            print(f"  seed {seed}: proper-train {fit.n_proper_train} ∩ eval = 0 · "
                  f"calibration quarter {fit.n_cal} ∩ eval = 0 · skeleton(14) overlap "
                  f"ptr {len({k[:_SKEL] for k in ptr_keys} & eval_skel)} / cal "
                  f"{len({k[:_SKEL] for k in cal_keys} & eval_skel)} "
                  f"— REPORTED, never used in a conclusion (§18h)", flush=True)

            assert len(fit.residual) == n_eval, \
                "predictions do not align with the eval fold (morgan dropped a row)"
            covered_by_seed[seed] = {}
            for name, lo, hi in arms:
                q, n = reliability.window_quantile(fit, lo, hi)
                ns[name].append(n)
                qs[name].append(q)
                if np.isnan(q):
                    unmeasured.add(name)
                    cov[name].append(float("nan"))
                    covered_by_seed[seed][name] = np.zeros(n_eval, dtype=bool)
                    cal_share[name].append(float("nan"))
                    continue
                c = fit.residual <= q
                covered_by_seed[seed][name] = c
                cov[name].append(float(c.mean()))
                cal_share[name].append(_cal_label_share(frame, fit, lo, hi))
                per_seed_bins_a[name].append(
                    reliability.binned_coverage(fit.residual, fit.nn_sim, q))
                per_seed_bins_b[name].append(
                    reliability.binned_coverage(fit.residual, sim_full, q))
            if seed == 0:
                seed0 = {"fit": fit, "arms": dict(covered_by_seed[0])}

        # ---- the four arms ---------------------------------------------------- #
        print(f"\n  {'arm':<14} {'coverage (seed mean ± sd)':<28} "
              f"{'q (seed mean ± sd)':<24} {'n per seed':<28} cal label blocks",
              flush=True)
        for name, _lo, _hi in arms:
            print(f"  {name:<14} {_ms(cov[name]):<28} {_ms(qs[name]):<24} "
                  f"{str(ns[name]):<28} {_ms(cal_share[name])}", flush=True)
        print("  per-seed q and coverage (so the q-to-coverage step can be checked seed "
              "by seed — under C coverage moves only by q moving):", flush=True)
        for name, _lo, _hi in arms:
            print(f"    {name:<14} q " + " ".join(f"{v:.4f}" for v in qs[name])
                  + "  cov " + " ".join(f"{v:.4f}" for v in cov[name]), flush=True)

        print("\n  seed-paired differences against W0 (the primary interval):", flush=True)
        for name, _lo, _hi in arms[1:]:
            d = np.asarray(cov[name], dtype=float) - np.asarray(cov["W0 all"], dtype=float)
            print(f"    {name} − W0 all : {_ms(d)}   per seed "
                  f"{[round(x, 4) for x in d]}", flush=True)

        # ---- conditional coverage, both axes (G14) ----------------------------- #
        for label, store in (("(a) vs proper-train, per seed",  per_seed_bins_a),
                             ("(b) vs the whole train fold",    per_seed_bins_b)):
            print(f"\n  conditional coverage by similarity bin — axis {label}:", flush=True)
            for name, _lo, _hi in arms:
                if not store[name]:
                    print(f"    {name:<14} 측정 불가", flush=True)
                    continue
                cells = []
                for b in conformal.SIM_BUCKETS:
                    vals = [d[b][0] for d in store[name]]
                    nn = [d[b][1] for d in store[name]]
                    cells.append(f"[{b[0]:.2f},{b[1]:.2f}) {_ms(vals)} n={int(np.mean(nn))}")
                print(f"    {name:<14} " + " | ".join(cells), flush=True)

        # ---- the window-invariant legs, printed once (see the ledger's ruling) -- # 
        fit0 = seed0["fit"]
        print("\n  WINDOW-INVARIANT (the model is the same in all four arms, so these are "
              "one number per isoform, not four):", flush=True)
        nb = reliability.nn_baseline(eval_smiles, train_rows["smi"].tolist(),
                                     train_rows["pchembl"].to_numpy(), y_eval)
        print(f"    1-NN baseline over the WHOLE train fold, allowed to memorise "
              f"(G18, as scripts/reliability_harness.py does it): {nb}", flush=True)
        print(f"    model for comparison, seed 0: MAE {fit0.residual.mean():.3f}",
              flush=True)
        print("    risk–coverage, rejecting the least similar to proper-train first "
              "(seed 0; reject-rate:MAE of what is kept): "
              + " ".join(f"{r:.1f}:{m:.3f}" for r, m, _n in
                         reliability.risk_coverage(1 - fit0.nn_sim, fit0.residual)),
              flush=True)

        print("\n  worst Murcko scaffold clusters of the scored fold, seed 0 "
              f"(min {reliability.MIN_BIN}):", flush=True)
        for name, lo, hi in arms:
            q, _n = reliability.window_quantile(fit0, lo, hi)
            if np.isnan(q):
                print(f"    {name:<14} 측정 불가", flush=True)
                continue
            rows = reliability.scaffold_coverage(eval_smiles, fit0.residual, q)
            if not rows:
                print(f"    {name:<14} no cluster reaches MIN_BIN", flush=True)
                continue
            worst5 = " | ".join(f"{(sc or '(acyclic)')[:20]} {c:.3f} n={k}"
                                for sc, c, k in rows[:5])
            mid, best = rows[len(rows) // 2], rows[-1]
            print(f"    {name:<14} worst5 {worst5}", flush=True)
            print(f"    {'':<14} worst {rows[0][1]:.3f} · median {mid[1]:.3f} · "
                  f"best {best[1]:.3f}  ({len(rows)} clusters ≥ {reliability.MIN_BIN})",
                  flush=True)

        # ---- secondary: the two bootstraps, arms sharing one index set --------- #
        rng = np.random.default_rng(0)
        clusters = defaultdict(list)
        for i, smi in enumerate(eval_smiles):
            clusters[_scaffold(smi)].append(i)
        cluster_idx = [np.asarray(v) for v in clusters.values()]

        mol_draws = defaultdict(list)
        clu_draws = defaultdict(list)
        for _ in range(_BOOT):
            idx = rng.integers(0, n_eval, n_eval)
            picks = rng.integers(0, len(cluster_idx), len(cluster_idx))
            cidx = np.concatenate([cluster_idx[p] for p in picks])
            for name, _lo, _hi in arms:                 # one index set, all four arms
                mol_draws[name].append(np.mean(
                    [covered_by_seed[s][name][idx].mean() for s in conformal.SEEDS]))
                clu_draws[name].append(np.mean(
                    [covered_by_seed[s][name][cidx].mean() for s in conformal.SEEDS]))

        print(f"\n  SECONDARY — {_BOOT}-resample 90 % intervals on the seed-mean coverage, "
              "resample index sets shared across the four arms:", flush=True)
        print(f"    {'arm':<14} {'by molecule':<26} by Murcko cluster  "
              "(the cluster width is the honest one: label blocks, §3b④)", flush=True)
        for name, _lo, _hi in arms:
            if name in unmeasured:
                print(f"    {name:<14} 측정 불가 — no interval is printed for an arm "
                      f"that has no half-width", flush=True)
                continue
            m = np.percentile(mol_draws[name], [5, 95])
            c = np.percentile(clu_draws[name], [5, 95])
            print(f"    {name:<14} [{m[0]:.4f}, {m[1]:.4f}]{'':<8} "
                  f"[{c[0]:.4f}, {c[1]:.4f}]", flush=True)
        print("\n  SECONDARY — 90 % intervals on the DIFFERENCE against W0, taken on the "
              "paired draws (§4d.1). The per-arm intervals above must NOT be read as a "
              "difference test: the arms score the same rows.", flush=True)
        for name, _lo, _hi in arms[1:]:
            if name in unmeasured or "W0 all" in unmeasured:
                print(f"    {name} − W0 all : 측정 불가", flush=True)
                continue
            ml, mh = _paired_ci(mol_draws[name], mol_draws["W0 all"])
            cl, ch = _paired_ci(clu_draws[name], clu_draws["W0 all"])
            print(f"    {name} − W0 all : by molecule [{ml:+.4f}, {mh:+.4f}] · "
                  f"by cluster [{cl:+.4f}, {ch:+.4f}]", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("Wrote nothing. The sealed fold was scored, not modified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
