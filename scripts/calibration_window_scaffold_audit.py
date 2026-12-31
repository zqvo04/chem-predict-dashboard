#!/usr/bin/env python3
"""R3-0's blocking diagnostic: how much does approach A's lost scaffold disjointness move `q`?

Pre-registered in `docs/superpowers/specs/2026-12-30-r3-0-calibration-recency-design.md`
§3a (commit `044852e`, before this script existed). The design cannot be closed without
this number, and the number must not cost a scoring of the sealed fold.

**The sealed eval fold is never scored here.** Everything below happens inside the train
fold (year_first <= 2020). The script asserts that no eval row is predicted on, so the
seal is not spent on a question about the design rather than about the model.

What A does, and why it needs measuring: `src/reliability.py`'s `fit_seed` calibrates on a
**scaffold-disjoint** quarter, and its docstring says why — a calibration set filled with
the proper-train's own analogues makes the half-width optimistic. Approach A replaces that
split with a **year** window and proper-train with its complement, so the same Murcko
scaffold now sits on both sides: 12-22 % of each window's rows, varying per window and not
monotonically (design §3a). That matters because design §4f reads "recovery" off `q`:
q similar + coverage up means the distribution matched, q larger + coverage up means the
interval was merely widened. A third mechanism moving `q` breaks that rule.

So this prints, per window, the half-width computed two ways:

    q_all       every calibration residual            <- what A1 would use
    q_disjoint  only rows whose scaffold is absent    <- what A2 would use
                from that window's proper-train

and the mean |residual| of each subset, which shows the mechanism directly rather than
only its effect. `q_all - q_disjoint` is the bias A1 carries into §4f.

Writes nothing. Refuses a dirty tree, as the R1 scripts do. Refuses a `data/jak/` cache
that would shadow a committed asset (design §5, deliverable 3) — `asset_freeze` cannot see
that path and a stale file there silently replaces the sealed split.

    python scripts/calibration_window_scaffold_audit.py [panel]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, reliability                            # noqa: E402
from src.data import panel_data                                   # noqa: E402
from src.loop_contract import code_version                        # noqa: E402
from src.models.features import morgan_matrix                     # noqa: E402
from src.models.isoform_regressor import fit_regressor            # noqa: E402
from src.models.scaffold_split import _scaffold                   # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                    # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

# design §4a, pre-registered and not re-chosen here
WINDOWS = (("<=2016", 0, 2016), ("2017-18", 2017, 2018), ("2019-20", 2019, 2020))


def _refuse_dirty() -> None:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit("the working tree is dirty and this run stamps code_version:\n  "
                         + "\n  ".join(out.splitlines()))


def _refuse_asset_shadow(panel) -> None:
    """Design §5: `panel_data._cached` prefers `data/jak/` over `assets/jak/`.

    A test-planted or stale file there shadows the committed asset without touching
    `assets/`, so `.claude/hooks/asset_freeze.py` never sees it — the same failure mode
    as `data/jak/gap_distribution.npz` hiding the committed 6 120-row asset.
    """
    shadows = [panel.data_cache / f"{iso}.parquet" for iso in panel.isoforms]
    shadows.append(panel.data_cache / "eval_split.parquet")
    present = [p for p in shadows if p.exists()]
    if present:
        raise SystemExit(
            "a cache file under data/ would shadow a committed asset; remove it so this "
            "run reads the sealed copy:\n  " + "\n  ".join(str(p) for p in present))


def _train_frame(panel, isoform: str):
    """This isoform's train-fold rows, with the year each molecule first appears.

    `reliability.isoform_frame` carries `year_first` itself since R3-0's Task 1; merging
    the split's copy in again made pandas suffix both to `year_first_x`/`year_first_y`
    and every line below raised. Kept as its own function so a test can run it without
    running the whole audit.
    """
    frame = reliability.isoform_frame(panel, isoform)
    train = frame[frame["fold"] == "train"].reset_index(drop=True)
    assert not (train["year_first"] > panel_data.EVAL_TIME_CUT).any(), \
        "a train-fold row is dated after the time cut"
    assert train["year_first"].notna().all(), "a train-fold row has no year"
    return train


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()
    _refuse_asset_shadow(panel)

    print(f"panel {panel.name} · alpha={conformal.DEFAULT_ALPHA} · "
          f"code_version={code_version()}", flush=True)
    print("TRAIN FOLD ONLY — the sealed eval fold is not scored (design §3a). q_all is "
          "what A1 would use, q_disjoint what A2 would use.\n", flush=True)

    for isoform in panel.isoforms:
        train = _train_frame(panel, isoform)

        X, mask = morgan_matrix(train["smi"].tolist())
        y = train["pchembl"].to_numpy()[mask]
        year = train["year_first"].to_numpy()[mask]
        scaf = np.array([_scaffold(s) for s in
                         (s for s, k in zip(train["smi"], mask) if k)])

        print(f"{'=' * 78}\n{isoform}  —  train fold {len(y)} "
              f"(morgan dropped {len(train) - len(y)})", flush=True)

        for name, lo, hi in WINDOWS:
            cal = (year >= lo) & (year <= hi)
            ptr = ~cal
            shared = np.isin(scaf[cal], list(set(scaf[ptr])))

            model = fit_regressor(X[ptr], y[ptr])
            res = np.abs(y[cal] - model.predict(X[cal]))
            q_all = conformal.conformal_quantile(res, conformal.DEFAULT_ALPHA)
            q_dis = conformal.conformal_quantile(res[~shared], conformal.DEFAULT_ALPHA)

            print(f"  {name:8s} cal {int(cal.sum()):5d} · proper-train {int(ptr.sum()):5d}"
                  f" · scaffold-shared {int(shared.sum()):5d} ({shared.mean():5.1%})",
                  flush=True)
            print(f"     q_all {q_all:.4f} (n={int(cal.sum())})   "
                  f"q_disjoint {q_dis:.4f} (n={int((~shared).sum())})   "
                  f"q_all - q_disjoint {q_all - q_dis:+.4f}", flush=True)
            print(f"     mean |residual|  shared {res[shared].mean():.4f}   "
                  f"disjoint {res[~shared].mean():.4f}   "
                  f"ratio {res[shared].mean() / res[~shared].mean():.3f}x", flush=True)

            # the window's own label-block share — the quantity that distorts q
            # (design §6.4: the eval fold's share is identical across windows)
            share, head = reliability.repeated_label_share(y[cal])
            print(f"     calibration label blocks: top-5 repeated values hold "
                  f"{share:.1%} — {', '.join(f'{v:.2f}x{n}' for v, n in head)}",
                  flush=True)

    print(f"\n{'=' * 78}\nnothing was written; the sealed eval fold was not scored.",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
