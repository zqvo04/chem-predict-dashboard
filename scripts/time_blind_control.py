#!/usr/bin/env python3
"""R1's control: the same construction with no time cut, to see whether the cut is the cause.

Pre-registered in design §11a (commit `a8ba30d`) before this script existed, because a
control chosen after seeing which answer it gives is not a control.

`scripts/reliability_harness.py` measures ~0.54-0.69 coverage at a 0.90 nominal level on
the sealed post-2020 fold. Three explanations fit that: the time cut, the harness's own
scaffold calibration split, or its smaller training set. This separates them. Same
estimator, same fingerprint, same 0.25 scaffold calibration split, same seeds, same
alpha, and a **strictly smaller** training set — only the scored population changes, to
a pre-2020 scaffold holdout sized to match that isoform's eval fold.

If coverage returns to nominal here, the two rival explanations are refuted and the
shortfall belongs to the time cut. If it does not, the harness's headline sentence does
not stand, and that is the result.

The control's per-bin numbers are not quoted: its thin bins sit exactly where the
harness's worst bins are. It bounds the marginal number only (§11a).

Writes nothing. Refuses a dirty tree, as the harness does.

    python scripts/time_blind_control.py [panel]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, reliability                            # noqa: E402
from src.loop_contract import code_version                        # noqa: E402
from src.models.features import morgan_matrix                     # noqa: E402
from src.models.isoform_regressor import fit_regressor            # noqa: E402
from src.models.scaffold_split import scaffold_split              # noqa: E402
from src.panels import DEFAULT_PANEL, get_panel                   # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]


def _refuse_dirty() -> None:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit("the working tree is dirty and this run stamps code_version:\n  "
                         + "\n  ".join(out.splitlines()))


def control_seed(frame, n_scored: int, seed: int) -> tuple[float, float, float, int, int]:
    """One seed of the control: (coverage, q, signed residual mean, n_train, n_cal).

    The scored set is carved out of the pre-2020 molecules by scaffold, sized to the
    eval fold, and the remaining pre-2020 molecules — fewer than the harness had — are
    split into proper-train and calibration exactly as the harness splits them.
    """
    train = frame[frame["fold"] == "train"].reset_index(drop=True)
    X, mask = morgan_matrix(train["smi"].tolist())
    y = train["pchembl"].to_numpy()[mask]
    kept = [s for s, k in zip(train["smi"], mask) if k]

    frac = min(0.9, n_scored / len(kept))
    pool, scored = scaffold_split(kept, test_frac=frac, seed=seed)
    ptr_rel, cal_rel = scaffold_split([kept[i] for i in pool],
                                      test_frac=reliability.CAL_FRAC, seed=seed)
    ptr, cal = pool[ptr_rel], pool[cal_rel]

    model = fit_regressor(X[ptr], y[ptr])
    q = conformal.conformal_quantile(np.abs(y[cal] - model.predict(X[cal])),
                                     conformal.DEFAULT_ALPHA)
    pred = model.predict(X[scored])
    signed = float(np.mean(y[scored] - pred))
    return (float((np.abs(y[scored] - pred) <= q).mean()), float(q), signed,
            len(ptr), len(cal))


def main() -> int:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    _refuse_dirty()
    print(f"panel {panel.name} · alpha={conformal.DEFAULT_ALPHA} · "
          f"seeds={conformal.SEEDS} · code_version={code_version()}")
    print("control: same construction, SMALLER training set, scored on a pre-2020 "
          "scaffold holdout the size of the eval fold. Nominal 0.90.\n")

    for isoform in panel.isoforms:
        frame = reliability.isoform_frame(panel, isoform)
        n_scored = int((frame["fold"] == "eval").sum())
        rows = [control_seed(frame, n_scored, seed) for seed in conformal.SEEDS]
        cov = np.array([r[0] for r in rows])
        q = np.array([r[1] for r in rows])
        signed = np.array([r[2] for r in rows])
        print(f"{isoform}  scored {n_scored} (pre-2020) · proper-train {rows[0][3]} · "
              f"calibration {rows[0][4]}")
        print(f"  coverage {cov.mean():.3f} ± {cov.std():.3f}   q {q.mean():.4f} "
              f"± {q.std():.4f}   signed residual {signed.mean():+.3f}")

    print("\nper-bin numbers are deliberately not printed: the control's thin bins sit "
          "where the harness's worst bins are (design §11a).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
