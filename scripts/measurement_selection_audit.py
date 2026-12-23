#!/usr/bin/env python3
"""Is "selective" separable from "someone chose to measure it on the whole panel"?

The gap claim is a ranking claim: the top decile by predicted gap holds ~4.5x more
>=10x-selective molecules than the base rate (VALIDATION.md). Every molecule in that
evaluation is cross-measured — measured on all three isoforms — and nobody measures a
molecule on a full paralog panel at random. Chemists run the panel on series they are
already developing for selectivity, so the cross-measured set is a *chosen* set.

If being chosen is itself predictable from ECFP4, then part of what the gap model
ranks may be "this looks like the chemistry that gets panel-tested" rather than "this
molecule is selective". This script measures how much of that signal exists, by
asking the easiest possible version of the question:

    label  = 1 if the molecule is cross-measured, 0 if it is measured on at least
             one panel member and not on all of them
    input  = the same ECFP4 the gap models use
    metric = the same top-decile enrichment the gap claim is quoted in
             (src.selectivity._enrichment), on the same scaffold split protocol
             and the same seeds

Two enrichments then sit side by side: how well a model finds selective molecules,
and how well a model finds measured-on-the-whole-panel molecules. They are computed
on different populations — the gap on the cross-measured set, selection on the union
— so this is a comparison of *scale*, not a subtraction. What it cannot do is
separate the two: a high selection enrichment does not prove the gap enrichment is
an artifact, it says the two rankings are drawing on comparably learnable structure
and that the gap number alone does not establish which.

**Pre-registered before running.** Population, label, features, split, seeds and
metric are fixed in this file, and this file is committed before the numbers exist.
Nothing here is to be adjusted after reading the output — the whole point of the
measurement is lost if the thresholds move to meet it.

    python scripts/measurement_selection_audit.py [panel]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import panel_data                                     # noqa: E402
from src.models.features import morgan_matrix                       # noqa: E402
from src.models.scaffold_split import scaffold_split                # noqa: E402
from src.panels import DEFAULT_PANEL, PanelSpec, get_panel          # noqa: E402
from src.selectivity import SEEDS, _enrichment, evaluate_gap        # noqa: E402

TEST_FRAC = 0.2


def population(panel: PanelSpec) -> pd.DataFrame:
    """Every molecule measured on at least one panel member, labelled by selection.

    The contrast is deliberately the measured population and not the wide library:
    against the library the label would be "is this molecule a JAK compound at all",
    which is the binder gate's question and already known to be easy. Against
    molecules someone did measure on one isoform, the label is specifically "did
    this one get sent to the whole panel".
    """
    chosen = set(panel_data.build_cross_measured(panel)["smi"])
    seen: set[str] = set()
    for isoform in panel.isoforms:
        frame = pd.read_parquet(panel.data_bundled / f"{isoform}.parquet")
        seen.update(frame["smi"])
    smiles = sorted(seen)
    return pd.DataFrame({"smi": smiles,
                         "cross_measured": [float(s in chosen) for s in smiles]})


def selection_enrichment(panel: PanelSpec, seeds: tuple[int, ...] = SEEDS) -> dict:
    """Top-decile enrichment of cross-measured molecules under an ECFP4 classifier."""
    frame = population(panel)
    X, mask = morgan_matrix(frame["smi"].tolist())
    frame = frame[mask].reset_index(drop=True)
    kept = frame["smi"].tolist()
    y = frame["cross_measured"].to_numpy()

    enrich, auc = [], []
    for seed in seeds:
        tr, te = scaffold_split(kept, test_frac=TEST_FRAC, seed=seed)
        model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                               random_state=0).fit(X[tr], y[tr])
        score = model.predict_proba(X[te])[:, 1]
        # `_enrichment` reads a hit as `y_true >= 1.0`, which for a 0/1 label is the
        # label itself — the identical function the gap claim is quoted through.
        enrich.append(_enrichment(y[te], score))
        auc.append(roc_auc_score(y[te], score))

    return {"n": len(kept), "n_chosen": int(y.sum()), "base_rate": float(y.mean()),
            "enrichment_mean": float(np.nanmean(enrich)),
            "enrichment_std": float(np.nanstd(enrich)),
            "auc_mean": float(np.mean(auc)), "n_seeds": len(seeds)}


def main() -> None:
    panel = get_panel(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PANEL
    selection = selection_enrichment(panel)
    gap = evaluate_gap(panel)

    print(f"\n{'=' * 74}\nMeasurement-selection audit — panel {panel.name}\n{'=' * 74}")
    print(f"  population   {selection['n']} molecules measured on at least one member")
    print(f"  chosen       {selection['n_chosen']} of them are cross-measured "
          f"({selection['base_rate']:.1%} base rate)")
    print(f"  split        scaffold, test {TEST_FRAC:.0%}, "
          f"{selection['n_seeds']} seeds, ECFP4 as the gap models use")

    print(f"\n  {'ranking':34} {'top-decile enrichment':>22} {'base rate':>12}")
    print(f"  {'predicted gap -> >=10x selective':34} "
          f"{gap.enrichment_mean:>18.2f}x {'':3} {gap.base_selective_rate:>11.1%}")
    print(f"  {'ECFP4 -> was cross-measured':34} "
          f"{selection['enrichment_mean']:>18.2f}x {'':3} {selection['base_rate']:>11.1%}")
    print(f"\n  classifier ROC-AUC for 'was cross-measured': "
          f"{selection['auc_mean']:.3f}")

    print("\n  The two rows are different populations — the gap row is scored on the "
          "cross-measured\n  set, the selection row on the union — so this is a "
          "comparison of scale, not a difference.\n  A selection enrichment near the "
          "gap's says the panel-testing decision is about as learnable\n  from "
          "structure as selectivity itself, and that the gap number alone does not "
          "say which\n  of the two a high rank is reporting.")


if __name__ == "__main__":
    main()
