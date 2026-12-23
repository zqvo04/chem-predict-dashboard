#!/usr/bin/env bash
# Reproduce every measured number the repo currently claims.
#
#   ./scripts/reproduce.sh
#
# As the funnel is built (STEP 3+), each step appends its metric-regenerating
# command here, so one script always rebuilds the whole VALIDATION.md story from
# a clean checkout. Today it covers: the test suite + the Gate 0 data audit.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Test suite =="
python -m pytest tests/ -q

echo
echo "== Panel data layer (STEP 2 / 15) =="
echo "Builds/caches the per-isoform regression datasets + cross-measured join."
python -m src.data.panel_data jak

echo
echo "== Per-isoform regressors (STEP 3) =="
echo "5-seed scaffold-split MAE/RMSE/R2/Spearman per isoform (a few minutes)."
python -m src.models.isoform_regressor

echo
echo "== Selectivity gap validation (STEP 4) =="
echo "5-seed predicted-vs-measured gap Spearman + enrichment on the cross-measured set."
python -m src.selectivity
python scripts/make_hero_figure.py

echo
echo "== Conformal coverage (STEP 5) =="
echo "5-seed empirical coverage at 90% nominal, the 3-arm gap-interval comparison"
echo "(summed / flat / difficulty-scaled, STEP 14) + coverage-vs-nominal figure."
python -m src.conformal
python scripts/make_coverage_figure.py

echo
echo "== Applicability domain (STEP 6) =="
echo "In- vs out-of-domain error margin + money plot."
python -m src.applicability
python scripts/make_ad_figure.py

echo
echo "== Binder gate (STEP 10, Tier 0.5) =="
echo "Build the physchem-matched presumed-inactives (needs network to ten ChEMBL"
echo "targets; caches under data/) and the binder gate: ROC-AUC + Youden's-J point."
python -m src.data.negatives
python -m src.models.binder_gate

echo
echo "== Tiered wide screen (STEP 7) =="
echo "Screen the diverse library down the funnel to a selective + in-domain shortlist."
python -m src.data.library
python -m src.funnel

echo
echo "== Funnel loop, one worked case (STEP 8) =="
echo "B -> SELECT -> A (generate + re-score) -> before/after report + figure."
python scripts/run_loop.py

echo
echo "== Panel registry + leakage check (STEP 15) =="
echo "Lists the registered selectivity panels and checks each is disjoint from the"
echo "binder gate's negative basket and the wide library's targets."
python -m src.panels

echo
echo "== Gate 0 data audit (VALIDATION.md) =="
echo "Needs network to ChEMBL on first run; results cache under data/cache/."
python scripts/gate0_audit.py

echo
echo "== Chirality audit (STATE.md section 3) =="
echo "How much of the training data the achiral ECFP4 representation collapses, how"
echo "much of that is chirality rather than hashing, and what a two-stage design"
echo "would lose. Committed assets only, no network."
python scripts/chirality_audit.py

echo
echo "== Suitability screen, Stage 0.5 (per panel) =="
echo "One gate — cross-measured molecules, below which no conformal gap interval"
echo "exists — and four counts printed beside JAK's own, with no verdict attached."
python scripts/suitability_screen.py

echo
echo "== Funnel falsification, both arms (STATE.md sections 2 / 2a) =="
echo "The deployed cascade scored against 414 measured non-binders, and against"
echo "post-2020 actives through regressors refit on the pre-cut data only."
python scripts/funnel_falsification_audit.py

echo
echo "== Paralog transfer baseline, LOTO (STATE.md section 4d) =="
echo "Each held-out target scored by a model trained on its own data and by one that"
echo "only saw the paralogs, split by whether the paralogs had the molecule."
python scripts/loto_audit.py

echo
echo "== Nearest-neighbour baseline (STATE.md section 4c / VALIDATION.md) =="
echo "The gap and potency claims against a Tanimoto 1-NN lookup on the same split,"
echo "the same fingerprints and the same metric."
python scripts/nn_baseline_audit.py

echo
echo "== Learning curves, per axis (STATE.md section 4b) =="
echo "Whether another round's worth of molecules still moves either model, measured"
echo "against the seed-to-seed noise floor (~12 minutes)."
python scripts/learning_curve_audit.py

echo
echo "== early_stopping='auto' audit (STATE.md section 4a) =="
echo "Whether early stopping is on per isoform, whether it ever fired, and whether the"
echo "deployed model and the evaluated model land on the same side of the threshold."
python scripts/early_stopping_audit.py

echo
echo "== Assay-type + time-split audit (VALIDATION.md) =="
echo "Re-tests the headline gap claim on the ATP-independent Ki/Kd subset and on a"
echo "publication-year cut. Either can invalidate a headline number — that is the point."
python scripts/assay_time_audit.py

echo
echo "== Binder gate A/B, negative class (STATE.md section 2b) =="
echo "Presumed-only versus presumed-plus-measured negatives, identical positives,"
echo "scored on held-out measured non-binders and held-out actives."
python scripts/gate_ab_audit.py

echo
echo "== Same-document labels (P4.1, open question 3) =="
echo "The selectivity gap rebuilt from one publication per molecule, against the"
echo "pooled-median labels the deployed models train on. Same metric as Gate 4."
python scripts/matched_label_audit.py

echo
echo "== Two-part model, both arms (A2, open question 1) =="
echo "EV = P(binder) x regressor + (1 - P) x floor, scored against the sealed"
echo "non-binders and post-cut actives through one pre-cut refit."
python scripts/two_part_audit.py

echo
echo "== EV wiring decision, gap axis (Wave 5) =="
echo "What multiplying the gap by P(binder) does to the selectivity ranking, and"
echo "how far it would reorder the deployed shortlist."
python scripts/ev_gap_audit.py

echo
echo "== DMTA loop, three rounds (STATE.md section 11) =="
echo "Selection, measured answers from the sealed eval fold, and a random control"
echo "arm every round. Models are frozen; only acquisition changes."
python scripts/dmta_run.py jak jak-reproduce 3
python scripts/make_cases_index.py

echo
echo "Done. Compare the Gate 0 tables above against VALIDATION.md."
