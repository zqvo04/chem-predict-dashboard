# R3-0 Calibration Recency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether calibrating the 90 % conformal interval on recent chemistry alone restores its coverage on the sealed 2021–2025 eval fold, with three pre-registered calibration windows and the mixed-calibration baseline all scored on that same fold.

**Architecture:** Approach C (design §3c). `fit_seed` already splits the train fold into a scaffold-disjoint proper-train and calibration quarter and already computes the calibration residuals before discarding them. The whole measurement is: keep those residuals, filter them by `year_first` into three windows plus the full quarter, take a conformal quantile per window, and score all four against the one set of eval-fold residuals that seed produced. Inside a seed the four arms share the same model, predictions and residuals and differ only in which molecules set `q`.

**Tech Stack:** Python 3.13, numpy, pandas, scikit-learn (`HistGradientBoostingRegressor` via `src.models.isoform_regressor.fit_regressor`), RDKit, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-30-r3-0-calibration-recency-design.md`

## Global Constraints

- **Nothing is written under `assets/`.** Output is stdout only (design §0). A new script that writes under `assets/` passes every existing guard, so it must carry its own refusal (CLAUDE.md §5).
- **The sealed eval fold is scoring-only** (G15). No threshold, bin edge, window or exclusion rule is chosen from it.
- **Windows are fixed and may not change after the fact** (design §4a): `W1 year_first <= 2016`, `W2 2017 <= year_first <= 2018`, `W3 2019 <= year_first <= 2020`, `W0` = the whole calibration quarter. **Three windows all get reported even if all three fail. No fourth window.**
- **Constants are imported, never restated:** `conformal.DEFAULT_ALPHA` (0.10), `conformal.SIM_BUCKETS`, `conformal.SEEDS` = (0,1,2,3,4), `reliability.MIN_BIN` (15), `reliability.CAL_FRAC` (0.25), `applicability.TANIMOTO_IN_DOMAIN`. Re-choosing one here is a new degree of freedom.
- **Deployed assets and the model are untouched** (G0). `fit_regressor` is not modified — its `random_state=0` stays.
- **Windows apply to the calibration quarter, not to the train fold.** Splitting the train fold by year and taking the complement as proper-train is approach **A**, rejected in design §3b. See design §7.
- **Marginal coverage is never reported alone** (G14): similarity-bin coverage, scaffold-cluster coverage and risk–coverage accompany it, and the 1-NN baseline accompanies the model (G18).
- **Every script refuses a dirty working tree** — the output is quoted into `docs/STATE.md` and stamps `code_version`.
- ROADMAP section numbers are cited, never renumbered.

## Review Focus

Five conditions the design implies that no task's happy path exercises. Each has its test placed in the task that owns the code.

1. **A window empties or thins for some seed but not others** — window sizes vary per seed (design §3d, JAK3 W3 ranges 193–410). A window with too few residuals must be recorded as "측정 불가" and must not silently fall back to the full quarter's `q`. → Task 2.
2. **`year_first` fails to join** — `isoform_frame` merges labels to the split on `smi`; a calibration molecule with no year would be dropped from all three windows and silently shrink them. The windows must be asserted to partition the quarter. → Task 1.
3. **A `data/jak/` cache shadows a committed asset** — `panel_data._cached` prefers `data/jak/` over `assets/jak/`, `asset_freeze` cannot see it, and `build_isoform_dataset` will fetch from the network and write there on a cache miss. → Task 3.
4. **W0's `q` silently stops reproducing R1's** — W0 is the baseline arm; if it drifts from `scripts/reliability_harness.py`'s `q` the whole comparison is against something that is not R1. → Task 2.
5. **A similarity bin is thin under one window's `q` but not another's** — bins below `MIN_BIN` must surface as their `n` with a NaN coverage, never be dropped, since an omitted bin reads as a bin that passed. → Task 3.

---

### Task 1: Carry `year_first` and the calibration residuals

**Files:**
- Modify: `src/reliability.py`
- Test: `tests/test_calibration_recency.py` (create)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `reliability.isoform_frame(panel, isoform) -> DataFrame` gains a `year_first` column (columns become `smi, pchembl, n_meas, fold, year_first`). `reliability.SeedFit` gains `cal_residual: np.ndarray` and `cal_years: np.ndarray`, both aligned with the existing `cal_smiles`. `reliability.WINDOWS: tuple[tuple[str, int, int], ...]` = `(("<=2016", 0, 2016), ("2017-18", 2017, 2018), ("2019-20", 2019, 2020))`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from src import conformal, reliability
from src.panels import DEFAULT_PANEL


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_isoform_frame_carries_year_first_for_every_row(isoform):
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    assert "year_first" in frame.columns
    assert frame["year_first"].notna().all()
    train = frame[frame["fold"] == "train"]
    evalf = frame[frame["fold"] == "eval"]
    assert train["year_first"].max() <= 2020
    assert evalf["year_first"].min() >= 2021


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_windows_partition_the_calibration_quarter(isoform):
    """Review Focus 2: a year that fails to join would shrink every window silently."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    assert len(fit.cal_residual) == len(fit.cal_smiles) == len(fit.cal_years)
    counts = [int(((fit.cal_years >= lo) & (fit.cal_years <= hi)).sum())
              for _name, lo, hi in reliability.WINDOWS]
    assert sum(counts) == len(fit.cal_smiles)


def test_keeping_the_calibration_residuals_does_not_move_q():
    """The new fields are additive: R1's half-width is unchanged."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK1")
    fit = reliability.fit_seed(frame, seed=0)
    assert fit.q == conformal.conformal_quantile(
        fit.cal_residual, conformal.DEFAULT_ALPHA)
    assert np.all(fit.cal_residual >= 0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_calibration_recency.py -v`
Expected: FAIL — `year_first` missing from the frame, `SeedFit` has no `cal_residual`, `reliability.WINDOWS` undefined.

- [ ] **Step 3: Make the three changes in `src/reliability.py`**

Add module constant `WINDOWS` beside `TAU`/`MIN_BIN`, with a comment naming design §4a as its source. In `isoform_frame`, take `year_first` from the split alongside `fold` (`panel_data.load_eval_split(panel)[["smi", "fold", "year_first"]]`) and add it to the returned column list; the join is already an inner join on `smi`, so no row gains or loses. In `SeedFit`, add the two fields with a docstring line saying why they are kept — `fit_seed` already computes `cal_res` and throws it away after taking `q`, and R3-0 needs exactly those residuals sliced by year. In `fit_seed`, pass `cal_residual=cal_res` and `cal_years=train["year_first"].to_numpy()[mask_tr][cal]`.

- [ ] **Step 4: Run them to verify they pass**

Run: `python -m pytest tests/test_calibration_recency.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Verify the existing callers are unaffected**

Run: `python -m pytest tests/test_reliability.py tests/test_applicability_candidates.py -q`
Expected: PASS, same counts as before the change.

- [ ] **Step 6: Commit**

```bash
git add src/reliability.py tests/test_calibration_recency.py
git commit -m "Keep the calibration residuals and their years"
```

---

### Task 2: The windowed half-width and its coverage

**Files:**
- Modify: `src/reliability.py`
- Test: `tests/test_calibration_recency.py`

**Interfaces:**
- Consumes: `SeedFit.cal_residual`, `SeedFit.cal_years`, `reliability.WINDOWS` from Task 1.
- Produces: `reliability.window_quantile(fit: SeedFit, lo: int, hi: int, min_n: int = MIN_CAL) -> tuple[float, int]` returning `(q, n)` with `q = nan` when `n < min_n`; `reliability.MIN_CAL = 100`. The bootstrap lives in the script, not here (design §7: it is not reused).

- [ ] **Step 1: Write the failing tests**

```python
def test_window_quantile_returns_nan_below_the_floor():
    """Review Focus 1: a thin window is 측정 불가, never a fallback to W0's q."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK1")
    fit = reliability.fit_seed(frame, seed=0)
    q, n = reliability.window_quantile(fit, 1900, 1901)      # no molecule is this old
    assert n == 0
    assert np.isnan(q)
    assert reliability.MIN_CAL == 100


@pytest.mark.parametrize("isoform", ["JAK1", "JAK2", "JAK3"])
def test_the_full_quarter_window_reproduces_r1s_half_width(isoform):
    """Review Focus 4: W0 is the baseline arm and must be R1's own number."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, isoform)
    fit = reliability.fit_seed(frame, seed=0)
    q, n = reliability.window_quantile(fit, 0, 2020)
    assert n == len(fit.cal_residual)
    assert q == pytest.approx(fit.q)


@pytest.mark.parametrize("seed", list(conformal.SEEDS))
def test_calibration_quarter_is_scaffold_disjoint_from_proper_train(seed):
    """Design §3c's load-bearing property: approach C keeps this at 0, A broke it."""
    from src.models.scaffold_split import _scaffold
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK3")
    fit = reliability.fit_seed(frame, seed=seed)
    ptr = {_scaffold(s) for s in fit.proper_train_smiles}
    assert [s for s in fit.cal_smiles if _scaffold(s) in ptr] == []
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_calibration_recency.py -v -k "window_quantile or half_width or scaffold_disjoint"`
Expected: FAIL — `window_quantile` and `MIN_CAL` undefined.

- [ ] **Step 3: Implement `window_quantile` in `src/reliability.py`**

Selects `cal_residual` where `lo <= cal_years <= hi`, returns `(nan, n)` when `n < min_n` and otherwise `(conformal.conformal_quantile(selected, conformal.DEFAULT_ALPHA), n)`. Its docstring records why the floor is 100 and not `MIN_BIN`: `MIN_BIN` is a per-bin coverage threshold and 15 calibration residuals cannot support a 0.90 quantile; the hard floor is `1/alpha - 1 = 9` and 100 is the operational one (design §4g.3).

- [ ] **Step 4: Run them to verify they pass**

Run: `python -m pytest tests/test_calibration_recency.py -v`
Expected: PASS (15 tests).

- [ ] **Step 5: Commit**

```bash
git add src/reliability.py tests/test_calibration_recency.py
git commit -m "Add the windowed conformal half-width"
```

---

### Task 3: The measurement script

**Files:**
- Create: `scripts/calibration_recency.py`
- Test: `tests/test_calibration_recency.py`

**Interfaces:**
- Consumes: `reliability.window_quantile`, `reliability.WINDOWS`, `SeedFit.cal_residual/cal_years`, and from R1 unchanged: `reliability.binned_coverage`, `scaffold_coverage`, `risk_coverage`, `nn_baseline`, `repeated_label_share`, `inchikey_set`.
- Produces: stdout only. No importable surface beyond `main()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_script_refuses_a_cache_that_shadows_a_committed_asset(tmp_path, monkeypatch):
    """Review Focus 3: data/jak/ wins over assets/jak/ and asset_freeze cannot see it."""
    import scripts.calibration_recency as cr
    panel = DEFAULT_PANEL
    shadow = panel.data_cache / "eval_split.parquet"
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_bytes(b"not a parquet")
    try:
        with pytest.raises(SystemExit, match="shadow"):
            cr._refuse_asset_shadow(panel)
    finally:
        shadow.unlink()


def test_thin_bins_surface_as_nan_with_their_n():
    """Review Focus 5: an omitted bin reads as a bin that passed."""
    residual = np.zeros(20)
    nn_sim = np.full(20, 0.40)              # every molecule in one bin
    out = reliability.binned_coverage(residual, nn_sim, 1.0)
    thin = [(cov, n) for (lo, _hi), (cov, n) in out.items() if n < reliability.MIN_BIN]
    assert thin, "expected at least one bin below MIN_BIN"
    assert all(np.isnan(cov) for cov, _n in thin)
    assert len(out) == len(conformal.SIM_BUCKETS)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_calibration_recency.py -v -k "shadow or thin_bins"`
Expected: FAIL — `scripts.calibration_recency` does not exist.

- [ ] **Step 3: Write `scripts/calibration_recency.py`**

Module docstring states, in this order: the design document and the commit that pre-registered it; that windows filter the calibration quarter and proper-train is untouched (and that splitting the train fold instead is approach A, rejected in §3b); that nothing is written and the sealed fold is scored only; and that W0 is R1's own arm recomputed rather than quoted. Copy `_refuse_dirty` from `scripts/time_blind_control.py` and `_refuse_asset_shadow` from `scripts/calibration_window_scaffold_audit.py`.

Per isoform, over `conformal.SEEDS`: build the frame, fit via `reliability.fit_seed`, assert `proper_train ∩ eval == 0` and `cal ∩ eval == 0` on InChIKeys (design §0 — inherited from R1 and re-run as a regression), print the 14-character skeleton overlaps as reported-not-asserted, then for each of W0 + the three windows take `window_quantile` and the coverage of that seed's `fit.residual` against it. Print, per window: mean ± sd of coverage over seeds; mean ± sd of `q`; the per-seed `n`; coverage per similarity bin on both axes (design §4e — `fit.nn_sim` for ⓐ, and `applicability.tanimoto_nn_similarity(eval_smiles, train_smiles)` for ⓑ); scaffold-cluster coverage at seed 0; the risk–coverage grid; the 1-NN baseline; and the calibration window's own `repeated_label_share`. Print the eval fold's `repeated_label_share` once per isoform, not per window (design §6.4). Print the seed-paired differences W1−W0, W2−W0, W3−W0 as mean ± sd over seeds. Header carries `code_version`, alpha, seeds, and the sentence that W0 is the recomputed R1 baseline.

Three further requirements from the design, each one line of output:

- **Design §4g.4:** skip an isoform whose eval fold holds fewer than `reliability.MIN_EVAL_LABELS` labels, printing the stop rather than a number, as `scripts/reliability_harness.py` does. It will not fire at 2,205–2,310; it is there so that it would.
- **Design §4f:** print the deployed `q` from `conformal.bundled_quantiles(panel)` beside the four arms, labelled a reference line only — it cannot score this fold (§18a).
- **Design §4d, secondary:** a 1,000-resample 90 % interval on each arm's coverage, with **the resample index sets shared across the four arms** so the arms stay paired, and a second interval resampling **Murcko scaffold clusters** instead of molecules. Print both. The cluster one is the honest width given that the calibration windows' label-block share runs to 40.4 % (design §3b④); the molecule one is there to show the difference. Neither is the primary interval — the seed spread is — and the output says so.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_calibration_recency.py -v`
Expected: PASS (17 tests).

- [ ] **Step 5: Commit, then run the measurement from a clean tree**

```bash
git add scripts/calibration_recency.py tests/test_calibration_recency.py
git commit -m "Add the R3-0 calibration recency measurement"
python scripts/calibration_recency.py | tee /tmp/claude-0/s/648775727900/scratchpad/r3-0.txt
```

Expected: exits 0, both intersection assertions print 0 for all three isoforms, nothing is written under `assets/`.

- [ ] **Step 6: Confirm the tree is unchanged by the run**

Run: `git status --porcelain && git diff --stat -- assets/`
Expected: both empty.

---

### Task 4: Record the result

**Files:**
- Modify: `docs/STATE.md` (new section §20 + reproduction-table rows)
- Modify: `docs/PLAN.md` (R3-0 row in §1 and §4)

**Interfaces:**
- Consumes: the raw stdout from Task 3.
- Produces: nothing code depends on.

- [ ] **Step 1: Run `red-team` on the numbers before writing them**

ROADMAP §11: a new number goes to `red-team` before it reaches README, VALIDATION or STATE. Give it the raw output, the design document and §18/§19.

- [ ] **Step 2: Write `docs/STATE.md` §20**

Follow §18's shape: measurement date, `code_version`, design path and its pre-registration commit, reproduction command. The four-arm table (W0/W1/W2/W3 × three isoforms) with coverage, `q` and per-seed `n`; the seed-paired differences; conditional coverage on both axes; scaffold clusters; risk–coverage; the 1-NN baseline. Then a "이 절이 말하지 않는 것" subsection carrying design §6's limits — the thinnest cell at 193, window sizes varying per seed, calibration label-block share, the three isoforms not being independent, and that these are the harness's model and not the deployed one. **Write only what survived step 1**, as §18 and §19 did.

- [ ] **Step 3: Add the reproduction-table rows**

One row per number group, each naming `scripts/calibration_recency.py` and `tests/test_calibration_recency.py`, in the same ✅/❌/⚠️/⛔ vocabulary the table already uses. Add a row for `scripts/calibration_window_scaffold_audit.py` covering §3b's diagnostic.

- [ ] **Step 4: Update `docs/PLAN.md`**

Add the R3-0 row to §1's progress table and mark it in §4's stage list, with what it decides for R3 (recovered → re-calibration plus a validity-period operating rule; not recovered → Mondrian and ACI). Cite ROADMAP sections; renumber nothing.

- [ ] **Step 5: Run the full suite**

Run: `rm -f data/jak/gap_distribution.npz && python -m pytest tests/ -q -n 4`
Expected: the pre-change baseline plus the new tests, no new failures. Record the exact counts in §20's reproduction note.

- [ ] **Step 6: Commit and push**

```bash
git add docs/STATE.md docs/PLAN.md
git commit -m "Record R3-0 in STATE"
git push
```
