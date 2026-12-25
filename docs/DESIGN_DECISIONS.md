# Design decisions — JAK-selectivity screening funnel

Why the funnel is built the way it is. This document is the rationale companion to
the [Roadmap](../README.md#how-the-funnel-was-built-step-by-step). It records
decisions and the reasoning (including rejected alternatives), so future changes
argue with the reasoning rather than silently reverse it.

**Status:** built (STEP 0–9). This records the *why*; the measured numbers live in
[VALIDATION.md](VALIDATION.md). Where a threshold is stated, it is a *gate* the
build passed.

---

## 0. What problem the funnel actually solves

The v1 pipeline is a sound engineering skeleton with a hollow scientific value
proposition. Four gaps make its output untrustworthy *as discovery*:

1. **Fake novelty.** PubChem 2D-similarity expansion returns near-analogues of
   known actives, inside the training scaffold neighborhood. The headline
   scaffold-split R² (generalization to new chemotypes) does not describe these
   near-duplicates. The "discovery" output is interpolation dressed as prediction.
2. **No trust signal.** Predictions carry no uncertainty and no domain-of-validity;
   an in-domain estimate and a wild extrapolation are visually identical.
3. **Unvalidated ranking.** The composite score's weights are validated against no
   endpoint. There is no evidence the ranking enriches for anything.
4. **Censored, biased label.** Regression trains only on *quantified* pchembl, so
   the model never sees a true inactive and cannot recognize a non-binder — fatal
   for a tool whose job is to reject bad molecules.

The engineering (featurizer, scaffold split, cache, Trainer, deployment) and the
project's unusual honesty are worth keeping. The **value proposition** is what
gets rebuilt. The funnel is chosen because it *forces* the fixes: selectivity is a
genuine unsolved problem (not table-stakes potency), its predictions are checkable
against measured selectivity, and they are useless without uncertainty + AD.

---

## 1. Task: pchembl regression + a validated selectivity gap

> **This decision reversed an earlier one, on data.** The plan first reframed the
> task as binary active/inactive classification to fix the censored-label gap
> (#4). **Gate 0 measured the JAK data and killed that plan** (see
> [VALIDATION.md](VALIDATION.md)): the inactive class barely exists — 75 / 333 /
> 245 inactives (pchembl ≤ 5) against 9.6k / 11k / 6.3k actives for JAK1 / 2 / 3.
> A classifier cannot be trained or calibrated on 75 negatives, and binarizing at
> pchembl 6 *destroys the selectivity signal* (a 9.0 and a 7.0 both become
> "active"). The gate did its job: it invalidated an assumption before we built on
> it.

**Decision.** Each isoform model is a **pchembl regressor** (the v1 approach,
which the data strongly supports — ~10k molecules each, pchembl range 4–11).
Selectivity is a **predicted gap** between isoform regressors, validated against
the *measured* gap on cross-measured molecules (§2).

**Why regression is the data-appropriate choice.** JAK ChEMBL is ~99 % actives
because `fetch_activities` returns only records with a quantified pchembl — and
molecules get measured because they are expected binders. True non-binders are
right-censored (`>` values, no pchembl) or simply absent. So the negative class
needed for classification is not in the data, but the *continuous potency*
regression needs is abundant. Selectivity, in this target family, lives in the
**pchembl gap among co-measured actives**, not in an active/inactive split — which
is exactly what Gate 0's gap counts confirm (593 JAK1-selective at ≥10×, 2073 in
the JAK1–JAK2 pairwise view).

**The censored-label gap (#4) is mitigated, not solved.** Regression still cannot
*recognize a non-binder* from a diverse library. Since the data denies us a real
inactive class, that burden moves to the **applicability domain** (§5): on the
wide library, AD flags "unlike anything I trained on", which is the honest
substitute for "I have never seen a true inactive." A DUD-E-style decoy class for
a genuine binder/non-binder gate is kept **in reserve** as an optional future
addition, not a dependency.

**Update (2026-07-26) — the reserve was activated: the binder gate (Tier 0.5).**
The live wide screen showed AD alone did not carry the censored-label burden. A
tree ensemble reverts to its training mean (~6.3 pchembl) on anything off-domain,
so **ethanol scored a predicted JAK1 pchembl of 6.12** (a 760 nM "inhibitor"),
**83 %** of a diverse target-agnostic library cleared the potency floor, and a
neonicotinoid insecticide ranked third by selectivity gap — because a gap between
three shrunk-to-mean predictions is a model artefact, not chemistry. AD flagged
these as *uncertain* but only *after* the gap had already ranked them, and the
funnel's headline still read off that ranking. So the reserved gate is now built
(`src/models/binder_gate.py`): a binary classifier that runs *before* Tier 1 and
drops molecules that do not look like JAK binders at all. Its negatives are real,
drug-like molecules measured active on other targets with no JAK record,
**physchem-matched** to the JAK actives so the classifier cannot separate the
classes on molecular size or lipophilicity alone (`src/data/negatives.py`). This
does **not** revive the killed classification plan — the regressors, the gap and
every number §2–§6 report are untouched; the gate filters what reaches them. It is
additive, exactly as this section reserved it. Residual limit: a promiscuous
other-kinase inhibitor that would in fact hit JAK but carries no JAK record is a
mislabelled negative; known cross-actives are removed by the JAK exclusion, and the
two kinase targets are a minority of the ten-target basket.

**Rejected alternatives.**
- *Binary classification (the reverted plan).* Killed by Gate 0 — no inactive
  class, and it discards the gap that selectivity is made of.
- *Fetch right-censored `>` inactives separately.* Sparse and biased (which
  compounds got tested as `>` is not random); at best a partial patch, not worth
  the complexity now.

---

## 2. Selectivity as a predicted gap — hybrid estimator

**Decision.** Selectivity is the pchembl **gap** between the target and its worst
off-isoform. Two estimators, used at different funnel tiers:

- **Difference-of-regressors (wide, Tier 1)** — from the per-isoform regressors:
  ```
  S(target) = pchembl_pred(target) − max_off  pchembl_pred(off-isoform)
  ```
- **Direct gap regressor (narrow, Tier 2)** — a single regressor trained on the
  **cross-measured** set to predict the measured gap directly.

`max` over off-isoforms (worst-case) because selectivity is limited by the
*closest* off-target; `S = +1` ≈ 10× selective, `+2` ≈ 100×.

**Why a hybrid, not one or the other.** The two trade off along the exact axis the
funnel cares about:

- The **difference-of-regressors uses all per-isoform data** (every molecule
  measured on *any* isoform trains its regressor) and can score *any* molecule, so
  it is the only estimator that works on the unlabelled wide library. Its weakness:
  it subtracts two independent predictions, so **their errors add**.
- The **direct gap regressor avoids error stacking** (it learns the gap in one
  shot) but can only train on the **cross-measured** set (3624 molecules, 3-way —
  healthy per Gate 0, but far smaller than the per-isoform sets). Using it to
  screen the whole library would extrapolate past its support.

So: difference-of-regressors does the cheap wide screen (Tier 1); the direct gap
regressor **re-ranks the survivors** and serves as an **independent validator** at
Tier 2. Neither is trusted alone; sharp disagreement is surfaced, not averaged.

Both are **validatable** — unlike the v1 composite — against the *measured* gap on
held-out cross-measured molecules (gap #3). Gate 0 confirms the ground truth
exists: hundreds of ≥10×-selective molecules per isoform (2073 in the JAK1–JAK2
pairwise view), the positive set the hero figure and Gate 4 need.

**Potency floor.** Unlike the classification product, a pure gap does *not*
self-suppress a molecule inactive everywhere (a weak-vs-weaker pair can still show
a gap). So the ranking applies a **target-potency floor** (default
`pchembl_pred(target) ≥ 6`) and always displays the pair *(target potency, gap)* —
selectivity is never shown in isolation.

**Rejected.** *Difference-only* — cheap but stacked error unchecked. *Direct-only*
— cleaner but cannot screen the wide library. The hybrid lets a data-rich cheap
screen coexist with a data-lean honest validator.

---

## 3. Metrics: regression + selectivity validation

**Decision.** Evaluate per-isoform regressors with **MAE / RMSE / R² / Spearman**,
reported as mean ± std over **≥5 scaffold-split seeds**. Validate selectivity with
the **gap Spearman** (predicted vs measured gap) and **enrichment of ≥10×-selective
molecules** on the cross-measured held-out split.

**Why.** These are the honest, validatable metrics for a continuous target, and —
critically — the selectivity metric is computed against a *measured* gap, which
the v1 composite never had. Spearman on the gap answers the only question that
matters ("does predicted selectivity rank molecules like measured selectivity
does?"), and enrichment answers the funnel's question ("do the top-ranked survivors
concentrate the truly selective ones?").

**Seeds.** The existing `scaffold_split` is deterministic and takes no seed; a
`seed` argument (shuffling within the greedy scaffold fill) is the one surgical
change needed to report mean ± std instead of a single fragile draw.

---

## 4. Uncertainty: conformal regression

**Decision.** Split/inductive **conformal regression** producing **prediction
intervals** at **90 %** nominal coverage (default) per isoform, coverage
empirically verified on the scaffold-split test set. The selectivity gap's interval
is propagated from the two isoform intervals.

**Why.** Conformal gives a distribution-free, finite-sample coverage guarantee
under exchangeability — the honest way to say "how sure" for a continuous
prediction. **Gate:** empirical coverage in **88–92 %** at 90 % nominal, or the
step is not done.

**Assumption stated loudly.** Conformal coverage holds under exchangeability
between calibration and test data. A scaffold split deliberately breaks that
(test scaffolds are novel), so coverage on genuinely new chemotypes is expected to
be the *stress case* — which is exactly why AD (below) runs alongside it.

**Update (2026-07-27) — the gap gets its own calibration, and it is difficulty-scaled.**
"Propagated from the two isoform intervals" above meant *summed*, which assumes the
two errors are independent and adverse. They are not: measured on the cross-measured
set they correlate at **+0.65**, so they largely cancel in a difference. The summed
interval therefore ran at 99.7 % coverage for a 90 % nominal level and crossed zero
for **every** shortlisted molecule — an uncertainty statement so conservative it
deleted the funnel's only output. `S` is now calibrated by split conformal against
the *measured* gap directly.

That fix alone is not enough, and the reason is the decision worth recording.
A single directly-calibrated width lands marginal coverage at 0.897 — apparently
finished — while covering only **0.460** of the molecules furthest from training and
0.921 of the closest. Marginal coverage averaged the two into a right-looking number.
Since a wide, target-agnostic screen lives almost entirely in the low-similarity
band, the honest interval has to be a *function of the molecule*, so the width is
scaled by a fitted curve σ(nn-similarity). **The general principle: an interval is
validated per-difficulty or not at all** — the same reason AD exists rather than a
single global error bar. Measured alternatives: Mondrian per-bucket quantiles reached
0.738 worst-bucket coverage, the difficulty-scaled form 0.889.

**Rejected alternative.** *Keep summing but shrink by the measured correlation.* It
would fix the width and not the shape, landing exactly on the flat arm above — and it
would bake a JAK-specific correlation into a formula meant to generalise to other
panels, where the correlation is unknown until measured.

---

## 5. Applicability domain: two definitions, propagated

**Decision.** Flag every prediction with **≥2** AD definitions —
**Tanimoto distance to nearest training molecule** and **descriptor-space
leverage** — and propagate to selectivity: a selectivity gap `S` is **uncertain**
if *any* contributing isoform model is out-of-domain.

**Why.** One AD metric is gameable; two orthogonal views (fingerprint-space
neighborhood vs descriptor-space extrapolation) are harder to fool. Propagation is
worst-case because `S` is a difference of two isoform predictions and is only as
trustworthy as its shakier half. AD also carries the non-binder burden that
regression alone cannot (§1). **Gate — the money plot:** out-of-domain
error must be *systematically higher* than in-domain error with a clear margin; if
AD does not separate error, it is decorative and the step fails.

---

## 6. The deep dive (stage A, Tier 3): confirmatory scoring + generation

**Decision.** The expensive tier does two distinct things on the handful of
selected molecules, in this order:

1. **Confirmatory structure-based docking** (AutoDock Vina into published
   JAK1/2/3 structures) — *orthogonal* evidence against the ligand-based ML score.
2. **Conditional generation** of analogues toward higher gap `S` — labelled
   in-silico hypotheses, AD-filtered.

Both are re-scored through the same `src` B modules.

**Why confirmatory scoring is the primary deep-dive, not generation.** The user's
funnel is "narrow, then dig **deep**" — dig deep means *learn more about the few
survivors*, which is a **scoring/analysis** axis. Generation instead *creates new
molecules* — an **expansion** axis, orthogonal to digging deep. They are both
useful but they are not the same thing, and conflating them (the earlier framing)
made "deep dive" mean "make more molecules", which does not deepen knowledge of the
selected case at all. So the deep dive leads with confirmatory analysis; generation
is the second, optional axis.

**Why docking, and its honest limits.** Docking is *structure-based* and therefore
**orthogonal** to the *ligand-based* ML — it can corroborate or contradict the ML's
selectivity call using different information (the actual binding pocket). But
docking scores correlate weakly with measured affinity, so docking is used for
**consensus and pose inspection, never as a second oracle**. A molecule the ML
calls selective *and* that docks preferentially into the target pocket over the
off-isoforms is a stronger hypothesis; disagreement is flagged, not buried. Vina is
CPU-capable but slow, which is why it lives in the expensive Tier-3 stage on a
handful of molecules, not in the wide screen.

**Why generation stays hypothesis-only.** De-novo generation of *validated*
selective molecules on a zero-cost / Colab budget is not achievable; pretending
otherwise recreates gap #1 in fancier form. The defensible deliverable is a
**distribution shift** — does the generated population's gap `S` move up while
staying in-domain? That is checkable; "we found a drug" is not.

---

## 7. Loop data contract: versioned JSON, pinned models

**Decision.** A single versioned **JSON** object flows B → SELECT → A → re-score,
pinning `model_ids`, `conformal_alpha`, and `code_version`. Stage A asserts it is
scoring with the identical models before re-scoring. (Schema in the roadmap.)

**Why.** JSON is human-diffable, git-friendly, and loads in Colab without pyarrow.
Pinning the exact models is what makes "re-score through the *same* models" a
verifiable fact rather than a hope — stage A cannot silently diverge from stage B.
The before/after report is then a diff of two objects of identical shape.

---

## 8. Gate 0 and the pairwise fallback

**Decision.** Before building anything selectivity-specific, pull JAK1/2/3 and
measure the **3-way cross-measured count** (molecules measured on all three).
Below a threshold, the flagship narrows to **pairwise selectivity** (target over
the single off-isoform with the most co-measured molecules, e.g. JAK1 over JAK2).

**Why.** The gap `S` can be *computed* from predictions for any molecule, but it
can only be *validated* on molecules with a measured gap across the relevant
isoforms. If that co-measured set is too thin, the hero validation (§3) is not
credible, and no amount of modeling fixes it.

**Result (measured, see [VALIDATION.md](VALIDATION.md)).** Gate 0 ran: 3-way
cross-measured = **3624**, with ample gap-based positives (593 JAK1-selective at
≥10×; 2073 in the JAK1–JAK2 pairwise view). Above threshold → **3-isoform
selectivity proceeds**, pairwise kept in reserve for a ≥100× story. The gate also
overturned the classification plan (§1) — its real payoff.

---

## 9. CPU-only / zero-cost split

**Decision.** Stage B (Tiers 0–2: regressors, conformal, AD, dashboard) runs on
CPU within the free-host budget (~1 vCPU / ~1 GB). GPU is confined to the offline
Colab notebook (Tier 3: docking + generation) and never touches the deployed app.

**Why.** The constraint is the project's premise. Regression, conformal, and AD
are all cheap CPU operations on ECFP4 features; only docking and generation want a
GPU, and they are inherently offline (a human selects a case first). Keeping the
shared scoring `src` modules CPU-only is also what lets the *same* code run in both
the app and the notebook.

---

## 10. The funnel as explicit cost tiers

**Decision.** Order the pipeline as tiers of increasing per-molecule cost, each
rejecting most of its input, so expensive operations only ever touch a handful of
survivors:

| Tier | Cost / molecule | Operation | Rough cut |
|------|-----------------|-----------|-----------|
| 0 | near-free | Ro5 + PAINS rules | 10^5 → 10^5- |
| 1 | ms | regressors → gap `S` | 10^5 → 10^3 |
| 2 | pricier | conformal + AD (+ direct re-rank) | 10^3 → 10^2 |
| SELECT | human | judgment | 10^2 → few |
| 3 | expensive | docking + generation | few |

**Why.** This *is* the "cheap wide screen → expensive deep dive" goal, made
mechanical. The decisive rule: **the expensive per-molecule operations run only
after the cheap regressor has pruned the library.** Applicability domain in
particular is O(N_train) per query (Tanimoto to the training set) — cheap on 10^2
survivors, prohibitive on a 10^5 library. Deferring AD and conformal to Tier 2 (and
docking to Tier 3) is what keeps the funnel economically real rather than a flat
"score everything expensively" pipeline wearing a funnel diagram.

**Scalability note.** If Tier-1 survivor sets get large, AD nearest-neighbour uses
approximate search (LSH / FAISS on packed fingerprints) or a fixed diverse training
reference, keeping Tier 2 bounded.

---

## 11. The wide screening library (and the AD tension)

**Decision.** The screen's input is a large, diverse, **target-agnostic** library
(default ~10^5 drug-like molecules from ZINC20 lead-like or a PubChem random
sample, source pluggable), **separate** from the target's own ChEMBL actives.

**Why.** v1's "novel candidates" came from PubChem *similarity* expansion of known
actives — near-duplicates inside the training neighborhood (gap #1). That is not a
wide screen; it is retrieval. A genuine funnel needs a broad haystack the cheap
tiers search, unrelated to what the model already knows.

**The tension, stated openly.** A diverse library means **most of it is
out-of-domain** for models trained on ChEMBL JAK chemistry. Naively, that looks
fatal — the screen would return mostly "uncertain". It is not fatal; it is the
*reason the AD tier exists*. The honest reading:

- The wide screen **applies** the model broadly (cheap, Tier 1) to find candidate
  selective molecules.
- The AD tier (Tier 2) then **restricts trust** to the in-domain subset.
- The funnel's output is therefore "**selective *and* in-domain**" molecules — a
  defensible middle ground between "only re-rank known actives" (too narrow, v1)
  and "trust predictions on wild extrapolations" (dishonest).

So AD-vs-wide is not a bug to hide but the exact mechanism that makes a broad cheap
screen honest. The size is demo-scale on the zero-cost budget; the design scales to
larger libraries bounded only by Tier-1 throughput.

---

## 12. Campaign, panel and registry: making the funnel a workflow

**Decision.** The funnel is parameterised by a **`PanelSpec`** (target +
off-targets + ChEMBL ids + asset namespace), wrapped in a **`Campaign`** (panel +
library + models + a validation tier), whose history is persisted by a **run
registry**. See [VALIDATION.md STEP 15](VALIDATION.md).

**Why a panel and not a target.** `S = pred(target) − max_off pred(off)` does not
exist without off-targets. "Generalise to any target" would have meant either
inventing an off-target set or dropping the gap, and dropping the gap is v1's
potency-only ranking, which this project exists to have replaced. An arbitrary
single-target screen is a legitimate thing to want — it is Mode 1's job, not the
funnel's — so `PanelSpec` refuses construction without off-targets rather than
quietly returning zero.

**Why the campaign is separate from the loop contract.** The contract was already
a partial campaign: it pins model ids, the conformal level and the code version.
But it is a *snapshot of one case*, carrying molecules, and it crosses machines by
hand. A campaign spans rounds and outlives every export. Merging them would have
put a molecule list inside a campaign definition and invalidated every contract
already in the wild; instead the contract gains `campaign_id` at schema 1.1 and the
major-version compatibility rule keeps 1.0 contracts valid.

**Why per-panel namespacing rather than per-panel prefixes inside shared files.**
Every artifact — datasets, regressors, AD references, conformal table, gap
distribution, binder gate — is a function of one panel's training data. Sharing a
file and keying by prefix invites exactly the class of bug STEP 12 and STEP 13 were:
something silently reading the wrong panel's artifact and reporting recall as
prediction. Separate directories make that failure impossible rather than unlikely.
The wide library is deliberately outside the namespace: it is target-agnostic and
shared, which is the property that makes it a fair haystack.

**Why validation tiers, and why the tier is derived.** This is the decision with the
most at stake. v1 was replaced for ranking molecules by an unvalidated composite
score; a UI where anyone can spin up a panel re-creates that failure with better
typography, because a bootstrap campaign renders the same tables as the validated
one. So the tier is computed from measured facts — is this panel written up in
VALIDATION.md, and does it have enough cross-measured data to calibrate a gap
interval — and never set by whoever created the campaign. Below the calibration
floor the campaign is refused a selectivity claim outright rather than shown with a
caveat: a gap with no honest interval is the pre-STEP-14 mistake, a number that
reads as a finding and is not one.

**Rejected alternatives.**
- *SQLite for the registry.* The needed operations are "append a round" and "read
  them in order". JSONL does both with no dependency, stays greppable and diffable,
  and degrades to one lost round on a torn write. Schema migrations for a table this
  young would be cost with no benefit. Revisit if cross-round queries get real.
- *Let data volume promote a panel to `validated`.* Tempting and wrong: volume is
  not evidence about whether the gap ranking works. Only re-running the gates is,
  and that is a hand-maintained list for exactly that reason.
- *Keep Mode 1 as the v1 composite-score screen.* It was the only entry point for
  non-JAK chemistry, which is worth keeping — but through the validated cascade,
  not around it. (The v1 pipeline was later removed; git history keeps it.)

---

## 13. The evidence store: keep measurements, derive datasets

**Decision.** Activities are stored **one row per measurement** in an embedded
DuckDB store (`src/data/db.py`), with the per-molecule median that training consumes
demoted to a *view*. Every write records the ChEMBL release it came from. See
[DATABASE_DESIGN.md](DATABASE_DESIGN.md) and VALIDATION.md STEP 16.

**Why, concretely.** Two measured limitations both trace to the same habit of storing
answers instead of evidence:

- The **ATP-competition confound** — the sharpest caveat on the headline selectivity
  number — could only be *bounded*, never fixed, because `standard_type` was the
  finest instrument available. `assay_chembl_id` was never even requested, so "same
  compound, same protocol, different isoform" was not an expressible comparison.
- A **campaign was not reproducible**. It pinned `code_version` and `model_ids` but
  not its data, and the ChEMBL release appeared nowhere in the repo. The same code
  against two releases trains on different molecules, and nothing noticed.

The second is the same class of defect as STEP 12's `model_id`: something the system
depends on that it does not track. Model identity was fixed then; data identity is
fixed here.

**Why a view rather than a rebuilt table.** `_collapse` becomes SQL, so the
assay-stratified training sets that STEP 4's audit had to hand-build are the same
query with one more predicate, and the molecule x target matrix a multi-task model
needs is one pivot instead of 37 parquet files with no common index. The cost of
asking a new question drops from "write a script" to "write a WHERE clause", which is
the difference between an audit happening and not happening.

**Why the legacy fetch path was left untouched.** `only` is part of the cache key, so
widening the existing field tuple would have invalidated every cached pull and
rebuilt the committed datasets from a *different* ChEMBL release — silently changing
the training data behind the validated JAK screen. The evidence path therefore has
its own field set and its own cache entries. Two code paths is the price of not
perturbing a validated result, and it is worth paying.

**Why right-censored rows are stored.** Section 1 rejected fetching `>` values as
"sparse and biased... at best a partial patch, not worth the complexity now." That
judgement was correct *when every pull had to be justified by a model that would
consume it immediately*. With an evidence table the cost is one column and no
decision, and the censored-label gap — the reason the binder gate exists at all —
becomes re-examinable with data rather than permanently argued from first principles.
**Storing is not modelling**; the views exclude them and nothing downstream changes
until someone writes a query.

**Why DuckDB, and why it barely matters.** It reads the existing parquet in place, so
migration starts as a query rather than a copy, and the molecule x target pivot is its
native workload. SQLite would work unchanged at this scale; the schema and the
ingestion discipline are the deliverable and the engine sits behind one module. It is
a **dev dependency only** — the deployed app never imports it, because `assets/*.parquet`
remains the deploy surface and the 512 MB ceiling is load-bearing.

**Rejected alternatives.**
- *Put the run registry in the database too.* Different problem: small, append-only,
  written once per round, read in order, and better as greppable JSONL. STEP 15's
  choice stands.
- *Rebuild the committed datasets from the store immediately.* This is the trap the
  design exists to avoid. The store runs a newer ChEMBL release than the committed
  assets and standardises where they did not, so swapping the source would move every
  training set, change every `model_id`, and invalidate every exported contract — while
  the tests still passed. The store is built alongside and the difference is measured
  first; a retrain is its own announced, contract-invalidating step.

