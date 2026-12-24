# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

## 5. Leakage (project-specific)

**A number is evidence only if the population it was measured on could not have been
seen. Prove that before quoting it, not after.**

This repository's whole claim is that its numbers survive being checked. Every
headline it has lost, it lost to leakage of some kind — so for any model training,
evaluation, audit or new target, the rules below are not optional care, they are the
deliverable.

Before an experiment runs, state three things: **which population it is scored on,
how that population was sealed, and which committed check proves the model never saw
it.** If any of the three has no answer, the experiment is not ready.

- **Seal first, model second.** The evaluation population is written to a file and
  committed *before* the model scored on it exists (`scripts/seal_measured_negatives.py`,
  `scripts/seal_eval_split.py`). Sealed files are scoring-only. `.claude/hooks/asset_freeze.py`
  refuses writes to them from the editor **and** from the shell, and both seal scripts
  refuse to overwrite an existing seal — but a new script that writes under `assets/`
  slips past all of that, so it has to carry its own refusal.
- **Identity is InChIKey, never SMILES or a ChEMBL id.** ChEMBL gives a salt and its
  parent different ids, and the panel catalogue already drifted by 3 and 5 molecules
  that way. Overlap and dedup joins go through InChIKey, which also keeps the stereo
  layer the fingerprint discards.
- **Every new target or panel gets its leakage report before any number is quoted**
  (`panels.library_molecule_overlap`, `scripts/suitability_screen.py`). A panel whose
  members sit among the library's 20 source targets turns the gate's verdict into
  recall rather than prediction. The library is not neutral — it was built JAK-shaped.
- **Pre-register the split, the cutoff and the panel.** Trying several and reporting
  the best is the garden of forking paths, and it is how v1's composite score died —
  the only difference now would be choosing off-targets instead of weights. Commit the
  choice before screening.
- **Run a baseline that is allowed to memorise.** `scripts/nn_baseline_audit.py` is a
  1-NN lookup over the same fingerprints; if it matches the model, either the split
  leaked or the model is a lookup. 0.779 against 0.782 is why this is a standing rule.
- **Labels leak too.** Pooling assay types carried the gap's Spearman from 0.330 to
  0.797 without any molecule crossing the split. Ask what the label encodes, not only
  which molecules it sits on.
- **Report conditional coverage, never marginal alone.** A 90 % interval that holds
  marginally held 46 % in the similarity band where the wide screen actually operates.
- **When a check cannot be run, say so and stop.** Do not substitute a plausible
  number, a figure from a sibling target, or a measurement from an earlier fetch that
  no committed script reproduces.

**If leakage looks possible, stop there.** Do not finish the run first, do not
note it afterwards, and do not reason your way to it probably being fine. Say what
could have leaked and how, say which number it would make meaningless, ask whether to
go on, and offer the alternative that would not have the problem. A leaked experiment
is worse than no experiment: a missing number is an absence, a leaked one is a claim
that has to be retracted after it has been believed. The user has asked to be stopped
and asked — the cost of a false alarm is one question, the cost of staying quiet is a
headline.

The test: for every number this repo publishes, a reader can name the population, the
seal, and the script — without asking.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
