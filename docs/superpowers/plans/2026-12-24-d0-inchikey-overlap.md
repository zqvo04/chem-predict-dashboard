# D0 — InChIKey Overlap Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, at InChIKey level, how much of an external affinity dataset already sits inside this repo's committed training sets, sealed evaluation populations and wide library — so D1 and D2 can be scoped or refused on a number instead of a hunch.

**Architecture:** One identity function (`inchikey_of`) shared by the store and the new code; one pure overlap engine over the committed parquet; one network-only fetcher for the external ligand lists, cached under gitignored `data/external/`; one audit script that prints the table and writes a machine-readable report under `assets/overlap/` with its own overwrite refusal. Nothing retrains, nothing rebuilds an asset, nothing writes a frozen or sealed file.

**Tech Stack:** Python 3.13, pandas 3.0.5, rdkit 2026.3.4, duckdb 1.5.5 (dev-only, optional), pytest 9.1.1, ruff 0.16.9. No new runtime dependency.

**Spec:** [docs/superpowers/specs/2026-12-24-expansion-plan.md](../specs/2026-12-24-expansion-plan.md) §10d·§10e·§15 (step D0). Roadmap context: [docs/ROADMAP.md](../../ROADMAP.md) §4 근거 ①, §8 (G0/G6), §3 (D11/D12).

## Global Constraints

- **Identity is InChIKey, never SMILES and never a ChEMBL id.** The catalogue already drifted by 3 and 5 molecules on the salt/parent id split (STATE §13a). Every join in this plan goes through `inchikey_of`.
- **No asset is rebuilt or retrained.** `git diff --stat -- assets/jak assets/models assets/library assets/evidence` must be empty at every commit. Do not run `src.data.panel_data`, `src.models.isoform_regressor`, `src.data.negatives` or `src.models.binder_gate`.
- **G6 — the sealed populations are read-only.** `assets/jak/sealed_negatives.parquet`, `assets/jak/eval_split.parquet` and `assets/jak/measured_negatives.parquet` are scored against, never written, never filtered into training.
- **A new script that writes under `assets/` carries its own refusal.** `.claude/hooks/asset_freeze.py` cannot see a write made from inside a Python script (its own docstring says so), so the refusal lives in the script.
- **Report the population, the seal and the script for every number.** A number with no named population does not go in the report.
- **Network is used in exactly one module** (`src/data/external.py`) and only for the two ligand files named in Task 3. Every other module and every test is offline.
- **ChEMBL release for the committed side is `ChEMBL_37`, fetched 2026-07-28** (`source.release` in the evidence store, STATE §15c). The external side gets its own release/version field; the two are not the same provenance and the report does not merge them.
- Lint with `ruff check .` before each commit; `.ruff.toml` selects `F`, `E4`, `E9` only. Scripts under `scripts/` use the existing `sys.path` prelude with `# noqa: E402`.

## Review Focus

1. **Unparseable SMILES and InChI failures must be counted, not dropped.** RDKit returns `None` for some external SMILES and `MolToInchiKey` raises on exotica (`ingest._molecule_rows` already catches it). A report that silently drops them understates the external set and overstates the non-overlap. Pinned in Task 2, `test_rejects_are_counted_not_dropped`.
2. **Stereoisomers share the InChIKey skeleton block but not the full key.** ECFP4 cannot tell enantiomers apart (STATE §3d), so the leakage-relevant overlap is the 14-character skeleton, while deduplication wants the full key. Reporting one alone is the §3d blindness again, one layer up. Pinned in Task 2, `test_skeleton_overlap_catches_enantiomer_full_key_misses`.
3. **The external set contains its own duplicates.** KIBA is keyed by ChEMBL id, and a salt and its parent carry different ids with one InChIKey. Collapsing the external side before the join is what makes "n_external" mean molecules rather than rows. Pinned in Task 3, `test_external_rows_collapse_to_unique_inchikeys`.
4. **A failed or empty download must refuse, never report zero overlap.** Zero overlap is the most consequential finding this script can emit; it must be impossible to produce it by not having the data. Pinned in Task 3, `test_empty_payload_raises_rather_than_returning_empty`.
5. **The committed `assets/jak/*.parquet` SMILES are ~0.5 % un-standardised** (`panel_data._canonical` docstring). Keys derived from the raw `smi` column and keys derived from `standardize(smi)` therefore disagree on some rows, and the overlap differs accordingly. The report carries both columns; which one is larger is a finding, not a detail. Pinned in Task 2, `test_population_keys_reported_raw_and_standardised`.

---

### Task 1: One definition of molecular identity

**Files:**
- Modify: `src/standardize.py`
- Modify: `src/data/ingest.py`
- Test: `tests/test_standardize.py`

**Interfaces:**
- Consumes: `standardize_mol(mol, tautomer=False) -> Chem.Mol | None` (already in `src/standardize.py`).
- Produces: `inchikey_of(smiles: str) -> str | None` in `src/standardize.py` — the standardised parent's InChIKey, or `None` when the SMILES does not parse, the parent is empty, or InChI generation fails. Every later task joins on this.

- [ ] **Step 1: Write the failing tests**

```python
def test_inchikey_of_matches_salt_and_parent():
    # ruxolitinib free base vs its phosphate salt -> one identity
    base = "CCC(CC#N)N1C=C(C=N1)c1ncnc2[nH]ccc12"
    salt = base + ".OP(=O)(O)O"
    assert inchikey_of(base) == inchikey_of(salt)

def test_inchikey_of_separates_enantiomers():
    assert inchikey_of("C[C@H](N)C(=O)O") != inchikey_of("C[C@@H](N)C(=O)O")

def test_inchikey_of_returns_none_on_garbage():
    assert inchikey_of("nonsense") is None
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_standardize.py -k inchikey_of -q`
Expected: FAIL with `ImportError`/`NameError` on `inchikey_of`.

- [ ] **Step 3: Implement `inchikey_of(smiles: str) -> str | None` in `src/standardize.py`**

`MolFromSmiles` → `standardize_mol` → reject an empty parent → `Chem.MolToInchiKey` inside `try/except Exception`, returning `None` on any failure. Docstring: this is the repo's one definition of identity, it is what a second source can be joined on, and it keeps the stereo layer the fingerprint discards (STATE §3d).

- [ ] **Step 4: Route `ingest._molecule_rows` through it and prove the store is unchanged**

Replace the inline `standardize_mol` + `MolToInchiKey` block in `src/data/ingest.py:52-70` with a call to `inchikey_of`, keeping `parent_smiles` from `standardize_mol` as it is. Add to `tests/test_db.py`:

```python
def test_ingest_identity_matches_inchikey_of():
    rows = ingest._molecule_rows(pd.Series(["CCO", "CC(=O)O.[Na+]", "nonsense"]))
    assert list(rows["inchikey"]) == [k for k in
        (inchikey_of("CCO"), inchikey_of("CC(=O)O.[Na+]")) if k]
```

- [ ] **Step 5: Run the suites that touch identity**

Run: `python -m pytest tests/test_standardize.py tests/test_db.py tests/test_panel_data.py -q`
Expected: PASS, no new failures against the baseline (`tests/test_app_smoke.py::test_campaign_mode_opens_a_panel_then_screens_it` fails before this plan starts; STATE §15f).

- [ ] **Step 6: Commit**

```bash
git add src/standardize.py src/data/ingest.py tests/test_standardize.py tests/test_db.py
git commit -m "Give molecular identity one definition"
```

---

### Task 2: The overlap engine over the committed populations

**Files:**
- Create: `src/data/overlap.py`
- Test: `tests/test_overlap.py`

**Interfaces:**
- Consumes: `inchikey_of` (Task 1), `PanelSpec` / `get_panel` (`src/panels.py`). **Not** `src.data.db`: `POPULATIONS` holds exactly the eight committed-parquet populations named in Step 3 and no store entry, so Task 4's equality assertion on the report's population set cannot depend on whether duckdb and the store are present. The store appears in this plan only in Task 4's id join, where it is already optional.
- Produces:
  - `POPULATIONS: dict[str, str]` — report name → one-line description of what it is and what seals it.
  - `KeySet` — dataclass, fields in this order: `name: str`, `n_rows: int`, `raw: set[str]`, `standardised: set[str]`, `n_unparsed: int`.
  - `_keys_from_smiles(smiles: Iterable[str]) -> KeySet` — both key sets in one pass; the tests call it directly.
  - `population_keys(name: str, panel: PanelSpec) -> KeySet`.
  - `overlap(external: set[str], population: KeySet) -> dict` with keys `population`, `n_population`, `n_external`, `n_overlap_full`, `n_overlap_skeleton`, `frac_external_seen`, `n_unparsed`.
  - `skeleton(key: str) -> str` — the first 14 characters of an InChIKey.

- [ ] **Step 1: Write the failing tests**

```python
def test_skeleton_overlap_catches_enantiomer_full_key_misses():
    r, s = inchikey_of("C[C@H](N)C(=O)O"), inchikey_of("C[C@@H](N)C(=O)O")
    pop = overlap_mod.KeySet("t", 1, {r}, {r}, 0)
    out = overlap_mod.overlap({s}, pop)
    assert out["n_overlap_full"] == 0
    assert out["n_overlap_skeleton"] == 1

def test_rejects_are_counted_not_dropped(tmp_path):
    pop = overlap_mod._keys_from_smiles(["CCO", "nonsense"])
    assert pop.n_unparsed == 1
    assert len(pop.standardised) == 1

def test_population_keys_reported_raw_and_standardised():
    pop = overlap_mod._keys_from_smiles(["CC(=O)O.[Na+]"])
    assert pop.raw != pop.standardised          # salt vs parent
    assert len(pop.standardised) == 1

def test_every_population_name_has_a_description():
    assert set(overlap_mod.POPULATIONS) >= {
        "train_JAK1", "train_JAK2", "train_JAK3", "cross_measured",
        "eval_split_eval", "sealed_negatives", "measured_negatives_eval", "library"}

def test_population_keys_reads_the_committed_sealed_negatives():
    ks = overlap_mod.population_keys("sealed_negatives", get_panel("jak"))
    assert ks.n_rows == 744 and len(ks.standardised) > 0
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_overlap.py -q`
Expected: FAIL, module `src.data.overlap` does not exist.

- [ ] **Step 3: Implement `src/data/overlap.py`**

`_keys_from_smiles(smiles: Iterable[str]) -> KeySet` builds both key sets in one pass: `raw` from `Chem.MolToInchiKey(Chem.MolFromSmiles(s))` on the stored string, `standardised` from `inchikey_of(s)`, incrementing `n_unparsed` whenever the standardised key is `None`. `population_keys` dispatches on `POPULATIONS` and reads, per name: `panel.data_bundled / f"{iso}.parquet"` (`smi`) for the three `train_*`; `cross_measured.parquet` (`smi`); `eval_split.parquet` filtered to `fold == "eval"`; `sealed_negatives.parquet` (use its committed `inchikey` column for `raw` and `standardised` alike, since it is already keyed); `measured_negatives.parquet` filtered to `fold == "eval"` (same, `inchikey` column); `panel.root / "assets/library/library.parquet"` (`smi`). `overlap` intersects the external set against `population.standardised` for `n_overlap_full` and against the skeletons of both for `n_overlap_skeleton`; `frac_external_seen` is `n_overlap_full / n_external`, or `0.0` when `n_external` is 0.

Module docstring states what the module may not do: it reads committed parquet and never writes one, and the sealed populations appear here because scoring against them is what they are for (G6).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_overlap.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/overlap.py tests/test_overlap.py
git commit -m "Count a molecule set against the committed populations by InChIKey"
```

---

### Task 3: Fetch the external ligand lists

**Files:**
- Create: `src/data/external.py`
- Modify: `.gitignore`
- Test: `tests/test_external.py`

**Interfaces:**
- Consumes: `inchikey_of` (Task 1).
- Produces:
  - `SOURCES: dict[str, dict]` — dataset name → `{"url": str, "id_kind": "pubchem_cid" | "chembl_id", "note": str}`.
  - `fetch_ligands(name: str, root: Path | None = None) -> dict[str, str]` — raw `{dataset id: SMILES}`, cached at `data/external/<name>/ligands.json`, network only on a cache miss.
  - `ligand_frame(name: str, root: Path | None = None) -> pd.DataFrame` — columns `dataset_id`, `smi`, `inchikey`; rows whose `inchikey` is `None` are dropped **after** being counted into the frame's `attrs["n_unparsed"]`, and the frame is collapsed to one row per `inchikey` with `attrs["n_rows_before_collapse"]` recorded.

Every assertion written into this plan's test steps was executed against this checkout before the plan was saved (salt/parent collapse, enantiomer split, `None` on garbage, raw-vs-standardised disagreement). They pass as written.

**Verified sources** (reachability and byte counts checked 2026-12-24 from this environment; a plain-text JSON dict of `{id: canonical SMILES}` in both cases, **no pickle is downloaded**):

| name | url | ligands | id kind |
|---|---|---:|---|
| `davis` | `https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/ligands_can.txt` | 68 | PubChem CID |
| `kiba` | `https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/kiba/ligands_can.txt` | 2,111 | ChEMBL id |

Davis is the complete-matrix dataset §10c wants; KIBA is the one keyed by ChEMBL id, which is what makes Task 4's id-vs-InChIKey comparison possible. The affinity matrices (`Y`) are **out of scope for D0** and are deliberately not downloaded: they are Python pickles, and D0 is a molecule-identity question.

- [ ] **Step 1: Write the failing tests**

```python
def test_external_rows_collapse_to_unique_inchikeys(tmp_path, monkeypatch):
    payload = {"CHEMBL1": "CC(=O)O", "CHEMBL2": "CC(=O)O.[Na+]", "CHEMBL3": "nonsense"}
    monkeypatch.setattr(external, "_download", lambda url: payload)
    frame = external.ligand_frame("kiba", root=tmp_path)
    assert len(frame) == 1                                  # salt and parent are one molecule
    assert frame.attrs["n_rows_before_collapse"] == 2
    assert frame.attrs["n_unparsed"] == 1

def test_empty_payload_raises_rather_than_returning_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "_download", lambda url: {})
    with pytest.raises(RuntimeError, match="empty"):
        external.fetch_ligands("davis", root=tmp_path)

def test_cache_hit_does_not_download(tmp_path, monkeypatch):
    path = tmp_path / "data" / "external" / "davis" / "ligands.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"1": "CCO"}')
    monkeypatch.setattr(external, "_download", lambda url: pytest.fail("downloaded"))
    assert external.fetch_ligands("davis", root=tmp_path) == {"1": "CCO"}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_external.py -q`
Expected: FAIL, module `src.data.external` does not exist.

- [ ] **Step 3: Implement `src/data/external.py`**

`_download(url: str) -> dict` uses `requests.get(url, timeout=60)`, `raise_for_status()`, `json.loads(response.text)`; it is the only function in the repo that touches these hosts, and it is the seam the tests replace. `fetch_ligands` returns the cached JSON when present, otherwise downloads, raises `RuntimeError` naming the dataset when the payload is empty or not a non-empty dict, then writes the cache. `ligand_frame` maps `inchikey_of` over the values, records `n_rows_before_collapse` and `n_unparsed` in `attrs`, and `drop_duplicates("inchikey")`.

Docstring records what the downloaded file is (plain JSON, `{id: SMILES}`), that the affinity matrix is deliberately not fetched because it is a pickle, and that the provenance of this side is the DeepDTA repository rather than ChEMBL_37.

- [ ] **Step 4: Add the cache directory to `.gitignore`**

Append `data/external/` under the existing runtime-cache block, with the same one-line comment style as its neighbours.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `python -m pytest tests/test_external.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/external.py tests/test_external.py .gitignore
git commit -m "Fetch the Davis and KIBA ligand lists, cached and collapsible"
```

---

### Task 4: The report script

**Files:**
- Create: `scripts/external_overlap_audit.py`
- Test: `tests/test_external_overlap_audit.py`

**Interfaces:**
- Consumes: `overlap.POPULATIONS`, `overlap.population_keys`, `overlap.overlap` (Task 2); `external.ligand_frame`, `external.SOURCES` (Task 3); `get_panel` (`src/panels.py`).
- Produces: `scripts/external_overlap_audit.py` with `build_report(name: str, panel: PanelSpec) -> dict` and `write_report(report: dict, path: Path) -> None`. `build_report` is importable and pure given a cached download; `write_report` refuses to overwrite.

Report shape (`assets/overlap/<name>.json`):

```json
{"dataset": "kiba", "source_url": "...", "id_kind": "chembl_id",
 "committed_release": "ChEMBL_37", "committed_release_retrieved": "2026-07-28",
 "code_version": "<git rev-parse --short HEAD>", "measured_utc": "...",
 "n_rows_before_collapse": 0, "n_unparsed": 0, "n_external": 0,
 "id_join": {"n_matched_by_dataset_id": 0, "n_matched_by_inchikey": 0},
 "populations": [{"population": "train_JAK1", "...": 0}]}
```

- [ ] **Step 1: Write the failing tests**

```python
def test_write_report_refuses_to_overwrite(tmp_path):
    path = tmp_path / "kiba.json"
    audit.write_report({"dataset": "kiba"}, path)
    with pytest.raises(SystemExit, match="already exists"):
        audit.write_report({"dataset": "kiba"}, path)

def test_report_carries_the_committed_release_and_both_id_joins(monkeypatch):
    monkeypatch.setattr(audit.external, "ligand_frame", _stub_frame)
    report = audit.build_report("kiba", get_panel("jak"))
    assert report["committed_release"] == "ChEMBL_37"
    assert set(report["id_join"]) == {"n_matched_by_dataset_id", "n_matched_by_inchikey"}
    assert {row["population"] for row in report["populations"]} == set(overlap_mod.POPULATIONS)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_external_overlap_audit.py -q`
Expected: FAIL, the script does not exist.

- [ ] **Step 3: Implement `scripts/external_overlap_audit.py`**

CLI: `python scripts/external_overlap_audit.py <davis|kiba> [panel]`. `build_report` calls `ligand_frame`, then `overlap` once per name in `POPULATIONS`, then the id join: `n_matched_by_dataset_id` counts how many `dataset_id` values appear in the evidence store's `molecule.mol_chembl_id` (0 by construction for `davis`, whose ids are PubChem CIDs — the script states that rather than omitting the row), and `n_matched_by_inchikey` counts the same molecules joined on `inchikey`. The two numbers side by side are the point of the report: they are what the salt/parent id drift (STATE §13a) looks like on a real external set. When the store is absent the two id-join values are `None` and the printed table says "store absent — not checked", never 0.

`write_report` creates `assets/overlap/` and raises `SystemExit(f"{path} already exists — ...")` when the file is there. This refusal is the script's own because `.claude/hooks/asset_freeze.py` cannot see a write made from inside a script.

The printed table mirrors the other audits in `scripts/`: one row per population with `n_population`, `n_overlap_full`, `n_overlap_skeleton`, `frac_external_seen`, and a closing "How to read this" paragraph saying that the skeleton column is the leakage-relevant one because the fingerprint cannot tell enantiomers apart, and that overlap with a **sealed** population is the number that decides whether D1 may use this dataset at all.

- [ ] **Step 4: Run the tests, then the real thing on both datasets**

Run: `python -m pytest tests/test_external_overlap_audit.py -q` → PASS
Run: `python scripts/external_overlap_audit.py davis` and `... kiba` → two tables printed, `assets/overlap/davis.json` and `assets/overlap/kiba.json` written.
Run: `git diff --stat -- assets/jak assets/models assets/library assets/evidence` → empty.

- [ ] **Step 5: Commit**

```bash
git add scripts/external_overlap_audit.py tests/test_external_overlap_audit.py
git commit -m "Report how much of Davis and KIBA this repo has already seen"
```

`assets/overlap/*.json` is **generated but not committed here.** The committed
report lands once, in Task 5, with the target-coverage block in it: a report
committed now and replaced next task would put a knowingly incomplete
measurement in git history, and in this repo a committed number is a claim.

---

### Task 5: Does the external protein side even contain our targets?

**Files:**
- Modify: `src/data/external.py`
- Modify: `scripts/external_overlap_audit.py`
- Test: `tests/test_external.py`

**Interfaces:**
- Produces: `fetch_proteins(name: str, root: Path | None = None) -> dict[str, str]` (same cache-then-download shape as `fetch_ligands`, from `.../data/<name>/proteins.txt`, verified reachable 2026-12-24: davis 355,211 bytes, kiba 170,137 bytes) and `target_coverage(name: str, panel_ids: dict[str, str]) -> dict[str, bool]`.

D1 is "inject the complete matrix as measured negatives". That is impossible for any target the external dataset does not contain, and the count is two file reads. ROADMAP §4 근거 ①: count before designing.

- [ ] **Step 1: Write the failing test**

```python
def test_target_coverage_reports_every_panel_member(monkeypatch):
    monkeypatch.setattr(external, "_download", lambda url: {"JAK1": "SEQ", "ABL1": "SEQ"})
    out = external.target_coverage("davis", {"JAK1": "CHEMBL2835", "JAK2": "CHEMBL2971"})
    assert out == {"JAK1": True, "JAK2": False}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_external.py -k target_coverage -q`
Expected: FAIL, `target_coverage` not defined.

- [ ] **Step 3: Implement `fetch_proteins` and `target_coverage`**

`target_coverage` matches a panel member name case-insensitively against the protein-list keys and returns one boolean per member. Davis keys are gene symbols, KIBA keys are UniProt accessions, so a miss on KIBA is a miss of the *matching scheme*, not proof of absence — the docstring and the printed line say exactly that, and the report field is `target_coverage_note`.

- [ ] **Step 4: Print it in the audit and re-run both datasets**

Add a `targets` block to the report and a line to the printed table. Delete the two JSON files Task 4 generated — they are untracked scratch, and the overwrite refusal is deliberate — then re-run both. The regeneration happens in Step 5, between its two commits, not here.
Expected: both tables carry a target-coverage line for JAK1/JAK2/JAK3 and the four PI3K members.

- [ ] **Step 5: Commit**

**Two commits, in this order.** The code first, then the artifact it produced:

```bash
git add src/data/external.py scripts/external_overlap_audit.py tests/test_external.py
git commit -m "Count which of our targets the external panels actually contain"
```

Only now delete the untracked JSON and re-run both datasets, so that the
`code_version` the report records is the commit that holds the script which
wrote it:

```bash
rm assets/overlap/davis.json assets/overlap/kiba.json
python scripts/external_overlap_audit.py davis && python scripts/external_overlap_audit.py kiba
git add assets/overlap/
git commit -m "Commit the Davis and KIBA overlap reports"
```

Regenerating from a dirty tree is what makes a report claim a `code_version`
that could not have produced it. Task 4's untracked reports did exactly that
and were caught; a committed one would be the provenance failure this repo
exists to prevent.

---

### Task 6: Write the finding down

**Files:**
- Modify: `docs/STATE.md`
- Modify: `docs/ROADMAP.md`

No script writes `STATE.md`; a person writes it from the printed tables. This task is the one that makes D0 a *report* rather than a script.

- [ ] **Step 1: Run the full suite and record the count**

Run: `python -m pytest tests/ -q`
Expected: the Task-1 baseline plus the new tests, with `test_campaign_mode_opens_a_panel_then_screens_it` still the only failure (STATE §15f).

- [ ] **Step 2: Add STATE.md section 16 — "외부 데이터셋 중복 (D0)"**

One table per dataset, copied from the printed output, with the columns the drift table used: population, n, full-key overlap, skeleton overlap, fraction of the external set already seen, and the two id-join numbers side by side. Then three paragraphs that the numbers decide, not the plan:
- what overlap with a **sealed** population means for D1 (any non-zero number on `eval_split_eval`, `sealed_negatives` or `measured_negatives_eval` is a leakage finding and D1 stops there, per CLAUDE.md §5);
- whether the id join and the InChIKey join disagree, and by how much;
- target coverage, and therefore which of D1's targets are reachable at all.

- [ ] **Step 3: Add the reproduction-status row**

Append to STATE.md's 재현 상태 표: `| §16 | 외부 데이터셋 중복 (Davis·KIBA) | ✅ \`scripts/external_overlap_audit.py\` |`, and add the command to the 부록 재현 block.

- [ ] **Step 4: Mark D0 done in ROADMAP/spec ordering**

In the spec's §15 ordering block, mark `D0` complete with the date and point it at STATE §16. Do not change D1/D2 — what they become is the next session's decision, made from §16's numbers.

- [ ] **Step 5: Commit**

```bash
git add docs/STATE.md docs/ROADMAP.md docs/superpowers/specs/2026-12-24-expansion-plan.md
git commit -m "Record what Davis and KIBA overlap, and what it allows"
```

---

## Out of scope for this plan (named, so it is a decision and not a gap)

| | Why not here |
|---|---|
| D1 — injecting the complete matrix as measured negatives | Its feasibility is what §16 measures. Running it first is the garden-of-forking-paths failure the spec's §12-3 names. |
| D2 — Ki/Kd assay-matched retrain | Needs no external data at all (`pchembl_kikd` is already a column) and retrains a model, which is a G0 event. Separate plan. |
| Downloading the `Y` affinity matrices | Python pickles, and D0 is a molecule-identity question. D1 decides how to read them safely. |
| §10d-2 — that Davis and Metz are 2011 data | An age objection is about using them as **labels**, which is D1 and D2. Counting how many molecules this repo has already seen does not depend on when they were measured. It is recorded in §16's prose, not tested here. |
| BindingDB, Papyrus, Metz, PubChem BioAssay | §10b candidates. The engine is dataset-agnostic; add a `SOURCES` entry when one is wanted. Davis and KIBA were chosen because both are reachable from this environment and they differ in id kind, which is the one axis D0 exists to test. |
| Rebuilding any asset, retraining, changing the fingerprint | G0/D6. |
