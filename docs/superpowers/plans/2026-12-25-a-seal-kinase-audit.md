# A-seal: Davis 키나아제 감사셋 봉인 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Davis 2011의 키나아제 10개 + JAK 아이소폼 3개 감사셋을, 그 타깃들의 모델이 생기기 전에, 고정 커밋과 다이제스트로 봉인한다.

**Architecture:** Davis `Y` 행렬을 고정 커밋에서 한 번만 받아 다이제스트를 찍고, 그 자리에서 파케이로 변환해 `assets/kinase_audit/`에 봉인한다. 이후 어떤 코드도 피클을 열지 않는다. 채점은 하지 않는다 — §5d의 판정 규칙은 설계 문서에 커밋된 채로 D 뒤를 기다린다.

**Tech Stack:** Python · numpy · pandas · pyarrow · RDKit (`src/standardize.inchikey_of`) · 기존 `src/data/external.py`의 고정·다이제스트·네트워크 seam

**Spec:** `docs/superpowers/specs/2026-12-25-davis-kinase-audit-design.md` (범위는 §10a)

## Global Constraints

- 고정 커밋 `a546a8433a6822e958f36171c4356ad6f414d623`. `master`를 쓰지 않는다.
- 다이제스트는 **파싱 전 원본 바이트**의 sha256. 재직렬화본의 해시가 아니다.
- 동일성은 **InChIKey**. SMILES도 ChEMBL id도 PubChem CID도 아니다.
- 차감 키 입도는 **skeleton**(InChIKey 앞 14자). 전체 키는 병기만 한다.
- `assets/` 아래로 쓰는 스크립트는 **자체 거부 둘**을 들고 다닌다: 더러운 워킹 트리, 기존 파일 덮어쓰기. `scripts/external_overlap_audit.py`의 패턴을 따른다.
- 봉인 파케이는 **68행 전부, 차감 없이**. 차감은 채점 시점에 모델마다.
- 네트워크 호출은 `src.data.external._download` 하나만 쓴다. 테스트는 `tests/conftest.py`의 autouse 가드로 오프라인이다.
- 배포 자산·학습 데이터·게이트 임계를 건드리지 않는다 (G0).
- 커밋된 스크립트가 재현하지 못하는 측정값은 문서에 쓰지 않는다 (CLAUDE.md §5).
- KIBA는 실격(설계 §1). 새 코드가 KIBA 경로를 열지 않는다.

## Review Focus

1. **`Y`의 행/열 정렬이 리간드·단백질 JSON의 파싱 순서와 어긋나는 경우** — 68 × 442는 전치해도 모양이 다르므로 잡히지만, 리간드 JSON을 `external.ligand_frame`으로 읽으면 중복을 떨구고 인덱스를 리셋해 조용히 어긋난다. 정렬 단언이 없으면 전체 봉인이 틀린다.
2. **`inchikey_of`가 `None`을 주는 리간드** — 그 행을 조용히 떨구면 감사셋이 작아지고, 남기면 키가 없는 행이 봉인에 들어간다. 세어서 매니페스트에 적고 떨궈야 한다.
3. **같은 InChIKey로 접히는 Davis 리간드 둘** — 염과 모체가 각각 CID를 받으면 한 분자가 두 행이 된다. 봉인이 분자 단위인지 행 단위인지 말하지 않으면 채점 시점에 가중치가 틀린다.
4. **`numpy.core.multiarray`가 없는 numpy에서의 언피클** — 제3자 피클을 여는 유일한 지점이므로, 실패하면 봉인 자체가 불가능하다. 허용 목록이 좁아서 깨지는 것과 넓어서 위험한 것 사이가 이 과제의 유일한 보안 결정이다.
5. **`p38-alpha` 같은 열 이름을 유전자 기호에서 유도하려는 시도** — 설계 §5a의 표가 권위이고, 유도는 `p38a`와 `VEGFR2`(유전자명 KDR)에서 실패한다. 표에 없는 키를 만들어내면 조용히 다른 단백질을 봉인한다.

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `src/data/davis_matrix.py` (신규) | 고정 `Y`를 받아 다이제스트를 찍고, 제한된 언피클러로 한 번 열어, InChIKey 키의 long 프레임으로 만든다. `external.py`는 JSON 매핑만 받는다고 자기 docstring에 적어 뒀으므로 `Y`는 별도 모듈이다 |
| `src/data/overlap.py` (수정) | `POPULATIONS`에 게이트 양성·추정 음성 추가 — 설계 §5c의 차감 규칙이 코드로 표현·검증 가능해야 한다 |
| `scripts/kinase_audit_seal.py` (신규) | 13개 파케이 + 매니페스트 생성. 자체 거부 둘 |
| `scripts/davis_seal_calibration.py` (신규) | 설계 §6의 40칸 비교를 **커밋된 자산만으로** 재현 |
| `.claude/hooks/asset_freeze.py` (수정) | `assets/kinase_audit/`를 sealed 문구 분기로 |
| `docs/STATE.md` (수정) | §17 |

---

## Task 1: `Y` 행렬 읽기

**Files:**
- Create: `src/data/davis_matrix.py`
- Test: `tests/test_davis_matrix.py`

**Interfaces:**
- Consumes: `src.data.external._download(url) -> bytes`, `src.data.external.DEEPDTA_COMMIT`, `src.data.external.fetch_ligands(name, root) -> tuple[dict[str,str], str]`, `src.data.external.fetch_proteins(name, root) -> tuple[dict[str,str], str]`, `src.standardize.inchikey_of(smiles) -> str | None`
- Produces:
  - `MATRIX_URL: str` — `f"{_RAW}/davis/Y"`, built from `external.DEEPDTA_COMMIT`
  - `FLOOR_NM: float = 10000.0`
  - `fetch_matrix(root: Path | None = None) -> tuple[np.ndarray, str]` — (행렬, 원본 바이트의 sha256)
  - `matrix_frame(root: Path | None = None) -> pd.DataFrame` — 열 `inchikey, dataset_id, davis_row, protein_key, kd_nm, pkd, is_censored, smi`; `attrs`에 `sha256`, `n_unparsed`, `n_collapsed`, `commit`
  - `root`는 `external.fetch_ligands` / `fetch_proteins`에 그대로 넘기는 캐시 루트다 — 두 fetcher가 이미 받으므로 같은 자리를 둔다

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_floor_is_censored_and_pkd_is_five(monkeypatch):
    frame = _stub_frame(monkeypatch, kd={("L1", "SRC"): 10000.0})
    row = frame[(frame.dataset_id == "L1") & (frame.protein_key == "SRC")].iloc[0]
    assert row.is_censored is True or row.is_censored == True   # noqa: E712
    assert row.pkd == 5.0

def test_measured_value_is_not_censored():
    assert davis_matrix._pkd(49.0) == pytest.approx(7.309, abs=1e-3)

def test_shape_mismatch_against_the_json_keys_refuses(monkeypatch):
    # Y claims 2 ligands, the ligand JSON has 3
    with pytest.raises(RuntimeError, match="does not match"):
        _build(monkeypatch, n_ligands=3, y_shape=(2, 1))

def test_unpickling_a_non_numpy_global_refuses():
    payload = pickle.dumps(os.getcwd)          # names the os module
    with pytest.raises(RuntimeError, match="refuses"):
        davis_matrix._loads(payload)

def test_unparsed_ligands_are_counted_then_dropped(monkeypatch):
    frame = _stub_frame(monkeypatch, smiles={"L1": "c1ccccc1", "L2": "not-a-smiles"})
    assert frame.attrs["n_unparsed"] == 1
    assert set(frame.dataset_id) == {"L1"}

def test_two_ids_one_inchikey_are_kept_as_rows_and_counted(monkeypatch):
    # a salt and its parent: one InChIKey, two Davis rows — the seal is row-level
    frame = _stub_frame(monkeypatch, smiles={"L1": "CCO", "L2": "CCO"})
    assert frame.attrs["n_collapsed"] == 1
    assert len(frame[frame.protein_key == "SRC"]) == 2

def test_rows_follow_the_ligand_jsons_parse_order_not_a_sorted_one():
    """Review Focus 1: a shape assert catches 68-vs-3, never a reordering."""
    ids = list(external.fetch_ligands("davis")[0])
    frame = davis_matrix.matrix_frame()
    first = frame[frame.protein_key == "SRC"].sort_values("davis_row")
    assert first.dataset_id.tolist() == ids
    assert first.davis_row.tolist() == list(range(len(ids)))


def test_the_only_network_call_is_externals_download(monkeypatch):
    # conftest's autouse guard already fails any unstubbed requests.get
    calls = []
    monkeypatch.setattr(external, "_download", lambda url: calls.append(url) or _Y_BYTES)
    davis_matrix.fetch_matrix()
    assert calls == [davis_matrix.MATRIX_URL]
    assert external.DEEPDTA_COMMIT in davis_matrix.MATRIX_URL
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_davis_matrix.py -q`
Expected: FAIL — `No module named 'src.data.davis_matrix'`

- [ ] **Step 3: `src/data/davis_matrix.py`를 구현한다**

- `_loads(raw: bytes) -> np.ndarray` — `pickle.Unpickler` 서브클래스로 `find_class`를 덮어, 모듈이 `numpy`이거나 `numpy.`로 시작할 때만 허용하고 그 외에는 `RuntimeError`를 올린다. 이 피클이 실제로 쓰는 전역은 셋뿐이다: `numpy dtype`, `numpy ndarray`, `numpy.core.multiarray _reconstruct`. 허용 목록을 그보다 좁히지 않는다 — numpy 버전에 따라 `_reconstruct`의 경로가 달라진다.
- `fetch_matrix()` — `_download(MATRIX_URL)` → `hashlib.sha256(raw).hexdigest()` → `_loads(raw)`. **캐시를 쓰지 않는다**: 봉인 파케이가 유일한 영속 사본이고, 두 번째 캐시 형식은 두 번째 드리프트 지점이다.
- `_pkd(kd_nm)` — `-log10(kd_nm / 1e9)`.
- `matrix_frame()` — 리간드·단백질 JSON을 `external`에서 받고, `Y.shape == (len(ligands), len(proteins))`를 단언하되 어긋나면 양쪽 수를 담은 `RuntimeError`를 올린다. **리간드 JSON의 파싱 순서**로 행을 색인한다(`external.ligand_frame`을 쓰지 않는다 — 중복을 떨구고 인덱스를 리셋한다). `inchikey_of`가 `None`인 리간드는 `n_unparsed`에 세고 떨군다. 같은 InChIKey로 접히는 리간드는 **떨구지 않고** `n_collapsed`에 센다 — 봉인은 행 단위다.
- 모듈 docstring에 KIBA를 여기서 열지 않는 이유(설계 §1: 융합 점수, 열당 43 % 쏠림)를 적고, 데이터셋 이름을 받는 인자를 두지 않는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_davis_matrix.py -q`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add src/data/davis_matrix.py tests/test_davis_matrix.py
git commit -m "Read the pinned Davis affinity matrix, once and without a cache"
```

---

## Task 2: 게이트 학습셋을 차감 가능한 모집단으로

**Files:**
- Modify: `src/data/overlap.py`
- Test: `tests/test_overlap.py`

**Interfaces:**
- Consumes: `src.data.negatives.positive_smiles(panel, use_cache) -> set[str]`
- Produces: `POPULATIONS`에 두 이름 추가 — `gate_positives`, `gate_presumed_negatives`. `population_keys(name, panel)`가 둘을 처리한다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_gate_populations_are_known_and_nonempty():
    for name in ("gate_positives", "gate_presumed_negatives"):
        ks = overlap.population_keys(name, DEFAULT_PANEL)
        assert ks.n_rows > 0 and ks.standardised

def test_the_gate_populations_are_the_committed_assets():
    pos = overlap.population_keys("gate_positives", DEFAULT_PANEL)
    neg = overlap.population_keys("gate_presumed_negatives", DEFAULT_PANEL)
    assert pos.n_rows == 15453 and len(pos.standardised) == 15446
    assert neg.n_rows == 12144 and len(neg.standardised) == 12144


def test_every_population_name_has_a_seal_sentence():
    assert set(overlap.POPULATIONS) == {
        "train_JAK1", "train_JAK2", "train_JAK3", "cross_measured",
        "eval_split_eval", "sealed_negatives", "measured_negatives_eval",
        "library", "gate_positives", "gate_presumed_negatives"}
```

세 개의 Davis 겹침 단언(12 / 14 / 22)은 **Task 3으로 옮겼다.** 커밋된 Davis 분자
목록이 없기 때문이다: `assets/overlap/davis.json`은 수와 다이제스트만 담고 키는 담지 않고,
`fetch_ligands`가 읽는 `data/external/davis/ligands.json`은 기트가 무시한다. Task 2 시점에
그 단언을 쓰면 **이 컨테이너에서만 초록이고 새 클론에서는 `KeyError`**다. Task 3이 68개
`inchikey`를 봉인하고 나면 네트워크도 스텁도 없이 커밋된 자산만으로 계산된다.

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_overlap.py -q -k gate`
Expected: FAIL — `Unknown population 'gate_positives'`

- [ ] **Step 3: `POPULATIONS`과 `population_keys`를 넓힌다**

- `gate_presumed_negatives`: `panel.data_bundled / "negatives.parquet"`의 `smi` 열 → `_keys_from_smiles`.
- `gate_positives`: **커밋된 자산에서** 직접 읽는다 — `panel.data_bundled / f"{iso}.parquet"`
  셋(JAK1·JAK2·JAK3)의 `pchembl >= 6.0` 행의 `smi` 합집합 → `_keys_from_smiles`.
  `src.data.negatives.positive_smiles`를 **호출하지 않는다**: `use_cache=False`는
  `cc.fetch_activities`로 ChEMBL을 새로 받고 `panel.data_cache`에 써서 커밋된 자산을
  가리는 런타임 캐시를 심으며(= 자산 재생성, G0 위반), `use_cache=True`는 `_cached`가
  `data_cache`를 `data_bundled`보다 **먼저** 보므로 그 캐시가 있으면 그것을 읽고 없으면
  같은 페치로 떨어진다. 두 값 다 테스트에 쓸 수 없다. `POSITIVE_PCHEMBL = 6.0`과
  아이소폼 합집합이 `positive_smiles`의 정의 전부이므로, 커밋된 사본에서 같은 값이 나온다.
  `POPULATIONS`의 다른 여덟 항목도 전부 커밋된 파케이를 읽는다.
- 두 설명 문장은 그 모집단이 **학습셋**이라는 것과, 감사셋에서 빼지 않으면 통과율이 암기라는 것을 말한다.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_overlap.py -q`
Expected: PASS (기존 테스트 포함)

- [ ] **Step 5: 커밋**

```bash
git add src/data/overlap.py tests/test_overlap.py
git commit -m "Name the gate's own training sets as populations to subtract"
```

---

## Task 3: 봉인

**Files:**
- Create: `scripts/kinase_audit_seal.py`, `assets/kinase_audit/*.parquet`, `assets/kinase_audit/manifest.json`
- Test: `tests/test_kinase_audit_seal.py`

**Interfaces:**
- Consumes: Task 1의 `matrix_frame()`, `FLOOR_NM`
- Produces:
  - `COLUMNS: dict[str, str]` — 설계 §5a의 표 13줄, **그대로**. 유도하지 않는다.
  - `REPORT_DIR = Path(__file__).resolve().parents[1] / "assets" / "kinase_audit"`
  - `build_seal(frame, target) -> pd.DataFrame` — 열 `inchikey, target, davis_column, davis_row, assay, kd_nm, pkd, is_censored, smi`; `assay`는 리터럴 `"Kd"`
  - `write_seal(...)`, `_dirty_paths()`

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
COLUMNS_EXPECTED = {
    "SRC": "SRC", "p38a": "p38-alpha", "ABL1": "ABL1", "VEGFR2": "VEGFR2",
    "BTK": "BTK", "AURKA": "AURKA", "MET": "MET", "ALK": "ALK",
    "PIM1": "PIM1", "GSK3B": "GSK3B",
    "JAK1": "JAK1(JH1domain-catalytic)",
    "JAK2": "JAK2(JH1domain-catalytic)",
    "JAK3": "JAK3(JH1domain-catalytic)"}

def test_the_column_table_is_the_authority_not_a_derivation():
    assert seal.COLUMNS == COLUMNS_EXPECTED

def test_no_mutant_or_phospho_or_pseudokinase_column_is_used():
    for col in seal.COLUMNS.values():
        assert not col.endswith("p")
        assert "JH2" not in col
        assert col in ("p38-alpha",) or "(" not in col or "JH1domain-catalytic" in col

def test_flt1_is_not_vegfr2():
    assert "FLT1" not in seal.COLUMNS.values()

def test_each_column_exists_exactly_once_in_the_protein_keys():
    keys = list(external.fetch_proteins("davis")[0])
    for col in seal.COLUMNS.values():
        assert keys.count(col) == 1

def test_the_seal_is_all_68_rows_undeducted():
    frame = seal.build_seal(davis_matrix.matrix_frame(), "SRC")
    assert len(frame) == 68
    assert frame.assay.unique().tolist() == ["Kd"]

def test_censored_rows_are_the_floor_and_carry_pkd_five():
    frame = seal.build_seal(davis_matrix.matrix_frame(), "SRC")
    cens = frame[frame.is_censored]
    assert len(cens) == 31
    assert (cens.kd_nm == 10000.0).all() and (cens.pkd == 5.0).all()

def test_the_sealed_keys_carry_the_gate_overlap_section_5c_rests_on():
    """Moved here from Task 2: these are the first committed assets that hold the
    Davis InChIKeys, so this is the first point the figures reproduce from
    committed code alone — no network, no stub, no gitignored cache."""
    davis = set(pd.read_parquet(seal.REPORT_DIR / "SRC.parquet")["inchikey"])
    assert len(davis) == 68
    neg = overlap.population_keys("gate_presumed_negatives", DEFAULT_PANEL)
    pos = overlap.population_keys("gate_positives", DEFAULT_PANEL)
    assert len(davis & neg.standardised) == 12
    assert len(davis & pos.standardised) == 14


def test_the_skeleton_granularity_is_not_cosmetic():
    """Global constraint: the fingerprint is stereo-blind, so a mirror image of a
    trained molecule is trained. The full key understates the gate-positive
    overlap by 8 molecules -- that gap is why skeleton is the rule."""
    davis = {k[:14] for k in pd.read_parquet(seal.REPORT_DIR / "SRC.parquet")["inchikey"]}
    pos = overlap.population_keys("gate_positives", DEFAULT_PANEL)
    assert len(davis & {k[:14] for k in pos.standardised}) == 22


def test_refuses_to_overwrite_an_existing_seal(tmp_path):
    (tmp_path / "SRC.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="already"):
        seal.write_seal(pd.DataFrame(), "SRC", tmp_path, dirty=())

def test_refuses_a_dirty_working_tree(tmp_path):
    with pytest.raises(SystemExit, match="dirty|uncommitted"):
        seal.write_seal(pd.DataFrame(), "SRC", tmp_path, dirty=("src/foo.py",))

def test_manifest_records_the_rule_not_the_deducted_counts():
    m = json.loads((seal.REPORT_DIR / "manifest.json").read_text())
    assert m["commit"] == external.DEEPDTA_COMMIT
    assert set(m["sha256"]) == {"ligands", "proteins", "matrix"}
    assert m["columns"] == COLUMNS_EXPECTED
    assert "skeleton" in m["subtraction_rule"]
    assert "n_after_subtraction" not in m
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_kinase_audit_seal.py -q`
Expected: FAIL — 모듈 없음

- [ ] **Step 3: `scripts/kinase_audit_seal.py`를 구현한다**

거부 둘을 `mkdir` **전에** 둔다: 더러운 트리 먼저, 그다음 덮어쓰기. `_dirty_paths()`는 `git status --porcelain`의 경로 필드를 파싱하되 `assets/kinase_audit/`로 시작하는 줄은 제외한다 — `scripts/external_overlap_audit.py:358`의 `_is_report`를 그대로 따른다(이름 바꾸기 `->` 형식 포함). 13개 파케이와 매니페스트를 쓴다. 매니페스트는 차감 **규칙**(설계 §5c 문장)과 `n_unparsed`·`n_collapsed`를 담고, 차감된 **수**는 담지 않는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_kinase_audit_seal.py -q`
Expected: PASS

- [ ] **Step 5: 봉인을 생성하고 공급량을 설계 §7 표와 대조한다**

Run: `python scripts/kinase_audit_seal.py`
Expected: 13개 파케이 + 매니페스트. 검열 수가 SRC 31 · p38a 58 · ABL1 27 · VEGFR2 35 · BTK 45 · AURKA 49 · MET 38 · ALK 40 · PIM1 57 · GSK3B 53. **어긋나면 멈추고 보고한다** — 열을 바꿔서 맞추지 않는다.

- [ ] **Step 6: 커밋**

```bash
git add scripts/kinase_audit_seal.py tests/test_kinase_audit_seal.py assets/kinase_audit/
git commit -m "Seal the Davis kinase audit sets before the models that will be scored on them"
```

---

## Task 4: 교정 비교를 커밋된 자산만으로 재현

**Files:**
- Create: `scripts/davis_seal_calibration.py`
- Test: `tests/test_davis_seal_calibration.py`

**Interfaces:**
- Consumes: Task 3의 `assets/kinase_audit/JAK{1,2,3}.parquet` (아이소폼 이름은 `target` 열에 `"JAK1"` 식으로 들어 있다), 커밋된 `assets/jak/sealed_negatives.parquet` (같은 이름이 `isoform` 열에 있다)
- Produces: `calibration() -> pd.DataFrame` — 열 `inchikey, isoform, pchembl_upper, davis_pkd, davis_censored, verdict`; `verdict`는 `"no_contradiction"` 또는 `"davis_exceeds_bound"`. 조인 키는 `(inchikey, 봉인의 target == 봉인파일의 isoform)`이며, 출력 열 이름은 `isoform`으로 통일한다

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_calibration_reads_only_committed_assets(monkeypatch):
    monkeypatch.setattr(external, "_download", _fail)      # any fetch is a bug
    assert len(cal.calibration()) == 40

def test_forty_cells_from_fourteen_molecules():
    df = cal.calibration()
    assert len(df) == 40 and df.inchikey.nunique() == 14
    assert df.isoform.value_counts().to_dict() == {"JAK2": 14, "JAK3": 14, "JAK1": 12}

def test_the_split_is_thirty_eight_and_two():
    df = cal.calibration()
    assert (df.verdict == "no_contradiction").sum() == 38
    assert (df.verdict == "davis_exceeds_bound").sum() == 2

def test_the_two_exceedances_are_one_molecule_at_jak2_and_jak3():
    df = cal.calibration()
    bad = df[df.verdict == "davis_exceeds_bound"]
    assert bad.inchikey.nunique() == 1
    assert set(bad.isoform) == {"JAK2", "JAK3"}
    assert bad[bad.isoform == "JAK2"].davis_pkd.iloc[0] == pytest.approx(6.387, abs=1e-3)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_davis_seal_calibration.py -q`
Expected: FAIL — 모듈 없음

- [ ] **Step 3: `scripts/davis_seal_calibration.py`를 구현한다**

봉인된 JAK 파케이 셋과 `sealed_negatives.parquet`을 InChIKey + 아이소폼으로 조인한다. `verdict`는 `davis_pkd > pchembl_upper`면 `davis_exceeds_bound`, 아니면 `no_contradiction`. 아무것도 쓰지 않는다. docstring에 설계 §6을 그대로 옮긴다: 이 비교는 **사전등록되지 않았고**(타당성 확인 중에 결과를 먼저 봤다), 38칸의 "모순 없음"은 **상한 둘이 일치한 것**이며 상한 둘이 일치해도 값은 고정되지 않는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_davis_seal_calibration.py -q && python scripts/davis_seal_calibration.py`
Expected: PASS, 그리고 38 / 2. **재현되지 않으면 멈추고 보고한다** — Task 5는 재현된 숫자만 적는다.

- [ ] **Step 5: `WINHZLLDWRZWRT…`가 잘못 맞은 것이 아닌지 확인한다**

그 분자의 봉인 SMILES와 Davis SMILES를 둘 다 출력해 염/모체·입체 이형으로 접힌 것이 아닌지 본다. 결과를 Task 5의 §17에 한 줄로 적는다.

- [ ] **Step 6: 커밋**

```bash
git add scripts/davis_seal_calibration.py tests/test_davis_seal_calibration.py
git commit -m "Reproduce the calibration comparison from committed assets alone"
```

---

## Task 5: 동결 훅과 STATE §17

**Files:**
- Modify: `.claude/hooks/asset_freeze.py`, `docs/STATE.md`
- Test: `tests/test_asset_freeze_hook.py`

**Interfaces:**
- Consumes: Task 3·4의 산출물과 재현된 수치

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_kinase_audit_is_frozen_as_a_sealed_population_not_a_deployed_asset():
    reason = hook.frozen_reason("assets/kinase_audit/SRC.parquet")
    assert reason and "sealed" in reason and "G6" in reason

def test_the_seal_scripts_own_write_path_is_not_blocked():
    assert hook.shell_reason("python scripts/kinase_audit_seal.py") is None
    assert hook.shell_reason("rm assets/kinase_audit/SRC.parquet") is not None
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_asset_freeze_hook.py -q -k kinase`
Expected: FAIL — `frozen_reason`이 `None`을 준다

- [ ] **Step 3: 훅을 고친다**

`FROZEN_DIRS`에 `"assets/kinase_audit/"`를 넣되, `frozen_reason`의 디렉터리 분기가 지금은 전부 "a frozen deployed asset (G0)"로 답한다 — 봉인 모집단과 배포 자산을 가르는 분기를 더해 이 경로는 G6 문구를 받게 한다.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_asset_freeze_hook.py -q`
Expected: PASS

- [ ] **Step 5: `docs/STATE.md` §17을 쓴다**

**먼저 게이트 하나:** Task 1~4의 보고서에 적힌 실제 페이로드 수치(다이제스트, 행 수,
검열 칸 수 등)는 **커밋된 스크립트가 재현하지 못하면 §17에도 매니페스트에도 쓰지 않는다.**
CLAUDE.md §5. 재현하는 것만 쓰고, 재현되지 않는 것은 쓰지 않았다고 §17에 적는다.

담을 것, 전부:
- D1이 폐기된 이유 둘(누출 69.1 %, §2b에서 이미 반증)과 **기존 수치는 하나도 무효가 아니라는 것** — 이 저장소는 Davis도 KIBA도 학습한 적이 없다.
- KIBA 실격 근거: 융합 점수, JAK2 874칸 중 378칸이 11.90(±0.005), JAK3 919칸 중 404칸.
- 봉인된 것: 타깃 13개, 공급량 표(설계 §7), 고정 커밋과 다이제스트 셋.
- 차감 규칙과 **JAK 실측 수** — 68 → 24분자 / 72칸 / 검열 67 / 측정 결합 5, 그리고 측정 결합 5칸이므로 **양성 팔은 측정 불가**라는 것.
- Task 4가 재현한 교정 비교 40칸 / 14분자 / 38 / 2와 §6의 두 한계(사전등록 아님, 상한 둘의
  일치는 값을 고정하지 않음).
- **초과 2칸이 무엇인지 정확히.** `WINHZLLDWRZWRT-UHFFFAOYSA-N`(수니티닙 유리염기)이
  JAK2에서 Davis pKd 6.387 대 봉인 상한 5.700, JAK3에서 5.921 대 5.400이다. 조인 인공물이
  아니다 — 봉인과 Davis의 SMILES는 방향족/케쿨레 표기만 다르고 정규화하면 동일하며, 조각 1개,
  입체중심 0개, 전체 InChIKey 일치다(커밋된 자산으로 독립 확인).
  **이것이 뜻하는 바를 과장하지 말고 적을 것:** 두 독립 출처가 같은 분자에서 반대로 말한다 —
  ChEMBL의 검열 기록은 5.70보다 **약하다**고 하고 Davis는 6.387로 **더 강하다**고 한다.
  14분자 중 1개, 40칸 중 2칸은 **비율이라고 부르기엔 너무 작은 표본**이므로 "봉인 상한의
  오류율"로 쓰지 않는다. 쓸 수 있는 것은 하나뿐이다: **봉인된 상한은 무오류가 아니며, 그
  반례가 하나 있다.** 93.0 % 반증 헤드라인이 바로 그 봉인 위에서 계산되므로 이것은 헤드라인의
  한계이지 반박이 아니다 — 어느 쪽으로도 더 말하지 않는다.
- 수니티닙이 "비결합자" 집합에 들어 있었다는 사실 자체를 한 줄로 적을 것. 널리 알려진 다중
  키나아제 저해제이므로, 검열된 ChEMBL 기록을 비결합 증거로 읽는 것의 한계를 보여준다.
- **채점은 하지 않았다**는 것과 그 이유(A-seal), §5d 규칙이 설계 문서에 사전등록된 채 남아 있다는 것.
- **커밋된 D0 보고서를 고정된 채로 둔다는 결정과 그 이유.** `assets/overlap/davis.json`과
  `kiba.json`은 모집단 8개를 담고 있는데 `POPULATIONS`는 이제 10개다. 두 보고서는 D0의
  봉인된 산출물이고 고정 커밋·다이제스트에 묶여 있으며, 담고 있는 8행의 수는 그대로 옳다 —
  엔진에 모집단 둘이 늘었다고 그 8행이 무효가 되지 않는다. 재생성은 의도적 행위이고 자산
  훅이 막는다. 엔진과 보고서를 대조하는 독자가 설명 없는 불일치를 보지 않도록 §17에 적는다.
- 재현 상태 표에 §17 행을 더하고, 부록에 `python scripts/kinase_audit_seal.py`(동결 훅 때문에 재생성은 `CHEM_ALLOW_ASSET_WRITE=1`로 먼저 지워야 한다는 단서 포함)와 `python scripts/davis_seal_calibration.py`를 더한다.

- [ ] **Step 6: 전체 스위트와 lint, 그리고 심어진 캐시 격리**

예산 주의: `tests/test_external_overlap_audit.py` 하나가 이제 **약 9분**이다(Task 2가
모집단을 8개에서 10개로 늘렸고, 그 파일은 `set(POPULATIONS)` 전부로 보고서를 짓는다).
느린 게 아니라 설계의 정직한 비용이므로 고치지 않는다 — 메모이즈는 CLAUDE.md §2가
금지하는 예측성 추상화다. 전체 스위트가 40분대인 것을 예상하고 돌릴 것.

Run: `python -m pytest tests/ -q && ruff check .`
Expected: 기존 실패 하나(`test_app_smoke.py::test_campaign_mode_opens_a_panel_then_screens_it`, 이 브랜치 이전부터 깨져 있음)와 live PubChem 스킵 하나 외에 전부 통과

그다음 **반드시**: 스위트가 심은 런타임 캐시를 지운다.

```bash
rm -f data/jak/gap_distribution.npz
git status --short   # 비어 있어야 한다
```

스위트는 `data/jak/gap_distribution.npz`에 `gaps` 5개짜리 파일을 남기는데 커밋된 자산은
6,120개를 담고 있고, `src/funnel.py:61`이 **캐시 우선**으로 읽는다. 돌려놓고 치우지 않으면
다음 측정이 커밋된 자산 대신 테스트가 심은 5개를 읽는다 — 이 저장소에서 실제로 한 번
일어날 뻔했던 사고다. 기트가 무시하는 파일이라 커밋으로는 드러나지 않는다.

- [ ] **Step 7: 커밋**

```bash
git add .claude/hooks/asset_freeze.py tests/test_asset_freeze_hook.py docs/STATE.md
git commit -m "Freeze the sealed audit sets and record what A-seal measured"
```

---

## 범위 밖 (설계 §10a)

| 안 함 | 어디로 |
|---|---|
| §5d의 JAK 채점 | D 뒤. 규칙은 설계 문서에 커밋된 채 기다린다 — 사전등록의 요점이 그것이다 |
| 비키나아제 10개 | C-0 소스 자격심사, 별건 |
| 타깃별 ChEMBL 검열 봉인 | D (= F1 타깃 공장) |
| KIBA | 실격. 새 코드가 그 경로를 열지 않는다 |
| 배포 자산·학습 데이터·게이트 임계 | G0 |
