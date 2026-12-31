# E1 근거 카드 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** JAK 아이소폼 3개 각각에 대해, 입력 분자의 최근접 학습 분자 3개와 그 분자의 **해당 타깃
실측값**을 G17 필드 전부와 함께 낸다. 근거가 없으면 빈 상태를 문장으로 낸다.

**Architecture:** 신규 `src/evidence.py`가 조회와 측정 행을 담당하고 `app.py`는 렌더만 한다.
이웃의 정체는 커밋된 `assets/ad_reference/jak/{iso}.npz`의 지문 블록에서 `argmax` 상위 3개
**인덱스**를 취해 `panel_data.build_isoform_dataset(panel, isoform)`의 행으로 되돌려 얻는다 —
`load_reference`가 지문을 그 함수의 `["smi"]`에서 그 순서로 만들기 때문이다
(`src/applicability.py:151`). 정렬 불변식이 깨지면 예외가 아니라 **빈 상태**를 낸다.

**Tech Stack:** Python 3 · pandas · RDKit · Streamlit · pytest. 새 의존성 없음.

**Spec:** `docs/superpowers/specs/2026-12-31-e1-evidence-card-design.md`

## Global Constraints

- **G0 — 모델 · 지문 · 구간 반폭 · AD 경계 · `model_id` · `gap_distribution`은 바뀌지 않는다.**
  `git diff --stat -- assets/`가 비어 있어야 한다. `assets/` 아래 쓰기 0건.
- **새 측정 0건.** 어떤 단계도 모델을 적합하지 않고 봉인 모집단(`eval_split.parquet` ·
  `sealed_negatives.parquet` · `assets/kinase_audit/`)을 읽지도 채점하지도 않는다.
- **화면 문자열은 영어다** — `app.py`의 기존 표면과 일치시킨다. 설계 §5b의 한국어 스케치는
  레이아웃 예시이지 카피가 아니다.
- **검열을 숨기지 않는다.** `standard_relation != '='`이면 관계 기호가 값 **앞에** 붙는다.
  `pchembl_value` 결측(전체 30.6 %)은 빈 칸이 아니라 `pChEMBL not reported`.
- **단위는 변환하지 않고 그대로 찍는다.** 102,432행이 `nM`이지만 `ug.mL-1` · `10^1 uM` ·
  `10^2 uM`가 24행 있고 서로 환산되지 않는다.
- **assay 타입을 풀링하지 않는다.** 한 분자·한 타깃에 `standard_type`이 둘 이상인 경우가
  222 / 237 / 160건 있다. 어떤 평균·중앙값도 카드에 등장하지 않는다.
- **회상 배지는 InChIKey로 판정한다.** `nn_sim >= 0.999`가 아니다. 기존 `memorised`
  블록(`app.py:824`)은 **건드리지 않는다**.
- **ChEMBL 릴리스는 `assets/evidence/manifest.json`의 `sources`에서 읽는다.** 하드코딩 금지.
- **k=3, 유사도 하한 없음** (오너 결정 2026-12-31). "유사도가 낮아 숨김"이라는 빈 상태는 없다.

## Review Focus

사양이 함축하지만 Task의 테스트가 건드리지 않아 사용자를 물 수 있는 다섯. 각 줄의 테스트를
담당 Task에 넣었다.

1. **지문 비트가 거의 없는 입력** (`C` 같은 단편) — 전 이웃 유사도가 0 또는 동률이 되어
   `argmax` 순서가 흔들린다. → Task 1 테스트 5.
2. **`document_year` 결측 1.8 %** — 연도 칸이 빈 문자열이 되면 "출처 미상"이 "2000년"처럼
   읽힌다. → Task 2 테스트 3.
3. **`standard_relation` 결측 964행** — `=`도 부등호도 아니다. 기본값으로 `=`를 넣으면
   반목표 2가 그대로 발생한다. → Task 2 테스트 4.
4. **환산 불가 단위 24행** — `nM`으로 가정해 숫자를 비교·정렬하면 `10^2 uM`가 나노몰로 둔갑한다.
   → Task 2 테스트 5.
5. **같은 분자가 두 아이소폼의 이웃으로 나온다** — 측정 행 조회가 타깃으로 걸리지 않으면
   JAK1 카드에 JAK2 측정이 섞인다. → Task 2 테스트 6.

---

### Task 1: 이웃 조회와 정렬 거부

**Files:**
- Create: `src/evidence.py`
- Create: `tests/test_evidence_card.py`
- Create: `scripts/evidence_card_audit.py`

**Interfaces:**
- Consumes: `src.applicability.load_reference(panel, isoform) -> ADReference` ·
  `src.applicability._GEN` (Morgan r=2/2048) ·
  `src.data.panel_data.build_isoform_dataset(panel, isoform) -> DataFrame[smi, pchembl, n_meas]` ·
  `src.panels.get_panel(name) -> PanelSpec` (`.chembl_ids`, `.isoforms`, `.root`)
- Produces:
  ```python
  NEIGHBOUR_K = 3
  MEASUREMENT_LIMIT = 10
  UNAVAILABLE_MISALIGNED = "No evidence — the evidence asset and the training asset are not aligned."
  UNAVAILABLE_NO_ROWS = "No evidence — the nearest training molecules have no activity row for this target."

  @dataclass(frozen=True)
  class Neighbour:
      inchikey: str; smi: str; train_pchembl: float; n_meas: int
      similarity: float
      measurements: tuple["Measurement", ...]   # Task 2 채움, Task 1에서는 ()
      total_measurements: int                   # 자르기 전 전체 개수

  @dataclass(frozen=True)
  class IsoformEvidence:
      isoform: str
      neighbours: tuple[Neighbour, ...]
      unavailable: str | None

  def neighbours(smiles: str, isoform: str, panel: PanelSpec,
                 k: int = NEIGHBOUR_K, exclude_inchikey: str | None = None
                 ) -> IsoformEvidence
  ```

- [ ] **Step 1: 실패하는 테스트를 쓴다** — `tests/test_evidence_card.py`

```python
import pandas as pd
import pytest
from src import evidence
from src.panels import get_panel

PANEL = get_panel("jak")
# assets/jak/JAK1.parquet 행 9. 실제 학습 분자다 (pchembl 6.915, n_meas 4).
TRAIN_SMI = "Cc1[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c(C)c1C(=O)NC[C@H](O)CN1CCOCC1"


def test_neighbours_returns_k_rows_with_identity():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    assert ev.unavailable is None
    assert len(ev.neighbours) == 3
    first = ev.neighbours[0]
    assert first.similarity == pytest.approx(1.0)
    assert len(first.inchikey) == 27 and first.inchikey[14] == "-"
    assert first.train_pchembl == pytest.approx(6.915)
    assert first.n_meas == 4


def test_neighbours_are_sorted_by_descending_similarity():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    sims = [n.similarity for n in ev.neighbours]
    assert sims == sorted(sims, reverse=True)


def test_misaligned_assets_give_the_empty_state_not_an_exception(monkeypatch):
    short = evidence.panel_data.build_isoform_dataset(PANEL, "JAK1").iloc[:5]
    monkeypatch.setattr(evidence.panel_data, "build_isoform_dataset",
                        lambda *a, **k: short)
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    assert ev.neighbours == ()
    assert ev.unavailable == evidence.UNAVAILABLE_MISALIGNED


def test_unparsable_smiles_gives_the_empty_state():
    ev = evidence.neighbours("not a molecule", "JAK1", PANEL)
    assert ev.neighbours == () and ev.unavailable is not None


def test_fragment_input_is_deterministic_and_does_not_crash():
    # Review Focus 1: an input whose fingerprint shares almost no bits makes every
    # similarity ~0, so ties decide the order. Two calls must agree.
    a = evidence.neighbours("C", "JAK1", PANEL)
    b = evidence.neighbours("C", "JAK1", PANEL)
    assert [n.inchikey for n in a.neighbours] == [n.inchikey for n in b.neighbours]
    assert a.neighbours[0].similarity <= 0.2
```

- [ ] **Step 2: 테스트가 실패하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.evidence'`

- [ ] **Step 3: `src/evidence.py`에 `neighbours(...)`와 위 상수·dataclass를 구현한다**

구현 메모 (서명과 테스트가 정하지 않는 것만):
- 프레임은 `panel_data.build_isoform_dataset(panel, isoform)`로 가져온다. **경로를 직접 읽지
  않는다** — `load_reference`가 지문을 이 함수의 `["smi"]`에서 그 순서로 만들기 때문이다.
- `len(reference.fps) != len(frame)`이면 즉시 `IsoformEvidence(isoform, (), UNAVAILABLE_MISALIGNED)`.
- 유사도는 `DataStructs.BulkTanimotoSimilarity(query_fp, list(reference.fps))`.
- 정렬은 `(-similarity, inchikey)` 안정 정렬 — 입체이성질체 쌍이 동일 지문이므로 동률이 실재한다.
- `inchikey`는 그 행의 `smi`에서 RDKit으로 계산한다 (`Chem.MolToInchiKey`).
- `exclude_inchikey`가 주어지면 그 InChIKey의 행을 **먼저 빼고** 상위 k를 센다 (Task 3이 쓴다).
- `measurements=()`, `total_measurements=0`으로 둔다 — Task 2가 채운다.

- [ ] **Step 4: 테스트가 통과하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: PASS (5 passed)

- [ ] **Step 5: `scripts/evidence_card_audit.py`를 쓴다 — 설계 §2 표의 재현 경로**

출력해야 하는 집계 (설계 §2가 인용하는 것 전부, 읽기 전용):
`activity`/`assay`/`molecule`/`target` 행 수 · 타깃별 활성 행 수 · `standard_relation` 분포 ·
`pchembl_value`·`document_year`·`standard_units` 결측률 · `assay_type` 분포 ·
아이소폼별 [학습 행 수, 같은 타깃에 활성 행 ≥1인 학습 분자 수, 검열 비율, 복수 `assay_type`
분자 수, 복수 `standard_type` 분자 수] · (분자, 타깃)당 행 수 분위수 ·
아이소폼별 [parquet 행 수, npz 지문 수, 정렬 일치 여부].
`assets/` 아래에 **쓰지 않는다**. stdout만.

- [ ] **Step 6: 감사 스크립트를 돌리고 설계 §2의 숫자와 대조한다**

Run: `OMP_NUM_THREADS=1 python scripts/evidence_card_audit.py`
Expected: 설계 §2 표의 모든 숫자가 출력에 그대로 있다. 어긋나면 **문서를 고친다** —
숫자를 맞추려 스크립트를 고치지 않는다.

- [ ] **Step 7: 커밋**

```bash
git add tests/test_evidence_card.py src/evidence.py scripts/evidence_card_audit.py
git commit -m "Look up the nearest training molecules, and refuse when the assets disagree"
```

---

### Task 2: 측정 행 — 검열 · 타입 · 추적성

**Files:**
- Modify: `src/evidence.py`
- Modify: `tests/test_evidence_card.py`

**Interfaces:**
- Consumes: Task 1의 `Neighbour` · `IsoformEvidence` · `NEIGHBOUR_K` · `MEASUREMENT_LIMIT`
- Produces:
  ```python
  @dataclass(frozen=True)
  class Measurement:
      inchikey: str
      standard_type: str                 # IC50 | Ki | Kd | EC50
      standard_relation: str | None      # '=' | '>' | '<' | '<=' | '>=' | '~' | None
      standard_value: float | None
      standard_units: str | None
      pchembl_value: float | None
      assay_type: str | None             # B | F | A | T
      assay_chembl_id: str
      document_chembl_id: str | None
      document_year: int | None

  def evidence_release(panel: PanelSpec) -> str          # "chembl_37"
  def measurements(inchikey: str, target_chembl_id: str, panel: PanelSpec,
                   limit: int = MEASUREMENT_LIMIT) -> tuple[tuple[Measurement, ...], int]
  def format_value(m: Measurement) -> str                # "> 10000 nM" | "= 12 nM" | "(relation not reported) 450 nM"
  def format_pchembl(m: Measurement) -> str              # "pChEMBL 7.92" | "pChEMBL not reported"
  def format_year(m: Measurement) -> str                 # "2012" | "year not recorded"
  ```
  `neighbours(...)`는 이제 각 `Neighbour`의 `measurements`와 `total_measurements`를 채운다.

- [ ] **Step 1: 실패하는 테스트를 쓴다** — `tests/test_evidence_card.py`에 추가

```python
def test_release_comes_from_the_manifest():
    assert evidence.evidence_release(PANEL) == "chembl_37"


def test_every_measurement_carries_the_six_G17_fields():
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    rows = [m for n in ev.neighbours for m in n.measurements]
    assert rows, "the training molecule's own target must have rows"
    for m in rows:
        assert m.inchikey and m.standard_type and m.assay_chembl_id
        assert m.assay_type in {"B", "F", "A", "T", None}


def test_a_missing_year_is_said_not_blank():
    m = evidence.Measurement(inchikey="X", standard_type="IC50", standard_relation="=",
                             standard_value=12.0, standard_units="nM", pchembl_value=7.92,
                             assay_type="B", assay_chembl_id="CHEMBL1", 
                             document_chembl_id=None, document_year=None)
    assert evidence.format_year(m) == "year not recorded"


def test_a_missing_relation_is_not_rendered_as_equals():
    m = evidence.Measurement(inchikey="X", standard_type="IC50", standard_relation=None,
                             standard_value=450.0, standard_units=None, pchembl_value=None,
                             assay_type="B", assay_chembl_id="CHEMBL1",
                             document_chembl_id=None, document_year=2015)
    rendered = evidence.format_value(m)
    assert "=" not in rendered
    assert "not reported" in rendered
    assert evidence.format_pchembl(m) == "pChEMBL not reported"


def test_censored_values_keep_their_relation_and_units_verbatim():
    m = evidence.Measurement(inchikey="X", standard_type="Ki", standard_relation=">",
                             standard_value=100.0, standard_units="10^2 uM",
                             pchembl_value=None, assay_type="B", assay_chembl_id="CHEMBL1",
                             document_chembl_id="CHEMBL2", document_year=2015)
    rendered = evidence.format_value(m)
    assert rendered.startswith(">")
    assert "10^2 uM" in rendered          # no conversion to nM


def test_measurements_are_scoped_to_one_target():
    ev1 = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL)
    key = ev1.neighbours[0].inchikey
    rows1, _ = evidence.measurements(key, PANEL.chembl_ids["JAK1"], PANEL)
    rows2, _ = evidence.measurements(key, PANEL.chembl_ids["JAK2"], PANEL)
    assert {m.assay_chembl_id for m in rows1}.isdisjoint({m.assay_chembl_id for m in rows2})


def test_mixed_standard_types_are_listed_not_averaged():
    # 한 분자·한 타깃에 standard_type이 둘 이상인 경우가 JAK1에 222건 있다.
    act = evidence._activity(PANEL)
    tid = PANEL.chembl_ids["JAK1"]
    counts = act[act["target_chembl_id"] == tid].groupby("inchikey")["standard_type"].nunique()
    key = counts[counts > 1].index[0]
    rows, total = evidence.measurements(key, tid, PANEL)
    assert len({m.standard_type for m in rows}) > 1
    assert len(rows) == min(total, evidence.MEASUREMENT_LIMIT)


def test_no_rows_on_the_target_gives_the_empty_state():
    # 학습 분자의 99.7 %가 자기 타깃에 행을 갖기 때문에 실제 데이터로는 거의 못 만든다.
    # 조건 자체는 실재하므로(JAK1 16 / JAK2 37 / JAK3 21 분자) 조회를 비워서 재현한다.
    import src.evidence as E
    original = E.measurements
    try:
        E.measurements = lambda *a, **k: ((), 0)
        ev = E.neighbours(TRAIN_SMI, "JAK1", PANEL)
        assert ev.unavailable == E.UNAVAILABLE_NO_ROWS
    finally:
        E.measurements = original


def test_truncation_reports_the_total():
    act = evidence._activity(PANEL)
    tid = PANEL.chembl_ids["JAK1"]
    counts = act[act["target_chembl_id"] == tid].groupby("inchikey").size()
    key = counts[counts > evidence.MEASUREMENT_LIMIT].index[0]
    rows, total = evidence.measurements(key, tid, PANEL)
    assert len(rows) == evidence.MEASUREMENT_LIMIT
    assert total > evidence.MEASUREMENT_LIMIT
```

- [ ] **Step 2: 테스트가 실패하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: FAIL — `AttributeError: module 'src.evidence' has no attribute 'evidence_release'`

- [ ] **Step 3: `src/evidence.py`에 위 함수들과 `_activity`를 구현한다**

구현 메모:
- `_activity(panel)`는 `panel.root / "assets" / "evidence"`에서 `activity.parquet`를 읽고
  `assay.parquet`의 `assay_chembl_id`·`assay_type`을 왼쪽 조인한다. `panel_data`의 기존
  관례와 같은 경로 계산이다. `functools.lru_cache`로 한 번만 읽는다.
- `measurements`는 `(inchikey, target_chembl_id)`로 거르고 `document_year` 내림차순(결측은
  마지막) 정렬 후 `limit`개를 취한다. 반환은 `(잘린 행들, 자르기 전 전체 개수)`.
- `format_value`는 `relation`이 있으면 `f"{relation} {value:g} {units}"`, 없으면
  `f"(relation not reported) {value:g} {units}"`. `units`가 결측이면 `"(units not reported)"`.
  **어떤 경우에도 단위를 환산하지 않는다.**
- `evidence_release`는 `manifest.json`의 `sources` 리스트를 `", "`로 잇는다.
- `neighbours(...)`가 각 이웃에 대해 `measurements(...)`를 호출해 채운다. **모든** 이웃의
  `total_measurements`가 0이면 `IsoformEvidence.unavailable = UNAVAILABLE_NO_ROWS`로 둔다
  (설계 §5b 스케치의 "JAK3 근거 없음" 줄). 일부만 0이면 그 이웃만 빈 행 목록으로 둔다.

- [ ] **Step 4: 테스트가 통과하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: PASS (14 passed)

- [ ] **Step 5: 커밋**

```bash
git add tests/test_evidence_card.py src/evidence.py
git commit -m "Carry every measurement's relation, units, assay type and source"
```

---

### Task 3: 회상 판정 — InChIKey, 지문 아님

**Files:**
- Modify: `src/evidence.py`
- Modify: `tests/test_evidence_card.py`

**Interfaces:**
- Consumes: Task 1–2의 전부
- Produces:
  ```python
  @dataclass(frozen=True)
  class Recall:
      inchikey: str
      isoforms: tuple[str, ...]                               # 그 분자를 담은 학습셋들
      measurements: dict[str, tuple[Measurement, ...]]        # 아이소폼 -> 그 타깃의 측정 행
      totals: dict[str, int]
      mirror_image_isoforms: tuple[str, ...]                  # 지문 1.000이되 InChIKey 불일치

  def recall(smiles: str, panel: PanelSpec) -> Recall | None
  ```

- [ ] **Step 1: 실패하는 테스트를 쓴다** — `tests/test_evidence_card.py`에 추가

```python
# TRAIN_SMI의 거울상. 동일 Morgan 지문(유사도 1.000), 다른 InChIKey, 학습셋에 없음.
MIRROR_SMI = "Cc1[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c(C)c1C(=O)NC[C@@H](O)CN1CCOCC1"


def test_recall_fires_for_a_training_molecule():
    r = evidence.recall(TRAIN_SMI, PANEL)
    assert r is not None
    assert "JAK1" in r.isoforms
    assert r.measurements["JAK1"]


def test_recall_does_not_fire_for_the_mirror_image():
    # 지문은 1.000이지만 InChIKey가 다르다. 배지가 붙으면 거울상이 동일 분자로 둔갑한다.
    from rdkit import Chem, DataStructs
    from src.applicability import _GEN
    fps = [_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in (TRAIN_SMI, MIRROR_SMI)]
    assert DataStructs.TanimotoSimilarity(*fps) == 1.0
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(TRAIN_SMI)) != \
           Chem.MolToInchiKey(Chem.MolFromSmiles(MIRROR_SMI))

    r = evidence.recall(MIRROR_SMI, PANEL)
    assert r is None or "JAK1" not in r.isoforms


def test_the_mirror_image_is_reported_as_chiral_blindness():
    r = evidence.recall(MIRROR_SMI, PANEL)
    assert r is not None
    assert "JAK1" in r.mirror_image_isoforms
    assert r.isoforms == () or "JAK1" not in r.isoforms


def test_recall_excludes_the_molecule_from_its_own_neighbours():
    key = evidence.recall(TRAIN_SMI, PANEL).inchikey
    ev = evidence.neighbours(TRAIN_SMI, "JAK1", PANEL, exclude_inchikey=key)
    assert len(ev.neighbours) == 3
    assert key not in {n.inchikey for n in ev.neighbours}
    assert all(n.similarity < 1.0 for n in ev.neighbours)
```

- [ ] **Step 2: 테스트가 실패하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: FAIL — `AttributeError: ... has no attribute 'recall'`

- [ ] **Step 3: `recall(smiles, panel)`를 구현한다**

구현 메모:
- 입력의 InChIKey를 계산하고, 아이소폼마다
  `build_isoform_dataset(panel, isoform)["smi"]`의 InChIKey 집합과 대조한다.
  이 집합은 `lru_cache`로 아이소폼당 한 번만 만든다 (아이소폼당 ~2 s).
- `mirror_image_isoforms`: 그 아이소폼의 최근접 유사도가 `>= 0.999`인데 InChIKey가
  학습셋에 **없는** 경우. 지문이 카이랄성을 보지 않는다는 직접 증거다.
- 어느 아이소폼에도 걸리지 않고 거울상도 아니면 `None`.
- 측정 행은 Task 2의 `measurements(key, panel.chembl_ids[isoform], panel)`로 채운다.

- [ ] **Step 4: 테스트가 통과하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: PASS (17 passed)

- [ ] **Step 5: 커밋**

```bash
git add tests/test_evidence_card.py src/evidence.py
git commit -m "Decide recall by InChIKey, and name the mirror image for what it is"
```

---

### Task 4: 카드 렌더

**Files:**
- Modify: `app.py`
- Modify: `tests/test_evidence_card.py`

**Interfaces:**
- Consumes: `src.evidence`의 공개 API 전부
- Produces: `render_evidence_card(smiles, panel, row) -> None` (`app.py`) ·
  `evidence_card_lines(smiles, panel) -> list[str]` (`src/evidence.py`) — 렌더할 줄들을
  문자열로 내는 순수 함수. Streamlit 없이 테스트할 수 있게 하려고 분리한다.

- [ ] **Step 1: 실패하는 테스트를 쓴다** — `tests/test_evidence_card.py`에 추가

```python
def test_card_lines_carry_the_release_and_the_no_pooling_notice():
    text = "\n".join(evidence.evidence_card_lines(TRAIN_SMI, PANEL))
    assert "chembl_37" in text
    assert "not averaged" in text or "not pooled" in text


def test_card_lines_cover_all_three_isoforms():
    text = "\n".join(evidence.evidence_card_lines(TRAIN_SMI, PANEL))
    for iso in PANEL.isoforms:
        assert iso in text


def test_card_lines_mark_recall_as_circular():
    text = "\n".join(evidence.evidence_card_lines(TRAIN_SMI, PANEL))
    assert "training set" in text
    assert "InChIKey" in text


def test_card_lines_name_the_training_label_apart_from_the_measurements():
    # 설계 §5a: assets/jak 의 pchembl 은 n_meas 개 측정을 합친 **집계 라벨**이고 증거 저장소의
    # 측정 행은 그 재료다. 집계 라벨을 "측정값"이라고 부르면 카드가 더 강해 보인다.
    text = "\n".join(evidence.evidence_card_lines(TRAIN_SMI, PANEL))
    assert "training label" in text
    assert "n=" in text                      # 집계에 몇 개가 들어갔는지 함께 찍는다


def test_card_lines_never_claim_accuracy():
    text = "\n".join(evidence.evidence_card_lines(TRAIN_SMI, PANEL)).lower()
    for banned in ("confirms", "validates", "accuracy", "agrees with the prediction"):
        assert banned not in text
```

- [ ] **Step 2: 테스트가 실패하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: FAIL — `has no attribute 'evidence_card_lines'`

- [ ] **Step 3: `evidence_card_lines(...)`를 구현하고 `app.py`에서 렌더한다**

- `evidence_card_lines`: 회상 블록 → 아이소폼 블록 3개 → 꼬리말(릴리스 · 오프라인 조회 ·
  타입 미평균 · 잘림 고지) 순서로 줄을 만든다. 설계 §5b의 레이아웃을 따르되 **영어**로.
- `app.py`: `interval_disclosure(("isoform",))` **직후**, `left/right` 2단 컬럼 블록이 끝난
  뒤 전폭에 `st.expander("What supports this prediction — measured values of the nearest "
  "training molecules", expanded=False)`를 두고 그 안에서 렌더한다.
  로딩은 `@st.cache_data`로 감싼다 (자산이 불변이므로 TTL 없음).
- 기존 `memorised` 블록(`app.py:824`)은 **한 글자도 바꾸지 않는다**.

- [ ] **Step 4: 테스트가 통과하는지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_evidence_card.py -q`
Expected: PASS (23 passed)

- [ ] **Step 5: 커밋**

```bash
git add tests/test_evidence_card.py src/evidence.py app.py
git commit -m "Show the evidence card under the isoform matrix"
```

---

### Task 5: G0와 스위트

**Files:**
- 없음 (검증만). 실패하면 그 Task로 돌아간다.

- [ ] **Step 1: `assets/` 가 안 바뀌었는지 확인한다**

Run: `git diff --stat origin/main..HEAD -- assets/`
Expected: 빈 출력

- [ ] **Step 2: 배포 경로 계약이 동일한지 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_production_path.py -q`
Expected: PASS

- [ ] **Step 3: 스위트 전체**

Run: `OMP_NUM_THREADS=1 python -m pytest -q -n 8`
Expected: 444 + 23 = **467 passed · 1 skipped · 0 failed**

- [ ] **Step 4: 앱이 실제로 뜨는지 본다**

Run: `streamlit run app.py --server.headless true` 로 띄우고 학습 분자 하나를 넣어 카드가
열리는지 확인한다. 테스트는 줄을 보지만 Streamlit 렌더를 보지 않는다.

---

### Task 6: 기록 갱신

**Files:**
- Modify: `docs/PLAN.md` · `docs/ROADMAP.md`

- [ ] **Step 1: `docs/PLAN.md`**

- §4 단계 목록의 `E1` 줄을 `[ ]` → `[x]`
- §1 진척표에 행 추가: `E1 근거 카드 · 2026-12-31 · src/evidence.py · tests/test_evidence_card.py ·
  scripts/evidence_card_audit.py` + 핵심 결과 한 줄
- **엔진 3의 상태 줄("화면이 안 쓴다")을 사실과 맞게 고친다**

- [ ] **Step 2: `docs/ROADMAP.md`**

- §0 엔진 3 표의 "앱은 NN 유사도만 보인다"를 갱신한다. **§ 번호는 고정이므로 절을 추가·이동하지
  않는다.**
- §12의 열린 질문 10(라이브 조회)은 **열린 채로 둔다** — E1 뒤 오너 판단이다.

- [ ] **Step 3: 새 문장이 수치를 주장하면 `red-team` 서브에이전트를 돌린다 (ROADMAP §11)**

이 Task가 쓰는 문장이 **커버리지·정확도·일치율을 주장하지 않는지** 먼저 확인한다. 주장하지
않으면 red-team은 필요 없다 (E1은 새 측정 0건이다). 주장하게 됐다면 그 문장이 잘못 쓰인
것이므로 문장을 고친다.

- [ ] **Step 4: 커밋**

```bash
git add docs/PLAN.md docs/ROADMAP.md
git commit -m "Record that the screen now reads the evidence store"
```

---

## 자체 점검 (계획 작성 뒤)

사양 각 절을 Task에 대응시켜 훑었고 빈 곳 둘을 찾아 같은 문서에 메웠다.

1. **`UNAVAILABLE_NO_ROWS`에 테스트가 없었다** — 상수는 §5c가 요구하는데 어떤 Task도 그 경로를
   밟지 않았다. 실제 데이터로는 재현이 어려우므로(학습 분자의 99.7 %가 자기 타깃에 행을 갖는다)
   조회를 비워 재현하는 테스트를 Task 2에 넣었다. **2026-12-31 정정:** "조건 자체는 실재한다 — 16 / 37 / 21 분자"라고 적었으나, 그 분자들은 모체 InChIKey로 조인하면 모두 자기 타깃에 행이 있다(설계 §2 정정). 오늘의 자산에서 이 빈 상태는 발동하지 않으며, 테스트가 조회를 비워 재현한다.
2. **집계 라벨과 측정 행의 구분에 테스트가 없었다** — 빌더 체크 결정 1(설계 §9)이 화면에
   드러나는지 아무도 확인하지 않았다. Task 4에 넣었다.

타입 일관성: `Neighbour.measurements`가 Task 1에서 전방 참조로 선언되고 Task 2가 `Measurement`를
정의한다 — 의도된 순서이고 Task 1의 Interfaces가 그렇게 적는다. `evidence.panel_data` ·
`evidence._activity`는 각각 Task 1 · Task 2의 구현 메모가 만든다.

테스트 수: 5 (T1) + 9 (T2) + 4 (T3) + 5 (T4) = 23.
