# L3 — 등급을 JAK 3 아이소폼에 적용 (Implementation Plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 단일 분자 화면의 아이소폼 셀마다 `covered` / `evidence_beside` / `insufficient`
등급을 붙이고, 등급이 구간 표시와 숫자 표시를 결정하게 한다.

**Architecture:** 순수 모듈 `src/verdict.py`가 서명된 상수(아이소폼 3행 + band 커버리지
12값 + L)와 판정 함수를 들고, `app.py`는 그 결과를 아이소폼 매트릭스에 한 열로 렌더한다.
새 측정도 새 게이트도 없다 — `covered`는 G13·G14·G18의 재배열이고 수치는 STATE §18d·§20d에서
문자 그대로 베껴 온다. 2층 구조: 1층 아이소폼 등급(상수)이 상한, 2층은 `nn_sim`이 앉은 band의
커버리지로 **강등만** 한다.

**Tech Stack:** Python 3 · pandas · Streamlit · pytest (기존 그대로. 새 의존성 없음)

**Spec:** `docs/superpowers/specs/2026-12-31-verdict-and-stop-condition.md` (2026-12-31 오너 서명)

## Global Constraints

- 등급 어휘는 정확히 `covered` / `evidence_beside` / `insufficient` 셋. 넷째를 만들지 않는다
- 판정 순서 고정: `insufficient` → `evidence_beside` → 남은 것이 `covered`. 기본값 `insufficient`
- **올림 경로 없음.** 아이소폼 등급이 셀의 상한이다. (a)를 통과하지 못한 아이소폼의 셀은
  어떤 `nn_sim`에서도 `covered`가 되지 않는다
- **`lookup_better`라는 이름을 쓰지 않는다** (코드·주석·화면·커밋 메시지·문서 어디에도)
- **"1-NN이 모델을 이긴다"를 쓰지 않는다** (§18f). 허용되는 유일한 형태:
  *"JAK3에서 모델이 룩업을 분명히 이기지는 못한다"* / 영문 화면에서는
  *"the model does not clearly beat a lookup on JAK3"*
- (a) 축 상수 — 서명 설계 결정 2 표에서 그대로: `JAK1` 모델 +4.5 % 통과 · `JAK2` 모델 +6.2 %
  통과 · `JAK3` 미통과(동일 조건 아님)
- (b) 축 상수 — STATE §18d 표 그대로, band 경계는 `conformal.SIM_BUCKETS`
  `((0.0,0.35),(0.35,0.45),(0.45,0.60),(0.60,1.01))`를 **재정의 없이 import**:

  | band | JAK1 | JAK2 | JAK3 |
  |---|---|---|---|
  | [0.00,0.35) | 0.662 | 0.524 | 0.629 |
  | [0.35,0.45) | 0.637 | 0.590 | 0.386 |
  | [0.45,0.60) | 0.675 | 0.738 | 0.524 |
  | [0.60,1.01) | 0.778 | 0.699 | 0.672 |

- **L = 0.60.** 역할은 구간 표시 여부뿐 — 숫자를 막지 않고 아이소폼 등급을 내리지 않는다
- **이 표는 `app.py`에 넣지 않는다.** `tests/test_interval_disclosure.py::test_app_carries_no_reconstruction_figures`
  가 app.py에서 `"0.78"`을 금지하는데 JAK1 고유사도 band가 0.778이다. 상수는 `src/verdict.py`에만 산다
- **G0 — 자산 불변.** `assets/` 아래에 아무것도 쓰지 않는다. 모델·지문·구간 폭·AD 경계 불변
- **봉인 모집단을 새로 채점하지 않는다.** Task 2의 봉인 조회는 단일 분자의 (InChIKey, 아이소폼)
  **멤버십 읽기**이지 모집단 채점이 아니다 — 예산 단위("봉인 모집단을 채점하는 스크립트 실행 1회")에
  해당하지 않는다
- gap(선택성)에는 등급을 붙이지 않는다 (오너 결정 2026-12-31). gap 구간·공시·타일은 그대로 둔다

## Review Focus

1. **RDKit이 파싱 못 하는 SMILES** — `evidence.neighbours`가 빈 이웃을 돌려준다. 등급은
   `insufficient`여야 하고 `covered`로 떨어지면 안 된다 (Task 2)
2. **band 경계값과 상단 끝** — `nn_sim`이 정확히 0.35 · 0.45 · 0.60 · 1.0일 때 어느 band에
   앉는가. `SIM_BUCKETS`의 반열림 규약을 그대로 따라야 한다 (Task 1)
3. **`nn_sim`이 NaN 또는 범위 밖** — 기본값 `insufficient`. 어떤 경로로도 `covered`가 되지 않는다 (Task 1)
4. **학습셋 분자이면서 봉인 음성인 셀** — `nn_sim` 1.000이어도 판정 순서상 `insufficient`가
   이긴다. 암기 배지가 등급을 올리지 않는다 (Task 2)
5. **상수 표에 없는 아이소폼 이름** (PI3K 패널이 이 코드에 닿을 때) — `insufficient`,
   절대 `covered` 아님. L의 합격선을 JAK으로 잡지 않는다는 규칙의 코드 쪽 대응 (Task 1)

---

## File Structure

| 파일 | 책임 |
|---|---|
| `src/verdict.py` (신규) | 서명된 상수 3개(1층 표 · band 표 · L)와 순수 판정 함수. Streamlit 없음 |
| `src/data/panel_data.py` (수정) | `load_sealed_negatives(panel)` 한 함수 추가 — 패널별 데이터셋의 기존 거처 |
| `app.py` (수정) | `render_single`에 등급 열 · 숫자/구간 억제 · 근거 카드 노출 |
| `tests/test_verdict.py` (신규) | 판정 핵심과 어댑터 |
| `tests/test_app_smoke.py` (수정) | 렌더 경로가 세 등급에서 깨지지 않는다 |
| `docs/PLAN.md` (수정) | L3 `[x]` · 진행 표 행 · 1.5단계 상태 줄 |

---

### Task 1: 판정 핵심 — 상수와 순수 함수

**Files:**
- Create: `src/verdict.py`
- Test: `tests/test_verdict.py`

**Interfaces:**
- Consumes: `src.conformal.SIM_BUCKETS`
- Produces:
  - `COVERED = "covered"` · `EVIDENCE_BESIDE = "evidence_beside"` · `INSUFFICIENT = "insufficient"`
  - `L = 0.60`
  - `BEATS_LOOKUP: dict[str, bool]` — 1층, 3행
  - `BAND_COVERAGE: dict[str, tuple[float, float, float, float]]` — §18d 12값
  - `band_coverage(isoform: str, nn_sim: float) -> float | None`
  - `grade(isoform: str, nn_sim: float, *, has_evidence: bool, refuted_by_seal: bool) -> str`
  - `shows_interval(grade: str) -> bool`

- [ ] **Step 1: Write the failing tests**

```python
import math
import pytest
from src import verdict


def test_vocabulary_is_exactly_three():
    assert {verdict.COVERED, verdict.EVIDENCE_BESIDE, verdict.INSUFFICIENT} == {
        "covered", "evidence_beside", "insufficient"}


def test_isoform_table_matches_the_signed_design():
    assert verdict.BEATS_LOOKUP == {"JAK1": True, "JAK2": True, "JAK3": False}


def test_band_coverage_table_matches_state_18d():
    assert verdict.BAND_COVERAGE == {
        "JAK1": (0.662, 0.637, 0.675, 0.778),
        "JAK2": (0.524, 0.590, 0.738, 0.699),
        "JAK3": (0.629, 0.386, 0.524, 0.672)}


@pytest.mark.parametrize("nn_sim,expected", [
    (0.00, 0.629), (0.349, 0.629),          # [0.00,0.35)
    (0.35, 0.386), (0.449, 0.386),          # [0.35,0.45)  — boundary belongs upward
    (0.45, 0.524), (0.599, 0.524),          # [0.45,0.60)
    (0.60, 0.672), (1.00, 0.672),           # [0.60,1.01)
])
def test_band_boundaries_follow_sim_buckets(nn_sim, expected):
    assert verdict.band_coverage("JAK3", nn_sim) == expected


@pytest.mark.parametrize("nn_sim", [float("nan"), -0.1, 1.5])
def test_band_coverage_is_none_outside_the_buckets(nn_sim):
    assert verdict.band_coverage("JAK3", nn_sim) is None


def test_default_is_insufficient_without_evidence():
    assert verdict.grade("JAK1", 0.95, has_evidence=False,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_sealed_negative_refutation_is_insufficient_even_when_memorised():
    """Review Focus 4 — the fixed order puts insufficient first."""
    assert verdict.grade("JAK1", 1.0, has_evidence=True,
                         refuted_by_seal=True) == verdict.INSUFFICIENT


def test_nan_similarity_never_reaches_covered():
    """Review Focus 3."""
    assert verdict.grade("JAK1", float("nan"), has_evidence=True,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_unknown_isoform_never_reaches_covered():
    """Review Focus 5 — the constants are JAK-only by design."""
    assert verdict.grade("PI3Kalpha", 0.95, has_evidence=True,
                         refuted_by_seal=False) == verdict.INSUFFICIENT


def test_jak3_has_no_promotion_path():
    """No nn_sim lifts a cell above its isoform grade."""
    for nn_sim in (0.0, 0.2, 0.35, 0.5, 0.62, 0.9, 1.0):
        assert verdict.grade("JAK3", nn_sim, has_evidence=True,
                             refuted_by_seal=False) == verdict.EVIDENCE_BESIDE


@pytest.mark.parametrize("isoform,nn_sim,expected", [
    ("JAK1", 0.10, "covered"),           # 0.662 >= L
    ("JAK1", 0.40, "covered"),           # 0.637 >= L
    ("JAK2", 0.10, "evidence_beside"),   # 0.524 < L
    ("JAK2", 0.40, "evidence_beside"),   # 0.590 < L
    ("JAK2", 0.50, "covered"),           # 0.738 >= L
    ("JAK2", 0.80, "covered"),           # 0.699 >= L
])
def test_l_suppresses_exactly_the_designed_bands(isoform, nn_sim, expected):
    assert verdict.grade(isoform, nn_sim, has_evidence=True,
                         refuted_by_seal=False) == expected


def test_l_suppression_set_matches_the_design_table():
    """DoD: JAK1 none / JAK2 two / JAK3 two — on the (b) axis alone.

    This is the table in the signed design §결정 2. It is separate from the grade:
    JAK3 shows no interval in any band because it fails (a), and these two bands
    are the ones *L* suppresses. Asserting it here keeps the design's own table
    checkable without claiming JAK3 ever shows an interval.
    """
    suppressed = {iso: tuple(i for i, cov in enumerate(cells) if cov < verdict.L)
                  for iso, cells in verdict.BAND_COVERAGE.items()}
    assert suppressed == {"JAK1": (), "JAK2": (0, 1), "JAK3": (1, 2)}


def test_interval_is_shown_only_for_covered():
    assert verdict.shows_interval(verdict.COVERED)
    assert not verdict.shows_interval(verdict.EVIDENCE_BESIDE)
    assert not verdict.shows_interval(verdict.INSUFFICIENT)


def test_module_never_says_the_lookup_wins():
    from pathlib import Path
    text = Path(verdict.__file__).read_text(encoding="utf-8")
    assert "lookup_better" not in text
    for banned in ("1-NN이 모델을 이긴다", "beats the model", "lookup wins"):
        assert banned not in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_verdict.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.verdict'`

- [ ] **Step 3: Implement `src/verdict.py`**

모듈 docstring은 (a)/(b) 두 축이 왜 독립인지와 올림 경로가 없다는 것을 적고, 각 상수 옆에
출처 절을 적는다(`BEATS_LOOKUP` → G18① · STATE §20d, `BAND_COVERAGE` → G14 · STATE §18d,
`L` → 서명 설계 결정 2). `band_coverage`는 `conformal.SIM_BUCKETS`를 순회해
`lo <= nn_sim < hi`인 첫 band의 인덱스를 쓰고, 알 수 없는 아이소폼이나 어느 band에도 들지
않는 값(NaN 포함)에는 `None`을 돌려준다. `grade`의 본문은 고정된 순서 그대로:

```python
if refuted_by_seal:
    return INSUFFICIENT
if not has_evidence:
    return INSUFFICIENT
cov = band_coverage(isoform, nn_sim)
if cov is None:
    return INSUFFICIENT
if not BEATS_LOOKUP.get(isoform, False) or cov < L:
    return EVIDENCE_BESIDE
return COVERED
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_verdict.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/verdict.py tests/test_verdict.py
git commit -m "Grade a cell from the signed isoform table and its similarity band"
```

---

### Task 2: 셀 입력 어댑터 — 근거 유무와 봉인 반증

**Files:**
- Modify: `src/verdict.py`, `src/data/panel_data.py`
- Test: `tests/test_verdict.py`

**Interfaces:**
- Consumes: Task 1의 `grade`; `src.evidence.neighbours`; `src.standardize.inchikey_of`;
  `src.panels.PanelSpec`
- Produces:
  - `panel_data.load_sealed_negatives(panel: PanelSpec) -> pd.DataFrame`
    — `assets/<panel>/sealed_negatives.parquet` 그대로, 열 `inchikey, isoform, pchembl_upper, smi`
  - `verdict.CellVerdict` — 필드 `isoform: str`, `grade: str`, `reason: str | None`,
    `coverage: float | None`, `show_interval: bool`
  - `verdict.REASON_NO_EVIDENCE = "no_similar_training_molecule"` ·
    `verdict.REASON_SEALED_NEGATIVE = "refuted_by_sealed_negative"`
  - `verdict.grade_isoforms(smiles: str, nn_sims: dict[str, float], panel: PanelSpec)
    -> dict[str, CellVerdict]`

- [ ] **Step 1: Write the failing tests**

```python
def test_sealed_negatives_loads_with_isoform_rows():
    from src.data.panel_data import load_sealed_negatives
    from src.panels import JAK
    frame = load_sealed_negatives(JAK)
    assert {"inchikey", "isoform", "pchembl_upper"} <= set(frame.columns)
    assert len(frame) > 0


def test_unparsable_smiles_is_insufficient_for_every_isoform():
    """Review Focus 1."""
    from src.panels import JAK
    out = verdict.grade_isoforms("not-a-smiles", {"JAK1": 0.9, "JAK2": 0.9, "JAK3": 0.9}, JAK)
    assert {c.grade for c in out.values()} == {verdict.INSUFFICIENT}
    assert {c.reason for c in out.values()} == {verdict.REASON_NO_EVIDENCE}


def test_a_sealed_negative_molecule_is_refuted_on_its_sealed_isoform():
    from src.data.panel_data import load_sealed_negatives
    from src.panels import JAK
    row = load_sealed_negatives(JAK).iloc[0]
    out = verdict.grade_isoforms(row["smi"], {i: 0.9 for i in JAK.isoforms}, JAK)
    cell = out[row["isoform"]]
    assert cell.grade == verdict.INSUFFICIENT
    assert cell.reason == verdict.REASON_SEALED_NEGATIVE


RUXOLITINIB = "CC[C@@H](CC#N)n1cc(-c2ncnc3[nH]ccc23)cn1"   # tests/test_app_smoke.py's probe


def test_a_training_set_molecule_grades_per_isoform():
    """nn_sim 1.000 sits in [0.60,1.01): JAK1 0.778 and JAK2 0.699 clear L, JAK3
    fails (a). No reason code, because none of the three is insufficient."""
    from src.panels import JAK
    out = verdict.grade_isoforms(RUXOLITINIB, {i: 1.0 for i in JAK.isoforms}, JAK)
    assert {i: c.grade for i, c in out.items()} == {
        "JAK1": verdict.COVERED, "JAK2": verdict.COVERED,
        "JAK3": verdict.EVIDENCE_BESIDE}
    assert all(c.reason is None for c in out.values())


def test_show_interval_tracks_the_grade():
    from src.panels import JAK
    out = verdict.grade_isoforms(RUXOLITINIB, {i: 1.0 for i in JAK.isoforms}, JAK)
    assert {i: c.show_interval for i, c in out.items()} == {
        "JAK1": True, "JAK2": True, "JAK3": False}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_verdict.py -q`
Expected: FAIL — `AttributeError: module 'src.verdict' has no attribute 'grade_isoforms'`

- [ ] **Step 3: Implement the adapter**

`panel_data.load_sealed_negatives`는 같은 파일의 `load_measured_negatives`와 같은 모양으로
`panel.data_bundled / "sealed_negatives.parquet"`를 읽고, 없으면 `FileNotFoundError`에 어떤
스크립트가 쓰는지 적는다. 읽기 전용 — 쓰기 경로를 만들지 않는다.

`verdict.grade_isoforms`는 아이소폼마다 ① `evidence.neighbours(smiles, isoform, panel)`의
결과에 이웃이 하나라도 있는지로 `has_evidence`를 정하고, ② `inchikey_of(smiles)`가
`load_sealed_negatives(panel)`의 그 아이소폼 행에 있으면 `refuted_by_seal`로 두고,
③ Task 1의 `grade`를 불러 `CellVerdict`를 만든다. 사유 코드는 `insufficient`에만 붙이고,
봉인 반증이 근거 없음보다 앞선다(판정 순서와 같다). 봉인 파일이 없는 패널에서는
`refuted_by_seal`을 False로 두고 조용히 진행한다 — 봉인 부재는 반증이 아니다.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_verdict.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/verdict.py src/data/panel_data.py tests/test_verdict.py
git commit -m "Read a cell's evidence and sealed-negative status for its grade"
```

---

### Task 3: 단일 분자 화면 — 등급 열, 숫자 억제, 구간 억제

**Files:**
- Modify: `app.py`
- Test: `tests/test_app_smoke.py`, `tests/test_verdict.py`

**Interfaces:**
- Consumes: Task 2의 `verdict.grade_isoforms` · `CellVerdict`
- Produces: `app._verdicts(smiles, panel_name, nn_sims)` — `@st.cache_data`로 감싼 호출.
  `_evidence_card`와 같은 이유로 패널은 **이름**으로 받는다

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_verdict.py — app.py에 대한 문자열 트립와이어
def test_app_never_names_the_rejected_vocabulary():
    from pathlib import Path
    app = Path(__file__).resolve().parent.parent / "app.py"
    text = app.read_text(encoding="utf-8")
    assert "lookup_better" not in text
    for banned in ("beats the model", "lookup wins", "1-NN beats"):
        assert banned not in text


def test_app_holds_no_coverage_constants():
    """Global Constraints — the §18d figures live in src/verdict.py only."""
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    for fig in ("0.662", "0.637", "0.524", "0.590", "0.386", "0.738", "0.672", "0.699"):
        assert fig not in text, fig
```

```python
# tests/test_app_smoke.py — 기존 _app() / RUXOLITINIB 헬퍼를 그대로 쓴다
def test_single_molecule_mode_grades_every_isoform_cell():
    """Ruxolitinib is in the training set, so nn_sim is 1.000 on all three:
    JAK1 and JAK2 land `covered`, JAK3 `evidence_beside` (it fails (a))."""
    at = _app()
    at.sidebar.segmented_control[0].set_value("Single molecule").run()
    at.sidebar.text_input[0].set_value(RUXOLITINIB)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    grades = at.dataframe[0].value["verdict"].tolist()
    assert grades == ["covered", "covered", "evidence_beside"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_verdict.py tests/test_app_smoke.py -q`
Expected: FAIL — 등급 어휘가 화면에 없다

- [ ] **Step 3: Implement the render changes in `render_single`**

`app.py` 상단에 `_evidence_card`와 같은 꼴의 캐시 래퍼를 하나 더 두고, 아이소폼 매트릭스
(현재 `iso_df`, app.py:883 부근)를 다음대로 고친다:

1. `nn_sims = {i: float(row[f"nn_sim_{i}"]) for i in (TARGET, *OFFS)}`로 등급을 한 번 받는다
2. 열 `"verdict"`를 추가한다 — 값은 등급 문자열 그대로
3. `insufficient` 행은 `"pred pChEMBL"`과 CI 칸을 `"—"`로 두고, 사유 코드를 열
   `"why not"`에 적는다 (오너 결정: L3에서 숫자를 숨긴다)
4. `covered`가 아닌 행은 CI 칸을 `"—"`로 둔다. `"90% CI (scope below)"` 라벨과 그 아래
   `interval_disclosure(("isoform",))` 호출은 그대로 남긴다 —
   `test_every_scope_below_label_has_a_disclosure_below_it`가 그것을 지킨다
5. 매트릭스 바로 위 caption에 세 등급의 뜻을 한 줄씩 적는다. JAK3에 대한 허용 문구는
   *"the model does not clearly beat a lookup on JAK3 — not the same conditions
   (STATE §18f), so the cell shows its number beside the measured evidence and no interval"*
6. `pred {TARGET}` stat 타일(app.py:810 부근)은 TARGET 셀이 `insufficient`일 때 값을
   `"—"`로 바꾸고 설명에 사유 코드를 적는다
7. 근거 카드 expander(app.py:902)는 `evidence_beside`나 `insufficient`인 셀이 하나라도 있으면
   `expanded=True`로 연다 — 구간이 침묵하는 자리에 실측값을 놓는 것이 E1의 용도다
8. gap 타일·gap 구간·`interval_disclosure(("gap",))`는 **건드리지 않는다**

- [ ] **Step 4: Run the tests**

Run: `python -m pytest tests/test_verdict.py tests/test_app_smoke.py tests/test_interval_disclosure.py tests/test_evidence_card.py -q`
Expected: PASS

- [ ] **Step 5: 렌더된 화면을 직접 읽는다**

Run: `OMP_NUM_THREADS=1 streamlit run app.py --server.headless true` 로 띄우고 세 등급이
각각 어떻게 보이는지 직접 읽는다 (최소 3개 분자: 학습셋 분자 하나 · 저유사도 구조 하나 ·
봉인 음성 하나). 테스트가 통과해도 화면이 거짓말할 수 있다. 읽은 결과를 커밋 메시지가 아니라
완료 보고에 적는다.

- [ ] **Step 6: Commit**

```bash
git add app.py tests/test_app_smoke.py tests/test_verdict.py
git commit -m "Show each isoform cell's grade and let it govern the number and the interval"
```

---

### Task 4: 문서 — 진척만 갱신

**Files:**
- Modify: `docs/PLAN.md`

**Interfaces:** 없음 (문서 전용)

> 설계의 "서명 후 할 일" 중 PLAN §0 ②③④ 교체 · ROADMAP §12-13 · §12-14 닫음 ·
> §13 중단 조건 추가는 **de899ea에 이미 들어가 있다.** 확인만 하고 다시 쓰지 않는다.
> ROADMAP은 §12-13 행의 상태를 "닫힘 — 채택"에서 "닫힘 — 채택 · 2026-12-31 적용(L3)"으로
> 한 구절 늘리는 것 외에 손대지 않는다. **섹션 번호는 추가·이동하지 않는다.**

- [ ] **Step 1: G0 확인**

Run: `git diff --stat origin/main..HEAD -- assets/`
Expected: 빈 출력

- [ ] **Step 2: 전체 스위트**

Run: `OMP_NUM_THREADS=1 python -m pytest -q -n 8`
Expected: 기준선 489 passed · 1 skipped + 신규 테스트, 0 failed

- [ ] **Step 3: PLAN · ROADMAP 갱신**

`docs/PLAN.md`: L3 줄 `[ ]` → `[x]`, §1 진행 표에 L3 행 추가(날짜 2026-12-31, 무엇이 바뀌었는지
한 줄), §2 "지금 어디인가" 블록의 병목·빠진 조각 줄에서 "남은 것은 등급을 실제로 매기는
것(L3)"을 끝난 것으로 고치고 1.5단계 상태 줄을 갱신한다. 수치는 적지 않고 STATE 절을 가리킨다.
`docs/ROADMAP.md`: §12-13 행에 적용 사실 한 구절.

- [ ] **Step 4: Commit**

```bash
git add docs/PLAN.md docs/ROADMAP.md
git commit -m "Mark L3 done and point the plan at the graded screen"
```

---

## Self-Review

**Spec coverage.** 결정 1(2층 단방향 강등) → Task 1 `BEATS_LOOKUP` 상한 + `test_jak3_has_no_promotion_path`.
결정 2(어휘·정의·L) → Task 1 상수와 `test_l_suppresses_exactly_the_designed_bands`, Task 3 화면.
결정 3(봉인 예산) → **범위 밖** — 오너 결정 2026-12-31로 소급 집계는 별건으로 미뤘다.
결정 4(X = 0.05) → 측정이 없으므로 이 계획이 건드리지 않는다. 결정 5(소급) → 이미 문서에 있다.
"서명 후 할 일" → Task 4, 대부분 이미 완료됨을 확인만.

**Review Focus.** 다섯 줄 모두 소유 Task의 테스트에 들어가 있다 (1 → Task 2, 2·3·5 → Task 1,
4 → Task 1·2).

**미해결로 남기는 것.** `evidence.neighbours`가 세 아이소폼마다 데이터셋과 AD 레퍼런스를
읽으므로 단일 분자 렌더가 느려질 수 있다. 근거 카드가 이미 같은 호출을 하고 있어 새 비용은
아니지만, 캐시 래퍼를 `_evidence_card`와 같은 키 규약으로 두는 것이 Task 3의 전제다.
