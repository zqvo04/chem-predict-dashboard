# R3 구간 공시 수정 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** 사용자에게 보이는 모든 "90 %" 주장이 **어느 모집단에서 검증됐고 무엇이 미측정인지**를
함께 말하게 한다. 구간 폭도 모델도 자산도 바꾸지 않는다.

**Architecture:** 주장 문장과 근거 수치를 `src/conformal.py`의 모듈 상수 **네 개**에 모은다 —
객체(아이소폼 / gap)마다 *claim*(숫자 없는 짧은 문장, 앱용)과 *evidence*(수치·모집단·스크립트,
문서용) 하나씩. 앱은 claim만 렌더한다(오너 결정 ⓐ). 문서는 evidence를 복제하고 **테스트가 상수와의
일치를 단언한다.** 기존 오류 셋(README:288 · VALIDATION:680 · ROADMAP:58의 "0.460 → 0.889")도
같이 고친다.

**Tech Stack:** Python 3 · Streamlit · pytest. 새 의존성 없음.

**Spec:** `docs/superpowers/specs/2026-12-30-r3-interval-disclosure-design.md`

## Global Constraints

- **G0 — 배포 반폭 `q` · 모델 · 지문 · `assets/` 아래 파일은 바뀌지 않는다.** 이 계획은
  문자열과 테스트만 바꾼다.
- **반목표 1 — `0.54`–`0.69`를 배포 구간의 커버리지로 제시하지 않는다.** 그 수치는 하니스
  재구성의 것이다 (STATE §18f). **앱 표면에는 숫자를 싣지 않는다** (오너 결정 ⓐ).
- **반목표 5 — "보정은 2000–2020 화학"처럼 적지 않는다.** 배포 보정 경로에 연도 필터가 없어
  채점 대상 연도를 포함한다. 그것이 §18a의 35.8 %가 생긴 이유다.
- **G14 — 주변부 단독 금지.** evidence 상수가 주변부를 담으면 구간별도 담는다.
- **새 측정 0건.** 이 계획의 어떤 단계도 모델을 적합하거나 봉인 모집단을 채점하지 않는다.
- 인용하는 모든 수치는 `docs/STATE.md` · `docs/VALIDATION.md`에 **이미 적힌 문자열**이어야 한다.

## Review Focus

1. **새 "90 %" 표면이 나중에 추가되고 테스트가 못 잡는다** — Task 1의 테스트는 알려진 리터럴을
   열거하므로, 새로 쓴 라벨은 통과한다. → Task 2에 토큰 스캔 테스트를 둔다.
2. **문서 복제본이 상수에서 떠내려간다** — 누가 README를 직접 고치면 상수와 어긋난다.
   → Task 3에 일치 테스트.
3. **라벨 블록 주의문이 낡는다** — 배제 규칙은 오너의 열린 결정이고(§18g · §20f.9), 결정되면
   상수 문구가 틀려진다. → Task 1에서 주의문을 상수에 넣고 그 존재를 테스트로 고정.
4. **독자가 0.888–0.905를 전향 수치로 읽는다** — 한정어가 캡션에 있고 캡션은 건너뛰기 쉽다.
   → Task 3에서 README·VALIDATION의 **수치가 적힌 줄 자체**에 모집단을 붙인다.
5. **`conformal_alpha`에서 렌더되는 표면**(app 295 · 918)은 `DEFAULT_ALPHA`가 바뀌면 표시
   문구가 상수와 무관하게 바뀐다. → Task 2에서 그 둘도 claim을 함께 렌더하게 한다.

---

### Task 1: 공시 상수 넷과 그 근거 검사

**Files:**
- Modify: `src/conformal.py`
- Test: `tests/test_interval_disclosure.py` (create)

**Interfaces:**
- Produces: `ISOFORM_CLAIM: str` · `GAP_CLAIM: str` (숫자 없음, 앱용) ·
  `ISOFORM_EVIDENCE: str` · `GAP_EVIDENCE: str` (수치 포함, 문서용) —
  전부 `src/conformal.py` 모듈 상수.

- [ ] **Step 1: 실패하는 테스트를 쓴다** — `tests/test_interval_disclosure.py`

```python
def test_claims_carry_no_figures():
    """오너 결정 ⓐ: 앱이 읽는 문장에는 수치가 없다."""
    for claim in (conformal.ISOFORM_CLAIM, conformal.GAP_CLAIM):
        assert not re.search(r"\d\.\d", claim)

def test_isoform_evidence_states_the_population_and_what_is_unmeasured():
    e = conformal.ISOFORM_EVIDENCE
    assert "0.888" in e and "0.905" in e      # 검증된 수치
    assert "2021" in e                         # 보정이 채점 연도를 포함한다는 사실
    assert "35.8" in e                         # §18a 겹침
    assert "0.54" in e and "0.69" in e         # 재구성 수치
    assert "0.39" in e and "0.78" in e         # G14: 구간별 병기

def test_gap_evidence_says_it_was_never_scored_prospectively():
    assert "0.896" in conformal.GAP_EVIDENCE

def test_every_evidence_figure_exists_in_a_committed_document():
    """반목표: 근거 없이 서 있는 수치가 없다."""
    sources = "".join(Path(p).read_text(encoding="utf-8")
                      for p in ("docs/STATE.md", "docs/VALIDATION.md"))
    for e in (conformal.ISOFORM_EVIDENCE, conformal.GAP_EVIDENCE):
        for fig in re.findall(r"\d+\.\d+", e):
            assert fig in sources, fig

def test_evidence_carries_the_label_block_caveat():
    """Review Focus 3 — §18g의 ±5–7 포인트는 모든 인용 수치의 상한을 묶는다."""
    assert "블록" in conformal.ISOFORM_EVIDENCE
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider`
Expected: FAIL — `AttributeError: module 'src.conformal' has no attribute 'ISOFORM_CLAIM'`

- [ ] **Step 3: 네 상수를 `src/conformal.py`에 추가한다** (`DEFAULT_ALPHA` 바로 아래)

내용은 설계 §2 표의 자기 행을 넘지 않는다. 담아야 할 사실:

*`ISOFORM_CLAIM`* — 이 90 %는 **시간을 분리하지 않은 분할**(채점 대상 연도를 포함한 전 연도
스캐폴드 분할)에서 검증됐고, **새 화학에서도 유지되는지는 측정된 적이 없다.** 수치 없음.

*`ISOFORM_EVIDENCE`* — 주변부 0.888–0.905 (`conformal.evaluate_coverage`, 시드 0–4의 **재계산**
이지 배포 반폭이 아님) · 모집단은 2021–2025를 포함한 전 연도 스캐폴드 분할, cal⊥test는
`scaffold_split` 구조상 성립 · 배포 반폭의 보정셋이 봉인 eval fold와 **35.8 %(1,358/3,797)**
겹쳐(STATE §18a) **봉인 fold 전체로는 채점 불가**, 깨끗한 64.2 %는 §20f.11 예산 결정 대기 ·
같은 방법의 깨끗한 재구성은 2021–2025에서 **0.54–0.69**, 유사도 구간별 **0.39–0.78**
(STATE §18b · §20b · §20d) — **이것은 하니스 재구성의 수치이지 배포 구간의 수치가 아니다** ·
라벨 블록 하나가 커버리지를 ±5–7 포인트 움직이고 배제 규칙은 열린 오너 결정이다 (§18g · §20f.9).

*`GAP_CLAIM`* — gap 구간의 90 %는 **cross-measured 집합의 스캐폴드 분할**에서 검증됐고, 시간 컷을
넘는 전향적 타당성은 **한 번도 채점되지 않았다.** 수치 없음.

*`GAP_EVIDENCE`* — 주변부 0.896 · 출하 arm의 구간별 `[0.00,0.35)` 0.921 · `[0.35,0.45)` 1.000 ·
`[0.45,0.60)` 0.938 · `[0.60,1.00]` 0.889 (VALIDATION:670–673), **n ≥ 15 미만 칸은 빠지므로
"최악"은 "보고된 것 중 최악"** · 모집단은 cross-measured 집합(선택 편향 STATE §14) ·
**전향 미채점.**

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider`
Expected: PASS (5 passed)

- [ ] **Step 5: 커밋**

```bash
git add src/conformal.py tests/test_interval_disclosure.py
git commit -F <message file>
```

---

### Task 2: 앱 표면이 claim을 렌더한다 (숫자 없이)

**Files:**
- Modify: `app.py`
- Test: `tests/test_interval_disclosure.py`

**Interfaces:**
- Consumes: Task 1의 `ISOFORM_CLAIM` · `GAP_CLAIM`.
- Produces: `interval_disclosure(objects: tuple[str, ...]) -> None` in `app.py` —
  `leakage_notice(panel) -> None`(`app.py:129`)의 선례를 따라 부작용으로 렌더하는 함수.
  `objects`는 `("isoform",)` · `("gap",)` · `("isoform", "gap")` 중 하나.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
APP = Path("app.py").read_text(encoding="utf-8")

def test_no_bare_nominal_label_remains_in_the_app():
    """Review Focus 1 — 알려진 리터럴이 전부 한정된 형태로 바뀌었는가."""
    for bare in ('"90% CI"', '"gap 90% CI"', '"conformal 90%"'):
        assert bare not in APP

def test_each_object_kind_gets_a_disclosure_call():
    """Review Focus 1 · 5 — alpha에서 렌더되는 표면(295 · 918)도 포함된다."""
    for call in ('interval_disclosure(("gap",))',
                 'interval_disclosure(("isoform",))',
                 'interval_disclosure(("isoform", "gap"))'):
        assert call in APP

def test_app_carries_no_reconstruction_figures():
    """반목표 1의 트립와이어 (증명이 아니다 — 설계 §5 테스트 3)."""
    for fig in ("0.54", "0.69", "0.39", "0.78"):
        assert fig not in APP
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider -k app`
Expected: FAIL — `'"90% CI"' not in APP` 가 거짓

- [ ] **Step 3: `interval_disclosure`를 구현하고 표면 아홉 곳에 건다**

`st.caption`으로 렌더한다(`st.warning`은 §18a 수준의 누출 고지에 이미 쓰이므로 구분을 둔다).
라벨 리터럴은 한정 형태로 바꾼다 — 예: `"90% CI"` → `"90% CI (범위 ⓘ)"`. 거는 자리:
`app.py` 231 · 295 · 654 · 675–676 · 819 · 840 · 848 · 918 · 1013.
231 · 654 · 675–676 · 819 · 840은 `("gap",)`, 848은 `("isoform",)`,
295 · 918 · 1013은 `("isoform", "gap")`.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider`
Expected: PASS (8 passed)

- [ ] **Step 5: 앱이 임포트되는지 확인한다**

Run: `python -c "import ast,sys; ast.parse(open('app.py').read())" && python -c "import app"`
Expected: 오류 없음

- [ ] **Step 6: 커밋**

---

### Task 3: 문서가 evidence를 싣고, 기존 오류 셋을 고친다

**Files:**
- Modify: `README.md` · `docs/VALIDATION.md` · `docs/ROADMAP.md` · `src/conformal.py`
  (docstring 7 · 13 · 34) · `src/reliability.py` (docstring 7)
- Test: `tests/test_interval_disclosure.py`

**Interfaces:**
- Consumes: Task 1의 `ISOFORM_EVIDENCE` · `GAP_EVIDENCE`.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_the_bucket_claim_names_its_band():
    """기존 오류: 0.889는 숫자가 가장 낮은 구간이지 유사도가 가장 낮은 구간이 아니다."""
    for path in ("README.md", "docs/VALIDATION.md", "docs/ROADMAP.md"):
        text = Path(path).read_text(encoding="utf-8")
        assert "worst-similarity bucket" not in text
        assert "바닥 구간 커버리지가 0.460" not in text

def test_readme_states_the_population_on_the_line_that_carries_the_figure():
    """Review Focus 4 — 한정어가 캡션이 아니라 수치 줄에 있다."""
    row = next(l for l in Path("README.md").read_text(encoding="utf-8").splitlines()
               if "0.89" in l and "conformal" in l.lower())
    assert "2021" in row or "시간" in row or "time" in row.lower()

def test_docs_duplicate_matches_the_constant():
    """Review Focus 2 — 문서 복제본이 상수에서 떠내려가지 않는다."""
    v = Path("docs/VALIDATION.md").read_text(encoding="utf-8")
    for fig in ("0.888", "0.905", "35.8"):
        assert fig in v
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider -k "bucket or readme or duplicate"`
Expected: FAIL — `"worst-similarity bucket" not in text` 가 거짓 (README:288)

- [ ] **Step 3: 문서를 고친다**

① **기존 오류 셋**: README:288 · VALIDATION:680 · ROADMAP:58의 "worst-similarity bucket 0.889" ·
"0.460 → 0.889" · "바닥 구간 커버리지가 0.460 → 0.889로 올랐다"를, **대역을 이름으로 부르는**
문장으로 바꾼다 — 0.889는 `[0.60,1.00]`(고유사도)이고 저유사도 `[0.00,0.35)`는 0.921이며,
"0.460 → 0.889"는 flat arm의 저유사도와 scaled arm의 고유사도를 비교한 것이다.
② **수치 줄에 모집단을 붙인다**: README `:133 · 227 · 287 · 288 · 487 · 609`,
VALIDATION `:170–186`("**Gate 5 passed**" 틀 포함) · `:640–718` · `:765`, ROADMAP `:58`.
③ **docstring**: `src/conformal.py:7 · 13 · 34` · `src/reliability.py:7`.

- [ ] **Step 4: 통과를 확인한다**

Run: `python -m pytest tests/test_interval_disclosure.py -q -p no:cacheprovider`
Expected: PASS (11 passed)

- [ ] **Step 5: 커밋**

---

### Task 4: 계획서와 기록을 맞춘다

**Files:**
- Modify: `docs/PLAN.md` (§4의 R3 행 · `:283`) · `docs/STATE.md` (§20g에 포인터)

- [ ] **Step 1: `docs/PLAN.md` §4의 R3 행을 고친다**

"구간 업그레이드 — Mondrian · ACI"를 **"구간 공시 수정"** 으로 바꾸고, Mondrian이 오너 결정으로
닫혔음과 설계 문서 경로를 적는다. **ROADMAP의 절 번호는 움직이지 않는다.** `:283`의 행도 맞춘다.

- [ ] **Step 2: `docs/STATE.md` §20g에 포인터를 단다**

§20g의 결론("보정 연식으로는 못 산다")은 **고치지 않는다** — R3-0의 측정 기록이다. superseded된
것은 "따라서 Mondrian과 ACI로 간다"는 절 하나이므로, 그 아래에 설계 문서를 가리키는 한 줄을
더한다. 지우지 않는다.

- [ ] **Step 3: 전체 스위트**

Run: `rm -f data/jak/gap_distribution.npz && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests/ -q -p no:cacheprovider -n 8`
Expected: 444 passed · 1 skipped 에 이 계획의 새 테스트 11개를 더한 수, 신규 실패 0.
**스레드를 고정하지 않으면** OpenMP 과구독으로 스위트가 기어간다 (STATE §20a).

- [ ] **Step 4: 커밋**

---

## 완료 조건

- 사용자에게 보이는 표면에 한정어 없는 "90 %"가 없다.
- 앱에 재구성 수치가 없다 (오너 결정 ⓐ).
- evidence 상수의 모든 수치가 커밋된 문서에 존재한다.
- 기존 오류 셋이 고쳐졌고, 대역이 이름으로 불린다.
- 배포 `q` · 모델 · 자산이 바뀌지 않았다 — `git diff --stat -- assets/`가 비어 있다.
