# L2 — 봉인 커밋이 없으면 학습이 거부한다 · 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 아이소폼 회귀기 학습이, 그 패널의 봉인 비결합 모집단이 git에 커밋돼 있을 때만 진행되게 한다 (G13①).

**Architecture:** `src/data/panel_data.py`에 가드 하나(`require_committed_seal`)와 그것이 쓰는 얇은 git 래퍼(`_seal_is_tracked`)를 두고, `src/models/isoform_regressor.py`의 `train_and_cache()`가 fit 전에 한 줄로 부른다. 가드는 **패널 이름**으로 저장소 자신의 `assets/<name>/sealed_negatives.parquet`를 보고, 그 파일이 git에 추적되고 있는지 묻는다. 새 게이트도 새 spec도 만들지 않는다 — G13①은 이미 서명돼 있고 이 작업은 집행만 한다.

**Tech Stack:** Python 3.13 · pandas · pytest. git은 `subprocess`로 부른다. 새 의존성 없음.

**Spec:** `docs/superpowers/specs/2027-01-01-seal-before-model-design.md` (2027-01-01 오너 승인)

## Global Constraints

- **G0 — 자산 불변.** `assets/` 아래에 아무것도 쓰지 않는다. 테스트도 쓰지 않는다 — `.claude/hooks/asset_freeze.py`가 편집기와 셸 양쪽에서 거부한다. `git diff --stat main..HEAD -- assets/`가 비어 있어야 한다.
- **새 측정 0건.** 어떤 모집단도 채점하지 않는다. 봉인 파일을 **읽지도** 않는다 — 가드는 존재와 추적 여부만 묻는다.
- **봉인을 만들지 않는다.** 어떤 타깃의 봉인도 이 작업에서 생기지 않는다.
- **우회로 금지.** `skip_seal_check`·`force`·환경변수 같은 우회 인자를 만들지 않는다. 우회로가 있는 게이트는 게이트가 아니다.
- **JAK은 학습돼야 한다.** JAK의 봉인은 커밋돼 있다. JAK이 거부되면 게이트가 아니라 고장이다.
- **PI3K는 거부돼야 한다.** `assets/pi3k/`에 `sealed_negatives.parquet`가 없다. 통과시키면 게이트가 JAK 전용 연극이 된다.
- 봉인 파일 이름은 `sealed_negatives.parquet`, 그것을 쓰는 스크립트는 `scripts/funnel_falsification_audit.py`. (`src/data/overlap.py:74-77`이 `seal_measured_negatives.py`로 잘못 적고 있다 — 기존 코드라 **손대지 않는다**, CLAUDE.md §3.)
- 라이브러리 코드이므로 `SystemExit`가 아니라 이름 있는 예외를 던진다.
- `binder_gate.py` · `property_models.py`에는 이번에 가드를 달지 않는다 (설계의 판단 1).
- ROADMAP에 **절을 추가·이동·재번호 하지 않는다** — STATE와 코드가 이 번호들을 인용한다.
- 문서 분담: `PLAN.md` = 진척 · `ROADMAP.md` = 제약/게이트 · `STATE.md` = 측정값. PLAN에 수치를 적지 않고 절을 가리킨다.

## 설계에서 바뀐 것 하나 (구현 중 발견)

설계는 가드가 `panel.data_bundled`(= `panel.root / "assets" / name`)를 본다고 적었다. **그대로 하면 스위트가 깨진다**: `tests/test_isoform_regressor.py`의 다섯 테스트가 `dataclasses.replace(JAK, root=tmp_path)` 패널로 `train_and_cache`를 부르고, 그 tmp 트리에는 봉인이 없다(63 · 72 · 87 · 108행, 그리고 95행은 실제 root를 쓴다).

그래서 가드는 `panel.root`가 아니라 **저장소 자신의 트리**(`src/panels.py:31`의 `_ROOT`와 같은 위치)에서 `assets/<panel.name>/sealed_negatives.parquet`를 본다. 이것이 G13①에 더 충실하다 — 게이트는 *타깃*이 봉인됐는지를 묻는 것이지 어떤 디렉터리를 가리키고 있는지를 묻는 것이 아니다. 결과: tmp 트리의 JAK 패널은 통과하고(JAK은 봉인돼 있다), PI3K는 어떤 root로도 거부되며, 봉인 없는 새 패널도 거부된다.

## Review Focus

1. **추적되지만 작업 트리에 없는 봉인** (인덱스에는 있고 디스크에는 없음) — 존재 검사와 추적 검사의 순서가 결과를 바꾼다. 사람이 보게 되는 것은 둘 중 정확한 쪽이어야 한다. → Task 1
2. **`assets/` 아래에 디렉터리조차 없는 패널** (아직 아무것도 없는 새 타깃) — 봉인이 없다고 말해야 하고, 없는 디렉터리에서 터지면 안 된다. → Task 1
3. **git이 답하지 못하는 경우** (git 없음 · 저장소 아님 · 호출 실패) — 커밋됐음을 증명할 수 없으면 증명되지 않은 것이므로 거부다 (설계의 판단 2). → Task 1
4. **cwd 의존** — `git ls-files`를 테스트가 아닌 다른 디렉터리에서 돌려도 같은 답이 나와야 한다. → Task 1
5. **주입 경로도 거부된다** — `train_and_cache(..., data=frame)`(학습곡선 · LOTO · 1-NN 베이스라인)는 모델 캐시에 쓰지 않지만, 봉인 없는 타깃에서는 감사도 돌지 않는 것이 G13의 뜻이다. → Task 2

---

### Task 1: 가드와 그 거부

**Files:**
- Modify: `src/data/panel_data.py`
- Test: `tests/test_panel_data.py`

**Interfaces:**
- Consumes: `PanelSpec` (`src/panels.py`), `JAK` · `PI3K` (같은 모듈).
- Produces:
  - `class SealNotCommitted(RuntimeError)` — `src/data/panel_data.py`
  - `require_committed_seal(panel: PanelSpec) -> None` — 통과하면 아무것도 반환하지 않고, 아니면 `SealNotCommitted`를 던진다
  - `_seal_is_tracked(path: Path) -> bool` — git이 그 경로를 추적하면 True, 추적하지 않거나 **git이 답하지 못하면** False

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`tests/test_panel_data.py`에 추가한다. `monkeypatch`로 `_seal_is_tracked`를 바꾸는 것이 (i)존재 대 (ii)추적을 가르는 방법이다 — `assets/` 아래에 파일을 만들어 시험할 수는 없다 (G0).

```python
def test_a_committed_seal_satisfies_the_guard():
    jak.require_committed_seal(JAK)          # 던지지 않는다


def test_a_panel_without_a_seal_is_refused():
    with pytest.raises(jak.SealNotCommitted) as excinfo:
        jak.require_committed_seal(PI3K)
    message = str(excinfo.value)
    assert "pi3k" in message
    assert "funnel_falsification_audit.py" in message
    assert "G13" in message


def test_a_panel_with_no_assets_directory_at_all_is_refused():
    # 아직 아무것도 없는 새 타깃: 봉인이 없다고 말해야 하고 터지면 안 된다.
    nameless = dataclasses.replace(JAK, name="no-such-panel")
    with pytest.raises(jak.SealNotCommitted, match="no-such-panel"):
        jak.require_committed_seal(nameless)


def test_an_untracked_seal_is_refused_even_though_the_file_is_there(monkeypatch):
    # (i)이 아니라 (ii): 방금 쓰고 커밋하지 않은 봉인은 통과하지 못한다.
    monkeypatch.setattr(jak, "_seal_is_tracked", lambda path: False)
    with pytest.raises(jak.SealNotCommitted, match="커밋"):
        jak.require_committed_seal(JAK)


def test_a_tracked_seal_missing_from_the_working_tree_is_refused(monkeypatch):
    monkeypatch.setattr(jak, "_seal_is_tracked", lambda path: True)
    missing = dataclasses.replace(JAK, name="no-such-panel")
    with pytest.raises(jak.SealNotCommitted):
        jak.require_committed_seal(missing)


def test_the_guard_does_not_read_the_sealed_population(monkeypatch):
    # 새 측정 0건: 가드는 존재와 추적만 묻고 parquet을 열지 않는다.
    monkeypatch.setattr(jak.pd, "read_parquet",
                        lambda *a, **k: pytest.fail("the guard read the seal"))
    jak.require_committed_seal(JAK)


def test_git_that_cannot_answer_counts_as_not_tracked(monkeypatch, tmp_path):
    # git 없음 · 저장소 아님 · 호출 실패 → 증명할 수 없으면 증명되지 않은 것이다.
    monkeypatch.setattr(jak.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("git")))
    assert jak._seal_is_tracked(tmp_path / "sealed_negatives.parquet") is False
```

`dataclasses`와 `PI3K`는 이 파일이 이미 임포트하고 있다 (11행 · 77행). `subprocess`는 `panel_data`에 새로 들어온다.

- [ ] **Step 2: 실패를 눈으로 본다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_panel_data.py -k "seal or guard or tracked" -v`
Expected: FAIL — `AttributeError: module 'src.data.panel_data' has no attribute 'require_committed_seal'`

- [ ] **Step 3: `src/data/panel_data.py`에 셋을 구현한다**

`load_sealed_negatives` 바로 옆에 둔다 — 그 모듈이 이미 봉인 경로와 writer 이름을 쥐고 있어서 두 에러 메시지가 갈라지지 않는다.

- `SealNotCommitted(RuntimeError)` — docstring이 G13①을 인용한다.
- `_seal_is_tracked(path: Path) -> bool` — `git ls-files --error-unmatch <path>`를 **저장소 루트를 `cwd`로 지정해** 돌리고(cwd 의존을 없앤다), 종료코드 0만 True. `FileNotFoundError`·`CalledProcessError`·그 밖의 실패는 전부 False.
- `require_committed_seal(panel: PanelSpec) -> None` — 저장소 자신의 트리에서 `assets/<panel.name>/sealed_negatives.parquet`를 잡아, **먼저 존재**를 보고 **그다음 추적**을 본다. 어느 쪽이 실패했는지 메시지가 구분해서 말한다. 두 메시지 모두 패널 이름 · 경로 · `scripts/funnel_falsification_audit.py` · `G13①`을 담는다.

저장소 루트는 `src/panels.py:31`의 `_ROOT`와 같은 방식으로 잡는다 (`Path(__file__).resolve().parents[N]`); `panel.root`를 쓰지 않는다 — 이유는 위 "설계에서 바뀐 것".

- [ ] **Step 4: 통과를 확인한다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_panel_data.py -v`
Expected: PASS (기존 테스트 전부 + 새 7개)

- [ ] **Step 5: 커밋**

```bash
git add tests/test_panel_data.py src/data/panel_data.py
git commit -m "Refuse a panel whose sealed population is not committed"
```

---

### Task 2: 학습에 물리고 기록한다

**Files:**
- Modify: `src/models/isoform_regressor.py` · `docs/ROADMAP.md` · `docs/PLAN.md`
- Test: `tests/test_isoform_regressor.py`

**Interfaces:**
- Consumes: Task 1의 `panel_data.require_committed_seal(panel) -> None`과 `panel_data.SealNotCommitted`. `isoform_regressor`는 이미 `from ..data import panel_data`를 들고 있다 (28행).
- Produces: 없음 — 이것이 마지막 태스크다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_training_an_unsealed_panel_refuses(tmp_path):
    panel = dataclasses.replace(PI3K, root=tmp_path)
    with pytest.raises(panel_data.SealNotCommitted):
        ir.train_and_cache(panel, "PIK3CD", use_cache=False)


def test_an_injected_run_is_refused_too(tmp_path):
    # 학습곡선 · LOTO · 1-NN 베이스라인도 같은 거부를 받는다 (G13③).
    frame = pd.DataFrame({"smi": ["CCO", "c1ccccc1"], "pchembl": [6.0, 7.0]})
    panel = dataclasses.replace(PI3K, root=tmp_path)
    with pytest.raises(panel_data.SealNotCommitted):
        ir.train_and_cache(panel, "PIK3CD", use_cache=False, data=frame)


def test_the_refusal_comes_before_any_data_is_built(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_data, "build_isoform_dataset",
                        lambda *a, **k: pytest.fail("built data before refusing"))
    panel = dataclasses.replace(PI3K, root=tmp_path)
    with pytest.raises(panel_data.SealNotCommitted):
        ir.train_and_cache(panel, "PIK3CD", use_cache=False)
```

`PI3K`를 쓰는 이유: 실제로 봉인이 없는 패널이고, 거부가 네트워크보다 먼저 일어나므로 ChEMBL에 닿지 않는다.

- [ ] **Step 2: 실패를 눈으로 본다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_isoform_regressor.py -k "unsealed or injected_run_is_refused or before_any_data" -v`
Expected: FAIL — 거부가 없으므로 `SealNotCommitted`가 나오지 않는다 (데이터 빌드로 들어가거나 네트워크를 친다)

- [ ] **Step 3: `train_and_cache()`가 가드를 부르게 한다**

`src/models/isoform_regressor.py:149`의 `train_and_cache` 본문 **첫 줄**에 `panel_data.require_committed_seal(panel)`를 둔다 — 캐시 조회보다도, `injected` 판정보다도 앞이다. 주입 여부로 갈라지지 않는다.

- [ ] **Step 4: 통과를 확인하고 JAK이 멀쩡한지 본다**

Run: `OMP_NUM_THREADS=1 python -m pytest tests/test_isoform_regressor.py -v`
Expected: PASS — 새 3개, 그리고 `root=tmp_path`로 JAK을 학습하는 기존 네 개(63 · 72 · 87 · 108행)와 커밋된 모델을 읽는 95행이 전부 그대로 통과한다. 하나라도 거부되면 가드가 `panel.root`를 보고 있다는 뜻이다.

- [ ] **Step 5: 문서에 기록한다**

- `docs/ROADMAP.md:495`의 *"G13의 ①은 특히 '봉인 전에 모델이 없다'를 코드로 검사해야 한다 — 지금은 규율뿐이다"*를 이제 코드가 검사한다는 사실로 갱신한다. **그 줄만.** 절을 추가·이동·재번호 하지 않는다.
- `docs/PLAN.md`의 L2 체크박스를 `[x]`로, §1 진척 표에 한 행. 산출물과 핵심 결과만 적고 수치는 절을 가리킨다 (L3 행과 같은 형식).

- [ ] **Step 6: 전체 스위트**

Run: `OMP_NUM_THREADS=1 python -m pytest -q -n 8 -rs`
Expected: 실패 0. 직전 기준선은 530 passed · 1 skipped(`tests/test_pubchem_name.py:70`, PubChem 503 가드)이고, 이 계획이 테스트 10개를 더한다. 실제 수치를 적고 기대치에 맞추지 않는다.

- [ ] **Step 7: G0 확인**

Run: `git diff --stat main..HEAD -- assets/`
Expected: 빈 출력

- [ ] **Step 8: 커밋**

```bash
git add tests/test_isoform_regressor.py src/models/isoform_regressor.py docs/ROADMAP.md docs/PLAN.md
git commit -m "Make training ask whether the target was sealed first"
```

---

## Self-Review

**Spec coverage.** 목표 셋 → Task 1(가드가 git 추적만 통과시킨다) · Task 2(학습이 부른다, 거부가 스크립트 안에 산다) · 양방향 테스트(Task 1의 JAK/PI3K, Task 2의 기존 네 테스트 생존). 비목표(새 게이트·spec 없음 / 봉인 안 만듦 / G0 / 새 측정 0건 / `binder_gate`·`property_models` 제외)는 Global Constraints에 문자 그대로 들어갔고, 그중 둘은 테스트로도 고정된다 — `test_the_guard_does_not_read_the_sealed_population`과 Step 7. 반목표 셋 → JAK 생존은 Task 2 Step 4, PI3K 거부는 Task 1·2 양쪽, 우회 인자 금지는 제약에 있고 시그니처에 그런 인자가 없다.

**Step scan.** 결정하지 않는 줄 없음. `require_committed_seal`의 본문은 쓰지 않았다 — 시그니처와 일곱 테스트가 한 가지만 쓰게 만든다. 정한 것은 구현자가 혼자 고를 수 없는 것들뿐이다: 모듈 위치, 존재→추적 순서, `cwd` 지정, 호출 지점이 본문 첫 줄이라는 것, 루트를 `panel.root`가 아니라 `_ROOT` 방식으로 잡는다는 것.

**Type consistency.** `SealNotCommitted` · `require_committed_seal` · `_seal_is_tracked` 세 이름이 두 태스크에서 같고, Task 2는 `panel_data.` 접두로만 부른다. `PanelSpec` · `JAK` · `PI3K`는 기존 이름 그대로.

**Review Focus.** 다섯 줄 모두 소유 태스크의 테스트에 있다 — 1·2·3·4 → Task 1, 5 → Task 2.

**Proportion.** 설계 89줄, 계획은 그보다 조금 길다. 코드 블록은 테스트(단언이 곧 사양)와 커밋 명령뿐이고 구현 본문은 한 줄도 없다.
