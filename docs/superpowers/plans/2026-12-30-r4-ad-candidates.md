# R4 — AD/OOD 후보 비교 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 후보 여덟을 개발 분할에서 같은 거절률로 비교하고, 통과한 것이 있으면 하나만 봉인 fold에서 한 번 채점한다.

**Architecture:** 순수 함수는 `src/applicability_candidates.py`, 측정은 `scripts/ad_candidate_audit.py`. R1의 `src/reliability.py`를 재사용하고 **`src/applicability.py`는 건드리지 않는다**(배포 판정이 거기 있다, G0). 분할은 하니스의 보정 fold를 스캐폴드로 반 가른 것(`q-half` / `dev-half`).

**Tech Stack:** numpy · pandas · RDKit · scikit-learn(기존 `fit_regressor`·PCA) · pytest

**Spec:** `docs/superpowers/specs/2026-12-30-r4-ad-candidate-design.md` (사전등록 완료, 커밋 `8317780`)

## Global Constraints

- `assets/` 아래에 **쓰지 않는다.** 출력은 stdout. (설계 §7)
- **더러운 워킹 트리를 거부한다** — `code_version`을 찍으므로. (설계 §5f.4)
- `src/applicability.py`를 수정하지 않는다. 커밋된 `.npz` 참조셋을 **읽지 않는다** — 전체 데이터셋에서 만들어져 eval fold를 포함한다. (설계 §6a)
- 이웃 참조셋 · 오류 라벨 · 후보 3·8의 모델은 전부 **seed 0의 proper-train** 기준. (설계 §5a-1)
- τ = **1.0** pchembl · α = **0.10** · k = **5** · PCA **50성분** · 거절률 탐색 격자 **5 %** · 보고 격자 **10 %** · 구간 최소 표본 **15** · 보조 작동점 **20 %** · 주 규칙 상한 **50 %**. (설계 §5a·§5d)
- 구간 경계는 `conformal.SIM_BUCKETS`를 import한다. 새로 적지 않는다.
- 채택은 **세 아이소폼 전부**에서 기준선 둘을 이길 때만. 임계값은 아이소폼별. (설계 §5e-1)
- 주 규칙 미도달 = **채택 불가 최종**. 20 % 예산 승자는 채택 대상이 아니다. (설계 §5e-2)
- §6(배포 규칙 진단)은 **봉인 fold에서** 잰다. 후보가 하나도 이기지 못해도 낸다. (설계 §6b)

## Review Focus

사양이 함의하지만 어느 과제의 테스트도 건드리지 않는 입력들. 각 줄의 테스트를 해당 과제에 넣었다.

1. **거절 후 어떤 구간도 n ≥ 15를 못 채우는 경우** — 주 규칙이 "전부 미도달"로 귀결되어야 하고, 빈 비교로 통과해서는 안 된다. → 과제 4.
2. **점수가 전부 동률인 후보**(후보 4) — 분위수 임계값이 전부를 거절하거나 전무를 거절한다. risk–coverage는 `undefined (all ties)`여야 한다. → 과제 3.
3. **이웃이 k개보다 적은 참조셋**(후보 6·7, k = 5) — 작은 참조셋에서 상위 k 평균이 깨지지 않아야 한다. → 과제 2.
4. **라벨이 전부 같은 이웃 집합**(후보 7, 라벨 블록) — 국소 분산이 정확히 0이고 NaN이 아니어야 한다. → 과제 2.
5. **PCA 성분 수가 표본 수를 넘는 경우**(후보 8) — 50성분을 요구했으나 n < 50이면 성분 수를 n으로 줄이고 그 사실을 찍어야 한다. → 과제 2.

---

### Task 1: 분할 — 보정 fold를 반으로 가른다

**Files:**
- Create: `src/applicability_candidates.py`
- Test: `tests/test_applicability_candidates.py`

**Interfaces:**
- Consumes: `reliability.isoform_frame(panel, isoform)`, `reliability.fit_seed(frame, seed)` → `SeedFit(.cal_smiles, .proper_train_smiles, ...)`, `models.scaffold_split.scaffold_split`
- Produces: `split_calibration(cal_smiles: list[str], seed: int = 0) -> tuple[list[str], list[str]]` → `(q_half, dev_half)`

- [ ] **Step 1: Write the failing tests**

```python
def test_split_calibration_is_disjoint_and_covers_the_fold():
    smiles = ["c1ccccc1C", "C1CCCCC1C", "c1ccncc1C", "CCOC(=O)C"] * 8
    q_half, dev_half = candidates.split_calibration(smiles)
    assert set(q_half) & set(dev_half) == set()
    assert len(q_half) + len(dev_half) == len(set(smiles))

def test_split_calibration_separates_scaffolds():
    """A scaffold must not appear on both sides, or q leaks into dev."""
    smiles = ["c1ccccc1C", "c1ccccc1CC", "C1CCCCC1C", "C1CCCCC1CC"]
    q_half, dev_half = candidates.split_calibration(smiles)
    scaf = lambda ss: {_scaffold(s) for s in ss}
    assert scaf(q_half) & scaf(dev_half) == set()
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: FAIL — module `src.applicability_candidates` does not exist

- [ ] **Step 3: Implement `split_calibration` in `src/applicability_candidates.py`**

`scaffold_split(cal_smiles, test_frac=0.5, seed=seed)`를 그대로 쓰고 인덱스를 SMILES로 되돌린다. 입력에 중복 SMILES가 있을 수 있으므로 `scaffold_split`에 넘기기 전에 순서를 유지한 채 중복을 제거한다.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/applicability_candidates.py tests/test_applicability_candidates.py
git commit -m "split the calibration fold so thresholds are not chosen where q was set"
```

---

### Task 2: 후보 여덟의 점수 함수

**Files:**
- Modify: `src/applicability_candidates.py`
- Test: `tests/test_applicability_candidates.py`

**Interfaces:**
- Consumes: `applicability._bitvects`, `applicability.tanimoto_nn_similarity`, `applicability.leverage`, `applicability._descriptors`, `models.features.morgan_matrix`, `models.isoform_regressor.fit_regressor`, Task 1의 `split_calibration`
- Produces: `score_candidates(query: list[str], reference: list[str], ref_labels: np.ndarray, models: list, X_query: np.ndarray, q: float, k: int = 5, n_components: int = 50) -> dict[str, np.ndarray]` — 키 여덟 개, 값은 각각 길이 `len(query)`의 배열. **점수는 클수록 불확실하다**(모든 후보 동일 방향).

- [ ] **Step 1: Write the failing tests**

```python
def test_topk_mean_similarity_handles_a_reference_smaller_than_k():
    """Review Focus 3: a 2-molecule reference with k=5 must not raise."""
    out = candidates.topk_mean_similarity(["c1ccccc1C"], ["C1CCCCC1C", "CCOC(=O)C"], k=5)
    assert out.shape == (1,) and 0.0 <= out[0] <= 1.0

def test_neighbour_label_variance_is_zero_for_an_identical_label_block():
    """Review Focus 4: a label block gives exactly 0, never NaN."""
    ref = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC"]
    out = candidates.neighbour_label_variance(["c1ccccc1CCCC"], ref, np.full(3, 9.26), k=3)
    assert out[0] == 0.0

def test_fingerprint_leverage_reduces_components_when_n_is_small():
    """Review Focus 5: n < n_components must not raise; it narrows."""
    X = np.random.default_rng(0).integers(0, 2, size=(10, 2048), dtype=np.uint8)
    out, used = candidates.fingerprint_leverage(X[:3], X, n_components=50)
    assert used <= 10 and out.shape == (3,)

def test_every_candidate_points_the_same_way():
    """All eight are 'larger = more uncertain', or the comparison is meaningless."""
    assert set(candidates.CANDIDATES) == {
        "nn_distance", "leverage_descriptor", "ensemble_std", "quantile_width",
        "knn_density", "topk_mean_distance", "neighbour_label_variance",
        "leverage_fingerprint"}
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: FAIL — the four new names do not exist

- [ ] **Step 3: Implement the scores in `src/applicability_candidates.py`**

- `topk_mean_similarity(query, reference, k) -> np.ndarray` — `BulkTanimotoSimilarity` 뒤 상위 `min(k, len(reference))`의 평균.
- `neighbour_label_variance(query, reference, ref_labels, k) -> np.ndarray` — 상위 k 이웃 라벨의 표준편차, `ddof=0`(이웃 1개면 0).
- `knn_density(query, reference, k) -> np.ndarray` — 상위 k 유사도의 합의 역수. 유사도 합이 0이면 `np.inf` 대신 그 아이소폼 최대값으로 자른다.
- `fingerprint_leverage(X_query, X_reference, n_components) -> tuple[np.ndarray, int]` — `PCA(n_components=min(n_components, *X_reference.shape))`를 `X_reference`에만 적합하고 그 좌표에서 `applicability.leverage`. 쓴 성분 수를 함께 돌려준다.
- `CANDIDATES`: 여덟 키의 튜플. `score_candidates`가 전부를 모아 **불확실성 방향으로 통일해** 돌려준다(유사도 계열은 `1 − x`).

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/applicability_candidates.py tests/test_applicability_candidates.py
git commit -m "add the eight AD candidate scores, all pointing the same way"
```

---

### Task 3: 작동점 — 거절률에서 임계값으로

**Files:**
- Modify: `src/applicability_candidates.py`
- Test: `tests/test_applicability_candidates.py`

**Interfaces:**
- Consumes: `conformal.SIM_BUCKETS`, `reliability.binned_coverage`, `reliability.MIN_BIN`
- Produces:
  - `threshold_at_rate(dev_score: np.ndarray, rate: float) -> float` — 개발 분할 분위수
  - `kept_mask(score: np.ndarray, threshold: float) -> np.ndarray`
  - `risk_coverage_at(score, residual, rates) -> list[tuple[float, float, int]] | None` — 전부 동률이면 `None`
  - `minimum_rejection_rate(score, residual, nn_sim, q, nominal=0.90, cap=0.50, grid=0.05) -> float | None` — 설계 §5d.1. 도달 못 하면 `None`

- [ ] **Step 1: Write the failing tests**

```python
def test_risk_coverage_is_none_when_every_score_ties():
    """Review Focus 2: candidate 4 is a constant; its curve is undefined."""
    assert candidates.risk_coverage_at(np.full(20, 1.2), np.arange(20.0), [0.0, 0.1]) is None

def test_minimum_rejection_rate_returns_none_when_no_bucket_can_reach_nominal():
    """Review Focus 1: thinned buckets count as unreached, so this is None, not 0.0."""
    rng = np.random.default_rng(0)
    nn_sim, residual = rng.uniform(0, 1, 60), np.full(60, 9.0)   # every interval misses
    assert candidates.minimum_rejection_rate(rng.uniform(0, 1, 60), residual, nn_sim, q=1.0) is None

def test_minimum_rejection_rate_finds_the_smallest_rate_that_works():
    nn_sim = np.full(40, 0.70)                      # one bucket, n=40 >= MIN_BIN
    residual = np.concatenate([np.zeros(32), np.full(8, 9.0)])
    score = residual.copy()                          # a perfect uncertainty score
    assert candidates.minimum_rejection_rate(score, residual, nn_sim, q=1.0) == pytest.approx(0.20)

def test_quantile_width_candidate_is_constant_per_isoform():
    """Spec section 5a: assert the emptiness rather than discover it later."""
    width = candidates.quantile_width_score(n=30, q=1.2)
    assert np.unique(width).size == 1 and width.shape == (30,)

def test_threshold_at_rate_is_scale_free():
    score = np.arange(100.0)
    assert candidates.kept_mask(score, candidates.threshold_at_rate(score, 0.20)).sum() == 80
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: FAIL — the four names do not exist

- [ ] **Step 3: Implement the operating-point functions**

`minimum_rejection_rate`: 0부터 `cap`까지 `grid` 간격으로 올리며, 각 비율에서 `threshold_at_rate` → `kept_mask` → 남은 분자로 `binned_coverage`를 계산한다. **거절 후 n < MIN_BIN이 된 구간은 미도달로 센다**(설계 §5d.1). 모든 구간이 `>= nominal`이면 그 비율을 돌려주고, `cap`까지 못 가면 `None`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_applicability_candidates.py -v`
Expected: PASS (10 tests)

- [ ] **Step 5: Commit**

```bash
git add src/applicability_candidates.py tests/test_applicability_candidates.py
git commit -m "turn a rejection rate into a threshold, and find the smallest one that works"
```

---

### Task 4: 측정 스크립트

**Files:**
- Create: `scripts/ad_candidate_audit.py`
- Test: `tests/test_applicability_candidates.py` (중단 조건)

**Interfaces:**
- Consumes: Task 1–3 전부, `reliability.{isoform_frame, fit_seed, inchikey_set, auroc, TAU, MIN_BIN}`, `applicability.{build_reference, in_domain, TANIMOTO_IN_DOMAIN}`, `loop_contract.code_version`
- Produces: stdout 표. 아이소폼마다 — 분할 크기 · 교집합 단언 셋 · 후보 8 × {AP, AUROC, 20 % 예산 kept MAE, 주 규칙 최소 거절률} · §6의 네 규칙 · G18 판정

- [ ] **Step 1: Write the failing test**

```python
def test_dev_half_never_touches_the_sealed_fold():
    """Stop condition 5f.1, on the committed assets: thresholds come from here."""
    frame = reliability.isoform_frame(DEFAULT_PANEL, "JAK3")
    fit = reliability.fit_seed(frame, seed=0)
    _q_half, dev_half = candidates.split_calibration(fit.cal_smiles)
    eval_keys = reliability.inchikey_set(frame.loc[frame["fold"] == "eval", "smi"])
    assert reliability.inchikey_set(dev_half) & eval_keys == set()
    assert len(fit.cal_smiles) == 1256          # spec section 3a, not 1492
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_applicability_candidates.py -k sealed -v`
Expected: FAIL — `split_calibration` import 또는 크기 단언

- [ ] **Step 3: Implement `scripts/ad_candidate_audit.py`**

`scripts/reliability_harness.py`의 뼈대를 따른다: `_refuse_dirty()` → `code_version` 출력 → 아이소폼 루프. 후보 점수는 **seed 0 proper-train** 참조셋으로, 오류 라벨은 **seed 0 모델**로, 후보 3은 proper-train을 5등분해 적합한 다섯 모델로 (설계 §5a-1). §6의 네 규칙은 `build_reference(proper_train)`로 새로 지어 **봉인 fold에서** 잰다 (설계 §6a·§6b). G18 판정은 세 아이소폼 전부에서 후보 1과 배포 논리곱을 이긴 것만 통과로 찍는다. **후보 7이
통과하면 `채택 보류 — 블록 의존 가능`으로 찍고 그 아이소폼의 라벨 블록 점유율을 옆에 적는다**
(설계 §5a-2). 주 규칙 미도달은 `거절로는 복구 불가`로 찍고, 20 % 예산 수치는 비교용으로만
적되 **채택 후보로 올리지 않는다**(설계 §5e-2).

- [ ] **Step 4: Run to verify it passes, then run the audit**

Run: `python -m pytest tests/test_applicability_candidates.py -v` → PASS
Run: `git status --porcelain` → 비어 있어야 함, 그다음 `python scripts/ad_candidate_audit.py`

- [ ] **Step 5: Commit the script, then the measurement separately**

```bash
git add scripts/ad_candidate_audit.py tests/test_applicability_candidates.py
git commit -m "measure the eight AD candidates against the two baselines"
```

---

### Task 5: red-team 뒤 STATE §19

**Files:**
- Modify: `docs/STATE.md`, `docs/PLAN.md`

- [ ] **Step 1: `red-team` 서브에이전트에 원시 출력과 설계를 넘긴다** (ROADMAP §11)
- [ ] **Step 2: 살아남은 형태로만 STATE §19를 쓴다** — 재현 상태 표에 행 추가
- [ ] **Step 3: PLAN §1 진척 표 · §4 R4 행 갱신**
- [ ] **Step 4: Commit**

```bash
git add docs/STATE.md docs/PLAN.md
git commit -m "record R4's measurement after red-team"
```
