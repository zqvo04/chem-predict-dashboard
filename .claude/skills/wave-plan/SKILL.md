---
name: wave-plan
description: Write the next wave's implementation plan into docs/superpowers/plans/ in this repo's own format — pre-registered judgement rules, G0/G6/G8 global constraints, checkbox tasks, and "not wiring it is a normal exit". Use when starting W6 (chiral), W7 (purchasability), W8 (loop contract), W9 (Stage 0) or W10 (pre-registration), or any new wave. 웨이브 플랜, 착수 계획.
---

# wave-plan — 다음 웨이브의 플랜을 집 형식으로 쓴다

`docs/superpowers/plans/`의 기존 6개 플랜이 형식을 정한다. generic한 계획 스킬은 이 저장소의
게이트(G0·G6·G8)도, "반증으로 끝나는 것이 정상 종료"라는 규범도 모른다. 이 스킬은 그것을 강제한다.

**파일명:** `docs/superpowers/plans/YYYY-MM-DD-wave-<N>-<slug>.md`

## 쓰기 전에 (읽지 않고 쓰면 소설이 된다)

1. `docs/superpowers/plans/2026-08-10-roadmap-remainder-map.md` — 해당 W 행의 **항목·순서 근거**와
   **성공 기준 한 줄**. 플랜은 그 한 줄을 그대로 인용하고 시작한다.
2. `STATE.md` §0 / §0a — 지금 무엇이 반증돼 있는지. **이미 반증된 것을 다시 제안하지 않는다.**
3. `ROADMAP.md` §12 — 이 웨이브가 닫는 열린 질문(Q번호).
4. 직전 웨이브 플랜 — 남긴 구멍이 이 웨이브의 전제인지.

그리고 **플랜을 쓰기 전에 커밋된 자산으로 전제를 센다.** Wave 5 플랜이 그렇게 해서 ROADMAP의
서술 두 개를 정정했다("same-assay 매칭은 구조적으로 불가능"). 센 결과는 "## W<N>에서 이미
측정한 것 (플랜의 전제)" 표로 플랜 앞쪽에 박는다.

## 플랜의 구조 (이 순서)

```
# Wave <N> — <한 줄 목표> Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** <remainder-map의 성공 기준 한 줄을 포함>
**Architecture:** <새 모듈을 만드는가, 기존 스크립트에 팔을 더하는가 — 후자가 기본>
**Tech Stack:** Python 3.11 · pandas · numpy · scikit-learn · RDKit · pytest

## 왜 이것이 다음인가 — <직전 웨이브가 남긴 구멍>

## Global Constraints        ← 아래 목록을 그대로

## 사전등록 판정 규칙 (실행 전 고정)   ← 측정 웨이브면 필수. 표: 측정 | 채택 조건

## W<N>에서 이미 측정한 것 (플랜의 전제)

## File Structure            ← 표: 파일 | 책임 | 태스크

### Task <n>: <이름>
**무엇을 재는가 / 무엇을 만드는가.**
**Files:** Modify / Create
**Interfaces:** Consumes / Produces
- [ ] **Step 1: …**  → verify: …
```

## Global Constraints — 모든 플랜에 들어간다

- 브랜치는 현재 작업 브랜치. **PR은 명시 요청 없이 만들지 않는다.**
- **G0** — 배포 자산 불변. 매 커밋에서
  `git diff --stat main..HEAD -- assets/models assets/jak/JAK1.parquet assets/jak/JAK2.parquet assets/jak/JAK3.parquet assets/library`
  가 빈 출력. 배선은 **조건부**이며 별도 승인 사안이다.
  (`.claude/hooks/asset_freeze.py`가 편집 경로를 이미 거부한다.)
- **G6** — 봉인 414와 round-0 eval split은 채점만. 학습·튜닝·임계 선택에 안 쓴다.
- **G8** — 판정 규칙은 측정을 돌리기 **전에** 플랜에 적혀 있고, 실행 후 고치지 않는다.
  불가피하게 고치면 **무엇을 알고 있었는지를 함께 적는다** (Wave 5 M1 개정이 본보기).
- 오프라인. 커밋된 `assets/`만 읽는다.
- **런타임.** 전체 테스트 ~5분(경합 시 13분), 무거운 감사 스크립트는 수십 분. 4코어뿐이므로
  무거운 작업을 동시에 돌리지 않는다 — 직렬이 병렬보다 빠르다.
- 측정 태스크는 `.claude/skills/measure/SKILL.md`의 순서를 따른다 (스크립트 → stdout →
  reproduce.sh → VALIDATION → STATE).

## 규범

- **반증/미채택도 정상 종료다.** 조건이 안 맞으면 배선하지 않고, 그것을 결과로 기록한다.
  그 가능성을 성공 기준에 미리 적는다.
- **대안 경로를 미리 적는다.** 조건 A만 만족하고 B가 깨지면 다음 후보가 무엇인지.
- **뒤쪽 태스크의 상세를 쓰지 않는다.** 앞 태스크의 측정 결과에 의존하는 단계는 계획이 아니라
  소설이다 (remainder-map이 한 플랜으로 묶지 않은 이유와 같다).
- 문서 3분할: STATE = 측정만, ROADMAP = 목표·순서·게이트만, VALIDATION = 수치 + 재현 명령,
  DESIGN_DECISIONS = 왜.
