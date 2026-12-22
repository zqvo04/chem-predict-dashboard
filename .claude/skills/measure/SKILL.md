---
name: measure
description: Run a new measurement on this repo the way the repo requires — a committed audit script first, its stdout as the result, reproduce.sh updated, then VALIDATION.md (numbers + command) and STATE.md (conclusion). Use when a claim, metric or gate result is about to be produced or written down. 측정, 감사, 재현 스크립트, 수치 승격.
disable-model-invocation: true
---

# measure — 수치를 저장소의 규칙대로 만든다

**왜 이 스킬이 있는가.** ROADMAP §11이 직접 기록한 실패:
> 91.3 %가 VALIDATION.md에 못 올라간 이유가 정확히 "재현 스크립트 없이 측정만 됐다"이므로,
> 그 실수를 자동화해서는 안 된다.

이 스킬은 그 규칙을 순서로 만든다. **에이전트의 요약은 결과가 아니다. 스크립트의 stdout이 결과다.**

## 순서 (각 단계의 verify를 통과해야 다음으로)

1. **무엇을 재는지 먼저 고정한다** → verify: 지표 이름·판정 기준·실패 조건을 한 문단으로 쓴다.
   사후에 지표를 고르면 그것은 측정이 아니라 사격 후 과녁 그리기다. `two_part_audit.py`의
   docstring이 본보기 — 세 지표를 적고 "판정은 두 번째와 세 번째로만 한다"고 못 박는다.
2. **`scripts/<name>_audit.py`를 쓴다** → verify: `python scripts/<name>_audit.py`가 오프라인에서
   돌고, 숫자를 stdout에 찍는다.
3. **돌린다** → verify: 출력을 그대로 받는다. 숫자를 손으로 옮겨 적지 않는다.
4. **`scripts/reproduce.sh`에 블록을 추가한다** → verify: `grep <name>_audit scripts/reproduce.sh`.
5. **VALIDATION.md에 수치 + 재현 명령** → verify: 명령을 복사해 다시 돌리면 같은 숫자.
6. **STATE.md에 결론 한 줄** (측정만, 계획은 ROADMAP의 일) → verify: 새 줄이 수치가 아니라
   *무엇이 참/거짓이 됐는지*를 말한다.

## 스크립트의 규범 (기존 24개 감사 스크립트와 같게)

- **오프라인.** 커밋된 `assets/`(parquet · pkl · 증거저장소 export)에서 읽는다. 네트워크가 필요하면
  그 사실과 이유를 docstring에 적는다 — CI는 오프라인이다.
- **시드 고정.** 다중 시드면 시드 목록을 출력에 찍는다.
- **docstring에 사전등록.** 재는 것, 판정 규칙, 그리고 **이 측정이 답하지 *못*하는 것**.
- **G6 — 봉인 414(`assets/jak/sealed_negatives.parquet`)와 round-0 eval split은 채점만.**
  학습·튜닝·임계 선택에 넣지 않는다. 스크립트가 그것을 읽으면 docstring에 "채점만"이라고 적는다.
- **G8 — 설정은 채점보다 앞선다.** 임계·FLOOR 같은 상수는 결과를 보기 전에 커밋한다.
- **G0 — 배포 자산을 건드리지 않는다.** `assets/models/**`, `assets/jak/JAK{1,2,3}.parquet`,
  `assets/library/**`는 PreToolUse 훅이 거부한다 (`.claude/hooks/asset_freeze.py`). 재적합은
  스크립트 안의 메모리에서만 하고 캐시에 쓰지 않는다.

## 보고 규칙

- **보정 이동을 판별력 개선으로 읽지 않는다.** 점수 분포가 통째로 내려가도 반증률은 내려간다.
  임계-무관 지표(AUC) 또는 matched-recall을 반드시 함께 낸다 (STATE §2b의 함정).
- **회상과 예측을 구분한다.** 학습셋 안의 분자에 대한 조회는 예측이 아니다.
- **assay 혼입을 명시한다.** pooled Spearman과 Ki/Kd-only Spearman이 2배 이상 갈린 전례가 있다
  (0.798 → 0.330). 라벨이 어떤 assay 종류에서 왔는지 적는다.
- **반증도 정상 종료다.** "안 나아졌다 / 배선하지 않는다"는 실패가 아니라 결과이며, 그대로 기록한다.

## 끝내기 전 확인

- [ ] `scripts/reproduce.sh`에 이 측정이 있다
- [ ] VALIDATION.md의 수치 옆에 그것을 만든 명령이 있다
- [ ] STATE.md의 새 줄이 측정만 말한다 (계획 X)
- [ ] 반증 가능성 — 이 수치가 틀렸다면 무엇으로 알게 되는지가 어딘가 적혀 있다
