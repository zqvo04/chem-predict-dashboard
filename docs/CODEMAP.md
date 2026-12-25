# CODEMAP — 코드 지도

근거: Graphify 그래프(커밋 `fe1bcf5`, v1 삭제 전. 삭제 파일은 제외)와 삭제 후 코드의 import·정의 대조.
수치는 적지 않는다. 측정값은 [STATE.md](STATE.md), [VALIDATION.md](VALIDATION.md)가 담당한다.

## 1. 한 줄 요약

`app.py`(Streamlit)가 **패널**(타깃 + off-target)을 골라, 분자를 **퍼널**로 거르고, 고른 분자를 **계약(JSON)** 으로 내보낸다.
`scripts/`는 그 결과를 봉인·감사한다.

## 2. 전체 연결

```mermaid
flowchart TD
    APP[app.py] --> CAMP[campaign.py]
    APP --> FUN[funnel.py]
    APP --> UP[upload.py]
    APP --> REG[registry.py]
    CAMP --> PAN[panels.py]
    CAMP --> FUN
    FUN --> MOD[models/ : binder_gate, isoform_regressor]
    FUN --> TRUST[conformal.py, applicability.py, selectivity.py]
    FUN --> MPO[mpo.py → property_models]
    FUN --> CON[loop_contract.py]
    CON --> DEEP[deep_dive.py + generate.py : 노트북]
    MOD --> DATA[data/panel_data, negatives]
    PAN --> DATA
    DATA --> ASSETS[(assets/)]
    SCR[scripts/ 감사·봉인] --> DATA
    SCR --> MOD
```

## 3. 주요 구성

### 화면 — `app.py`
| 함수 | 역할 |
|---|---|
| `render_campaign` (`app.py:890`) | 패널 선택, 근거·검증 등급 표시 후 퍼널 호출 |
| `render_funnel` (`app.py:558`) → `run_funnel` (`app.py:409`) | 라이브러리 또는 업로드 분자 스크리닝, 라운드 기록 |
| `render_single` (`app.py:711`) → `score_one` (`app.py:492`) | 분자 하나 채점 (SMILES 또는 이름) |

### 퍼널 — `src/funnel.py`
`screen_library` (`src/funnel.py:244`)가 순서대로 실행한다.

| 단계 | 내용 | 파일 |
|---|---|---|
| Tier 0 | Ro5 + PAINS | `src/filters/druglikeness.py` |
| Tier 0.5 | 결합 게이트 | `src/models/binder_gate.py` |
| Tier 1 | 아이소폼별 회귀 → 선택성 gap | `src/models/isoform_regressor.py`, `src/selectivity.py` |
| Tier 2 | conformal 구간 + 적용 도메인(AD) + MPO | `src/conformal.py`, `src/applicability.py`, `src/mpo.py` |
| 내보내기 | `screen_to_contract` (`src/funnel.py:292`) | `src/loop_contract.py` |

`score_molecules` (`src/funnel.py:166`)는 소수 분자를 같은 방식으로 채점한다.

### 패널·캠페인
| 파일 | 역할 |
|---|---|
| `src/panels.py` | `PanelSpec`, 누출 점검 (`disjointness_report`, `library_molecule_overlap`). 가장 많이 import되는 모듈 |
| `src/campaign.py` | 패널 + 데이터 + 모델 + 검증 등급 (`assess`, `build`) |
| `src/registry.py` | 라운드 이력 (`data/registry/`) |

### 데이터 — `src/data/`
| 파일 | 역할 |
|---|---|
| `panel_data.py` | 패널별 학습 데이터 |
| `library.py` | 광역 스크리닝 라이브러리 |
| `negatives.py` | 게이트 음성 |
| `chembl_client.py`, `cache.py` | ChEMBL 조회·캐시 |
| `pubchem_client.py` | 이름 → 구조 |
| `db.py`, `ingest.py` | 측정 근거 저장소. 배포 앱은 `db.py`를 쓰지 않는 설계(`db.py:24`) |
| `external.py`, `davis_matrix.py`, `overlap.py` | 외부 벤치마크, Davis 감사, 중복 점검 |

공통 기반: `src/standardize.py`(중성 parent 표준화), `src/models/features.py`(ECFP4), `src/models/scaffold_split.py`.

### 앱 밖의 흐름
| 파일 | 역할 |
|---|---|
| `notebooks/deep_dive.ipynb` → `src/deep_dive.py` | 계약을 받아 유사체 생성(`src/generate.py`) 후 재채점 |
| `scripts/run_loop.py` | 위 루프를 사례 하나로 끝까지 실행 |
| `scripts/dmta_run.py` → `src/dmta.py`, `src/oracle.py` | 시간 분할 오라클 DMTA 루프 |

### `assets/` — 커밋된 산출물
| 경로 | 내용 |
|---|---|
| `jak/`, `pi3k/` | 패널 데이터 (JAK은 봉인 평가·음성 세트 포함) |
| `models/` | 배포 모델 (동결) |
| `library/` | 스크리닝 라이브러리 (동결) |
| `kinase_audit/`, `overlap/` | 감사 봉인·중복 보고서 (동결) |
| `evidence/` | 측정 근거 저장소 export |
| `ad_reference/`, `cases/` | AD 참조, 캠페인 사례 |

동결 경로는 `.claude/hooks/asset_freeze.py`가 쓰기를 막는다.

`assets/models/CHEMBL203.pkl`은 삭제된 v1의 EGFR 모델이다. 클래스가 함께 삭제되어 **지금 코드로는 로드할 수 없다.** 요청에 따라 파일만 보존했다.

### `scripts/`
| 종류 | 파일 |
|---|---|
| 봉인 | `seal_eval_split.py`, `seal_measured_negatives.py`, `kinase_audit_seal.py` |
| 감사 | `*_audit.py`, `davis_seal_calibration.py`, `kinase_audit_subtraction.py`, `suitability_screen.py`, `panel_catalogue.py`, `db_equivalence.py` |
| 그림·색인 | `make_*.py` |
| 실행 | `run_loop.py`, `dmta_run.py`, `export_store.py` |
| 일괄 재현 | `reproduce.sh` |

## 4. 읽는 순서

1. `README.md` — 두 화면 모드
2. `src/panels.py` — `PanelSpec`
3. `src/funnel.py` — `screen_library` (핵심)
4. `src/models/binder_gate.py`, `src/models/isoform_regressor.py`
5. `src/conformal.py`, `src/applicability.py` — 신뢰도
6. `app.py` — `render_campaign` → `render_funnel`
7. `src/loop_contract.py` → `src/deep_dive.py`
8. [PLAN.md](PLAN.md) → [STATE.md](STATE.md) — 진행 상황과 측정값

테스트는 `tests/test_<모듈>.py`, 전체 흐름은 `tests/test_loop_integration.py`.
