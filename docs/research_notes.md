# 연구·실험 노트 — matching_module (hood)

HMMA AutoChecker hood(photoneo 구조광) 매칭에서 한 실험·검증 기록입니다. 최신 항목이 위에 있습니다.
릴리즈별 변경 내용은 [CHANGELOG.md](../CHANGELOG.md) 를 봅니다.

- 2026-12-03 Notion "HMMA AutoChecker Ro-dip 프로젝트" 의 hood 문서를 이 파일과 CHANGELOG 로 옮겼습니다.
- tail(orbbec ToF) 기록은 `autochecker_matching_module` 레포의 `docs/research_notes.md` 에 있습니다.
- safe zone · rerun 시각화 작업 기록은 [safe_zone_viz_worklog.md](safe_zone_viz_worklog.md) 에 따로 있습니다.

목차

1. [로그 디렉터리 config 지정 검증 (2026-10-30, 0.1.2)](#1-로그-디렉터리-config-지정-검증-2026-10-30-012)
2. [크래시·무응답 진단 로그 검증 (2026-10-28, 0.1.1)](#2-크래시무응답-진단-로그-검증-2026-10-28-011)
3. [운영 참고 — 카메라 파라미터 전달 체크리스트 (rc5 ~)](#3-운영-참고--카메라-파라미터-전달-체크리스트-rc5-)

---

## 1. 로그 디렉터리 config 지정 검증 (2026-10-30, 0.1.2)

NX5a HEV hood.2 템플릿 + `NX5_cycle_data/144530_NHD_574151` 캡처, 라이브러리 호출(`Matcher` + `run_pipeline`).

| 경우 | 로그가 남은 곳 |
|---|---|
| config `log_dir` + 환경변수 `MATCHING_LOG_DIR` 둘 다 설정 | config 경로 (config 가 우선) |
| config 에 `log_dir` 없음 | 환경변수 경로 |
| 실행 중 `init_config` 로 `log_dir` 변경 | 초기화 로그는 이전 경로, 그 뒤 매칭 로그는 새 경로 |
| 위 상태에서 segfault | 덤프도 새 경로 |

- 세 경우 모두 매칭은 success (약 1.2s). 기본 경로 `~/.cmes/CRP_Project/logs` 에는 아무것도 쓰이지 않았다.
- 둘 다 없을 때 기본 경로로 떨어지는 경우는 따로 돌리지 않았다 (0.1.1 검증에서 기본 경로를 썼다).

---

## 2. 크래시·무응답 진단 로그 검증 (2026-10-28, 0.1.1)

tail `crp_matching` 1.0.1 과 같은 기능을 hood 에 넣었다. 배경(현장 `req_match` 무응답)과 원인 범위 분석은 tail 노트 1절.
hood 는 ZMQ 모듈이 아니라 라이브러리라 crp 로그가 없어서 **전용 로그 파일**을 새로 뒀다.

### tail 1.0.1 과 다른 점

| 항목 | tail 1.0.1 | hood 0.1.1 |
|---|---|---|
| 로그 파일 | crp 로그 `log_YYYYMMDD.log` | 전용 `hood_matching_YYYYMMDD.log` |
| 줄 앞부분 | crp Logger 형식 | `2026-10-28 20:22:26 ERROR  matcher.py:230:` |
| hang 감시 대상 | `req_load_config` / `req_match` | `Matcher init` / `run_pipeline` |
| OOM 기록 | `[RES]` 1회 | `[RES]` 2회 (`run_matching` + `run_pipeline`) |
| `[RES]` 본문 · 스택 형식 | 같음 (`resource_monitor.py` 가 같은 파일) | 같음 |

### 검증 — 실제로 일으켜서 확인

NX5a HEV hood.2 템플릿 + `NX5_cycle_data/144530_NHD_574151` 캡처, 라이브러리 호출. 테스트용 hang 타임아웃 20s.
레포의 템플릿에 rc5 형식(`path_template_intrinsic`)을 갖춘 것이 없어서, 검증용 사본에 `hood.2.json` 경로만 추가했다.

**정상**: success, 1.6s. 로그 파일에 기존 Matcher 로그 전체가 남고 진단 줄은 없음.

```
2026-10-28 20:22:12 INFO   matcher.py:261: log file / fault dump → ~/.cmes/CRP_Project/logs/2026-10/hood_matching_20261028.log
```

**① CUDA OOM — 다른 프로세스가 VRAM 22.3G 점유**

```
2026-10-28 20:22:26 ERROR  matcher.py:487: Error occurred: CUDA out of memory. Tried to allocate 158.00 MiB. GPU 0 has a total capacity of 31.34 GiB of which 59.88 MiB is free. ...
2026-10-28 20:22:26 ERROR  matcher.py:230: [RES] CUDA OOM | torch alloc 1.35G rsv 1.44G peak 1.36G (rsv 1.44G) | gpu0 31.29G/31.84G util 0% 42C | rss 2.76G (peak 4.50G) | ram avail 50.46G/62.18G swap 0.00G
2026-10-28 20:22:26 ERROR  matcher.py:232: [RES] gpu procs: 2173112:python=22.32G, 2169948:python=6.39G, 2172879*:python=2.04G, 2006:gnome-remote-desktop-daemon=0.49G
2026-10-28 20:22:26 ERROR  matcher.py:1511: 2D matching failed
2026-10-28 20:22:26 ERROR  matcher.py:1831: Matching failed: 2D matching failed
2026-10-28 20:22:26 ERROR  matcher.py:230: [RES] on exception | torch alloc 1.00G rsv 1.44G peak 1.36G (rsv 1.44G) | gpu0 31.29G/31.84G util 11% 42C | ...
```

`run_pipeline` 은 `MATCH_FAILED` 를 정상 반환. `*` = 매칭을 돌린 프로세스 (2.04G). 원인은 22G 를 쥔 pid 2173112.

**② hang — 매칭 30s 정지**

```
2026-10-28 20:23:02 ERROR  matcher.py:239: run_pipeline 응답 없음 (20s 경과) — 처리 스레드 스택:
  File ".../core/matchers/matcher.py", line 1506, in run_pipeline
    matches = self.run_matching(target_clipped, source_image)
  File ".../hood_harness.py", line 44, in slow_matching
    time.sleep(30)
2026-10-28 20:23:02 ERROR  matcher.py:240: [RES] run_pipeline hang | torch alloc 1.00G rsv 8.26G peak 1.00G (rsv 8.26G) | gpu0 15.79G/31.84G util 0% 42C | rss 2.76G (peak 4.50G) | ram avail 51.05G/62.18G swap 0.00G
2026-10-28 20:23:02 ERROR  matcher.py:241: [RES] gpu procs: 2173193*:python=8.86G, 2169948:python=6.39G, 2006:gnome-remote-desktop-daemon=0.49G
Timeout (0:00:25)!          ← faulthandler 백업 덤프 (+5s)
Thread 0x000075b115853740 (most recent call first):
  File ".../core/matchers/matcher.py", line 1506 in run_pipeline
  ...
2026-10-28 20:23:13 INFO   matcher.py:1508: Matching time: 30.458 seconds   ← 늦게라도 끝나면 정상 진행
```

**③ segfault — 매칭 안에서 SIGSEGV**

```
2026-10-28 20:23:27 INFO   matcher.py:1176: camera_calibration loaded from template (4x4).   ← 죽기 직전 시각
Fatal Python error: Segmentation fault

Current thread 0x0000737f6314b740 (most recent call first):
  File ".../hood_harness.py", line 49 in crash_matching
  File ".../core/matchers/matcher.py", line 1506 in run_pipeline
  ...
```

### 후속

- [ ] 현장 배포 후 재발 시 `hood_matching_*.log` 에서 `[RES]` / `응답 없음` / `Fatal Python error` 검색

---

## 3. 운영 참고 — 카메라 파라미터 전달 체크리스트 (rc5 ~)

hood 는 tail 과 다른 코드베이스다. ZMQ 프로토콜이 아니라 **CLI / 라이브러리** (`run_matcher.py` 또는 `Matcher.run_pipeline`).

**intrinsic · extrinsic 모두 fallback 이 없다** (`hmma-0.1.0-rc5`, `2f09bd5`). target intrinsic 은 매 매칭마다
`run_pipeline(target_camera_intrinsic=<json>)`, runtime extrinsic 은 `run_pipeline(target_camera_extrinsic=<4x4>)` 로만 받는다.
config 인라인 / config 경로 / 자동 파일명 탐지 / camera 프레임 fallback 은 전부 폐기 — 없으면 즉시 에러
(stale 값으로 조용히 잘못 동작하는 사고 방지).

### tail 과 다른 점

1. extrinsic 키가 `cam_to_base` 가 아니라 **`camera_calibration`** (의미 같음: cam → robot(base) 4x4)
2. intrinsic json 은 **`scanner`(photoneo) 센서** (tail 은 `image` / orbbec)
3. 해상도 **2064×1544**
4. ZMQ `req_match` 없음 — CLI / 라이브러리

### Source (teaching) 카메라

전부 `--template_param_path` (teaching yaml — `matcher.teaching.param.yaml` 또는 `matching_model:` 로 감싼
`<part>.matching_model.config.yml`) 에서 받는다.

| 파라미터 | 키 | 형식 |
|---|---|---|
| intrinsic + distortion | `path_template_intrinsic` (json 경로, 필수) | teaching 캡처의 intrinsic json (`sensores.scanner`). 최상위 / `matching_model` 하위 모두 인식. 없으면 에러 |
| extrinsic | `camera_calibration` (또는 `matching_model.camera_calibration`) | 4x4, cam → robot(base), teaching 시점. `safe_zones` 사용 시 필수 |

### Target (runtime) 카메라

매 매칭마다 `run_pipeline` 인자로만 전달한다.

| 파라미터 | 인자 | 형식 |
|---|---|---|
| intrinsic + distortion | `target_camera_intrinsic` (json 경로, 매 매칭 필수) | 그 캡처의 `*_intrinsic.json` (`sensores.scanner`) → `intrinsic_matrix`(9 flat) + `distortion_coefficients` + `resolution`. `load_photoneo_camera_config` 로 로드 |
| extrinsic | `target_camera_extrinsic` (`safe_zones` 시 필수) | 4x4 ndarray, cam → robot(base). 없으면 safe zone 검사 에러 |

### `camera_calibration` 형식 (= tail 의 `cam_to_base`)

- 4×4 동차변환행렬. 카메라 → 로봇(base): `p_robot = M @ p_cam` (역행렬 미적용, `= inv(T_base2cam)`).
- 좌상단 3×3 = 회전 `R`, 우상단 3×1 = 평행이동 `t` **(mm)**, 마지막 행 `[0, 0, 0, 1]`.
- 입력: 4×4 중첩 리스트 또는 길이 16 flat(row-major). 라이브러리 인자는 (4,4) ndarray 도 가능.

| | hood (`camera_calibration`) | tail (`cam_to_base`) |
|---|---|---|
| teaching 출처 | template_param 의 `camera_calibration` | template 의 `cam_to_base` |
| runtime 출처 | `run_pipeline(target_camera_extrinsic=)` | `req_match.cam_to_base` |
| 내부 사용 | **safe zone 로봇 프레임 검사 전용** | safe zone 검사 + `offset_to_base` · `rotation_deg` 계산 |
| `safe_zones` 있는데 없으면 | 에러 | 에러 (tail 은 rc5 부터 항상 필수) |

### 체크리스트

템플릿 (`--template_param_path`)
- [ ] `path_match_source` — source 이미지(.tif) 경로
- [ ] `path_template_intrinsic` (**필수**) — source 카메라 intrinsic json. 인라인 미지원
- [ ] `camera_calibration` (4x4) — teaching 시점 cam → robot(base). `safe_zones` 쓰면 필수
- [ ] `safe_zones` (L/R min/max/euler)

matcher config (`--config_path`)
- [ ] target intrinsic / runtime extrinsic 은 config 에 두지 않는다
- [ ] (0.1.2 ~) 로그 위치를 바꾸려면 `log_dir`

매칭 실행
- [ ] 라이브러리(권장): `matcher.run_pipeline(target_camera_intrinsic=<*_intrinsic.json>, target_camera_extrinsic=<4x4>, …)`
- [ ] 배치 CLI(`run_matcher.py`): `--target_camera_intrinsic <json>` (배치 전체 공통, 파일명 유추 없음).
  **runtime extrinsic 은 안 넘기므로 `safe_zones` 차종은 라이브러리 호출로 테스트**
- [ ] runtime 카메라 재배치 시 매 매칭 `target_camera_extrinsic` 갱신

검증 팁
- [ ] source 카메라 로드: 로그에 `Camera source template created from path_template_intrinsic (json)`
- [ ] target intrinsic 미전달: `target_camera_intrinsic ... is required` 에러로 즉시 중단
- [ ] safe_zones + runtime extrinsic 미전달: `safe_zones 검사에는 teaching + runtime camera_calibration 이 모두 필요` 에러
- [ ] 정상: `Safe zone check in robot frame (hand-eye calibration applied).`

관련 문서: [safe_zone_check.md](safe_zone_check.md), [error_codes.md](error_codes.md).
