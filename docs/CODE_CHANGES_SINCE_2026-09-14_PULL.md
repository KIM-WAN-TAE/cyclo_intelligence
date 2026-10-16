# 2026-09-14 `git pull` 이후 Cyclo Intelligence 변경 사항

## 1. 문서 목적과 비교 기준

이 문서는 2026-09-14 마지막 `git pull` 이후 현재 작업트리에 반영된 Cyclo Intelligence 및 `groot_server` 관련 코드 변경을 정리한다. 단순 파일 목록보다는 변경 이유, 실제 동작 변화, 운영 시 주의사항을 중심으로 설명한다.

| 항목 | 값 |
|---|---|
| 브랜치 | `feature-rl-recording-TD3` |
| 마지막 pull 시각 | 2026-09-14 07:50:52 UTC |
| 비교 기준 커밋 | `d708b8b87b1346c9dddf40554af815d464b45cb3` |
| 기준 커밋 제목 | `WIP: RLT async RL training and policy updates` |
| 현재 `HEAD` | `d708b8b87b1346c9dddf40554af815d464b45cb3` |
| 커밋 상태 | pull 이후 별도 커밋 없음. 모든 변경은 미커밋 작업트리에 존재 |
| 변경 규모 | 이 문서 제외 수정 81개, 신규 8개, 총 89개 파일 |
| 추적 파일 증감 | 8,380줄 추가, 454줄 삭제 |

## 2. 핵심 요약

변경의 중심은 다음과 같다.

1. F2의 정책 명령과 사람 개입 명령이 command-source arbiter를 통해 안전하게 전환되도록 변경했다.
2. 실제 로봇 inference 시작과 재개 시 초기 자세 동기화와 feedback 기반 handoff ramp를 추가했다.
3. TT-RTC가 여러 action shape와 delay profile을 검증하고, 지연에 맞는 prefix를 사용하도록 확장했다.
4. RLT Stage 2가 정상 학습 후 99%에서 실패로 표시되던 bundle 검증 문제를 수정했다.
5. LeRobot v2.1 데이터셋을 원본 변경 없이 v3 호환 cache로 변환해 학습에 사용할 수 있게 했다.
6. Inference Record, Intervention Record, Total Record를 지원하고 기존 Record dataset에 episode를 이어서 기록할 수 있게 했다.
7. 좌·우 팔 action 기록과 LeRobot 변환 중간 파일의 정합성을 개선했다.

## 3. F2 command-source arbiter와 사람 개입

### 3.1 정책 명령 경로 변경

기존 F2 설정에서는 정책이 팔 controller 명령 topic에 직접 publish했다. 현재는 정책과 사람 명령 사이의 최종 소유권을 command-source arbiter가 결정한다.

| 구분 | 왼팔 | 오른팔 |
|---|---|---|
| 정책 출력 | `/intervention/policy/arm_left` | `/intervention/policy/arm_right` |
| 실제 실행 action 기록 | `/command_source_arbiter/executed/arm_left` | `/command_source_arbiter/executed/arm_right` |

`/leader/intervention_mode`도 MCAP recording topic에 포함했다. 따라서 하나의 episode 안에서 policy 구간과 사람 개입 구간을 구분할 수 있다.

관련 파일:

- `shared/shared/robot_configs/f2_config.yaml`
- `shared/shared/robot_configs/schema.py`
- `orchestrator/orchestrator/internal/communication/command_arbiter_client.py`

### 3.2 inference lifecycle과 arbiter 연동

Orchestrator가 F2 real-robot inference를 제어할 때 다음 순서를 적용한다.

```text
Inference 시작/재개
  -> policy runtime START 또는 RESUME
  -> command-source arbiter select_policy
  -> 초기 자세 동기화 activation
  -> INFERENCING

일반 Pause
  -> command-source arbiter select_none
  -> policy runtime PAUSE

초기 자세 동기화 중 Pause/Stop
  -> policy runtime이 현재 자세 hold publish
  -> command-source arbiter select_none
```

arbiter 전환에 실패하면 inference를 다시 PAUSE하고 최종 command route를 닫는다. 따라서 arbiter 실패를 무시한 채 정책 명령을 계속 보내지 않는다.

관련 파일:

- `orchestrator/orchestrator/orchestrator_node.py`
- `orchestrator/orchestrator/internal/communication/command_arbiter_client.py`
- `orchestrator/package.xml`

### 3.3 Intervention Controller proxy

브라우저가 AI Worker의 loopback-only Intervention Controller를 직접 호출하지 않도록 Supervisor API proxy를 추가했다.

- 기본 controller 주소: `http://127.0.0.1:8779/api/intervention`
- 인증 token은 서버 환경변수 `INTERVENTION_CONTROL_TOKEN`에서만 읽는다.
- 지원 명령:
  - `standby`
  - `standby_stop`
  - `start`
  - `recording`
  - `end`
  - `complete`
  - `abort`
  - `reset`
  - `reset_fault`
  - custom operator pose 이동

관련 파일:

- `docker/supervisor_api/intervention.py`
- `docker/supervisor_api/app.py`
- `orchestrator/ui/src/utils/interventionApi.js`

## 4. 초기 자세 동기화와 재개 안전성

### 4.1 ROS interface 확장

다음 interface를 추가하거나 변경했다.

- `InferenceStatus.msg`
  - `SYNCING = 4` 추가
- `TaskInfo.msg`
  - `initial_pose_sync`
  - `initial_pose_sync_duration_s`
  - `recording_folder`
- `InferenceCommand.srv`
  - request에 초기 자세 동기화 설정 추가
  - response에 실제 적용된 `initial_pose_sync_duration_s` 추가

Interface를 변경했으므로 orchestrator, policy container, UI와 ROS interface package를 같은 버전으로 다시 빌드해야 한다. 구버전과 신버전 process를 혼용하면 service/message contract가 일치하지 않는다.

### 4.2 초기 자세 동기화 동작

Real Robot에서 `initial_pose_sync`를 활성화하면 첫 START 또는 RESUME은 일반 inference를 즉시 시작하지 않는다.

1. 정책에 첫 action chunk를 요청한다.
2. 첫 action을 초기 자세 목표로 사용한다.
3. 현재 joint feedback과 목표 사이의 최대 차이를 계산한다.
4. 기본 최대 속도 `0.25 rad/s`를 넘지 않도록 transition 시간을 연장한다.
5. 동기화에 사용한 chunk는 폐기한다.
6. 동기화가 끝난 뒤 fresh observation으로 새 chunk를 요청한다.

기본 안전 설정:

| 설정 | 기본값 | 의미 |
|---|---:|---|
| `INITIAL_POSE_SYNC_STATE_MAX_AGE_S` | `1.0` | joint feedback 최대 허용 age |
| `INITIAL_POSE_SYNC_MAX_VELOCITY_RAD_S` | `0.25` | 동기화 중 최대 관절 속도 |
| 사용자 입력 최소 시간 | `5.0초` | 가까운 목표에도 적용되는 최소 시간 |
| 최대 동기화 시간 | `60.0초` | 이를 초과해야 하는 이동은 거부 |

joint feedback이 누락됐거나 stale 상태면 일부 관절만 publish하지 않고 전체 요청을 거부한다.

관련 파일:

- `cyclo_brain/sdk/robot_client/robot_client/robot_client.py`
- `cyclo_brain/policy/common/runtime/main_runtime/control_loop.py`
- `cyclo_brain/policy/common/runtime/main_runtime/service_handler.py`

### 4.3 Pause/Resume stream handoff

Pause 중 사람 개입으로 로봇 자세가 변경되면 기존 policy buffer의 첫 action과 실제 자세 사이에 큰 차이가 생길 수 있다. 이를 막기 위해 Resume 시 현재 feedback에서 policy 첫 목표까지 source-rate ramp를 생성한다.

- position action은 fresh joint feedback에서 시작한다.
- velocity action은 0에서 시작한다.
- 동일한 `0.25 rad/s` 속도 제한을 적용한다.
- 60초를 초과하는 ramp가 필요하면 inference를 안전 정지한다.
- handoff가 끝날 때까지 뒤의 policy action을 임의로 건너뛰지 않는다.

## 5. TT-RTC runtime과 GR00T patch 변경

### 5.1 action profile별 delay 계약

기존 구현은 TT-RTC action shape를 사실상 `16x19`로 고정해서 처리했다. 현재는 checkpoint가 선언한 profile에 맞춰 delay 범위를 검증한다.

| action horizon × dimension | 일반 요청 delay | bootstrap delay |
|---|---:|---:|
| `16x19` | `0..6` | `0` |
| `32x16` | `0..6` | `0` |
| `20x16` | `6..8` | `0` |

Engine load response에 `rtc_min_delay_steps`, `rtc_max_delay_steps`를 포함하고 main runtime이 해당 값을 model action shape와 교차 검증한다.

관련 파일:

- `interfaces/srv/EngineCommand.srv`
- `cyclo_brain/policy/common/runtime/engine_process/protocol.py`
- `cyclo_brain/policy/common/runtime/engine_process/worker.py`
- `cyclo_brain/policy/groot/runtime/tt_rtc.py`

### 5.2 prefix 선택 모드

다음 prefix 모드를 추가했다.

- `fixed_first_6`
- `fixed_first_8`
- `latency_adaptive`

환경변수는 `CYCLO_TT_RTC_PREFIX_MODE`이다. 코드와 Docker 배포 기본값은 모두 `fixed_first_6`이다. RLT 실행 중에는 10-step MLP 출력 가운데 실행 큐에 남은 6개 action을 다음 VLA prefix로 사용한다.

### 5.3 temporal overlap

연속 요청 사이의 diffusion trajectory를 부드럽게 연결하기 위한 실험용 temporal overlap을 추가했다.

- 환경변수: `CYCLO_TT_RTC_TEMPORAL_OVERLAP_STEPS`
- Docker 기본값: `0`
- 현재 기본 배포에서는 비활성

활성화하면 이전 요청의 initial noise 일부를 다음 요청의 같은 시간 구간에 재사용한다. RLT action을 실행하거나 trajectory continuity가 끊기면 noise cache를 초기화한다.

관련 파일:

- `cyclo_brain/policy/groot/patches/isaac_gr00t_training_time_rtc.patch`
- `cyclo_brain/policy/groot/runtime/inference_engine.py`
- `cyclo_brain/policy/common/runtime/main_runtime/tt_rtc_timeline.py`

### 5.4 TT-RTC 응답 검증 강화

다음 조건에서는 응답을 queue에 넣지 않고 inference를 안전 일시정지한다.

- 요청 중 committed prefix가 변경됨
- 반환 action이 committed prefix를 보존하지 않음
- capture-to-enqueue deadline 초과
- RLT chunk 길이나 action dimension 불일치
- queue가 요청 당시 capture한 미래 action과 더 이상 일치하지 않음
- fixed prefix 모드에서 필요한 action 수가 부족함

Base와 RLT action을 전환할 때도 이미 실행된 prefix를 중복 적용하거나 action을 건너뛰지 않도록 handoff 검증을 추가했다.

### 5.5 runtime sampler 설정

`CYCLO_TT_RTC_NUM_INFERENCE_TIMESTEPS`로 runtime denoising step을 지정할 수 있게 했다. Docker 기본값은 checkpoint 학습 계약과 같은 4이며, model load 후 action head에 명시적으로 적용한다.

## 6. RLT Stage 1/2 학습 변경

### 6.1 camera key 호환

RLT Stage 1과 Stage 2 dataset loader가 실제 LeRobot video feature를 GR00T camera contract로 매핑하도록 변경했다.

예를 들어 데이터셋의 `observation.images.rgb.cam_head`를 GR00T가 사용하는 `cam_left_head` 입력으로 해석할 수 있다. 이전처럼 suffix가 정확히 일치해야만 통과하지 않으며, 모호하거나 충족할 수 없는 매핑은 명확한 오류로 거부한다.

관련 파일:

- `cyclo_brain/policy/groot/runtime/rlt_stage1_dataset.py`
- `cyclo_brain/policy/groot/runtime/rlt_stage2_dataset.py`

### 6.2 Stage 2 bundle false failure 수정

학습 프로세스가 10,000 step을 완료하고 artifact를 정상 생성했지만 Supervisor가 `16x19`만 허용해 99%에서 `Failed`로 표시하던 문제를 수정했다.

Stage 2 bundle 검증은 현재 다음 reference/action 계약을 허용한다.

- `(reference_horizon=16, action_dim=19)`
- `(reference_horizon=32, action_dim=16)`
- 공통 `chunk_length=10`
- `proprio_dim == action_dim`

artifact 검증 실패 시 단순 실패가 아니라 잘못된 path, 누락 artifact 또는 manifest contract 오류를 status message로 제공한다.

관련 파일:

- `docker/supervisor_api/rlt_stage2_service.py`
- `docker/supervisor_api/test_rlt_stage2_service.py`

### 6.3 Stage 1 Seed에서 GR00T checkpoint 자동 복원

Stage 1 Seed는 자신이 학습될 때 사용한 frozen GR00T checkpoint를 기록한다. Stage 2의 새 lineage를 시작할 때 Inference Settings에서 모델을 다시 선택하지 않았더라도 해당 checkpoint를 자동 사용하도록 UI를 수정했다.

이 변경으로 Seed가 준비됐는데 `Select the frozen GR00T checkpoint` 조건 때문에 Start 버튼이 동작하지 않던 문제가 해결됐다.

### 6.4 RLT 경로 정규화

Host 경로와 container 경로를 동일한 `/workspace/...` 계약으로 비교한다. Resume 후보는 `/workspace/checkpoint/rlt/stage2/` 아래의 bundle만 인정해 임의의 디렉터리를 RLT bundle로 잘못 사용하는 것을 막는다.

관련 파일:

- `orchestrator/ui/src/utils/workspacePath.js`
- `orchestrator/ui/src/features/offlineRL/components/OfflineRLTrainingSection.js`
- `orchestrator/ui/src/features/offlineRL/offlineRLSlice.js`

### 6.5 학습 container 권한과 cache

Jetson에서 UID/GID `1000:1000`으로 실행하는 RLT one-shot container가 CUDA device에 접근할 수 있도록 host `video` group을 추가했다.

또한 Stage 1/2 환경에 다음 값을 설정했다.

- `USER=cyclo_rlt`
- `LOGNAME=cyclo_rlt`
- `TORCHINDUCTOR_CACHE_DIR`
- `TRITON_CACHE_DIR`

관련 파일:

- `docker/docker-compose.yml`
- `docker/supervisor_api/rlt_stage1_service.py`
- `docker/supervisor_api/rlt_stage2_service.py`

## 7. LeRobot v2.1 학습 호환

Offline RL UI에서 LeRobot v2.1과 v3.0을 모두 Training Data Epoch로 선택할 수 있게 했다.

v2.1 데이터셋을 선택하면 Supervisor가 다음 절차를 수행한다.

1. 원본 dataset의 `meta/info.json` digest를 계산한다.
2. 원본을 수정하지 않고 private working directory에 hard link 또는 copy한다.
3. LeRobot container에서 v2.1 → v3 변환을 실행한다.
4. 변환 결과를 검증한다.
5. `/workspace/lerobot/.cyclo_v30_compat`에 cache한다.
6. 같은 원본 digest에는 기존 cache를 재사용한다.

이 동작은 RLT뿐 아니라 Offline RL 및 imitation learning dataset validation에도 적용된다.

관련 파일:

- `docker/supervisor_api/app.py`
- `orchestrator/ui/src/features/offlineRL/components/OfflineRLLeRobotDataset.js`
- `orchestrator/ui/src/features/offlineRL/components/OfflineRLTrainingSection.js`

## 8. Inference Record, Intervention Record, Total Record

### 8.1 녹화 모드

| 모드 | 기록 범위 |
|---|---|
| Inference Record | policy rollout 구간만 별도 episode로 기록 |
| Intervention Record | 사람 개입 구간을 별도 episode로 기록 |
| Total Record | policy → 사람 개입 → policy 복귀를 하나의 연속 episode로 기록 |

Total Record에는 `recording_source:total` tag를 넣어 서버와 UI가 연속 episode 범위를 구분한다.

### 8.2 Intervention UI

다음 기능을 UI에 추가했다.

- A3/Mini leader 선택
- Mini standby 준비와 종료
- Intervention 시작, 종료, 저장, 취소, 재개
- Total Record에서 policy와 intervention mode 전환
- routing fault 표시와 guarded reset
- 사용자 입력 F2 operator pose 이동
- 서버 상태 지연 또는 일시적인 응답 손실에 대한 제한된 retry

녹화 저장 후 video 변환이 늦게 끝나는 경우 UI가 최대 약 40초 동안 authoritative `READY` 상태를 기다리도록 변경했다. ROS stop 응답이 먼저 도착했다는 이유만으로 저장 실패를 표시하지 않는다.

관련 파일:

- `orchestrator/ui/src/components/InferenceRecordingControls.js`
- `orchestrator/ui/src/components/InferenceRecordingControls.test.js`
- `orchestrator/ui/src/utils/interventionApi.js`

## 9. 기존 Record dataset에 inference episode 이어서 기록

`TaskInfo.recording_folder`를 추가해 inference recording target을 명시할 수 있게 했다.

- 허용 대상은 `/workspace/rosbag2` 바로 아래의 `Task_*_MCAP` 폴더이다.
- nested path, `..`, control character, 지나치게 긴 이름은 거부한다.
- 기존 dataset을 선택하면 기존 episode 수 다음 번호부터 기록한다.
- 새 이름을 입력하면 timestamp가 포함된 표준 Record folder를 만든다.
- `DatasetInfo.subtask_instruction[]`을 통해 기존 main/subtask plan을 UI로 복원한다.
- 기존 dataset의 subtask plan은 recording 중 변경하지 못하도록 잠근다.

Raw MCAP root는 `/workspace/rosbag2`로 명확히 분리하고, 기존 Hugging Face metadata root와 혼용하지 않도록 `DataManager`와 `RecordingService`를 수정했다.

관련 파일:

- `interfaces/msg/DatasetInfo.msg`
- `interfaces/msg/TaskInfo.msg`
- `cyclo_data/cyclo_data/recorder/session_manager.py`
- `cyclo_data/cyclo_data/services/recording_service.py`
- `cyclo_data/cyclo_data/editor/episode_editor.py`
- `orchestrator/ui/src/features/offlineRL/components/OfflineRLInferenceWorkspace.js`
- `orchestrator/ui/src/utils/inferenceRecordingFolder.js`

## 10. Joystick/pedal recording trigger

F2 설정에 다음 입력을 추가했다.

- tact trigger: `/leader/joystick_controller/tact_trigger`
- middle pedal: `/leader/foot_switch/middle_pedal`
- `require_middle_pedal: true`

middle pedal을 누른 동안에만 tact recording trigger를 허용한다.

- 오른쪽 tact: recording 시작 또는 저장
- 왼쪽 tact: 활성 recording 취소
- inference 중에는 inference-recording semantics를 사용한다.
- Record/Playground에서는 segment recording semantics를 사용한다.

관련 파일:

- `shared/shared/robot_configs/f2_config.yaml`
- `orchestrator/orchestrator/internal/communication/communicator.py`
- `orchestrator/orchestrator/orchestrator_node.py`

## 11. Action 기록 동기화

좌·우 팔 action은 같은 control tick에서 발행되지만 rosbag timestamp가 수 ms 정도 역전될 수 있다. 기존 timestamp 기반 병합은 이 경우 다른 tick의 좌·우 action을 섞을 가능성이 있었다.

현재는 다음 조건에서 ordinal pairing을 사용한다.

- 두 개 이상의 action topic이 있다.
- stream별 sample 수가 같거나, 두 팔 중 한쪽에 마지막 sample 하나만 더 있다.
- 같은 ordinal의 최대 timestamp 차이가 50ms 이하이다.
- filter 실패가 없다.

각 pair의 commit time은 두 topic 중 늦은 timestamp를 사용한다. 한쪽에만 마지막 sample이 남으면 완전한 action을 구성할 수 없으므로 해당 sample을 버린다. Mobile idle처럼 stream rate가 다른 경우에는 기존 timestamp commit-clock 방식을 사용한다.

또한 converter는 raw policy topic이 아니라 robot config의 `record_topic`, 즉 arbiter가 선택한 실제 실행 action을 읽는다.

관련 파일:

- `cyclo_data/cyclo_data/converter/base_converter.py`
- `cyclo_data/tests/converter/test_action_sync.py`

## 12. LeRobot 변환 중간 파일 격리

기존 변환 과정은 raw rosbag dataset 아래에 `{episode}_converted` 폴더를 만들었다. 현재 중간 파일은 다음 private cache에 생성된다.

```text
/workspace/lerobot/.conversion_cache/<source-dataset-name>/
```

변환이 끝나면 해당 source dataset의 cache만 제거한다. 따라서 `/workspace/rosbag2` 원본 tree를 변환 중간 파일로 오염시키지 않으며, 잘못된 recursive cleanup이 원본 episode를 건드릴 가능성을 줄였다.

관련 파일:

- `cyclo_data/cyclo_data/converter/pipeline_worker.py`
- `cyclo_data/tests/converter/test_source_cleanup_after_conversion.py`

## 13. UI와 상태 동기화

### 13.1 `SYNCING` 상태 표시

Inference UI는 `SYNCING`을 모델이 load된 상태로 취급한다. 이 상태에서는 Stop을 허용하고, Start/Resume을 중복 실행하지 않는다. Orchestrator는 최신 inference phase를 보관하고 주기적으로 다시 publish해 late subscriber가 READY/PAUSED/SYNCING 상태를 놓치지 않도록 한다.

### 13.2 경로 정규화

UI가 다음 형태의 경로를 `/workspace/...`로 정규화한다.

- 이미 정규화된 container path
- Docker workspace host path
- repository symlink를 포함한 host path
- Supervisor가 제공한 host/container mount 정보

관련 파일:

- `orchestrator/ui/src/utils/workspacePath.js`
- `orchestrator/ui/src/utils/workspacePath.test.js`

### 13.3 RLT preload 안전성

UI에서 RLT toggle이 켜져 있더라도 bundle path가 비어 있으면 base-only inference로 정규화한다. 오래된 UI state 때문에 정상 base policy deploy가 실패하지 않도록 했다.

## 14. Docker와 `groot_server` 설정

`groot_server` 서비스에 추가된 주요 설정은 다음과 같다.

```yaml
group_add:
  - "${VIDEO_GID:-44}"

environment:
  - CYCLO_TT_RTC_PREFIX_MODE=${CYCLO_TT_RTC_PREFIX_MODE:-fixed_first_6}
  - CYCLO_TT_RTC_NUM_INFERENCE_TIMESTEPS=${CYCLO_TT_RTC_NUM_INFERENCE_TIMESTEPS:-4}
  - CYCLO_TT_RTC_TEMPORAL_OVERLAP_STEPS=${CYCLO_TT_RTC_TEMPORAL_OVERLAP_STEPS:-0}
```

의미는 다음과 같다.

- `VIDEO_GID`: RLT training container의 Jetson CUDA device 접근 권한
- `CYCLO_TT_RTC_PREFIX_MODE`: runtime latency에 따른 prefix 선택
- `CYCLO_TT_RTC_NUM_INFERENCE_TIMESTEPS`: inference sampler denoising step override
- `CYCLO_TT_RTC_TEMPORAL_OVERLAP_STEPS`: 실험용 동일 시간 overlap. 기본 비활성

관련 파일:

- `docker/docker-compose.yml`
- `docker/test_dockerfiles.py`

## 15. 테스트 추가와 현재 검증 상태

변경된 테스트 파일은 36개이며 다음 범위를 다룬다.

- 초기 자세 동기화의 속도 제한, stale joint state, current-pose hold
- Pause/Resume feedback handoff ramp
- command-source arbiter 전환과 실패 처리
- TT-RTC profile별 delay, prefix, timeout, queue 교체, RLT handoff
- `32x16` RLT Stage 1/2 dataset과 camera alias
- Stage 2 bundle 검증과 상세 오류
- LeRobot v2.1 호환 변환
- 기존 recording folder 재사용과 episode 번호 연속성
- joystick middle-pedal interlock
- action ordinal pairing
- Intervention/Total Record UI lifecycle
- workspace host/container path 정규화

이번 문서 작성 시점에 확인한 결과:

| 검증 | 결과 |
|---|---|
| `git diff --check` | 통과 |
| Python `compileall` | 통과 |
| Control loop, engine protocol, service handler, TT-RTC, RobotClient unittest | 130개 통과 |
| shared config pytest | 호스트에 pytest가 없어 이번 점검에서는 미실행 |
| UI Jest 테스트 | 호스트에 npm이 없어 이번 점검에서는 미실행 |
| 실제 F2 closed-loop 통합 검증 | 아직 완료로 판단할 수 없음 |

## 16. 현재 생성된 RLT 산출물

현재 확인된 Stage 2 bundle은 다음과 같다.

```text
/workspace/checkpoint/rlt/stage2/steps_0010000_1e5a2bae65e1
```

주요 계약:

- `reference_horizon=32`
- `action_dim=16`
- `chunk_length=10`
- `completed_critic_updates=10000`
- `completed_actor_updates=5000`
- training batch size `1`
- qualification: `training_only_not_deployment_validated`

Bundle 생성과 검증은 완료됐지만 qualification은 실제 로봇 배포 검증 완료를 의미하지 않는다. Real Robot에서 RLT action을 사용하려면 명시적인 operator override와 별도의 closed-loop 검증이 필요하다.

## 17. 아직 포함되지 않은 사항

여러 에피소드의 recorded observation을 RLT bundle에 넣어 자동 평가하는 전용 multi-episode evaluator는 아직 추가하지 않았다. 기존 GR00T `open_loop_eval.py`는 base GR00T checkpoint의 action MSE/MAE 평가는 지원하지만 Cyclo RLT Stage 2 bundle을 직접 load하지 않는다.

따라서 다음 두 검증은 별도 작업이다.

1. RLT adapter를 연결한 offline multi-episode 평가 도구
2. 실제 로봇에서 여러 번 closed-loop rollout하여 성공률과 intervention 비율을 측정하는 검증

## 18. 커밋 전 주의사항

현재 변경은 하나의 큰 미커밋 작업트리에 모여 있다. 커밋할 때는 최소한 다음 단위로 분리하는 것이 적절하다.

1. ROS interface 및 초기 자세 동기화
2. F2 arbiter와 Intervention/Total Record
3. TT-RTC runtime과 GR00T patch
4. RLT Stage 1/2 dataset 및 bundle 검증
5. LeRobot v2.1 호환과 변환 cache
6. Recording folder, subtask, action sync
7. UI 및 테스트

특히 ROS interface 변경, `groot_server` patch, F2 topic 변경은 서로 다른 버전이 동시에 배포되지 않도록 같은 release 묶음으로 관리해야 한다.
