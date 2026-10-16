# F2 RLT 데이터 수집·replay 연결 수정 계획

작성: 2026-09-28 (KST)

## 0. 범위와 현재 상태

- 이 문서는 F2 실제 소스, 원본 녹화, LeRobot Parquet, replay tensor, 학습 bundle을 읽어 작성한 **수정 계획**이다. 아래 변경 사항이 이미 구현됐다는 뜻이 아니다.
- 서버: `robotis@ffw-snpr48c9004.local`
- 저장소: `/home/robotis/cyclo_intelligence`
- 이번 요청에서 F2에 변경하는 것은 이 문서뿐이다. 운영 코드, 설정, 데이터, 모델을 수정하거나 로봇·학습 작업을 중단하지 않는다.
- 로컬/F2 전체 동기화 및 로컬에서 진행 중인 변환 코드 수정과 별개다.

## 1. 이번 문제 데이터와 확인 결과

데이터셋:

`/home/robotis/cyclo_intelligence/docker/workspace/lerobot/Task_900003_Inference_0928_success11-25_failure26-40_merged_lerobot_v21`

컨테이너 경로는 `/workspace/lerobot/Task_900003_Inference_0928_success11-25_failure26-40_merged_lerobot_v21`이다.

### 1.1 원본/변환 데이터

| 항목 | 확인 결과 |
|---|---|
| LeRobot 규격 | v2.1, 15 Hz, 30 episode, 5,516 frame |
| 성공 | 변환 episode 0~14, 2,309 frame, 전부 `human` 라벨 |
| 실패 | 변환 episode 15~29, 3,207 frame, 전부 `vla` 라벨 |
| 성공 원본 | `Task_900003_Inference_0928_MCAP_intervention_motion_trimmed/11`~`25` |
| 실패 원본 | `Task_900003_Inference_0928_MCAP/26`~`40` |
| state | 22차원: 양팔·그리퍼 16 + head 2 + lift 1 + 이동 관련 3 |
| action | 양팔·그리퍼 16차원 |
| 기타 | 영상 3개, timestamp, episode_success, action_source, task/subtask/index |
| 녹화 당시 token/reference/MLP output | 이번 원본과 변환 데이터에서 RLT sidecar 없음 |

`vla`는 저장된 라벨이다. 현재 converter는 intervention Bool의 false를 `vla`로 해석하므로 이 라벨만으로 실제 VLA/MLP 실행 주체를 입증할 수 없다.

최근 원본 `Task_900003_Inference_0928_MCAP`의 41 episode와 intervention-trimmed의 26 episode에서 RLT 폴더/NPZ가 없음을 확인했다. 이번 누락은 LeRobot 변환에서만 발생한 것으로 볼 수 없다.

### 1.2 Prepare replay 후 추가된 데이터

`rlt/replay_cache/replay.pt`와 `manifest.json`이 존재한다. 2,779개 시점의 feature 추출로 2,645개 transition을 생성했다.

| tensor | shape | 출처 |
|---|---|---|
| z_rl | [2645, 2048] | 이번 Prepare replay에서 재추출 |
| proprio | [2645, 16] | 녹화 state 선택·정규화 |
| reference_actions | [2645, 10, 16] | 이번 Prepare replay에서 새 VLA 예측 |
| executed_actions | [2645, 10, 16] | LeRobot action 정규화·window 구성 |
| reward / bootstrap_discount | 각각 [2645, 1] | 성공 라벨·종료 위치로 계산 |
| next_z_rl / next_proprio / next_reference_actions | 현재 입력에 대응하는 다음 상태 shape | 다음 관측의 입력 구성 |

이 cache는 **수집 당시 입력의 원본 기록이 아니라 후처리로 만든 feature replay**다. actor_candidate/당시 MLP 출력은 포함하지 않는다. 모든 tensor의 finite 여부는 확인했다.

사람 성공 구간 1,099 transition에서 reference_actions와 executed_actions가 정확히 동일한 chunk는 0개다. 원본 cache에 data_validation metadata가 없다.

## 2. 현재 코드에서 실제로 일어나는 일

### 2.1 녹화

- `cyclo_data/cyclo_data/services/recording_service.py`: task_type이 inference일 때 RLTRecorder를 시작한다.
- `cyclo_brain/policy/groot/runtime/inference_engine.py`: `capture_context = bool(recording_id and action_policy_mode == 'rlt')` 조건으로 모델 입력 context를 수집한다.
- `cyclo_brain/policy/groot/runtime/rlt_adapter.py`: token, proprio, VLA reference, 선택된 MLP reference, MLP output을 context로 만든다.
- `cyclo_data/cyclo_data/recorder/rlt_recorder.py`: 수신한 trace를 NPZ/events.jsonl로 기록한다. 패킷이 없으면 필요한 입력이 자동 생성되지 않는다.

따라서 기본 VLA 실행 및 사람 개입 전 구간의 입력이 자동으로 저장되는 구조가 아니다. 과거 RLT 녹화에는 실제로 다음 필드가 있었다:

`z_rl`, `proprio`, `reference_actions`, `mlp_reference`, `action_mean`, `physical_action_chunk`, `physical_vla_reference_chunk`, `physical_prefix`.

그러나 sidecar가 존재해도 command event만 있고 token을 포함한 inference event가 없는 episode가 있다. 폴더 존재만으로 학습 가능 판정을 하면 안 된다.

### 2.2 준비·검증·학습

- `rlt_stage2_replay_cli.py`: cache가 없으면 GR00T와 encoder를 로드하고 replay를 생성한다.
- `rlt_stage2_dataset.py::GR00TRLTStage2Extractor.extract`: backbone + encoder뿐 아니라 action head도 호출한다. 사람 구간인지와 무관하게 VLA reference를 생성한다.
- `rlt_data_validation.py::prepare_references`: 저장 replay에서 사람 구간 reference를 executed_actions로 교체한다. 원본과 다른 검증 결과 replay를 만든다.
- `rlt_stage2_training_cli.py`: 현재 주 학습 경로는 load_saved_replay를 사용한다. 파일에 남은 구 `_materialize` 함수와 설명이 실제 현재 호출 경로를 의미하지는 않는다.
- `algorithm/rl/rlt/stage2.py`: Actor warmup은 `MSE(actor(z, state, reference), reference)`이다. LeRobot action을 자동으로 별도 정답으로 사용하는 코드가 아니다.

데이터셋 루트의 `validation_report.json`은 LeRobot 형식/영상 길이 등의 검사 결과다. RLT 사람 정답 교정·학습 입력 검증 완료와 구분해야 한다.

## 3. 단계별로 필요한 필드

모델은 schema 1, token + state + reference 10개 → action 10개를 기준으로 한다.

| 필드 | Actor warmup | Critic warmup | RL |
|---|---|---|---|
| 현재 z_rl / proprio | 필수 | 필수 | 필수 |
| 현재 actor_reference | 필수 | Q 회귀에는 불필요 | 필수 |
| imitation_target | 필수 | 불필요 | reference loss 사용 시 필수 |
| 실제 behavior_actions | 정답 구성에 사용할 수 있음 | 필수 | 필수 |
| reward / bootstrap_discount / terminal | 불필요 | 필수 | 필수 |
| next_z_rl / next_proprio / next_actor_reference | 불필요 | 비종료 TD transition에서 필수 | 비종료 TD transition에서 필수 |
| 과거 actor_candidate | 진단용 | 별도 필수 아님 | 별도 필수 아님 |

Critic의 현재 입력은 token + state + behavior action이다. reference를 Critic 입력에 추가하는 모델 변경을 이 계획에 포함하지 않는다.

next_z_rl은 10개 실제 action 이후의 관측을 표현한다. 저장된 해당 시점 token을 연결하면 되며, 매번 재추론해야 한다는 뜻이 아니다. 값이 없다는 이유로 terminal/zero bootstrap을 임의 생성하면 안 된다.

## 4. 수집 데이터 계약: LeRobot + 별도 RLT sidecar

영상·state·action은 기존 LeRobot/MCAP 경로를 유지한다. 모델 입력과 연결 정보만 별도 숫자 sidecar에 기록한다. 대형 프레임별 NPZ 폭증을 피하기 위해 token/context는 관측·요청 단위로 저장하고, command stream은 묶어서 저장하는 방식을 검토한다.

### 4.1 관측/추론 레코드

필수 식별·정렬 정보:

- schema_version, recording_id, episode/segment ID
- observation_id, request_id, producer_id
- observation timestamp와 timebase, 추론 시작/완료 timestamp
- 실제 state 관측 timestamp, 카메라 timestamp
- model/encoder/normalization/action-codec fingerprint

모델 입력/출력:

- z_rl: 해당 관측에서 계산한 token
- raw_state: 기존 녹화 관측과 연결; normalized proprio도 저장
- raw_vla_reference: VLA가 생성한 전체 normalized chunk — 생성했을 때 보존
- selected_vla_reference: Actor에 제공할 10개와 원본 chunk 내 offset
- actor_candidate: MLP가 생성한 normalized 출력 — 생성한 경우에만 저장
- physical candidate/reference: 진단 시 필요하다면 저장; domain을 명시
- TT-RTC delay/prefix와 policy mode

명칭만 바꾸어 과거 실행 action을 VLA의 원래 예측으로 위장하지 않는다. 재생성 feature에는 extraction provenance를 별도로 남긴다.

### 4.2 실행 레코드

- observation/request ID와 연결되는 command/실행 구간 ID
- 실제 발행한 command, command timestamp, publish 성공 여부
- action별 source: vla / mlp / human / policy / unknown
- queue 수락·취소·중단·교체와 prefix 실행 정보
- episode outcome, 종료 timestamp, 기록 누락/유실 수

command는 목표 관절값이고 joint_states는 관측된 위치다. 두 값을 혼용하지 않는다. MLP 출력 chunk가 저장됐다는 사실만으로 모든 action이 실행됐다고 판단하지 않는다.

### 4.3 모드별 동작

| 모드 | 수집 시 저장할 입력 | 실행 action |
|---|---|---|
| 기본 VLA | 같은 backbone 결과에서 token 추출, 이미 생성한 VLA reference 보존, state 저장 | 실제 선택·발행한 VLA 명령 |
| RLT | token/state/VLA reference/선택한 10개/MLP candidate 보존 | 실제 발행한 MLP 명령; 개입·교체 구간 분리 |
| 사람 개입 | 영상/state와 token 관측 유지 | 사람이 발행한 명령 |

사람 개입에서는 VLA action head를 reference 생성 목적으로 실행할 필요가 없다. 원본 RLT 방식은 사람 action을 reference로 사용한다. 다만 token은 필요하므로, 사후 feature 추출을 금지하려면 개입 중에도 학습 transition에 필요한 관측 시점의 backbone + frozen encoder 실행을 유지해야 한다.

이는 로봇 제어를 VLA에 돌려준다는 의미가 아니다. 사람 제어와 feature 수집은 분리한다. 수집 지연 때문에 제어 loop를 막지 않으며, 처리하지 못한 관측은 누락으로 명시한다. 기존에 생성한 동일 관측 embedding/token은 재사용한다.

VLA-only 시연도 RLT 학습용으로 수집하려면 frozen encoder 선택이 필요하다. 일반 VLA용 녹화에는 이를 강제하지 않고 RLT 입력 수집 여부를 명시한다. encoder/model이 바뀌면 이전 token을 무조건 재사용할 수 없다.

## 5. reference와 imitation 정답의 의미

원본 RLT Algorithm 1을 기본 의미로 유지한다:

- 정책 구간: 저장 VLA reference를 actor_reference와 imitation_target으로 사용한다.
- 사람 구간: 실제 사람 action을 actor_reference와 imitation_target으로 사용한다.
- Critic에는 항상 해당 구간의 behavior_actions를 넣는다.

필드 자체는 raw_vla_reference, actor_reference, imitation_target, behavior_actions로 분리하여 원본 값과 학습용 선택 결과를 구별한다. 이 분리는 provenance를 보존하기 위한 것이며 Actor 입력을 강제로 VLA reference로 유지하는 다른 알고리즘을 자동 적용한다는 뜻이 아니다.

10개 안에서 source가 섞이면 시점별로 구분한다. 확인되지 않은 source는 human/vla로 추정하지 않는다. Bool false는 비개입이라는 증거이지 VLA와 MLP를 구별하는 증거가 아니다.

## 6. replay 조립: 모델 forward 없이 실행

1. 관측/context와 실제 command 기록을 ID·timestamp로 연결한다.
2. 제어 시간축에서 유효한 10-action 구간을 만든다. 100 Hz 명령과 15 Hz 학습 grid의 대응을 명시한다.
3. 해당 구간 시작의 token/state/reference와 실제 behavior를 연결한다.
4. 사람 개입 여부에 따라 actor_reference/imitation_target을 선택한다.
5. 실제 10-action 종료 후의 next observation/token/state/reference를 연결한다.
6. episode outcome과 종료 위치로 기존 reward/discount 규칙을 계산한다.
7. 원본→변환 frame mapping과 모델 fingerprint를 포함해 replay를 저장한다.

TT-RTC의 요청 시점, prefix 소비 시점, 새로운 action 실행 시작을 구분한다. 다음 request의 token을 무조건 현재 chunk 종료 후 상태로 간주하지 않는다. 실제 정렬이 증명되는 transition만 TD 학습에 사용한다.

Actor warmup에는 다음 상태가 없어도 현재 입력·정답이 완전하면 사용할 수 있어야 한다. 반면 불완전한 TD transition은 원인과 개수를 보고하고 제외한다. terminal은 실제 episode 종료에만 사용한다.

저장 관측 간격이 sparse한 경우 기존 stride=2 window 전체를 만들 수 있다고 가정하지 않는다. 우선 저장된 유효 anchor로 학습하고, 더 촘촘한 transition이 필요하면 수집 단계에서 관측/token 빈도를 설계한다. 자동 사후 VLA forward로 조용히 보충하지 않는다.

## 7. 검증·UI의 역할

- 데이터 검증: 저장 필드 확인 + 정렬 + 단계별 학습 가능 여부 + 사람 정답 반영 + replay 조립.
- Actor warmup 가능 / TD 학습 가능을 구분해 보고한다.
- token 누락, reference 누락, next 관측 누락, source 불명, 모델 불일치를 별도 집계한다.
- 검증 통과 결과와 선택 데이터/model/encoder를 연결하고, 다른 cache로 학습이 우회되지 않게 한다.
- 데이터 편집/trim 후 frame mapping과 cache 유효성을 다시 검사한다.
- 저장 입력을 쓰는 주 경로에는 GR00T forward fallback을 두지 않는다.
- 과거 데이터 feature 재생성은 별도 명시적 기능으로 분리한다. 필요한 token만 추출할 수 있어야 하며, 사람 구간의 불필요한 reference 재예측은 생략한다.

## 8. 현재 학습 문제: 확인된 사실과 가설

### 8.1 확인된 학습 이력

| 단계 | bundle | 실행 |
|---|---|---|
| Actor warmup | steps_0005000_74d372d543b1_20260928062907 | success_only, 1,099 eligible row, 5,000 Actor update |
| Critic warmup | steps_0005000_566deaddf70a_20260928063718 | 같은 2,645-row replay, 5,000 Critic update |
| RL | steps_0005000_64a112711d5b_20260928064017 | 같은 replay, 5,000 Critic / 2,500 Actor 추가 update |

세 bundle의 replay에는 data_validation metadata가 없다. Actor warmup은 성공한 사람 관측을 선택했지만 **사람 action 대신 재생성된 VLA reference를 모방**했다. success_only는 행 선택이고 imitation 정답 선택이 아니다.

### 8.2 저장 replay에 대한 CPU Actor 평가

실제 저장 weight로 계산했다. GR00T를 실행하거나 로봇 명령을 발행하지 않았다. 아래는 normalized action의 원소 RMSE이며 미터/라디안 단위 또는 실제 성공률이 아니다.

| 성공한 사람 구간 1,099 row | reference와 RMSE | 사람 behavior와 RMSE |
|---|---:|---:|
| Warmup Actor | 0.012577 | 0.086816 |
| RL Actor | 0.025534 | 0.089048 |
| VLA reference 자체 | 0 | 0.087105 |

Warmup Actor가 reference는 가깝게 모방했지만 사람 action과의 차이를 거의 줄이지 않았다는 증거다. RL 후 사람 action 오차도 감소하지 않았다. 다만 사람 궤적과의 오차 증가만으로 RL 정책의 실제 성능 저하를 단정할 수는 없다.

같은 성공 관측에서 RL Critic Q1 평균은 사람 behavior 약 0.38032, Actor action 약 0.38020, VLA reference 약 0.38080이었다. 이 후보들의 평균 점수 차이는 작다. 이 숫자만으로 Critic 전체가 잘못됐다고 결론내릴 수 없으며, 관측별 action 민감도와 gradient를 추가 확인해야 한다.

기존 shadow evaluation은 Actor-reference 차이와 finite 여부 중심이다. 사람 성공 궤적 재현이나 end-effector 하강을 검증한 결과가 아니다.

### 8.3 아직 확정하지 않은 부분

- 사용자가 관측한 ‘내려가지 않고 위에서 머무는’ 동작의 실제 배포 bundle과 요청 시점 출력.
- VLA reference 자체가 상단에 머무는지, Actor 출력/denormalization/command 선택 중 문제가 생기는지.
- TT-RTC 학습·추론 정렬: 현재 준비는 reference 앞 10개, TT-RTC 추론은 delay offset 뒤 10개를 사용한다. 이 차이의 실제 영향은 별도 검증한다.
- 성공=human, 실패=vla로 완전히 나뉜 데이터에서 state 분포 차이가 Critic 학습에 미치는 영향.

따라서 ‘reference 숫자가 손상됐다’거나 ‘그것만 고치면 반드시 내려간다’고 확정하지 않는다. 확인된 우선 문제는 **의도한 사람 정답이 학습에 연결되지 않았다는 것**이다.

## 9. 구현 우선순위와 현재 데이터 복구

### P0 — 이미 생성된 replay 재사용 및 정답 경로 수정

1. 이번 replay의 token/state/next 입력을 재사용한다. GR00T 재추론하지 않는다.
2. 사람 source frame과 behavior를 연결해 사람 reference/정답을 적용한다. 원본 VLA 예측은 보존한다.
3. 모든 train 시작 경로에서 교정된 replay를 일관되게 사용하도록 검증 결과 연결을 확인한다.
4. 성공 episode를 분리해 학습/평가한다. 같은 episode의 overlapping window가 양쪽에 섞이지 않게 한다.
5. 수정한 정답으로 Actor warmup을 새로 수행하고, 사람 action과의 오차·관절 순서·단위·FK 궤적을 확인한다.
6. 확인 후 Critic/RL을 진행한다. 기존 잘못된 정답으로 학습한 weight를 정답 수정 없이 계속 학습하는 것으로 대체하지 않는다.

### P1 — 수집 시 입력 누락 제거

- VLA와 RLT 모두 같은 관측의 token/reference 저장.
- 사람 개입 중 feature 수집 경로 마련.
- command/action source와 관측 ID 정렬, writer 유실·완료 summary 점검.
- LeRobot 변환 시 sidecar와 원본 frame/timestamp mapping 보존.

### P2 — 성능 진단 및 새 실행 데이터

- 사람 행동, VLA reference, warmup Actor, RL Actor를 같은 관측에서 비교한다.
- FK는 실제 URDF·관절 순서·단위와 도구 TCP를 확인한 뒤 사용한다.
- Actor 예측이 내려가는데 로봇이 안 내려가면 policy 선택·TT-RTC queue·발행 명령을 점검한다.
- 정답·정렬 문제를 해결한 뒤 reference weight, loss reduction, Critic 안정화 등을 비교한다.
- 새 Actor 실행 데이터로 replay를 보강한다. 같은 소량의 고정 replay에서 update 수만 늘리는 것을 기본 해결책으로 삼지 않는다.

## 10. 완료 기준

- 기본 VLA/RLT/사람 개입 수집 각각에서 단계별 필수 입력을 확인할 수 있다.
- 저장 입력이 완전한 데이터의 검증·replay 조립·세 단계 학습에서 GR00T forward 횟수가 0이다.
- 사람 구간의 reference/정답이 기록된 사람 action과 일치한다.
- Critic의 behavior가 예측 candidate로 대체되지 않는다.
- next 상태 누락이 가짜 terminal로 처리되지 않는다.
- 모델/encoder/codec 변경, frame trim, 누락 패킷을 검증에서 탐지한다.
- 실제 동작 개선은 별도 평가로 확인하며 단순 finite/형식 통과로 대체하지 않는다.

원본 RLT의 사람 reference 교체 근거: https://arxiv.org/html/2604.23073v1#S4.SS2 (Algorithm 1).
