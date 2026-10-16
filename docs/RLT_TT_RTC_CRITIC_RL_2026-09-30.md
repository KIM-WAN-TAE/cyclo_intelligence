# F2 TT-RTC Critic/RL replay

2026-09-30. F2 소스를 기준으로 구현. 로컬 cyclo_intelligence 동기화는 하지 않음.
앞선 Actor-only 단계: [작업 기록](RLT_TT_RTC_ACTOR_STAGE1_2026-09-30.md).
이 문서는 그 단계 뒤에 추가된 Critic/RL 구현을 설명한다.

## 실행 의미

- 요청 시점의 관측 state / RL token을 사용한다.
- 남은 실행 prefix 6개로 TT-RTC reference를 만들고 prefix 뒤 10개를 MLP에 넣는다.
- MLP action 10개는 모두 실행 대상이다.
- 앞 4개 실행 후 관측으로 다음 추론을 요청한다. 남은 6개가 다음 prefix다.
- Critic은 기존처럼 RL token + state + action 10개를 입력받는다.
- Critic 학습 action은 기록된 실제 실행 명령이다. 사람 데이터면 사람 명령을 쓴다.
- Actor의 RL 업데이트에서는 현재 Actor가 만든 action을 Critic에 넣는다.

## Fresh dataset replay

Actor warmup: replay_mode=tt_rtc_actor.
Critic warmup 또는 RL: replay_mode=tt_rtc_rl.
Resume에서도 Prepare replay를 사용할 수 있다. 검증된 Resume bundle의 GR00T와 encoder를 사용한다.
가중치 Resume와 replay 선택은 분리한다. 명시적 replay source가 없고 선택한 모든 dataset에
해당 단계의 TT replay가 있으면 dataset replay를 우선한다. 가중치는 Resume bundle에서 이어받는다.
Prepare 버튼은 기존 명시적 Saved replay source 선택을 비워 새 dataset replay를 사용하게 한다.
직접 지정한 saved replay bundle 또는 Data validation 결과는 명시적 선택으로 우선한다.

저장 경로:
- Actor: <dataset>/rlt/tt_rtc_actor_v1/replay_cache
- Critic/RL: <dataset>/rlt/tt_rtc_transition_v1/replay_cache

기존 legacy replay와 Actor replay를 덮어쓰지 않는다.
Actor TT replay가 이미 있으면 tensor를 재사용해 Critic/RL replay를 만든다.
이 경로는 GR00T policy를 import/로드하거나 forward하지 않는다.
TT feature 자체가 없으면 최초 준비에서만 frozen GR00T TT-RTC + encoder로 추출한다.
학습 프로세스에서는 VLA inference를 수행하지 않는다.

## 저장 tensor

z_rl, proprio, reference_actions, executed_actions,
committed_prefix, imitation_mask,
reward, bootstrap_discount, next_z_rl, next_proprio,
next_reference_actions, next_committed_prefix.

현재/다음 prefix는 감사 및 구간 추적용이다. 현재 Critic의 입력 차원을 늘리지 않았다.
replay_role=tt_rtc_transition/v1, 지원 단계=actor_warmup/critic_warmup/rl.
Actor warmup은 human mask가 있는 정답 슬롯만 사용한다.
Critic/RL은 사람/VLA/MLP 실행 표본을 사용할 수 있다.
RL의 실패 표본 imitation loss=0과 성공 표본 executed-action 추종 정책은 유지한다.

## 다음 입력과 보상

고정 prefix 6, output 10, 15 Hz의 끊김 없는 실행 주기를 기록된 sequence에서 재구성한다.
요청 사이 간격은 prefix 6 + 새 action 앞 4 = 10 control step이다.
next_z_rl/state/reference는 바로 그 다음 요청 관측의 저장된 TT 입력에서 가져온다.
reference는 다음 prefix 조건을 사용한 결과이며 현재 reference를 단순히 잘라 재사용하지 않는다.

일반 표본: 구간 reward=0, bootstrap_discount=gamma^10.
성공 보상은 에피소드 종료 +1, 실패는 0이라는 기존 규칙을 유지한다.

끝부분에서 다음 표본의 완전한 action 10개가 없으면, 현재의 완전한 action 10개는 유지하고
실제 기록 종료까지의 할인된 return을 Critic target으로 사용한다.
성공 reward=gamma^(남은 control step 수-1), 실패 reward=0, bootstrap_discount=0.
이는 기록된 후속 행동의 terminal return을 이용하는 backup이다. 다음 요청이 곧 종료라고 표시하지 않는다.
없는 action을 padding하지 않고, 실제 마지막 성공 보상을 버리지 않는다.
이 경우 next tensor는 사용하지 않는 0 값이며 row target_kind=observed_terminal_return으로 구분한다.
일반 TD row는 target_kind=decision_td다. target_end_frame_index/elapsed_steps를 함께 기록한다.

## 적용 범위

현재 구현은 고정 prefix 6의 오프라인 sequence 재구성이다.
실제 inference의 가변 prefix/hold/관측 지연을 request timestamp 로그로 복원하는 기능은 포함하지 않는다.
Critic이 prefix를 직접 보지 않는 부분 관측 근사는 유지한다.
에피소드 마지막 프레임을 성공/실패 종료로 보는 기존 dataset 계약을 유지한다.
녹화 중단과 task 종료를 별도 라벨로 분리하는 collector 변경은 하지 않았다.

## 검증

격리 CPU 테스트:
- 학습/data/replay: 61 passed.
- API: 56 passed.
- UI Training 화면: 106 passed, 12 skipped.

검증 항목: 전체 action 10개 보존, 앞 4개 실행 후 next 입력, 다음 prefix,
terminal 성공/실패 보상, 세 학습 단계와 저장/재개, GR00T를 불러오지 않는 cache 재사용,
Fresh dataset replay와 Resume 모델 가중치의 독립 선택.
실제 GPU GR00T forward 또는 실제 로봇 동작/학습은 실행하지 않았다.
