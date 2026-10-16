# F2 TT-RTC RLT: Actor replay / warmup 1단계

## 범위와 현재 상태

2026-09-30 F2의 기존 소스를 기준으로 수정했다. 로컬 cyclo_intelligence 동기화는 하지 않았다.
기존 실시간 MLP tail → VLA TT-RTC prefix 구현은 이번 변경 대상이 아니다.
이번 구현은 Actor warmup용 prefix 조건부 데이터 생성과 학습이다.
**TT-RTC Critic warmup / RL용 delayed transition 학습은 아직 구현하지 않았다.**

## 구간 정의 (15 Hz, prefix 6, Actor output 10)

관측 시점을 t로 놓고 에피소드 내부에서 t를 1 프레임씩 이동한다.
- 관측: image/state[t].
- TT-RTC committed prefix: 실제 저장 action[t:t+6].
- Actor 입력: observation t의 RL token/proprio, TT-RTC VLA reference[6:16].
- Actor 정답: 실제 저장 action[t+6:t+16]. 사람 action으로 확인되는 슬롯만 MSE에 반영한다.
- 상대 action codec도 정답은 observation t의 state를 기준으로 정규화한다.
- 완전한 prefix 6 + target 10이 없는 끝 구간은 제외한다. padding 정답을 만들지 않는다.
- 16 프레임 미만의 에피소드는 제외된다. 16개면 한 구간, 18개면 세 구간이다.

이는 기록된 실행 prefix를 사용하는 오프라인 학습이다. 새로운 MLP가 실행했다고 가정한 다음 상태/보상을 만들지 않는다.

## 저장과 재사용

새 데이터 경로: `<dataset>/rlt/tt_rtc_actor_v1/replay_cache`.
기존 `<dataset>/rlt/replay_cache`는 보존한다.
새 replay tensor: z_rl, proprio, reference_actions, executed_actions, committed_prefix, imitation_mask.
보상/next_z_rl/next_state/TD discount는 새 Actor replay에 저장하지 않는다.

이미 존재하는 완성 replay는 모델 forward 없이 재사용한다.
누락 feature는 deployed get_action_tt_rtc + 동일 context validator + frozen RL-token encoder로 만든다.
프레임별 feature는 `<dataset>/rlt/tt_rtc_actor_v1/features/<fingerprint>`에 저장해 중단 후 재시도 시 재사용한다.
일반 GR00T replay의 reference는 prefix 조건이 다르므로 이 새 replay의 대체재로 사용하지 않는다.
새 TT-RTC feature가 없으면 최초 준비에서 GR00T forward가 필요하다. TT-RTC runner는 batch 1이다.
학습 자체에서는 VLA/encoder forward를 하지 않는다.
현재 feature cache hit 경로도 source observation iterator를 거치므로 영상 decode 비용은 남는다.

source/encoder/spec/seed/prefix와 데이터 snapshot이 맞아야 재사용한다.
명시한 replay bundle이 있으면 해당 bundle을 우선한다. bundle 없이 dataset cache를 고르면 TT Actor cache를 우선한다.
Actor용과 TD용 replay를 섞지 않는다. Actor cache로 Critic/RL을 요청하면 명시적 오류를 낸다.
기존 bundle의 replay를 명시하면 기존 경로가 유지되므로, 준비한 TT cache를 사용하려면 예전 replay bundle을 지정하지 않는다.

## 사람 데이터 선택

변환된 parquet의 명시적 action_source / intervention_mode / is_intervention을 사용한다.
폴더 이름이나 성공 여부로 사람 action을 추측하지 않는다. 출처 불명 데이터는 준비를 거부한다.
현재 builder는 parquet의 프레임 라벨을 요구한다. sidecar만 있는 데이터의 builder 지원은 별도 작업이다.
Actor warmup의 all/success_only는 에피소드 결과 필터이고, 두 옵션 모두 새 TT replay에서는 사람 action 슬롯만 추종한다.
Data validation도 target 시작점을 t+6으로 읽고 저장된 human mask를 대조한다.

## Critic 의미와 남은 단계

F2 기존 Critic update: Q(z_rl, proprio, executed_actions).
MLP가 실제 실행했으면 MLP 명령, 사람이 실행했으면 사람 명령, VLA 실행이면 VLA 명령이 들어간다.
Actor RL update: 현재 Actor 출력 + exploration sample을 Critic Q에 넣어 gradient를 계산한다.
실행하지 않은 새 Actor action에 과거 reward/next_state를 그대로 붙여 Critic 정답을 만들면 안 된다.

TT-RTC RL에서는 observation 시점의 남은 prefix, 새 MLP chunk의 실제 실행 시작/끝, reward 구간,
다음 관측 및 다음 prefix를 일치시켜야 한다. 이 transition 계약과 replay/TD target은 다음 단계다.
이번 변경으로 Critic 네트워크 입력 차원을 바꾸지 않았다.
기존 RL의 실패 데이터 imitation loss = 0 설정도 유지한다.

## UI / API

Actor warmup에서 Prepare replay는 replay_mode=tt_rtc_actor, feature_batch_size=1을 보낸다.
UI 이름: TT-RTC Actor replay. Critic/RL의 기존 준비 요청은 legacy로 유지한다.
Weight Resume 또는 명시적 Saved replay source bundle은 기존 bundle을 우선한다.
이번 반영은 소스 파일 변경이다. 실행 중인 API/웹 서비스는 재시작하지 않았고 정적 UI를 배포하지 않았다.
API 프로세스 갱신과 UI build 배포 후 화면/요청에 반영된다. 학습 프로세스는 다음 실행 때 바뀐 소스를 읽는다.

## 검증

운영 환경과 분리된 CPU 컨테이너에서 실행했다. 실제 GR00T GPU forward/학습/로봇 실행은 하지 않았다.
- 데이터/학습/저장 및 재개: 55 passed.
- replay API: 6 passed.
- UI 학습 화면: 102 passed, 2 failed, 12 skipped.
- UI의 두 실패는 수정 전 F2에서도 동일하게 재현된다: explicit critic_warmup/rl Resume의 Start disabled 기대값.
- 새 Actor replay 준비 UI 테스트는 통과했다.
