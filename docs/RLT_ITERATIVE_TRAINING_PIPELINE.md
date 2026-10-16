# RLT MLP 반복 학습 파이프라인

이 파이프라인은 다음 순서를 구현한다.

```text
MLP 제한 실행
  → 최종 로봇 명령과 다음 상태 녹화
  → 성공/실패 판정
  → LeRobot action 실행 검증
  → 부모 Replay + 신규 Replay 구성
  → 부모 Actor/Critic에서 resume 학습
  → 새 체크포인트 생성
  → 자동 Shadow 통계 생성
  → 운영자 검토 후 다음 제한 실행
```

## 데이터 취득 계약

RLT 녹화를 활성화한 로봇 실행에서는 제어 루프가 다음 이벤트를 RLT
sidecar에 기록한다.

- `inference`: `z_rl`, GR00T reference, MLP 원본 출력, 모델 식별자
- `buffer_accepted`: 추론 청크가 실행 버퍼에 반영된 시점
- `action_commanded`: `RobotClient.publish_action()`에 전달한 최종 명령

`action_commanded`는 MLP 원본 출력과 다를 수 있다. 보간, TT-RTC prefix,
handoff와 안전 처리가 끝난 값을 기록한다. 명령 전송에 실패하거나 trace
packet이 누락되면 해당 데이터는 반복 학습에 사용할 수 없다.

에피소드 종료 시에는 반드시 `SUCCESS` 또는 `FAILURE`를 선택한다. 신규
반복 학습 데이터셋 하나에는 성공과 실패 에피소드가 모두 있어야 한다.

## 변환 및 실행 검증

LeRobot 변환기는 원본 RLT sidecar를 복사한 뒤 각 15 Hz 프레임에 대해
다음을 검사한다.

```text
LeRobot action[frame]
  == 같은 시간대 action_commanded
```

검증 결과는 다음 파일에 저장된다.

```text
<dataset>/rlt/execution_verification.json
<dataset>/rlt/episode_XXXXXX/execution_verification.json
```

데이터셋 수준 manifest는 다음 항목을 포함한다.

- 전체 에피소드 실행 검증 결과
- 성공/실패 에피소드 수
- 데이터를 수집한 Actor SHA-256
- action parquet 파일의 크기와 SHA-256

검증 후 parquet 파일이 변경되면 반복 학습 시작이 거부된다.

## 8ecc에서 반복 학습 시작

기준 bundle은 다음 경로다.

```text
/workspace/checkpoint/rlt/stage2/steps_0005000_8ecc280cf524
```

Supervisor API의 반복 학습 전용 경로를 사용한다.

```http
POST /rlt-stage2/start-iterative
Content-Type: application/json

{
  "rlt_bundle_path": "/workspace/checkpoint/rlt/stage2/steps_0005000_8ecc280cf524",
  "new_dataset_paths": [
    "/workspace/lerobot/<verified_mlp_rollout_dataset>"
  ],
  "steps": 5000,
  "batch_size": 16,
  "save_freq": 1000
}
```

이 API는 다음 조건을 확인한 뒤 기존 Stage 2 학습기를 `resume` 모드로
실행한다.

1. 부모 bundle과 replay artifact가 변조되지 않았다.
2. 부모 replay의 기존 데이터셋 경로가 그대로 유지된다.
3. 신규 데이터셋은 실행 검증을 통과했다.
4. 신규 데이터셋에 성공과 실패 에피소드가 모두 있다.
5. 신규 데이터의 Actor SHA가 부모 Actor SHA와 같다.
6. 검증된 action parquet가 이후 변경되지 않았다.

부모 데이터셋은 자동으로 앞에 유지되고 신규 데이터셋만 뒤에 추가된다.
기존 데이터 또는 8ecc bundle을 덮어쓰지 않는다.

## Shadow 평가

학습이 끝나면 새 bundle의 replay 전체에서 Actor를 결정론적으로 실행하고
GR00T reference와 비교한다. 결과는 다음 경로에 저장된다.

```text
<new_bundle>/evaluation/shadow_evaluation.json
```

주요 지표는 다음과 같다.

- 평균·RMS·p95·p99·최대 보정량
- MLP 행동의 인접 스텝 변화량 p99
- GR00T reference의 인접 스텝 변화량 p99
- NaN/Inf 여부와 평가 표본 수

`structural_pass=true`는 출력이 유한하고 전체 replay 평가가 끝났다는
뜻이다. 행동 품질이나 실제 로봇 안전을 자동 승인하는 값은 아니다.
보정량 분포와 녹화 영상을 검토한 뒤에만 새 bundle로 다음 제한 실행을
시작한다.

## 반복 주기

새 bundle이 Shadow 검토를 통과하면 다음 회차의 부모로 사용한다.

```text
8ecc + rollout_01 → bundle_01
bundle_01 + rollout_02 → bundle_02
bundle_02 + rollout_03 → bundle_03
```

각 회차의 rollout 데이터는 반드시 그 회차 부모 Actor로 수집해야 한다.
다른 Actor의 데이터가 섞이면 전용 API가 학습을 거부한다.
