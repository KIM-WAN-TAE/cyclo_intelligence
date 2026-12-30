# K1 물 따르기 On-policy 학습

**[학습 코드](k1_auto/)** · [정책 갱신](k1_auto/learner.py) · [실행 환경](#인수인계와-실행-환경)

[![K1이 양손으로 물병을 열고 컵에 물을 따른 뒤 뚜껑을 다시 닫는 MuJoCo 시연](../../../docs/media/water_pouring_demo.gif)](../../../docs/media/water_pouring_demo.mp4)

**[MP4 영상 보기](../../../docs/media/water_pouring_demo.mp4)** · 27초 · 무음

MuJoCo에서 [`left_0004` 시연 기록](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/blob/74657250d8c1a2a984805ef19368aa716b82ff7a/docs/media/provenance.json)을 재생한 영상입니다. 학습한 정책의 성능은 별도의 무보조 평가로 측정합니다.

K1 시뮬레이터의 50,000스텝 BC와 검증된 원본 시연 48개에서 출발한다. 현재 정책으로 탐색 데이터를 새로 생성하고, 학습 후보를 별도의 물체 배치에서 무보조로 평가한다. [데이터 생성과 학습 판정 규칙](BC_RULES.md)

## 인수인계와 실행 환경

이 브랜치에는 K1 HX4 물 따르기 학습 코드, 테스트, 판정 규칙이 있습니다. 시뮬레이터, 에셋, 시연, 모델은 별도로 전달받은 `k1-hx4-water-pouring-training` 패키지에서 읽습니다. 담당자에게 비공개 저장소 읽기 권한이나 오프라인 번들을 요청하세요. 기준 버전은 `replay-v1`이며 커밋은 `1ca1e67fa5618425cda434c12f13404d329ca011`입니다.

Ubuntu 24.04 x86-64, Bash, Python 3.12와 venv, NVIDIA GPU와 EGL 환경에서 두 저장소를 나란히 둡니다. 다음 명령은 이 브랜치의 `cyclo_intelligence` 루트에서 실행합니다. 오프라인 번들로 복원한 경우에는 첫 줄을 복원 경로에 맞게 바꾸세요.

```bash
export TRAINING="$(realpath ../k1-hx4-water-pouring-training)"
(
    set -e
    cd "$TRAINING"
    git rev-parse HEAD
    ./setup.sh cuda
    ./experiment.sh audit
)
```

위 명령의 커밋과 입력 검사를 확인한 뒤 같은 터미널에서 아래 명령을 실행합니다. 이때 실험 결과는 이 브랜치의 `cyclo_brain/policy/k1_auto_onpolicy/runs/`에 기록됩니다.

```bash
cd cyclo_brain/policy/k1_auto_onpolicy
export K1_ROBOT_ROOT="$TRAINING/K1_water_RL_handoff"
./run.sh test
./run.sh init --run handoff_check --feedback --rule-based
```

`init`은 학습을 시작하지 않고 실험을 초기화합니다. 새 터미널에서는 같은 디렉터리로 이동해 `K1_ROBOT_ROOT`를 다시 지정하세요. 실행 스크립트는 해당 디렉터리 옆의 `.venv`를 사용하며, 기존 환경의 `environment/site-packages`도 지원합니다.

| 필요한 입력 | 핸드오프 디렉터리 기준 경로 |
| --- | --- |
| 원본 BC와 검증 요약 | `outputs/cap_guide/paired_triple/single/bc/`의 `model.pt`, `summary.json` |
| 원본 시연 48개와 검증 매니페스트 | `outputs/cap_guide/paired_triple/single/recovered/` |
| 시뮬레이터, 정책 모듈, 센서 및 장면 자산 | 핸드오프의 `environment/`, `policy/`, `runtime/`, `simulation/`, `artifacts/` 및 원본 데이터 매니페스트 |

## 새 학습 시작

초기화가 성공하면 아래 명령으로 새 실험을 시작한다.

```bash
./feedback.sh --rule-based bc_rules
```

터미널을 하나 더 열어 진행 상태를 확인한다.

```bash
./run.sh status --run bc_rules
```

원본 BC 해시와 시연을 검증한 뒤 개발 기준 평가 24건부터 실행한다. 같은 이름으로 다시 실행하면 저장된 장면, 체크포인트, 완료한 롤아웃을 확인하고 이어간다. 중단은 `touch runs/bc_rules/STOP`으로 요청한다. 재개할 때는 중단 요청 파일을 지우고 같은 명령을 실행한다. `K1_PYTHON`으로 호환 Python 실행 파일을 지정할 수 있다.

`K1_RULE_WORKERS`로 규칙 기반 실행의 동시 작업 상한을 1~8개 사이에서 지정한다. 동일한 원본 BC의 완료된 개발 평가가 다른 실행에 있으면 `K1_BASELINE_RUN=<실험명>`으로 기준 평가를 재사용할 수 있다. 두 모델의 해시, 평가 프로토콜과 모든 궤적 해시가 일치해야 한다. 재사용은 기준 평가에만 적용한다.

기본 전환 시점은 초기 행동 학습 8라운드와 구간별 학습을 시작하는 9라운드다. 실행 시작 전에 `K1_RULE_WARMUP_ROUNDS`로 초기 라운드 수를 선택할 수 있다. 저장된 전환 시점은 이후 재실행에도 적용된다.

## 학습과 결과

- 초기 행동 학습은 AR(1) 상관 잡음으로 같은 초기 상태의 양방향 행동 탐색을 수집하고, 유효 배치마다 DAPG로 한 번 갱신한다. 최근 탐색에서 측정된 실패를 다음 배치에 반영한다. 기본 일정에서는 8번째 라운드에서 누적 후보를 확인한다. 50배치는 진행 보고 단위이고 80회는 최적화 설정의 상한이다.
- 구간별 학습은 무보조 진단에서 실패를 찾고, 현재 정책의 관측과 Jacobian으로 탐색 방향을 만든다. 규칙 기반 구간 갱신의 파라미터 KL 상한은 0.015다. 새 롤아웃에서 복구가 검증되면 시연으로 활용한다. 시뮬레이터의 물체 상태는 훈련 보상과 복구 판정에 사용한다.
- 개발 24건과 확장 48건은 실제 물리 판정으로 완주를 측정한다. 개발 22/24를 처음 달성한 후보와 확장 결과는 `rule_target`에 기록한다. 최고 모델의 교체에는 두 평가의 일반·외란 결과를 함께 반영한다.
- 자원 제한은 매 작업 시작 전에 적용한다. 규칙 기반 실행의 기본 상한은 워커 한 개다. CPU 부하·온도, GPU 상태, RAM, 디스크 여유가 허용하는 범위에서 다음 작업을 시작한다.

| 기록 | 확인할 내용 |
| --- | --- |
| `runs/<이름>/session.json`과 `scenes.json` | 원본 BC, 실행 설정, 훈련 및 평가 장면 |
| `rounds/round_*/decision.json`과 `train/plan.json` | 실패 판단, 선택한 구간, 현재 부모, 배치와 탐색 |
| `rounds/round_*/training_check/report.json` | 같은 배치에서의 부모·후보 무보조 비교 |
| `recovery/round_*/summary.json` | 채택한 복구 궤적과 검증 근거 |
| `state.json`, `evaluation/`, `resources.jsonl` | 진행 상태, 독립 평가 결과, 자원 측정 |

이 표의 하위 경로는 `runs/<이름>/` 기준이다. 생성된 모델, 궤적, 로그와 시뮬레이터 핸드오프는 Git 추적에서 제외한다.

## 과거 결과 재현

`./reproduce.sh bc_reproduction`은 원본 BC에 보관된 121개 학습 배치를 다시 적용한다. 먼저 별도 패키지의 `docs/REPLAY.md`에 따라 과거 학습 배치와 검증 기록을 복원한다. 과거 검증 모델은 개발 24건에서 22건, 확장 48건에서 35건 완주했다. 이 모델과 마지막 작업 후보인 `bc_rules` 38라운드 모델은 서로 다르다. 규칙 기반 자동화가 새 데이터로 22/24에 도달하는지는 개별 실행의 무보조 결과로 확인한다.

`./feedback.sh <이름>`은 기존 피드백 학습을 이어갈 때 사용하는 명령이다. `./reference22.sh`는 보관된 22/24 모델에서 이어서 실험하는 별도 모드다.

## 구현과 검증

- `k1_auto/scenes.py`, `axis_training.py`, `recovery_rules.py`는 배치 생성, 초기 학습 보상, 복구 데이터 채택을 구현한다.
- `k1_auto/controller.py`, `learner.py`, `progression.py`는 갱신, 무보조 비교, 후보 채택과 재실행을 담당한다.
- `./run.sh test`는 규칙과 자원 제한을 검사한다. 과거 배치 선택 기록을 사용하는 테스트는 해당 기록이 있는 경우 실행한다.
- 핸드오프에서 무보조 평가·복구·학습을 작은 범위로 확인하려면 `./run.sh verify --run bc_smoke --rounds 2 --workers 2`를 사용한다.
