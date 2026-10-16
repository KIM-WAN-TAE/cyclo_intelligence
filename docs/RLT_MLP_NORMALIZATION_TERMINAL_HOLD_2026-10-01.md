# F2 MLP 정규화와 TT-RTC 종료 유지 학습

2026-10-01 구현. F2 작업 시작 시점의 소스에 작은 패치를 적용한다. 로컬 cyclo_lab의 코드를 F2에 덮어쓰는 작업이 아니다.

## 변경 사항

- 선택한 데이터셋의 성공 episode 실제 프레임으로 MLP 전용 state/action 통계를 각각 계산한다. 관절별 관측 min/max에 움직임 폭의 5%씩 마진을 준다.
- 상수 및 거의 움직이지 않는 관절의 0 나눗셈/과도한 증폭을 막기 위해 최소 폭은 팔 1도(rad 변환), 그리퍼 0.02 command units, 지원되는 odometry 축 0.02로 둔다. 최소 폭에도 5% 마진을 적용한다. 실제 관측 min/max와 최소 폭을 함께 저장한다.
- Frozen VLA의 모델·processor·정규화는 유지한다. VLA reference는 기존 물리 좌표로 해석한 뒤 MLP action 좌표로 변환한다. 관측 state와 사람 정답은 raw LeRobot 관절 값에서 직접 변환한다. MLP 정규화/역변환 자체는 clipping하지 않는다.
- MLP의 왼팔 7개 출력은 이어받는 prefix 마지막 왼팔 명령으로 고정한다. prefix 없는 시작은 최초 관측 자세를 사용한다. 왼쪽 그리퍼는 학습한다.
- MLP 오른쪽 그리퍼 명령은 사용자 합의값 0.9로 고정한다. 실제 gripper state는 바꾸지 않는다. 고정된 출력은 Actor loss에서 제외한다. chunk 경계 보간도 상수 0.9 명령을 낮추지 않는다.
- 성공 episode는 마지막 실제 관측까지 학습한다. 관측 t에 대해 prefix=A_ext[t:t+6], 정답=A_ext[t+6:t+16], A_ext[k]=A[min(k,N-1)]. 마지막 프레임에서는 마지막 action을 10번 반복한 것이 정답이다. 패딩 위치도 사람 정답이면 Actor loss에 포함한다. 없는 state/영상은 생성하지 않는다.
- 실패 episode에는 종료 유지 샘플을 추가하지 않는다. 기존 human action mask를 유지하며 성공한 MLP/VLA 동작을 human으로 재라벨링하지 않는다.
- 새 Actor cache는 `rlt/tt_rtc_actor_hold_v1/replay_cache`. 기존 Actor/TD replay는 그대로 둔다. 동일 관측·prefix의 기존 feature cache는 재사용하며, 추가 종료 관측의 feature가 없으면 Prepare replay에서 Frozen GR00T 추출이 필요하다. 데이터 검증과 Actor 학습은 VLA를 실행하지 않는다.
- 데이터 검증 결과에 정규화 범위와 종료 유지 구간 수를 표시한다. 단순 정규화는 저장된 token/reference를 이용한다.
- codec 전체와 fingerprint를 bundle/replay/기록에 저장한다. 같은 통계로 Resume는 가능하지만 데이터 변경으로 통계가 바뀌면 New Actor warmup이 필요하다.

## 사용 순서

1. Training에서 Actor warmup과 학습할 성공 사람 데이터셋을 선택한다.
2. 첫 새 정규화 학습은 Weight initialization=New. 기존 Frozen GR00T와 Stage-1 RL Token encoder를 선택한다.
3. Fresh dataset replay / Prepare replay로 새 종료 유지 Actor replay를 만든다. 기존 cache가 있어도 마지막 관측에 해당하는 새 feature는 추가로 필요할 수 있다.
4. Replay Buffer의 데이터 검증을 실행한다. 준비한 replay로 정규화 통계를 계산하고 별도 검증 replay에 반영한다. 펼쳐보기에서 state/action 범위와 종료 유지 구간 수를 확인한다.
5. Actor warmup을 실행한다. 같은 데이터·통계의 새 bundle만 Resume한다. 데이터 검증 없이 CLI로 시작해도 New Actor warmup은 같은 변환을 수행한다.
6. 새 bundle을 추론할 때는 변경된 GR00T runtime이 로드된 worker를 사용해야 한다. 이미 실행 중인 Python 프로세스는 파일 수정만으로 갱신되지 않는다.

성공 종료 padding은 실제 실행 전이가 아니므로 TD replay로 넘기지 않는다. Critic warmup과 RL training은 별도로 준비한 실제 TT-RTC transition replay를 Actor bundle에 저장된 MLP 좌표로 변환한 뒤 이어서 학습한다. Bellman target과 RL Actor 업데이트에는 기록된 committed prefix의 왼팔 hold 및 오른쪽 그리퍼 0.9 고정 정책을 동일하게 적용한다. normalization fingerprint가 다르거나 실제 next-state provenance가 없는 replay는 거절한다. 실행 중 async RL은 아직 별도 migration이 필요하므로 차단한다.

## 학습량

기본 Actor LR은 새 학습에서 1e-4. batch 128, 약 50 epochs를 초기 후보로 제안하되 Orin GPU 처리량은 아직 측정하지 않았다. UI는 steps 단위이며 `ceil(학습 구간 수 × 50 / batch)`로 환산한다. 기존 0930 성공 데이터 24 episodes/3886 frames는 추가 필터가 없으면 3886 Actor 구간(기존 3526 + 종료 유지 360)이므로 batch128에서 약1518 updates다. 새 데이터셋은 검증 후의 실제 학습 구간 수로 다시 계산한다.

검증용 episode를 분리하지 않는다. 학습 후 joint MAE/terminal-hold MAE는 학습 replay에서 측정하며 독립 검증 성능으로 해석하지 않는다. 실제 학습과 로봇 동작 검증은 이 코드 패치에서 시작하지 않았다.

## 검증

- F2 CPU Python 회귀 테스트: 175 passed, 5 skipped. 정규화·역변환, 상수 스케일, 끝까지 패딩, 실패 분리, raw 데이터 복원, bundle 저장/복원, Resume CLI, legacy 호환 포함.
- 제어 루프: 71 passed. 상수 0.9 그리퍼가 경계 보간 후에도 유지되는지 포함.
- UI: 112 passed, 12 skipped. 테스트의 React act 경고가 있었으나 실패는 없다.
- 분리된 UI 소스 production build 성공. 실제 브라우저 클릭 검증과 로봇 동작 검증은 미실시.
- 파일별 이전/이후 SHA-256 manifest, 원본 백업 및 적용 결과를 `/tmp/cyclo-mlp-patch-20261001/`와 `/tmp/cyclo-mlp-backup-20261001/`에 보관한다.

## 주요 파일

- `cyclo_brain/algorithm/rl/rlt/normalization.py`: MLP 좌표 변환, fingerprint, 고정 출력 정책.
- `cyclo_brain/policy/groot/runtime/rlt_mlp_replay.py`: raw state/사람 정답 복원 및 replay 좌표 변환.
- `cyclo_brain/policy/groot/runtime/rlt_tt_rtc_actor_replay.py`: 성공 종료 유지 window 및 padding provenance.
- `cyclo_brain/algorithm/rl/rlt/stage2.py`, `stage2_bundle.py`, `shadow.py`: loss mask, bundle 계약과 로드.
- `cyclo_brain/policy/groot/runtime/rlt_adapter.py`: 실제 추론 입력 변환과 출력 역변환.
- `rlt_stage2_training_cli.py`, `rlt_stage2_replay_cli.py`, `rlt_data_validation.py`, `rlt_saved_replay.py`: 준비·검증·학습 연결.
- `docker/supervisor_api/rlt_stage2*_service.py` 및 Training UI: 새 replay 경로와 검증 결과 표시.

원본 데이터셋, Frozen VLA 파일, 기존 모델 bundle은 이 패치가 수정하지 않는다.
