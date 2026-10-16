# 일반 GR00T N1.7에 TT-RTC를 학습하고 Cyclo에서 추론하기

이 문서는 **일반 GR00T N1.7 체크포인트에서 시작하여 비전·언어 backbone을 동결하고, action head에 TT-RTC를 학습하는 절차**다. 기준은 로컬 `Dongkkka/Screw_100k`의 **32-step·양팔 16차원·15Hz** 인터페이스다. 컨테이너 구성, 학습 코드 수정, 데이터 매핑, 검증, Cyclo용 모델 저장까지 포함한다.

`Screw_100k`의 가중치를 이어 학습하는 절차가 아니다. 해당 모델의 과거 비전 학습 이력과 데이터 구성을 재현하지 않는다. RLT, 강화학습, 추가 비전 튜닝도 이번 구성에 포함하지 않는다. 카메라 입력은 계속 사용하며, 이미지 전처리와 비전 가중치 학습은 별개다.

작성 기준일: 2026-10-15. 현재 파일들에 대해 확인한 범위는 [validation.json](validation.json)에 기록한다. **문서 작성 과정에서 전체 모델 GPU 학습이나 로봇 실행은 하지 않았다.**

## 1. 기준 소스와 파일

| 항목 | 기준 |
|---|---|
| Cyclo 저장소 | `/home/robotis/cyclo_intelligence` |
| 참조 모델 | `docker/workspace/model/groot/Dongkkka/Screw_100k` |
| GR00T 코드 | `https://github.com/ROBOTIS-GIT/Isaac-GR00T-n1.7.git` |
| 고정 코드 커밋 | `e81d02b5c561dfafd0556f2a4a602016e670920c` |
| 일반 시작 모델 | `nvidia/GR00T-N1.7-3B` 또는 동일 N1.7 구조의 일반 로컬 체크포인트 |
| 현재 호스트용 기반 이미지 | `robotis/groot-zenoh:1.3.4-arm64` |
| 현재 학습 데이터 예시 | `docker/workspace/lerobot/Task_100001_Dynamixel_Pick_And_Screw_Fastening_MCAP_gripper09_trimmed_lerobot_v21` |

GR00T N1.7은 Cosmos-Reason2-2B 기반이다. N1.5/N1.6에 이 패치를 그대로 적용하지 않는다. 모델 목록과 기본 학습 절차는 [고정 소스의 README](https://github.com/ROBOTIS-GIT/Isaac-GR00T-n1.7/blob/e81d02b5c561dfafd0556f2a4a602016e670920c/README.md)를 참조한다.

이 디렉터리의 파일은 다음과 같다.

| 파일 | 역할 |
|---|---|
| `training_only.patch` | Cyclo의 추론 패치 위에 적용하는 TT-RTC 학습 구현 |
| `Dockerfile` | 패치된 소스를 기존 CUDA/PyTorch 환경에 설치하는 별도 학습 이미지 |
| `prepare.py` | 원본을 유지하는 데이터 뷰 생성, YAML 생성, 학습 후 manifest 생성 |
| `launch_tt_rtc.py` | 전체 설정을 검증하고 학습 시작 |
| `test_tt_rtc_training.py` | CPU에서 손실·토큰별 시간·역전파 검증 |
| `offline_check.py` | 실제 저장 관측의 로딩과 학습 후 TT-RTC 추론 검사 |

현재 Cyclo의 추론 패치도 필요하다.

```text
cyclo_brain/policy/groot/patches/isaac_gr00t_training_time_rtc.patch
```

기존 `docs/TRAINING_TIME_RTC_RLT.md`의 16×19 예시는 다른 프로파일이다. 이번 모델은 **32×16**을 사용하며, 현재 `runtime/tt_rtc.py`가 지원하는 프로파일을 기준으로 한다.

## 2. 학습·추론에서 반드시 맞출 값

| 항목 | 값 |
|---|---|
| 행동 주기 | 15Hz, 한 step 약 66.67ms |
| 논리적인 action | `[B, 32, 16]` |
| 양팔 순서 | 왼팔 7관절 + 왼쪽 그리퍼, 오른팔 7관절 + 오른쪽 그리퍼 |
| 모델/processor 내부 action | `[B, 40, 132]`; 나머지는 패딩 |
| state | 관측 1개 시점, 양팔 16차원, 내부 132차원으로 패딩 |
| 지연 `d` | 샘플마다 정수 0~6을 균등 추출 |
| 학습 prefix | 정답 action의 앞 `d`개, noise를 넣지 않음 |
| 손실 | `d:32`의 실제 16차원에만 적용 |
| 최소 postfix | 26 steps |
| denoising | Euler 4회 |
| 시간 bucket | 1000개, prefix clean endpoint 코드는 **1000** |
| action 표현 | 절대 관절값, `ABSOLUTE / NON_EEF / DEFAULT` |
| 정규화 | 새 학습 데이터의 min/max 통계 |

`action_horizon=32`, `max_action_dim=16`으로 모델 구조를 줄이면 기존 가중치를 읽을 수 없다. **모델은 40×132를 유지하고 modality에서 32×16을 지정한다.** `use_relative_action=True`는 저장된 참조 구성과 맞추지만, 실제 표현은 각 그룹의 `ActionConfig.rep=ABSOLUTE`가 결정한다. 추론 출력도 절대 관절 명령으로 해석한다.

동결 설정은 다음과 같다.

```yaml
tune_visual: false
tune_llm: false
tune_top_llm_layers: 0
reproject_vision: false
tune_projector: true
tune_diffusion_model: true
tune_vlln: true
```

여기서 `tune_projector`는 action head의 state/action encoder, decoder와 위치 embedding을 학습하는 설정이다. `tune_vlln`도 action head 안의 LayerNorm/VL self-attention을 가리킨다. 시각 backbone의 가중치를 학습하는 설정이 아니다. 패치는 모델을 실제로 읽은 뒤 backbone 파라미터가 모두 동결되었는지도 검사한다.

## 3. 일반 학습 코드에서 달라지는 부분

**플래그만 켜서는 학습되지 않는다.** 현재 Cyclo용 코드는 TT-RTC 추론을 지원하지만, 학습 forward에서는 `inference only` 예외를 발생시킨다. 그래서 기존 추론 패치 다음에 이 문서의 학습 패치를 적용해야 한다.

| 수정 위치 | 필요한 변경 |
|---|---|
| 기존 Cyclo 추론 패치 | action encoder, timestep encoder, DiT AdaLN이 토큰별 시간을 받도록 확장; prefix 고정 추론 |
| `gr00t/configs/model/gr00t_n1d7.py` | 학습 필드를 dataclass에 선언하여 저장/재로드 시 보존 |
| `gr00t/model/gr00t_n1d7/setup.py` | `from_pretrained()`에 TT-RTC 설정을 명시적으로 전달; backbone 동결 검사 |
| `gr00t/model/gr00t_n1d7/gr00t_n1d7.py` | 추론 전용 예외를 prefix 조건부 학습 분기로 교체 |
| 새 `tt_rtc_training.py` | 샘플 구성, 토큰별 시간 코드, postfix 손실 |
| `launch_tt_rtc.py` | YAML modality를 `ModalityConfig`로 변환·등록하고 전체 설정 검사 |

학습 수식은 GR00T의 원래 flow 방향을 유지한다. 정규화된 action을 `a`, 표준정규 noise를 `ε`, 기존 GR00T 분포에서 뽑은 flow time을 `τ`라 하면:

```text
xτ = (1 - τ) ε + τ a
target velocity = a - ε

xτ[:, :d] = a[:, :d]                 # clean prefix
action_time[:, :d] = 1000
action_time[:, d:] = floor(τ * 1000)
state_time = floor(τ * 1000)
dit_time = concat(state_time, action_time)  # [B,41]

valid = 기존 action_mask AND (step >= d)
loss = sum((prediction - target)^2 * valid) / sum(valid)
```

prefix를 단순히 loss에서 빼는 것만으로는 부족하다. 입력 자체를 깨끗한 action으로 바꾸고, action encoder와 DiT 모두 해당 토큰에 clean time을 줘야 한다. state 토큰의 시간은 일반 flow time으로 유지한다. prefix는 이후 예측을 위한 조건이므로 self-attention에 계속 참여한다. endpoint 1000을 999로 바꾸지 않는다.

모델 파라미터 이름과 tensor 크기는 유지한다. `d=0`일 때 같은 noise/time을 사용하면 일반 GR00T 목적함수와 일치한다. TT-RTC가 꺼진 기존 학습 분기는 그대로 동작한다.

## 4. 호스트에서 학습 소스와 이미지 준비

아래 호스트 명령은 **새 디렉터리**에서 실행한다. 운영 중인 Cyclo 소스나 서비스 컨테이너를 교체하지 않는다.

```bash
set -euo pipefail
export CYCLO=/home/robotis/cyclo_intelligence
export GUIDE="$CYCLO/docs/groot_tt_rtc_training"
export TASK_WORK=/home/robotis/groot_tt_rtc_training_work
export TRAIN_SRC="$TASK_WORK/Isaac-GR00T"
export TRAIN_BASE_IMAGE=robotis/groot-zenoh:1.3.4-arm64

mkdir -p "$TASK_WORK"
git clone https://github.com/ROBOTIS-GIT/Isaac-GR00T-n1.7.git "$TRAIN_SRC"
git -C "$TRAIN_SRC" checkout --detach e81d02b5c561dfafd0556f2a4a602016e670920c
git -C "$TRAIN_SRC" apply --check "$CYCLO/cyclo_brain/policy/groot/patches/isaac_gr00t_training_time_rtc.patch"
git -C "$TRAIN_SRC" apply "$CYCLO/cyclo_brain/policy/groot/patches/isaac_gr00t_training_time_rtc.patch"
git -C "$TRAIN_SRC" apply --check "$GUIDE/training_only.patch"
git -C "$TRAIN_SRC" apply "$GUIDE/training_only.patch"
git -C "$TRAIN_SRC" diff --check

docker image inspect "$TRAIN_BASE_IMAGE" --format '{{.Id}} {{.Architecture}}' > "$TASK_WORK/base_image.txt"
sha256sum "$GUIDE/training_only.patch" "$CYCLO/cyclo_brain/policy/groot/patches/isaac_gr00t_training_time_rtc.patch" > "$TASK_WORK/patches.sha256"
docker build --build-arg TRAIN_BASE_IMAGE="$TRAIN_BASE_IMAGE" -f "$GUIDE/Dockerfile" -t local/groot-n17-tt-rtc-train:20261015 "$TRAIN_SRC"
```

이미 패치된 소스에 다시 적용하지 않는다. 재구축 시 새 clone을 사용하거나 `git apply --reverse --check`로 적용 상태를 먼저 확인한다. 패치가 맞지 않으면 커밋과 패치 해시를 확인하고 중단한다. 충돌을 무시하거나 `--reject`로 부분 적용한 상태에서 학습하지 않는다.

이 Dockerfile은 기존 이미지의 PyTorch/CUDA/Flash Attention 조합을 재사용하며 GR00T만 `--no-deps`로 설치한다. GR00T의 Python 제약은 기존 이미지의 인터프리터를 허용하도록 완화한다. CUDA 관련 패키지를 PyPI 최신 버전으로 일괄 교체하지 않는다. 위 기반 이미지는 ARM64용이다. x86_64 서버에서는 해당 서버에 맞게 구축한 Cyclo GR00T 기반 이미지를 `TRAIN_BASE_IMAGE`로 지정하고 아래 smoke test까지 다시 통과시켜야 한다.

학습 컨테이너를 연다. GPU가 있는 호스트에서 실행하며, 데이터 원본은 읽기 전용으로 마운트한다.

```bash
docker run --rm -it --gpus all --ipc=host \
  --name groot-tt-rtc-training \
  -v "$TASK_WORK:/work" \
  -v "$CYCLO/docker/workspace:/workspace:ro" \
  -v "$CYCLO:/cyclo:ro" \
  -v "$GUIDE:/guide:ro" \
  -e HF_HOME=/work/hf \
  -e NO_ALBUMENTATIONS_UPDATE=1 \
  local/groot-n17-tt-rtc-train:20261015
```

**이후 5~9절의 명령은 이 컨테이너 안에서 실행한다.** `/work`가 결과 저장 위치다. 컨테이너를 다시 열어도 `/workspace`와 `/work`를 같은 경로로 마운트해야 데이터 뷰의 링크가 유지된다.

## 5. 일반 모델과 의존성 확인

이미 일반 N1.7 모델이 있다면 `/work/base`에 준비한다. `config.json`, `processor_config.json`, processor 통계/embodiment 파일, 전체 safetensors와 shard index가 있어야 한다. 참고용 `Screw_100k`를 이 경로에 복사하지 않는다.

새로 받는 경우에는 먼저 모델의 커밋을 기록하고 그 커밋으로 다운로드한다. 접근 승인이 필요한 저장소는 해당 계정에서 미리 승인받고 `hf auth login`으로 로그인한다. 토큰을 README나 실행 로그에 적지 않는다.

```bash
set -euo pipefail
python -c 'from huggingface_hub import HfApi; from pathlib import Path; Path("/work/base_revision.txt").write_text(HfApi().model_info("nvidia/GR00T-N1.7-3B").sha + "\n")'
hf download nvidia/GR00T-N1.7-3B --revision "$(cat /work/base_revision.txt)" --local-dir /work/base
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -c 'import transformers, diffusers, accelerate, torchcodec; import gr00t.experiment.experiment; print("training imports OK")'
python -m pip freeze > /work/pip-freeze.txt
python /guide/test_tt_rtc_training.py
```

backbone 생성 과정에서 `nvidia/Cosmos-Reason2-2B`의 config/processor 자산도 필요할 수 있다. 첫 구축 시 네트워크가 가능한 환경에서 준비하고 `/work/hf` 캐시를 보존한다. 완전 오프라인 환경으로 옮길 때는 모델 폴더뿐 아니라 이 캐시도 포함하여 검증한다. 로컬 시작 모델을 사용했다면 원래 모델 ID/커밋과 파일 해시도 별도로 기록한다.

위 CPU 검사는 사전학습 가중치를 로드하지 않는 작은 action head로 수행한다. 이를 통과한 뒤에도 전체 모델의 GPU 학습 smoke test는 필요하다.

## 6. 원본을 유지한 데이터 연결

기본 예시는 앞서 만든 LeRobot v2.1·15fps 데이터다. `prepare.py dataset`은 `meta`만 복사하고 `data`, `videos`를 링크한다. 이미지 재인코딩, fps 재변환, 관절값 재작성은 하지 않는다. 기존 그리퍼 처리와 trim 결과를 그대로 사용한다.

```bash
python /guide/prepare.py dataset \
  --source /workspace/lerobot/Task_100001_Dynamixel_Pick_And_Screw_Fastening_MCAP_gripper09_trimmed_lerobot_v21 \
  --output /work/dataset

python -c 'from gr00t.data.stats import generate_stats; generate_stats("/work/dataset")'
python /guide/offline_check.py --dataset /work/dataset --data-only --report /work/dataset_check.json
```

다른 데이터를 사용하면 먼저 아래 순서와 실제 물리 단위를 확인한다. 준비 스크립트는 현재 데이터의 이름·순서·15fps·v2.1을 검사하여 다른 배열을 조용히 잘못 매핑하지 않도록 한다.

| 모델 키 | 원본 키/범위 |
|---|---|
| `state.arm_left` | `observation.state[0:8]` |
| `state.arm_right` | `observation.state[8:16]` |
| `action.arm_left` | `action[0:8]` |
| `action.arm_right` | `action[8:16]` |
| `video.cam_left_head` | `observation.images.rgb.cam_head` |
| `video.cam_left_wrist` | `observation.images.rgb.cam_left_wrist` |
| `video.cam_right_wrist` | `observation.images.rgb.cam_right_wrist` |
| `language.annotation.human.task_description` | `task_index`를 `meta/tasks.jsonl`의 문장으로 변환 |

state 원본의 나머지 차원은 파일에 보존되지만 이번 16차원 양팔 정책의 입력에서는 사용하지 않는다. 각 팔은 `arm_l/r_joint1..7`, `gripper_l/r_joint1` 순서다. `cam_left_head`는 참조 모델의 키 이름이며 현재 데이터의 head 카메라를 연결한 것이다. 실제 추론에서도 동일한 카메라·순서·물리 단위를 사용해야 한다.

생성되는 `meta/modality.json`은 원본 배열의 위치를 정의한다. YAML의 modality 설정은 시간 인덱스와 모델 키를 정의한다. 둘 다 있어야 한다. `meta/stats.json`은 GR00T 로더용으로 별도 생성한다. `Screw_100k/statistics.json`을 새 데이터에 복사하지 않는다.

학습 launcher는 YAML의 modality를 전역 `MODALITY_CONFIGS`에도 등록한다. 이 버전의 `DatasetFactory`는 통계를 준비할 때 전역 레지스트리를 사용하므로, YAML만 파싱하고 등록을 빠뜨리면 새 embodiment에서 학습이 시작되지 않는다.

학습에서는 기존 모델 입력용 resize/crop/augmentation이 적용될 수 있다. 이는 원본 영상 파일의 화질이나 내용을 바꾸는 작업이 아니다. `prepare.py config`는 일반 시작 모델의 processor 설정을 가져오며, 구형 crop/resize와 신형 shortest-edge 설정이 함께 저장되어 있으면 신형 설정을 사용한다.

이번 기본 구성은 **각 episode 안에서 온전한 32개 action이 남은 시작점만 사용한다.** 서로 다른 episode를 연결하거나 마지막 action을 임의로 반복하지 않는다. `Screw_100k`의 과거 manifest에는 마지막 action을 반복하여 끝부분 시작점도 학습한 이력이 있으므로, 이번 레시피는 그 데이터 샘플링까지 동일하게 재현한 것은 아니다. `allow_padding=True` 한 줄로 과거 end-hold 동작이 재현된다고 가정하지 않는다.

## 7. 20-step smoke test 후 본 학습

`prepare.py config`는 **선택한 일반 시작 모델의 실제 config**에서 layer 수, embedding 크기, select layer 등을 읽는다. 참조 모델의 `experiment_cfg/conf.yaml`을 복사해서 쓰지 않는다. 참조 모델에서도 기록된 기본 설정과 실제 저장된 구조가 다르기 때문이다.

먼저 별도 출력 경로에서 20 optimizer step만 수행한다.

```bash
python /guide/prepare.py config \
  --base /work/base --dataset /work/dataset \
  --output /work/run_smoke --config /work/smoke.yaml \
  --steps 20 --micro-batch 4 --accumulation 4
python /guide/launch_tt_rtc.py --config /work/smoke.yaml --check-only
python /guide/launch_tt_rtc.py --config /work/smoke.yaml 2>&1 | tee /work/smoke.log
python /guide/offline_check.py \
  --dataset /work/dataset --model /work/run_smoke/checkpoint-20 \
  --report /work/smoke_inference.json
```

smoke test의 통과 조건은 다음과 같다.

1. 가중치 로드에 missing/unexpected/mismatched key가 없다.
2. backbone의 `requires_grad`가 전부 false이고 action head는 학습 가능하다.
3. loss와 gradient가 finite이며 optimizer step이 실제로 진행된다.
4. `checkpoint-20`에 모델과 processor 파일이 함께 저장된다.
5. 저장된 관측으로 `d=0..6` 추론이 모두 성공하고 `[1,32,16]` 출력이 finite이다.
6. 반환된 prefix가 입력한 물리 명령과 정확히 같고 config/processor 계약이 일치한다.

GPU 메모리가 부족하면 `--micro-batch 1 --accumulation 16`으로 바꿔 유효 배치 16을 유지한다. 이 버전의 코드에서는 1 GPU 기준 `global_batch_size`가 micro batch로 배정되고 accumulation이 추가로 곱해진다. 기본값 `4×4`의 유효 배치는 16이다. 다중 GPU는 별도의 분산 실행 검증이 필요하며 이 문서의 기본 실행은 1 GPU다.

통과 후 본 학습 설정을 새로 생성한다. smoke 결과를 본 학습의 시작 가중치로 지정하지 않는다.

```bash
python /guide/prepare.py config \
  --base /work/base --dataset /work/dataset \
  --output /work/run_tt_rtc_100k --config /work/train.yaml \
  --steps 100000 --micro-batch 4 --accumulation 4
python /guide/launch_tt_rtc.py --config /work/train.yaml --check-only
python /guide/launch_tt_rtc.py --config /work/train.yaml 2>&1 | tee /work/train.log
```

기본 학습률은 `1e-4`, weight decay는 `1e-5`, warmup 비율은 `0.05`, BF16, AdamW다. 저장 간격은 20,000 step이고 최근 checkpoint 3개를 유지한다. 100,000 step은 실행 예시이며 성공률을 보장하는 최적값이 아니다. 학습 episode와 분리한 검증 episode에서 삽입 동작과 chunk 경계 품질을 평가하여 최종 checkpoint를 선택한다.

동일 출력 경로로 다시 실행하면 trainer가 기존 checkpoint에서 재개할 수 있다. 새 실험은 새로운 출력 경로를 사용하고, 재개할 때는 동일 코드·데이터·설정을 유지한다. `save_only_model=False`이므로 resume에 필요한 optimizer 상태도 보관한다.

정확한 학습 시간은 GPU와 데이터 로딩 속도에 따라 달라진다. smoke 로그의 안정된 구간에서 optimizer step당 시간을 측정하여 `남은 step × 초/step`으로 계산한다. 이미지 크기, 세 카메라, 저장 장치에 따라 처음의 준비 시간은 별도로 추가된다.

## 8. Cyclo용 체크포인트 내보내기

본 학습이 끝난 뒤 먼저 저장된 관측에서 확인한다. `offline_check.py`는 로봇·Zenoh에 연결하지 않는다. 한 관측의 demonstration action을 prefix로 사용하여 인터페이스와 조건부 추론을 검사한다.

```bash
python /guide/offline_check.py \
  --dataset /work/dataset --model /work/run_tt_rtc_100k/checkpoint-100000 \
  --episode 0 --frame 0 --report /work/final_inference.json
```

이 검사는 시뮬레이터의 물리 동작이나 실제 삽입 성공률 검증을 대신하지 않는다. MSE는 물리 단위가 섞인 간단한 진단값이며, 한 프레임의 수치로 정책 성능을 판단하지 않는다. 별도 검증 episode와 여러 진입 시점에서 반복하고 궤적·속도·가속도·chunk 연결을 평가한다.

최종 모델 폴더에는 다음 파일이 있어야 한다.

```text
config.json
model.safetensors 또는 model-*.safetensors + model.safetensors.index.json
processor_config.json
statistics.json
embodiment_id.json
experiment_cfg/                 # trainer가 기록한 경우 함께 보관
trainer_state.json
tt_rtc_manifest.json            # 아래 finalize로 생성
```

원본 checkpoint는 resume용으로 보관하고, 배포용 폴더에는 optimizer 파일을 제외하여 복사한다.

```bash
python - <<'PY'
from pathlib import Path
import shutil
src = Path('/work/run_tt_rtc_100k/checkpoint-100000')
dst = Path('/work/export/Screw_TT_RTC_Base_FrozenVLM')
dst.mkdir(parents=True, exist_ok=False)
for path in src.iterdir():
    if path.suffix == '.safetensors' or path.name in {
        'config.json', 'model.safetensors.index.json', 'processor_config.json',
        'statistics.json', 'embodiment_id.json', 'trainer_state.json', 'experiment_cfg',
    }:
        if path.is_dir():
            shutil.copytree(path, dst / path.name)
        else:
            shutil.copy2(path, dst / path.name)
PY

python /guide/prepare.py finalize \
  --model /work/export/Screw_TT_RTC_Base_FrozenVLM \
  --completed-steps 100000 \
  --code-revision e81d02b5c561dfafd0556f2a4a602016e670920c+cyclo-rtc+training-only

PYTHONPATH=/cyclo:/cyclo/cyclo_brain/policy/groot python - <<'PY'
from runtime.tt_rtc import load_tt_rtc_capability
capability = load_tt_rtc_capability('/work/export/Screw_TT_RTC_Base_FrozenVLM', require_rlt=False)
print(capability.source)
print(capability.payload['training_time_rtc'])
PY
```

`finalize`는 완료 step, 전체 가중치 존재, config·processor 크기와 TT-RTC 설정을 확인하고 파일 SHA-256을 기록한다. 실제로 학습과 검증을 통과한 checkpoint에만 실행한다. `trainer_state.json`이나 `trained=true`라는 문구 자체가 TT-RTC 학습을 증명하지는 않는다. 학습 로그, 패치 해시, 생성한 YAML, 모델 revision, offline report를 함께 보관한다. 기존 manifest는 덮어쓰지 않는다.

학습 출력 루트와 `checkpoint-*`의 파일 배치는 다를 수 있다. 이 절차는 processor가 모델 루트에 같이 저장된 **`checkpoint-100000`**을 사용한다. processor가 별도 `processor/`에만 있다면 해당 학습 결과의 파일을 모델 루트로 함께 복사한 뒤 검사한다. 다른 모델의 processor나 통계를 가져와 검사만 통과시키지 않는다.

## 9. Cyclo 추론에 연결

호스트에서 새 모델을 아래와 같은 **실제 디렉터리**로 복사한다. 모델 루트와 manifest를 symlink로 배치하면 현재 계약 검사에서 거부한다. 기존 `Screw_100k`는 덮어쓰지 않는다.

```bash
# 이 복사 명령만 호스트에서 실행한다.
mkdir -p /home/robotis/cyclo_intelligence/docker/workspace/model/groot/Local
cp -a /home/robotis/groot_tt_rtc_training_work/export/Screw_TT_RTC_Base_FrozenVLM \
  /home/robotis/cyclo_intelligence/docker/workspace/model/groot/Local/
```

Cyclo에서 새 모델을 선택하고 다음 조건을 맞춘다.

| 항목 | 지정할 값 |
|---|---|
| `action_request_mode` | `tt_rtc` |
| `action_policy_mode` | `base` |
| action 차원/주기 | 16차원 / 15Hz |
| prefix 모드 | `CYCLO_TT_RTC_PREFIX_MODE=fixed_first_6` |
| 추론 step | `CYCLO_TT_RTC_NUM_INFERENCE_TIMESTEPS=4` |
| overlap | `CYCLO_TT_RTC_TEMPORAL_OVERLAP_STEPS=0` |
| 최초 검사 backend | native PyTorch |

bootstrap 요청은 `d=0`이고 이후 고정 prefix는 6 steps, 즉 400ms다. 실제 추론 prefix는 **제어 큐가 이미 실행을 확정한 15Hz 물리 action**이어야 한다. 측정 state나 100Hz 보간 명령을 대신 넣지 않는다. 데이터와 같은 좌우 순서·단위로 보내고 processor에서 한 번만 정규화한다. backbone 추론부터 큐 인계까지의 지연이 이 시간 안에 들어오는지도 별도로 측정한다.

현재 Cyclo는 native PyTorch TT-RTC와 DiT만 가속하는 `tensorrt_dit` 경로를 지원한다. 전체 pipeline TRT는 이번 경로에 사용하지 않는다. 기존 `Screw_100k`의 TRT engine은 새 가중치와 다르므로 복사하지 않는다. 새 모델의 PyTorch 검사가 끝난 뒤, **Cyclo GR00T 추론 환경 안에서** 새 engine을 만든다. 아래 예시는 현재 compose의 `/app`, `/gr00t`, `/cyclo_brain_src`, `/workspace` 배치를 사용한다.

```bash
# Cyclo GR00T 추론 환경에서 실행. 기존 서비스의 START 명령이 아니다.
export PYTHONPATH=/app:/gr00t:/cyclo_brain_src:${PYTHONPATH:-}
python -m runtime.prepare_trt_engine \
  --model-path /workspace/model/groot/Local/Screw_TT_RTC_Base_FrozenVLM \
  --robot-type f2 \
  --action-request-mode tt_rtc \
  --workspace-mb 8192
```

engine은 추론 GPU와 호환되는 환경에서 생성한다. 입력 시간 tensor는 state+action의 `[B,41]`이어야 한다. native와 TRT가 같은 관측/noise/prefix에서 허용 오차 내로 일치하는지 확인한 뒤 backend를 바꾼다.

manifest의 `qualification`은 `unqualified / simulation_only`로 생성된다. 이는 로컬 provenance 기록이며 Cyclo의 배포 qualification을 발급하는 기능이 아니다. 기존 runtime의 qualification 검사를 우회하지 않고, 우선 저장 관측과 시뮬레이션으로 검증한다.

## 10. 문제별 확인 위치

| 증상 | 확인할 내용 |
|---|---|
| `inference only` 예외 | 학습 패치 적용 여부와 실제 import되는 `gr00t.__file__` |
| TT 설정이 다시 false | `setup.py`의 `from_pretrained()` override와 저장된 config |
| YAML modality 관련 오류 | 기본 finetune CLI 대신 제공한 `launch_tt_rtc.py` 사용 여부 |
| 32×16 mask 오류 | 양팔 매핑, action delta 0~31, 내부 padding 40×132 |
| `meta/stats.json` 없음 | `/work/dataset` 뷰에서 `generate_stats()` 실행 |
| 이미지 transform 설정 오류 | legacy crop/resize와 shortest-edge 설정의 중복 여부 |
| 가중치 크기 불일치 | 일반 base의 실제 architecture를 유지했는지 확인 |
| TT capability 없음 | 학습 후 dedicated `tt_rtc_manifest.json`을 생성했는지 확인 |
| 추론은 되지만 chunk 경계가 튐 | 확정 action prefix, source clock 15Hz, 단위·관절 순서·정규화 횟수 확인 |
| 새 모델인데 예전 동작과 같음 | 실제 모델 경로 및 engine 가중치 해시 확인; 옛 TRT engine 제거 대신 새 폴더 사용 |

## 11. 다음 작업자에게 전달할 요청문

아래 내용을 전달하면 이 문서를 기준으로 구축 범위를 알 수 있다.

> `/home/robotis/cyclo_intelligence/docs/groot_tt_rtc_training/README.md`대로 별도 학습 환경을 구축해줘. 일반 GR00T N1.7 base에서 시작하고 비전·언어 backbone은 동결해. Screw_100k의 32-step·16차원·15Hz TT-RTC 계약을 맞춰줘. 제공된 두 패치를 순서대로 적용하고, 데이터 뷰와 새 통계를 만든 뒤 CPU 검사 및 20-step GPU smoke test, 저장 checkpoint의 d=0~6 offline 추론까지 진행해줘. 모델 ID/커밋, 이미지 ID, 패치 해시, pip freeze, YAML과 로그를 남겨줘. 기존 Cyclo 서비스와 실제 로봇은 실행하지 마. 환경 검증 결과를 보고하고, 100,000-step 본 학습은 별도 요청에 따라 시작해줘.

학습 자체도 요청할 때는 다음 문장을 추가한다.

> smoke test가 통과하면 문서의 본 학습 설정으로 진행하고, 최종 검증 후 새 이름의 Cyclo 모델 폴더로 내보내줘. `trained=true`는 실제 학습이 완료된 가중치에만 기록해줘.
