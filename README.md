# Cyclo Intelligence

Cyclo Intelligence is a Physical AI platform for data recording, dataset
conversion, policy training, inference, and robot execution with AI Worker.
For detailed usage instructions, please refer to the documentation below.
  - [Documentation for AI Worker Imitation Learning](https://docs.robotis.com/docs/systems/aiworker/imitation_learning/)

## K1 FetchMan + XR-1

K1이 선반의 상자를 양손으로 들어 테이블까지 옮기는 MuJoCo 실험입니다. FetchMan은 머리 카메라 영상 두 장과 로봇 상태 28개 값으로 이동 경로와 선반 앞 정렬 목표를 계산합니다. SONIC이 보행을 제어하고 XR-1이 양팔을 움직여 상자를 들고 내려놓습니다.

**Case 02 · 무작위 상자 배치 · 2배속**

[![K1 Case 02 in MuJoCo at 2× speed](examples/k1_fetchman_xr1/videos/k1-case02.gif)](examples/k1_fetchman_xr1/videos/k1-case02.mp4)

[한국어 실행 가이드](examples/k1_fetchman_xr1/README.md) · [로봇 상태 28개 입력](examples/k1_fetchman_xr1/README.md#statejson에-넣는-28개-값) · [FetchMan 모델 구조](examples/k1_fetchman_xr1/README.md#fetchman이-이동-목표를-계산하는-과정) · [Case 02 원속도 영상](examples/k1_fetchman_xr1/videos/k1-case02.mp4)

## Cyclo Intelligence installation

To install Cyclo Intelligence:

```bash
curl -fsSL https://raw.githubusercontent.com/ROBOTIS-GIT/cyclo_intelligence/main/install.sh | bash
```

On ROBOTIS robot PCs whose host name starts with `ffw`, the installer places
the checkout under `/mnt/ssd/cyclo_intelligence` and bind-mounts it at
`~/cyclo_intelligence`. On other PCs, it installs directly under
`~/cyclo_intelligence`.

To learn more about the ROS 2 packages for the AI Worker, visit:
  - [AI Worker ROS 2 Packages](https://github.com/ROBOTIS-GIT/ai_worker)

To explore our open-source platforms in a simulation environment, visit:
  - [Simulation Models](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie)

For usage instructions and demonstrations of the AI Worker, check out:
  - [Tutorial Videos](https://www.youtube.com/@ROBOTISOpenSourceTeam)

To access datasets and pre-trained models for our open-source platforms, see:
  - [AI Models & Datasets](https://huggingface.co/ROBOTIS)

To use Docker images for running Cyclo Intelligence, visit:
  - [Docker Images](https://hub.docker.com/u/robotis)
