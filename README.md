# Cyclo Intelligence

## K1 walking and grasping in MuJoCo

Use this example to test a K1 robot walking to a shelf, gripping a box with both arms and carrying it to a destination in MuJoCo.

> **Example** · If the robot reaches the shelf but an arm shifts at takeover, check the joint names. The two controllers can describe the same pose with different array orders.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Predict the approach](examples/k1_fetchman_xr1/demo.py) | Use two camera frames and robot state to predict a local movement target for locomotion. |
| [Preserve the pose](examples/k1_fetchman_xr1/robot_state.py) | Match 23 joint values by name and carry over the foot contacts at the transition to manipulation. |
| [Evaluate the task](examples/k1_fetchman_xr1/simulation/README.md) | Inspect approach, lift, carry and placement separately to locate the first failed stage. |

**Fork and contribution** · I connected the walking and grasping interfaces, mapped joint order by name and recorded the Case 02 walkthrough. The sample below isolates the state conversion.

[한국어 구조 설명](README.ko.md#시스템-아키텍처) · [Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.ko.md#시스템-아키텍처) · **English**

Of the 28 state values, three are angular rates and two are foot contacts. The adapter **reorders only the 23 joint angles by name**. The standalone check covers that conversion. The full simulation also runs the grasp and carry.

[![Cyclo · K1 · Extracting grasp joint angles from walking state](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Generate waypoints** · FetchMan reads two successive images and 28 state values to predict body-relative targets. SONIC follows them to the shelf.
2. **Transfer the pose** · The converter separates three angular rates and two contact flags from the joint angles. It checks that both models name the same joints and exports only the 23 angles in XR-1 order.
3. **Carry and place** · In the full simulation XR-1 controls the arms for lifting and placement with a walking phase between them. The standalone command below checks the joint conversion at the handoff.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

```mermaid
flowchart TD
    A["Two frames and robot state"] --> B["FetchMan"]
    B --> C["SONIC approach"]
    C --> D["Reorder 23 joints"]
    D --> E["XR-1 grasp"]
    E --> F["Carry and place"]
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,D,E operation
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class F result
```

</details>

<details>
<summary>Source files</summary>

[`robot_state.py`](examples/k1_fetchman_xr1/robot_state.py) · [`demo.py`](examples/k1_fetchman_xr1/demo.py) · [`simulation/README.md`](examples/k1_fetchman_xr1/simulation/README.md)

</details>

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch feature/k1-fetchman-xr1 --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

Run from the repository root.

```bash
cd examples/k1_fetchman_xr1
python3 robot_state.py state.json --output outputs/joints.json
```

Using Python 3.12, expect 23 joints in radians and two contact flags. No checkpoint is needed for this step.

### Run the system

Stay in the example directory. Follow the [setup guide](examples/k1_fetchman_xr1/README.md), then run `bash get_weights.sh fetchman` with authorized access before `python3 demo.py`. The local `check_results.py` also reads the FetchMan checkpoint to verify its identity.

---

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
