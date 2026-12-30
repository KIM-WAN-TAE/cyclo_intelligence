# Cyclo Intelligence

## Recording, policy inference and execution

Use Cyclo Intelligence to record a robot demonstration or run a trained policy in a managed session. The three packages below separate task sequencing, data capture and inference.

> **Example** · If a recording appears to finish but the next training run has no examples, first check whether the session reached recording, then look for the recorded and converted data.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Manage a session](orchestrator/README.md) | Follow the behavior tree to see when recording or inference starts and stops. |
| [Prepare examples](cyclo_data/README.md) | Capture demonstrations and convert them into the representation used for training. |
| [Run a policy](cyclo_brain/README.md) | Load a checkpoint, process observations and return action targets to the runtime. |

**Fork and contribution** · The default branch follows upstream. My contributions are on [TT-RTC and RL Token training](https://github.com/KIM-WAN-TAE/cyclo_intelligence/tree/feature/rl_playground_simplify) and [K1 walking and manipulation](https://github.com/KIM-WAN-TAE/cyclo_intelligence/tree/feature/k1-fetchman-xr1).

[한국어 구조 설명](README.ko.md#시스템-아키텍처) · [Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.ko.md#시스템-아키텍처) · **English**

Recording and inference run in separate sessions. Cyclo Data pairs observations with actions for training. Cyclo Brain loads the resulting **checkpoint** and predicts actions from fresh observations.

[![Cyclo · From recorded demonstrations to policy execution](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Select a session** · The orchestrator handles user requests and session state. When a behavior tree drives the task, a separate process communicates with the coordinator through ROS 2 services.
2. **Record demonstrations** · Cyclo Data captures observations and actions and converts the recording for training. A training run consumes those examples and saves a policy checkpoint.
3. **Run inference** · Cyclo Brain loads the selected checkpoint and converts fresh observations into action targets. Execution produces the next observation, and the orchestrator coordinates session shutdown.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

```mermaid
flowchart TD
    A["Session request"] --> B["Orchestrator"]
    B -->|record| C["Cyclo Data"]
    C --> D["Demonstrations"]
    D -->|training| E["Policy checkpoint"]
    E --> F["Cyclo Brain"]
    B -->|inference session| F
    F --> G["Action targets"]
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,D,E,F operation
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class G result
```

</details>

<details>
<summary>Source files</summary>

[`orchestrator/README.md`](orchestrator/README.md) · [`cyclo_data/README.md`](cyclo_data/README.md) · [`cyclo_brain/README.md`](cyclo_brain/README.md) · [`interfaces/`](interfaces/)

</details>

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

Run from the repository root.

```bash
python3 -m pytest -q test_install_sh.py
```

Python 3, Bash and pytest are sufficient for the 11 installer tests. They use temporary directories and stub commands. They do not start a policy.

### Run the system

For a configured ROS 2 installation, source its workspace and run `ros2 launch orchestrator orchestrator_bringup.launch.py`. The [orchestrator guide](orchestrator/README.md) describes the separate behavior tree process. The installer below targets the upstream distribution.

---

Cyclo Intelligence is a Physical AI platform for data recording, dataset
conversion, policy training, inference, and robot execution with AI Worker.
For detailed usage instructions, please refer to the documentation below.
  - [Documentation for AI Worker Imitation Learning](https://docs.robotis.com/docs/systems/aiworker/imitation_learning/)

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
