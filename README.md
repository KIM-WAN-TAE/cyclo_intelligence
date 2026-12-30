# Cyclo Intelligence

## TT-RTC inference and RL Token training

Use this branch to train from robot sessions where a slow policy can miss a control deadline or an operator can correct a proposed action.

> **Example** · If the policy proposes moving left and the operator moves right, the resulting observation follows a rightward motion. Pairing it with the original prediction would teach the wrong transition.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Schedule targets](cyclo_brain/policy/common/runtime/main_runtime/tt_rtc_timeline.py) | Preserve the committed prefix when a prediction arrives and hold the last target when the queue runs dry. |
| [Record what ran](cyclo_data/cyclo_data/recorder/rlt_recorder.py) | Save the executed action with the corresponding transition so replay includes operator corrections. |
| [Train in stages](cyclo_brain/algorithm/rl/rlt/stage2.py) | First imitate recorded actions. Then use a critic to score actions while retaining a demonstration loss on successful examples. |

**Fork and contribution** · I worked on TT-RTC inference, RL Token training and camera previews. The replay contract distinguishes proposed actions from executed actions during intervention.

[한국어 구조 설명](README.ko.md#시스템-아키텍처) · [Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.ko.md#시스템-아키텍처) · **English**

When an operator intervenes, the corrected action produces the next observation. The recorder **pairs the executed action with its outcome** so training does not credit an unexecuted prediction.

[![Cyclo · RL · Learning from executed actions and their outcomes](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Schedule the action** · TT-RTC preserves committed actions and updates the remaining horizon from a new prediction. During a gap, hold the last target and resume interpolation from that position.
2. **Record the transition** · When an operator corrects a proposal, store the executed correction. The recorder pairs that action with the observation transition and outcome for replay.
3. **Update the policy** · First train the actor to imitate recorded actions. Then use twin critics to evaluate actions and keep a demonstration objective on successful examples. The updated checkpoint can supply the next inference run.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

```mermaid
flowchart TD
    A["Policy prediction"] --> B["Action timeline"]
    B --> C["Executed actions"]
    C --> D["Replay with outcomes"]
    D --> E["Actor warm-up"]
    E --> F["Critic and RL updates"]
    F --> G["Updated policy"]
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

[`rlt_recorder.py`](cyclo_data/cyclo_data/recorder/rlt_recorder.py) · [`stage2.py`](cyclo_brain/algorithm/rl/rlt/stage2.py) · [`tt_rtc_timeline.py`](cyclo_brain/policy/common/runtime/main_runtime/tt_rtc_timeline.py)

</details>

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch feature/rl_playground_simplify --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

Run from the repository root.

```bash
python3 -m pytest -q cyclo_brain/policy/common/runtime/tests/test_tt_rtc_timeline.py
```

Python 3, NumPy and pytest run 11 timeline tests, including delayed refills and prefix replacement.

### Run the system

With the project’s training dependencies installed, run `python3 -m pytest -q cyclo_brain/algorithm/rl/tests/test_rlt_training_phases.py` to exercise phase transitions on fixture data. Check the [training CLI](cyclo_brain/policy/groot/runtime/rlt_stage2_training_cli.py) for replay and checkpoint requirements.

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
