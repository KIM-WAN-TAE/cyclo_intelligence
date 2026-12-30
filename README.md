# Cyclo Intelligence · K1 HX4 water pouring

This branch adds the training loop and model selection tests for a simulated K1 HX4. The [handoff guide](cyclo_brain/policy/k1_auto_onpolicy/README.md) lists the separately supplied simulator, demonstrations and checkpoints.

[Training architecture](#system-architecture) · [한국어](README.ko.md#시스템-아키텍처) · [Quick start](#quick-start)

**[Training code](cyclo_brain/policy/k1_auto_onpolicy/k1_auto/)** · [Policy updates](cyclo_brain/policy/k1_auto_onpolicy/k1_auto/learner.py) · [Training rules](cyclo_brain/policy/k1_auto_onpolicy/BC_RULES.md)

[![K1 opens a bottle, pours water into a cup and screws the cap back on in MuJoCo](docs/media/water_pouring_demo.gif)](docs/media/water_pouring_demo.mp4)

**[Watch MP4](docs/media/water_pouring_demo.mp4)** · 27 seconds · Silent

This MuJoCo replay shows the [`left_0004` teacher demonstration](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/blob/74657250d8c1a2a984805ef19368aa716b82ff7a/docs/media/provenance.json). The model selection results below come from separate, unassisted trials.

## System architecture

[한국어](README.ko.md#시스템-아키텍처) · **English**

A candidate must improve completion on 24 development trials without losing ground on 48 extended trials. **In a recorded comparison, completions rose from 21/24 to 22/24 but fell from 36/48 to 35/48 on the extended set.** The selection rule keeps the previous best model in this case.

[![K1 HX4 · Training and selecting a water-pouring policy](docs/architecture/k1-hx4-training.svg)](docs/architecture/k1-hx4-training.svg)

[Handoff guide](cyclo_brain/policy/k1_auto_onpolicy/README.md) · [Recorded comparison and rules](cyclo_brain/policy/k1_auto_onpolicy/BC_RULES.md) · [Selection code](cyclo_brain/policy/k1_auto_onpolicy/k1_auto/progression.py#L115-L175)

<details>
<summary>How each step works</summary>

1. **Start from the same baseline.** Verify the 50,000-step behavior cloning checkpoint and 48 original demonstrations. Collect new trajectories with the current policy in MuJoCo.
2. **Train a candidate.** Use paired exploration and demonstrations for DAPG. When a task stage repeatedly fails, target that stage and verify any recovery before adding it to training.
3. **Check for regressions.** Run the parent and candidate without assistance from matched initial states. Check cap removal, the amount poured, cap seating, fastening and full completion separately under normal and disturbed conditions.
4. **Select the best model.** Use layouts reserved for evaluation. Development completions must increase, and neither normal nor disturbed completions may decrease on either set. Both sets inform model selection.

</details>

<details>
<summary>Training decisions · Mermaid</summary>

```mermaid
flowchart TD
    A["BC checkpoint and 48 demonstrations"] --> B["Collect fresh MuJoCo trials"]
    B --> C["Train a DAPG candidate"]
    C --> D{"Matched check without assistance"}
    D -->|Stage regression| R["Restore the last accepted training state"]
    R --> B
    D -->|Continue training| B
    D -->|Evaluate| E["24 development trials"]
    E -->|Eligible or first target reached| F["48 extended trials"]
    E -->|Otherwise| G["Keep the best model"]
    F --> H{"More development completions and no decline by condition on either set?"}
    H -->|Yes| I["Replace the best model"]
    H -->|No| G
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,R operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class D,E,F,H decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class G,I result
```

</details>

<details>
<summary>Cyclo platform overview · recording and inference</summary>

Recording and inference sessions start at the same coordinator. A checkpoint trained from recorded demonstrations connects the two paths.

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

[`orchestrator/README.md`](orchestrator/README.md) · [`cyclo_data/README.md`](cyclo_data/README.md) · [`cyclo_brain/README.md`](cyclo_brain/README.md) · [`interfaces/`](interfaces/)

</details>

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

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch feature/k1-hx4-water-pouring-handoff --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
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
