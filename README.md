# Cyclo Intelligence

## TT-RTC inference and RL Token training

The control loop consumes commands faster than the policy produces them. This branch keeps committed actions intact and trains on the commands that actually ran.

**Fork and contribution** · I worked on TT-RTC inference, RL Token training and camera previews. The replay contract distinguishes proposed actions from executed actions during intervention.

[`rlt_recorder.py`](cyclo_data/cyclo_data/recorder/rlt_recorder.py) · [`stage2.py`](cyclo_brain/algorithm/rl/rlt/stage2.py) · [`tt_rtc_timeline.py`](cyclo_brain/policy/common/runtime/main_runtime/tt_rtc_timeline.py)

## System architecture

The timeline holds the last target across an underrun. During warm-up the actor imitates executed actions. During RL the critic evaluates actions and successful demonstrations constrain the actor.

```mermaid
flowchart TD
    A["Policy prediction"] --> B["Action timeline"]
    B --> C["Executed actions"]
    C --> D["Replay with outcomes"]
    D --> E["Actor warm-up"]
    E --> F["Critic and RL updates"]
    F --> G["Updated policy"]
```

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
