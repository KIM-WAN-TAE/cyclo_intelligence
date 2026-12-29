# Cyclo Intelligence

## Recording, policy inference and execution

Cyclo Intelligence coordinates robot sessions, records demonstrations and serves learned policies. Which component to inspect depends on whether the failure is in the task sequence, recorded data or model execution.

**Fork and contribution** · The default branch follows upstream. My contributions are on [TT-RTC and RL Token training](https://github.com/KIM-WAN-TAE/cyclo_intelligence/tree/feature/rl_playground_simplify) and [K1 walking and manipulation](https://github.com/KIM-WAN-TAE/cyclo_intelligence/tree/feature/k1-fetchman-xr1).

[`orchestrator/README.md`](orchestrator/README.md) · [`cyclo_data/README.md`](cyclo_data/README.md) · [`cyclo_brain/README.md`](cyclo_brain/README.md) · [`interfaces/`](interfaces/)

## System architecture

The orchestrator manages session state. Cyclo Data owns recording and conversion. Cyclo Brain loads the selected policy and handles inference. The checkpoint bridges offline training and runtime execution.

```mermaid
flowchart TD
    A["Session request"] --> B["Orchestrator"]
    B -->|record| C["Cyclo Data"]
    C --> D["Demonstrations"]
    D -->|training| E["Policy checkpoint"]
    E --> F["Cyclo Brain"]
    B -->|inference session| F
    F --> G["Action targets"]
```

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
