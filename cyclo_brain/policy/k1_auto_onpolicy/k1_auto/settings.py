"""Experiment controls, physical time windows and resource limits."""
from dataclasses import dataclass, asdict
from pathlib import Path
import os
import shutil
import subprocess
import time
import json

HOME = Path(os.environ["K1_AUTO_HOME"]) if "K1_AUTO_HOME" in os.environ else Path(__file__).resolve().parents[1]
PROJECT = Path.cwd()
SINGLE = PROJECT / "outputs/cap_guide/paired_triple/single"
BC = SINGLE / "bc/model.pt"


@dataclass(frozen=True)
class Config:
    seed: int = 20261224
    workers: int = 2
    probe_cases: int = 8
    pair_cases: int = 8
    warmup_pairs: int = 6
    warmup_min: int = 12
    warmup_max: int = 110
    stagnation: int = 6
    recovery_limit: int = 2
    max_parameter_kl: float = .06
    max_action_kl: float = .005
    dev_cases: int = 24
    extended_cases: int = 48
    goal_dev: int = 22
    fixed_interval: int = 10
    final_goal: bool = False
    feedback: bool = False
    rule_based: bool = False

    def check(self):
        if self.rule_based and (not self.feedback or self.dev_cases!=24 or self.extended_cases!=48):
            raise ValueError("Rule-based training needs full feedback evaluation")
        if not 1 <= self.workers <= 4:
            raise ValueError("Choose 1–4 CPU workers.")
        for key, val in (("probe_cases", self.probe_cases), ("pair_cases", self.pair_cases),
                         ("warmup_pairs", self.warmup_pairs), ("dev_cases", self.dev_cases),
                         ("extended_cases", self.extended_cases)):
            if val < 2 or val % 2:
                raise ValueError(f"{key} must be even and at least 2")
        if self.warmup_pairs > 6 or self.pair_cases > 16 or self.dev_cases > 24 or self.extended_cases > 48:
            raise ValueError("Batch size exceeds supported limits")
        if self.warmup_min < 1 or self.warmup_max < self.warmup_min or self.stagnation < 1:
            raise ValueError("Invalid warmup or stagnation limits")
        if not 0 < self.max_parameter_kl <= .12 or not 0 < self.max_action_kl <= .02:
            raise ValueError("Invalid trust region")
        if self.goal_dev < 1 or self.goal_dev > self.dev_cases:
            raise ValueError("Goal must fit development set")
        if self.final_goal and (self.dev_cases != 24 or self.extended_cases != 48):
            raise ValueError("Final target requires complete development sets")
        return self

    def manifest(self):
        values = asdict(self)
        if not self.feedback:
            values.pop("feedback")  # Preserve pre-existing immutable session records.
        if not self.rule_based:
            values.pop("rule_based")
        return values


# Open-ended experiments can append a new envelope, initialized with zero
# weights. These initial phase envelopes are the empirically useful K1 phases.
WINDOWS = {
    "grasp": (0, 40, 680, 725),
    "opening": (725, 765, 786, 820),
    "pour": (1010, 1050, 1130, 1165),
    "return": (1250, 1300, 1450, 1535),
    "entry": (1440, 1500, 1680, 1832),
    "turn": (1770, 1830, 2000, 2050),
    "seal": (2034, 2074, 2090, 2128),
    "release": (2090, 2140, 2460, 2780),
}

FAMILIES = {
    "grasp": ("grip", "center"),
    "opening": ("lift", "rotation", "grip"),
    "pour": ("pitch", "height"),
    "return": ("center", "height", "tilt"),
    "entry": ("center", "depth", "tilt", "grip"),
    "turn": ("rotation", "depth", "grip"),
    "seal": ("grip", "rotation", "depth"),
    "release": ("grip", "height"),
}


@dataclass(frozen=True)
class ResourceGuard:
    workers: int
    min_disk_gib: float = 25
    min_mem_gib: float = 10
    max_load_fraction: float = .85
    min_gpu_free_mib: int = 4500
    max_gpu_util: int = 85
    max_gpu_temp: int = 80
    max_cpu_temp: int = 85

    adaptive: bool = False

    def snapshot(self, root):
        mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 1048576
        disk = shutil.disk_usage(root).free / 2**30
        cpus = len(os.sched_getaffinity(0))
        load = os.getloadavg()[0]
        temperatures=[]
        for device in Path("/sys/class/hwmon").glob("hwmon*"):
            try:
                if (device/"name").read_text().strip() not in ("coretemp","k10temp","zenpower"):continue
                for sensor in device.glob("temp*_input"):
                    try:temperatures.append(int(sensor.read_text())/1000)
                    except (OSError,ValueError):continue
            except OSError:continue
        cpu_temp=max(temperatures) if temperatures else None
        gpu = None
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=5)
            free, util, temp = map(int, output.splitlines()[0].split(","))
            gpu = {"free_mib": free, "util": util, "temp_c": temp}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return {"load": round(load, 2), "cpus": cpus, "cpu_temp_c":cpu_temp,"mem_gib": round(mem, 2),
                "disk_gib": round(disk, 2), "gpu": gpu}

    def capacity(self, st, requested, *, idle=0):
        gpu = st["gpu"]
        if (st["mem_gib"] < self.min_mem_gib or st["disk_gib"] < self.min_disk_gib
                or (st["cpu_temp_c"] is not None and st["cpu_temp_c"] > self.max_cpu_temp)):
            return 0
        if gpu and (gpu["util"] > self.max_gpu_util or gpu["temp_c"] > self.max_gpu_temp):
            return 0
        if self.adaptive:
            # Budget 640 MiB per EGL renderer and keep 768 MiB free for other clients.
            if gpu is None:
                return 0
            # An initialized idle worker already owns its EGL context and model.
            # Keep 204 MiB of growth margin for the observed 436 MiB context.
            reuse = min(idle, requested)
            vram = gpu["free_mib"] - 768
            ram = st["mem_gib"] - 6
            reuse = min(reuse, max(0, vram // 204), max(0, int(ram / .5)))
            requested = min(requested, reuse + (vram - 204 * reuse) // 640,
                            reuse + int((ram - .5 * reuse) / 2),
                            int(st["cpus"] * self.max_load_fraction - st["load"]))
            return max(0, requested)
        if (st["mem_gib"] < self.workers * 2 + 6
                or st["load"] + self.workers > st["cpus"] * self.max_load_fraction
                or (gpu and gpu["free_mib"] < self.min_gpu_free_mib)):
            return 0
        return requested

    def wait(self, root, requested=1):
        while True:
            if (root / "STOP").exists():
                raise SystemExit("STOP requested; existing artifacts are preserved.")
            st = self.snapshot(root)
            slots = self.capacity(st, requested)
            with (root/"resources.jsonl").open("a") as file:
                file.write(json.dumps(dict(st,time=time.time(),proceed=bool(slots),slots=slots))+"\n")
            if slots:
                return dict(st, slots=slots)
            print("Waiting for resources:", st, flush=True)
            time.sleep(20)

    def results(self, root, pool_factory, parent, operation, pending, workers):
        from concurrent.futures import as_completed

        if not self.adaptive:
            with pool_factory(min(workers,len(pending)), Path(parent)) as pool:
                for offset in range(0,len(pending),workers):
                    self.wait(root)
                    jobs=pending[offset:offset+workers]
                    for future in as_completed([pool.submit(operation, job) for job in jobs]):
                        yield future.result()
            return

        from concurrent.futures import FIRST_COMPLETED, wait
        from contextlib import ExitStack

        limit = self.workers if workers > 1 else 1
        active = {}
        idle = []
        offset = 0
        # One executor per slot keeps an initialized renderer available for reuse
        # and lets us release individual contexts when other clients need memory.
        with ExitStack() as stack:
            while offset < len(pending) or active:
                if (root / "STOP").exists():
                    raise SystemExit("STOP requested; existing artifacts are preserved.")
                remaining = len(pending) - offset
                room = min(limit - len(active), remaining)
                if room:
                    # A manual training comparison can share the same four-worker quota.
                    if limit>1:
                        import fcntl
                        leases={os.environ.get(name) for name in
                                ("K1_PILOT_LOCK","K1_REFERENCE_LOCK","K1_DESCENT_LOCK")}
                        reserved_slots=0
                        for reserved in leases-{None,""}:
                            with open(reserved,"a") as lease:
                                try:
                                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                                except BlockingIOError:
                                    reserved_slots+=1
                        room=min(room,max(0,limit-reserved_slots-len(active)))
                if room:
                    st = self.snapshot(root)
                    slots = self.capacity(st, room, idle=len(idle))
                    with (root/"resources.jsonl").open("a") as log:
                        log.write(json.dumps(dict(st, time=time.time(), proceed=bool(slots),
                                                  slots=slots, active=len(active), idle=len(idle)))+"\n")
                    if slots:
                        print("Parallel workers:", len(active)+slots, "pending:", remaining,
                              "new jobs:", slots, flush=True)
                    for _ in range(slots):
                        pool = idle.pop() if idle else stack.enter_context(pool_factory(1, Path(parent)))
                        active[pool.submit(operation, pending[offset])] = pool
                        offset += 1
                    while idle:
                        idle.pop().shutdown(wait=True)
                    if not active:
                        print("Waiting for resources:", st, flush=True)
                        time.sleep(20)
                        continue
                if active:
                    # Recheck spare capacity after startup, even during long episodes.
                    timeout = 10 if offset < len(pending) and len(active) < limit else None
                    done, _ = wait(active, timeout=timeout, return_when=FIRST_COMPLETED)
                    for future in done:
                        idle.append(active.pop(future))
                        yield future.result()
