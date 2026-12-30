import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from k1_auto.settings import ResourceGuard


def snapshot(free):
    return dict(load=10, cpus=24, cpu_temp_c=70, mem_gib=20, disk_gib=100,
                gpu=dict(free_mib=free, util=12, temp_c=35))


class ResourceTests(unittest.TestCase):
    def test_capacity(self):
        guard = ResourceGuard(4, adaptive=True)
        for slots, free in enumerate([1200, 1533, 2100, 2800, 4500]):
            self.assertEqual(guard.capacity(snapshot(free), 4), slots)
        self.assertEqual(guard.capacity(dict(snapshot(4500), load=19), 4), 1)
        self.assertEqual(guard.capacity(dict(snapshot(4500), cpu_temp_c=86), 4), 0)
        self.assertEqual(guard.capacity(dict(snapshot(4500), gpu=None), 4), 0)
        self.assertEqual(ResourceGuard(2).capacity(snapshot(2100), 2), 0)

    def test_live_worker_budget(self):
        guard = ResourceGuard(4, adaptive=True)
        self.assertEqual(guard.capacity(snapshot(1514), 2), 1)
        self.assertEqual(guard.capacity(snapshot(1100), 2, idle=1), 1)
        self.assertEqual(guard.capacity(snapshot(900), 2, idle=1), 0)
        self.assertEqual(guard.capacity(dict(snapshot(4500), load=19.5), 2, idle=1), 0)
        for field, value in (("util", 86), ("temp_c", 81)):
            st = snapshot(4500)
            st["gpu"][field] = value
            self.assertEqual(guard.capacity(st, 4, idle=1), 0)

    def test_eight_workers_still_fit_measured_resource_limits(self):
        guard=ResourceGuard(8,adaptive=True)
        spare=dict(snapshot(29_000),load=4.25,mem_gib=52)
        self.assertEqual(guard.capacity(spare,8),8)
        self.assertEqual(guard.capacity(dict(spare,load=16),8),4)
        self.assertEqual(guard.capacity(dict(spare,cpu_temp_c=86),8),0)

    def test_training_and_three_leases_fit_the_shared_quota(self):
        import fcntl
        from contextlib import ExitStack
        guard=ResourceGuard(4,adaptive=True)
        sizes=[]
        def pool(size,parent):
            sizes.append(size)
            return ThreadPoolExecutor(size)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            env={}
            for key in ("K1_PILOT_LOCK","K1_REFERENCE_LOCK","K1_DESCENT_LOCK"):
                path=Path(tmp)/key
                lease=stack.enter_context(path.open("a"))
                fcntl.flock(lease,fcntl.LOCK_EX)
                env[key]=str(path)
            with patch.dict("os.environ",env),patch.object(ResourceGuard,"snapshot",return_value=snapshot(6000)):
                self.assertEqual(list(guard.results(Path(tmp),pool,"model.pt",abs,[-2,-3,-4],2)),[2,3,4])
        self.assertEqual(sizes,[1])

    def test_resize_preserves_pending_jobs(self):
        guard = ResourceGuard(4, adaptive=True)
        sizes = []

        def pool(size, parent):
            sizes.append(size)
            return ThreadPoolExecutor(size)

        with TemporaryDirectory() as directory, patch.object(
            ResourceGuard, "snapshot", side_effect=[snapshot(1533)] + [snapshot(4500)]*8
        ):
            results = list(guard.results(Path(directory), pool, "model.pt", abs, list(range(7)), 2))
        self.assertEqual(sizes, [1]*4)
        self.assertEqual(sorted(results), list(range(7)))
