import importlib.util
import os
from pathlib import Path
import pytest
from launch import LaunchContext
from launch.actions import OpaqueFunction


def test_bringup_lock_rejects_duplicates_and_releases_on_close(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'launch/orchestrator_bringup.launch.py'
    spec = importlib.util.spec_from_file_location('bringup_lock_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lock = str(tmp_path / 'instance.lock')
    fd = module._acquire_instance_lock(lock)
    try:
        assert not os.get_inheritable(fd)
        with pytest.raises(RuntimeError, match='already running'):
            module._acquire_instance_lock(lock)
    finally:
        os.close(fd)
    restarted = module._acquire_instance_lock(lock)
    os.close(restarted)


def test_description_inspection_does_not_acquire_instance_lock(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'launch/orchestrator_bringup.launch.py'
    spec = importlib.util.spec_from_file_location('bringup_inspection_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    acquire = module._acquire_instance_lock
    descriptors = []

    def acquire_test_lock():
        descriptors.append(acquire(str(tmp_path / 'instance.lock')))

    monkeypatch.setattr(module, '_acquire_instance_lock', acquire_test_lock)
    try:
        # IncludeLaunchDescription inspects a description before loading it
        # again for execution. Neither load should have runtime side effects.
        inspected = module.generate_launch_description()
        inspected.get_launch_arguments()
        executed = module.generate_launch_description()
        assert descriptors == []

        guard = executed.entities[0]
        assert isinstance(guard, OpaqueFunction)
        assert guard.execute(LaunchContext()) == []
        assert len(descriptors) == 1

        duplicate = module.generate_launch_description()
        with pytest.raises(RuntimeError, match='already running'):
            duplicate.entities[0].execute(LaunchContext())
    finally:
        for fd in descriptors:
            os.close(fd)
