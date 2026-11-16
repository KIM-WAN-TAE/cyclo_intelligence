from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from supervisor_api.camera_preview import CameraCache, LatestFrame


def test_slow_consumers_get_only_latest_original_bytes():
    frame = LatestFrame()
    for payload in (b'first', b'second', b'original-jpeg'):
        frame.update(SimpleNamespace(format='bgr8; jpeg compressed bgr8', data=payload))
    data, content_type, sequence, age = frame.latest()
    assert data == b'original-jpeg'
    assert content_type == 'image/jpeg'
    assert sequence == 3
    assert age < 1
    assert frame.latest(after=sequence, timeout=0) is None


def test_stalled_camera_does_not_replay_stale_frames(monkeypatch):
    monkeypatch.setattr('supervisor_api.camera_preview.time.monotonic', lambda: 100)
    frame = LatestFrame()
    frame.update(SimpleNamespace(format='jpeg', data=b'original'))
    monkeypatch.setattr('supervisor_api.camera_preview.time.monotonic', lambda: 102)
    assert frame.latest(timeout=0) is None


def test_clients_share_one_cache_and_bad_topics_are_rejected():
    cache = CameraCache()
    cache.thread = SimpleNamespace(is_alive=lambda: True)
    assert cache.acquire('/head/image') is cache.acquire('/head/image/compressed')
    for topic in ('http://host/image', '/head/../image', '//image', ''):
        with pytest.raises(HTTPException) as error:
            cache.acquire(topic)
        assert error.value.status_code == 400


def test_invalid_format_does_not_replace_a_valid_frame():
    frame = LatestFrame()
    frame.update(SimpleNamespace(format='png', data=b'original-png'))
    frame.update(SimpleNamespace(format='16UC1; compressedDepth', data=b'unsupported'))
    assert frame.latest()[:3] == (b'original-png', 'image/png', 1)
