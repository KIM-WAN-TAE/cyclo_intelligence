"""Full-frame compatibility preserves trained pixels and legacy preprocessing."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.processor_compat import install_full_frame_processor_compat


def checkpoint(path, **overrides):
    settings = dict(preserve_full_frame=True, use_albumentations=False,
                    image_crop_size=[480, 640], image_target_size=[480, 640],
                    letter_box_transform=False)
    settings.update(overrides)
    (path / 'processor_config.json').write_text(json.dumps(dict(processor_kwargs=settings)))
    return settings


def test_full_frame_pixels_are_preserved_and_legacy_models_keep_transforms(tmp_path):
    settings = checkpoint(tmp_path)
    class OldProcessor:
        def __init__(self, **kwargs):
            self.train_image_transform = 'legacy_train'
            self.eval_image_transform = 'legacy_eval'
    module = SimpleNamespace(Gr00tN1d7Processor=OldProcessor)
    with patch.dict(sys.modules, {'gr00t.model.gr00t_n1d7.processing_gr00t_n1d7': module}):
        install_full_frame_processor_compat(str(tmp_path))
        wrapped = OldProcessor.__init__
        install_full_frame_processor_compat(str(tmp_path))
        assert OldProcessor.__init__ is wrapped
        processor = OldProcessor(**settings)
        pixels = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3).astype(np.uint8)
        for transform in (processor.train_image_transform, processor.eval_image_transform):
            assert np.array_equal(transform(pixels).numpy().transpose(1, 2, 0), pixels)
        legacy = OldProcessor(preserve_full_frame=False)
        assert legacy.train_image_transform == 'legacy_train'
        assert legacy.eval_image_transform == 'legacy_eval'
        with pytest.raises(ValueError):
            OldProcessor(preserve_full_frame=1)


@pytest.mark.parametrize('overrides', [dict(use_albumentations=True), dict(letter_box_transform=True),
                                    dict(image_crop_size=[230, 230]), dict(preserve_full_frame='true')])
def test_conflicting_full_frame_settings_are_rejected(tmp_path, overrides):
    checkpoint(tmp_path, **overrides)
    class OldProcessor:
        def __init__(self, **kwargs):
            pass
    with patch.dict(sys.modules, {'gr00t.model.gr00t_n1d7.processing_gr00t_n1d7':
                                 SimpleNamespace(Gr00tN1d7Processor=OldProcessor)}):
        with pytest.raises(ValueError):
            install_full_frame_processor_compat(str(tmp_path))


def test_existing_native_full_frame_support_is_left_intact(tmp_path):
    checkpoint(tmp_path)
    class NativeProcessor:
        def __init__(self, preserve_full_frame=False):
            pass
    original = NativeProcessor.__init__
    with patch.dict(sys.modules, {'gr00t.model.gr00t_n1d7.processing_gr00t_n1d7':
                                 SimpleNamespace(Gr00tN1d7Processor=NativeProcessor)}):
        install_full_frame_processor_compat(str(tmp_path))
    assert NativeProcessor.__init__ is original
