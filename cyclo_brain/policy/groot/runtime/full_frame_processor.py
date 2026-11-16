"""Load full-frame inference checkpoints with older GR00T processor images."""

import inspect
import json
from pathlib import Path


def ensure_full_frame_processor_support(model_path):
    config = Path(model_path) / "processor_config.json"
    if not config.is_file():
        return
    kwargs = json.loads(config.read_text()).get("processor_kwargs", {})
    if "preserve_full_frame" not in kwargs:
        return
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    install_full_frame_support(Gr00tN1d7Processor)


def install_full_frame_support(processor_class):
    original = processor_class.__init__
    if "preserve_full_frame" in inspect.signature(original).parameters:
        return

    def initialize(self, *args, preserve_full_frame=False, **kwargs):
        if type(preserve_full_frame) is not bool:
            raise ValueError("preserve_full_frame must be a boolean")
        if preserve_full_frame and kwargs.get("use_albumentations", False):
            raise ValueError("Full-frame compatibility requires use_albumentations=false")
        original(self, *args, **kwargs)
        self.preserve_full_frame = preserve_full_frame
        if preserve_full_frame:
            from torchvision.transforms import v2

            # Retain every part of the input image. The VLM processor still
            # performs its own patch-aligned resizing after this transform.
            operations = [v2.ToImage()]
            if self.image_target_size is not None:
                operations.append(v2.Resize(self.image_target_size, antialias=True))
            self.eval_image_transform = v2.Compose(operations)
            self.train_image_transform = v2.Compose(operations)

    processor_class.__init__ = initialize
