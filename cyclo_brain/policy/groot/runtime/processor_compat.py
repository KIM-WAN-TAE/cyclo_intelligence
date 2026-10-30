"""Honor full-frame checkpoint preprocessing on older installed GR00T processors."""

import inspect
import json
from pathlib import Path


def install_full_frame_processor_compat(model_path: str) -> None:
    path = Path(model_path) / "processor_config.json"
    if not path.is_file():
        return
    settings = json.loads(path.read_text(encoding="utf-8")).get("processor_kwargs", {})
    preserve = settings.get("preserve_full_frame", False)
    if type(preserve) is not bool:
        raise ValueError("preserve_full_frame must be a boolean")
    if not preserve:
        return

    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    cls = Gr00tN1d7Processor
    if (getattr(cls, "_cyclo_full_frame_compat", False)
            or "preserve_full_frame" in inspect.signature(cls.__init__).parameters):
        return
    if settings.get("use_albumentations", False):
        raise ValueError("Full-frame compatibility requires use_albumentations=false")
    if (settings.get("letter_box_transform", False)
            or settings.get("image_crop_size") != settings.get("image_target_size")):
        raise ValueError("preserve_full_frame conflicts with crop/letterbox settings")

    import torchvision.transforms.v2 as transforms

    original_init = cls.__init__

    def compatible_init(self, *args, preserve_full_frame=False, **kwargs):
        if type(preserve_full_frame) is not bool:
            raise ValueError("preserve_full_frame must be a boolean")
        if preserve_full_frame and (
                kwargs.get("use_albumentations", False)
                or kwargs.get("letter_box_transform", False)
                or kwargs.get("image_crop_size") != kwargs.get("image_target_size")):
            raise ValueError("preserve_full_frame conflicts with image transformations")
        original_init(self, *args, **kwargs)
        self.preserve_full_frame = preserve_full_frame
        if preserve_full_frame:
            # ToImage preserves pixels/resolution and converts PIL/NumPy input
            # into CHW tensors. The old unconditional letterboxing is omitted.
            self.train_image_transform = transforms.Compose([transforms.ToImage()])
            self.eval_image_transform = transforms.Compose([transforms.ToImage()])

    cls.__init__ = compatible_init
    cls._cyclo_full_frame_compat = True
