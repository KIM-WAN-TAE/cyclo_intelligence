import unittest
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from runtime.full_frame_processor import install_full_frame_support


class FullFrameProcessorTests(unittest.TestCase):
    def test_preserves_borders_for_pil_and_batched_tensor_without_changing_legacy(self):
        class Processor:
            def __init__(self, image_target_size=(12, 16), use_albumentations=False):
                self.image_target_size = image_target_size
                self.eval_image_transform = v2.Compose([v2.ToImage(), v2.CenterCrop((4, 4))])

        install_full_frame_support(Processor)
        wrapped = Processor.__init__
        install_full_frame_support(Processor)
        self.assertIs(Processor.__init__, wrapped)
        pixels = np.zeros((12, 16, 3), dtype=np.uint8)
        pixels[0, 0] = (255, 10, 20)
        pixels[-1, -1] = (20, 10, 255)
        processor = Processor(preserve_full_frame=True)
        result = processor.eval_image_transform(Image.fromarray(pixels))
        np.testing.assert_array_equal(result.permute(1, 2, 0).numpy(), pixels)
        batched = torch.from_numpy(pixels).permute(2, 0, 1)[None, None]
        torch.testing.assert_close(processor.eval_image_transform(batched), batched)
        self.assertEqual(tuple(Processor().eval_image_transform(Image.fromarray(pixels)).shape), (3, 4, 4))
        with self.assertRaises(ValueError):
            Processor(preserve_full_frame="true")
        with self.assertRaises(ValueError):
            Processor(preserve_full_frame=True, use_albumentations=True)


if __name__ == "__main__":
    unittest.main()
