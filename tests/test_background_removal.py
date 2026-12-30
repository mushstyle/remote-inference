"""Tests for background removal pre- and post-processing (no model needed)."""
import unittest

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from remote_inference import background_removal as br


class GeometryTest(unittest.TestCase):
    def test_letterbox_round_trip_restores_size_and_alignment(self):
        for size in [(300, 1200), (1600, 400), (777, 777), (1, 50)]:
            image = Image.new("RGB", size, (0, 0, 0))
            # A white block in the top-left quarter marks alignment.
            image.paste((255, 255, 255), (0, 0, max(1, size[0] // 4), max(1, size[1] // 4)))
            canvas, box = br.letterbox(image)
            self.assertEqual(canvas.size, br.MODEL_INPUT_SIZE)
            self.assertEqual(max(box[2] - box[0], box[3] - box[1]), 1024)
            # Stand in for the model: the mask is the canvas's own brightness.
            mask = br.unletterbox_mask(canvas.convert("L"), box, size)
            self.assertEqual(mask.size, size)
            restored = np.asarray(mask) > 127
            expected = np.asarray(image.convert("L")) > 127
            self.assertGreater((restored == expected).mean(), 0.97, size)

    def test_default_settings_keep_original_preprocessing(self):
        settings = br.load_settings({})
        self.assertEqual(settings, br.BackgroundRemovalSettings(
            refine_foreground=False, resize_mode="squash", mask_resample="default",
            mask_precision="truncate8", autocast=True,
        ))
        image = Image.fromarray(
            np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        )
        original = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor, box = br.preprocess(image, settings.resize_mode)
        self.assertIsNone(box)
        self.assertTrue(torch.equal(tensor, original(image)))
        pred = torch.rand(64, 64, generator=torch.Generator().manual_seed(1))
        resample = br.MASK_RESAMPLE_FILTERS[settings.mask_resample]
        self.assertEqual(
            br.postprocess_mask(pred, (640, 480), box, resample, settings.mask_precision).tobytes(),
            transforms.ToPILImage()(pred).resize((640, 480)).tobytes(),
        )


class ForegroundEstimationTest(unittest.TestCase):
    def test_keeps_opaque_pixels_and_pulls_edges_toward_foreground(self):
        # Red object on a green background; the left half is the object.
        foreground, background = np.array([220, 20, 20]), np.array([20, 220, 20])
        height, width = 120, 200
        alpha = np.zeros((height, width), np.float32)
        alpha[:, :100] = 1.0
        alpha[:, 100:110] = np.linspace(0.9, 0.1, 10)  # soft edge
        rgb = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
        rng = np.random.default_rng(0)
        rgb[:, :100] += rng.integers(-10, 10, (height, 100, 1))  # interior texture
        image = Image.fromarray(np.clip(rgb, 0, 255).round().astype(np.uint8))
        mask = Image.fromarray((alpha * 255).round().astype(np.uint8))

        refined = np.asarray(br.refine_foreground(image, mask, "cpu")).astype(int)
        original = np.asarray(image).astype(int)

        self.assertTrue(np.array_equal(refined[:, :100], original[:, :100]))
        edge = (slice(None), 105)  # alpha 0.5: half green in the original
        self.assertLess(
            np.abs(refined[edge] - foreground).sum(1).mean(),
            np.abs(original[edge] - foreground).sum(1).mean() / 2,
        )


if __name__ == "__main__":
    unittest.main()
