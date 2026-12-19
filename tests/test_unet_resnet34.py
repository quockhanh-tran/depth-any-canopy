import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from torch.nn.functional import interpolate
from torchvision.models import resnet34

from halo import prediction_core

ROOT = Path(__file__).resolve().parents[1]
# Exercise the network independently of Lightning and the transformer dependencies.
with patch.object(sys, "path", [str(ROOT / "model"), *sys.path]):
    from unet_resnet34 import UNetResNet34


class UNetTests(unittest.TestCase):
    def test_experiment_settings(self):
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            baseline = compose(config_name="default")
            experiment = compose(config_name="default", overrides=["model=unet_resnet34"])
        self.assertEqual(experiment.model.encoder, "unet_resnet34")
        self.assertFalse(experiment.model.use_huggingface)
        for key in ("encoder", "pretrained_from", "use_huggingface"):
            baseline.model[key] = experiment.model[key]
        self.assertEqual(baseline, experiment)

    def test_shape_and_gradients(self):
        net = UNetResNet34(pretrained=False).eval()
        with torch.no_grad():
            prediction = net(torch.randn(1, 12, 518, 518))
            self.assertEqual(prediction.shape, (1, 518, 518))
            def resize(x, size, interpolation):
                return interpolate(x[:, None], size, mode=interpolation, align_corners=False)[:, 0]
            core = prediction_core(prediction, (320, 320), (256, 256), resize)
            self.assertEqual(core.shape, (1, 256, 256))
        net.train()
        net(torch.randn(2, 12, 66, 66)).square().mean().backward()
        self.assertTrue(net.stem[0].weight.grad.abs().sum() > 0)

    def test_rgb_adaptation_without_download(self):
        encoder = resnet34(weights=None)
        with patch("unet_resnet34.resnet34", return_value=encoder):
            net = UNetResNet34(pretrained=True)
        rgb = torch.randn(1, 3, 32, 32)
        torch.testing.assert_close(net.stem[0](rgb.repeat(1, 4, 1, 1)), encoder.conv1(rgb))
