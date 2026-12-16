"""Frozen BatchNorm running statistics must not move during a head-only step."""

import unittest

import torch
import torch.nn as nn

from secondsight.model import build_model, freeze_backbone, lock_frozen_batchnorm


def _first_bn(model):
    return next(module for module in model.features.modules() if isinstance(module, nn.BatchNorm2d))


class BatchNormLockTests(unittest.TestCase):
    def test_train_mode_updates_a_frozen_batchnorm(self):
        torch.manual_seed(0)
        model = build_model(pretrained=False)
        freeze_backbone(model)
        model.train()
        batchnorm = _first_bn(model)
        before = batchnorm.running_mean.detach().clone()
        model(torch.randn(4, 3, 224, 224))
        self.assertFalse(torch.allclose(before, batchnorm.running_mean))

    def test_lock_keeps_frozen_batchnorm_statistics(self):
        torch.manual_seed(0)
        model = build_model(pretrained=False)
        freeze_backbone(model)
        locked = lock_frozen_batchnorm(model)
        self.assertGreater(locked, 0)
        model.train()
        lock_frozen_batchnorm(model)
        batchnorm = _first_bn(model)
        before = batchnorm.running_mean.detach().clone()
        model(torch.randn(4, 3, 224, 224))
        self.assertTrue(torch.allclose(before, batchnorm.running_mean))


if __name__ == "__main__":
    unittest.main()
