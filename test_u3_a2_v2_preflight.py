import unittest

import torch
from torch import nn

import train_u3_a0_detection_finetune as a0
from u3_a2_v2_preflight import backward, validate_gpu, validate_resize


class PreflightTest(unittest.TestCase):
    def test_gpu_and_resize_constraints(self):
        for gpu in ('1', '2', '3'):
            validate_gpu(gpu, 'PCI_BUS_ID')
        for gpu in (None, '0', '1,2,3'):
            with self.assertRaises(RuntimeError):
                validate_gpu(gpu, 'PCI_BUS_ID')
        with self.assertRaises(RuntimeError):
            validate_gpu('1', None)
        validate_resize([{'name': 'resize', 'min_size': [800]}])
        with self.assertRaises(RuntimeError):
            validate_resize([{'name': 'resize', 'min_size': 640}])

    def test_backward_accepts_four_connected_losses(self):
        model = nn.Linear(1, 1)
        model.bias.requires_grad_(False)
        p6 = model(torch.ones(1, 1))
        losses = {key: p6.sum() * (i + 1) for i, key in enumerate(a0.KEYS)}
        losses['total'] = sum(losses.values())
        self.assertEqual(set(backward(losses, p6, [model.weight], model)), set(losses))
        self.assertEqual(model.weight.grad.item(), 10)
        self.assertIsNone(model.bias.grad)

    def test_backward_rejects_disconnected_loss_and_zero_gate_gradient(self):
        model = nn.Linear(1, 1)
        p6 = model(torch.ones(1, 1))
        for disconnected in (True, False):
            losses = {key: p6.sum() * 0 for key in a0.KEYS}
            if disconnected:
                losses[a0.KEYS[0]] = torch.tensor(1., requires_grad=True)
            losses['total'] = sum(losses.values())
            with self.assertRaisesRegex(RuntimeError, 'Invalid P6' if disconnected else 'Invalid frequency'):
                backward(losses, p6, [model.weight], model)
