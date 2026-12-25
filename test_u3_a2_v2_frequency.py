import unittest

import torch
from torch import nn
from torch.nn import functional as F

from train_u3_a2_v2_frequency import MODES, FrequencyGate, blend, late_render


def blur(x, kernel):
    p = kernel // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode='reflect'), kernel, stride=1)


class Fusion(nn.Module):
    mb_kernel = 5

    def _multiband_fusion(self, a, b, w0, w1):
        low_a, low_b = blur(a, 5), blur(b, 5)
        return (w0 * low_a + w1 * low_b) + (w0 * (a - low_a) + w1 * (b - low_b))

    def forward(self, a, b):
        w0 = torch.full_like(a[:, :1], .4)
        return self._multiband_fusion(a, b, w0, 1 - w0)


class Norm(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.render_net = nn.Module()
        self.render_net.cross_attn = nn.ModuleList([Fusion()])
        self.frequency_gate = FrequencyGate(mode)

    def _legacy_render_tensor(self, first, current, second):
        return self.render_net.cross_attn[0](first + second * .1, current)


class FrequencyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.a = torch.rand(1, 4, 7, 9)
        self.b = torch.rand_like(self.a)

    def test_modes_and_weight_bounds(self):
        w = torch.full_like(self.a[:, :1], .4)
        legacy = self.a * w + self.b * (1 - w)
        for mode, elements in zip(MODES, (1, 1, 2, 6)):
            param = FrequencyGate(mode).coefficients
            self.assertEqual(param.numel(), elements)
            self.assertTrue(torch.equal(
                legacy, blend(legacy, self.a, self.b, w, 1-w, param, mode, blur, 5)))
            constant = self.a.new_ones(self.a.shape)
            with torch.no_grad():
                param.fill_(2)
            delta = blend(torch.zeros_like(constant), constant, 0 * constant,
                          w, 1-w, param, mode, blur, 5)
            self.assertEqual(bool(delta.ne(0).any()), mode != 'high')
            self.assertTrue((delta <= .25 * w).all())
            self.assertTrue(torch.allclose((w + delta) + (1 - w - delta), torch.ones_like(w)))

    def test_late_steps_and_recompute(self):
        norm = Norm('spatial')

        def run():
            current = self.b
            values = []
            for _ in range(6):
                current = norm._legacy_render_tensor(self.a, current, self.b)
                values.append(current)
            return values

        before = run()
        zero = late_render(norm, run, blur)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, zero)))
        param = norm.frequency_gate.coefficients
        grad = torch.autograd.grad(zero[-1].square().mean(), param)[0]
        self.assertTrue(torch.isfinite(grad).all() and grad.ne(0).any())
        with torch.no_grad():
            param.add_(.2)
            direct = late_render(norm, run, blur)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before[:4], direct[:4])))
            self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before[4:], direct[4:])))
        result = late_render(norm, run, blur)
        self.assertTrue(torch.equal(direct[-1], result[-1]))
        self.assertNotIn('_legacy_render_tensor', norm.__dict__)
        self.assertNotIn('_multiband_fusion', norm.render_net.cross_attn[0].__dict__)


if __name__ == '__main__':
    unittest.main()
