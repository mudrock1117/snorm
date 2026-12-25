import os
import tempfile
import unittest

import torch
from torch import nn

import train_u3_a2_v1_d4 as d4


class D4Test(unittest.TestCase):
    def test_training_and_resume(self):
        torch.manual_seed(0)
        model = nn.Module()
        model.teacher = nn.Module()
        teacher = model.teacher
        teacher.proj_norm = nn.Module()
        teacher.backbone = nn.Conv2d(3, 3, 1)
        teacher.proj_norm.render_net = nn.Conv2d(3, 3, 1)
        adapter = nn.Sequential(nn.Conv2d(3, 8, 1), nn.ReLU(), nn.Conv2d(8, 3, 1))
        teacher.proj_norm.d4_adapter = adapter
        nn.init.zeros_(adapter[-1].weight)
        nn.init.zeros_(adapter[-1].bias)
        model.eval().requires_grad_(False)
        adapter.requires_grad_(True)
        opt = torch.optim.Adam(adapter.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        base = teacher.proj_norm.render_net(torch.ones(1, 3, 4, 4))
        forward = lambda: base + .05 * adapter(base).tanh()
        self.assertTrue(torch.equal(forward(), base))
        self.assertEqual(len(d4.audit(model, opt, 1e-4)), 4)
        invalid = torch.optim.Adam(list(adapter.parameters()) + [teacher.backbone.weight], lr=1e-4)
        with self.assertRaises(RuntimeError):
            d4.audit(model, invalid, 1e-4)
        frozen = d4.a0.checksum(teacher, d4.PREFIX)

        def step():
            loss = (teacher.backbone(forward()) - torch.rand_like(base)).pow(2).mean()
            d4.update(model, opt, loss, 1e-4)
            scheduler.step()

        step()
        self.assertFalse(torch.equal(forward(), base))
        protocol = {'config_sha256': 'test'}
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, 'latest.pth')
            d4.save(path, model, opt, scheduler, protocol, 0, 1, 1, [{}])
            step()
            expected = d4.a0.checksum(teacher)
            with self.assertRaises(RuntimeError):
                d4.resume(path, model, opt, scheduler, {}, 4, frozen, 1e-4)
            self.assertEqual(d4.resume(path, model, opt, scheduler, protocol, 4, frozen, 1e-4)[:3],
                             (0, 1, 1))
            step()
            self.assertEqual(d4.a0.checksum(teacher), expected)
        self.assertEqual(d4.a0.checksum(teacher, d4.PREFIX), frozen)


if __name__ == '__main__':
    unittest.main()
