"""Synthetic CPU integration: repository renderer + actual RPN/BoxHead samplers and losses."""
import json
import tempfile
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

import train_u3_a3_small_object as a3
import eval_u3_a3_small_object as target
from detection.modeling.HDR.OURS.OHDR import AHDR
from detection.modeling.rpn import RPN
from detection.modeling.roi_heads.box_heads import BOX_PREDICTORS, BoxHead
from u3_a3_objectives import Localization, small_boxes, features_with_sdp


class TestPredictor(nn.Module):
    def __init__(self, cfg, channels):
        super().__init__()
        self.cls = nn.Linear(channels, 3)
        self.reg = nn.Linear(channels, 12)

    def forward(self, inputs):
        x = inputs.mean((2, 3))
        return self.cls(x), self.reg(x), x


class FrozenDetector(nn.Module):
    """Small frozen feature extractor and predictor, no downloads or pretrained weights."""
    def __init__(self):
        super().__init__()
        self.backbone_0 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16),
                                        nn.ReLU(), nn.MaxPool2d(2))
        self.backbone_1 = nn.Sequential(nn.Conv2d(16, 16, 3, 1, 1), nn.ReLU())
        self.backbone_2 = nn.AvgPool2d(4)
        rpn = NS(BATCH_SIZE_PER_IMAGE=128, ANCHOR_STRIDE=16, ANCHOR_SIZES=(8, 32, 64),
                 ASPECT_RATIOS=(1.,), NUM_CHANNELS=16, NMS_THRESH=.7, MIN_SIZE=1,
                 PRE_NMS_TOP_N_TRAIN=256, POST_NMS_TOP_N_TRAIN=32,
                 PRE_NMS_TOP_N_TEST=256, POST_NMS_TOP_N_TEST=32)
        heads = NS(BATCH_SIZE_PER_IMAGE=32, SCORE_THRESH_TEST=.05, NMS_THRESH_TEST=.5,
                   DETECTIONS_PER_IMG=32)
        roi = NS(BOX_PREDICTOR='tiny', POOL_SPATIAL_SCALE=1. / 16,
                 POOL_RESOLUTION=3, POOL_TYPE='align', NUM_CLASSES=3)
        cfg = NS(MODEL=NS(RPN=rpn, ROI_HEADS=heads, ROI_BOX_HEAD=roi, MASK_ON=False))
        self.rpn_norm = RPN(cfg, 16)
        with patch.dict(BOX_PREDICTORS, tiny=TestPredictor):
            self.box_head_norm = BoxHead(cfg, 16)
        if os.environ.get('A3_FULL_CPU') == '1':
            from torchvision import models
            from detection.modeling.backbone.resnet import resnet
            cfg.MODEL.BACKBONE = NS(NAME='resnet101')
            backbone = resnet(cfg, pretrained=False)
            self.backbone_0, self.backbone_1 = backbone.stem, backbone.layer1
            self.backbone_2 = nn.Sequential(backbone.layer2, backbone.layer3)
            cfg.MODEL.RPN.NUM_CHANNELS = 512
            cfg.MODEL.RPN.POST_NMS_TOP_N_TRAIN = 8
            cfg.MODEL.ROI_BOX_HEAD.BOX_PREDICTOR = 'resnet101_predictor'
            cfg.MODEL.ROI_BOX_HEAD.POOL_RESOLUTION = 7
            self.rpn_norm = RPN(cfg, 1024)
            original = models.resnet.resnet101

            def offline(pretrained, norm_layer):
                return original(pretrained=False, norm_layer=norm_layer)

            with patch.dict(models.resnet.__dict__, resnet101=offline):
                self.box_head_norm = BoxHead(cfg, 1024, positive_fraction=.5)
        self.eval().requires_grad_(False)
        self.proj_norm = NS(_input_normalizer='identity', asan=None, _d4_enabled=False)

    def back_norm_w_snorm(self, x):
        return self.backbone_2(self.backbone_1(self.backbone_0(x)))


class A3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_geometry_and_reference(self):
        boxes = torch.tensor([[0., 0., 10., 10.], [-1., 0., 2., 2.], [4., 5., 4., 7.]])
        meta = [dict(img_shape=(100, 100))]
        self.assertEqual(small_boxes(boxes, meta[0])[1].tolist(), [False, True, False])
        teacher = FrozenDetector()
        images = torch.randn(1, 3, 128, 160, requires_grad=True)
        p6 = images.detach().clone().requires_grad_()
        targets = [dict(boxes=boxes)]
        _, same, n = features_with_sdp(teacher, images, p6, meta, targets)
        self.assertEqual((same.item(), n), (0., 1))
        _, loss, n = features_with_sdp(teacher, images, p6 + .1, meta, targets)
        loss.backward()
        self.assertIsNone(images.grad)
        self.assertGreater(p6.grad.abs().sum().item(), 0.)
        self.assertEqual(p6.grad[..., 100:, :].abs().sum().item(), 0.)
        self.assertFalse(teacher.backbone_1._forward_hooks)
        _, zero, n = features_with_sdp(teacher, images, p6, meta, [dict(boxes=boxes[:0])])
        self.assertEqual((zero.item(), n), (0., 0))
        zero.backward()

    def test_weights(self):
        slo = Localization(2.)
        pred = torch.ones(2, 4, requires_grad=True)
        for beta in (1., 1. / 9):
            loss = slo.regression('roi', pred, pred.detach() * 0,
                                  torch.tensor([True, False]), 8, beta)
            grad, = torch.autograd.grad(loss, pred)
            self.assertTrue(torch.equal(grad[0], grad[1] * 2))
            self.assertAlmostEqual(loss.item(), 1. - .5 * beta, places=6)

    def run_arm(self, arm, empty=False):
        torch.manual_seed(3)
        exp = a3.Experiment()
        exp.arm = arm
        exp.plan = a3.policy(arm)
        exp.stats = {}
        exp.signal_seen = False
        exp.slo = Localization(2.) if arm == 'a3-2' else None
        teacher = FrozenDetector()
        exp.bind(teacher)
        before = a3.a0.checksum(teacher)
        renderer = AHDR(3, 64 if os.environ.get('A3_FULL_CPU') == '1' else 16).eval()
        for name, param in renderer.named_parameters():
            param.requires_grad_(not name.startswith(('scale_interact.', 'input_branch.')))
        params = [p for p in renderer.parameters() if p.requires_grad]
        start = [p.detach().clone() for p in params]
        images = torch.rand(1, 3, 128, 192) * 2 - 1
        meta = [dict(img_shape=(176, 120), scale_factor=2.)]
        gt = torch.tensor([[28., 28., 36., 36.], [64., 32., 128., 96.]])
        labels = torch.tensor([1, 2])
        targets = [dict(boxes=gt[:0] if empty else gt, labels=labels[:0] if empty else labels)]
        anchor = (images + 1.) / 2.
        x = anchor
        # Six synthetic references; the production image statistics and
        # structure guidance are exercised by the full-resolution G0 instead.
        refs = [anchor * scale for scale in (.8, .9, 1., 1.1, 1.2)] + [anchor]
        for i in range(6):
            raw = a3.a0.render_recompute(torch, renderer, (refs[i], x, refs[1 if not i else 3]), params,
                                         lambda *args: None, True)
            x = .6 * raw + .4 * anchor
        p6 = 2 * x - 1
        feats = exp.features(teacher, images, p6, meta, targets)
        teacher.rpn_norm.training = teacher.box_head_norm.training = True
        proposals, losses, _, _ = teacher.rpn_norm(images, feats, meta, targets)
        # Guarantee two positive ROI matches even with random CPU fixture weights.
        if empty:
            proposals = [gt[:0]]
        else:
            proposals = [torch.cat([proposals[0], gt + 1.])]
        losses.update(teacher.box_head_norm(feats, proposals, meta, targets)[1])
        teacher.rpn_norm.training = teacher.box_head_norm.training = False
        exp.augment(losses)
        checks = {k: v.item() for k, v in losses.items()}
        for k, v in losses.items():
            g, = torch.autograd.grad(v, p6, retain_graph=True)
            self.assertTrue(torch.isfinite(g).all())
            if not empty:
                self.assertGreater(g.abs().sum().item(), 0., k)
        opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=0)
        exp.ids = {id(p) for p in params}
        torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1., (n + 1) / 20.))
        exp.verify_optimizer(renderer, opt)
        sum(losses.values()).backward()
        exp.before_update(teacher, params)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
        opt.step()
        with tempfile.TemporaryDirectory() as directory:
            exp.steps = directory
            exp.after_update(1, 'sample', params, losses, 1., opt)
            self.assertGreater(target.read(os.path.join(directory, 'step_001.json'))['update_l2'], 0)
        self.assertEqual(before, a3.a0.checksum(teacher))
        update = sum((x.detach() - y).norm().item() ** 2 for x, y in zip(params, start)) ** .5
        self.assertGreater(update, 0.)
        print(arm, 'empty', empty, 'losses', checks, 'update_l2', update)
        return checks

    def test_progress(self):
        param = nn.Parameter(torch.ones(2))
        run = a3.Experiment()
        run.provenance = a3.policy('a3-0')
        opt = torch.optim.AdamW([param], lr=1e-6, weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1., (n + 1) / 20.))
        for _ in range(50):
            opt.zero_grad()
            param.square().sum().backward()
            opt.step()
            scheduler.step()
        state = dict(provenance=run.provenance, best=.2, step=50, optimizer=opt.state_dict(),
                     scheduler=scheduler.state_dict(), model={'proj_norm.render_net.w': param.detach()},
                     ahdr={'w': param.detach().clone()})
        run.audit_checkpoint(state, opt, [param])
        with self.assertRaises(RuntimeError):
            a3.verify_plan(state, a3.policy('a3-1'))
        state['ahdr']['w'].add_(1.)
        with self.assertRaises(RuntimeError):
            a3.verify_plan(state, run.provenance)
        state['ahdr']['w'] = param.detach().clone()
        state['optimizer']['state'][0]['step'] = 49
        with self.assertRaises(RuntimeError):
            run.audit_checkpoint(state, opt, [param])

    def test_source_selection_and_rates(self):
        with tempfile.TemporaryDirectory() as root:
            for step, score in [(0, .3), (100, .4), (200, .4)]:
                path = os.path.join(root, 'source_ap_{:03d}.json'.format(step))
                with open(path, 'w') as out:
                    json.dump(dict(step=step, mAP=score, provenance={}), out)
            self.assertEqual(target.selection(root, {}), (100, .4))
            with self.assertRaises(RuntimeError):
                target.selection(root, dict(changed=True))
        row = target.rates(dict(gt=10, fn=4, localization_error=3))
        self.assertEqual(row['localization_per_fn'], .75)
        self.assertEqual(row['fn_rate'], .4)
        self.assertIsNone(target.rates(dict(gt=0, fn=0, localization_error=0))['fn_rate'])

    def test_source_lock(self):
        with tempfile.TemporaryDirectory() as root, patch.object(a3, 'ROOT', root), patch.object(
                a3.a0, 'BASE', __file__):
            args = NS(root=os.path.join(root, 'evaluation', 'cpu'), config_file=__file__)
            h = a3.a0.sha_file(__file__)
            for arm in a3.ARMS:
                path = os.path.join(root, arm)
                os.makedirs(os.path.join(path, 'steps'))
                manifest = os.path.join(path, 'source_manifest.json')
                a3.a0.write_json(manifest, dict(train_ids=['sample'], holdout_ids=['val']))
                protocol = dict(git_sha=target.revision(), source=a3.a0.SOURCE,
                                manifest_sha256=a3.a0.sha_file(manifest), max_steps=200,
                                a3=a3.policy(arm), config_sha256=h, base_sha256=h)
                a3.a0.write_json(os.path.join(path, 'protocol.json'), protocol)
                for step in (0, 100, 200):
                    row = dict(step=step, mAP=.7 if step == 100 else .6, provenance=protocol)
                    a3.a0.write_json(os.path.join(path, 'source_ap_{:03d}.json'.format(step)), row)
                for step in range(1, 201):
                    row = dict(arm=arm, source_id='sample', grad_norm=1., step=step,
                               terms=dict(sdp=.01), audit=dict(rpn_positive=2, rpn_small=1,
                                                               roi_positive=2, roi_small=1),
                               update_l2=.01)
                    a3.a0.write_json(os.path.join(path, 'steps', 'step_{:03d}.json'.format(step)), row)
                for name, step in [('latest', 200), ('source_best', 100)]:
                    state = dict(provenance=protocol, step=step, best=.7, scheduler=dict(last_epoch=step),
                                 ahdr={'w': torch.zeros(2)}, model={'proj_norm.render_net.w': torch.zeros(2)})
                    torch.save(state, os.path.join(path, 'a0_' + name + '.pth'))
            target.lock(args)
            frozen = target.read(os.path.join(args.root, 'locked.json'))
            self.assertEqual([frozen[arm]['step'] for arm in a3.ARMS], [100, 100, 100])
            row['source_id'] = 'val'
            a3.a0.write_json(os.path.join(path, 'steps', 'step_200.json'), row)
            with self.assertRaises(RuntimeError):
                target.lock(args)

    def test_step(self):
        base, sdp, slo = [self.run_arm(arm) for arm in a3.ARMS]
        self.assertTrue('sdp' in sdp and 'sdp' not in slo)
        self.assertEqual(set(base), set(a3.a0.KEYS))
        for k in base:
            self.assertEqual(base[k], sdp[k])
            if 'cls' in k:
                self.assertEqual(base[k], slo[k])
            else:
                self.assertNotEqual(base[k], slo[k])
        empty = self.run_arm('a3-2', True)
        self.assertEqual(empty['rpn_reg_loss'] + empty['rcnn_reg_loss'], 0.)


if __name__ == '__main__':
    unittest.main()
