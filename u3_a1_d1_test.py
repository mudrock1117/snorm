"""CPU-only U3-A1-D1 checks using the real D0 gate and M3 helper."""
import ast
import copy
import os
import random
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import diagnose_u3_a1_frequency as d0
import diagnose_u3_a1_late_frequency as entry
import u3_a1_frequency_diagnostics as freq
import u3_a1_d1_probe as late
from u3_a1_d1_sampling import capture, changes
from u3_a1_frequency_test import ohdr


class Head(torch.nn.Module):
    def __init__(self):
        super(Head, self).__init__()
        self.box_coder = SimpleNamespace(encode=lambda gt, boxes: gt - boxes)
        self.matcher = lambda scores: scores.max(0)[1]
        self.sampler = self.fg_bg_sampler = self.sample

    def sample(self, labels):
        pos = labels[0] > 0
        neg = labels[0] == 0
        return [pos], [neg]

    def select_training_samples(self, boxes, targets, metas):
        match = self.matcher(boxes[0][:, 0].view(1, -1))
        labels = (boxes[0][:, 0] > .5).long()
        self.fg_bg_sampler([labels])
        return boxes, [labels], [boxes[0] * 2], []


class Detector(object):
    def __init__(self):
        self.rpn_norm = Head()
        self.box_head_norm = Head()

    def run(self, value, reference=None):
        rpn = self.rpn_norm
        anchors = torch.tensor([[0., 0., 2., 2.], [2., 2., 4., 4.]])
        with capture(self, reference) as state:
            indices = rpn.matcher(torch.eye(2))
            targets = rpn.box_coder.encode(anchors[indices], anchors)
            pos, neg = rpn.sampler([torch.tensor([0., 1.])])
            proposals = [anchors + value.detach()]
            result = self.box_head_norm.select_training_samples(proposals, [{}], [{}])
            # Current prediction and fresh differentiable features drive both losses.
            rpn_value = (value + targets.sum()) * (pos[0] | neg[0]).sum()
            roi_value = value * (result[0][0].sum() + result[1][0].sum() + result[2][0].sum())
        return rpn_value + roi_value, state


def test_sampling():
    detector = Detector()
    zero = torch.tensor(0.)
    reference, record = detector.run(zero)
    assert detector.run(zero, record)[0].item() == reference.item()
    value = torch.tensor(1., requires_grad=True)
    expected, replay = detector.run(value, record)
    actual, native = detector.run(value)
    assert torch.autograd.grad(expected, value)[0].item() != 0
    assert expected.item() != actual.item()
    assert changes(record, native)['roi']['same_slot_label_changes'] > 0
    for key in ('rpn_match', 'rpn_targets', 'roi_match', 'roi_labels'):
        assert torch.equal(record[key], replay[key])
    for key in ('roi_samples', 'rpn_samples', 'roi_inputs'):
        for a, b in zip(record[key], replay[key]):
            if a:
                assert torch.equal(a[0], b[0])
    assert not torch.equal(record['proposals'], replay['proposals'])
    assert 'select_training_samples' not in detector.box_head_norm.__dict__
    original = detector.rpn_norm.sampler
    try:
        with capture(detector):
            raise ArithmeticError('scope restoration')
    except ArithmeticError:
        assert detector.rpn_norm.sampler == original


def test_repository_sampling():
    # Execute actual Python matching, encoding and sampling bodies with toy
    # overlaps, without importing torchvision compiled detection operators.
    scope = dict(torch=torch, os=os, F=torch.nn.functional, cat=torch.cat,
                 smooth_l1_loss=lambda a, b, **kw: (a - b).abs().sum(),
                 box_ops=SimpleNamespace(box_iou=lambda a, b: (b[:, 0] < 1).float()[None]))
    with open('detection/modeling/utils.py', encoding='utf-8') as stream:
        exec(compile(stream.read(), 'utils.py', 'exec'), scope)

    def method(path, key):
        with open('detection/modeling/' + path, encoding='utf-8') as stream:
            tree = ast.parse(stream.read())
        tree.body = [node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef) and node.name == key]
        assert len(tree.body) == 1
        exec(compile(tree, path, 'exec'), scope)
        return scope[key]

    teacher = Detector()
    rpn, roi = teacher.rpn_norm, teacher.box_head_norm
    rpn.matcher = scope['Matcher'](.7, .3, True)
    roi.matcher = scope['Matcher'](.5, .5)
    rpn.sampler = scope['BalancedPositiveNegativeSampler'](4, .5)
    roi.fg_bg_sampler = scope['BalancedPositiveNegativeSampler'](4, .5)
    rpn.box_coder = scope['BoxCoder']((1., 1., 1., 1.))
    roi.box_coder = scope['BoxCoder']((10., 10., 5., 5.))
    losses = method('rpn.py', 'losses')
    select = method('roi_heads/box_heads.py', 'select_training_samples')
    roi.select_training_samples = select.__get__(roi)
    boxes = torch.tensor([[i, i, i + 4, i + 4] for i in range(6)], dtype=torch.float32)
    target = [dict(boxes=boxes[:1], labels=torch.tensor([2]))]
    meta = [dict(img_shape=(32, 32))]

    def compute(x, cache=None):
        with capture(teacher, cache) as record:
            rpn_terms = losses(rpn, [boxes], x.expand(1, 1, 1, 6),
                               x.expand(1, 4, 1, 6), meta, target)
            selected = roi.select_training_samples([boxes + x.detach()], target, meta)
        return sum(rpn_terms), selected, record

    try:
        base, original, state = compute(torch.tensor(0.))
        x = torch.tensor(0., requires_grad=True)
        perturbed, fixed, _ = compute(x, state)
        assert torch.equal(base, perturbed) and torch.autograd.grad(perturbed, x)[0] is not None
        _, changed, _ = compute(torch.tensor(2.), state)
        for old, zero, shifted in zip(original[:3], fixed[:3], changed[:3]):
            assert torch.equal(old[0], zero[0]) and torch.equal(old[0], shifted[0])
    finally:
        del roi.select_training_samples


def test_pathways():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cls, blur = ohdr()
    net = cls(base_ch=16).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    initial = entry.a0.checksum(net)
    image = torch.rand(1, 3, 32, 32)
    norm = SimpleNamespace(render_net=net)

    def render(x, targets, stride, moe_mode):
        current = x
        for i in range(6):
            current = norm._legacy_render_tensor(x, current, x) * .6 + x * .4
        return current, {}

    teacher = SimpleNamespace(proj_norm=norm, prev_norm=lambda x: x, dist_prog=render)
    regions = freq.Regions([[0, 0, 2, 2], [0, 0, 4, 4]], (28, 24), (32, 32))
    masks = late.matched_masks(regions, image)
    assert masks['full'].sum().item() == 28 * 24
    assert masks['objects'].sum().item() == 16
    assert not masks['background'][24:].any() and not masks['objects'][:, 28:].any()
    assert not (masks['objects'] & masks['background']).any()
    assert not freq.Regions([], (28, 24), (32, 32)).masks(image)['inside'].any()
    areas = [n * level ** 2 for _, control, n, level in late.spatial_plan(masks)
             if control == 'area']
    assert max(areas) - min(areas) < 1e-10
    real_device = torch.device
    replicas = [net, copy.deepcopy(net), copy.deepcopy(net)]
    with patch.object(torch, 'device', lambda *args: real_device('cpu')):
        with torch.no_grad():
            baseline, raw = freq.render(teacher, replicas, image, None, blur)
            for mode in late.MODES:
                for level in (0., .25):
                    gates = late.gates_for(mode, image.new_tensor(level), image.new_zeros(()))
                    result, renders = freq.render(teacher, replicas, image, None, blur, gates)
                    for step, (a, b) in enumerate(zip(raw, renders), 1):
                        if not level or step < min(late.MODES[mode]):
                            assert torch.equal(a, b)
                        elif step == min(late.MODES[mode]):
                            assert not torch.equal(a, b)
                    if not level:
                        assert torch.equal(result, baseline)
            _, energy = late.spatial_render(teacher, replicas, image, None, blur, 'S56',
                                             masks['small'], .25, masks['full'])
            assert len(energy) == 2 and energy[0]['region_rms'] > 0

        def losses(*args):
            p6 = args[4]
            values = dict((name, p6.pow(2).mean() * (i + 1))
                          for i, name in enumerate(entry.a0.KEYS))
            values['total'] = sum(values.values())
            return values, {}

        zero = late.losses_to_numbers(losses(None, None, None, None, baseline)[0])
        with patch.object(torch.nn.parallel, 'replicate', return_value=replicas), \
                patch.object(late, 'detector_pass', losses), patch.object(late, 'restore'):
            metrics, _ = late.local_probe(teacher, image, None, None, regions,
                                          blur, [''], baseline, zero, {})
            with patch.object(freq, 'rng_state', return_value=None), \
                    patch.object(late, 'changes', return_value=dict(
                        exact_proposals=True, rpn=dict(match_changed=0,
                            positive_index_symmetric_difference=0,
                            negative_index_symmetric_difference=0),
                        roi=dict(match_changed=0, positive_index_symmetric_difference=0,
                                 negative_index_symmetric_difference=0))):
                trial = late.probe(teacher, image, None, None, regions, blur,
                                   late.schedule(), [''], True)['metrics']
                assert len(trial['step']) == len(trial['fixed']) == 31
                assert len(trial['fd']) == 90 and len(trial['spatial']) == 8
                assert entry.summarize(trial['step'])['CLEAR/0.0']['total']['mean'] == 0
                assert len(trial['proposal']) == 31
        assert metrics['total']['S5_regions']['valid']['rms'] > 0
        assert metrics['total']['S6_regions']['valid']['rms'] > 0
    assert initial == entry.a0.checksum(net) and all(p.grad is None for p in net.parameters())
    assert '_legacy_render_tensor' not in vars(norm)
    assert '_multiband_fusion' not in vars(net.cross_attn[0])


def test_staging():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        ids = [str(i) for i in range(96)]
        chosen = freq.sample_ids(dict(train_ids=ids, holdout_ids=[]))

        def write(file_name, **record):
            (folder / file_name).write_text(json.dumps(record), encoding='utf-8')

        write('sample_manifest.json', selected=chosen, gradient_ids=chosen[:8])
        write('source_manifest.json', train_ids=ids)
        write('d0_pass.json', images=32, gradient_images=8, finite_images=8,
              frozen=True, zero_parity=True, final_checksum='same')
        metadata = dict(settings={}, source=entry.a0.SOURCE, training={}, seed=0,
                        checkpoint_sha256='abc', test_transforms='eval', git_sha='test',
                        initial_checksum='same')
        write('provenance.json', **metadata)
        args = SimpleNamespace(stage='pilot', d0_dir=temp, pilot_dir=None,
                               reason=None, candidate=None, full_dir=None)
        with patch.object(entry.a0, 'OUTPUT', temp):
            subset, configs = entry.protocol(args, metadata, chosen)
            assert subset == chosen[:8] and configs == late.schedule()
            write('fixed_sampling_metrics.json', rows=[
                dict(mode='S6', level=.1, id=key) for key in subset])
            write('d1_pass.json', stage='pilot', ids=subset, git_sha='test',
                  checksum='same', d0_manifest_sha256=metadata['d0_manifest_sha256'],
                  fixed_sha256=entry.a0.sha_file(str(folder / 'fixed_sampling_metrics.json')))
            args.stage = 'full'
            args.pilot_dir = temp
            args.reason = 'Synthetic source evidence for test only'
            args.candidate = ['S6:0.1']
            assert entry.protocol(args, metadata, chosen) == (chosen, [('S6', .1)])
            args.candidate = ['S5:-0.5']
            try:
                entry.protocol(args, metadata, chosen)
            except RuntimeError as exc:
                assert 'Missing paired' in str(exc)
            else:
                raise AssertionError('Unsupported candidate accepted')


def test_protocol():
    ids = list(map(str, range(100)))
    selected = freq.sample_ids(dict(train_ids=ids, holdout_ids=[]))
    manifest = dict(selected=selected, gradient_ids=selected[:8])
    for stage, count in entry.COUNTS.items():
        subset = entry.select_ids(manifest, ids, stage)
        assert len(set(subset)) == count and subset[:8] == selected[:min(count, 8)]
    assert len(late.schedule()) == 30
    for h in late.WIDTHS:
        fn = lambda x: 3 * x + 2
        test = late.central(fn(h), fn(-h), h, 3.)
        assert test['absolute_error'] < 1e-12 and test['direction_agreement']
        assert late.central(0., 0., h, 1e-12)['relative_error'] is None
    with patch.object(torch.cuda, 'get_rng_state_all', return_value=[]), \
            patch.object(torch.cuda, 'set_rng_state_all'):
        before = freq.rng_state()
        draw = lambda: (random.random(), np.random.rand(), torch.rand(1).item())
        expected = draw()
        freq.restore(before)
        assert draw() == expected
    from u3_a1_frequency_test import test_acceptance
    test_acceptance()


if __name__ == '__main__':
    test_protocol()
    test_staging()
    test_sampling()
    test_repository_sampling()
    test_pathways()
    print('D1 CPU PASS')
