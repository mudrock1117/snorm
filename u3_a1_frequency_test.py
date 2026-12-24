"""Small CPU or explicitly requested CUDA equivalence checks. No BDD access."""
import argparse
import ast
import os

import torch
from u3_a1_frequency_diagnostics import (
    Regions, Recorder, gated_call, high, nested, perturb, require, sample_ids, source_only,
)
import train_u3_a0_detection_finetune as a0


def ohdr():
    # Load only the real pure renderer definitions, avoiding the detector package
    # and its compiled CUDA/C++ operators for the CPU helper.
    path = 'detection/modeling/HDR/OURS/OHDR.py'
    with open(path, encoding='utf-8') as stream:
        tree = ast.parse(stream.read(), filename=path)
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, os=os)
    exec(compile(tree, path, 'exec'), scope)
    return scope['AHDR'], scope['box_blur']


def same(left, right, name):
    error = (left - right).abs()
    print(name, 'max', error.max().item(), 'mean', error.mean().item())
    require(torch.allclose(left, right, atol=1e-6, rtol=1e-5), name)


def test_acceptance():
    from diagnose_u3_a1_frequency import gate_gradients, gradient_summary, spatial_status

    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    unused = torch.ones_like(x, requires_grad=True)
    regions = Regions([], (2, 2), (2, 2))
    rows = []
    for factor in (0., 1., 1e-10):
        grad, = gate_gradients((x * factor).sum(), x, (), (), False)
        steps = dict((str(i), dict(spatial=regions.stats(grad[0, 0])))
                     for i in range(1, 7))
        result = spatial_status(steps)
        require(result['connected'] and result['status'] == (
            'connected_zero' if factor == 0 else 'connected_nonzero'),
            'Incorrect connected gradient status')
        rows.append(dict(metrics=dict((name, result) for name in a0.KEYS + ('total',))))
    for count in (1, 8):
        report = gradient_summary(rows[:1] * count)
        require(all(item['zero_images'] == count and item['nonzero_images'] == 0
                    and item['gradient_rms']['mean'] == 0.0 for item in report.values()),
                'Connected zeros must be accepted')
    require(gradient_summary(rows)['total']['nonzero_images'] == 2, 'Lost tiny gradient')
    for term, leaf, reason in ((x.sum(), unused, 'not have been used'),
                               ((x * float('nan')).sum(), x, 'Non-finite'),
                               ((x * float('inf')).sum(), x, 'Non-finite')):
        try:
            gate_gradients(term, leaf, (), (), False)
        except RuntimeError as error:
            require(reason in str(error) or (leaf is unused and 'used in the graph' in str(error)),
                    'Unexpected failure: ' + str(error))
        else:
            raise AssertionError('Invalid gradient accepted')
    print('Gradient acceptance PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    if args.cuda:
        a0.configure_numeric_backend(torch, True)
        require(torch.cuda.device_count() == 3, 'Three GPUs required')
    if not args.cuda:
        test_acceptance()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    device = torch.device('cuda:0' if args.cuda else 'cpu')
    cls, blur = ohdr()
    model = cls(base_ch=64 if args.cuda else 16).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    before = a0.checksum(model)
    x = torch.rand(1, 3, 32, 32, device=device)
    y = torch.rand_like(x)
    z = torch.rand_like(x)
    w = x[:, :1].mul(.5)
    other = 1 - w
    legacy = model.cross_attn[0]._multiband_fusion(x, y, w, other)
    same(legacy, x * w + y * other, 'shared bands')
    gate = x.new_zeros((), requires_grad=True)
    field = torch.zeros_like(w, requires_grad=True)

    def mix(a):
        return perturb(legacy, x, y, w, other, a, blur)

    same(mix(gate), legacy, 'zero mix')
    require(not torch.equal(mix(gate + .5), legacy), 'No response')
    for level in (-.5, -.25, 0., .25, .5):
        delta = .25 * torch.min(w, other) * level
        require((w + delta).min().item() >= 0 and (other - delta).min().item() >= 0,
                'Negative probability')
        same((w + delta) + (other - delta), w + other, 'weight sum')
    direction = high(x, blur) - high(y, blur)
    objective = lambda a: (mix(a) * direction).mean()
    scalar, spatial = torch.autograd.grad(objective(gate + field), (gate, field))
    same(scalar, spatial.sum(), 'spatial reduction')
    diff = (objective(gate + .01) - objective(gate - .01)) / .02
    require(scalar.item() * diff.item() > 0, 'Finite difference direction')
    require(not high(torch.ones_like(x), blur).abs().max().item() > 1e-6,
            'Constant signal unexpectedly changed')
    regions = Regions([[0, 0, 1, 1], [0, 0, 2, 2], [9, 9, 40, 40]],
                      (20, 24), (32, 32))
    mask = regions.masks(x[:, :, ::2, ::2])
    require(mask['valid'].sum().item() == 120 and mask['inside'][0, 0]
            and not mask['inside'][12:, :].any(), 'Invalid mapping or padding')
    empty = Regions([], (20, 24), (32, 32))
    require(empty.stats(x[0, 0])['inside'] is None, 'Empty GT')
    split = dict(train_ids=list(range(40)), holdout_ids=[41])
    require(sample_ids(split) == sample_ids(split) and len(sample_ids(split)) == 32,
            'Unstable sample selection')
    try:
        source_only('forbidden')
    except RuntimeError:
        pass
    else:
        raise AssertionError('Invalid dataset accepted')
    recorder = Recorder(empty, blur)
    with torch.no_grad():
        original = model(x, y, z)
        with recorder.observe(model, 1):
            same(original, model(x, y, z), 'stats parity')
        require('step1/scale1/complement' in recorder.metrics, 'Missing scale 1')
        same(original, model(x, y, z), 'after cleanup')
    count = len(recorder.metrics)

    def run(recompute, backward=False):
        local = y.clone().requires_grad_()
        spatial_gate = torch.zeros_like(w, requires_grad=True)
        scalar_gate = x.new_zeros((), requires_grad=True)
        reps = (torch.nn.parallel.replicate(model, [0, 1, 2], detach=False)
                if args.cuda and recompute else [model])
        current = local
        for i in range(6):
            index = i // 2 if len(reps) == 3 else 0
            dest = torch.device('cuda', index) if args.cuda else device
            inputs = (x.to(dest), current.to(dest), z.to(dest))
            a = (spatial_gate + scalar_gate).to(dest)
            if recompute:
                out = nested(reps[index], inputs, a, blur, 'test')
            else:
                out = gated_call(reps[index], inputs, a, blur)
            current = out.to(device) * .6 + local * .4
        loss = current.pow(2).mean()
        leaves = (local, spatial_gate, scalar_gate)
        if backward:
            loss.backward()
            gradients = tuple(value.grad for value in leaves)
        else:
            gradients = torch.autograd.grad(loss, leaves)
        for value in gradients:
            require(value is not None and torch.isfinite(value).all().item()
                    and value.abs().max().item() > 0, 'Disconnected or zero gradient')
        return (current.detach(),) + gradients

    # Check repeated VJPs on one frozen nested graph, as on the detector side.
    v = y.clone().requires_grad_()
    a = x.new_zeros((), requires_grad=True)
    zero_out = nested(model, (x, v, z), a, blur, 'frozen')
    same(original, zero_out, 'whole renderer zero parity')
    for i in range(5):
        gi, ga = torch.autograd.grad(zero_out.mean(), (v, a), retain_graph=i < 4)
        require(torch.isfinite(gi).all().item() and torch.isfinite(ga).item()
                and gi.norm().item() > 0, 'Lost frozen attention input gradient')
    ref = run(False)
    for backward in (False, True):
        for label, left, right in zip(('output', 'input', 'spatial', 'scalar'),
                                      ref, run(True, backward)):
            same(left, right, label)
    try:
        with torch.no_grad(), recorder.observe(model, 2):
            raise ValueError('cleanup')
    except ValueError:
        pass
    require(count == len(recorder.metrics)
            and all(not m._forward_hooks and not m._forward_pre_hooks
                    for m in model.modules())
            and all('_multiband_fusion' not in m.__dict__ for m in model.cross_attn),
            'Statistics or hook leak')
    require(before == a0.checksum(model) and all(
        param.grad is None for param in model.parameters()), 'Frozen state changed')
    print('D0 helper PASS')


if __name__ == '__main__':
    main()
