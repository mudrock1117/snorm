"""Run from repo root with python -m u3_render_recompute_test."""
import argparse
import copy

import torch

from train_u3_a0_detection_finetune import render_recompute


INACTIVE_AHDR_MODULES = ('input_branch', 'scale_interact')


def configure_ahdr_parameters(model):
    # Match the active parameter policy in the U3-A0 training entrypoint.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if name.split('.', 1)[0] not in INACTIVE_AHDR_MODULES:
            parameter.requires_grad_(True)
    excluded = [(name, parameter) for name, parameter in model.named_parameters()
                if name.split('.', 1)[0] in INACTIVE_AHDR_MODULES]
    if (set(name.split('.', 1)[0] for name, _ in excluded)
            != set(INACTIVE_AHDR_MODULES)
            or any(parameter.requires_grad for _, parameter in excluded)):
        raise AssertionError('Inactive AHDR modules must be present and frozen')


def gradient_status(gradient):
    if gradient is None:
        return 'None'
    norm = float(gradient.norm().item())
    return '{} (norm={:.9g})'.format(
        'zero' if not bool(gradient.ne(0).any().item()) else 'connected', norm)


class Toy(torch.nn.Module):
    def __init__(self):
        super(Toy, self).__init__()
        self.linear = torch.nn.Conv2d(3, 3, 1)

    def forward(self, x, y, z):
        return (self.linear(x) + y + z).sigmoid()


ATOL = 1e-6
RTOL = 1e-5


def tensor_at(module, name):
    for part in name.split('.'):
        module = getattr(module, part)
    return module


def compare(name, ref, actual, failures, gradient=False, exact=False):
    reason = None
    if ref is None or actual is None:
        reason = 'disconnected: reference={}, actual={}'.format(
            gradient_status(ref), gradient_status(actual))
    else:
        actual = actual.to(ref.device)
        atol, rtol = (0.0, 0.0) if exact else (ATOL, RTOL)
        error = (ref - actual).abs()
        finite = bool((torch.isfinite(ref) & torch.isfinite(actual)).all().item())
        outside = int((~(error <= atol + rtol * actual.abs())).sum().item())
        close = finite and bool(torch.allclose(ref, actual, atol=atol, rtol=rtol))
        relative = float(error.norm().item()) / max(float(ref.norm().item()), 1e-12)
        print(name, 'max', error.max().item(), 'mean', error.mean().item(),
              'relative_l2', relative, 'allclose', close,
              'outside', outside, 'fraction', outside / float(ref.numel()))
        if gradient and bool(ref.ne(0).any().item()) != bool(actual.ne(0).any().item()):
            reason = 'zero gradient mismatch: reference={}, actual={}'.format(
                gradient_status(ref), gradient_status(actual))
        elif not close:
            reason = 'numerical mismatch or non-finite tensor'
    if reason:
        failures.append('{}: {}'.format(name, reason))
        print('FAIL', failures[-1])
    return reason is None


def backend_report(strict):
    controls = ((getattr(torch.backends.cuda, 'matmul', None), 'allow_tf32',
                 False, 'cuda.matmul.allow_tf32'),
                (torch.backends.cudnn, 'allow_tf32', False, 'cudnn.allow_tf32'),
                (torch.backends.cudnn, 'benchmark', False, 'cudnn.benchmark'),
                (torch.backends.cudnn, 'deterministic', True, 'cudnn.deterministic'))
    print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda,
          'cuDNN', torch.backends.cudnn.version(), 'strict_fp32', strict)
    for backend, key, desired, label in controls:
        if backend is None or not hasattr(backend, key):
            print(label, 'unsupported')
            continue
        before = getattr(backend, key)
        if strict:
            setattr(backend, key, desired)
        print(label, 'before', before, 'effective', getattr(backend, key))
    for index in range(min(3, torch.cuda.device_count())):
        print('cuda:{}'.format(index), torch.cuda.get_device_name(index))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--strict-fp32', action='store_true')
    args = parser.parse_args()
    if args.strict_fp32 and not args.cuda:
        parser.error('--strict-fp32 requires --cuda')
    if args.cuda:
        backend_report(args.strict_fp32)
    failures = []
    torch.manual_seed(0)
    device = torch.device('cuda:0' if args.cuda else 'cpu')
    if args.cuda:
        from detection.modeling.HDR.OURS.OHDR import AHDR
        model = AHDR().eval().to(device)
        configure_ahdr_parameters(model)
    else:
        model = Toy().eval().to(device)
    names = [name for name, parameter in model.named_parameters()
             if parameter.requires_grad]
    frozen = [(name, parameter) for name, parameter in model.named_parameters()
              if not parameter.requires_grad]
    if not names:
        raise AssertionError('No active parameters')
    print('active parameter elements', sum(p.numel() for p in model.parameters()
                                           if p.requires_grad),
          'frozen parameter elements', sum(p.numel() for _, p in frozen),
          'excluded modules', INACTIVE_AHDR_MODULES if args.cuda else ())
    source = torch.rand(1, 3, 32, 32, device=device)

    def run(label, checkpoint, distributed):
        module = copy.deepcopy(model)
        named = [(name, parameter) for name, parameter in module.named_parameters()
                 if parameter.requires_grad]
        if [name for name, _ in named] != names:
            raise AssertionError('Active parameter order changed after copying')
        params = tuple(parameter for _, parameter in named)
        replicas = (torch.nn.parallel.replicate(module, [0, 1, 2])
                    if distributed else [module])
        base = source.clone().requires_grad_()
        fixed = source.clone()
        current = base
        local_params = []
        for replica in replicas:
            values = []
            for name, _ in named:
                value = replica
                for part in name.split('.'):
                    value = getattr(value, part)
                values.append(value)
            local_params.append(tuple(values))
        if distributed:
            registered = list(module.named_parameters()) + list(module.named_buffers())
            for stage, replica in enumerate(replicas):
                for name, original in registered:
                    compare('{}/replica{}/{}'.format(label, stage, name),
                            original.detach().cpu(),
                            tensor_at(replica, name).detach().cpu(),
                            failures, exact=True)
        steps = []
        for step in range(6):
            stage = step // 2 if distributed else 0
            replica = replicas[stage]
            target = torch.device('cuda', stage) if distributed else device
            inputs = (fixed.to(target), current.to(target), fixed.to(target))
            out = (render_recompute(torch, replica, inputs, local_params[stage],
                                    lambda _: None)
                   if checkpoint else replica(*inputs))
            current = out.to(device) * 0.6 + base * 0.4
            steps.append((str(out.device), out.detach().cpu(),
                          current.detach().cpu()))
            print(label, 'step', step + 1, 'renderer device', out.device,
                  'blend device', current.device)
        audit_params = sum(local_params, ()) if distributed else ()
        grads = torch.autograd.grad(current.pow(2).mean(),
                                    (base,) + params + audit_params,
                                    allow_unused=True)
        if distributed:
            width = len(params)
            for i, (name, _) in enumerate(named):
                values = [grads[1 + width + stage * width + i]
                          for stage in range(3)]
                master = grads[i + 1]
                if master is None or any(value is None for value in values):
                    failures.append('{}/aggregate/{}: active gradient disconnected'
                                    .format(label, name))
                    passed = False
                else:
                    passed = compare('{}/aggregate/{}'.format(label, name), master,
                                     sum(value.to(device) for value in values),
                                     failures, gradient=True)
                if not passed:
                    print(label, name, 'master', gradient_status(master), 'replicas',
                          [gradient_status(value) for value in values], flush=True)
        return (current.detach().cpu(), steps,
                tuple(value.detach().cpu() if value is not None else None
                      for value in grads[:1 + len(params)]))

    cases = [('A', False, False), ('B', True, False)]
    pairs = [('A', 'B')]
    if args.cuda:
        cases.extend([('C', False, True), ('D', True, True)])
        pairs.extend([('A', 'C'), ('C', 'D'), ('A', 'D')])
    results = {}
    for label, checkpoint, distributed in cases:
        try:
            results[label] = run(label, checkpoint, distributed)
        except RuntimeError as exc:
            failures.append('{} execution: {}'.format(label, exc))
            print('FAIL', failures[-1], flush=True)

    for left, right in pairs:
        if left not in results or right not in results:
            failures.append('{} vs {}: execution unavailable'.format(left, right))
            continue
        label = '{} vs {}'.format(left, right)
        expected, actual = results[left], results[right]
        compare(label + '/output', expected[0], actual[0], failures)
        first_difference = None
        first_outside = None
        for step, (ref, got) in enumerate(zip(expected[1], actual[1]), 1):
            for index, field in ((1, 'raw'), (2, 'blend')):
                if first_difference is None and not torch.equal(ref[index], got[index]):
                    first_difference = (step, field)
                passed = compare('{}/step{}/{} [renderer {} -> {}]'.format(
                    label, step, field, ref[0], got[0]), ref[index], got[index],
                    failures)
                if not passed and first_outside is None:
                    first_outside = (step, field)
        print(label, 'first unequal', first_difference,
              'first outside tolerance', first_outside)
        for name, ref, got in zip(['input'] + names, expected[2], actual[2]):
            print(label, name, 'reference', gradient_status(ref),
                  'actual', gradient_status(got))
            compare(label + '/grad/' + name, ref, got, failures, gradient=True)

    if failures:
        print('FAILURES:', len(failures))
        for item in failures:
            print(item)
        raise SystemExit(1)
    print('PASS: all requested comparisons')


if __name__ == '__main__':
    main()
