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


def check(name, ref, actual):
    if ref is None or actual is None:
        raise AssertionError('{}: gradient disconnected, reference={}, actual={}'
                             .format(name, gradient_status(ref), gradient_status(actual)))
    actual = actual.to(ref.device)
    if bool(ref.ne(0).any().item()) != bool(actual.ne(0).any().item()):
        raise AssertionError('{}: zero gradient mismatch, reference={}, actual={}'
                             .format(name, gradient_status(ref), gradient_status(actual)))
    error = (ref - actual).abs()
    relative = float(error.norm().item()) / max(float(ref.norm().item()), 1e-12)
    print(name, 'max', error.max().item(), 'mean', error.mean().item(),
          'relative_l2', relative)
    if not torch.allclose(ref, actual, atol=1e-6, rtol=1e-5):
        raise AssertionError(name + ': mismatch')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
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

    def run(checkpoint, distributed):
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
        for step in range(6):
            stage = step // 2 if distributed else 0
            replica = replicas[stage]
            target = torch.device('cuda', stage) if distributed else device
            inputs = (fixed.to(target), current.to(target), fixed.to(target))
            out = (render_recompute(torch, replica, inputs, local_params[stage],
                                    lambda _: None)
                   if checkpoint else replica(*inputs))
            current = out.to(device) * 0.6 + base * 0.4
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
                try:
                    if master is None or any(value is None for value in values):
                        raise AssertionError(name + ': active replica or master disconnected')
                    check('aggregate/' + name, master,
                          sum(value.to(device) for value in values))
                except AssertionError:
                    print(name, 'master', gradient_status(master), 'replicas',
                          [gradient_status(value) for value in values], flush=True)
                    raise
        return current.detach(), grads[:1 + len(params)]

    reference = run(False, False)
    for distributed in ([False, True] if args.cuda else [False]):
        result = run(True, distributed)
        check('output', reference[0], result[0])
        for name, expected, actual in zip(
                ['input'] + names,
                reference[1], result[1]):
            print(name, 'reference', gradient_status(expected),
                  'recompute', gradient_status(actual))
            check(name, expected, actual)


if __name__ == '__main__':
    main()
