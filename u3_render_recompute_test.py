"""Run from repo root with python -m u3_render_recompute_test."""
import argparse
import copy

import torch

from train_u3_a0_detection_finetune import render_recompute


class Toy(torch.nn.Module):
    def __init__(self):
        super(Toy, self).__init__()
        self.linear = torch.nn.Conv2d(3, 3, 1)

    def forward(self, x, y, z):
        return (self.linear(x) + y + z).sigmoid()


def check(name, ref, actual):
    if ref is None or actual is None:
        if ref is not None or actual is not None:
            raise AssertionError(name + ': gradient connectivity differs')
        return
    actual = actual.to(ref.device)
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
    else:
        model = Toy().eval().to(device)
    source = torch.rand(1, 3, 32, 32, device=device)

    def run(checkpoint, distributed):
        module = copy.deepcopy(model)
        named = list(module.named_parameters())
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
                active = [value.to(device) for value in values if value is not None]
                check('aggregate/' + name, grads[i + 1], sum(active) if active else None)
        return current.detach(), grads[:1 + len(params)]

    reference = run(False, False)
    for distributed in ([False, True] if args.cuda else [False]):
        result = run(True, distributed)
        check('output', reference[0], result[0])
        for name, expected, actual in zip(
                ['input'] + [name for name, _ in model.named_parameters()],
                reference[1], result[1]):
            check(name, expected, actual)


if __name__ == '__main__':
    main()
