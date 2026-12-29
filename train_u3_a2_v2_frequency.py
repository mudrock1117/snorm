"""U3-A2-V2: opt-in late-stage frequency decoupling."""
import os

import torch
from torch import nn

import train_u3_a0_detection_finetune as a0
from u3_a1_frequency_diagnostics import patch, require

MODES = ('high', 'low', 'joint', 'spatial')


class FrequencyGate(nn.Module):
    def __init__(self, mode):
        super().__init__()
        require(mode in MODES, 'Unknown frequency mode')
        self.mode = mode
        self.coefficients = nn.Parameter(torch.zeros(
            2 if mode in ('joint', 'spatial') else 1,
            3 if mode == 'spatial' else 1))


def blend(legacy, f0, f1, w0, w1, coefficients, mode, blur, kernel):
    low = blur(f0, kernel) - blur(f1, kernel)
    high = (f0 - f1) - low
    limit = .25 * torch.minimum(w0, w1)
    if mode == 'spatial':
        high_response = torch.log1p(high.abs().mean(dim=1, keepdim=True))
        low_response = torch.log1p(low.abs().mean(dim=1, keepdim=True))
        logits = (coefficients[:, :1].view(1, 2, 1, 1)
                  + coefficients[:, 1].view(1, 2, 1, 1) * high_response
                  + coefficients[:, 2].view(1, 2, 1, 1) * low_response)
    else:
        logits = coefficients.view(1, -1, 1, 1)
    delta = limit * logits.tanh()
    if mode == 'high':
        return legacy + delta * high
    if mode == 'low':
        return legacy + delta * low
    return legacy + delta[:, :1] * high + delta[:, 1:] * low


def late_render(norm, run, blur, step_coefficients=None):
    renderer = norm.render_net
    fusion = renderer.cross_attn[0]
    gate = norm.frequency_gate
    if step_coefficients is not None:
        require(len(step_coefficients) == 2, 'Diagnostic render needs Step5 and Step6 coefficients')
        require(all(torch.is_tensor(value) and value.shape == gate.coefficients.shape
                    and value.device == gate.coefficients.device
                    for value in step_coefficients), 'Invalid diagnostic step coefficients')
    original = norm._legacy_render_tensor
    legacy_mix = fusion._multiband_fusion
    count = [0]

    def step(x0, x1, x2):
        count[0] += 1
        require(count[0] <= 6 and x2 is not None, 'Invalid AHDR trajectory')
        if count[0] <= 4:
            return original(x0, x1, x2)

        def operation(first, current, second, coefficients):
            def mix(f0, f1, w0, w1):
                return blend(legacy_mix(f0, f1, w0, w1), f0, f1, w0, w1,
                             coefficients, gate.mode, blur, fusion.mb_kernel)

            with patch(fusion, '_multiband_fusion', mix):
                return original(first, current, second)

        coefficients = (gate.coefficients if step_coefficients is None
                        else step_coefficients[count[0] - 5])
        inputs = (x0, x1, x2, coefficients)
        if not torch.is_grad_enabled():
            return operation(*inputs)
        label = 'A2-V2 step {}'.format(count[0])
        return a0.recompute_tensor(torch, operation, inputs, (),
                                   lambda: a0.recompute_scope(lambda _: None, label))

    with patch(norm, '_legacy_render_tensor', step):
        output = run()
    require(count[0] == 6, 'Expected exactly six AHDR steps')
    return output


class Experiment:
    experiment = 'U3_A2_V2_FrequencyDecoupled'
    config = 'configs/u3_a2_v2_frequency.json'

    def add_arguments(self, parser):
        parser.add_argument('--mode', choices=MODES, required=True)
        parser.add_argument('--gpu-preflight', action='store_true')

    def output(self, args):
        return os.path.join('./debug/city_2_foggy', self.experiment, args.mode)

    def install(self, norm, mode):
        norm.frequency_gate = FrequencyGate(mode)
        self.counts = (1, norm.frequency_gate.coefficients.numel())
        return norm.frequency_gate

    def render(self, teacher, images, targets):
        from detection.modeling.HDR.OURS.OHDR import box_blur

        def run():
            return teacher.dist_prog(teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]

        return late_render(teacher.proj_norm, run, box_blur)


if __name__ == '__main__':
    from train_u3_a2_v1_d4 import main
    main(Experiment())
