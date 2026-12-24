"""U3-A1-D0 only. No persistent model state or dataset access."""
import math
import random
from contextlib import contextmanager, ExitStack

import numpy as np
import torch
import torch.nn.functional as F

import train_u3_a0_detection_finetune as a0

EPS = 1e-8
LEVELS = (0.0, -0.25, -0.50, 0.25, 0.50)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_only(name):
    require(name == a0.SOURCE, 'Only clear training source is authorized')
    return [name]


def sample_ids(split):
    ids = list(split['train_ids'])
    require(len(ids) >= 32 and len(set(ids)) == len(ids)
            and not set(ids).intersection(split['holdout_ids']), 'Invalid source split')
    return random.Random(0).sample(sorted(ids), 32)


def finite(value):
    number = float(value)
    require(math.isfinite(number), 'Non-finite diagnostic statistic')
    return number


def distribution(values):
    if not len(values):
        return dict(count=0)
    data = np.asarray(values, dtype=np.float64)
    require(np.isfinite(data).all(), 'Non-finite statistics')
    return dict(count=len(values), mean=float(data.mean()),
                p25=float(np.percentile(data, 25)), median=float(np.median(data)),
                p75=float(np.percentile(data, 75)))


def aggregate(rows):
    grouped = {}

    def visit(prefix, obj):
        if isinstance(obj, dict):
            for name, value in obj.items():
                visit(prefix + '/' + str(name), value)
        elif isinstance(obj, (float, int)) and not isinstance(obj, bool):
            grouped.setdefault(prefix, []).append(obj)

    for row in rows:
        visit('', row['metrics'])
    return dict((key, distribution(values)) for key, values in grouped.items())


class Regions(object):
    """Resized xyxy GT, top-left valid area, right/bottom batch padding."""
    def __init__(self, boxes, valid, padded):
        self.width, self.height = map(int, valid)
        self.ph, self.pw = map(int, padded)
        require(0 < self.width <= self.pw and 0 < self.height <= self.ph,
                'Invalid effective resized dimensions')
        self.boxes = []
        for left, top, right, bottom in boxes:
            x0, y0 = max(0., left), max(0., top)
            x1, y1 = min(self.width, right), min(self.height, bottom)
            if x1 <= x0 or y1 <= y0:
                continue
            area = (x1 - x0) * (y1 - y0) / (self.width * self.height)
            group = 'small' if area <= .01 else 'medium' if area <= .1 else 'large'
            self.boxes.append((x0, y0, x1, y1, group))
        self.cache = {}

    def masks(self, tensor):
        h, w = tensor.shape[-2:]
        key = (h, w, str(tensor.device))
        if key not in self.cache:
            sx, sy = w / self.pw, h / self.ph
            vw, vh = int(math.ceil(self.width * sx)), int(math.ceil(self.height * sy))
            valid = torch.zeros((h, w), dtype=torch.bool, device=tensor.device)
            valid[:vh, :vw] = True
            masks = dict((name, torch.zeros_like(valid))
                         for name in ('small', 'medium', 'large'))
            for x0, y0, x1, y1, group in self.boxes:
                masks[group][int(y0 * sy):int(math.ceil(y1 * sy)),
                             int(x0 * sx):int(math.ceil(x1 * sx))] = True
            masks['inside'] = masks['small'] | masks['medium'] | masks['large']
            masks['outside'] = valid & ~masks['inside']
            masks['valid'] = valid
            self.cache[key] = masks
        return self.cache[key]

    def stats(self, field):
        result = {}
        for name, mask in self.masks(field).items():
            values = field[mask]
            if values.numel():
                result[name] = dict(signed=finite(values.mean().item()),
                                    absolute=finite(values.abs().mean().item()),
                                    rms=finite(values.pow(2).mean().sqrt().item()),
                                    positive=finite((values > 0).float().mean().item()),
                                    negative=finite((values < 0).float().mean().item()),
                                    pixels=values.numel())
            else:
                result[name] = None
        return result


def high(x, blur):
    return x - blur(x, 5)


def perturb(legacy, x0, x1, w0, w1, gate, blur):
    delta = 0.25 * torch.min(w0, w1) * gate.tanh()
    return legacy + delta * (high(x0, blur) - high(x1, blur))


@contextmanager
def patch(obj, key, value):
    require(key not in obj.__dict__, 'Existing diagnostic override: ' + key)
    setattr(obj, key, value)
    try:
        yield
    finally:
        delattr(obj, key)


def gated_call(renderer, inputs, gate, blur):
    fusion = renderer.cross_attn[0]
    original = fusion._multiband_fusion

    def mix(x0, x1, w0, w1):
        legacy = original(x0, x1, w0, w1)
        return perturb(legacy, x0, x1, w0, w1, gate, blur)

    with patch(fusion, '_multiband_fusion', mix):
        return renderer(*inputs)


def nested(renderer, inputs, gate, blur, label):
    def operation(x0, x1, x2, explicit_gate):
        return gated_call(renderer, (x0, x1, x2), explicit_gate, blur)

    return a0.recompute_tensor(
        torch, operation, inputs + (gate,), (),
        lambda: a0.renderer_rebuild(torch, renderer, True, print, label))


class Recorder(object):
    def __init__(self, regions, blur):
        self.regions = regions
        self.blur = blur
        self.metrics = {}

    def response(self, name, x, previous=None):
        valid = self.regions.masks(x)['valid']

        def mean(value):
            return finite(value.mean(1)[0][valid].mean().item())

        magnitude = mean(x.abs())
        hf = mean(high(x, self.blur).abs())
        row = dict(shape=list(x.shape), high_abs=hf, magnitude=magnitude, energy=hf / (magnitude + EPS))
        if previous is not None:
            luma = (x[:, 0] * .299 + x[:, 1] * .587 + x[:, 2] * .114)[0][valid]
            row.update(luma_mean=finite(luma.mean().item()),
                       luma_std=finite(luma.std(unbiased=False).item()),
                       change=mean((x - previous).abs()),
                       channel_mean=mean(x), saturation=mean(((x <= 0) | (x >= 1)).float()))
        self.metrics[name] = row

    def fusion(self, label, original, x0, x1, w0, w1):
        require(label + '/complement' not in self.metrics, 'Repeated observer')
        fused = original(x0, x1, w0, w1)
        self.response(label + '/fusion_input0', x0)
        self.response(label + '/fusion_input1', x1)
        self.response(label + '/legacy', fused)
        valid = self.regions.masks(x0)['valid']
        h0, h1 = high(x0, self.blur), high(x1, self.blur)
        diff = (h0 - h1).abs().mean(1)[0]
        denom = (h0.abs() + h1.abs()).mean(1)[0]
        dot = (h0 * h1).sum(1)[0][valid].sum()
        norm = h0.pow(2).sum(1)[0][valid].sum().sqrt() * h1.pow(2).sum(1)[0][valid].sum().sqrt()
        row = dict(h0_abs=finite(h0.abs().mean(1)[0][valid].mean().item()),
                   h1_abs=finite(h1.abs().mean(1)[0][valid].mean().item()),
                   relative_diff=finite((diff[valid].mean() / (denom[valid].mean() + EPS)).item()),
                   cosine=finite((dot / (norm + EPS)).item()),
                   absolute_diff_regions=self.regions.stats(diff),
                   relative_diff_regions=self.regions.stats(diff / (denom + EPS)))
        for key, weight in (('w0', w0), ('w1', w1), ('minimum', torch.min(w0, w1))):
            values = weight[0, 0][valid].cpu().numpy()
            row[key] = dict(mean=finite(values.mean()), std=finite(values.std()),
                            p05=finite(np.percentile(values, 5)),
                            p25=finite(np.percentile(values, 25)),
                            median=finite(np.median(values)),
                            p75=finite(np.percentile(values, 75)),
                            p95=finite(np.percentile(values, 95)),
                            saturated=finite(((values <= .05) | (values >= .95)).mean()))
        self.metrics[label + '/complement'] = row
        return fused

    @contextmanager
    def observe(self, renderer, step):
        require(not torch.is_grad_enabled(), 'Statistics require no_grad')
        prefix = 'step{}/'.format(step)
        counts = [0, 0, 0]
        with ExitStack() as stack:
            def hook(module, fn):
                stack.callback(module.register_forward_hook(fn).remove)

            def install(index):
                label = prefix + 'scale{}'.format(index + 1)

                def attention(module, args, out):
                    branch = counts[index]
                    counts[index] += 1
                    self.response(label + '/encoder{}'.format(branch), args[0])
                    self.response(label + '/attention{}'.format(branch), out)

                hook(renderer.local_attn[index], attention)
                fusion = renderer.cross_attn[index]
                old = fusion._multiband_fusion
                stack.enter_context(patch(
                    fusion, '_multiband_fusion',
                    lambda *args: self.fusion(label, old, *args)))
                hook(fusion.extractor, lambda m, args, out:
                     self.response(label + '/extractor', out))

            for i in range(3):
                install(i)
            # Observe the real decoder-only upsample and the actual sum at out[0].
            def before_skip(m, args, output):
                self.response(prefix + 'before_skip', F.interpolate(
                    output, size=self.size, mode='bilinear', align_corners=False))

            self.size = None

            def fine_size(module, args):
                self.size = args[0][0].shape[-2:]

            stack.callback(renderer.decoder.register_forward_pre_hook(fine_size).remove)
            hook(renderer.decoder.up2, before_skip)
            stack.callback(renderer.decoder.out.register_forward_pre_hook(
                lambda m, args: self.response(prefix + 'after_skip', args[0])).remove)
            hook(renderer.decoder, lambda m, args, out:
                 self.response(prefix + 'decoder_unclamped', out))
            yield
            require(counts == [2, 2, 2], 'Missing scale observations')


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all())


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def detection(teacher, images, metas, targets, p6):
    features = teacher.back_norm_w_snorm(p6)
    teacher.rpn_norm.training = True
    teacher.box_head_norm.training = True
    try:
        proposals, rpn, _, _ = teacher.rpn_norm(images, features, metas, targets)
        roi = teacher.box_head_norm(features, proposals, metas, targets)[1]
    finally:
        teacher.rpn_norm.training = False
        teacher.box_head_norm.training = False
    terms = dict(rpn)
    terms.update(roi)
    require(set(terms) == set(a0.KEYS), 'Unexpected A0 loss contract')
    terms['total'] = sum(terms.values())
    return terms


def render(teacher, replicas, images, targets, blur, gates=None, observer=None):
    norm = teacher.proj_norm
    outputs = []

    previous = [None]

    def step(x0, x1, x2):
        index = len(outputs)
        require(index < 6 and x2 is not None, 'Invalid render order')
        replica = replicas[index // 2]
        device = torch.device('cuda', index // 2)
        inputs = (x0.to(device), x1.to(device), x2.to(device))
        if observer is not None:
            observer.response('P{}'.format(index), x1, previous[0] if index else x1)
            previous[0] = x1
            with observer.observe(replica, index + 1):
                out = replica(*inputs)
            observer.response('step{}/raw'.format(index + 1), out, inputs[1])
        elif gates is None:
            out = replica(*inputs)
        elif torch.is_grad_enabled():
            out = nested(replica, inputs, gates[index].to(device), blur,
                         'D0 Step {} {}'.format(index + 1, device))
        else:
            out = gated_call(replica, inputs, gates[index].to(device), blur)
        outputs.append(out.to(x1.device))
        return outputs[-1]

    with patch(norm, '_legacy_render_tensor', step):
        p6 = teacher.dist_prog(teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]
    require(len(outputs) == 6, 'Incomplete AHDR trajectory')
    if observer is not None:
        observer.response('P6', norm.norm_back(p6), previous[0])
    return p6, outputs
