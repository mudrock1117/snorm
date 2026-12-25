"""Offline U3-A1-D1 interventions. No persistent model or optimizer state."""
import math
from contextlib import ExitStack

import torch

import diagnose_u3_a1_frequency as d0
import train_u3_a0_detection_finetune as a0
import u3_a1_frequency_diagnostics as freq
from u3_a1_frequency_diagnostics import finite, require, restore
from u3_a1_d1_sampling import detector_pass, changes

MODES = {'S5': (5,), 'S6': (6,), 'S56': (5, 6)}
LEVELS = (-.5, -.25, -.1, 0., .1, .25, .5)
WIDTHS = (.01, .05, .1)
TERMS = a0.KEYS + ('total',)
PATHS = ('native', 'fixed')


def gates_for(mode, gate, zero):
    return [gate if i in MODES[mode] else zero for i in range(1, 7)]


def schedule():
    return [(mode, level) for mode in sorted(MODES)
            for level in sorted(set(LEVELS + (-.01, -.05, .01, .05))) if level]


def central(plus, minus, h, grad):
    require(h > 0, 'Invalid finite difference width')
    slope = finite((plus - minus) / (2 * h))
    error = abs(slope - grad)
    # Use the existing loss parity budget as a conservative difference floor.
    floor = (1e-6 + 1e-5 * max(abs(plus), abs(minus))) / h
    resolved = min(abs(grad), abs(slope)) > floor
    return dict(autograd=grad, central=slope, absolute_error=error, floor=floor,
                relative_error=error / abs(grad) if abs(grad) > floor else None,
                direction_agreement=(grad * slope > 0) if resolved else None)


def matched_masks(regions, image):
    masks = regions.masks(image)
    return dict(full=masks['valid'], objects=masks['inside'], small=masks['small'],
                background=masks['outside'])


def spatial_plan(masks):
    counts = dict((key, int(mask.sum().item())) for key, mask in masks.items())
    smallest = min(n for n in counts.values() if n)
    for key, n in counts.items():
        for control in ('raw', 'area'):
            level = .25 if control == 'raw' else .25 * math.sqrt(smallest / n) if n else 0.
            yield key, control, n, level


def compare_zero(left, right, name):
    require(set(left) == set(right) == set(TERMS), 'Loss contract changed')
    for key in TERMS:
        require(abs(left[key] - right[key]) <= 1e-6 + 1e-5 * abs(left[key]),
                'Zero parity failure {} {}'.format(name, key))


def losses_to_numbers(terms):
    return dict((key, finite(terms[key].item())) for key in TERMS)


def local_probe(teacher, images, metas, targets, regions, blur, rng, baseline, zero, reference):
    restore(rng)
    replicas = torch.nn.parallel.replicate(teacher.proj_norm.render_net,
                                           d0.DEVICES, detach=False)
    shared = images.new_zeros((), requires_grad=True)
    maps = [images.new_zeros((1, 1) + tuple(images.shape[-2:]), requires_grad=True)
            for _ in range(2)]
    valid = regions.masks(images)['valid'].float()
    gates = [images.new_zeros(()) for _ in range(4)] + [
        (field + shared) * valid for field in maps]
    p6, raw = freq.render(teacher, replicas, images, targets, blur, gates=gates)
    parity = d0.equivalence(baseline, p6, 'zero P6')
    restore(rng)
    terms, _ = detector_pass(teacher, images, metas, targets, p6, reference)
    compare_zero(zero, losses_to_numbers(terms), 'Fixed gradient graph')
    result = {}
    for key in TERMS:
        grads = d0.gate_gradients(terms[key], shared, maps, raw[4:], key != 'total')
        item = dict(S56=finite(grads[0].item()), connected=True)
        for index, grad in enumerate(grads[1:3]):
            name = 'S{}'.format(5 + index)
            stats = regions.stats(grad[0, 0])
            item[name] = finite(grad.sum().item())
            item[name + '_regions'] = stats
            item[name + '_status'] = ('connected_nonzero' if grad.ne(0).any().item()
                                       else 'connected_zero')
            item[name + '_render_norm'] = finite(grads[index + 3].norm().item())
        require(abs(item['S5'] + item['S6'] - item['S56']) <= 1e-6 + 1e-5 * abs(item['S56']),
                'Shared scalar gradient reduction failed')
        result[key] = item
        del grads, grad
    return result, parity


def paired_losses(teacher, images, metas, targets, p6, rng, reference):
    results = {}
    for path in PATHS:
        restore(rng)
        terms, sample = detector_pass(teacher, images, metas, targets, p6,
                                      reference if path == 'fixed' else None)
        results[path] = losses_to_numbers(terms)
        if path == 'native':
            shift = changes(reference, sample)
        del terms, sample
    return results, shift


def spatial_render(teacher, replicas, images, targets, blur, mode, mask, level, valid):
    # Only for no_grad. Observe the actual Scale1 residual without retaining features.
    measurements = []
    seen = [0]

    def wrap(layer):
        old = layer._multiband_fusion

        def mix(x0, x1, w0, w1):
            legacy = old(x0, x1, w0, w1)
            seen[0] += 1
            if seen[0] not in MODES[mode]:
                return legacy
            require(x0.shape[-2:] == mask.shape, 'Scale1 geometry differs')
            gate = mask.to(x0.device).float() * math.atanh(level)
            value = freq.perturb(legacy, x0, x1, w0, w1, gate, blur)
            energy = (value - legacy).pow(2).mean(1)[0]
            measurements.append(dict(step=seen[0],
                                     valid_rms=finite(energy[valid.to(x0.device)].mean().sqrt().item()),
                                     region_rms=finite(energy[mask.to(x0.device)].mean().sqrt().item())))
            return value
        return mix

    require(not torch.is_grad_enabled(), 'Statistics cannot be recomputed')
    with ExitStack() as stack:
        for replica in replicas:
            layer = replica.cross_attn[0]
            stack.enter_context(freq.patch(layer, '_multiband_fusion', wrap(layer)))
        p6 = freq.render(teacher, replicas, images, targets, blur)[0]
    require(seen[0] == 6 and len(measurements) == len(MODES[mode]), 'Invalid spatial sweep')
    return p6, measurements


def probe(teacher, images, metas, targets, regions, blur, configs, stage, extended):
    rng = freq.rng_state()
    masks = matched_masks(regions, images)
    valid = masks['full']
    net = teacher.proj_norm.render_net
    with torch.no_grad():
        stage[0] = 'original six-step baseline'
        replicas = torch.nn.parallel.replicate(net, d0.DEVICES, detach=True)
        baseline, raw = freq.render(teacher, replicas, images, targets, blur)
        restore(rng)
        terms, reference = detector_pass(teacher, images, metas, targets, baseline)
        zero = losses_to_numbers(terms)
        del terms
        restore(rng)
        zero_gates = [images.new_zeros(()) for _ in range(6)]
        p6, raw_zero = freq.render(teacher, replicas, images, targets, blur, gates=zero_gates)
        parity = [d0.equivalence(x, y, 'zero render') for x, y in zip(raw, raw_zero)]
        d0.equivalence(baseline, p6, 'zero P6')
        initial, check = paired_losses(teacher, images, metas, targets, p6, rng, reference)
        for path in PATHS:
            compare_zero(zero, initial[path], path)
        require(check['exact_proposals'] and all(
            check[kind]['match_changed'] == 0 and all(
                check[kind][name + '_index_symmetric_difference'] == 0
                for name in ('positive', 'negative')) for kind in ('rpn', 'roi')),
                'Zero proposal or sample replay is not deterministic')
        del replicas, p6, raw_zero
    stage[0] = 'late gate gradients'
    gradients, parity_p6 = local_probe(teacher, images, metas, targets, regions,
                                       blur, rng, baseline, zero, reference)
    rows = dict(step=[], fixed=[], proposal=[], spatial=[], fd=[])
    measured = {}
    with torch.no_grad():
        replicas = torch.nn.parallel.replicate(net, d0.DEVICES, detach=True)
        for mode, level in [('CLEAR', 0.)] + configs:
            stage[0] = '{} {}'.format(mode, level)
            if mode == 'CLEAR':
                values, shift = initial, check
            else:
                restore(rng)
                gate = valid.float() * math.atanh(level)
                gates = gates_for(mode, gate, images.new_zeros(()))
                p6, outputs = freq.render(teacher, replicas, images, targets, blur, gates=gates)
                require(all(torch.equal(raw[i], outputs[i]) for i in range(4))
                        and (mode != 'S6' or torch.equal(raw[4], outputs[4])),
                        'Perturbation propagated backwards in time')
                values, shift = paired_losses(teacher, images, metas, targets, p6, rng, reference)
                del p6, outputs
            measured[(mode, level)] = values
            for path in PATHS:
                rows['step' if path == 'native' else 'fixed'].append(
                    dict(mode=mode, level=level, loss=values[path],
                         delta=dict((key, values[path][key] - zero[key]) for key in TERMS)))
            rows['proposal'].append(dict(
                mode=mode, level=level, native=shift,
                native_minus_fixed=dict((key, values['native'][key] - values['fixed'][key])
                                        for key in TERMS)))

        if extended:
            for mode in sorted(MODES):
                for h in WIDTHS:
                    for path in PATHS:
                        for name in TERMS:
                            metrics = central(measured[(mode, h)][path][name],
                                              measured[(mode, -h)][path][name],
                                              h, gradients[name][mode])
                            rows['fd'].append(dict(mode=mode, path=path, h=h, loss=name,
                                                   metrics=metrics))
            for region, control, pixels, level in spatial_plan(masks):
                stage[0] = 'spatial ' + region + ' ' + control
                row = dict(region=region, control=control, area=pixels, level=level,
                           valid_fraction=pixels / float(valid.sum().item()))
                if pixels:
                    restore(rng)
                    p6, energy = spatial_render(teacher, replicas, images, targets,
                                                blur, 'S56', masks[region], level, valid)
                    values, shift = paired_losses(teacher, images, metas, targets, p6,
                                                  rng, reference)
                    row.update(actual_rms=energy, proposal=shift, loss=values,
                               delta=dict((path, dict((key, values[path][key] - zero[key])
                                                     for key in TERMS)) for path in PATHS))
                    del p6
                else:
                    row['status'] = 'empty'
                rows['spatial'].append(row)
    restore(rng)
    return dict(metrics=rows, gradients=gradients, parity=parity, p6=parity_p6)
