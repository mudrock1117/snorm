"""Fixed source-only U3-A1-D0 probe, explicitly enabled per invocation."""
import argparse
import json
import math
import re
import os
import random
import subprocess

import numpy as np
import torch

import train_u3_a0_detection_finetune as a0
from u3_a1_frequency_diagnostics import (
    LEVELS, Recorder, Regions, aggregate, detection, distribution, finite,
    render, require, restore, rng_state, sample_ids, source_only,
)

ROOT = './debug/city_2_foggy/U3_A1_D0_FrequencyDiagnostic'
DEVICES = [0, 1, 2]


def setup(args):
    require(args.enable_u3_a1_d0, 'Dedicated D0 authorization required')
    for key in (a0.SWITCH, a0.MP, a0.CHECKPOINT, a0.ATTENTION_CHECKPOINT, a0.STRICT_FP32):
        require(os.environ.get(key, '1') == '1', 'Conflicting D0 flag ' + key)
        os.environ[key] = '1'
    require(os.environ.get(a0.MP_DEVICES, '0,1,2') == '0,1,2'
            and os.environ.get(a0.AUDIT, '0') == '0', 'Unexpected MP or audit')
    a0.authorize()
    backend = a0.configure_numeric_backend(torch, True)
    require(torch.cuda.device_count() == 3, 'Expose three GPUs')
    torch.cuda.set_device(2)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.modeling.build import build_detectors
    from detection.modeling.HDR.OURS.OHDR import box_blur
    from torch.utils.data import DataLoader

    checkpoint = os.path.join(a0.OUTPUT, 'a0_initial.pth')
    manifest_path = os.path.join(a0.OUTPUT, 'source_manifest.json')
    digest = a0.sha_file(checkpoint)
    require(digest == args.initial_sha256, 'Expected G2 baseline SHA256')
    state = torch.load(checkpoint, map_location='cpu')
    provenance = state['provenance']
    require(state['step'] == 0 and provenance['seed'] == 0
            and provenance['source'] == a0.SOURCE
            and provenance['manifest_sha256'] == a0.sha_file(manifest_path)
            and provenance['config_sha256'] == a0.sha_file(args.config_file),
            'A0 source, config or checkpoint mismatch')
    with open(manifest_path) as stream:
        split = json.load(stream)
    selected = sample_ids(split)
    require(provenance.get('render_checkpoint') and provenance.get('attention_checkpoint')
            and provenance.get('numeric_backend', {}).get('strict_fp32')
            and provenance['model_parallel']['devices'] == DEVICES,
            'Unexpected G1 numerical protocol')
    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    require('800' in str(cfg.INPUT.TRANSFORMS_TEST), 'Original 800 transforms required')
    require(list(cfg.DATASETS.TRAINS) == [a0.SOURCE]
            and cfg.MODEL.MODE.PJOTYPE == 'NBIAS' and not cfg.MODEL.MASK_ON,
            'Invalid source/detector protocol')
    for field in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                  'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                  'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        require(not getattr(cfg, field).ENABLED, 'Conflicting config ' + field)
    loader = build_data_loaders(source_only(a0.SOURCE), cfg.INPUT.TRANSFORMS_TEST,
                                is_train=False, distributed=False, num_workers=0)[0]
    dataset = loader.dataset
    ids = [str(value) for value in dataset.ids]
    source = DATASETS[a0.SOURCE]
    require(dataset.dataset_name == a0.SOURCE and len(ids) == len(dataset)
            and a0.manifest(source['root'], source['split'], ids) == split,
            'Source manifest changed')
    lookup = {value: i for i, value in enumerate(ids)}
    subset = DataLoader(dataset, batch_size=1, num_workers=0,
                        sampler=[lookup[value] for value in selected],
                        collate_fn=loader.collate_fn)
    model = build_detectors(cfg).eval()
    teacher = model.teacher
    net = teacher.proj_norm.render_net
    require(teacher.proj_norm.asan is None, 'Unexpected ASAN')
    a0.checked_state(teacher, state['model'])
    require(set(net.state_dict()) == set(state['ahdr']), 'Renderer key difference')
    for key, value in net.state_dict().items():
        other = state['ahdr'][key]
        require(value.dtype == other.dtype and torch.equal(value, other),
                'Renderer payload mismatch ' + key)
    require(a0.checksum(teacher) == provenance['initial_teacher_sha256']
            and a0.sha_file(checkpoint) == digest, 'Teacher or file checksum mismatch')
    del state
    for param in model.parameters():
        param.requires_grad_(False)
    model.to('cuda:2')
    net.to('cuda:0')
    metadata = dict(experiment='U3-A1-D0', source=a0.SOURCE, seed=0,
                    checkpoint=checkpoint, checkpoint_sha256=digest, strict_backend=backend,
                    training=provenance, settings=a0.SETTINGS, levels=list(LEVELS),
                    devices=DEVICES, visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    gpu_names=[torch.cuda.get_device_name(i) for i in DEVICES],
                    stages=[[1, 2], [3, 4], [5, 6]], m3=True,
                    git_sha=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD']).decode('ascii').strip())
    metadata['test_transforms'] = str(cfg.INPUT.TRANSFORMS_TEST)
    return model, subset, selected, metadata, box_blur


def equivalence(ref, value, label):
    error = (ref - value).abs()
    report = dict(max_abs=finite(error.max().item()), mean_abs=finite(error.mean().item()),
                  exact=torch.equal(ref, value))
    require(torch.allclose(ref, value, atol=1e-6, rtol=1e-5),
            '{} parity failed {}'.format(label, report))
    return report


def analyze(teacher, images, metas, targets, regions, blur, stage):
    norm = teacher.proj_norm
    reference_net = norm.render_net
    rng = rng_state()
    with torch.no_grad():
        stage[0] = 'original six-step reference'
        # A0's single-device parity placement, with original SNorm dispatch.
        reference = torch.nn.parallel.replicate(reference_net, DEVICES, detach=True)[-1]
        norm.render_net = reference
        try:
            original = teacher.dist_prog(teacher.prev_norm(images), targets,
                                         stride=8, moe_mode=7)[0]
        finally:
            norm.render_net = reference_net
        del reference
        restore(rng)
        stage[0] = 'D0-1/2'
        replicas = torch.nn.parallel.replicate(reference_net, DEVICES, detach=True)
        recorder = Recorder(regions, blur)
        baseline, raw = render(teacher, replicas, images, targets, blur, observer=recorder)
        parity = equivalence(original, baseline, 'instrumented P6')
        del original, replicas
        if len(stage) > 1:
            restore(rng)
            with torch.no_grad():
                unperturbed = detection(teacher, images, metas, targets, baseline)
                stage[1] = dict((name, finite(term.item()))
                                for name, term in unperturbed.items())
    require(all('step{}/scale{}/complement'.format(step, scale) in recorder.metrics
                for step in range(1, 7) for scale in range(1, 4)),
            'Missing fusion observations')
    return recorder.metrics, parity, baseline, raw, rng


def gate_gradients(term, shared, fields, outputs, retain_graph):
    inputs = (shared,) + tuple(fields) + tuple(outputs)
    grads = torch.autograd.grad(term, inputs, retain_graph=retain_graph, allow_unused=False)
    for index, (grad, tensor) in enumerate(zip(grads, inputs)):
        require(grad is not None and grad.shape == tensor.shape,
                'Disconnected or malformed gradient at input {}'.format(index))
        require(torch.isfinite(grad).all().item(),
                'Non-finite gradient at input {}'.format(index))
    return grads


def gradient_summary(rows):
    summary = {}
    for name in a0.KEYS + ('total',):
        values = [row['metrics'][name] for row in rows]
        require(values and all(value['connected'] for value in values),
                'Disconnected gradient: ' + name)
        zeros = sum(value['status'] == 'connected_zero' for value in values)
        summary[name] = dict(connected=True, nonzero_images=len(values) - zeros,
                             zero_images=zeros, gradient_rms=distribution(
                                 [value['gradient_rms'] for value in values]))
    return summary


def spatial_status(local):
    valid = [local[str(i)]['spatial']['valid'] for i in range(1, 7)]
    require(all(item is not None and item['pixels'] > 0 for item in valid),
            'Empty valid gradient region')
    rms = math.sqrt(sum(item['rms'] ** 2 * item['pixels'] for item in valid)
                    / sum(item['pixels'] for item in valid))
    nonzero = any(item['positive'] or item['negative'] for item in valid)
    return dict(connected=True, gradient_rms=finite(rms),
                status='connected_nonzero' if nonzero else 'connected_zero')


def sensitivity(teacher, images, metas, targets, regions, blur, stage, baseline, raw, rng):
    restore(rng)
    stage[0] = 'D0-3 nested forward'
    replicas = torch.nn.parallel.replicate(teacher.proj_norm.render_net, DEVICES, detach=False)
    shared = images.new_zeros((), requires_grad=True)
    fields = [images.new_zeros((1, 1, images.size(2), images.size(3)),
                               requires_grad=True) for _ in range(6)]
    gates = [field + shared for field in fields]
    p6, outputs = render(teacher, replicas, images, targets, blur, gates=gates)
    metrics = dict(p6=equivalence(baseline, p6, 'zero P6'))
    for i, (expected, got) in enumerate(zip(raw, outputs)):
        metrics['raw{}'.format(i + 1)] = equivalence(expected, got, 'zero raw')
    terms = detection(teacher, images, metas, targets, p6)
    losses = dict((name, finite(term.item())) for name, term in terms.items())
    for name, value in losses.items():
        require(abs(value - stage[1][name]) <= 1e-6 + 1e-5 * abs(stage[1][name]),
                'Unmodified versus zero loss mismatch ' + name)
    metrics['unperturbed_losses'] = stage[1]
    for name in a0.KEYS + ('total',):
        stage[0] = 'D0-3 ' + name
        grads = gate_gradients(terms[name], shared, fields, outputs, name != 'total')
        shared_grad = finite(grads[0].item())
        local = {}
        for index, grad in enumerate(grads[1:7]):
            stats = regions.stats(grad[0, 0])
            local[str(index + 1)] = dict(
                connected=True, local_scalar=finite(grad.sum().item()),
                spatial=stats, render_grad_norm=finite(grads[7 + index].norm().item()))
        expected = sum(value['local_scalar'] for value in local.values())
        require(abs(expected - shared_grad) <= 1e-6 + 1e-5 * abs(shared_grad),
                'Shared gate reduction mismatch')
        metrics[name] = dict(shared_scalar=shared_grad, steps=local,
                             shared_minus_sum=shared_grad - expected, loss=losses[name])
        metrics[name].update(spatial_status(local))
        del grads, grad
    return metrics, losses


def finite_sweep(teacher, images, metas, targets, blur, stage, rng, baseline, losses):
    records = {}
    with torch.no_grad():
        replicas = torch.nn.parallel.replicate(teacher.proj_norm.render_net, DEVICES, detach=True)
        for value in LEVELS:
            stage[0] = 'D0-4 {}'.format(value)
            restore(rng)
            gate = images.new_tensor(math.atanh(value))
            p6, _ = render(teacher, replicas, images, targets, blur, gates=[gate] * 6)
            result = detection(teacher, images, metas, targets, p6)
            current = dict((name, finite(term.item())) for name, term in result.items())
            if value == 0:
                equivalence(baseline, p6, 'D0-4 P6')
                for name in current:
                    require(abs(current[name] - losses[name]) <= 1e-6 + 1e-5 * abs(losses[name]),
                            'RNG replay mismatch for ' + name)
                zero = current
            records[str(value)] = dict(loss=current, delta=dict(
                (key, current[key] - zero[key]) for key in current))
            del result, p6, _
    return records


def execute(args, root):
    stage = ['initialization', None]
    progress = dict(images=0, gradient_images=0, finite_images=0, nonfinite=False)
    samples, frequency, gradients, finite_rows = [], [], [], []
    groups = [('frequency', frequency), ('gradient', gradients),
              ('perturbation', finite_rows)]

    def save():
        a0.write_json(os.path.join(root, 'sample_manifest.json'), dict(
            selected=selected, gradient_ids=selected[:8], samples=samples))
        for name, rows in groups:
            report = dict(rows=rows, aggregate=aggregate(rows))
            if name == 'gradient' and rows:
                report['loss_gradients'] = gradient_summary(rows)
            a0.write_json(os.path.join(root, name + '_metrics.json'), report)

    selected = []
    try:
        model, loader, selected, metadata, blur = setup(args)
        teacher = model.teacher
        initial = a0.checksum(model)
        metadata['initial_checksum'] = initial
        a0.write_json(os.path.join(root, 'provenance.json'), metadata)
        save()
        count = 1 if args.smoke else 32
        for index, (expected, batch) in enumerate(zip(selected[:count], loader)):
            stage[0] = 'unpack ' + expected
            images, metas, targets = batch[:3]
            meta = metas[0]
            require(str(meta['img_info']['id']) == expected and len(targets) == 1
                    and not meta.get('flip', False), 'Unexpected source sample')
            norm = meta['img_norm']
            require(norm['to_01'] and list(norm['mean']) == [0.5] * 3
                    and list(norm['std']) == [0.5] * 3 and images.size(0) == 1
                    and images.dtype == torch.float32,
                    'Unexpected U1 resolution, dtype or detector domain')
            images = images.to('cuda:2')
            targets = [target.to(images.device) for target in targets]
            boxes = targets[0]['boxes'].cpu().tolist()
            regions = Regions(boxes, meta['img_shape'], images.shape[-2:])
            samples.append(dict(id=expected, scale_factor=float(meta['scale_factor']),
                                padded=list(images.shape[-2:]), resized=meta['img_shape'],
                                labels=targets[0]['labels'].cpu().tolist(),
                                resized_xyxy=boxes, boxes=regions.boxes, class_names=list(loader.dataset.CLASSES),
                                size_counts=dict((size, sum(box[-1] == size for box in regions.boxes))
                                                 for size in ('small', 'medium', 'large'))))
            stage[1:] = [None] if index < 8 else []
            metrics, parity, baseline, raw, rng = analyze(
                teacher, images, metas, targets, regions, blur, stage)
            frequency.append(dict(id=expected, metrics=metrics, parity=parity))
            progress['images'] += 1
            if index < 8:
                grad, losses = sensitivity(teacher, images, metas, targets, regions,
                                           blur, stage, baseline, raw, rng)
                gradients.append(dict(id=expected, metrics=grad))
                progress['gradient_images'] += 1
                values = finite_sweep(teacher, images, metas, targets, blur, stage,
                                      rng, baseline, losses)
                finite_rows.append(dict(id=expected, metrics=values))
                progress['finite_images'] += 1
            del raw, baseline, regions, images, targets
            print('[D0]', expected, progress, flush=True)
            if index % 4 == 0:
                save()
        require(len(frequency) == count and len(gradients) == len(finite_rows) == min(count, 8),
                'Incomplete diagnostic')
        stage[0] = 'frozen state'
        progress['loss_gradients'] = gradient_summary(gradients)
        progress['final_checksum'] = a0.checksum(model)
        require(initial == progress['final_checksum'] and all(
            not p.requires_grad and p.grad is None for p in model.parameters()),
            'Parameter or buffer drift')
        save()
        progress['frozen'] = True
        progress['gate_connectivity'] = 'all terms, six local maps and shared scalar'
        progress['zero_parity'] = True
        progress['peak'] = peaks()
        progress['class_counts'] = dict((name, sum(row['labels'].count(i) for row in samples))
                                       for i, name in enumerate(samples[0]['class_names']))
        progress['size_counts'] = dict((size, sum(row['size_counts'][size] for row in samples))
                                       for size in ('small', 'medium', 'large'))
        with open(os.path.join(root, 'summary.txt'), 'w') as stream:
            stream.write(json.dumps(progress, sort_keys=True) + '\n')
            # Descriptive reporting only. This threshold never determines PASS.
            if all(row['metrics'][name]['gradient_rms'] <= 1e-8
                   for row in gradients for name in a0.KEYS + ('total',)):
                stream.write('All connected loss gradients are near zero on this subset '
                             '(max per-image valid spatial RMS <= 1e-8). This is a low '
                             'sensitivity finding, not a diagnostic failure.\n')
            stream.write('Scale1 high-frequency differences by step (descriptive only)\n')
            for step in range(1, 7):
                key = 'step{}/scale1/complement'.format(step)
                stream.write('{} {}\n'.format(key, distribution(
                    [row['metrics'][key]['relative_diff'] for row in frequency])))
            stream.write('Diagnostic validity only. No AP gain or gate selection inferred.\n')
        if not args.smoke:
            a0.write_json(os.path.join(root, 'd0_pass.json'), progress)
    except Exception as error:
        if 'model' in locals():
            progress['frozen'] = (a0.checksum(model) == initial) if 'initial' in locals() else None
        progress.update(stage=stage[0], failure=str(error), nonfinite='non-finite' in str(error).lower())
        if torch.cuda.is_initialized():
            progress['peak'] = peaks()
        a0.write_json(os.path.join(root, 'failure.json'), progress)
        raise


def peaks():
    return [dict(device=i, allocated=torch.cuda.max_memory_allocated(i),
                 reserved=torch.cuda.max_memory_reserved(i)) for i in DEVICES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-u3-a1-d0', action='store_true', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--initial-sha256', required=True)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    require(re.fullmatch('[A-Za-z0-9_-]+', args.run_id), 'Invalid run directory')
    root = os.path.join(ROOT, args.run_id)
    os.makedirs(root, exist_ok=False)
    execute(args, root)


if __name__ == '__main__':
    main()
