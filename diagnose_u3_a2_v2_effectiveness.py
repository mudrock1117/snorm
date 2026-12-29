"""U3-A2-V2-D0 checkpoint, modulation and paired-loss audit.

This runner is diagnostic-only. It never trains or writes model checkpoints.
Python 3.6 / PyTorch 1.9 compatible.
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
from contextlib import contextmanager

import numpy as np
import torch

import diagnose_u3_a1_frequency as d0
import eval_u3_a2_v2_frequency as evaluation
import train_u3_a0_detection_finetune as a0
import train_u3_a2_v2_frequency as v2
import u3_a2_v2_effectiveness_core as core
import u3_a1_frequency_diagnostics as freq
from u3_a1_d1_sampling import detector_pass, changes
from u3_a1_frequency_diagnostics import require, finite

ROOT = './debug/city_2_foggy/U3_A2_V2_D0_EffectivenessAudit'
D1_MANIFEST = ('./debug/city_2_foggy/U3_A1_D1_LateFrequencyCausalDiagnostic/'
               'pilot02/sample_manifest.json')
FACTORS = (0, 1, 10, 30, 100, 300, -30, -100)
STAGES = {'smoke': 2, 'full': 32}


def read_json(path):
    with open(path) as stream:
        return json.load(stream)


def write_json(path, value):
    a0.write_json(path, value)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def scaled_blend(multiplier, observations, meta=None, padded_shape=None):
    """Scale only the V2 gate logits; restore the module function on all exits."""
    original = v2.blend

    def apply(legacy, f0, f1, w0, w1, coefficients, mode, blur, kernel):
        low = blur(f0, kernel) - blur(f1, kernel)
        high = (f0 - f1) - low
        result = core.modulation(
            mode, legacy, high, low, w0, w1, coefficients,
            multiplier=1.0 if multiplier is None else multiplier)
        native_output = original(legacy, f0, f1, w0, w1, coefficients, mode, blur, kernel)
        if multiplier is None or multiplier == 1:
            require(torch.allclose(native_output, result['output'], atol=1e-6, rtol=1e-5),
                    'Diagnostic modulation does not match the V2 blend equation')
        mask = (valid_mask(legacy, meta, padded_shape)
                if meta is not None and padded_shape is not None else None)
        row = dict(
            multiplier=float(1.0 if multiplier is None else multiplier),
            legacy=core.tensor_stats(legacy, mask, 'legacy'),
            high_response=core.tensor_stats(high, mask, 'high_difference'),
            low_response=core.tensor_stats(low, mask, 'low_difference'),
            limit=core.tensor_stats(result['limit'], mask, 'gate_limit'),
            logits=core.tensor_stats(
                result['logits'],
                mask if mode == 'spatial' else None,
                'gate_logits'),
            tanh_logits=core.tensor_stats(
                result['tanh_logits'],
                mask if mode == 'spatial' else None,
                'tanh_logits'),
            delta=core.tensor_stats(result['delta'], mask, 'gate_delta'),
            residual=core.residual_metrics(
                legacy, result['high_residual'], result['low_residual'],
                result['combined_residual'], mask))
        if mode == 'spatial':
            parts = core.spatial_contributions(coefficients, result['rh'], result['rl'])
            row['spatial'] = dict(
                bias=core.tensor_stats(parts['bias'], label='spatial_bias'),
                high_term=core.tensor_stats(parts['high_response'], mask, 'spatial_high_term'),
                low_term=core.tensor_stats(parts['low_response'], mask, 'spatial_low_term'),
                spatial_std=core.tensor_stats(parts['spatial_std'], label='spatial_logit_std'))
        observations.append(row)
        return native_output if multiplier is None else result['output']

    v2.blend = apply
    try:
        yield
    finally:
        v2.blend = original


def render(teacher, images, targets, multiplier, observations, meta=None, step_coefficients=None):
    from detection.modeling.HDR.OURS.OHDR import box_blur

    def run():
        return teacher.dist_prog(
            teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]

    with scaled_blend(multiplier, observations, meta, images.shape[-2:]):
        return v2.late_render(teacher.proj_norm, run, box_blur,
                             step_coefficients=step_coefficients)


def loss_numbers(terms):
    expected = set(a0.KEYS) | {'total'}
    require(set(terms) == expected, 'Unexpected detection loss contract')
    result = {}
    for key in a0.KEYS + ('total',):
        value = terms[key]
        require(value.ndim == 0 and torch.isfinite(value).item(),
                'Invalid detection loss: ' + key)
        result[key] = finite(value.item())
    return result


def valid_mask(feature, meta, padded_shape):
    return core.valid_region_mask(feature, meta['img_shape'], padded_shape)



def capture_tree(value):
    """Copy tensor leaves to CPU so paired activations do not retain GPU memory."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return dict((str(key), capture_tree(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(capture_tree(item) for item in value)
    if isinstance(value, list):
        return [capture_tree(item) for item in value]
    return None



def flatten_tree(value, prefix=''):
    result = {}
    if torch.is_tensor(value):
        result[prefix or 'tensor'] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            result.update(flatten_tree(item, prefix + '/' + str(key)))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            result.update(flatten_tree(item, prefix + '/' + str(index)))
    return result


@contextmanager
def propagation_hooks(teacher):
    """Observe AHDR stages and the real Backbone/FPN -> RPN -> ROI path."""
    from contextlib import ExitStack

    renderer = teacher.proj_norm.render_net
    modules = [
        ('ahdr.encoder', renderer.encoder),
        ('ahdr.local_attn.scale1', renderer.local_attn[0]),
        ('ahdr.local_attn.scale2', renderer.local_attn[1]),
        ('ahdr.local_attn.scale3', renderer.local_attn[2]),
        ('ahdr.cross_attn.scale1', renderer.cross_attn[0]),
        ('ahdr.cross_attn.scale2', renderer.cross_attn[1]),
        ('ahdr.cross_attn.scale3', renderer.cross_attn[2]),
        ('ahdr.decoder', renderer.decoder),
    ]
    for index in range(4):
        name = 'backbone_{}'.format(index)
        modules.append(('backbone.' + name, getattr(teacher, name)))
    for prefix, root in (
            ('rpn', teacher.rpn_norm),
            ('roi', teacher.box_head_norm)):
        if isinstance(root, torch.nn.Module):
            modules.append((prefix, root))
            for name, child in root.named_modules():
                if name:
                    modules.append((prefix + '.' + name, child))

    events = {}
    counts = {}
    pending = {}
    seen = set()
    with ExitStack() as stack:
        original_backbone = teacher.back_norm_w_snorm

        def capture_backbone(value):
            output = original_backbone(value)
            events.setdefault('backbone', []).append(dict(
                call=0, inputs=capture_tree((value,)), outputs=capture_tree(output)))
            return output

        stack.enter_context(core.temporary_patch(
            teacher, 'back_norm_w_snorm', capture_backbone))
        for name, module in modules:
            if id(module) in seen or not isinstance(module, torch.nn.Module):
                continue
            seen.add(id(module))
            counts[name] = 0
            pending[name] = []

            input_boundaries = ('ahdr.encoder', 'ahdr.cross_attn.scale1',
                                'ahdr.decoder', 'rpn', 'roi')

            def before(mod, args, key=name):
                pending[key].append(capture_tree(args) if key in input_boundaries else None)

            def after(mod, args, output, key=name):
                index = counts[key]
                counts[key] += 1
                inputs = pending[key].pop()
                events.setdefault(key, []).append(dict(
                    call=index, inputs=inputs, outputs=capture_tree(output)))

            stack.callback(module.register_forward_pre_hook(before).remove)
            stack.callback(module.register_forward_hook(after).remove)
        yield events


def compare_propagation(baseline, modulated, meta, padded_shape):
    left, right = {}, {}

    def collect(events, target):
        for module, calls in events.items():
            for call in calls:
                prefix = '{}#{:03d}'.format(module, call['call'])
                for side in ('inputs', 'outputs'):
                    for name, tensor in flatten_tree(call[side]).items():
                        target[prefix + '/' + side + name] = tensor

    collect(baseline, left)
    collect(modulated, right)
    missing = sorted(set(left) - set(right))
    extra = sorted(set(right) - set(left))

    if missing or extra:
        baseline_calls = dict(
            (name, len(calls)) for name, calls in baseline.items())
        active_calls = dict(
            (name, len(calls)) for name, calls in modulated.items())

        modules = sorted(set(baseline_calls) | set(active_calls))
        call_differences = {}
        for module in modules:
            a = baseline_calls.get(module, 0)
            b = active_calls.get(module, 0)
            if a != b:
                call_differences[module] = {
                    'baseline': a,
                    'active': b
                }

        raise RuntimeError(
            'Feature propagation mismatch details: '
            'baseline_only_count={}, active_only_count={}, '
            'baseline_only={}, active_only={}, call_differences={}'.format(
                len(missing), len(extra),
                missing[:40], extra[:40], call_differences))


    rows = []
    for name in sorted(left):
        first, second = left[name], right[name]
        module = name.split('#', 1)[0]
        call_index = int(name.split('#', 1)[1].split('/', 1)[0])
        item = dict(path=name, baseline_shape=list(first.shape),
                    modulated_shape=list(second.shape), dtype=str(first.dtype),
                    call_index=call_index)
        if module == 'ahdr.encoder' or module.startswith('ahdr.local_attn.'):
            item['ahdr_step'] = call_index // 2 + 1
            item['branch'] = 'x0' if call_index % 2 == 0 else 'x1'
        elif module.startswith('ahdr.cross_attn.') or module == 'ahdr.decoder':
            item['ahdr_step'] = call_index + 1
        require(first.dtype == second.dtype,
                'Feature propagation dtype changed: ' + name)
        same_shape = first.shape == second.shape
        item['shape_equal'] = bool(same_shape)
        if not same_shape and not (module.startswith('rpn') or module.startswith('roi')):
            require(False, 'Unexpected AHDR/backbone feature shape change: ' + name)
        if first.numel() == 0 or second.numel() == 0:
            item.update(empty_baseline=first.numel() == 0,
                        empty_modulated=second.numel() == 0,
                        baseline_elements=int(first.numel()),
                        modulated_elements=int(second.numel()))
            rows.append(item)
            continue
        if first.is_floating_point() or first.is_complex():
            # ROI tensors may be pooled/cropped to proposal coordinates (for
            # example 7x7), so their spatial axes are not image-grid axes.
            # Applying the padding mask there would silently discard valid
            # proposal content. Keep ROI summaries unmasked.
            image_grid_tensor = not module.startswith('roi')
            mask_a = (valid_mask(first, meta, padded_shape)
                      if image_grid_tensor and first.dim() == 4
                      and first.shape[0] == 1 else None)
            mask_b = (valid_mask(second, meta, padded_shape)
                      if image_grid_tensor and second.dim() == 4
                      and second.shape[0] == 1 else None)
            base_stats = core.tensor_moments(first.float(), mask_a, name + '/baseline')
            active_stats = core.tensor_moments(second.float(), mask_b, name + '/modulated')
            item.update(baseline_rms=base_stats['rms'],
                        modulated_rms=active_stats['rms'],
                        relative_rms_change=(active_stats['rms'] - base_stats['rms']) /
                        max(base_stats['rms'], core.EPS))
            if same_shape:
                delta = second.float() - first.float()
                mask = (valid_mask(delta, meta, padded_shape)
                        if delta.dim() == 4 and delta.shape[0] == 1 else None)
                delta_stats = core.tensor_moments(delta, mask, name + '/delta')
                item.update(delta_rms=delta_stats['rms'],
                            relative_delta_rms=delta_stats['rms'] /
                            max(base_stats['rms'], core.EPS))
            else:
                item['elementwise_delta'] = 'undefined_due_to_variable_proposal_or_roi_count'
        else:
            if same_shape:
                item.update(exact=torch.equal(first, second),
                            changed=int((first != second).sum().item()),
                            elements=int(first.numel()))
            else:
                item.update(exact=None, changed=None,
                            baseline_elements=int(first.numel()),
                            modulated_elements=int(second.numel()))
        rows.append(item)
    return rows


def propagation_pass(teacher, images, metas, targets, multiplier, meta,
                     sampling_reference=None):
    """Run propagation with native RPN predictions and optionally fixed D1 sampling."""
    observations = []
    with propagation_hooks(teacher) as events:
        with torch.no_grad():
            p6 = render(teacher, images, targets, multiplier, observations, meta)
            terms, sampling_state = detector_pass(
                teacher, images, metas, targets, p6, sampling_reference)
            losses = loss_numbers(terms)
    require(len(observations) == 2,
            'Propagation pass did not observe both late modulation steps')
    for required in ('ahdr.encoder', 'ahdr.local_attn.scale1',
                     'ahdr.cross_attn.scale1', 'ahdr.decoder',
                     'backbone', 'rpn', 'roi'):
        require(required in events and events[required],
                'Missing feature propagation boundary: ' + required)
    require(len(events['ahdr.encoder']) == 12
            and len(events['ahdr.cross_attn.scale1']) == 6
            and len(events['ahdr.decoder']) == 6,
            'Unexpected six-step AHDR invocation counts')
    return events, losses, observations, sampling_state


def gradient_audit(teacher, images, metas, targets, meta, stage):
    """Differentiate one loss through separate Step5/Step6 gate inputs and shared input."""
    gate = teacher.proj_norm.frequency_gate.coefficients
    original = gate.detach()
    step5 = original.clone().requires_grad_(True)
    step6 = original.clone().requires_grad_(True)
    shared = original.clone().requires_grad_(True)
    rng = rng_state()

    stage[0] = 'native V2 gradient-forward parity'
    restore_rng(rng)
    with torch.no_grad():
        native_p6 = render(teacher, images, targets, None, [], meta)
        native_terms = freq.detection(teacher, images, metas, targets, native_p6)
        native_losses = loss_numbers(native_terms)
    del native_terms, native_p6

    stage[0] = 'independent Step5/Step6 gradient forward'
    restore_rng(rng)
    with torch.enable_grad():
        p6 = render(teacher, images, targets, None, [], meta,
                    step_coefficients=(step5, step6))
        independent_terms = freq.detection(teacher, images, metas, targets, p6)
        independent_losses = loss_numbers(independent_terms)
        for key, value in native_losses.items():
            require(abs(independent_losses[key] - value) <=
                    1e-6 + 1e-5 * abs(value),
                    'Independent-gradient forward parity failed: ' + key)

        independent = {}
        names = a0.KEYS + ('total',)
        for index, name in enumerate(names):
            stage[0] = 'independent gradient ' + name
            if independent_terms[name].requires_grad:
                g5, g6 = torch.autograd.grad(
                    independent_terms[name], (step5, step6),
                    retain_graph=(index < len(names) - 1), allow_unused=True)
            else:
                g5, g6 = None, None
            independent[name] = (g5, g6)
    del independent_terms, p6

    stage[0] = 'shared Step5/Step6 gradient forward'
    restore_rng(rng)
    with torch.enable_grad():
        shared_p6 = render(teacher, images, targets, None, [], meta,
                           step_coefficients=(shared, shared))
        shared_terms = freq.detection(teacher, images, metas, targets, shared_p6)
        shared_losses = loss_numbers(shared_terms)
        for key, value in native_losses.items():
            require(abs(shared_losses[key] - value) <=
                    1e-6 + 1e-5 * abs(value),
                    'Shared-gradient forward parity failed: ' + key)
        rows = {}
        for index, name in enumerate(names):
            stage[0] = 'shared gradient ' + name
            if shared_terms[name].requires_grad:
                shared_grad, = torch.autograd.grad(
                    shared_terms[name], (shared,),
                    retain_graph=(index < len(names) - 1), allow_unused=True)
            else:
                shared_grad = None
            g5, g6 = independent[name]
            rows[name] = core.gradient_report(g5, g6, shared_grad)
            rows[name]['loss'] = shared_losses[name]
    del shared_terms, shared_p6, independent
    require(all(parameter.grad is None for parameter in teacher.parameters()),
            'Diagnostic gradient leaked into frozen model .grad buffers')
    return rows


def audit_checkpoint(arm, teacher, initial_lineage, config_hash, initial_digest):
    path = os.path.join('./debug/city_2_foggy', v2.Experiment.experiment,
                        arm, 'checkpoints', 'latest.pth')
    require(os.path.isfile(path), 'Missing checkpoint: ' + path)
    digest = a0.sha_file(path)
    state = torch.load(path, map_location='cpu')
    progress = core.checkpoint_progress(state)
    protocol = evaluation.load_gate(
        teacher, state, arm, initial_lineage, initial_digest)
    require(a0.sha_file(path) == digest, 'Checkpoint changed while reading: ' + arm)
    return dict(arm=arm, path=path, sha256=digest, progress=progress,
                protocol=protocol,
                gate_coefficients=state['model'][evaluation.GATE_KEY].detach().cpu().tolist())


def load_arm(cfg, arm, initial_state, lineage, config_hash, initial_digest):
    from detection.modeling.build import build_detectors

    model = build_detectors(cfg).eval()
    teacher = model.teacher
    a0.checked_state(teacher, initial_state['model'])
    require(a0.checksum(teacher) == lineage['initial_teacher_sha256'],
            'A0 initial teacher mismatch')
    record = audit_checkpoint(arm, teacher, lineage, config_hash, initial_digest)
    model.to(torch.device('cuda:0'))
    model.requires_grad_(False)
    require(all(not parameter.requires_grad and parameter.grad is None
                for parameter in model.parameters()), 'Model is not fully frozen')
    return model, record


def setup(args):
    for key in (a0.MP, a0.CHECKPOINT, a0.ATTENTION_CHECKPOINT, a0.AUDIT):
        require(os.environ.get(key, '0') == '0', 'Conflicting environment switch: ' + key)
    os.environ[a0.SWITCH] = '1'
    backend = a0.configure_numeric_backend(torch, True)
    a0.authorize()
    require(torch.cuda.device_count() == 1, 'Expose exactly one CUDA device')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.modeling.build import build_detectors
    from u3_a2_v2_preflight import validate_resize
    from torch.utils.data import DataLoader

    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    validate_resize(cfg.INPUT.TRANSFORMS_TEST)
    require(list(cfg.DATASETS.TRAINS) == [a0.SOURCE]
            and not cfg.MODEL.MASK_ON and cfg.MODEL.MODE.PJOTYPE == 'NBIAS',
            'Unexpected source/model configuration')
    for key in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR',
                'B2_OBJECT_AWARE', 'C2_STRUCTURE_GUIDANCE',
                'C3_DETECTION_BENEFIT', 'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        require(not getattr(cfg, key).ENABLED, 'Conflicting configuration: ' + key)

    config_hash = a0.sha_file(args.config_file)
    initial_path = os.path.join(a0.OUTPUT, 'a0_initial.pth')
    manifest_path = os.path.join(a0.OUTPUT, 'source_manifest.json')
    require(a0.sha_file(initial_path) == args.initial_sha256,
            'A0 initial checkpoint SHA256 mismatch')
    initial_state = torch.load(initial_path, map_location='cpu')
    initial_model = build_detectors(cfg).eval()
    lineage = evaluation.load_initial(
        initial_model.teacher, initial_state, config_hash)
    del initial_model
    manifest = read_json(manifest_path)
    require(lineage['manifest_sha256'] == a0.sha_file(manifest_path),
            'A0 source manifest SHA256 mismatch')
    train_ids = list(map(str, manifest['train_ids']))
    holdout_ids = list(map(str, manifest['holdout_ids']))
    require(train_ids and len(train_ids) == len(set(train_ids))
            and not set(train_ids).intersection(holdout_ids),
            'Invalid source train/holdout split')
    d1_manifest = read_json(D1_MANIFEST)
    d1_ids = list(map(str, d1_manifest.get('ids', [])))
    require(len(d1_ids) == 8,
            'D1 manifest must contain exactly eight fixed source IDs')
    require(set(d1_ids).issubset(set(manifest['train_ids'])),
            'D1 fixed IDs are not all in the approved source train manifest')
    selected, extra_ids = core.d1_anchored_cohort(
        train_ids, d1_ids, total=32, seed=0)

    loader = build_data_loaders(
        [a0.SOURCE], cfg.INPUT.TRANSFORMS_TEST, is_train=False,
        distributed=False, num_workers=0)[0]
    dataset = loader.dataset
    ids = list(map(str, dataset.ids))
    source = DATASETS[a0.SOURCE]
    require(dataset.dataset_name == a0.SOURCE and len(ids) == len(dataset)
            and len(ids) == len(set(ids)) and set(selected).issubset(set(ids))
            and a0.manifest(source['root'], source['split'], ids) == manifest,
            'Source dataset identity, split manifest or cohort mismatch')
    lookup = dict((value, index) for index, value in enumerate(ids))
    subset = DataLoader(
        dataset, batch_size=1,
        sampler=[lookup[value] for value in selected[:STAGES[args.stage]]],
        num_workers=0, collate_fn=loader.collate_fn,
        generator=torch.Generator().manual_seed(0))
    return cfg, initial_state, lineage, config_hash, backend, manifest, selected, subset, d1_ids, extra_ids


def run(args, root):
    cfg, initial_state, lineage, config_hash, backend, manifest, selected, loader, d1_ids, extra_ids = setup(args)
    initial_digest = args.initial_sha256
    provenance = dict(
        experiment='U3-A2-V2-D0', stage=args.stage, source=a0.SOURCE,
        config_sha256=config_hash, initial_sha256=initial_digest,
        initial_teacher_sha256=lineage['initial_teacher_sha256'],
        backend=backend, seed=0, cohort_seed=0, selected_ids=selected[:STAGES[args.stage]],
        d1_manifest_path=D1_MANIFEST,
        d1_manifest_sha256=a0.sha_file(D1_MANIFEST),
        d1_fixed_ids=d1_ids,
        additional_source_ids=extra_ids,
        source_manifest_sha256=a0.sha_file(os.path.join(a0.OUTPUT, 'source_manifest.json')),
        diagnostic_protocol='checkpoint audit + native modulation + paired propagation + Step5/6 gradient decomposition + Joint paired loss sweep',
        git_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip())
    write_json(os.path.join(root, 'provenance.json'), provenance)
    write_json(os.path.join(root, 'sample_manifest.json'),
               dict(seed=0, source=a0.SOURCE, selected=selected[:STAGES[args.stage]],
                    d1_fixed_ids=d1_ids,
                    additional_source_ids=extra_ids,
                    fixed_sampling_ids=selected[:min(8, STAGES[args.stage])],
                    fixed_sampling_protocol='D1 pilot02 first eight IDs in recorded order'))

    checkpoint_records = {}
    modulation_rows = []
    propagation_rows = []
    gradient_rows = []
    scale_rows = []
    stage = ['checkpoint_audit']
    try:
        # Load one detector at a time: retaining four frozen detector copies on
        # the single visible GPU would needlessly multiply peak memory.
        for arm in v2.MODES:
            stage[0] = 'checkpoint audit ' + arm
            model, record = load_arm(
                cfg, arm, initial_state, lineage, config_hash, initial_digest)
            checkpoint_records[arm] = record
            for index, batch in enumerate(loader):
                images, metas, targets = batch[:3]
                meta = metas[0]
                require(str(meta['img_info']['id']) == selected[index]
                        and len(targets) == len(metas) == 1
                        and not meta.get('flip', False)
                        and meta['img_norm']['to_01']
                        and list(meta['img_norm']['mean']) == [.5] * 3
                        and list(meta['img_norm']['std']) == [.5] * 3
                        and images.dtype == torch.float32,
                        'Unexpected source sample or transform')
                images = images.to('cuda:0')
                targets = [target.to('cuda:0') for target in targets]
                teacher = model.teacher
                stage[0] = 'feature propagation ' + arm + ' ' + selected[index]
                # Preserve the untouched batch metadata as the common source.
                # ROI/RPN may mutate img_meta in-place, so each paired pass receives
                # a deep, storage-independent copy made before either pass starts.
                baseline_metas = core.clone_metadata(metas)
                active_metas = core.clone_metadata(metas)
                baseline_meta = baseline_metas[0]
                active_meta = active_metas[0]
                paired_rng = rng_state()
                restore_rng(paired_rng)
                baseline_events, baseline_losses, _, baseline_sampling = propagation_pass(
                    teacher, images, baseline_metas, targets, 0, baseline_meta)
                restore_rng(paired_rng)
                active_events, active_losses, observations, active_sampling = propagation_pass(
                    teacher, images, active_metas, targets, None, active_meta,
                    sampling_reference=baseline_sampling)
                propagation = compare_propagation(
                    baseline_events, active_events, meta, images.shape[-2:])
                fixed_sampling = dict(
                    rpn_match_equal=torch.equal(
                        baseline_sampling['rpn_match'], active_sampling['rpn_match']),
                    rpn_labels_equal=torch.equal(
                        baseline_sampling['rpn_labels'], active_sampling['rpn_labels']),
                    rpn_samples_equal=core.tree_equal(
                        baseline_sampling['rpn_samples'], active_sampling['rpn_samples']),
                    roi_match_equal=torch.equal(
                        baseline_sampling['roi_match'], active_sampling['roi_match']),
                    roi_labels_equal=torch.equal(
                        baseline_sampling['roi_labels'], active_sampling['roi_labels']),
                    roi_samples_equal=core.tree_equal(
                        baseline_sampling['roi_samples'], active_sampling['roi_samples']))
                require(all(fixed_sampling.values()),
                        'Feature propagation fixed-sampling replay mismatch')
                propagation_rows.append(dict(
                    id=selected[index], arm=arm, tensors=propagation,
                    baseline_losses=baseline_losses, modulated_losses=active_losses,
                    loss_delta=dict((key, active_losses[key] - baseline_losses[key])
                                    for key in baseline_losses),
                    fixed_sampling=fixed_sampling))
                for step_index, item in enumerate(observations):
                    modulation_rows.append(dict(
                        id=selected[index], arm=arm, step=step_index + 5,
                        metrics=item))
                if index < 8:
                    stage[0] = 'Step5/Step6 gradient decomposition ' + arm + ' ' + selected[index]
                    gradients = gradient_audit(
                        teacher, images, metas, targets, meta, stage)
                    gradient_rows.append(dict(
                        id=selected[index], arm=arm, metrics=gradients))
                require(a0.checksum(teacher, evaluation.GATE_PREFIX) ==
                        lineage['initial_teacher_sha256'],
                        'Frozen teacher changed during ' + arm)
                del images, targets, baseline_events, active_events, baseline_sampling, active_sampling
                if (index + 1) % 2 == 0:
                    write_json(os.path.join(root, 'modulation_metrics.json'), modulation_rows)
                    write_json(os.path.join(root, 'feature_propagation_metrics.json'),
                               propagation_rows)
                    write_json(os.path.join(root, 'gradient_decomposition_metrics.json'),
                               gradient_rows)
            del teacher
            del model
            torch.cuda.empty_cache()

        expected_images = len(selected[:STAGES[args.stage]])
        require(len(propagation_rows) == expected_images * len(v2.MODES),
                'Incomplete four-arm feature propagation cohort')
        require(len(modulation_rows) == expected_images * len(v2.MODES) * 2,
                'Incomplete Step5/Step6 modulation cohort')
        require(len(gradient_rows) == min(8, expected_images) * len(v2.MODES),
                'Incomplete four-arm independent-gradient cohort')
        write_json(os.path.join(root, 'checkpoint_audit.json'), checkpoint_records)
        write_json(os.path.join(root, 'modulation_metrics.json'), modulation_rows)
        write_json(os.path.join(root, 'feature_propagation_metrics.json'), propagation_rows)
        write_json(os.path.join(root, 'gradient_decomposition_metrics.json'), gradient_rows)

        # Joint scale sweep reuses the first eight deterministic source IDs,
        # matching the established D1 fixed-sampling cohort size.
        stage[0] = 'load Joint for scale sweep'
        model, joint_record = load_arm(
            cfg, 'joint', initial_state, lineage, config_hash, initial_digest)
        teacher = model.teacher
        for index, batch in enumerate(loader):
            if index >= min(8, STAGES[args.stage]):
                break
            images, metas, targets = batch[:3]
            meta = metas[0]
            require(str(meta['img_info']['id']) == selected[index]
                    and len(targets) == len(metas) == 1
                    and not meta.get('flip', False)
                    and meta['img_norm']['to_01']
                    and list(meta['img_norm']['mean']) == [.5] * 3
                    and list(meta['img_norm']['std']) == [.5] * 3,
                    'Unexpected fixed-sampling source sample')
            images = images.to('cuda:0')
            targets = [target.to('cuda:0') for target in targets]
            stage[0] = 'Joint multiplier sweep ' + selected[index]
            rng = rng_state()
            with torch.no_grad():
                a0_p6 = teacher.dist_prog(
                    teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]
                zero_observations = []
                zero_p6 = render(teacher, images, targets, 0, zero_observations, meta)
            require(torch.allclose(a0_p6, zero_p6, atol=1e-6, rtol=1e-5),
                    'k=0 does not match A0 forward')
            with torch.no_grad():
                restore_rng(rng)
                base_terms, reference = detector_pass(
                    teacher, images, metas, targets, zero_p6)
                base_losses = loss_numbers(base_terms)
            for multiplier in FACTORS:
                restore_rng(rng)
                observations = []
                with torch.no_grad():
                    p6 = render(teacher, images, targets, multiplier, observations, meta)
                    native_terms, native_state = detector_pass(
                        teacher, images, metas, targets, p6)
                    native_losses = loss_numbers(native_terms)
                    restore_rng(rng)
                    fixed_terms, fixed_state = detector_pass(
                        teacher, images, metas, targets, p6, reference)
                    fixed_losses = loss_numbers(fixed_terms)
                if multiplier == 1:
                    native_observations = []
                    restore_rng(rng)
                    with torch.no_grad():
                        native_p6 = render(teacher, images, targets, None, native_observations, meta)
                    require(torch.allclose(p6, native_p6, atol=1e-6, rtol=1e-5),
                            'k=1 differs from native V2 forward')
                    del native_p6
                replay = dict(
                    rpn_match_equal=torch.equal(
                        reference['rpn_match'], fixed_state['rpn_match']),
                    roi_match_equal=torch.equal(
                        reference['roi_match'], fixed_state['roi_match']),
                    rpn_labels_equal=torch.equal(
                        reference['rpn_labels'], fixed_state['rpn_labels']),
                    roi_labels_equal=torch.equal(
                        reference['roi_labels'], fixed_state['roi_labels']),
                    rpn_samples_equal=core.tree_equal(
                        reference['rpn_samples'], fixed_state['rpn_samples']),
                    roi_samples_equal=core.tree_equal(
                        reference['roi_samples'], fixed_state['roi_samples']),
                    roi_inputs_equal=core.tree_equal(
                        reference['roi_inputs'][:3], fixed_state['roi_inputs'][:3]))
                require(all(replay.values()),
                        'Joint multiplier fixed-sampling replay mismatch')
                scale_rows.append(dict(
                    id=selected[index], multiplier=multiplier,
                    native=native_losses, fixed=fixed_losses,
                    native_delta=dict((key, native_losses[key] - base_losses[key])
                                      for key in base_losses),
                    fixed_delta=dict((key, fixed_losses[key] - base_losses[key])
                                     for key in base_losses),
                    sampling_changes=changes(reference, native_state),
                    fixed_sampling_replay=replay,
                    modulation=observations))
                del p6, native_terms, fixed_terms
            del a0_p6, zero_p6, base_terms, images, targets
            write_json(os.path.join(root, 'scale_sweep_metrics.json'), scale_rows)

        require(a0.checksum(teacher, evaluation.GATE_PREFIX) ==
                lineage['initial_teacher_sha256'],
                'Joint frozen teacher changed during scale sweep')
        write_json(os.path.join(root, 'scale_sweep_metrics.json'), scale_rows)
        del teacher
        del model
        torch.cuda.empty_cache()
        summary = dict(
            stage=args.stage, samples=len(selected[:STAGES[args.stage]]),
            d1_fixed_sample_count=8,
            additional_source_sample_count=max(0, len(selected[:STAGES[args.stage]]) - 8),
            modulation_rows=len(modulation_rows), propagation_rows=len(propagation_rows),
            gradient_rows=len(gradient_rows), scale_rows=len(scale_rows),
            scale_sweep_sample_count=min(8, STAGES[args.stage]),
            arms=list(v2.MODES), multipliers=list(FACTORS),
            scientific_support='UNASSESSED',
            engineering_status='PARTIAL_NOT_ACCEPTED',
            not_implemented=[
                'complete engineering acceptance and required output-file/metric manifest checks',
                'runtime validation in the repository Python 3.6 / PyTorch 1.9.1 / CUDA environment'])
        write_json(os.path.join(root, 'summary.json'), summary)
        with open(os.path.join(root, 'summary.txt'), 'w') as stream:
            stream.write(json.dumps(summary, sort_keys=True, indent=2) + '\n')
        write_json(os.path.join(root, 'engineering_pass.json'),
                   dict(status='NOT_ACCEPTED', reason='Full formal D0 parity, manifest and acceptance checks remain incomplete'))
    except Exception as exc:
        write_json(os.path.join(root, 'failure.json'),
                   dict(stage=stage[0], error=str(exc)))
        raise
    finally:
        if 'teacher' in locals():
            del teacher
        if 'model' in locals():
            del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=sorted(STAGES), required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--initial-sha256', required=True)
    args = parser.parse_args()
    require(re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) is not None,
            'Invalid run ID')
    require(re.fullmatch(r'[0-9a-f]{64}', args.initial_sha256) is not None,
            'Invalid initial SHA256')
    root = core.create_run_directory(ROOT, args.run_id)
    run(args, root)


if __name__ == '__main__':
    main()
