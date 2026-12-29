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
            logits=core.tensor_stats(result['logits'], mask, 'gate_logits'),
            tanh_logits=core.tensor_stats(result['tanh_logits'], mask, 'tanh_logits'),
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


def render(teacher, images, targets, multiplier, observations, meta=None):
    from detection.modeling.HDR.OURS.OHDR import box_blur

    def run():
        return teacher.dist_prog(
            teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]

    with scaled_blend(multiplier, observations, meta, images.shape[-2:]):
        return v2.late_render(teacher.proj_norm, run, box_blur)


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
    height, width = map(int, meta['img_shape'][:2])
    padded_h, padded_w = map(int, padded_shape)
    h, w = feature.shape[-2:]
    valid_h = int(math.ceil(float(height) * h / padded_h))
    valid_w = int(math.ceil(float(width) * w / padded_w))
    mask = torch.zeros((1, 1, h, w), dtype=torch.bool, device=feature.device)
    mask[:, :, :valid_h, :valid_w] = True
    return mask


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
    selected = random.Random(0).sample(sorted(train_ids), 32)
    require(len(selected) == len(set(selected)) == 32,
            'Invalid deterministic source cohort')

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
    return cfg, initial_state, lineage, config_hash, backend, manifest, selected, subset


def run(args, root):
    cfg, initial_state, lineage, config_hash, backend, manifest, selected, loader = setup(args)
    initial_digest = args.initial_sha256
    provenance = dict(
        experiment='U3-A2-V2-D0', stage=args.stage, source=a0.SOURCE,
        config_sha256=config_hash, initial_sha256=initial_digest,
        initial_teacher_sha256=lineage['initial_teacher_sha256'],
        backend=backend, seed=0, cohort_seed=0, selected_ids=selected[:STAGES[args.stage]],
        source_manifest_sha256=a0.sha_file(os.path.join(a0.OUTPUT, 'source_manifest.json')),
        diagnostic_protocol='checkpoint audit + Step5/6 modulation + Joint paired loss sweep',
        git_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip())
    write_json(os.path.join(root, 'provenance.json'), provenance)
    write_json(os.path.join(root, 'sample_manifest.json'),
               dict(seed=0, source=a0.SOURCE, selected=selected[:STAGES[args.stage]],
                    fixed_sampling_ids=selected[:min(8, STAGES[args.stage])]))

    checkpoint_records = {}
    modulation_rows = []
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
                stage[0] = 'modulation ' + arm + ' ' + selected[index]
                observations = []
                with torch.no_grad():
                    p6 = render(model.teacher, images, targets, None, observations, meta)
                require(len(observations) == 2,
                        'Expected exactly Step5 and Step6 modulation observations')
                for step_index, item in enumerate(observations):
                    modulation_rows.append(dict(
                        id=selected[index], arm=arm, step=step_index + 5,
                        metrics=item))
                require(a0.checksum(model.teacher, evaluation.GATE_PREFIX) ==
                        lineage['initial_teacher_sha256'],
                        'Frozen teacher changed during ' + arm)
                del images, targets, p6
                if (index + 1) % 2 == 0:
                    write_json(os.path.join(root, 'modulation_metrics.json'), modulation_rows)
            del model
            torch.cuda.empty_cache()

        write_json(os.path.join(root, 'checkpoint_audit.json'), checkpoint_records)
        write_json(os.path.join(root, 'modulation_metrics.json'), modulation_rows)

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
                scale_rows.append(dict(
                    id=selected[index], multiplier=multiplier,
                    native=native_losses, fixed=fixed_losses,
                    native_delta=dict((key, native_losses[key] - base_losses[key])
                                      for key in base_losses),
                    fixed_delta=dict((key, fixed_losses[key] - base_losses[key])
                                     for key in base_losses),
                    sampling_changes=changes(reference, native_state),
                    fixed_sampling_replay=dict(
                        rpn_match_equal=torch.equal(
                            reference['rpn_match'], fixed_state['rpn_match']),
                        roi_match_equal=torch.equal(
                            reference['roi_match'], fixed_state['roi_match']),
                        rpn_labels_equal=torch.equal(
                            reference['rpn_labels'], fixed_state['rpn_labels']),
                        roi_labels_equal=torch.equal(
                            reference['roi_labels'], fixed_state['roi_labels'])),
                    modulation=observations))
                del p6, native_terms, fixed_terms
            del a0_p6, zero_p6, base_terms, images, targets
            write_json(os.path.join(root, 'scale_sweep_metrics.json'), scale_rows)

        require(a0.checksum(teacher, evaluation.GATE_PREFIX) ==
                lineage['initial_teacher_sha256'],
                'Joint frozen teacher changed during scale sweep')
        write_json(os.path.join(root, 'scale_sweep_metrics.json'), scale_rows)
        del model
        torch.cuda.empty_cache()
        summary = dict(
            stage=args.stage, samples=len(selected[:STAGES[args.stage]]),
            modulation_rows=len(modulation_rows), scale_rows=len(scale_rows),
            arms=list(v2.MODES), multipliers=list(FACTORS),
            scientific_support='UNASSESSED',
            engineering_status='PARTIAL_NOT_ACCEPTED',
            not_implemented=[
                'feature propagation hooks from Scale1 through Step5/Step6, Backbone/FPN, RPN and ROI',
                'independent Step5/Step6 coefficient-gradient decomposition',
                'full 32-image multiplier sweep (the current sweep is the first eight fixed-gradient images)',
                'full source cohort and fixed-sampling manifest parity with an approved D1 run'])
        write_json(os.path.join(root, 'summary.json'), summary)
        with open(os.path.join(root, 'summary.txt'), 'w') as stream:
            stream.write(json.dumps(summary, sort_keys=True, indent=2) + '\n')
        write_json(os.path.join(root, 'engineering_pass.json'),
                   dict(status='NOT_ACCEPTED', reason='Propagation and gradient audits remain unimplemented'))
    except Exception as exc:
        write_json(os.path.join(root, 'failure.json'),
                   dict(stage=stage[0], error=str(exc)))
        raise
    finally:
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
