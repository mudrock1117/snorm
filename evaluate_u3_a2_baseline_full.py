"""U1 identity-only full Fog/Night inference and audited error analysis."""
import argparse
import json
import os
import re
import subprocess
import sys

from analyze_u3_a2_baseline_errors import DOMAINS, sha256_file, write_json
import u3_a2_baseline_error_analysis as core


DEFAULT_CONFIG = (
    'configs/dbias/city_2_foggy/'
    'domain_det_s0_moe_bn_color_train800_test800.yaml')
DEFAULT_CHECKPOINT = (
    'debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth')

ROOT = 'debug/city_2_foggy/U3_AHDR_FogNight_ErrorAnalysis'
SETTINGS = {
    'SNORM_EXPERIMENT': 'ASAN_A0', 'SNORM_INPUT_NORMALIZER': 'identity',
    'SNORM_STEPS': '6', 'SNORM_RES_W': '0.6', 'SNORM_STEP6_SRC': '5',
    'SNORM_EMA': '0.85', 'SNORM_ABLATION': 'full', 'SNORM_KERNEL_MODE': 'default',
}


def verify_identity(manifest, checkpoint, config):
    if os.path.basename(checkpoint) != os.path.basename(DEFAULT_CHECKPOINT):
        raise RuntimeError('Expected the U1 A5-0 epoch 01 filename')
    if manifest.get('baseline') != 'U1_AHDR_ONLY' or manifest.get('settings') != SETTINGS:
        raise RuntimeError('Unverified U1 identity or six-step configuration')
    for key, path in [('checkpoint', checkpoint), ('config', config)]:
        expected = manifest.get(key + '_sha256', '')
        if not re.fullmatch('[0-9a-f]{64}', expected) or sha256_file(path) != expected:
            raise RuntimeError('Missing or mismatched trusted SHA256: ' + key)


def verify_cache(directory, provenance, identity):
    if provenance.get('identity') != identity or provenance.get('status') != 'U1_EVALUATED':
        raise RuntimeError('Not a completed U1 evaluation for this checkpoint/config')
    for alias, name in DOMAINS:
        path = os.path.join(directory, 'predictions', 'u1_' + name + '_predictions.pkl')
        info = provenance['domains'][alias]
        if info['dataset_name'] != name or sha256_file(path) != info['prediction_sha256']:
            raise RuntimeError('Prediction cache provenance mismatch: ' + name)


def new_run(root, run_id):
    if not re.fullmatch('[a-zA-Z0-9_-]+', run_id):
        raise ValueError('Unsafe run ID')
    directory = os.path.join(root, run_id)
    os.makedirs(directory, exist_ok=False)
    return directory


def load_u1(teacher, checkpoint, a0):
    norm = teacher.proj_norm
    if (norm._input_normalizer != 'identity' or norm.asan is not None
            or norm._d4_enabled or hasattr(norm, 'frequency_gate')):
        raise RuntimeError('Expected U1 identity without ASAN, D4 or frequency gate')
    if not checkpoint.get('a5_detector_refinement') or checkpoint.get(
            'a5_experiment') != 'ASAN_A5_DET_REFINE':
        raise RuntimeError('Expected A5-0 only')
    teacher_state = {}
    excluded = []
    for key, tensor in checkpoint['model'].items():
        name = key[7:] if key.startswith('module.') else key
        if not name.startswith('teacher.'):
            continue
        name = name[len('teacher.'):]
        if name.startswith('proj_norm.asan.'):
            excluded.append(name)
            continue
        if name in teacher_state:
            raise RuntimeError('Duplicate teacher key: ' + name)
        teacher_state[name] = tensor
    for prefix in ('backbone_0.', 'backbone_1.', 'backbone_2.', 'backbone_3.',
                   'rpn_norm.', 'box_head_norm.', 'proj_norm.render_net.'):
        if not any(key.startswith(prefix) for key in teacher_state):
            raise RuntimeError('Missing A5-0 component: ' + prefix)
    a0.checked_state(teacher, teacher_state)
    return dict(teacher_sha256=a0.checksum(teacher), renderer_sha256=a0.checksum(norm.render_net),
                excluded_asan_keys=excluded, asan_loaded=False, teacher_keys=len(teacher_state))


def torch_ready_for_u1():
    return (os.environ.get('WORLD_SIZE', '1') == '1'
            and os.environ.get('RANK', '0') == '0'
            and os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit())


def infer(args, directory, identity):
    import eval_u3_a0_detection as g2
    import train_u3_a0_detection_finetune as a0
    if a0.SETTINGS != SETTINGS or any(k.startswith(('SNORM_', '_SNORM_')) for k in os.environ):
        raise RuntimeError('Use a clean environment with the audited U1 settings')
    if not torch_ready_for_u1():
        raise RuntimeError('One process and PCI-visible evaluation device required')
    g2.authorize()
    import torch
    backend = a0.configure_numeric_backend(torch, True)
    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.engine import eval as engine
    from detection.modeling.build import build_detectors

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose one GPU only')
    cfg.merge_from_file(args.config_file)
    # U1's two test-only commands override just TESTS. No other YAML overrides.
    cfg.merge_from_list(['DATASETS.TESTS', repr(list(g2.DOMAINS))])
    cfg.freeze()
    if tuple(cfg.DATASETS.TESTS) != g2.DOMAINS or 'voc' not in cfg.TEST.EVAL_TYPES or cfg.MODEL.MASK_ON:
        raise RuntimeError('Expected the complete U1 VOC test protocol')
    for key in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        if getattr(cfg, key).ENABLED:
            raise RuntimeError('Conflicting experiment: ' + key)
    print('[U1] identity, ASAN absent, authorized settings:', SETTINGS, flush=True)
    torch.manual_seed(0)
    model = build_detectors(cfg).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    audit = load_u1(model.teacher, checkpoint, a0)
    del checkpoint
    verify_identity(identity, args.checkpoint, args.config_file)
    audit.update(identity=identity, checkpoint=os.path.abspath(args.checkpoint),
                 settings=dict(SETTINGS), renderer='teacher.proj_norm.render_net',
                 input_normalizer=model.teacher.proj_norm._input_normalizer, checkpoint_sha256=sha256_file(args.checkpoint),
                 config_sha256=sha256_file(args.config_file), asan_checkpoint=None)
    write_json(os.path.join(directory, 'checkpoint_audit.json'), audit)
    device = torch.device('cuda:0')
    model.to(device).eval().requires_grad_(False)
    loaders = build_data_loaders(list(g2.DOMAINS), transforms=cfg.INPUT.TRANSFORMS_TEST,
                                 is_train=False, distributed=False, num_workers=0)
    if tuple(x.dataset.dataset_name for x in loaders) != g2.DOMAINS:
        raise RuntimeError('Wrong loader order')
    dumps = os.path.abspath(os.path.join(directory, 'predictions'))
    os.makedirs(dumps)
    os.environ.update(SNORM_DUMP_EVAL_PREDICTIONS='1',
                      SNORM_DUMP_EVAL_PREDICTIONS_DIR=dumps,
                      SNORM_DUMP_EVAL_PREDICTIONS_TAG='u1')
    domains = {}
    for loader in loaders:
        core.check_classes(loader.dataset)
        core.ids_digest(loader.dataset.ids)
    for (alias, name), loader in zip(DOMAINS, loaders):
        dataset = loader.dataset
        if len(dataset.ids) != len(dataset):
            raise RuntimeError('Invalid split IDs')
        record = dict(DATASETS[name])
        if not os.path.isdir(record['root']):
            raise RuntimeError('Missing registered dataset root: ' + record['root'])
        if record['split'] != ('train' if alias == 'fog' else 'test'):
            raise RuntimeError('Unexpected split: ' + name)
        print('[U1]', name, record, len(dataset), flush=True)
        with torch.no_grad():
            result = g2.evaluate_domain(engine, model, loader, device, directory)
        if a0.checksum(model.teacher) != audit['teacher_sha256']:
            raise RuntimeError('Teacher state changed')
        path = os.path.join(dumps, 'u1_' + name + '_predictions.pkl')
        domains[alias] = dict(dataset_name=name, registration=record, voc=result,
                              ids_sha256=core.ids_digest(dataset.ids),
                              prediction_sha256=sha256_file(path))
    verify_identity(identity, args.checkpoint, args.config_file)
    return dict(status='U1_EVALUATED', identity=identity, domains=domains,
                checkpoint_audit_sha256=sha256_file(os.path.join(directory, 'checkpoint_audit.json')),
                git_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip(),
                backend=backend, config=cfg.dump(), gpu=torch.cuda.get_device_name(0),
                command=sys.argv, training=False, external_asan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--manifest', required=True, help='Independently verified U1 reference JSON')
    parser.add_argument('--config-file', default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', default=ROOT)
    parser.add_argument('--confirm-full-eval', action='store_true')
    args = parser.parse_args()
    with open(args.manifest) as stream:
        identity = json.load(stream)
    verify_identity(identity, args.checkpoint, args.config_file)
    if not args.confirm_full_eval:
        parser.error('Explicit --confirm-full-eval required after checking U1 artifacts')
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']).strip():
        raise RuntimeError('Use a clean, committed source checkout')
    directory = new_run(args.output_root, args.run_id)
    from contextlib import redirect_stderr, redirect_stdout
    import traceback
    with open(os.path.join(directory, 'evaluation.log'), 'x', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                provenance = infer(args, directory, identity)
                provenance['manifest_sha256'] = sha256_file(args.manifest)
                provenance['run_id'] = args.run_id
                verify_cache(directory, provenance, identity)
                write_json(os.path.join(directory, 'provenance.json'), provenance)
            except Exception:
                traceback.print_exc()
                raise
    # Release all GPU allocations before the full-resolution CPU pass.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.execv(sys.executable, [sys.executable, 'analyze_u3_a2_baseline_errors.py',
                             '--run-dir', directory, '--config-file', args.config_file,
                             '--checkpoint', args.checkpoint, '--manifest', args.manifest])


if __name__ == '__main__':
    main()
