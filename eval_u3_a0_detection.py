"""Fixed U3-A0 G2 paired evaluation. Execute once per arm in separate processes."""
import argparse
import json
import math
import os
import re
import subprocess
import sys

from train_u3_a0_detection_finetune import (
    OUTPUT, SETTINGS, checked_state, checksum, configure_numeric_backend,
    sha_file, write_json,
)

DOMAINS = ('bdd_daytime_fog_test', 'bdd_night_sun_test')
CLASSES = ('bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck')
ARMS = {'baseline': ('a0_initial.pth', 0), 'u3_a0': ('a0_source_best.pth', 100)}
PREFIX = 'proj_norm.render_net.'
ROOT = os.path.join(OUTPUT, 'g2_eval')


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read_json(path):
    with open(path) as stream:
        return json.load(stream)


def authorize():
    for key, value in os.environ.items():
        if key.startswith(('SNORM_', '_SNORM_')) and key not in SETTINGS:
            require(value in ('', '0'), 'Conflicting G2 switch: ' + key)
    for name, value in SETTINGS.items():
        require(os.environ.get(name, value) == value, 'Unexpected setting: ' + name)
        os.environ[name] = value
    os.environ['_SNORM_INPUT_NORMALIZER_IDENTITY_ALLOWED'] = '1'
    require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'Single process required')


def audit_pair(torch, teacher, selected, config_hash):
    renderer = teacher.proj_norm.render_net
    require(teacher.proj_norm.asan is None, 'ASAN must be absent')
    source = read_json(os.path.join(OUTPUT, 'source_ap_100.json'))
    require(source['step'] == 100 and math.isfinite(source['mAP']),
            'Invalid source validation record')
    provenance = source['provenance']
    require(provenance['config_sha256'] == config_hash, 'G1 config SHA mismatch')
    hashes = {}
    reference = None
    active = [name for name, _ in renderer.named_parameters()
              if not name.startswith(('scale_interact.', 'input_branch.'))]
    require(active, 'Missing active renderer parameters')
    # Load the requested arm last, so inference uses the audited teacher directly.
    for arm in (('u3_a0', 'baseline') if selected == 'baseline'
                else ('baseline', 'u3_a0')):
        filename, step = ARMS[arm]
        path = os.path.join(OUTPUT, filename)
        digest = sha_file(path)
        state = torch.load(path, map_location='cpu')
        require(state['step'] == step and state['provenance'] == provenance,
                'Wrong step or provenance: ' + arm)
        require(sha_file(path) == digest, 'Checkpoint changed while reading')
        if arm == 'u3_a0':
            require(state['best'] == source['mAP'], 'Source best score mismatch')
        for name, tensor in state['model'].items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
                raise RuntimeError('Non-finite teacher tensor: ' + name)
        checked_state(teacher, state['model'])
        require(set(state['ahdr']) == set(renderer.state_dict()), 'Renderer key mismatch')
        for name, tensor in renderer.state_dict().items():
            other = state['ahdr'][name]
            require(other.dtype == tensor.dtype and other.shape == tensor.shape
                    and torch.equal(other, tensor), 'Renderer duplicate mismatch: ' + name)
        hashes[arm] = dict(filename=filename, step=step, best=state['best'],
                           sha256=digest, teacher=checksum(teacher),
                           renderer=checksum(renderer), frozen=checksum(teacher, PREFIX))
        if arm == 'baseline':
            require(hashes[arm]['teacher'] == provenance['initial_teacher_sha256'],
                    'Initial teacher checksum mismatch')
        current = renderer.state_dict()
        if reference is None:
            reference = dict((name, value.clone()) for name, value in current.items())
        else:
            changed = [name for name in current if not torch.equal(
                current[name], reference[name])]
            require(changed and set(changed).issubset(active),
                    'Expected differences only in active AHDR parameters')
        del state
    require(hashes['baseline']['frozen'] == hashes['u3_a0']['frozen'],
            'Frozen detector parameters or buffers differ')
    return dict(checkpoints=hashes, changed_active_keys=sorted(changed),
                training_provenance=provenance, source_best=source['mAP'])


def evaluate_domain(engine, model, loader, device, directory):
    # Capture the original evaluator's full precision arrays before TXT rounding.
    voc = sys.modules[engine.voc_evaluation.__module__]
    original = voc.eval_detection_voc
    captured = []

    def record(*args, **kwargs):
        require(kwargs.get('iou_thresh') == 0.5 and kwargs.get('use_07_metric') is False,
                'Unexpected VOC evaluation protocol')
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    dataset = loader.dataset
    voc.eval_detection_voc = record
    try:
        metrics = engine.evaluation(model, [loader], device, types=('voc',),
                                    output_dir=directory)[dataset.dataset_name]
    finally:
        voc.eval_detection_voc = original
    require(len(captured) == 1, 'Expected exactly one formal VOC result')
    arrays = captured[0]
    classes = {}
    for index, (ap, recall) in enumerate(zip(arrays['ap'], arrays['recall'])):
        if not index or index >= len(dataset.IS_USE) or not dataset.IS_USE[index]:
            continue
        maximum = (float(max(recall)) if ap != 0 and recall is not None
                   and hasattr(recall, '__len__') and len(recall) else 0.0)
        category = str(dataset.CLASSES[index])
        category = {'bicycle': 'bike', 'motorcycle': 'motor'}.get(category, category)
        classes[category] = dict(
            AP=float(ap) if math.isfinite(float(ap)) else None, Recall=maximum)
    require(set(classes) == set(CLASSES), 'Unexpected VOC class set: ' + str(classes))
    require(all(math.isfinite(float(metrics[key])) for key in ('mAP', 'mREC')),
            'Invalid VOC aggregate')
    return dict(mAP=float(metrics['mAP']), mREC=float(metrics['mREC']),
                per_class=classes, images=len(dataset))


def summarize(root):
    base, tuned = [read_json(os.path.join(root, arm, 'results.json'))
                   for arm in ('baseline', 'u3_a0')]
    require(base['arm'] == 'baseline' and tuned['arm'] == 'u3_a0'
            and base['protocol'] == tuned['protocol'], 'Unpaired G2 results')
    delta = {}
    for domain in DOMAINS:
        left, right = base['datasets'][domain], tuned['datasets'][domain]
        require(left['images'] == right['images'], 'Dataset size changed')
        delta[domain] = dict(mAP=right['mAP'] - left['mAP'],
                             mREC=right['mREC'] - left['mREC'])
    for key in ('mean_mAP', 'sum_mAP'):
        delta[key] = tuned[key] - base[key]
    result = dict(baseline=base, u3_a0=tuned, absolute_delta=delta)
    with open(os.path.join(root, 'summary.json'), 'x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(result, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['baseline', 'u3_a0', 'summary'], required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file')
    args = parser.parse_args()
    require(re.fullmatch(r'[a-zA-Z0-9_-]+', args.run_id), 'Invalid run ID')
    root = os.path.join(ROOT, args.run_id)
    if args.arm == 'summary':
        summarize(root)
        return
    authorize()
    import torch
    backend = configure_numeric_backend(torch, True)
    from detection.config import cfg
    from detection.data.build import build_data_loaders
    from detection.engine import eval as engine
    from detection.modeling.build import build_detectors

    require(torch.cuda.device_count() == 1, 'Expose exactly one GPU')
    config = args.config_file
    if not config:
        expected = read_json(os.path.join(OUTPUT, 'source_ap_100.json'))[
            'provenance']['config_sha256']
        files = subprocess.check_output(
            ['git', 'ls-files', 'configs/*800*800*.yaml']).decode('utf-8').splitlines()
        matches = [path for path in files if sha_file(path) == expected]
        require(len(matches) == 1, 'Specify the original G1 YAML with --config-file')
        config = matches[0]
    cfg.merge_from_file(config)
    cfg.freeze()
    require(tuple(cfg.DATASETS.TESTS) == DOMAINS and 'voc' in cfg.TEST.EVAL_TYPES
            and not cfg.MODEL.MASK_ON, 'Unexpected G2 dataset or evaluation protocol')
    for name in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                 'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                 'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        require(not getattr(cfg, name).ENABLED, 'Conflicting config: ' + name)
    torch.manual_seed(0)
    model = build_detectors(cfg).eval()
    pair = audit_pair(torch, model.teacher, args.arm, sha_file(config))
    protocol = dict(pair, git_sha=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD']).decode('ascii').strip(),
        backend=backend, settings=SETTINGS, config=cfg.dump(),
        dataset_names=list(DOMAINS), classes=list(CLASSES),
        iou_thresh=0.5, use_07_metric=False)
    directory = os.path.join(root, args.arm)
    os.makedirs(directory, exist_ok=False)
    write_json(os.path.join(directory, 'protocol.json'), protocol)
    device = torch.device('cuda:0')
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    loaders = build_data_loaders(list(DOMAINS), transforms=cfg.INPUT.TRANSFORMS_TEST,
                                 is_train=False, distributed=False, num_workers=0)
    require(tuple(loader.dataset.dataset_name for loader in loaders) == DOMAINS,
            'Unexpected loader order')
    results = {}
    with torch.no_grad():
        for loader in loaders:
            name = loader.dataset.dataset_name
            results[name] = evaluate_domain(engine, model, loader, device, directory)
            require(checksum(model.teacher) == pair['checkpoints'][args.arm]['teacher'],
                    'Teacher parameters or buffers changed during G2')
    total = sum(result['mAP'] for result in results.values())
    report = dict(arm=args.arm, protocol=protocol, datasets=results,
                  sum_mAP=total, mean_mAP=total / 2.0,
                  gpu=torch.cuda.get_device_name(0),
                  visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write_json(os.path.join(directory, 'results.json'), report)
    print(json.dumps(results, sort_keys=True))


if __name__ == '__main__':
    main()
