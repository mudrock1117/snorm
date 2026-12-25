"""Paired VOC evaluation for A0 initial and the four U3-A2-V2 frequency arms."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
import random
import re
import subprocess

import torch

import eval_u3_a0_detection as g2
import train_u3_a0_detection_finetune as a0
from train_u3_a2_v1_d4 import DIGEST, INITIAL, VERSION
from train_u3_a2_v2_frequency import Experiment, MODES, late_render
from u3_a2_v2_preflight import validate_resize

ARMS = ('baseline',) + MODES
ROOT = 'debug/city_2_foggy/U3_A2_V2_FrequencyEvaluation'
GATE_KEY = 'proj_norm.frequency_gate.coefficients'
GATE_PREFIX = 'proj_norm.frequency_gate.'


def load_initial(teacher, state, config_hash):
    lineage = state['provenance']
    g2.require(state['step'] == 0 and lineage['config_sha256'] == config_hash
               and lineage['source'] == a0.SOURCE, 'Invalid A0 initial lineage')
    a0.checked_state(teacher, state['model'])
    g2.require(a0.checksum(teacher) == lineage['initial_teacher_sha256'],
               'A0 initial teacher checksum mismatch')
    renderer = teacher.proj_norm.render_net.state_dict()
    g2.require(set(renderer) == set(state['ahdr']) and all(
        tensor.dtype == state['ahdr'][key].dtype
        and torch.equal(tensor, state['ahdr'][key]) for key, tensor in renderer.items()),
        'A0 renderer snapshot mismatch')
    g2.require(teacher.proj_norm.asan is None and not teacher.proj_norm._d4_enabled,
               'Expected identity normalization with D4 disabled')
    return lineage


def load_gate(teacher, state, arm, lineage, initial_digest):
    g2.require(arm in MODES, 'Unknown frequency arm')
    protocol = state['protocol']
    steps = protocol['options']['max_steps']
    g2.require(state['version'] == VERSION and state['experiment'] == Experiment.experiment
               and state['world_size'] == 1 and protocol['frequency_mode'] == arm
               and protocol['initial_sha256'] == initial_digest
               and protocol['config_sha256'] == lineage['config_sha256']
               and protocol['manifest_sha256'] == lineage['manifest_sha256']
               and protocol['settings'] == a0.SETTINGS
               and type(steps) is int and steps > 0 and state['global_step'] == steps,
               'Wrong arm, training protocol or incomplete checkpoint')
    incoming = state['model']
    original = teacher.state_dict()
    g2.require(set(incoming) == set(original) | {GATE_KEY},
               'Unexpected tuned teacher keys')
    g2.require(protocol['frozen_checksum'] == a0.checksum(teacher), 'Frozen lineage mismatch')
    for key, tensor in original.items():
        other = incoming[key]
        g2.require(other.shape == tensor.shape and other.dtype == tensor.dtype
                   and torch.equal(other, tensor), 'Frozen state differs: ' + key)
    gate = Experiment().install(teacher.proj_norm, arm)
    value = incoming[GATE_KEY]
    g2.require(torch.isfinite(value).all().item(), 'Nonfinite gate')
    a0.checked_state(gate, {'coefficients': value})
    return protocol


class EvaluationModel(torch.nn.Module):
    def __init__(self, model, arm, blur):
        super().__init__()
        self.model = model
        self.arm = arm
        self.blur = blur
        self.requires_grad_(False)
        self.eval()

    def forward(self, *args, **kwargs):
        if self.arm == 'baseline':
            return self.model(*args, **kwargs)
        return late_render(self.model.teacher.proj_norm,
                           lambda: self.model(*args, **kwargs), self.blur)


def dataset_protocol(loaders):
    g2.require(tuple(x.dataset.dataset_name for x in loaders) == g2.DOMAINS,
               'Unexpected dataset order')
    result = {}
    layouts = []
    for loader in loaders:
        dataset = loader.dataset
        aliases = {'bicycle': 'bike', 'motorcycle': 'motor'}
        layout = [(i, aliases.get(str(name), str(name))) for i, name in
                  enumerate(dataset.CLASSES) if i and i < len(dataset.IS_USE)
                  and dataset.IS_USE[i]]
        g2.require(len(layout) == len(g2.CLASSES) and
                   {name for _, name in layout} == set(g2.CLASSES), 'Unexpected VOC classes')
        ids = list(map(str, dataset.ids))
        g2.require(ids and len(ids) == len(dataset) == len(set(ids)), 'Invalid dataset IDs')
        digest = hashlib.sha256(json.dumps(ids, ensure_ascii=True).encode('ascii')).hexdigest()
        result[dataset.dataset_name] = dict(images=len(ids), ordered_ids_sha256=digest)
        layouts.append(layout)
    g2.require(layouts[0] == layouts[1], 'Fog/Night class index order differs')
    return dict(datasets=result, ordered_classes=[list(item) for item in layouts[0]])


def compare(root):
    reports = {arm: g2.read_json(os.path.join(root, arm, 'results.json')) for arm in ARMS}
    base = reports['baseline']
    deltas = {}
    for arm in ARMS:
        item = reports[arm]
        g2.require(item['arm'] == arm and item['protocol'] == base['protocol'],
                   'Incompatible evaluation result: ' + arm)
        g2.require(set(item['datasets']) == set(g2.DOMAINS), 'Missing evaluation dataset')
        if arm == 'baseline':
            continue
        g2.require(item['training_plan'] == reports['high']['training_plan'],
                   'Training protocols differ across frequency arms')
        deltas[arm] = {}
        for domain in g2.DOMAINS:
            left, right = base['datasets'][domain], item['datasets'][domain]
            g2.require(left['images'] == right['images'] and
                       set(left['per_class']) == set(right['per_class']), 'Unpaired domain results')
            per_class = {}
            for cls, ref in left['per_class'].items():
                ap = right['per_class'][cls]['AP']
                per_class[cls] = ap - ref['AP'] if ap is not None and ref['AP'] is not None else None
            deltas[arm][domain] = dict(mAP=right['mAP'] - left['mAP'],
                                      mRecall=right['mRecall'] - left['mRecall'],
                                      per_class_AP=per_class)
        for key in ('mean_mAP', 'sum_mAP'):
            deltas[arm][key] = item[key] - base[key]
    summary = dict(arms=reports, absolute_delta_vs_a0=deltas)
    with open(os.path.join(root, 'summary.json'), 'x') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
    return summary


def evaluate(args, directory):
    g2.authorize()
    backend = a0.configure_numeric_backend(torch, True)
    import numpy as np
    from detection.config import cfg
    from detection.data.build import build_data_loaders
    from detection.engine import eval as engine
    from detection.modeling.build import build_detectors
    from detection.modeling.HDR.OURS.OHDR import box_blur

    g2.require(torch.cuda.device_count() == 1, 'Expose exactly one GPU')
    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    validate_resize(cfg.INPUT.TRANSFORMS_TEST)
    g2.require(tuple(cfg.DATASETS.TESTS) == g2.DOMAINS and 'voc' in cfg.TEST.EVAL_TYPES
               and not cfg.MODEL.MASK_ON and cfg.MODEL.MODE.PJOTYPE == 'NBIAS',
               'Unexpected evaluation configuration')
    for key in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        g2.require(not getattr(cfg, key).ENABLED, 'Conflicting config: ' + key)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    config_hash = a0.sha_file(args.config_file)
    g2.require(a0.sha_file(INITIAL) == DIGEST, 'Unexpected A0 initial SHA256')
    model = build_detectors(cfg).eval()
    initial = torch.load(INITIAL, map_location='cpu')
    lineage = load_initial(model.teacher, initial, config_hash)
    del initial
    g2.require(a0.sha_file(INITIAL) == DIGEST, 'A0 checkpoint changed while reading')

    path, digest, step, training = INITIAL, DIGEST, 0, None
    if args.arm != 'baseline':
        path = os.path.join('debug/city_2_foggy', Experiment.experiment,
                            args.arm, 'checkpoints', 'latest.pth')
        digest = a0.sha_file(path)
        state = torch.load(path, map_location='cpu')
        training = load_gate(model.teacher, state, args.arm, lineage, DIGEST)
        step = state['global_step']
        del state
        g2.require(a0.sha_file(path) == digest, 'Frequency checkpoint changed while reading')

    frozen = lineage['initial_teacher_sha256']
    teacher_hash = a0.checksum(model.teacher)
    device = torch.device('cuda:0')
    wrapper = EvaluationModel(model, args.arm, box_blur).to(device)
    loaders = build_data_loaders(list(g2.DOMAINS), cfg.INPUT.TRANSFORMS_TEST,
                                 is_train=False, distributed=False, num_workers=0)
    protocol = dict(dataset_protocol(loaders), dataset_order=list(g2.DOMAINS),
                    config_sha256=config_hash, config=cfg.dump(),
                    initial_sha256=DIGEST, initial_teacher=frozen,
                    backend=backend, settings=a0.SETTINGS, seed=0,
                    iou_thresh=0.5, use_07_metric=False, git_sha=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD']).decode('ascii').strip())
    provenance = dict(arm=args.arm, checkpoint=path, checkpoint_sha256=digest,
                      checkpoint_step=step, teacher_sha256=teacher_hash,
                      a0_lineage=lineage, training=training,
                      gpu=torch.cuda.get_device_name(0),
                      visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    a0.write_json(os.path.join(directory, 'protocol.json'), protocol)
    a0.write_json(os.path.join(directory, 'provenance.json'), provenance)
    results = {}
    with torch.no_grad():
        for loader in loaders:
            name = loader.dataset.dataset_name
            result = g2.evaluate_domain(engine, wrapper, loader, device, directory)
            result['mRecall'] = result.pop('mREC')
            results[name] = result
            g2.require(a0.checksum(model.teacher) == teacher_hash and
                       a0.checksum(model.teacher, GATE_PREFIX) == frozen,
                       'Teacher changed during evaluation')
    total = sum(item['mAP'] for item in results.values())
    plan = None if training is None else {key: training[key] for key in (
        'experiment_config_sha256', 'options', 'manifest_sha256', 'scheduler',
        'optimizer', 'weight_decay', 'git_sha', 'backend')}
    report = dict(arm=args.arm, protocol=protocol, training_plan=plan, datasets=results,
                  sum_mAP=total, mean_mAP=total / len(g2.DOMAINS))
    a0.write_json(os.path.join(directory, 'results.json'), report)
    print(json.dumps(results, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS + ('summary',), required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file')
    args = parser.parse_args()
    g2.require(re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id), 'Invalid run ID')
    root = os.path.join(ROOT, args.run_id)
    if args.arm == 'summary':
        print(json.dumps(compare(root)['absolute_delta_vs_a0'], indent=2, sort_keys=True))
        return
    if not args.config_file:
        parser.error('--config-file is required for evaluation')
    directory = os.path.join(root, args.arm)
    os.makedirs(directory, exist_ok=False)
    with open(os.path.join(directory, 'evaluation.log'), 'x', buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                evaluate(args, directory)
            except Exception:
                import traceback
                traceback.print_exc()
                raise
    print(os.path.join(directory, 'results.json'))


if __name__ == '__main__':
    main()
