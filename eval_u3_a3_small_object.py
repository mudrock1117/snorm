"""Lock three source-selected U3-A3 arms, then run the unchanged U1 VOC/error protocol."""
import argparse
import json
import math
import os
import random
import subprocess

import train_u3_a3_small_object as train
from train_u3_a3_small_object import a0


def read(path):
    with open(path) as stream:
        return json.load(stream)


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()


def selection(root, plan):
    """Read only source artifacts. A tie always keeps the earlier checkpoint."""
    records = []
    for step in (0, 100, 200):
        row = read(os.path.join(root, 'source_ap_{:03d}.json'.format(step)))
        if (row['provenance'] != plan or row['step'] != step
                or not math.isfinite(row['mAP']) or not 0 <= row['mAP'] <= 1):
            raise RuntimeError('Invalid source validation event')
        records.append((step, row['mAP']))
    return max(records, key=lambda pair: pair[1])


def lock(args):
    import torch
    shared = None
    code = revision()
    winners = {}
    for arm in train.ARMS:
        root = os.path.join(train.ROOT, arm)
        plan = read(os.path.join(root, 'protocol.json'))
        if (plan['a3'] != train.policy(arm) or plan['git_sha'] != code
                or plan['source'] != a0.SOURCE or plan['max_steps'] != train.BUDGET
                or plan['config_sha256'] != a0.sha_file(args.config_file)
                or plan['base_sha256'] != a0.sha_file(a0.BASE)
                or plan['manifest_sha256'] != a0.sha_file(os.path.join(root, 'source_manifest.json'))):
            raise RuntimeError('Configuration, code, split or A5-0 mismatch: ' + arm)
        split = read(os.path.join(root, 'source_manifest.json'))
        if not split['holdout_ids'] or not split['train_ids'] or (
                set(split['train_ids']) & set(split['holdout_ids'])):
            raise RuntimeError('Invalid source holdout')
        order = []
        rng = random.Random(0)
        while len(order) < train.BUDGET:
            chunk = list(split['train_ids'])
            rng.shuffle(chunk)
            order.extend(chunk)
        steps = []
        active = False
        for step in range(1, train.BUDGET + 1):
            row = read(os.path.join(root, 'steps', 'step_{:03d}.json'.format(step)))
            if row['step'] != step or row['arm'] != arm or not 0 < row['update_l2'] < float('inf'):
                raise RuntimeError('Missing or invalid source update')
            if row['source_id'] != order[step - 1] or not 0 < row['grad_norm'] < float('inf'):
                raise RuntimeError('Unexpected source order or gradient')
            if arm == 'a3-1':
                active |= row['terms']['sdp'] > 0
            if arm == 'a3-2':
                for head in ('rpn', 'roi'):
                    audit = row['audit']
                    active |= 0 < audit[head + '_small'] < audit[head + '_positive']
            steps.append(row['source_id'])
        if arm != 'a3-0' and not active:
            raise RuntimeError('Objective never active on scheduled train IDs: ' + arm)
        protocol = {k: v for k, v in plan.items() if k != 'a3'}
        if shared is None:
            shared = (protocol, steps)
        if shared != (protocol, steps):
            raise RuntimeError('Arms differ in more than the predeclared objective')
        best_step, score = selection(root, plan)
        for name, expected in [('a0_latest.pth', train.BUDGET), ('a0_source_best.pth', best_step)]:
            path = os.path.join(root, name)
            state = torch.load(path, map_location='cpu')
            train.verify_plan(state, plan)
            if state['step'] != expected or state['best'] != score:
                raise RuntimeError('Source selection mismatch: ' + arm)
            del state
        winners[arm] = dict(step=best_step, source_mAP=score, sha256=a0.sha_file(path),
                            provenance=plan)
    os.makedirs(args.root, exist_ok=False)
    a0.write_json(os.path.join(args.root, 'locked.json'), winners)
    print('Locked source-only choices:', {a: w['step'] for a, w in winners.items()})


def rates(row):
    gt, fn, loc = row['gt'], row['fn'], row['localization_error']
    if not 0 <= loc <= fn <= gt:
        raise RuntimeError('Incorrect event accounting')
    return dict(gt=gt, fn=fn, localization=loc, fn_rate=fn / gt if gt else None,
                localization_per_gt=loc / gt if gt else None,
                localization_per_fn=loc / fn if fn else None)


def evaluate(args, winner):
    import eval_u3_a0_detection as g2
    import evaluate_u3_a2_baseline_full as u1
    import analyze_u3_a2_baseline_errors as errors
    if not args.confirm_full_eval or not u1.torch_ready_for_u1():
        raise RuntimeError('Explicit final evaluation and one visible GPU required')
    if any(k.startswith(('SNORM_', '_SNORM_')) for k in os.environ):
        raise RuntimeError('Clean U1 environment required')
    plan = winner['provenance']
    path = os.path.join(train.ROOT, args.arm, 'a0_source_best.pth')
    if (plan['a3'] != train.policy(args.arm) or plan['git_sha'] != revision()
            or winner['sha256'] != a0.sha_file(path) or plan['source'] != a0.SOURCE
            or plan['config_sha256'] != a0.sha_file(args.config_file)
            or plan['base_sha256'] != a0.sha_file(a0.BASE)
            or u1.SETTINGS != a0.SETTINGS or tuple(n for _, n in errors.DOMAINS) != g2.DOMAINS):
        raise RuntimeError('Locked experiment identity mismatch')
    g2.authorize()
    import torch
    backend = a0.configure_numeric_backend(torch, True)
    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.engine import eval as engine
    from detection.modeling.build import build_detectors
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Single-device evaluation only')
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(['DATASETS.TESTS', repr(list(g2.DOMAINS))])
    cfg.freeze()
    train.check_resize(cfg.INPUT.TRANSFORMS_TEST)
    if cfg.MODEL.MASK_ON or 'voc' not in cfg.TEST.EVAL_TYPES or tuple(cfg.DATASETS.TESTS) != g2.DOMAINS:
        raise RuntimeError('Changed U1 protocol')
    torch.manual_seed(0)
    model = build_detectors(cfg).eval()
    teacher = model.teacher
    base = u1.load_u1(teacher, torch.load(a0.BASE, map_location='cpu'), a0)
    if base['teacher_sha256'] != plan['initial_teacher_sha256']:
        raise RuntimeError('Initial teacher mismatch')
    frozen = a0.checksum(teacher, g2.PREFIX)
    state = torch.load(path, map_location='cpu')
    train.verify_plan(state, plan)
    if state['step'] != winner['step'] or state['best'] != winner['source_mAP']:
        raise RuntimeError('Expected locked source winner')
    a0.checked_state(teacher, state['model'])
    del state
    if frozen != a0.checksum(teacher, g2.PREFIX) or a0.sha_file(path) != winner['sha256']:
        raise RuntimeError('Frozen teacher changed or checkpoint replaced')
    checksum = a0.checksum(teacher)
    directory = os.path.join(args.root, args.arm)
    dumps = os.path.abspath(os.path.join(directory, 'predictions'))
    os.makedirs(dumps, exist_ok=False)
    device = torch.device('cuda:0')
    model.to(device).eval().requires_grad_(False)
    loaders = build_data_loaders(list(g2.DOMAINS), transforms=cfg.INPUT.TRANSFORMS_TEST,
                                 is_train=False, distributed=False, num_workers=0)
    if tuple(loader.dataset.dataset_name for loader in loaders) != g2.DOMAINS:
        raise RuntimeError('Unexpected target datasets')
    os.environ.update(SNORM_DUMP_EVAL_PREDICTIONS='1',
                      SNORM_DUMP_EVAL_PREDICTIONS_DIR=dumps, SNORM_DUMP_EVAL_PREDICTIONS_TAG='a3')
    results = {}
    for (alias, name), loader in zip(errors.DOMAINS, loaders):
        dataset = loader.dataset
        u1.core.check_classes(dataset)
        record = DATASETS[name]
        if record['split'] != ('train' if alias == 'fog' else 'test'):
            raise RuntimeError('Wrong U1 dataset registration')
        with torch.no_grad():
            official = g2.evaluate_domain(engine, model, loader, device, directory)
        if a0.checksum(teacher) != checksum:
            raise RuntimeError('Inference changed model state')
        predictions = os.path.join(dumps, 'a3_' + name + '_predictions.pkl')
        report = errors.analyze_domain(alias, name, dataset, predictions, record['root'],
                                       directory, .5, 60., 40.)
        overall = report['overall']
        for key in ('images', 'mAP', 'mREC'):
            if abs(overall[key] - official[key]) > 1e-10:
                raise RuntimeError('VOC aggregate mismatch: ' + key)
        for cls, values in official['per_class'].items():
            for field, key in [('AP', 'ap'), ('Recall', 'voc_recall')]:
                x, y = values[field], report['per_class'][cls][key]
                if x != y and (x is None or y is None or abs(x - y) > 1e-10):
                    raise RuntimeError('Class mismatch: ' + cls)
        small = rates(report['strata']['size_small'])
        all_gt = rates(overall)
        results[alias] = dict(voc=official, dataset=name, registration=record,
                              ids_sha256=u1.core.ids_digest(dataset.ids),
                              prediction_sha256=a0.sha_file(predictions), small=small, all_gt=all_gt,
                              small_share_of_fn=small['fn'] / all_gt['fn'] if all_gt['fn'] else None)
    payload = dict(arm=args.arm, winner=winner, teacher_sha256=checksum, domains=results,
                   backend=backend, gpu=torch.cuda.get_device_name(0), config=cfg.dump())
    a0.write_json(os.path.join(directory, 'results.json'), payload)
    print(json.dumps(results, indent=2, sort_keys=True))


def summarize(args, winners):
    results = {}
    for arm in train.ARMS:
        row = read(os.path.join(args.root, arm, 'results.json'))
        if row['winner'] != winners[arm] or row['arm'] != arm:
            raise RuntimeError('Stale A3 results')
        if set(row['domains']) != {'fog', 'night'}:
            raise RuntimeError('Require both complete domains')
        if results:
            control = results['a3-0']
            if control['backend'] != row['backend'] or control['config'] != row['config']:
                raise RuntimeError('Evaluation protocol changed')
            for domain, values in row['domains'].items():
                for key in ('dataset', 'registration', 'ids_sha256'):
                    if values[key] != control['domains'][domain][key]:
                        raise RuntimeError('Target split changed')
        results[arm] = row
    for row in results.values():
        for domain, values in row['domains'].items():
            ref = results['a3-0']['domains'][domain]
            values['delta_mAP_vs_control'] = values['voc']['mAP'] - ref['voc']['mAP']
    a0.write_json(os.path.join(args.root, 'comparison.json'), results)
    print(json.dumps(results, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('lock', 'summary') + train.ARMS)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file', default='configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml')
    parser.add_argument('--confirm-full-eval', action='store_true')
    args = parser.parse_args()
    if not args.run_id.replace('-', '').replace('_', '').isalnum():
        parser.error('Use a unique alphanumeric run ID with optional - or _')
    args.root = os.path.join(train.ROOT, 'evaluation', args.run_id)
    if args.arm == 'lock':
        lock(args)
    else:
        winners = read(os.path.join(args.root, 'locked.json'))
        if args.arm == 'summary':
            summarize(args, winners)
        else:
            evaluate(args, winners[args.arm])


if __name__ == '__main__':
    main()
