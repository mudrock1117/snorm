"""U3-A1-D1. Explicit clear-source experiment, no training or model selection."""
import argparse
import json
import os
import random
import re

import numpy as np
import torch

import diagnose_u3_a1_frequency as d0
import train_u3_a0_detection_finetune as a0
import u3_a1_frequency_diagnostics as freq
from u3_a1_frequency_diagnostics import require
from u3_a1_d1_probe import TERMS, schedule, probe

ROOT = './debug/city_2_foggy/U3_A1_D1_LateFrequencyCausalDiagnostic'
COUNTS = dict(smoke=2, pilot=8, full=32, extended=64)
FILES = dict(step='step_perturbation', fixed='fixed_sampling',
             proposal='proposal_change', fd='finite_difference',
             spatial='spatial', gradient='gradient')


def read(path):
    with open(path) as stream:
        return json.load(stream)


def select_ids(manifest, train_ids, stage):
    ids = manifest['selected']
    require(ids == freq.sample_ids(dict(train_ids=train_ids, holdout_ids=[]))
            and manifest['gradient_ids'] == ids[:8], 'D0 selection changed')
    if stage == 'extended':
        remaining = sorted(set(train_ids) - set(ids))
        require(len(remaining) >= 32, 'Insufficient extra source IDs')
        ids = ids + random.Random(0).sample(remaining, 32)
    return ids[:COUNTS[stage]]


def protocol(args, metadata, selected):
    name = args.stage
    reference = args.d0_dir
    passed = read(os.path.join(reference, 'd0_pass.json'))
    require(passed['images'] == 32 and passed['gradient_images'] == 8
            and passed['finite_images'] == 8 and passed['frozen'] and passed['zero_parity']
            and passed['final_checksum'] == metadata['initial_checksum'], 'Invalid D0 acceptance')
    prior = read(os.path.join(reference, 'provenance.json'))
    for key in ('settings', 'source', 'seed', 'training', 'checkpoint_sha256', 'test_transforms'):
        require(prior[key] == metadata[key], 'Baseline protocol changed: ' + key)
    sample_path = os.path.join(reference, 'sample_manifest.json')
    manifest = read(sample_path)
    require(manifest['selected'] == selected, 'D0 manifest mismatch')
    train = read(os.path.join(a0.OUTPUT, 'source_manifest.json'))['train_ids']
    ids = select_ids(manifest, train, name)
    metadata.update(experiment='U3-A1-D1', stage=name, d0_sha=prior['git_sha'],
                    d0_manifest_sha256=a0.sha_file(sample_path),
                    input_path='ASAN_A0 identity, ASAN absent',
                    levels=[-.5, -.25, -.1, 0., .1, .25, .5], widths=[.01, .05, .1])
    configs = schedule()
    if name in ('full', 'extended'):
        require(args.pilot_dir and args.candidate and args.reason and args.reason.strip(),
                'Full/extended requires a pilot, explicit candidate(s) and source rationale')
        pilot = read(os.path.join(args.pilot_dir, 'd1_pass.json'))
        require(pilot['stage'] == 'pilot' and pilot['ids'] == selected[:8]
                and pilot['checksum'] == metadata['initial_checksum']
                and pilot['d0_manifest_sha256'] == metadata['d0_manifest_sha256']
                and pilot['git_sha'] == metadata['git_sha'], 'Mismatched pilot')
        pilot_path = os.path.join(args.pilot_dir, 'fixed_sampling_metrics.json')
        require(pilot['fixed_sha256'] == a0.sha_file(pilot_path), 'Pilot data changed')
        rows = read(pilot_path)['rows']
        configs = []
        for spec in args.candidate:
            mode, level = spec.split(':')
            key = (mode, float(level))
            require(key in schedule() and abs(key[1]) in (.1, .25, .5)
                    and key not in configs, 'Unknown or duplicate pilot candidate')
            evidence = [row for row in rows if (row['mode'], row['level']) == key]
            require(sorted(row['id'] for row in evidence) == sorted(selected[:8]),
                    'Missing paired pilot evidence')
            configs.append(key)
        require(len(configs) <= 3, 'Expand at most three manually supported cases')
        if name == 'extended':
            require(args.full_dir, 'Extended requires the completed Full run')
            full = read(os.path.join(args.full_dir, 'd1_pass.json'))
            require(full['stage'] == 'full' and full['ids'] == selected
                    and full['git_sha'] == metadata['git_sha']
                    and full['checksum'] == metadata['initial_checksum']
                    and full['pilot_sha256'] == pilot['fixed_sha256']
                    and full['interventions'] == [list(item) for item in configs],
                    'Extended must retain the same Full interventions and cohort')
            metadata['full_dir'] = args.full_dir
        metadata.update(pilot=args.pilot_dir, pilot_sha256=pilot['fixed_sha256'],
                        source_rationale=args.reason)
    else:
        require(not (args.pilot_dir or args.candidate or args.reason), 'Unexpected candidate filter')
    metadata['spatial_protocol'] = dict(mode='S56', raw=.25,
                                        control='match gate L2 to smallest nonempty region')
    metadata['interventions'] = configs
    metadata['stage_count'] = len(ids)
    metadata['manifest_seed'] = 0
    metadata['sampler_contract'] = [
        'RPN matched indices, encoded targets, anchor labels and positive/negative masks',
        'ROI boxes, matched labels, regression targets, masks and positive/negative slots',
        'New features/logits for both arms; proposal shifts are native post-NMS']
    metadata['gate_domain'] = 'tanh(a) on valid pixels, zero for padding'
    metadata['rng'] = 'per-image paired Python/NumPy/CPU/all visible CUDA'
    metadata['d1_commit_base'] = 'dcb90d30d23da2af29d6573baefdd1dec83a44cc'
    return ids, configs


def summarize(rows):
    by_condition = {}
    for row in rows:
        if 'level' not in row or 'mode' not in row:
            continue
        group = '{}/{}'.format(row['mode'], row['level'])
        by_condition.setdefault(group, []).append(row)
    summary = {}
    for group, items in by_condition.items():
        summary[group] = {}
        for key in TERMS:
            vals = [item['delta'][key] for item in items]
            stats = freq.distribution(vals)
            stats.update(improvement_fraction=sum(value < 0 for value in vals) / len(vals),
                         unchanged_fraction=sum(value == 0 for value in vals) / len(vals),
                         mean_without_largest_abs=None)
            if len(vals) > 1:
                rest = list(vals)
                rest.remove(max(rest, key=abs))
                stats['mean_without_largest_abs'] = float(np.mean(rest))
            summary[group][key] = stats
    return summary


def save(root, data):
    for key, rows in data.items():
        report = dict(rows=rows)
        if key in ('step', 'fixed'):
            report['delta_summary'] = summarize(rows)
        else:
            grouped = {}
            for row in rows:
                group = '/'.join(str(row[field]) for field in
                                 ('mode', 'path', 'h', 'loss', 'level', 'region', 'control')
                                 if field in row)
                grouped.setdefault(group, []).append(dict(metrics=row.get('metrics', row)))
            report['group_summary'] = dict((name, freq.aggregate(items))
                                           for name, items in grouped.items())
            if key == 'fd':
                for label, items in grouped.items():
                    resolved = [item['metrics']['direction_agreement'] for item in items
                                if item['metrics']['direction_agreement'] is not None]
                    report['group_summary'][label]['direction'] = dict(
                        resolved=len(resolved), unresolved=len(items) - len(resolved),
                        agreement=sum(resolved) / len(resolved) if resolved else None)
            elif key == 'spatial':
                for label, items in grouped.items():
                    available = [item['metrics'] for item in items if 'delta' in item['metrics']]
                    report['group_summary'][label]['observed'] = len(available)
                    for arm in ('native', 'fixed'):
                        if available:
                            report['group_summary'][label][arm + '_improved'] = dict(
                                (term, sum(row['delta'][arm][term] < 0 for row in available)
                                 / len(available)) for term in TERMS)
        a0.write_json(os.path.join(root, FILES[key] + '_metrics.json'), report)


def execute(args, root):
    stage = ['setup']
    data = dict((name, []) for name in FILES)
    samples = []
    try:
        # Authorize only the audited D0 setup adapter. Never execute its runner.
        setup_args = argparse.Namespace(enable_u3_a1_d0=True, config_file=args.config_file,
                                        initial_sha256=args.initial_sha256)
        model, source, selected, metadata, blur = d0.setup(setup_args)
        metadata['initial_checksum'] = a0.checksum(model)
        require(not any(p.requires_grad for p in model.parameters()), 'Unfrozen model')
        metadata['diagnostic_commit'] = metadata['git_sha']
        ids, configs = protocol(args, metadata, selected)
        a0.write_json(os.path.join(root, 'provenance.json'), metadata)
        lookup = {str(image_id): index for index, image_id in enumerate(source.dataset.ids)}
        loader = torch.utils.data.DataLoader(source.dataset, batch_size=1,
                                             sampler=[lookup[key] for key in ids],
                                             num_workers=0, collate_fn=source.collate_fn)
        manifest = dict(ids=ids, samples=samples, seed=0, d0_gradient_ids=selected[:8],
                        class_names=list(loader.dataset.CLASSES))
        a0.write_json(os.path.join(root, 'sample_manifest.json'), manifest)
        for expected, batch in zip(ids, loader):
            stage[:] = ['unpack ' + expected]
            images, metas, targets = batch[:3]
            meta = metas[0]
            norm = meta['img_norm']
            require(str(meta['img_info']['id']) == expected and not meta.get('flip', False)
                    and norm['to_01'] and list(norm['mean']) == list(norm['std']) == [.5] * 3
                    and images.dtype == torch.float32 and images.size(0) == len(targets) == 1,
                    'Unexpected test transform or image ID')
            images = images.to('cuda:2')
            targets = [target.to(images.device) for target in targets]
            regions = freq.Regions(targets[0]['boxes'].cpu().tolist(),
                                   meta['img_shape'], images.shape[-2:])
            record = probe(model.teacher, images, metas, targets, regions, blur,
                           configs, stage, args.stage in ('smoke', 'pilot'))
            for name, rows in record['metrics'].items():
                data[name].extend(dict(row, id=expected) for row in rows)
            data['gradient'].append(dict(id=expected, metrics=record['gradients'],
                                         parity=record['parity'], p6=record['p6']))
            samples.append(dict(id=expected, boxes=regions.boxes, resized=meta['img_shape'],
                                padded=list(images.shape[-2:]),
                                labels=targets[0]['labels'].cpu().tolist()))
            a0.write_json(os.path.join(root, 'sample_manifest.json'), manifest)
            print('[D1]', args.stage, expected, len(samples), d0.peaks(), flush=True)
            if len(samples) % 4 == 0:
                save(root, data)
            del images, targets, regions, record

        require([sample['id'] for sample in samples] == ids, 'Incomplete source subset')
        for name in ('step', 'fixed', 'proposal'):
            require(len(data[name]) == len(ids) * (len(configs) + 1), 'Incomplete ' + name)
        if args.stage in ('smoke', 'pilot'):
            require(len(data['fd']) == len(ids) * 3 * 3 * 2 * len(TERMS)
                    and len(data['spatial']) == len(ids) * 8, 'Incomplete controls')
        final = a0.checksum(model)
        require(final == metadata['initial_checksum'] and all(
            not p.requires_grad and p.grad is None for p in model.parameters()),
            'Frozen parameters or buffers changed')
        save(root, data)
        metadata['final_checksum'] = final
        metadata['completed'] = len(samples)
        a0.write_json(os.path.join(root, 'provenance.json'), metadata)
        status = dict(stage=args.stage, ids=ids, checksum=final,
                      images=len(samples), nonfinite=False, zero_parity=True, frozen=True,
                      sampling_replayed=True, connected=True,
                      initial_checksum=metadata['initial_checksum'], peak=d0.peaks(),
                      git_sha=metadata['git_sha'], engineering='PASS',
                      pilot_sha256=metadata.get('pilot_sha256'), interventions=configs,
                      d0_manifest_sha256=metadata['d0_manifest_sha256'],
                      fixed_sha256=a0.sha_file(os.path.join(root, 'fixed_sampling_metrics.json')),
                      scientific_support='UNASSESSED')
        with open(os.path.join(root, 'summary.txt'), 'w') as stream:
            stream.write(json.dumps(status, sort_keys=True) + '\n')
            for key in ('step', 'fixed'):
                for name, stats in sorted(summarize(data[key]).items()):
                    stream.write('{} {} total delta {}\n'.format(key, name, stats['total']))
            if data['fd']:
                stream.write('Resolved directions by path (unresolved rows excluded)\n')
                for arm in ('native', 'fixed'):
                    eligible = [row['metrics']['direction_agreement'] for row in data['fd']
                                if row['path'] == arm and
                                row['metrics']['direction_agreement'] is not None]
                    stream.write('{} agreement={}/{}\n'.format(arm, sum(eligible), len(eligible)))
            stream.write('Engineering checks only. Inspect paired deltas, changes of '
                         'sample membership, spatial energy and outlier influence.\n')
        a0.write_json(os.path.join(root, 'd1_pass.json'), status)
    except Exception as exc:
        failure = dict(stage=stage[0], error=str(exc), completed=len(samples))
        if torch.cuda.is_initialized():
            failure['peaks'] = d0.peaks()
        a0.write_json(os.path.join(root, 'failure.json'), failure)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-u3-a1-d1', required=True, action='store_true')
    parser.add_argument('--stage', required=True, choices=sorted(COUNTS))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--initial-sha256', required=True)
    parser.add_argument('--d0-dir', required=True)
    parser.add_argument('--pilot-dir')
    parser.add_argument('--full-dir')
    parser.add_argument('--candidate', action='append')
    parser.add_argument('--reason')
    args = parser.parse_args()
    require(re.fullmatch('[A-Za-z0-9_-]+', args.run_id), 'Invalid run ID')
    if args.stage == 'extended':
        require(args.reason and len(args.reason.strip()) >= 20, 'Justify the extension')
    require(not args.full_dir or args.stage == 'extended', 'Unexpected full directory')
    root = os.path.join(ROOT, args.run_id)
    os.makedirs(root, exist_ok=False)
    execute(args, root)


if __name__ == '__main__':
    main()
