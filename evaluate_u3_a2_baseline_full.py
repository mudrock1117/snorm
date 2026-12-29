"""Run the project's original A5-0 Baseline evaluator on the full Fog/Night sets.

No optimizer or training entry is called: the existing training launcher is
invoked only with --test-only and the immutable formal A5-0 + external A4 ASAN
checkpoints. Predictions are dumped by the existing evaluation engine.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys


DEFAULT_CONFIG = (
    'configs/dbias/city_2_foggy/'
    'domain_det_s0_moe_bn_color_train800_test800.yaml')
DEFAULT_CHECKPOINT = (
    'debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth')
DEFAULT_ASAN = (
    'debug/city_2_foggy/'
    'ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth')
TRAIN_EVALUATOR = 'train_single_c2f_bn_color_0112_render_ahdr.py'
DOMAINS = ('bdd_daytime_fog_test', 'bdd_night_sun_test')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with open(path, 'w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def _prediction_paths(directory):
    return dict(
        fog=os.path.join(directory, 'baseline_bdd_daytime_fog_test_predictions.pkl'),
        night=os.path.join(directory, 'baseline_bdd_night_sun_test_predictions.pkl'))


def _evaluation_environment(prediction_dir, asan_checkpoint):
    env = dict(os.environ)
    # Remove inherited experiment/ablation switches. Re-add only the audited
    # formal A5-0 inference settings and the read-only prediction dump switch.
    for key in list(env):
        if key.startswith('SNORM_') or key.startswith('_SNORM_'):
            env.pop(key)
    for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK',
                'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    env.update({
        'SNORM_EXPERIMENT': 'ASAN_A0',
        'SNORM_INPUT_NORMALIZER': 'asan',
        'SNORM_STEPS': '6',
        'SNORM_RES_W': '0.6',
        'SNORM_STEP6_SRC': '5',
        'SNORM_EMA': '0.85',
        'SNORM_ABLATION': 'full',
        'SNORM_KERNEL_MODE': 'default',
        'SNORM_ASAN_CHECKPOINT': os.path.abspath(asan_checkpoint),
        'SNORM_DUMP_EVAL_PREDICTIONS': '1',
        'SNORM_DUMP_EVAL_PREDICTIONS_DIR': os.path.abspath(prediction_dir),
        'SNORM_DUMP_EVAL_PREDICTIONS_TAG': 'baseline',
        'SNORM_ERROR_AUDIT': '0',
        'SNORM_DEBUG_DET': '0',
    })
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config-file', default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    parser.add_argument('--asan-checkpoint', default=DEFAULT_ASAN)
    parser.add_argument('--output-root', default=(
        'debug/city_2_foggy/U3_A2_Baseline_ErrorAnalysis'))
    parser.add_argument('--reuse-predictions-dir', default='')
    parser.add_argument('--low-confidence-threshold', type=float, default=0.5)
    parser.add_argument('--low-light-threshold', type=float, default=60.0)
    parser.add_argument('--low-contrast-threshold', type=float, default=40.0)
    args = parser.parse_args()

    if not args.run_id or any(char not in
                              'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-'
                              for char in args.run_id):
        raise ValueError('run-id must contain only letters, digits, underscore or hyphen')
    for path in (args.config_file, args.checkpoint, args.asan_checkpoint):
        if not os.path.isfile(path):
            raise IOError('Required Baseline artifact is missing: ' + path)
    if not os.path.isfile(TRAIN_EVALUATOR):
        raise IOError('Original project evaluator is missing: ' + TRAIN_EVALUATOR)

    output = os.path.join(args.output_root, args.run_id)
    if os.path.exists(output):
        raise RuntimeError('Refusing to overwrite existing run directory: ' + output)
    os.makedirs(output)
    prediction_dir = os.path.join(output, 'predictions')
    evaluation_dir = os.path.join(output, 'evaluation')
    os.makedirs(prediction_dir)
    os.makedirs(evaluation_dir)

    checkpoint_sha = sha256_file(args.checkpoint)
    asan_sha = sha256_file(args.asan_checkpoint)
    config_sha = sha256_file(args.config_file)
    from detection.config import cfg
    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    if tuple(cfg.DATASETS.TESTS) != DOMAINS:
        raise RuntimeError('Baseline config TESTS must be exactly %r, got %r' % (
            DOMAINS, tuple(cfg.DATASETS.TESTS)))
    if 'voc' not in cfg.TEST.EVAL_TYPES or cfg.MODEL.MASK_ON:
        raise RuntimeError('Baseline config must use VOC evaluation and box detection only')
    git_sha = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD']).decode('ascii').strip()

    if args.reuse_predictions_dir:
        source_paths = _prediction_paths(args.reuse_predictions_dir)
        target_paths = _prediction_paths(prediction_dir)
        for domain in ('fog', 'night'):
            source = source_paths[domain]
            if not os.path.isfile(source):
                raise IOError('Missing reusable full prediction dump: ' + source)
            shutil.copy2(source, target_paths[domain])
        evaluation_mode = 'reused_existing_full_prediction_dumps'
        command = None
    else:
        command = [
            sys.executable, TRAIN_EVALUATOR,
            '--config-file', os.path.abspath(args.config_file),
            '--resume', os.path.abspath(args.checkpoint),
            '--test-only',
            'WORK_DIR', os.path.abspath(evaluation_dir),
        ]
        env = _evaluation_environment(prediction_dir, args.asan_checkpoint)
        log_path = os.path.join(output, 'evaluation.log')
        print('[BASELINE] Starting original evaluator in --test-only mode')
        print('[BASELINE] Command: ' + ' '.join(command))
        with open(log_path, 'w') as log_stream:
            subprocess.check_call(
                command, stdout=log_stream, stderr=subprocess.STDOUT, env=env)
        evaluation_mode = 'original_project_full_test_evaluation'
        for domain, path in _prediction_paths(prediction_dir).items():
            if not os.path.isfile(path):
                raise RuntimeError(
                    'Evaluator finished without a full prediction dump for '
                    + domain + ': ' + path)
    if sha256_file(args.checkpoint) != checkpoint_sha:
        raise RuntimeError('Baseline checkpoint changed during evaluation')
    if sha256_file(args.asan_checkpoint) != asan_sha:
        raise RuntimeError('External ASAN checkpoint changed during evaluation')
    if sha256_file(args.config_file) != config_sha:
        raise RuntimeError('Baseline config changed during evaluation')

    prediction_paths = _prediction_paths(prediction_dir)
    for domain in ('fog', 'night'):
        if not os.path.isfile(prediction_paths[domain]):
            raise IOError('Missing prediction dump for ' + domain)

    analysis_command = [
        sys.executable, 'analyze_u3_a2_baseline_errors.py',
        '--config-file', os.path.abspath(args.config_file),
        '--fog-predictions', os.path.abspath(prediction_paths['fog']),
        '--night-predictions', os.path.abspath(prediction_paths['night']),
        '--output', os.path.abspath(output),
        '--low-confidence-threshold', str(args.low_confidence_threshold),
        '--low-light-threshold', str(args.low_light_threshold),
        '--low-contrast-threshold', str(args.low_contrast_threshold),
    ]
    analysis_log = os.path.join(output, 'analysis.log')
    with open(analysis_log, 'w') as log_stream:
        subprocess.check_call(
            analysis_command, stdout=log_stream,
            stderr=subprocess.STDOUT)

    ap_parity = {}
    if args.reuse_predictions_dir:
        ap_parity['status'] = 'NOT_CHECKED_REUSED_PREDICTIONS'
    else:
        for alias, dataset_name in (('fog', DOMAINS[0]), ('night', DOMAINS[1])):
            result_dir = os.path.join(
                evaluation_dir, 'ASAN_A0', 'evaluations', dataset_name)
            result_files = sorted(
                name for name in os.listdir(result_dir)
                if name.startswith('voc_result_') and name.endswith('.txt'))
            if not result_files:
                raise RuntimeError('Original evaluator VOC result file missing: ' + result_dir)
            result_path = os.path.join(result_dir, result_files[-1])
            with open(result_path) as stream:
                result_text = stream.read()
            match = re.search(r'mAP:\s*([0-9]+(?:\.[0-9]+)?)', result_text)
            if match is None:
                raise RuntimeError('Cannot parse original evaluator mAP: ' + result_path)
            original_map = float(match.group(1))
            original_class_ap = {}
            for line in result_text.splitlines():
                class_match = re.match(
                    r'^(.+?)\s*:\s*AP:\s*([0-9]+(?:\.[0-9]+)?)',
                    line)
                if class_match:
                    original_class_ap[class_match.group(1).strip()] = float(
                        class_match.group(2))
            summary_path = os.path.join(
                output, alias, 'metrics', alias + '_error_summary.json')
            with open(summary_path) as stream:
                analyzed = json.load(stream)
            analyzed_map = float(analyzed['overall']['mAP'])
            difference = abs(original_map - analyzed_map)
            if difference > 0.000051:
                raise RuntimeError(
                    'Recomputed VOC mAP differs from original evaluator: %s %.8f vs %.8f'
                    % (alias, original_map, analyzed_map))
            class_parity = {}
            for class_name, item in analyzed['per_class'].items():
                if item.get('ap') is None or not item.get('is_use', True):
                    continue
                if class_name not in original_class_ap:
                    raise RuntimeError(
                        'Original VOC result lacks class AP for %s/%s'
                        % (alias, class_name))
                class_difference = abs(
                    original_class_ap[class_name] - float(item['ap']))
                if class_difference > 0.000051:
                    raise RuntimeError(
                        'Per-class VOC AP mismatch %s/%s: %.8f vs %.8f'
                        % (alias, class_name,
                           original_class_ap[class_name], float(item['ap'])))
                class_parity[class_name] = {
                    'original_rounded_4dp': original_class_ap[class_name],
                    'recomputed': float(item['ap']),
                    'absolute_difference': class_difference,
                }
            ap_parity[alias] = {
                'original_evaluator_mAP_rounded_4dp': original_map,
                'recomputed_full_precision_mAP': analyzed_map,
                'absolute_difference': difference,
                'tolerance': 0.000051,
                'per_class': class_parity,
                'result_file': result_path,
            }
    if sha256_file(args.config_file) != config_sha:
        raise RuntimeError('Baseline config changed during analysis')
    if sha256_file(args.checkpoint) != checkpoint_sha:
        raise RuntimeError('Baseline checkpoint changed during analysis')
    if sha256_file(args.asan_checkpoint) != asan_sha:
        raise RuntimeError('External ASAN checkpoint changed during analysis')

    if args.reuse_predictions_dir:
        warning = (
            '\n\n> Prediction cache identity is UNVERIFIED_REUSED_CACHE. '
            'The cache SHA256 is recorded, but the cache cannot be attributed '
            'to the supplied Baseline checkpoint without an external manifest.\n')
        for report_path in (
                os.path.join(output, 'final_error_analysis_report.md'),
                os.path.join(output, 'final_report',
                             'final_error_analysis_report.md')):
            with open(report_path, 'a') as stream:
                stream.write(warning)

    provenance_path = os.path.join(output, 'provenance.json')
    with open(provenance_path) as stream:
        provenance = json.load(stream)
    if sha256_file(args.checkpoint) != checkpoint_sha:
        raise RuntimeError('Baseline checkpoint changed during analysis')
    if sha256_file(args.asan_checkpoint) != asan_sha:
        raise RuntimeError('External ASAN checkpoint changed during analysis')
    provenance.update({
        'baseline_identity': 'A5-0 formal Baseline + external A4 ASAN',
        'checkpoint': os.path.abspath(args.checkpoint),
        'checkpoint_sha256': checkpoint_sha,
        'asan_checkpoint': os.path.abspath(args.asan_checkpoint),
        'asan_checkpoint_sha256': asan_sha,
        'config_file_sha256': config_sha,
        'git_sha': git_sha,
        'evaluation_mode': evaluation_mode,
        'prediction_identity_status': (
            'VERIFIED_CURRENT_RUN'
            if not args.reuse_predictions_dir else 'UNVERIFIED_REUSED_CACHE'),
        'voc_ap_parity': ap_parity,
        'evaluation_command': command,
        'formal_evaluator': TRAIN_EVALUATOR,
        'formal_evaluation_switches': {
            'SNORM_EXPERIMENT': 'ASAN_A0',
            'SNORM_INPUT_NORMALIZER': 'asan',
            'SNORM_STEPS': '6', 'SNORM_RES_W': '0.6',
            'SNORM_STEP6_SRC': '5', 'SNORM_EMA': '0.85',
            'SNORM_ABLATION': 'full', 'SNORM_KERNEL_MODE': 'default',
        },
        'prediction_dumps': {
            name: {
                'path': os.path.abspath(path),
                'sha256': sha256_file(path),
            }
            for name, path in prediction_paths.items()
        },
        'training_started': False,
        'checkpoint_modified': False,
    })
    write_json(provenance_path, provenance)
    audit = {
        'baseline_checkpoint_sha256': checkpoint_sha,
        'external_asan_checkpoint_sha256': asan_sha,
        'config_sha256': config_sha,
        'checkpoint_files_modified': False,
        'training_started': False,
        'evaluation_mode': evaluation_mode,
        'prediction_identity_status': (
            'VERIFIED_CURRENT_RUN'
            if not args.reuse_predictions_dir else 'UNVERIFIED_REUSED_CACHE'),
        'checkpoint_immutability_verified': True,
        'config_immutability_verified': True,
        'voc_ap_parity': ap_parity,
    }
    write_json(os.path.join(output, 'checkpoint_audit.json'), audit)
    print('[BASELINE ERROR ANALYSIS COMPLETE] ' + os.path.abspath(output))


if __name__ == '__main__':
    main()
