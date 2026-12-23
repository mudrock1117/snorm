import argparse
import csv
import datetime
import hashlib
import math
import os
import time
import copy
import itertools
import random
import signal
import subprocess


def _asan_alpha_oracle_parse_flag(name, default='0'):
    raw = os.environ.get(name, default).strip()
    if raw not in ('0', '1'):
        raise ValueError('%s must be 0 or 1, got %s' % (name, raw))
    return int(raw)


def _asan_alpha_oracle_read_summary(path):
    values = {}
    with open(path, 'r') as stream:
        for line in stream:
            line = line.strip()
            if not line or '=' not in line:
                continue
            key, value = line.split('=', 1)
            # Per-alpha display statistics intentionally repeat the alpha
            # key once per candidate. Final merged statistics are recomputed
            # from CSV rows, so these lines are not metadata.
            if key == 'alpha':
                continue
            if key in values:
                raise RuntimeError(
                    'Duplicate summary key %s in %s' % (key, path)
                )
            values[key] = value
    return values


def _asan_alpha_oracle_merge_shards():
    num_shards = int(os.environ.get(
        'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS', '1'
    ))
    if num_shards <= 1:
        raise RuntimeError(
            'SNORM_ASAN_ALPHA_ORACLE_MERGE requires '
            'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS > 1'
        )
    output_dir = os.environ.get(
        'SNORM_ASAN_ALPHA_ORACLE_AUDIT_DIR',
        './debug/asan_alpha_oracle_audit',
    )
    fieldnames = [
        'sample_id', 'd1',
        'utility_alpha_000', 'utility_alpha_025',
        'utility_alpha_050', 'utility_alpha_075',
        'utility_alpha_100', 'best_alpha', 'best_utility',
        'delta_best_vs_alpha100',
    ]
    alpha_grid = (
        ('000', 0.00), ('025', 0.25), ('050', 0.50),
        ('075', 0.75), ('100', 1.00),
    )
    merged_rows = []
    seen_sample_ids = set()
    declared_seed = None
    declared_global_count = None
    endpoint_alpha0_max = 0.0
    endpoint_alpha1_max = 0.0

    for shard_id in range(num_shards):
        suffix = 'shard%02d_of_%02d' % (shard_id, num_shards)
        csv_path = os.path.join(
            output_dir, 'asan_alpha_oracle_audit_%s.csv' % suffix
        )
        summary_path = os.path.join(
            output_dir, 'asan_alpha_oracle_summary_%s.txt' % suffix
        )
        if not os.path.isfile(csv_path):
            raise RuntimeError('Missing shard CSV: %s' % csv_path)
        if not os.path.isfile(summary_path):
            raise RuntimeError('Missing shard summary: %s' % summary_path)

        summary = _asan_alpha_oracle_read_summary(summary_path)
        required_summary_keys = (
            'dataset', 'source_only', 'degradation', 'NUM_SHARDS',
            'SHARD_ID', 'seed', 'global_candidate_count',
            'processed_sample_count', 'unique_sample_count',
            'endpoint_alpha0_max_abs', 'endpoint_alpha1_max_abs',
            'shard_summary_is_final',
        )
        missing_keys = [
            key for key in required_summary_keys if key not in summary
        ]
        if missing_keys:
            raise RuntimeError(
                'Shard summary missing keys %s: %s'
                % (','.join(missing_keys), summary_path)
            )
        if (summary['dataset'] != 'bdd_daytime_clear_train'
                or summary['source_only'] != 'True'
                or summary['degradation'] != 'mixed'):
            raise RuntimeError(
                'Shard summary is not the required source-only mixed audit: '
                '%s' % summary_path
            )
        if int(summary['NUM_SHARDS']) != num_shards:
            raise RuntimeError('NUM_SHARDS mismatch: %s' % summary_path)
        if int(summary['SHARD_ID']) != shard_id:
            raise RuntimeError('SHARD_ID mismatch: %s' % summary_path)
        if summary['shard_summary_is_final'] != 'False':
            raise RuntimeError(
                'Expected non-final shard summary: %s' % summary_path
            )
        shard_seed = int(summary['seed'])
        global_count = int(summary['global_candidate_count'])
        processed_count = int(summary['processed_sample_count'])
        unique_count = int(summary['unique_sample_count'])
        if processed_count < 0 or unique_count < 0 or global_count < 1:
            raise RuntimeError(
                'Invalid shard counts in %s' % summary_path
            )
        if declared_seed is None:
            declared_seed = shard_seed
            declared_global_count = global_count
        elif (declared_seed != shard_seed
                or declared_global_count != global_count):
            raise RuntimeError(
                'Shard seed/global count metadata mismatch: %s'
                % summary_path
            )
        endpoint0 = float(summary['endpoint_alpha0_max_abs'])
        endpoint1 = float(summary['endpoint_alpha1_max_abs'])
        if (not math.isfinite(endpoint0)
                or not math.isfinite(endpoint1)
                or endpoint0 < 0.0 or endpoint1 < 0.0):
            raise RuntimeError(
                'Invalid endpoint metadata in %s' % summary_path
            )
        endpoint_alpha0_max = max(endpoint_alpha0_max, endpoint0)
        endpoint_alpha1_max = max(endpoint_alpha1_max, endpoint1)

        shard_rows = []
        shard_sample_ids = set()
        with open(csv_path, 'r', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fieldnames:
                raise RuntimeError(
                    'Shard CSV schema mismatch: %s' % csv_path
                )
            for row in reader:
                sample_id = row['sample_id']
                if not sample_id:
                    raise RuntimeError(
                        'Empty sample_id in %s' % csv_path
                    )
                if sample_id in shard_sample_ids:
                    raise RuntimeError(
                        'Duplicate sample_id within shard: %s' % sample_id
                    )
                if sample_id in seen_sample_ids:
                    raise RuntimeError(
                        'Duplicate sample_id across shards: %s' % sample_id
                    )
                expected_shard = (
                    int(hashlib.sha1(
                        sample_id.encode('utf-8')
                    ).hexdigest()[:8], 16)
                    % num_shards
                )
                if expected_shard != shard_id:
                    raise RuntimeError(
                        'sample_id %s belongs to shard %d, not %d'
                        % (sample_id, expected_shard, shard_id)
                    )
                numeric_keys = fieldnames[1:]
                numeric = {}
                for key in numeric_keys:
                    numeric[key] = float(row[key])
                    if not math.isfinite(numeric[key]):
                        raise RuntimeError(
                            'Non-finite %s for sample_id %s'
                            % (key, sample_id)
                        )
                utilities = [
                    (alpha, numeric['utility_alpha_%s' % tag])
                    for tag, alpha in alpha_grid
                ]
                expected_best_alpha, expected_best_utility = max(
                    utilities, key=lambda item: (item[1], item[0])
                )
                if (abs(numeric['best_alpha'] - expected_best_alpha) > 1e-12
                        or abs(numeric['best_utility']
                               - expected_best_utility) > 1e-10
                        or abs(
                            numeric['delta_best_vs_alpha100']
                            - (
                                expected_best_utility
                                - numeric['utility_alpha_100']
                            )
                        ) > 1e-10):
                    raise RuntimeError(
                        'Inconsistent oracle fields for sample_id %s'
                        % sample_id
                    )
                shard_sample_ids.add(sample_id)
                seen_sample_ids.add(sample_id)
                shard_rows.append(row)
        if (len(shard_rows) != processed_count
                or len(shard_sample_ids) != unique_count):
            raise RuntimeError(
                'Shard CSV/summary count mismatch: %s' % csv_path
            )
        merged_rows.extend(shard_rows)

    if len(merged_rows) != declared_global_count:
        raise RuntimeError(
            'Merged row count %d does not match global_candidate_count %d'
            % (len(merged_rows), declared_global_count)
        )
    merged_rows.sort(key=lambda row: row['sample_id'])
    sample_count = len(merged_rows)
    utility_sums = {tag: 0.0 for tag, _ in alpha_grid}
    best_counts = {tag: 0 for tag, _ in alpha_grid}
    best_d1 = {tag: [] for tag, _ in alpha_grid}
    less_than_one_d1 = []
    alpha_one_best_d1 = []
    alpha100_vs_alpha000 = {'win': 0, 'tie': 0, 'loss': 0}
    oracle_utility_sum = 0.0

    for row in merged_rows:
        d1 = float(row['d1'])
        best_alpha = float(row['best_alpha'])
        best_utility = float(row['best_utility'])
        oracle_utility_sum += best_utility
        for tag, alpha in alpha_grid:
            utility_sums[tag] += float(row['utility_alpha_%s' % tag])
            if abs(best_alpha - alpha) <= 1e-12:
                best_counts[tag] += 1
                best_d1[tag].append(d1)
        if best_alpha < 1.0:
            less_than_one_d1.append(d1)
        else:
            alpha_one_best_d1.append(d1)
        difference = (
            float(row['utility_alpha_100'])
            - float(row['utility_alpha_000'])
        )
        if abs(difference) <= 1e-12:
            alpha100_vs_alpha000['tie'] += 1
        elif difference > 0.0:
            alpha100_vs_alpha000['win'] += 1
        else:
            alpha100_vs_alpha000['loss'] += 1

    mean_utilities = {
        tag: utility_sums[tag] / float(sample_count)
        for tag, _ in alpha_grid
    }
    oracle_mean = oracle_utility_sum / float(sample_count)
    alpha100_mean = mean_utilities['100']
    oracle_gain = oracle_mean - alpha100_mean
    gain_percentage = (
        100.0 * oracle_gain / abs(alpha100_mean)
        if alpha100_mean != 0.0 else 0.0
    )
    overall_best_alpha = max(
        alpha_grid,
        key=lambda item: (mean_utilities[item[0]], item[1]),
    )[1]

    def _mean(values):
        return (
            float(sum(values)) / float(len(values)) if values else 0.0
        )

    os.makedirs(output_dir, exist_ok=True)
    final_csv_path = os.path.join(
        output_dir, 'asan_alpha_oracle_audit.csv'
    )
    with open(final_csv_path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    summary_lines = [
        'dataset=bdd_daytime_clear_train',
        'source_only=True',
        'degradation=mixed',
        'NUM_SHARDS=%d' % num_shards,
        'seed=%d' % declared_seed,
        'global_candidate_count=%d' % declared_global_count,
        'processed_sample_count=%d' % sample_count,
        'unique_sample_count=%d' % len(seen_sample_ids),
        'N=%d' % sample_count,
        'utility=(class-consistent matched recall + mean matched IoU + '
        'mean matched confidence) / 3',
        'endpoint_alpha0_max_abs=%.12g' % endpoint_alpha0_max,
        'endpoint_alpha1_max_abs=%.12g' % endpoint_alpha1_max,
        'merged_summary_is_final=True',
    ]
    for tag, alpha in alpha_grid:
        summary_lines.append(
            'alpha=%.2f mean_utility=%.10f best_count=%d '
            'best_ratio=%.10f mean_d1=%.10f'
            % (
                alpha, mean_utilities[tag], best_counts[tag],
                float(best_counts[tag]) / float(sample_count),
                _mean(best_d1[tag]),
            )
        )
    summary_lines.extend([
        'overall_best_fixed_alpha=%.2f' % overall_best_alpha,
        'alpha1_mean_utility=%.10f' % alpha100_mean,
        'oracle_alpha_mean_utility=%.10f' % oracle_mean,
        'oracle_gain_over_alpha1=%.10f' % oracle_gain,
        'oracle_gain_percentage=%.10f' % gain_percentage,
        'oracle_gain_exceeds_step2_step6_0.0017=%s'
        % str(oracle_gain > 0.0017),
        'alpha1_vs_alpha0 win=%d tie=%d loss=%d'
        % (
            alpha100_vs_alpha000['win'],
            alpha100_vs_alpha000['tie'],
            alpha100_vs_alpha000['loss'],
        ),
        'alpha_less_than_1_count=%d ratio=%.10f mean_d1=%.10f'
        % (
            len(less_than_one_d1),
            float(len(less_than_one_d1)) / float(sample_count),
            _mean(less_than_one_d1),
        ),
        'alpha1_best_count=%d ratio=%.10f mean_d1=%.10f'
        % (
            len(alpha_one_best_d1),
            float(len(alpha_one_best_d1)) / float(sample_count),
            _mean(alpha_one_best_d1),
        ),
    ])
    final_summary_path = os.path.join(
        output_dir, 'asan_alpha_oracle_summary.txt'
    )
    with open(final_summary_path, 'w') as stream:
        stream.write('\n'.join(summary_lines) + '\n')
    print(
        '[ASAN ALPHA ORACLE MERGE] shards=%d samples=%d csv=%s summary=%s'
        % (
            num_shards, sample_count,
            final_csv_path, final_summary_path,
        )
    )


_asan_alpha_oracle_merge = _asan_alpha_oracle_parse_flag(
    'SNORM_ASAN_ALPHA_ORACLE_MERGE'
)
_asan_alpha_oracle_audit_early = _asan_alpha_oracle_parse_flag(
    'SNORM_ASAN_ALPHA_ORACLE_AUDIT'
)
if _asan_alpha_oracle_merge and _asan_alpha_oracle_audit_early:
    raise RuntimeError(
        'SNORM_ASAN_ALPHA_ORACLE_MERGE conflicts with '
        'SNORM_ASAN_ALPHA_ORACLE_AUDIT'
    )
if _asan_alpha_oracle_merge:
    _asan_alpha_oracle_merge_shards()
    raise SystemExit(0)


import numpy as np

# CUDA预初始化：在任何其他导入之前初始化CUDA，防止tensorflow导入失败污染CUDA上下文
if not os.environ.get('CUDA_VISIBLE_DEVICES'):
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# 降低显存碎片化风险：限制单次分配上限，避免大块分裂
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
import torch
# Under launch, init_distributed_mode() must select LOCAL_RANK before any CUDA
# context is created. Otherwise every process first allocates on logical GPU 0.
if int(os.environ.get('WORLD_SIZE', '1')) == 1:
    torch.cuda.init()
    torch.cuda.synchronize()
import torchvision
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from detection import utils
from detection.config import cfg as det_cfg
from detection.data.build import build_data_loaders
from detection.data.source_diversification import SourceAdaptiveDiversification
from detection.engine.eval import (
    evaluation, run_asan_alpha_oracle_audit,
    run_asan_source_step_audit,
    run_u2_d1_source_representation_diagnostic,
    run_u2_d2_source_stress_diagnostic,
)
from detection.modeling.build import build_detectors
from detection.utils import dist_utils
from diagnostics.small_anchor import load_small_anchor_checkpoint
from diagnostics.b1_protected import (
    B1_OUTPUT_LR,
    audit_b1_trainable_parameters,
    configure_b1_trainable_parameters,
)
from diagnostics.b2_protected import (
    B2_OUTPUT_LR,
    audit_b2_trainable_parameters,
    configure_b2_trainable_parameters,
)
from diagnostics.a3_protected import (
    ProtectedSmallAnchorStep,
    A4_OUTPUT_LR,
    A4_SHARED_CONV_LR,
    audit_a3_trainable_parameters,
    audit_a4_trainable_parameters,
    configure_a3_trainable_parameters,
    configure_a4_trainable_parameters,
)

#from saver_domain import Saver
import torch.nn.functional as F
from detection.modeling.norm.object_aware_ahdr import masked_gate_statistics
#from pro_utils import write_img, get_params
#from functions import conduct_transformations


global_step = 0
total_steps = 0
best_mAP = -1.0
global_start = 0
global_index = -1
global_end = False
sample_index_iter = 0

global_step_gan = 0
is_update_memory = False

current_foggy_mAP = 0.0
current_night_mAP = 0.0
best_sum_mAP = 0.0
best_step = -1
best_mAP = 0.0
best_foggy_mAP = 0.0
best_night_mAP = 0.0

###memory module
def normalize_image(x):
        return x[:,0:3,:,:]
    
def assemble_outputs_test(images, t_images, images_sa2, images_sa3):
    images = normalize_image(images).detach()
    t_images = normalize_image(t_images).detach()
    images_set = [images, t_images]
    if images_sa2 is not None:
        images_sa2 = normalize_image(images_sa2).detach()
        images_set += [images_sa2]
    if images_sa3 is not None:
        images_sa3 = normalize_image(images_sa3).detach()
        images_set += [images_sa3]

    row1 = torch.cat(images_set,3)
    return row1
    
def write_img(images, t_images, images_sa2, images_sa3, ep, model, is_test=False, image_dir='./results/MGUIT/test'):
    fimage_dir = image_dir + '/sunny_night/images'
    if not is_test:
        assembled_images = assemble_outputs(images, t_images, images_sa2, images_sa3)
    else:
        assembled_images = assemble_outputs_test(images, t_images, images_sa2, images_sa3)
    img_filename = '%s/gen_%05d.jpg' % (fimage_dir, ep)
    torchvision.utils.save_image(assembled_images / 2 + 0.5, img_filename, nrow=1)


def cosine_scheduler(eta_max, eta_min, current_step):
    y = eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(current_step / total_steps * math.pi))
    return y


def warmup_lr_scheduler(optimizer, warmup_iters, warmup_factor):
    def f(x):
        if x >= warmup_iters:
            return 1
        alpha = float(x) / warmup_iters
        return warmup_factor * (1 - alpha) + alpha

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def box_to_centers(boxes):
    x = boxes[:, 2] - boxes[:, 0]
    y = boxes[:, 3] - boxes[:, 1]
    centers = torch.stack((x, y), dim=1)
    return centers


def detach_features(features):
    if isinstance(features, torch.Tensor):
        return features.detach()
    return tuple([f.detach() for f in features])


def convert_sync_batchnorm(model):
    convert = False
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            convert = True
            break
    if convert:
        print('Convert to SyncBatchNorm')
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return model


def set_d1_frozen_detector_bn_eval(model):
    _experiment = os.environ.get('SNORM_EXPERIMENT', 'E0')
    _a5 = _experiment in (
        'ASAN_A5_DET_REFINE', 'ASAN_A5_SMALL_OBJECT_REFINE'
    )
    _asan_a1 = (
        _experiment == 'ASAN_A0'
        and os.environ.get(
            'SNORM_ASAN_FEATURE_CONSISTENCY', '0'
        ) == '1'
    )
    _asan_a3 = (
        _experiment == 'ASAN_A0'
        and os.environ.get(
            'SNORM_ASAN_AHDR_DET_SUPERVISION', '0'
        ) == '1'
    )
    _asan_a4 = (
        _experiment == 'ASAN_A0'
        and os.environ.get(
            'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0'
        ) == '1'
    )
    if (_experiment not in ('D1', 'D2', 'D3', 'CDFKD')
            and not _asan_a1 and not _asan_a3 and not _asan_a4
            and not _a5):
        return 0

    model_inner = model.module if hasattr(model, 'module') else model
    teacher = model_inner.teacher
    if _a5:
        frozen_detector_modules = (
            teacher.backbone_0,
            teacher.backbone_1,
            teacher.backbone_2,
            teacher.backbone_3,
            teacher.proj_norm,
            teacher.rpn_eval,
            teacher.box_head_eval,
        )
    else:
        frozen_detector_modules = (
            teacher.backbone_0,
            teacher.backbone_1,
            teacher.backbone_2,
            teacher.backbone_3,
            teacher.rpn_norm,
            teacher.box_head_norm,
            teacher.rpn_eval,
            teacher.box_head_eval,
        ) + ((teacher.proj_norm.render_net,)
             if (_asan_a3 or _asan_a4) else ())
    batch_norm_types = (
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.SyncBatchNorm,
    )
    frozen_batch_norms = []
    for detector_module in frozen_detector_modules:
        for module in detector_module.modules():
            if isinstance(module, batch_norm_types):
                module.eval()
                frozen_batch_norms.append(module)
    training_batch_norms = [
        module for module in frozen_batch_norms if module.training
    ]
    if training_batch_norms:
        raise RuntimeError(
            '[{}] frozen detector/AHDR BatchNorm/SyncBatchNorm remained '
            'in train mode'.format(
                'A5' if _a5 else (
                    'ASAN A4' if _asan_a4 else (
                    'ASAN A3' if _asan_a3 else (
                        'ASAN A1' if _asan_a1 else 'D1'
                    )
                    )
                )
            )
        )
    if _experiment in ('D1', 'D2') and not teacher.proj_norm.render_net.training:
        raise RuntimeError('[D1] render_net must remain in train mode')
    return len(frozen_batch_norms)


def _parameter_grad_norm(parameters):
    squared = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float().pow(2).sum()
        squared = value if squared is None else squared + value
    return 0.0 if squared is None else float(squared.sqrt().item())

def _capture_a5_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': None,
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state


def _restore_a5_rng_state(state):
    if not isinstance(state, dict):
        raise RuntimeError('[A5][resume] invalid RNG state')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                '[A5][resume] CUDA RNG state requires CUDA'
            )
        torch.cuda.set_rng_state(state['cuda'])


def _cdfkd_named_adapters(teacher):
    result = []
    if getattr(teacher, 'cdfkd_adapter', None) is not None:
        result.append(('cdfkd_adapter', teacher.cdfkd_adapter))
    if getattr(teacher, 'cdfkd_feature_adapter', None) is not None:
        result.append(('cdfkd_feature_adapter', teacher.cdfkd_feature_adapter))
    return result

def term_sig_hanlder(signum, frame):
    global global_end
    global_end = True


def train_one_epoch(model_det, model_tran, optimizers, lr_schedulers, train_loader, target_loader, device, epoch, print_freq=10, writer=None, test_func=None, save_func=None, \
det_cfg=None, args=None, i2i_cfg=None, save_cfg=None, eval_model=None, saver=None,\
a3_controller=None, resume_skip_iterations=0,
resume_rng_state=None):
    global global_step
    global global_start
    global global_index
    global global_end
    global sample_index_iter
    
    global global_step_gan
    global is_update_memory
    d1_detection_gradient_checked = False
    asan_a1_gradient_checked = False
    asan_a3_gradient_checked = False
    asan_a4_gradient_checked = False
    a5_gradient_checked = False
    _a5_rng_restored = resume_rng_state is None
    if resume_skip_iterations < 0:
        raise RuntimeError('[A5][resume] negative iteration skip')
    
    model_det.train()
    set_d1_frozen_detector_bn_eval(model_det)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr_model', utils.SmoothedValue(window_size=1, fmt='{value:.0e}'))
    #metric_logger.add_meter('lr_tran', utils.SmoothedValue(window_size=1, fmt='{value:.0e}'))
    metric_logger.add_meter('LAMBDA', utils.SmoothedValue(window_size=1, fmt='{value:.3f}'))
    if det_cfg.MODEL.MODE.TRAIN_PROCESS == 'S0':
        metric_logger.add_meter('det_loss_s', utils.SmoothedValue(window_size=1, fmt='{value:.3f}'))
    header = 'Epoch: [{}]'.format(epoch)
    
    motum_lr = 0.92
    motum_inter = 186#det_cfg.MODEL.MODE.UPDATE_TEACHER_INTER[global_index]
    update_tp_mark = det_cfg.MODEL.MODE.UPDATE_TP_MARK
    update_tp_internal = det_cfg.MODEL.MODE.UPDATE_TP_INTERNAL
    update_tp_matrix_mark = det_cfg.MODEL.MODE.UPDATE_TP_MATRIX_MARK
    update_tp_matrix_internal = det_cfg.MODEL.MODE.UPDATE_TP_MATRIX_INTERNAL

    ###
    target_loader_iter = (iter(target_loader)
                          if target_loader is not None else None)
    for _train_iteration_index, (
            images, img_metas, targets, sc_images, sc_trans,
            tr_images, tr_trans, g_masks
    ) in enumerate(metric_logger.log_every(
            train_loader, print_freq, header)):
        if _train_iteration_index < resume_skip_iterations:
            continue
        if not _a5_rng_restored:
            _restore_a5_rng_state(resume_rng_state)
            _a5_rng_restored = True
            if dist_utils.is_main_process():
                print(
                    '[A5][resume] skipped_consumed_iterations={} '
                    'next_iteration={}'.format(
                        resume_skip_iterations,
                        _train_iteration_index,
                    ),
                    flush=True,
                )
        if (os.environ.get('SNORM_EXPERIMENT', 'E0') == 'ASAN_A0'
                and _train_iteration_index == 1):
            print('[ASAN DEBUG] 23 second iteration entered', flush=True)
        if global_end:
             break
        global_step += 1
        global_start += 1
        start_time = time.time()
        
        _max_iters = getattr(det_cfg.SOLVER, "MAX_ITERS_EARLY_STOP", 0)
        if _max_iters > 0 and global_step >= _max_iters:
            print(f"[EARLY-STOP] global_step={global_step} >= MAX_ITERS_EARLY_STOP={_max_iters}, breaking.")
            global_end = True
            break
        for optimizer in optimizers:
            optimizer.zero_grad()
         
        images = images.to(device)
        sc_images = sc_images.to(device)
        g_masks = g_masks.to(device)
        tr_images = tr_images.to(device)
        s_targets = [t.to(device) for t in targets]
        _asan_debug_first_iteration = False
        _c1_stats = None
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C1':
            _c1_augment = SourceAdaptiveDiversification(
                det_cfg.C1_SOURCE_DIVERSIFICATION
            )
            images, _c1_stats = _c1_augment(images, img_metas, s_targets)
        
        if target_loader_iter is not None:
            try:
                t_images, t_img_metas, t_targets, t_sc_images, t_sc_trans, t_tr_images, t_tr_trans, t_g_masks = next(target_loader_iter)
            except StopIteration:
                target_loader_iter = iter(target_loader)
                t_images, t_img_metas, t_targets, t_sc_images, t_sc_trans, t_tr_images, t_tr_trans, t_g_masks = next(target_loader_iter)
            t_images = t_images.to(device)
            t_sc_images = t_sc_images.to(device)
            #t_tr_images = t_tr_images.to(device)
            t_g_masks = t_g_masks.to(device)
        
        if det_cfg.MODEL.MODE.TRAIN_PROCESS == 'S0':
            #print(global_step)
            is_update = False
            if epoch ==0 and global_step == 1:
                is_update = True
            if det_cfg.MODEL.MODE.PJOTYPE == 'BN':
                loss_dict_s0, outputs_s = model_det(tr_images, img_metas, s_targets, mode_training=0, step_iter=global_step, \
                                                    is_update=is_update, stsc_images=sc_images, stsc_trans=sc_trans)
                det_loss_s0 = sum(list(loss_dict_s0.values()))
                det_loss_s0.backward()
                metric_logger.update(det_loss_s=det_loss_s0)
                del det_loss_s0, loss_dict_s0, outputs_s
                torch.cuda.empty_cache()
            else:
                _exp_loop = os.environ.get('SNORM_EXPERIMENT', 'E0')
                if _exp_loop in (
                        'ASAN_A5_DET_REFINE',
                        'ASAN_A5_SMALL_OBJECT_REFINE'):
                    loss_dict_a5, outputs_a5 = model_det(
                        images, img_metas, s_targets,
                        mode_training=19, step_iter=global_step,
                        is_update=False,
                    )
                    if (set(loss_dict_a5.keys()) != {'a5_total'}
                            or outputs_a5 is None
                            or 'a5' not in outputs_a5):
                        raise RuntimeError(
                            '[A5] forward contract violation'
                        )
                    _a5_stats = outputs_a5['a5']
                    _a5_total = loss_dict_a5['a5_total']
                    if (_exp_loop == 'ASAN_A5_SMALL_OBJECT_REFINE'
                            and not a5_gradient_checked):
                        _small_audit = _a5_stats.get(
                            'small_object_audit'
                        )
                        if not isinstance(_small_audit, dict):
                            raise RuntimeError(
                                '[A5-1] small-object audit is unavailable'
                            )
                        if dist_utils.is_main_process():
                            print('[A5-1 FIRST-STEP RUNTIME AUDIT]')
                            for _branch in (
                                    'clean_rpn', 'clean_roi',
                                    'transformed_rpn',
                                    'transformed_roi'):
                                _values = _small_audit[_branch]
                                print(
                                    '{} gt={} small_gt={} positives={} '
                                    'small_positives={} mean_pos_weight='
                                    '{:.6f} cls={:.6f}->{:.6f} '
                                    'reg={:.6f}->{:.6f}'.format(
                                        _branch,
                                        _values['gt_count'],
                                        _values['small_gt_count'],
                                        _values['positive_count'],
                                        _values[
                                            'small_positive_count'],
                                        _values[
                                            'mean_positive_weight'],
                                        float(_values[
                                            'unweighted_cls_loss'
                                        ].item()),
                                        float(_values[
                                            'weighted_cls_loss'
                                        ].item()),
                                        float(_values[
                                            'unweighted_reg_loss'
                                        ].item()),
                                        float(_values[
                                            'weighted_reg_loss'
                                        ].item()),
                                    ),
                                    flush=True,
                                )
                    if (not _a5_total.requires_grad
                            or not bool(torch.isfinite(_a5_total).item())):
                        raise RuntimeError('[A5] invalid total loss')
                    if (_a5_stats['transformed_requires_grad']
                            or _a5_stats['clean_features_requires_grad']
                            or _a5_stats[
                                'transformed_features_requires_grad']):
                        raise RuntimeError(
                            '[A5] frozen representation graph was retained'
                        )
                    _a5_total.backward()
                    if not a5_gradient_checked:
                        _a5_inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _a5_teacher = _a5_inner.teacher
                        _a5_asan_grad = _parameter_grad_norm(
                            _a5_teacher.proj_norm.asan.parameters()
                        )
                        _a5_ahdr_grad = _parameter_grad_norm(
                            _a5_teacher.proj_norm.render_net.parameters()
                        )
                        _a5_backbone_grad = _parameter_grad_norm(
                            itertools.chain(
                                _a5_teacher.backbone_0.parameters(),
                                _a5_teacher.backbone_1.parameters(),
                                _a5_teacher.backbone_2.parameters(),
                                _a5_teacher.backbone_3.parameters(),
                            )
                        )
                        _a5_rpn_grad = _parameter_grad_norm(
                            _a5_teacher.rpn_norm.parameters()
                        )
                        _a5_roi_grad = _parameter_grad_norm(
                            _a5_teacher.box_head_norm.parameters()
                        )
                        if (_a5_asan_grad != 0.0
                                or _a5_ahdr_grad != 0.0
                                or _a5_backbone_grad != 0.0):
                            raise RuntimeError(
                                '[A5] frozen module received gradient'
                            )
                        if (_a5_rpn_grad <= 0.0 or _a5_roi_grad <= 0.0):
                            raise RuntimeError(
                                '[A5] RPN/ROI did not receive gradient'
                            )
                        if dist_utils.is_main_process():
                            print(
                                '[A5 GRAD AUDIT] ASAN grad=0 '
                                'AHDR grad=0 backbone grad=0 '
                                'RPN grad={:.6e} ROI grad={:.6e} PASS'
                                .format(_a5_rpn_grad, _a5_roi_grad),
                                flush=True,
                            )
                        a5_gradient_checked = True
                    metric_logger.update(a5_total=_a5_total)
                    if (dist_utils.is_main_process()
                            and global_step % max(1, print_freq) == 0):
                        print(
                            '[A5] step={} loss_clean={:.6f} '
                            'loss_transformed={:.6f} loss_total={:.6f} '
                            'clean_rpn={:.6f} clean_roi={:.6f} '
                            'trans_rpn={:.6f} trans_roi={:.6f} '
                            'clean_rpn_components={} '
                            'clean_roi_components={} '
                            'trans_rpn_components={} '
                            'trans_roi_components={}'.format(
                                global_step,
                                float(_a5_stats[
                                    'loss_clean'].item()),
                                float(_a5_stats[
                                    'loss_transformed'].item()),
                                float(_a5_stats['loss_total'].item()),
                                float(_a5_stats['clean_rpn'].item()),
                                float(_a5_stats['clean_roi'].item()),
                                float(_a5_stats[
                                    'transformed_rpn'].item()),
                                float(_a5_stats[
                                    'transformed_roi'].item()),
                                dict((key, float(value.item()))
                                     for key, value in _a5_stats[
                                         'clean_rpn_components'].items()),
                                dict((key, float(value.item()))
                                     for key, value in _a5_stats[
                                         'clean_roi_components'].items()),
                                dict((key, float(value.item()))
                                     for key, value in _a5_stats[
                                         'transformed_rpn_components'].items()),
                                dict((key, float(value.item()))
                                     for key, value in _a5_stats[
                                         'transformed_roi_components'].items()),
                            ),
                            flush=True,
                        )
                    del _a5_total, loss_dict_a5, outputs_a5, _a5_stats
                    torch.cuda.empty_cache()
                elif _exp_loop == 'ASAN_A0':
                    loss_dict_as, outputs_as = model_det(
                        images, img_metas, s_targets,
                        mode_training=18, step_iter=global_step,
                        is_update=False,
                    )
                    if not getattr(
                            model_det, '_asan_native_debug_received', False):
                        print(
                            '[ASAN DEBUG] 15 trainer received loss',
                            flush=True,
                        )
                        model_det._asan_native_debug_received = True
                    if (outputs_as is None
                            or not isinstance(outputs_as, dict)
                            or 'asan_a0' not in outputs_as):
                        raise RuntimeError(
                            'ASAN_A0 forward contract violation: expected '
                            'source-only ASAN loss dictionary but received %r'
                            % (outputs_as,)
                        )
                    if set(loss_dict_as.keys()) != {'asan_total'}:
                        raise RuntimeError(
                            'ASAN_A0 forward contract violation: optimization '
                            'loss keys must be {asan_total}, got %s'
                            % sorted(loss_dict_as.keys())
                        )
                    _as = outputs_as['asan_a0']
                    _required_as = {
                        'loss_total', 'loss_rec', 'loss_ssim', 'loss_edge',
                        'loss_identity', 'alpha_mean',
                    }
                    _asan_a1_active = (
                        os.environ.get(
                            'SNORM_ASAN_FEATURE_CONSISTENCY', '0'
                        ) == '1'
                    )
                    _asan_a2_active = (
                        _asan_a1_active
                        and os.environ.get(
                            'SNORM_ASAN_OBJECT_AWARE_FEAT', '0'
                        ) == '1'
                    )
                    _asan_a3_active = (
                        os.environ.get(
                            'SNORM_ASAN_AHDR_DET_SUPERVISION', '0'
                        ) == '1'
                    )
                    _asan_a4_active = (
                        os.environ.get(
                            'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0'
                        ) == '1'
                    )
                    if _asan_a1_active:
                        _required_as.update({
                            'loss_feat', 'weighted_feat',
                        })
                    if _asan_a2_active:
                        _required_as.update({
                            'loss_feat_obj', 'loss_feat_bg',
                            'object_fraction', 'valid_object_images',
                            'total_gt_boxes', 'object_mask_sum',
                            'valid_mask_sum', 'mask_audit_passed',
                        })
                    if _asan_a3_active:
                        _required_as.update({
                            'det_loss_raw', 'det_loss_rpn_cls',
                            'det_loss_rpn_box', 'det_loss_roi_cls',
                            'det_loss_roi_box', 'weighted_det',
                            'detector_bn_unchanged',
                        })
                    if _asan_a4_active:
                        _required_as.update({
                            'loss_a0', 'loss_ahdr_guide',
                            'weighted_ahdr_guide',
                            'asan_residual_abs_mean',
                            'teacher_residual_abs_mean',
                            'teacher_requires_grad',
                            'teacher_state_unchanged',
                            'a4_source_shape', 'a4_teacher_shape',
                            'a4_source_range', 'a4_teacher_range',
                        })
                    _missing_as = sorted(_required_as - set(_as.keys()))
                    if _missing_as:
                        raise RuntimeError(
                            'ASAN_A0 forward contract violation: missing %s'
                            % _missing_as
                        )
                    total_as = loss_dict_as['asan_total']
                    if not total_as.requires_grad:
                        raise RuntimeError(
                            'ASAN_A0 forward contract violation: loss_total '
                            'does not require grad'
                        )
                    _asan_debug_first_iteration = bool(
                        _as.get('debug_first', False)
                    )
                    if not getattr(
                            model_det, '_asan_forward_contract_logged', False):
                        if dist_utils.is_main_process():
                            print(
                                '[ASAN A0 FORWARD] loss dictionary received'
                            )
                            print(
                                '[ASAN A0 FORWARD] loss_total '
                                'requires_grad=True'
                            )
                        model_det._asan_forward_contract_logged = True
                    _a3_det_to_asan_grad = None
                    _a3_audit_completed_this_batch = False
                    _a3_audit_memory_first = False
                    if (_asan_a3_active
                            and not asan_a3_gradient_checked):
                        if target_loader is not None:
                            raise RuntimeError(
                                '[ASAN A3] target_loader must be None'
                            )
                        _a3_audit_memory_first = bool(
                            _as.get('a3_memory_log_first', False)
                        )
                        _a3_inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _a3_teacher = _a3_inner.teacher
                        _a3_asan_parameters = list(
                            _a3_teacher.proj_norm.asan.parameters()
                        )
                        _a3_detector_parameters = list(itertools.chain(
                            _a3_teacher.backbone_0.parameters(),
                            _a3_teacher.backbone_1.parameters(),
                            _a3_teacher.backbone_2.parameters(),
                            _a3_teacher.backbone_3.parameters(),
                            _a3_teacher.rpn_norm.parameters(),
                            _a3_teacher.box_head_norm.parameters(),
                        ))
                        _a3_ahdr_parameters = list(
                            _a3_teacher.proj_norm.render_net.parameters()
                        )
                        if os.environ.get(
                                'SNORM_ASAN_A3_RECOMPUTE_DEBUG', '0'
                        ) == '1':
                            os.environ[
                                '_SNORM_ASAN_A3_RECOMPUTE_TRACE_ACTIVE'
                            ] = '1'
                        _as['det_loss_raw'].backward()
                        _a3_det_to_asan_grad = _parameter_grad_norm(
                            _a3_asan_parameters
                        )
                        _a3_detector_grad = _parameter_grad_norm(
                            _a3_detector_parameters
                        )
                        _a3_ahdr_grad = _parameter_grad_norm(
                            _a3_ahdr_parameters
                        )
                        if (_a3_audit_memory_first
                                and dist_utils.is_main_process()
                                and torch.cuda.is_available()):
                            print(
                                '[ASAN A3 MEMORY] '
                                'after_det_audit_backward allocated={} '
                                'reserved={} max_allocated={}'.format(
                                    int(torch.cuda.memory_allocated()),
                                    int(torch.cuda.memory_reserved()),
                                    int(torch.cuda.max_memory_allocated()),
                                ),
                                flush=True,
                            )
                        if (not math.isfinite(_a3_det_to_asan_grad)
                                or _a3_det_to_asan_grad <= 0.0):
                            raise RuntimeError(
                                '[ASAN A3] detection loss has no gradient '
                                'path to ASAN'
                            )
                        for _a3_name, _a3_parameters, _a3_grad_norm in (
                                ('detector', _a3_detector_parameters,
                                 _a3_detector_grad),
                                ('AHDR', _a3_ahdr_parameters,
                                 _a3_ahdr_grad)):
                            if any(
                                    parameter.requires_grad
                                    for parameter in _a3_parameters):
                                raise RuntimeError(
                                    '[ASAN A3] %s parameters are trainable'
                                    % _a3_name
                                )
                            if _a3_grad_norm != 0.0:
                                raise RuntimeError(
                                    '[ASAN A3] frozen %s received gradient '
                                    '%.6e' % (
                                        _a3_name, _a3_grad_norm
                                    )
                                )
                        _a3_trainable_count = sum(
                            parameter.numel()
                            for parameter in _a3_asan_parameters
                            if parameter.requires_grad
                        )
                        if _a3_trainable_count != 1713:
                            raise RuntimeError(
                                '[ASAN A3] ASAN trainable parameter count '
                                'must be 1713'
                            )
                        if not _as['detector_bn_unchanged']:
                            raise RuntimeError(
                                '[ASAN A3] frozen BN state audit failed'
                            )
                        print(
                            '[ASAN A3 DET-GRAD AUDIT]\n'
                            'det_to_asan_grad_norm={:.6e}\n'
                            'asan_trainable_params={}\n'
                            'detector_param_grad={:.6e}\n'
                            'ahdr_param_grad={:.6e}\n'
                            'bn_state_unchanged=True\n'
                            'target_loader=None\n'
                            'PASS'.format(
                                _a3_det_to_asan_grad,
                                _a3_trainable_count,
                                _a3_detector_grad,
                                _a3_ahdr_grad,
                            ),
                            flush=True,
                        )
                        for optimizer in optimizers:
                            optimizer.zero_grad()
                        del total_as, loss_dict_as, outputs_as, _as
                        if (_a3_audit_memory_first
                                and dist_utils.is_main_process()
                                and torch.cuda.is_available()):
                            print(
                                '[ASAN A3 MEMORY] '
                                'after_det_audit_release allocated={} '
                                'reserved={} max_allocated={}'.format(
                                    int(torch.cuda.memory_allocated()),
                                    int(torch.cuda.memory_reserved()),
                                    int(torch.cuda.max_memory_allocated()),
                                ),
                                flush=True,
                            )
                        loss_dict_as, outputs_as = model_det(
                            images, img_metas, s_targets,
                            mode_training=18, step_iter=global_step,
                            is_update=False,
                        )
                        if (set(loss_dict_as.keys()) != {'asan_total'}
                                or outputs_as is None
                                or 'asan_a0' not in outputs_as):
                            raise RuntimeError(
                                '[ASAN A3] fresh training forward contract '
                                'violation'
                            )
                        _as = outputs_as['asan_a0']
                        total_as = loss_dict_as['asan_total']
                        if (not total_as.requires_grad
                                or not bool(torch.isfinite(total_as).item())):
                            raise RuntimeError(
                                '[ASAN A3] fresh total loss is invalid'
                            )
                        print(
                            '[ASAN A3] fresh forward resampled degradation={} '
                            'for the formal optimizer update; audit forward '
                            'does not count as training'.format(
                                _as['degradation']
                            ),
                            flush=True,
                        )
                        asan_a3_gradient_checked = True
                        _a3_audit_completed_this_batch = True
                    if _asan_debug_first_iteration:
                        print('[ASAN DEBUG] 16 backward begin', flush=True)
                        if (os.environ.get(
                                'SNORM_ASAN_DEBUG_SYNC', '0') == '1'
                                and total_as.is_cuda):
                            torch.cuda.synchronize()
                    total_as.backward()
                    if _a3_audit_completed_this_batch:
                        os.environ.pop(
                            '_SNORM_ASAN_A3_RECOMPUTE_TRACE_ACTIVE', None
                        )
                    if (_asan_a3_active
                            and (_a3_audit_memory_first or _as.get(
                                'a3_memory_log_first', False))
                            and dist_utils.is_main_process()
                            and torch.cuda.is_available()):
                        print(
                            '[ASAN A3 MEMORY] after_backward allocated={} '
                            'reserved={} max_allocated={}'.format(
                                int(torch.cuda.memory_allocated()),
                                int(torch.cuda.memory_reserved()),
                                int(torch.cuda.max_memory_allocated()),
                            ),
                            flush=True,
                        )
                    if _asan_debug_first_iteration:
                        print('[ASAN DEBUG] 17 backward complete', flush=True)
                        if (os.environ.get(
                                'SNORM_ASAN_DEBUG_SYNC', '0') == '1'
                                and total_as.is_cuda):
                            torch.cuda.synchronize()
                    if (_asan_a3_active
                            and _a3_audit_completed_this_batch):
                        _a3_total_grad = _parameter_grad_norm(
                            _a3_asan_parameters
                        )
                        if (not math.isfinite(_a3_total_grad)
                                or _a3_total_grad <= 0.0):
                            raise RuntimeError(
                                '[ASAN A3] fresh total loss produced no '
                                'ASAN gradient'
                            )
                        print(
                            '[ASAN A3 TOTAL-GRAD AUDIT] '
                            'asan_total_grad_norm={:.6e} > 0'.format(
                                _a3_total_grad
                            ),
                            flush=True,
                        )
                    if (_asan_a4_active
                            and not asan_a4_gradient_checked):
                        _a4_inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _a4_teacher = _a4_inner.teacher
                        _a4_asan_parameters = list(
                            _a4_teacher.proj_norm.asan.parameters()
                        )
                        _a4_detector_parameters = list(itertools.chain(
                            _a4_teacher.backbone_0.parameters(),
                            _a4_teacher.backbone_1.parameters(),
                            _a4_teacher.backbone_2.parameters(),
                            _a4_teacher.backbone_3.parameters(),
                            _a4_teacher.rpn_norm.parameters(),
                            _a4_teacher.box_head_norm.parameters(),
                        ))
                        _a4_ahdr_parameters = list(
                            _a4_teacher.proj_norm.render_net.parameters()
                        )
                        _a4_asan_grad = _parameter_grad_norm(
                            _a4_asan_parameters
                        )
                        _a4_detector_grad = _parameter_grad_norm(
                            _a4_detector_parameters
                        )
                        _a4_ahdr_grad = _parameter_grad_norm(
                            _a4_ahdr_parameters
                        )
                        _a4_trainable = sum(
                            parameter.numel()
                            for parameter in _a4_asan_parameters
                            if parameter.requires_grad
                        )
                        _a4_total = float(
                            _as['loss_total'].detach().item()
                        )
                        _a4_expected = (
                            float(_as['loss_a0'].detach().item())
                            + float(
                                _as['weighted_ahdr_guide'].detach().item()
                            )
                        )
                        if target_loader is not None:
                            raise RuntimeError(
                                '[ASAN A4] target_loader must be None'
                            )
                        if _a4_trainable != 1713:
                            raise RuntimeError(
                                '[ASAN A4] ASAN trainable parameter count '
                                'must be 1713, got {}'.format(_a4_trainable)
                            )
                        if (not math.isfinite(_a4_asan_grad)
                                or _a4_asan_grad <= 0.0):
                            raise RuntimeError(
                                '[ASAN A4] guidance produced no ASAN gradient'
                            )
                        if (_a4_detector_grad != 0.0
                                or _a4_ahdr_grad != 0.0):
                            raise RuntimeError(
                                '[ASAN A4] frozen detector/AHDR received grad'
                            )
                        if any(
                                parameter.requires_grad
                                for parameter in itertools.chain(
                                    _a4_detector_parameters,
                                    _a4_ahdr_parameters,
                                )):
                            raise RuntimeError(
                                '[ASAN A4] detector/AHDR must stay frozen'
                            )
                        if (bool(_as['teacher_requires_grad'])
                                or not bool(
                                    _as['teacher_state_unchanged']
                                )):
                            raise RuntimeError(
                                '[ASAN A4] teacher read-only audit failed'
                            )
                        if abs(_a4_total - _a4_expected) > 1e-6:
                            raise RuntimeError(
                                '[ASAN A4] loss formula mismatch'
                            )
                        if dist_utils.is_main_process():
                            if not getattr(
                                    model_det,
                                    '_asan_a4_teacher_logged',
                                    False):
                                print(
                                    '[ASAN A4 TEACHER] source_shape={} '
                                    'teacher_shape={} source_range={} '
                                    'teacher_range={} '
                                    'teacher_residual_abs_mean={:.6e} '
                                    'eta=0.10 lambda=0.05'.format(
                                        _as['a4_source_shape'],
                                        _as['a4_teacher_shape'],
                                        _as['a4_source_range'],
                                        _as['a4_teacher_range'],
                                        float(
                                            _as[
                                                'teacher_residual_abs_mean'
                                            ].detach().item()
                                        ),
                                    ),
                                    flush=True,
                                )
                                model_det._asan_a4_teacher_logged = True
                            print(
                                '[ASAN A4 GRAD AUDIT] asan_grad={:.6e} '
                                'detector_grad={:.6e} ahdr_grad={:.6e} '
                                'teacher_requires_grad=False '
                                'teacher_state_unchanged=True PASS'.format(
                                    _a4_asan_grad, _a4_detector_grad,
                                    _a4_ahdr_grad,
                                ),
                                flush=True,
                            )
                        asan_a4_gradient_checked = True
                    if (_asan_a1_active
                            and not asan_a1_gradient_checked):
                        if _asan_a2_active:
                            _a2_loss_obj = float(
                                _as['loss_feat_obj'].detach().item()
                            )
                            _a2_loss_bg = float(
                                _as['loss_feat_bg'].detach().item()
                            )
                            _a2_loss_feat = float(
                                _as['loss_feat'].detach().item()
                            )
                            _a2_weighted_feat = float(
                                _as['weighted_feat'].detach().item()
                            )
                            _a2_object_fraction = float(
                                _as['object_fraction'].detach().item()
                            )
                            _a2_object_sum = float(
                                _as['object_mask_sum'].item()
                            )
                            _a2_valid_sum = float(
                                _as['valid_mask_sum'].item()
                            )
                            _a2_finite = all(math.isfinite(value) for value in (
                                _a2_loss_obj, _a2_loss_bg,
                                _a2_loss_feat, _a2_weighted_feat,
                                _a2_object_fraction,
                                _a2_object_sum, _a2_valid_sum,
                            ))
                            if not _a2_finite:
                                raise RuntimeError(
                                    '[ASAN A2] non-finite mask/loss audit'
                                )
                            if (not _as['mask_audit_passed']
                                    or _a2_valid_sum <= 0.0
                                    or _a2_object_fraction < 0.0
                                    or _a2_object_fraction > 1.0 + 1e-6):
                                raise RuntimeError(
                                    '[ASAN A2] invalid object/valid mask audit'
                                )
                            if (int(_as['total_gt_boxes']) > 0
                                    and _a2_object_sum <= 0.0):
                                raise RuntimeError(
                                    '[ASAN A2] GT batch has empty object mask'
                                )
                            if abs(
                                    _a2_loss_feat
                                    - (_a2_loss_obj + 0.1 * _a2_loss_bg)
                            ) > 1e-6:
                                raise RuntimeError(
                                    '[ASAN A2] object-aware loss formula '
                                    'mismatch'
                                )
                            if abs(
                                    _a2_weighted_feat
                                    - 0.05 * _a2_loss_feat
                            ) > 1e-6:
                                raise RuntimeError(
                                    '[ASAN A2] weighted feature loss '
                                    'mismatch'
                                )
                        _a1_inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _a1_teacher = _a1_inner.teacher
                        _a1_asan_grad = _parameter_grad_norm(
                            _a1_teacher.proj_norm.asan.parameters()
                        )
                        _a1_backbone_parameters = list(itertools.chain(
                            _a1_teacher.backbone_0.parameters(),
                            _a1_teacher.backbone_1.parameters(),
                            _a1_teacher.backbone_2.parameters(),
                            _a1_teacher.backbone_3.parameters(),
                        ))
                        _a1_rpn_parameters = list(itertools.chain(
                            _a1_teacher.rpn_norm.parameters(),
                            _a1_teacher.rpn_eval.parameters(),
                        ))
                        _a1_roi_parameters = list(itertools.chain(
                            _a1_teacher.box_head_norm.parameters(),
                            _a1_teacher.box_head_eval.parameters(),
                        ))
                        _a1_ahdr_parameters = list(
                            _a1_teacher.proj_norm.render_net.parameters()
                        )
                        _a1_backbone_grad = _parameter_grad_norm(
                            _a1_backbone_parameters
                        )
                        _a1_rpn_grad = _parameter_grad_norm(
                            _a1_rpn_parameters
                        )
                        _a1_roi_grad = _parameter_grad_norm(
                            _a1_roi_parameters
                        )
                        _a1_ahdr_grad = _parameter_grad_norm(
                            _a1_ahdr_parameters
                        )
                        _asan_feature_label = (
                            'ASAN A2' if _asan_a2_active else 'ASAN A1'
                        )
                        if _a1_asan_grad <= 0.0:
                            raise RuntimeError(
                                '[%s] feature objective produced no '
                                'ASAN gradient' % _asan_feature_label
                            )
                        _a1_frozen_groups = (
                            ('backbone', _a1_backbone_parameters,
                             _a1_backbone_grad),
                            ('RPN', _a1_rpn_parameters, _a1_rpn_grad),
                            ('ROI', _a1_roi_parameters, _a1_roi_grad),
                            ('AHDR', _a1_ahdr_parameters, _a1_ahdr_grad),
                        )
                        for (_a1_name, _a1_parameters,
                             _a1_grad_norm) in _a1_frozen_groups:
                            if any(
                                    parameter.requires_grad
                                    for parameter in _a1_parameters):
                                raise RuntimeError(
                                    '[%s] %s parameters are trainable'
                                    % (_asan_feature_label, _a1_name)
                                )
                            if _a1_grad_norm != 0.0:
                                raise RuntimeError(
                                    '[%s] frozen %s received gradient %.6e'
                                    % (
                                        _asan_feature_label, _a1_name,
                                        _a1_grad_norm,
                                    )
                                )
                        print(
                            '[{} GRADIENT AUDIT] '
                            'asan={:.6e} backbone={:.6e} rpn={:.6e} '
                            'roi={:.6e} ahdr={:.6e}'.format(
                                _asan_feature_label,
                                _a1_asan_grad, _a1_backbone_grad,
                                _a1_rpn_grad, _a1_roi_grad,
                                _a1_ahdr_grad,
                            ),
                            flush=True,
                        )
                        asan_a1_gradient_checked = True
                    metric_logger.update(asan_total=total_as)
                    if (dist_utils.is_main_process()
                            and global_step % max(1, print_freq) == 0):
                        if _asan_a4_active:
                            print(
                                '[ASAN A4 TRAIN] step={} degradation={} '
                                'asan_total={:.6f} asan_a0={:.6f} '
                                'asan_rec={:.6f} asan_ssim={:.6f} '
                                'asan_edge={:.6f} asan_identity={:.6f} '
                                'ahdr_guide={:.6f} '
                                'weighted_ahdr_guide={:.6f} '
                                'asan_residual_abs_mean={:.6f} '
                                'teacher_residual_abs_mean={:.6f} '
                                'alpha_mean={:.6f}'.format(
                                    global_step, _as['degradation'],
                                    float(_as['loss_total'].detach().item()),
                                    float(_as['loss_a0'].detach().item()),
                                    float(_as['loss_rec'].detach().item()),
                                    float(_as['loss_ssim'].detach().item()),
                                    float(_as['loss_edge'].detach().item()),
                                    float(
                                        _as['loss_identity'].detach().item()
                                    ),
                                    float(
                                        _as['loss_ahdr_guide']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['weighted_ahdr_guide']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['asan_residual_abs_mean']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['teacher_residual_abs_mean']
                                        .detach().item()
                                    ),
                                    float(_as['alpha_mean'].detach().item()),
                                )
                            )
                        elif _asan_a3_active:
                            print(
                                '[ASAN A3 TRAIN] step={} degradation={} '
                                'asan_total={:.6f} asan_rec={:.6f} '
                                'asan_ssim={:.6f} asan_edge={:.6f} '
                                'asan_identity={:.6f} '
                                'det_loss_raw={:.6f} '
                                'det_loss_rpn_cls={:.6f} '
                                'det_loss_rpn_box={:.6f} '
                                'det_loss_roi_cls={:.6f} '
                                'det_loss_roi_box={:.6f} '
                                'weighted_det={:.6f} alpha_mean={:.6f}'
                                .format(
                                    global_step, _as['degradation'],
                                    float(_as['loss_total'].detach().item()),
                                    float(_as['loss_rec'].detach().item()),
                                    float(_as['loss_ssim'].detach().item()),
                                    float(_as['loss_edge'].detach().item()),
                                    float(
                                        _as['loss_identity'].detach().item()
                                    ),
                                    float(
                                        _as['det_loss_raw'].detach().item()
                                    ),
                                    float(
                                        _as['det_loss_rpn_cls']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['det_loss_rpn_box']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['det_loss_roi_cls']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['det_loss_roi_box']
                                        .detach().item()
                                    ),
                                    float(
                                        _as['weighted_det'].detach().item()
                                    ),
                                    float(_as['alpha_mean'].detach().item()),
                                )
                            )
                        elif _asan_a2_active:
                            print(
                                '[ASAN A2 TRAIN] step={} degradation={} '
                                'asan_total={:.6f} asan_rec={:.6f} '
                                'asan_ssim={:.6f} asan_edge={:.6f} '
                                'asan_identity={:.6f} asan_feat={:.6f} '
                                'asan_feat_obj={:.6f} '
                                'asan_feat_bg={:.6f} '
                                'weighted_feat={:.6f} alpha_mean={:.6f} '
                                'object_fraction={:.6f} '
                                'valid_object_images={} total_gt_boxes={}'
                                .format(
                                    global_step, _as['degradation'],
                                    float(_as['loss_total'].detach().item()),
                                    float(_as['loss_rec'].detach().item()),
                                    float(_as['loss_ssim'].detach().item()),
                                    float(_as['loss_edge'].detach().item()),
                                    float(_as['loss_identity'].detach().item()),
                                    float(_as['loss_feat'].detach().item()),
                                    float(
                                        _as['loss_feat_obj'].detach().item()
                                    ),
                                    float(
                                        _as['loss_feat_bg'].detach().item()
                                    ),
                                    float(
                                        _as['weighted_feat'].detach().item()
                                    ),
                                    float(_as['alpha_mean'].detach().item()),
                                    float(
                                        _as['object_fraction'].detach().item()
                                    ),
                                    int(_as['valid_object_images']),
                                    int(_as['total_gt_boxes']),
                                )
                            )
                        elif _asan_a1_active:
                            print(
                                '[ASAN A1 TRAIN] step={} degradation={} '
                                'asan_total={:.6f} asan_rec={:.6f} '
                                'asan_ssim={:.6f} asan_edge={:.6f} '
                                'asan_identity={:.6f} asan_feat={:.6f} '
                                'weighted_feat={:.6f} alpha_mean={:.6f}'
                                .format(
                                    global_step, _as['degradation'],
                                    float(_as['loss_total'].detach().item()),
                                    float(_as['loss_rec'].detach().item()),
                                    float(_as['loss_ssim'].detach().item()),
                                    float(_as['loss_edge'].detach().item()),
                                    float(_as['loss_identity'].detach().item()),
                                    float(_as['loss_feat'].detach().item()),
                                    float(
                                        _as['weighted_feat'].detach().item()
                                    ),
                                    float(_as['alpha_mean'].detach().item()),
                                )
                            )
                        else:
                            print(
                                '[ASAN A0 TRAIN] step={} degradation={} '
                                'asan_total={:.6f} asan_rec={:.6f} '
                                'asan_ssim={:.6f} asan_edge={:.6f} '
                                'asan_identity={:.6f} alpha_mean={:.6f}'
                                .format(
                                    global_step, _as['degradation'],
                                    float(_as['loss_total'].detach().item()),
                                    float(_as['loss_rec'].detach().item()),
                                    float(_as['loss_ssim'].detach().item()),
                                    float(_as['loss_edge'].detach().item()),
                                    float(
                                        _as['loss_identity'].detach().item()
                                    ),
                                    float(_as['alpha_mean'].detach().item()),
                                )
                            )
                    del total_as, loss_dict_as, outputs_as
                    torch.cuda.empty_cache()
                elif _exp_loop == 'B2':
                    loss_dict_det, outputs_det = model_det(
                        images, img_metas, s_targets,
                        mode_training=14,
                        step_iter=global_step,
                        stpd_images=tr_images,
                        is_update=False,
                    )
                    det_only = sum(
                        value for key, value in loss_dict_det.items()
                        if not key.startswith('b2_')
                    )
                    _required_detection_losses = {
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    }
                    _missing = sorted(
                        _required_detection_losses - set(loss_dict_det.keys())
                    )
                    if _missing:
                        raise RuntimeError(
                            'B2 source detection losses missing: %s' % _missing
                        )
                    total_loss = sum(loss_dict_det.values())
                    total_loss.backward()
                    metric_logger.update(det_loss_s=total_loss)
                    _log_interval = int(det_cfg.B2_OBJECT_AWARE.LOG_INTERVAL)
                    if (
                            dist_utils.is_main_process()
                            and global_step % max(1, _log_interval) == 0):
                        _b2 = outputs_det['b2']
                        _gate = _b2['gate'].detach()
                        _coef = _b2['coefficient'].detach()
                        _masks = _b2['masks']
                        _obj_mean, _obj_std, _obj_count = (
                            masked_gate_statistics(
                                _gate, _masks['object_mask']
                            )
                        )
                        _small_mean, _small_std, _small_count = (
                            masked_gate_statistics(
                                _gate, _masks['small_support']
                            )
                        )
                        _bg_mean, _bg_std, _bg_count = (
                            masked_gate_statistics(
                                _gate, _masks['background_mask']
                            )
                        )
                        _inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _gate_grad_sq = 0.0
                        for _parameter in (
                                _inner.teacher.selective_ahdr_gate.parameters()):
                            if _parameter.grad is not None:
                                _gate_grad_sq += float(
                                    _parameter.grad.detach().pow(2).sum().item()
                                )
                        print(
                            '[B2 TRAIN] step={} total={:.6f} det={:.6f}'.format(
                                global_step,
                                float(total_loss.detach().item()),
                                float(det_only.detach().item()),
                            )
                        )
                        for _name in (
                                'b2_object_floor', 'b2_small_floor',
                                'b2_background', 'b2_tv',
                                'b2_global_anchor'):
                            print('[B2 TRAIN] {}={:.8f}'.format(
                                _name,
                                float(loss_dict_det[_name].detach().item()),
                            ))
                        print(
                            '[B2 MASK] object_coverage={:.6f} '
                            'small_coverage={:.6f} num_objects={} '
                            'num_small_objects={}'.format(
                                float(_masks['object_mask'].mean().item()),
                                float(_masks['small_support'].mean().item()),
                                sum(_masks['num_objects']),
                                sum(_masks['num_small_objects']),
                            )
                        )
                        print('[B2 GATE] global mean/std/min/max =', (
                            float(_gate.mean().item()),
                            float(_gate.std().item()),
                            float(_gate.min().item()),
                            float(_gate.max().item()),
                        ))
                        print('[B2 GATE] object mean/std =', (
                            float(_obj_mean.item()), float(_obj_std.item())
                        ))
                        print('[B2 GATE] small mean/std =', (
                            float(_small_mean.item()), float(_small_std.item())
                        ))
                        print('[B2 GATE] background mean/std =', (
                            float(_bg_mean.item()), float(_bg_std.item())
                        ))
                        print('[B2 GATE] alpha*M mean/std =', (
                            float(_coef.mean().item()),
                            float(_coef.std().item()),
                        ))
                        print('[B2 GATE] grad norm =',
                              math.sqrt(_gate_grad_sq))
                        print('[B2 TRAIN] group LRs =', [
                            (group.get('name'), group['lr'])
                            for group in optimizers[0].param_groups
                        ])
                    del total_loss, det_only, loss_dict_det, outputs_det
                    torch.cuda.empty_cache()
                elif _exp_loop == 'B1':
                    loss_dict_det, outputs_det = model_det(
                        images, img_metas, s_targets,
                        mode_training=13,
                        step_iter=global_step,
                        stpd_images=tr_images,
                        is_update=False,
                    )
                    det_only = sum(
                        value for key, value in loss_dict_det.items()
                        if not key.startswith('b1_')
                    )
                    _required_detection_losses = {
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    }
                    _missing_detection_losses = sorted(
                        _required_detection_losses - set(loss_dict_det.keys())
                    )
                    if _missing_detection_losses:
                        raise RuntimeError(
                            'B1 source detection losses missing: %s'
                            % _missing_detection_losses
                        )
                    total_loss = sum(list(loss_dict_det.values()))
                    total_loss.backward()
                    metric_logger.update(det_loss_s=total_loss)
                    _log_interval = int(det_cfg.SELECTIVE_AHDR.LOG_INTERVAL)
                    if (
                            dist_utils.is_main_process()
                            and global_step % max(1, _log_interval) == 0):
                        _b1 = outputs_det['b1']
                        _gate = _b1['gate'].detach()
                        _coef = _b1['coefficient'].detach()
                        _inner = (
                            model_det.module if hasattr(model_det, 'module')
                            else model_det
                        )
                        _gate_grad_sq = 0.0
                        for _parameter in (
                                _inner.teacher.selective_ahdr_gate.parameters()):
                            if _parameter.grad is not None:
                                _gate_grad_sq += float(
                                    _parameter.grad.detach().pow(2).sum().item()
                                )
                        _loss_values = {
                            key: float(value.detach().item())
                            for key, value in loss_dict_det.items()
                        }
                        print('[B1 TRAIN] step={} total={:.6f} det={:.6f}'.format(
                            global_step, float(total_loss.detach().item()),
                            float(det_only.detach().item())
                        ))
                        print('[B1 TRAIN] losses =', _loss_values)
                        print('[B1 TRAIN] gate mean/std/min/max =', (
                            float(_gate.mean().item()),
                            float(_gate.std().item()),
                            float(_gate.min().item()),
                            float(_gate.max().item()),
                        ))
                        print('[B1 TRAIN] alpha*M mean/std =', (
                            float(_coef.mean().item()),
                            float(_coef.std().item()),
                        ))
                        print('[B1 TRAIN] gate grad norm =',
                              math.sqrt(_gate_grad_sq))
                        print('[B1 TRAIN] group LRs =', [
                            (group.get('name'), group['lr'])
                            for group in optimizers[0].param_groups
                        ])
                    del total_loss, det_only, loss_dict_det, outputs_det
                    torch.cuda.empty_cache()
                elif _exp_loop == 'C3V2':
                    loss_dict_det, outputs_det = model_det(
                        tr_images, img_metas, s_targets,
                        mode_training=16, step_iter=global_step,
                        is_update=False,
                    )
                    required_detection_losses = {
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    }
                    missing = sorted(
                        required_detection_losses - set(loss_dict_det.keys())
                    )
                    if missing:
                        raise RuntimeError(
                            'C3-V2 source detection losses missing: %s' % missing
                        )
                    selected_detection_loss = sum(
                        value for key, value in loss_dict_det.items()
                        if key != 'c3v2_benefit_predictor'
                    )
                    total_loss = sum(loss_dict_det.values())
                    total_loss.backward()
                    metric_logger.update(det_loss_s=total_loss)
                    if (dist_utils.is_main_process()
                            and global_step % max(
                                1, int(
                                    det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.LOG_INTERVAL
                                )
                            ) == 0):
                        c3v2 = outputs_det['c3v2']
                        alpha = c3v2['alpha'].detach().view(-1)
                        logits = c3v2['logits'].detach().view(-1)
                        benefit = c3v2['benefit'].detach().view(-1)
                        positive = c3v2['benefit_target'].detach().view(-1)
                        positive_mask = positive > 0.5
                        negative_mask = ~positive_mask
                        alpha_pos = (
                            float(alpha[positive_mask].mean().item())
                            if bool(positive_mask.any().item()) else float('nan')
                        )
                        alpha_neg = (
                            float(alpha[negative_mask].mean().item())
                            if bool(negative_mask.any().item()) else float('nan')
                        )
                        alpha_gap = (
                            alpha_pos - alpha_neg
                            if alpha_pos == alpha_pos and alpha_neg == alpha_neg
                            else float('nan')
                        )
                        print(
                            '[C3V2 TRAIN] step={} total={:.6f} '
                            'selected_det={:.6f}'.format(
                                global_step, float(total_loss.detach().item()),
                                float(selected_detection_loss.detach().item()),
                            )
                        )
                        print('[C3V2 ALPHA] mean/std/min/max =', (
                            float(alpha.mean().item()),
                            float(alpha.std(unbiased=False).item()),
                            float(alpha.min().item()),
                            float(alpha.max().item()),
                        ))
                        print('[C3V2 ALPHA] pos/neg/gap logit_std =', (
                            alpha_pos, alpha_neg, alpha_gap,
                            float(logits.std(unbiased=False).item()),
                        ))
                        print('[C3V2 BENEFIT] mean/std/positive/negative =', (
                            float(benefit.mean().item()),
                            float(benefit.std(unbiased=False).item()),
                            float(positive.mean().item()),
                            float((1.0 - positive).mean().item()),
                        ))
                        print('[C3V2 BENEFIT] predictor_loss/accuracy =', (
                            float(c3v2['predictor_loss'].item()),
                            float(c3v2['predictor_accuracy'].item()),
                        ))
                        print('[C3V2 DETECTION] base/ahdr =', (
                            float(c3v2['base_detection_loss'].mean().item()),
                            float(c3v2['ahdr_detection_loss'].mean().item()),
                        ))
                    del total_loss, selected_detection_loss
                    del loss_dict_det, outputs_det
                    torch.cuda.empty_cache()
                elif _exp_loop == 'C3':
                    loss_dict_det, outputs_det = model_det(
                        tr_images, img_metas, s_targets,
                        mode_training=15, step_iter=global_step,
                        is_update=False,
                    )
                    required_detection_losses = {
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    }
                    missing = sorted(
                        required_detection_losses - set(loss_dict_det.keys())
                    )
                    if missing:
                        raise RuntimeError(
                            'C3 source detection losses missing: %s' % missing
                        )
                    selected_detection_loss = sum(
                        value for key, value in loss_dict_det.items()
                        if key != 'c3_benefit_predictor'
                    )
                    total_loss = sum(loss_dict_det.values())
                    total_loss.backward()
                    metric_logger.update(det_loss_s=total_loss)
                    if (dist_utils.is_main_process()
                            and global_step % max(
                                1, int(det_cfg.C3_DETECTION_BENEFIT.LOG_INTERVAL)
                            ) == 0):
                        c3 = outputs_det['c3']
                        alpha = c3['alpha'].detach().view(-1)
                        benefit = c3['benefit'].detach().view(-1)
                        positive = c3['benefit_target'].detach().view(-1)
                        print(
                            '[C3 TRAIN] step={} total={:.6f} '
                            'selected_det={:.6f}'.format(
                                global_step, float(total_loss.detach().item()),
                                float(selected_detection_loss.detach().item()),
                            )
                        )
                        print('[C3 ALPHA] mean/std/min/max =', (
                            float(alpha.mean().item()),
                            float(alpha.std(unbiased=False).item()),
                            float(alpha.min().item()),
                            float(alpha.max().item()),
                        ))
                        print('[C3 BENEFIT] mean/std/positive/negative =', (
                            float(benefit.mean().item()),
                            float(benefit.std(unbiased=False).item()),
                            float(positive.mean().item()),
                            float((1.0 - positive).mean().item()),
                        ))
                        print('[C3 BENEFIT] predictor_loss/accuracy =', (
                            float(c3['predictor_loss'].item()),
                            float(c3['predictor_accuracy'].item()),
                        ))
                        print('[C3 DETECTION] base/ahdr =', (
                            float(c3['base_detection_loss'].mean().item()),
                            float(c3['ahdr_detection_loss'].mean().item()),
                        ))
                    del total_loss, selected_detection_loss
                    del loss_dict_det, outputs_det
                    torch.cuda.empty_cache()
                elif _exp_loop == 'D4':
                    # D4 intentionally does NOT optimize the legacy AHDR
                    # reconstruction/attention objectives. The complete E2
                    # render path is frozen; only the zero-init final adapter
                    # receives task gradients from the frozen detector.
                    loss_dict_d4, _ = model_det(
                        tr_images, img_metas, s_targets,
                        mode_training=1,
                        step_iter=global_step,
                        is_update=False,
                    )

                    _d4_required_losses = (
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    )
                    _d4_missing_losses = [
                        key for key in _d4_required_losses
                        if key not in loss_dict_d4
                    ]
                    if _d4_missing_losses:
                        raise RuntimeError(
                            '[D4] detection losses missing: %s'
                            % _d4_missing_losses
                        )

                    d4_rpn_loss = (
                        loss_dict_d4['rpn_cls_loss_w']
                        + loss_dict_d4['rpn_reg_loss_w']
                    )
                    d4_roi_loss = (
                        loss_dict_d4['rcnn_cls_loss_w']
                        + loss_dict_d4['rcnn_reg_loss_w']
                    )
                    d4_det_loss = d4_rpn_loss + d4_roi_loss
                    d4_det_loss.backward()

                    _d4_inner = (
                        model_det.module
                        if hasattr(model_det, 'module') else model_det
                    )
                    _d4_proj = _d4_inner.teacher.proj_norm
                    _d4_adapter_parameters = [
                        parameter
                        for parameter in _d4_proj.d4_adapter.parameters()
                        if parameter.requires_grad
                    ]

                    _d4_grad_sq = 0.0
                    _d4_grad_present = False
                    for _d4_parameter in _d4_adapter_parameters:
                        if _d4_parameter.grad is not None:
                            _d4_grad_present = True
                            _d4_grad_sq += float(
                                _d4_parameter.grad.detach().pow(2).sum().item()
                            )
                    _d4_grad_norm = math.sqrt(_d4_grad_sq)

                    if not _d4_grad_present or _d4_grad_norm <= 0.0:
                        raise RuntimeError(
                            '[D4] frozen-detector task loss produced no '
                            'adapter gradient'
                        )

                    metric_logger.update(det_loss_s=d4_det_loss)

                    if (dist_utils.is_main_process()
                            and global_step % max(1, print_freq) == 0):
                        _d4_stats = getattr(
                            _d4_proj, '_d4_last_stats', None
                        )
                        if _d4_stats is None:
                            raise RuntimeError(
                                '[D4] residual statistics unavailable'
                            )
                        print(
                            '[D4] step={} raw_rpn_loss={:.6f} '
                            'raw_roi_loss={:.6f} raw_det_loss={:.6f} '
                            'adapter_grad_norm={:.8f} '
                            'correction_mean={:.8f} '
                            'correction_max={:.8f}'.format(
                                global_step,
                                float(d4_rpn_loss.detach().item()),
                                float(d4_roi_loss.detach().item()),
                                float(d4_det_loss.detach().item()),
                                _d4_grad_norm,
                                float(_d4_stats[
                                    'correction_abs_mean'].item()),
                                float(_d4_stats[
                                    'correction_abs_max'].item()),
                            )
                        )

                    del d4_rpn_loss, d4_roi_loss, d4_det_loss
                    del loss_dict_d4
                    torch.cuda.empty_cache()


                elif _exp_loop == 'CDFKD':
                    loss_dict_cdfkd, outputs_cdfkd = model_det(
                        images, img_metas, s_targets, mode_training=17,
                        step_iter=global_step, is_update=False,
                    )
                    _cdfkd = outputs_cdfkd['cdfkd']
                    _det_keys = (
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    )
                    _missing = [key for key in _det_keys
                                if key not in loss_dict_cdfkd]
                    if _missing:
                        raise RuntimeError(
                            '[CDFKD] detection losses missing: %s' % _missing
                        )
                    raw_det_loss = (sum(_cdfkd['rpn_losses'].values())
                                    + sum(_cdfkd['box_losses'].values()))
                    raw_global_loss = _cdfkd['loss_global']
                    raw_instance_loss = _cdfkd['loss_instance']
                    raw_hard_loss = _cdfkd['loss_hard_object']
                    raw_anchor_loss = (
                        _cdfkd.get('e2_anchor_raw', raw_global_loss * 0.0)
                        * float(_cdfkd.get('e2_anchor_weight', 0.0))
                    )
                    raw_consistency_loss = (
                        _cdfkd.get('e2_consistency_raw', raw_global_loss * 0.0)
                        * float(_cdfkd.get('e2_consistency_weight', 0.0))
                    )
                    raw_object_feature_loss = (
                        _cdfkd.get('object_feature_raw', raw_global_loss * 0.0)
                        * float(_cdfkd.get('object_feature_weight', 0.0))
                    )
                    raw_adapter_anchor_loss = (
                        _cdfkd.get('adapter_anchor_raw', raw_global_loss * 0.0)
                        * float(_cdfkd.get('adapter_anchor_weight', 0.0))
                    )
                    total_cdfkd_loss = (
                        sum(loss_dict_cdfkd.values()) + raw_anchor_loss
                        + raw_consistency_loss + raw_object_feature_loss
                        + raw_adapter_anchor_loss
                    )
                    total_cdfkd_loss.backward()

                    _cdfkd_inner = (model_det.module
                                    if hasattr(model_det, 'module')
                                    else model_det)
                    _rgb_adapter = _cdfkd_inner.teacher.cdfkd_adapter
                    _feature_adapter = _cdfkd_inner.teacher.cdfkd_feature_adapter
                    _rgb_grad = (_parameter_grad_norm(_rgb_adapter.parameters())
                                 if _rgb_adapter is not None else 0.0)
                    _feature_grad = (_parameter_grad_norm(_feature_adapter.parameters())
                                     if _feature_adapter is not None else 0.0)
                    _render_grad = _parameter_grad_norm(
                        _cdfkd_inner.teacher.proj_norm.render_net.parameters()
                    )
                    _detector_grad = _parameter_grad_norm(
                        itertools.chain(
                            _cdfkd_inner.teacher.backbone_0.parameters(),
                            _cdfkd_inner.teacher.backbone_1.parameters(),
                            _cdfkd_inner.teacher.backbone_2.parameters(),
                            _cdfkd_inner.teacher.backbone_3.parameters(),
                            _cdfkd_inner.teacher.rpn_norm.parameters(),
                            _cdfkd_inner.teacher.box_head_norm.parameters(),
                        )
                    )
                    if _rgb_grad + _feature_grad <= 0.0:
                        raise RuntimeError(
                            '[CDFKD] losses produced no adapter gradient'
                        )
                    _cdfkd_joint = bool(
                        _cdfkd_inner.teacher.cdfkd_config.get(
                            'e2_joint', False
                        )
                    )
                    if _cdfkd_joint:
                        if _render_grad <= 0.0:
                            raise RuntimeError(
                                '[CDFKD JOINT] E2 render received no gradient'
                            )
                        if _detector_grad != 0.0:
                            raise RuntimeError(
                                '[CDFKD JOINT] frozen detector received '
                                'gradient: {:.6e}'.format(_detector_grad)
                            )
                    elif _render_grad != 0.0 or _detector_grad != 0.0:
                        raise RuntimeError(
                            '[CDFKD] frozen E2/detector received gradients: '
                            'render={:.6e}, detector={:.6e}'.format(
                                _render_grad, _detector_grad
                            )
                        )

                    metric_logger.update(det_loss_s=total_cdfkd_loss)
                    metric_logger.update(raw_det_loss=raw_det_loss)
                    metric_logger.update(raw_global_loss=raw_global_loss)
                    metric_logger.update(raw_instance_loss=raw_instance_loss)
                    metric_logger.update(raw_hard_loss=raw_hard_loss)
                    if (dist_utils.is_main_process()
                            and global_step % max(1, print_freq) == 0):
                        print(
                            '[CDFKD TRAIN] step={} total={:.6f} det={:.6f} '
                            'global={:.6f} instance={:.6f} hard={:.6f}'.format(
                                global_step,
                                float(total_cdfkd_loss.detach().item()),
                                float(raw_det_loss.detach().item()),
                                float(raw_global_loss.detach().item()),
                                float(raw_instance_loss.detach().item()),
                                float(raw_hard_loss.detach().item()),
                            )
                        )
                        if bool(_cdfkd_inner.teacher.cdfkd_config.get(
                                'e2_anchor', False)):
                            print(
                                '[E2 ANCHOR] raw={:.8e} weight={:.4f} '
                                'weighted={:.8e}'.format(
                                    float(_cdfkd['e2_anchor_raw'].item()),
                                    float(_cdfkd['e2_anchor_weight']),
                                    float(raw_anchor_loss.detach().item()),
                                )
                            )
                        if bool(_cdfkd_inner.teacher.cdfkd_config.get(
                                'e2_consistency', False)):
                            print(
                                '[E2 CONSISTENCY] raw={:.8e} weight={:.4f} '
                                'weighted={:.8e}'.format(
                                    float(_cdfkd['e2_consistency_raw'].detach().item()),
                                    float(_cdfkd['e2_consistency_weight']),
                                    float(raw_consistency_loss.detach().item()),
                                )
                            )
                        if bool(_cdfkd_inner.teacher.cdfkd_config.get(
                                'object_feature_consistency', False)):
                            print(
                                '[OBJECT FEATURE] raw={:.8e} weight={:.4f} '
                                'weighted={:.8e}'.format(
                                    float(_cdfkd['object_feature_raw'].detach().item()),
                                    float(_cdfkd['object_feature_weight']),
                                    float(raw_object_feature_loss.detach().item()),
                                )
                            )
                        if bool(_cdfkd_inner.teacher.cdfkd_config.get(
                                'adapter_anchor', False)):
                            print(
                                '[ADAPTER ANCHOR] raw={:.8e} weight={:.4f} '
                                'weighted={:.8e}'.format(
                                    float(_cdfkd['adapter_anchor_raw'].detach().item()),
                                    float(_cdfkd['adapter_anchor_weight']),
                                    float(raw_adapter_anchor_loss.detach().item()),
                                )
                            )
                        _hard = _cdfkd['hard_object_stats']
                        if _hard is not None:
                            print('[CDFKD HARD] positive_rois={} mean_gt_prob={:.6f} '
                                  'mean_hardness={:.6f} weight_mean/min/max='
                                  '{:.6f}/{:.6f}/{:.6f} hard_loss={:.6f}'.format(
                                      _hard['positive_rois'],
                                      float(_hard['mean_gt_prob'].item()),
                                      float(_hard['mean_hardness'].item()),
                                      float(_hard['weight_mean'].item()),
                                      float(_hard['weight_min'].item()),
                                      float(_hard['weight_max'].item()),
                                      float(_hard['hard_loss'].item())))
                        print(
                            '[CDFKD GRAD] rgb/feature/render/detector = '
                            '{:.6e}/{:.6e}/{:.6e}/{:.6e}'.format(
                                _rgb_grad, _feature_grad, _render_grad, _detector_grad
                            )
                        )
                        for _name, _module in _cdfkd_named_adapters(_cdfkd_inner.teacher):
                            _res = _module.last_residual
                            print('[CDFKD {} RESIDUAL] mean_abs/max_abs = {:.6e}/{:.6e}'.format(
                                _name, float(_res.abs().mean().item()), float(_res.abs().max().item())))
                        print('[CDFKD SOURCE]', _cdfkd['diversification'])
                        _advdiag = _cdfkd.get('advsp_diagnostics')
                        if _advdiag is not None:
                            def _advsp_pair(_stats):
                                if _stats is None or _stats.get('mean') is None:
                                    return 'n/a'
                                return '{:.4e}/{:.4e}'.format(
                                    float(_stats['mean'].item()),
                                    float(_stats['max'].item()),
                                )
                            for _factor_name in ('alpha', 'beta', 'gamma'):
                                _fd = _advdiag['factors'].get(_factor_name)
                                if _fd is None:
                                    continue
                                print(
                                    '[ADVSP FACTOR] {} before={}; after={}; '
                                    'update={}; clamp_fraction={:.4f}'.format(
                                        _factor_name,
                                        _advsp_pair(_fd['before']),
                                        _advsp_pair(_fd['after']),
                                        _advsp_pair(_fd['update']),
                                        float(_fd['clamp_fraction'].item()),
                                    )
                                )
                                print('[ADVSP GRAD] {} abs_mean/max={}'.format(
                                    _factor_name, _advsp_pair(_fd['grad'])
                                ))
                            print(
                                '[ADVSP IMAGE] delta mean/min/max='
                                '{:.4e}/{:.4e}/{:.4e} rendered_diff mean/max='
                                '{:.4e}/{:.4e}'.format(
                                    float(_advdiag['delta_mean'].item()),
                                    float(_advdiag['delta_min'].item()),
                                    float(_advdiag['delta_max'].item()),
                                    float(_advdiag['image_diff_mean'].item()),
                                    float(_advdiag['image_diff_max'].item()),
                                )
                            )
                            _adv_mu = float(
                                _cdfkd_inner.teacher.cdfkd_config['advsp_mu']
                            )
                            _gate = _advdiag.get('detection_gate')
                            _effective_mu = _advdiag.get('effective_mu')
                            if bool(_cdfkd_inner.teacher.cdfkd_config.get(
                                    'detection_benefit_gate', False)):
                                print(
                                    '[ADVSP DETECTION GATE] clean_gt_conf={:.6f} '
                                    'adv_gt_conf={:.6f} clean_pos={} adv_pos={} '
                                    'raw_drop={:.6f} excess_drop={:.6f} '
                                    'relative_drop={:.6f} sensitivity={:.4f} '
                                    'gate={:.6f} floor={:.4f} margin={:.4f} '
                                    'effective_mu={:.6f}'.format(
                                        float(_advdiag['clean_gt_conf'].item()),
                                        float(_advdiag['adv_gt_conf'].item()),
                                        int(_advdiag['clean_positive_rois']),
                                        int(_advdiag['adv_positive_rois']),
                                        float(_advdiag['raw_detection_drop'].item()),
                                        float(_advdiag['excess_detection_drop'].item()),
                                        float(_advdiag['relative_detection_drop'].item()),
                                        float(_cdfkd_inner.teacher.cdfkd_config[
                                            'detection_gate_sensitivity']),
                                        float(_gate.item()),
                                        float(_cdfkd_inner.teacher.cdfkd_config[
                                            'detection_gate_floor']),
                                        float(_cdfkd_inner.teacher.cdfkd_config[
                                            'detection_gate_margin']),
                                        float(_effective_mu.item()),
                                    )
                                )
                            _logged_mu = (
                                float(_effective_mu.item())
                                if _effective_mu is not None else _adv_mu
                            )
                            print(
                                '[ADVSP LOSS] clean={:.6f} adv={:.6f} '
                                'mu={:.4f} effective_mu={:.6f} '
                                'total={:.6f}'.format(
                                    float(_cdfkd['advsp_clean_loss'].item()),
                                    float(_cdfkd['advsp_adv_loss'].item()),
                                    _adv_mu,
                                    _logged_mu,
                                    float((_cdfkd['advsp_clean_loss'] +
                                           _logged_mu *
                                           _cdfkd['advsp_adv_loss']).item()),
                                )
                            )
                    del total_cdfkd_loss, loss_dict_cdfkd, outputs_cdfkd
                    torch.cuda.empty_cache()
                elif _exp_loop in ('D1', 'D2', 'D3'):
                    # Preserve the legacy AHDR reconstruction/attention losses
                    # exactly, then add a separate frozen-detector guidance
                    # forward.  mode_training=1 reaches ModuleSet mode=5,
                    # whose features_prev.detach() protects the early backbone
                    # while keeping the render_net -> detector autograd path.
                    loss_dict_s3, _ = model_det(
                        images, img_metas, s_targets, mode_training=10,
                        outputs_teacher=None, moe_mark=0,
                        stpd_images=tr_images, stpd_trans=tr_trans,
                        step_iter=global_step,
                    )
                    det_loss_s3 = 100 * sum(list(loss_dict_s3.values()))
                    det_loss_s3.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model_det.parameters(), max_norm=1.0
                    )

                    loss_dict_s5, _ = model_det(
                        images, img_metas, s_targets, mode_training=11,
                        outputs_teacher=None, moe_mark=2,
                        stpd_images=tr_images, stpd_trans=tr_trans,
                        step_iter=global_step,
                    )
                    det_loss_s5 = 100 * sum(list(loss_dict_s5.values()))
                    det_loss_s5.backward()

                    loss_dict_d1, _ = model_det(
                        tr_images, img_metas, s_targets, mode_training=1,
                        step_iter=global_step, is_update=False,
                    )
                    _d1_required_losses = (
                        'rpn_cls_loss_w', 'rpn_reg_loss_w',
                        'rcnn_cls_loss_w', 'rcnn_reg_loss_w',
                    )
                    _d1_missing_losses = [
                        key for key in _d1_required_losses
                        if key not in loss_dict_d1
                    ]
                    if _d1_missing_losses:
                        raise RuntimeError(
                            '[D1] detection losses missing: %s'
                            % _d1_missing_losses
                        )
                    d1_rpn_loss = (
                        loss_dict_d1['rpn_cls_loss_w']
                        + loss_dict_d1['rpn_reg_loss_w']
                    )
                    d1_roi_loss = (
                        loss_dict_d1['rcnn_cls_loss_w']
                        + loss_dict_d1['rcnn_reg_loss_w']
                    )
                    d1_det_loss = d1_rpn_loss + d1_roi_loss
                    if _exp_loop == 'D3':
                        _d1_det_weight = float(os.environ.get(
                            'SNORM_D3_DET_WEIGHT', '0.01'
                        ))
                    elif _exp_loop == 'D2':
                        _d1_det_weight = float(os.environ.get(
                            'SNORM_D2_DET_WEIGHT', '0.005'
                        ))
                    else:
                        _d1_det_weight = float(os.environ.get(
                            'SNORM_D1_DET_WEIGHT', '0.01'
                        ))
                    if _d1_det_weight <= 0.0:
                        raise RuntimeError(
                            '[D1] SNORM_D1_DET_WEIGHT must be positive'
                        )
                    weighted_d1_det_loss = _d1_det_weight * d1_det_loss

                    _d1_should_check_grad = (
                        not d1_detection_gradient_checked
                        or global_step % max(1, print_freq) == 0
                    )
                    _d1_detection_grad_norm = None
                    if _d1_should_check_grad:
                        _d1_inner = (
                            model_det.module
                            if hasattr(model_det, 'module') else model_det
                        )
                        _d1_render_parameters = [
                            parameter for parameter in
                            _d1_inner.teacher.proj_norm.render_net.parameters()
                            if parameter.requires_grad
                        ]
                        _d1_grads_before = [
                            (parameter.grad.detach().clone()
                             if parameter.grad is not None else None)
                            for parameter in _d1_render_parameters
                        ]

                    # This is the real DDP-compatible backward.  The optional
                    # snapshots above measure only the gradient increment from
                    # detection guidance without invoking autograd.grad(),
                    # which would bypass DDP's normal reducer contract.
                    weighted_d1_det_loss.backward()

                    d2_anchor_loss = None
                    weighted_d2_anchor_loss = None

                    if _d1_should_check_grad:
                        _d1_grad_sq = 0.0
                        _d1_grad_present = False
                        for _d1_parameter, _d1_before in zip(
                                _d1_render_parameters, _d1_grads_before):
                            _d1_after = _d1_parameter.grad
                            if _d1_after is not None:
                                _d1_increment = _d1_after.detach()
                                if _d1_before is not None:
                                    _d1_increment = (
                                        _d1_increment - _d1_before
                                    )
                                _d1_grad_present = True
                                _d1_grad_sq += float(
                                    _d1_increment.pow(2).sum().item()
                                )
                        _d1_detection_grad_norm = math.sqrt(_d1_grad_sq)
                        if (not _d1_grad_present
                                or _d1_detection_grad_norm <= 0.0):
                            raise RuntimeError(
                                '[D1] detection guidance produced no '
                                'render_net gradient'
                            )
                        d1_detection_gradient_checked = True

                    # D2 keeps the E2 initialization as a parameter-space trust
                    # region without an additional six-step teacher forward.
                    # Apply this only after measuring the detection-only gradient.
                    if _exp_loop == 'D2':
                        _d2_anchor_weight = float(os.environ.get(
                            'SNORM_D2_ANCHOR_WEIGHT', '10.0'
                        ))
                        if _d2_anchor_weight <= 0.0:
                            raise RuntimeError('[D2] anchor weight must be positive')
                        _d2_terms = []
                        for _d2_p in _d1_render_parameters:
                            if not hasattr(_d2_p, '_d2_e2_anchor'):
                                raise RuntimeError('[D2] missing E2 render_net anchor')
                            _d2_terms.append(
                                (_d2_p - _d2_p._d2_e2_anchor).pow(2).mean()
                            )
                        d2_anchor_loss = sum(_d2_terms) / max(1, len(_d2_terms))
                        weighted_d2_anchor_loss = _d2_anchor_weight * d2_anchor_loss
                        weighted_d2_anchor_loss.backward()

                    raw_ahdr_loss = det_loss_s3 + det_loss_s5
                    total_d1_loss = raw_ahdr_loss + weighted_d1_det_loss
                    if weighted_d2_anchor_loss is not None:
                        total_d1_loss = total_d1_loss + weighted_d2_anchor_loss
                    metric_logger.update(det_loss_s=total_d1_loss)
                    metric_logger.update(det_loss_s3=det_loss_s3)
                    if (dist_utils.is_main_process()
                            and _d1_should_check_grad):
                        print(
                            '[{}] step={} raw_ahdr_loss={:.6f} '.format(
                                _exp_loop, global_step,
                                float(raw_ahdr_loss.detach().item())) +
                            'raw_rpn_loss={:.6f} raw_roi_loss={:.6f} '
                            'raw_det_loss={:.6f} det_weight={:.6f} '
                            'weighted_det_loss={:.6f} '
                            'render_grad_norm={:.8f}'.format(
                                float(d1_rpn_loss.detach().item()),
                                float(d1_roi_loss.detach().item()),
                                float(d1_det_loss.detach().item()),
                                _d1_det_weight,
                                float(weighted_d1_det_loss.detach().item()),
                                _d1_detection_grad_norm,
                            )
                        )
                        if _exp_loop == 'D2':
                            print('[D2] anchor_loss={:.10f} weighted_anchor={:.10f}'.format(
                                float(d2_anchor_loss.detach().item()),
                                float(weighted_d2_anchor_loss.detach().item()),
                            ))
                    del raw_ahdr_loss, total_d1_loss
                    del weighted_d1_det_loss, d1_det_loss
                    if d2_anchor_loss is not None:
                        del d2_anchor_loss, weighted_d2_anchor_loss
                    del d1_rpn_loss, d1_roi_loss, loss_dict_d1
                    del det_loss_s3, det_loss_s5
                    del loss_dict_s3, loss_dict_s5
                    torch.cuda.empty_cache()
                elif _exp_loop in ('E1', 'E2', 'A3', 'A4', 'C1', 'C2'):
                    _detector_images = images if _exp_loop == 'C1' else tr_images
                    loss_dict_det, _ = model_det(_detector_images, img_metas, s_targets, mode_training=0, step_iter=global_step, \
                                                is_update=is_update, stsc_images=sc_images, stsc_trans=sc_trans)
                    det_loss_det = sum(list(loss_dict_det.values()))
                    det_loss_det.backward()
                    metric_logger.update(det_loss_s=det_loss_det)
                    if (_exp_loop == 'C2' and dist_utils.is_main_process()
                            and global_step % max(
                                1, int(det_cfg.C2_STRUCTURE_GUIDANCE.LOG_INTERVAL)
                            ) == 0):
                        _inner = (model_det.module if hasattr(model_det, 'module')
                                  else model_det)
                        _stats = _inner.teacher.proj_norm._c2_last_stats
                        if _stats is None:
                            raise RuntimeError('C2 structure statistics missing')
                        print('[C2 TRAIN] step={} loss={:.6f} cue={} stats={}'.format(
                            global_step, float(det_loss_det.detach().item()),
                            det_cfg.C2_STRUCTURE_GUIDANCE.CUE_TYPE,
                            dict((key, float(value.item()))
                                 for key, value in _stats.items()),
                        ))
                    if (_exp_loop == 'C1' and dist_utils.is_main_process()
                            and global_step % max(1, int(det_cfg.C1_SOURCE_DIVERSIFICATION.LOG_INTERVAL)) == 0):
                        if _c1_stats.get('applied', False):
                            _print_stats = dict(
                                (key, value) for key, value in _c1_stats.items()
                                if key not in ('object_mask', 'small_mask')
                            )
                            print('[C1 AUG] step={} {}'.format(global_step, _print_stats))
                        else:
                            print('[C1 AUG] step={} applied=False'.format(global_step))
                    del det_loss_det, loss_dict_det
                    torch.cuda.empty_cache()
                else:
                    '''
                    loss_dict_s0, outputs_s = model_det(tr_images, img_metas, s_targets, mode_training=7, step_iter=global_step, \
                                                        is_update=is_update, stsc_images=sc_images, stsc_trans=sc_trans)
                    det_loss_s0 = sum(list(loss_dict_s0.values()))
                    det_loss_s0.backward()
                    metric_logger.update(det_loss_s=det_loss_s0)
                    del det_loss_s0, loss_dict_s0, outputs_s
                    torch.cuda.empty_cache()
                    '''

                    ###image render###

                    loss_dict_s3, _ = model_det(images, img_metas, s_targets, mode_training=10, outputs_teacher=None, \
                                                moe_mark=0, stpd_images=tr_images, stpd_trans=tr_trans, step_iter=global_step)

                    det_loss_s3 = 100 * sum(list(loss_dict_s3.values()))
                    det_loss_s3.backward()

                    ##################
                    torch.nn.utils.clip_grad_norm_(model_det.parameters(), max_norm=1.0)

                    loss_dict_s5, _ = model_det(images, img_metas, s_targets, mode_training=11, outputs_teacher=None, \
                                                moe_mark=2, stpd_images=tr_images, stpd_trans=tr_trans, step_iter=global_step)

                    det_loss_s5 = 100 * sum(list(loss_dict_s5.values()))
                    det_loss_s5.backward()

                    metric_logger.update(det_loss_s=det_loss_s3)
                    metric_logger.update(det_loss_s3=det_loss_s3)
                    loss_attn_val = loss_dict_s3.get('loss_attn', torch.tensor(0.0))
                    metric_logger.update(det_loss_attn=loss_attn_val)
                    
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()

            _a3_snapshots = None
            if a3_controller is not None:
                if len(optimizers) != 1:
                    raise RuntimeError('A3 requires exactly one optimizer')
                _a3_snapshots = a3_controller.before_step()
            if _asan_debug_first_iteration:
                print('[ASAN DEBUG] 18 optimizer step begin', flush=True)
            for optimizer in optimizers:
                optimizer.step()
            if _asan_debug_first_iteration:
                print('[ASAN DEBUG] 19 optimizer step complete', flush=True)
                if (os.environ.get('SNORM_ASAN_DEBUG_SYNC', '0') == '1'
                        and images.is_cuda):
                    torch.cuda.synchronize()
            if a3_controller is not None:
                a3_controller.after_step(optimizers[0], _a3_snapshots)
        
            if _asan_debug_first_iteration:
                print('[ASAN DEBUG] 20 scheduler step begin', flush=True)
            for lr_scheduler in lr_schedulers:
                lr_scheduler.step()
            if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
                    'ASAN_A5_DET_REFINE',
                    'ASAN_A5_SMALL_OBJECT_REFINE'):
                _a5_interval = int(os.environ.get(
                    'SNORM_A5_CHECKPOINT_INTERVAL', '1500'
                ))
                if global_step % _a5_interval == 0:
                    _a5_rng_states = dist_utils.all_gather(
                        _capture_a5_rng_state()
                    )
                    _a5_rolling_name = (
                        'a5_small_latest.pth'
                        if os.environ.get(
                            'SNORM_EXPERIMENT', 'E0'
                        ) == 'ASAN_A5_SMALL_OBJECT_REFINE'
                        else 'a5_latest.pth'
                    )
                    save_func(
                        _a5_rolling_name,
                        a5_rolling=True,
                        a5_consumed_iterations=(
                            _train_iteration_index + 1
                        ),
                        a5_rng_states=_a5_rng_states,
                    )
                    del _a5_rng_states
                    if dist_utils.get_world_size() > 1:
                        torch.distributed.barrier()
            if _asan_debug_first_iteration:
                print('[ASAN DEBUG] 21 scheduler step complete', flush=True)
        
        elif det_cfg.MODEL.MODE.TRAIN_PROCESS == 'S1':
            ##train detetction module
            #target domain
            loss_weight0 = 0.1
            loss_dict_t0, outputs_t0 = model_det(t_images, t_img_metas, None, domain='t', step_iter=global_step, stsc_images=t_sc_images, stsc_trans=t_sc_trans, vis=True)
            if outputs_t0 is not None:
                det_loss_t0 = loss_weight0 * sum(list(loss_dict_t0.values()))
                det_loss_t0.backward()
                metric_logger.update(loss_dict_t0=det_loss_t0)
                t_targets = copy.deepcopy(outputs_t0['dets'])
                del loss_dict_t0
                del det_loss_t0
                del outputs_t0
            torch.cuda.empty_cache()

            #source domain
            loss_weight0 = 1.0
            loss_dict_s0, outputs_s0 = model_det(images_sa1, img_metas_, ns_targets, domain='s', step_iter=global_step)
            if loss_dict_s0 is not None:
                det_loss_s0 = loss_weight0 * sum(list(loss_dict_s0.values()))
                det_loss_s0.backward()
                metric_logger.update(loss_dict_s0=det_loss_s0)
                del loss_dict_s0
                del det_loss_s0
                del outputs_s0
            torch.cuda.empty_cache()
            
            
            for optimizer in optimizers:
                    optimizer.step()

            # D3: project every render_net tensor back into a small
            # E2-centered normalized L2 trust region after the optimizer update.
            if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'D3':
                _d3_inner = (
                    model_det.module
                    if hasattr(model_det, 'module') else model_det
                )
                _d3_max_rel_drift = float(os.environ.get(
                    'SNORM_D3_MAX_REL_DRIFT', '0.002'
                ))
                if _d3_max_rel_drift <= 0.0:
                    raise RuntimeError(
                        '[D3] SNORM_D3_MAX_REL_DRIFT must be positive'
                    )

                _d3_max_observed_rel = 0.0
                with torch.no_grad():
                    for _d3_p in (
                            _d3_inner.teacher.proj_norm.render_net.parameters()):
                        if not _d3_p.requires_grad:
                            continue
                        if not hasattr(_d3_p, '_d3_e2_center'):
                            raise RuntimeError(
                                '[D3] missing E2 center for render_net parameter'
                            )

                        _d3_center = _d3_p._d3_e2_center
                        _d3_delta = _d3_p.data - _d3_center

                        _d3_center_norm = float(
                            _d3_center.norm().item()
                        )
                        _d3_floor = (
                            math.sqrt(float(_d3_p.numel())) * 1e-6
                        )
                        _d3_scale = max(_d3_center_norm, _d3_floor)

                        _d3_delta_norm = float(
                            _d3_delta.norm().item()
                        )
                        _d3_rel = _d3_delta_norm / _d3_scale

                        if _d3_rel > _d3_max_rel_drift:
                            _d3_delta.mul_(
                                _d3_max_rel_drift / max(_d3_rel, 1e-12)
                            )
                            _d3_p.data.copy_(
                                _d3_center + _d3_delta
                            )
                            _d3_rel = _d3_max_rel_drift

                        _d3_max_observed_rel = max(
                            _d3_max_observed_rel, _d3_rel
                        )

                if (dist_utils.is_main_process()
                        and global_step % max(1, print_freq) == 0):
                    print(
                        '[D3] step={} max_relative_drift={:.8f} '
                        'limit={:.8f}'.format(
                            global_step,
                            _d3_max_observed_rel,
                            _d3_max_rel_drift,
                        )
                    )

            for lr_scheduler in lr_schedulers:
                lr_scheduler.step()

            global_step_gan += 1
            for idx in range(6):
                torch.cuda.empty_cache()
        
        LAMBDA = cosine_scheduler(det_cfg.ADV.LAMBDA_FROM, det_cfg.ADV.LAMBDA_TO, global_step)
        metric_logger.update(lr_model=optimizers[0].param_groups[0]["lr"])
        metric_logger.update(LAMBDA=LAMBDA)
        
        if global_step % print_freq == 0:
            if writer:
                writer.add_scalar('lr_model', optimizers[0].param_groups[0]['lr'], global_step=global_step)
                writer.add_scalar('LAMBDA', LAMBDA, global_step=global_step)

        _protected_ddp_exp = os.environ.get(
            'SNORM_EXPERIMENT', 'E0'
        )
        _is_b1_ddp = (
            _protected_ddp_exp in ('B1', 'B2', 'C1', 'C2', 'C3', 'C3V2')
            and dist_utils.get_world_size() > 1
        )
        _is_d1 = _protected_ddp_exp in ('D1', 'D2', 'D3')

        if _protected_ddp_exp in (
                'ASAN_A0', 'ASAN_A5_DET_REFINE',
                'ASAN_A5_SMALL_OBJECT_REFINE'):
            # Strict SDG: target-domain metrics cannot influence A0/A5 training.
            _should_evaluate = False
        elif _protected_ddp_exp == 'CDFKD':
            _should_evaluate = (
                global_step in (100, 200, 300, 500, 1000)
                or (global_step > 1000 and global_step % 500 == 0)
            )
        elif _protected_ddp_exp in ('D2', 'D3'):
            _should_evaluate = (
                global_step in (100, 200, 300, 500)
                or (global_step > 500 and global_step % 500 == 0)
            )
            _should_evaluate = (
                global_step in (100, 200, 300, 500)
                or (global_step > 500 and global_step % 500 == 0)
            )
        elif _is_d1:
            _should_evaluate = global_step % 500 == 0
        elif _is_b1_ddp:
            _eval_env_name = (
                'C3V2_DDP_EVAL_STEPS'
                if _protected_ddp_exp == 'C3V2'
                else 'C3_DDP_EVAL_STEPS'
                if _protected_ddp_exp == 'C3'
                else 'C2_DDP_EVAL_STEPS'
                if _protected_ddp_exp == 'C2'
                else 'C1_DDP_EVAL_STEPS'
                if _protected_ddp_exp == 'C1'
                else 'B2_DDP_EVAL_STEPS'
                if _protected_ddp_exp == 'B2'
                else 'B1_DDP_EVAL_STEPS'
            )
            _eval_steps_text = os.environ.get(
                _eval_env_name, '500,1000,1500,1650,2000'
            )
            _eval_steps = set(
                int(value.strip())
                for value in _eval_steps_text.split(',')
                if value.strip()
            )
            _should_evaluate = global_step in _eval_steps
        else:
            _eval_interval = (
                1000 // max(1, (dist_utils.get_world_size() // 2))
            )
            _should_evaluate = global_step % _eval_interval == 0
        if _should_evaluate and test_func is not None:
            if _is_b1_ddp:
                _step_checkpoint_name = (
                    'model_step_latest.pth'
                    if _protected_ddp_exp == 'C3V2'
                    else 'model_step_{:06d}.pth'.format(global_step)
                )
                save_func(
                    _step_checkpoint_name,
                    'pre-evaluation checkpoint at global step {}'.format(
                        global_step
                    ),
                )
                torch.distributed.barrier()
            updated = test_func()
            if updated:
                if _is_d1:
                    save_func(
                        'best.pth',
                        'best step: {}\nFog mAP: {:.4f}\nNight mAP: {:.4f}\nSum: {:.4f}\n'.format(
                            best_step, current_foggy_mAP,
                            current_night_mAP, best_sum_mAP,
                        ),
                    )
                else:
                    save_func('best.pth', 'best step: {}\nsum_mAP: {:.4f} (foggy: {:.4f}, night: {:.4f})'.format(best_step, best_mAP, best_foggy_mAP, best_night_mAP))
            if dist_utils.is_main_process():
                print(
                    '[{} EVAL] step={} fog={:.4f} night={:.4f} sum={:.4f}'.format(
                        _protected_ddp_exp,
                        global_step, current_foggy_mAP,
                        current_night_mAP,
                        current_foggy_mAP + current_night_mAP,
                    )
                )
                print('Best sum mAP: {:.4f} at step={} (foggy: {:.4f}, night: {:.4f})'.format(best_mAP, best_step, best_foggy_mAP, best_night_mAP))

        if _asan_debug_first_iteration:
            print('[ASAN DEBUG] 22 iteration tail reached', flush=True)
        _asan_fixed_steps = int(os.environ.get(
            'SNORM_ASAN_MAX_TRAIN_STEPS', '0'
        ))
        if (os.environ.get(
                'SNORM_ASAN_AHDR_DET_SUPERVISION', '0') == '1'
                and _asan_fixed_steps > 0
                and global_step >= _asan_fixed_steps):
            print(
                '[ASAN A3] reached fixed source-only optimizer updates={}'
                .format(_asan_fixed_steps),
                flush=True,
            )
            global_end = True
            break

    if det_cfg.MODEL.MODE.TRAIN_PROCESS == 'S1' and det_cfg.MODEL.MODE.UPDATE_TEACHER_MARK and epoch >= 0:
        if hasattr(model_det, 'module'):
            model_det.module.update_teacher(NET_MOMENTUM=motum_lr)
        else:
            model_det.update_teacher(NET_MOMENTUM=motum_lr)
    
    model_inner = model_det.module if hasattr(model_det, 'module') else model_det
    snorm_modules = []
    for name, m in model_inner.named_modules():
        if type(m).__name__ == 'SNorm':
            snorm_modules.append((name, m))
    _a3_active = os.environ.get('SNORM_EXPERIMENT', 'E0') in (
        'A3', 'A4', 'B1', 'B2', 'ASAN_A5_DET_REFINE',
        'ASAN_A5_SMALL_OBJECT_REFINE')
    for name, m in snorm_modules:
        if _a3_active:
            continue
        if hasattr(m, '_clip_internal_params'):
            try: m._clip_internal_params()
            except Exception as e: pass
        if hasattr(m, 'check_nan') and hasattr(m, 'reset_ema'):
            try:
                if m.check_nan():
                    print(f"[Epoch {epoch}] WARNING: SNorm '{name}' NaN/Inf detected, resetting...")
                    m.reset_ema()
            except Exception as e: pass
        print(f"[Epoch {epoch}] SNorm '{name}': alpha_ba={m.alpha_ba.data.cpu().numpy()}, alpha_bu={m.alpha_bu.data.cpu().numpy()}")

    _pjotype = det_cfg.MODEL.MODE.PJOTYPE
    if _pjotype != 'BN' and not _a3_active:
        if hasattr(model_det, 'module'):
            model_det.module.teacher.proj_norm.compute_norm_parameters(device=device)
        else:
            model_det.teacher.proj_norm.compute_norm_parameters(device=device)
    elif _a3_active:
        print('[A3/A4/B1/B2/A5] proj_norm frozen: skipped epoch state clipping/reset/compute_norm_parameters')

    if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'ASAN_A0':
        _asan_epoch_degradation = os.environ.get(
            'SNORM_ASAN_DEGRADATION', 'mixed'
        ).strip().lower()
        if _asan_epoch_degradation in (
                'no_lowlight', 'no_adverse_prior'):
            _asan_epoch_label = (
                'NoAdversePrior'
                if _asan_epoch_degradation == 'no_adverse_prior'
                else 'NoLowLight'
            )
            for name, module in snorm_modules:
                counts = module.asan_degradation_counts()
                print(
                    '[ASAN A0-{}] rank={} epoch={} module={} '
                    'haze_count={} lowlight_count={} color_count={} '
                    'contrast_count={} mixed_chain_count={}'.format(
                        _asan_epoch_label,
                        dist_utils.get_rank(), epoch, name,
                        counts['haze_count'],
                        counts['lowlight_count'],
                        counts['color_count'],
                        counts['contrast_count'],
                        counts['mixed_chain_count'],
                    ),
                    flush=True,
                )
                if counts['lowlight_count'] != 0:
                    raise RuntimeError(
                        'ASAN A0-%s detected a prohibited lowlight '
                        'operation on rank %d'
                        % (_asan_epoch_label, dist_utils.get_rank())
                    )
                if (_asan_epoch_degradation == 'no_adverse_prior'
                        and counts['haze_count'] != 0):
                    raise RuntimeError(
                        'ASAN A0-NoAdversePrior detected a prohibited '
                        'haze operation on rank %d'
                        % dist_utils.get_rank()
                    )
        print('[ASAN DEBUG] train_one_epoch normal return', flush=True)

def _run_source_d1_calibration(
        model_without_ddp, source_loader, device):
    if source_loader.dataset.dataset_name != 'bdd_daytime_clear_train':
        raise RuntimeError(
            'Source D1 calibration requires bdd_daytime_clear_train, got %s'
            % source_loader.dataset.dataset_name
        )
    model_without_ddp.eval()
    values = []
    _asan_calibration = (
        os.environ.get('SNORM_EXPERIMENT', 'E0') == 'ASAN_A0'
        and os.environ.get(
            'SNORM_INPUT_NORMALIZER', 'legacy'
        ).strip().lower() == 'asan'
    )
    if _asan_calibration:
        print('[ASAN APR CALIBRATION] source-only')
        print(
            '[ASAN APR CALIBRATION] dataset=bdd_daytime_clear_train'
        )
        print(
            '[ASAN APR CALIBRATION] ASAN checkpoint=%s'
            % os.environ.get('SNORM_ASAN_CHECKPOINT', '')
        )
        print('[ASAN APR CALIBRATION] target loaders=DISABLED')
        print(
            '[ASAN APR CALIBRATION] '
            'D1 definition=normalized_L1(Step1, save_im0)'
        )
    else:
        print('[Source D1 Calibration Audit] starting source-only pass')
    with torch.no_grad():
        for batch in source_loader:
            images, _, _, _, _, _, _, _ = batch
            images = images.to(device)
            _, feature_dict = model_without_ddp.teacher.proj_norm(
                images,
                targets=None,
                moe_mode=7,
            )
            batch_values = feature_dict.pop('source_d1', None)
            if batch_values is None:
                raise RuntimeError(
                    'SNorm did not return source D1 calibration values'
                )
            values.extend(float(value) for value in batch_values)
    if not values:
        raise RuntimeError('Source D1 calibration produced no samples')

    output_dir = os.environ.get(
        'SNORM_SOURCE_D1_CALIBRATION_LOG_DIR',
        './debug/source_d1_calibration'
    )
    os.makedirs(output_dir, exist_ok=True)
    _calibration_filename = (
        'asan_source_d1_calibration.csv'
        if _asan_calibration else 'source_d1_calibration.csv'
    )
    csv_path = os.path.join(output_dir, _calibration_filename)
    with open(csv_path, 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_index', 'd1'])
        for sample_index, value in enumerate(values):
            writer.writerow([sample_index, '%.10g' % value])

    array = np.asarray(values, dtype=np.float64)
    statistics = {
        'N': int(array.size),
        'min': float(array.min()),
        'max': float(array.max()),
        'mean': float(array.mean()),
        'std': float(array.std()),
    }
    for percentile in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        statistics['P%02d' % percentile] = float(
            np.percentile(array, percentile)
        )

    print('[Source D1 Calibration Audit]')
    for name in (
            'N', 'min', 'max', 'mean', 'std',
            'P01', 'P05', 'P10', 'P25', 'P50',
            'P75', 'P90', 'P95', 'P99'):
        if name == 'N':
            print('%s = %d' % (name, statistics[name]))
        else:
            print('%s = %.10g' % (name, statistics[name]))
    candidates = {
        'tau_p75': statistics['P75'],
        'tau_p90': statistics['P90'],
        'tau_p95': statistics['P95'],
        'tau_mu_1sigma': statistics['mean'] + statistics['std'],
        'tau_mu_1p5sigma': (
            statistics['mean'] + 1.5 * statistics['std']
        ),
        'tau_mu_2sigma': statistics['mean'] + 2.0 * statistics['std'],
    }
    for name in (
            'tau_p75', 'tau_p90', 'tau_p95',
            'tau_mu_1sigma', 'tau_mu_1p5sigma', 'tau_mu_2sigma'):
        print('%s = %.10g' % (name, candidates[name]))
    print('csv = %s' % csv_path)


def main(det_cfg, args):
    global best_mAP, best_sum_mAP, best_step
    global current_foggy_mAP, current_night_mAP
    global best_foggy_mAP, best_night_mAP
    global global_step
    try:
        _inference_ablation_steps = int(os.environ.get(
            'SNORM_INFERENCE_STEP_ABLATION', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_INFERENCE_STEP_ABLATION must be an integer in '
            '{0,1,2,3,4,5,6}'
        )
    if _inference_ablation_steps not in range(7):
        raise ValueError(
            'SNORM_INFERENCE_STEP_ABLATION must be one of '
            '{0,1,2,3,4,5,6}, got %s'
            % _inference_ablation_steps
        )
    try:
        _adaptive_steps_v1 = int(os.environ.get(
            'SNORM_ADAPTIVE_STEPS_V1', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_ADAPTIVE_STEPS_V1 must be 0 or 1')
    if _adaptive_steps_v1 not in (0, 1):
        raise ValueError(
            'SNORM_ADAPTIVE_STEPS_V1 must be 0 or 1, got %s'
            % _adaptive_steps_v1
        )
    try:
        _adaptive_steps_v2 = int(os.environ.get(
            'SNORM_ADAPTIVE_STEPS_V2', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_ADAPTIVE_STEPS_V2 must be 0 or 1')
    if _adaptive_steps_v2 not in (0, 1):
        raise ValueError(
            'SNORM_ADAPTIVE_STEPS_V2 must be 0 or 1, got %s'
            % _adaptive_steps_v2
        )
    if _adaptive_steps_v1 and _adaptive_steps_v2:
        raise RuntimeError(
            'SNORM_ADAPTIVE_STEPS_V1 and '
            'SNORM_ADAPTIVE_STEPS_V2 are mutually exclusive'
        )
    if (_adaptive_steps_v1 or _adaptive_steps_v2) and (
            _inference_ablation_steps != 0):
        raise RuntimeError(
            'SNORM_ADAPTIVE_STEPS_V1/V2 and '
            'SNORM_INFERENCE_STEP_ABLATION are mutually exclusive'
        )
    if _adaptive_steps_v1:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V1 is allowed only with --test-only'
            )
        os.environ['_SNORM_ADAPTIVE_STEPS_V1_ALLOWED'] = '1'
    else:
        os.environ.pop('_SNORM_ADAPTIVE_STEPS_V1_ALLOWED', None)
    if _adaptive_steps_v2:
        _adaptive_input_normalizer = os.environ.get(
            'SNORM_INPUT_NORMALIZER', 'legacy'
        ).strip().lower()
        if (_adaptive_input_normalizer == 'asan'
                and 'SNORM_ADAPTIVE_STEPS_THRESHOLD' not in os.environ):
            raise RuntimeError(
                'ASAN + APR V2 requires explicit '
                'SNORM_ADAPTIVE_STEPS_THRESHOLD; legacy/default threshold '
                'fallback is forbidden'
            )
        if not args.test_only:
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V2 is allowed only with --test-only'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V2 requires SNORM_ABLATION=full'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V2 requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V2 requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'SNORM_ADAPTIVE_STEPS_V2 requires SNORM_STEP6_SRC=5'
            )
        os.environ['_SNORM_ADAPTIVE_STEPS_V2_ALLOWED'] = '1'
        print(
            '[Adaptive Steps V2] enabled: low-D1 -> Step6, '
            'high-D1 -> Step5; threshold=%.10g'
            % float(os.environ.get(
                'SNORM_ADAPTIVE_STEPS_THRESHOLD', '0.10'
            ))
        )
        if _adaptive_input_normalizer == 'asan':
            print(
                '[ASAN APR] threshold explicitly supplied: %.10g'
                % float(os.environ['SNORM_ADAPTIVE_STEPS_THRESHOLD'])
            )
    else:
        os.environ.pop('_SNORM_ADAPTIVE_STEPS_V2_ALLOWED', None)
    if _inference_ablation_steps != 0:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_INFERENCE_STEP_ABLATION is allowed only with '
                '--test-only'
            )
        os.environ['_SNORM_INFERENCE_STEP_ABLATION_ALLOWED'] = '1'
    else:
        os.environ.pop('_SNORM_INFERENCE_STEP_ABLATION_ALLOWED', None)
    try:
        _step6_oracle_audit = int(os.environ.get(
            'SNORM_STEP6_ORACLE_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_STEP6_ORACLE_AUDIT must be 0 or 1')
    if _step6_oracle_audit not in (0, 1):
        raise ValueError(
            'SNORM_STEP6_ORACLE_AUDIT must be 0 or 1, got %s'
            % _step6_oracle_audit
        )
    if _step6_oracle_audit:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_STEP6_ORACLE_AUDIT is diagnostic-only and requires '
                '--test-only'
            )
        if _inference_ablation_steps != 0:
            raise RuntimeError(
                'SNORM_STEP6_ORACLE_AUDIT cannot be combined with '
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _adaptive_steps_v1 or _adaptive_steps_v2:
            raise RuntimeError(
                'SNORM_STEP6_ORACLE_AUDIT audits Official E2 only; disable '
                'SNORM_ADAPTIVE_STEPS_V1/V2'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'SNORM_STEP6_ORACLE_AUDIT requires single-process evaluation'
            )
        _oracle_iou = float(os.environ.get(
            'SNORM_STEP6_ORACLE_IOU', '0.5'
        ))
        _oracle_score = float(os.environ.get(
            'SNORM_STEP6_ORACLE_SCORE_THRESHOLD', '0.05'
        ))
        if _oracle_iou < 0.0 or _oracle_iou > 1.0:
            raise ValueError('SNORM_STEP6_ORACLE_IOU must be in [0, 1]')
        if _oracle_score < 0.0 or _oracle_score > 1.0:
            raise ValueError(
                'SNORM_STEP6_ORACLE_SCORE_THRESHOLD must be in [0, 1]'
            )
        os.environ['_SNORM_STEP6_ORACLE_AUDIT_ALLOWED'] = '1'
    else:
        os.environ.pop('_SNORM_STEP6_ORACLE_AUDIT_ALLOWED', None)
    try:
        _step6_utility_audit = int(os.environ.get(
            'SNORM_STEP6_UTILITY_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_STEP6_UTILITY_AUDIT must be 0 or 1')
    if _step6_utility_audit not in (0, 1):
        raise ValueError(
            'SNORM_STEP6_UTILITY_AUDIT must be 0 or 1, got %s'
            % _step6_utility_audit
        )
    if _step6_utility_audit:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_STEP6_UTILITY_AUDIT is diagnostic-only and requires '
                '--test-only'
            )
        if _inference_ablation_steps != 0:
            raise RuntimeError(
                'SNORM_STEP6_UTILITY_AUDIT cannot be combined with '
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _adaptive_steps_v1 or _adaptive_steps_v2:
            raise RuntimeError(
                'SNORM_STEP6_UTILITY_AUDIT currently audits Official E2 '
                'only; disable SNORM_ADAPTIVE_STEPS_V1/V2'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'SNORM_STEP6_UTILITY_AUDIT requires single-process '
                'evaluation for one deterministic CSV'
            )
    try:
        _step6_signal_audit = int(os.environ.get(
            'SNORM_STEP6_SIGNAL_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_STEP6_SIGNAL_AUDIT must be 0 or 1')
    if _step6_signal_audit not in (0, 1):
        raise ValueError(
            'SNORM_STEP6_SIGNAL_AUDIT must be 0 or 1, got %s'
            % _step6_signal_audit
        )
    if _step6_signal_audit:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT is diagnostic-only and requires '
                '--test-only'
            )
        if _inference_ablation_steps != 0:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT cannot be combined with '
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _adaptive_steps_v1 or _adaptive_steps_v2:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT cannot be combined with '
                'SNORM_ADAPTIVE_STEPS_V1/V2'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT requires full AHDR inference'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT requires SNORM_STEP6_SRC=5'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'SNORM_STEP6_SIGNAL_AUDIT requires single-process '
                'evaluation for one deterministic CSV'
            )
        os.environ['_SNORM_STEP6_SIGNAL_AUDIT_ALLOWED'] = '1'
    else:
        os.environ.pop('_SNORM_STEP6_SIGNAL_AUDIT_ALLOWED', None)
    _lambda_stat_raw = os.environ.get(
        'SNORM_LAMBDA_STAT_ABLATION', 'off'
    ).strip()
    _lambda_stat_ablation = None
    if _lambda_stat_raw.lower() != 'off':
        try:
            _lambda_stat_ablation = float(_lambda_stat_raw)
        except ValueError:
            raise ValueError(
                'SNORM_LAMBDA_STAT_ABLATION must be off or a finite float '
                'in [0, 1]'
            )
        if (not math.isfinite(_lambda_stat_ablation)
                or _lambda_stat_ablation < 0.0
                or _lambda_stat_ablation > 1.0):
            raise ValueError(
                'SNORM_LAMBDA_STAT_ABLATION must be a finite float in '
                '[0, 1], got %s' % _lambda_stat_raw
            )
        if not args.test_only:
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires --test-only'
            )
        if _inference_ablation_steps != 0:
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION cannot be combined with '
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if (_step6_utility_audit or _step6_oracle_audit
                or _step6_signal_audit):
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION cannot be combined with '
                'Step6 utility, oracle, or signal audit'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires SNORM_ABLATION=full'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires SNORM_STEP6_SRC=5'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'SNORM_LAMBDA_STAT_ABLATION requires single-process '
                'evaluation'
            )
        os.environ['_SNORM_LAMBDA_STAT_ABLATION_ALLOWED'] = '1'
        print(
            '[SNorm LambdaStat Ablation] lambda_stat=%.6f'
            % _lambda_stat_ablation
        )
    else:
        os.environ.pop('_SNORM_LAMBDA_STAT_ABLATION_ALLOWED', None)
    _o1_o5_blend_raw = os.environ.get(
        'SNORM_O1_O5_BLEND_ABLATION', 'off'
    ).strip()
    _o1_o5_blend_alpha = None
    if _o1_o5_blend_raw.lower() != 'off':
        try:
            _o1_o5_blend_alpha = float(_o1_o5_blend_raw)
        except ValueError:
            raise ValueError(
                'SNORM_O1_O5_BLEND_ABLATION must be off or a finite float '
                'in [0, 1]'
            )
        if (not math.isfinite(_o1_o5_blend_alpha)
                or _o1_o5_blend_alpha < 0.0
                or _o1_o5_blend_alpha > 1.0):
            raise ValueError(
                'SNORM_O1_O5_BLEND_ABLATION must be a finite float in '
                '[0, 1], got %s' % _o1_o5_blend_raw
            )
        if not args.test_only:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires --test-only'
            )
        if _inference_ablation_steps != 0:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _adaptive_steps_v1 or _adaptive_steps_v2:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                'SNORM_ADAPTIVE_STEPS_V1/V2'
            )
        if _lambda_stat_ablation is not None:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                'SNORM_LAMBDA_STAT_ABLATION'
            )
        if (_step6_utility_audit or _step6_oracle_audit
                or _step6_signal_audit):
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                'Step6 utility, oracle, or signal audit'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires SNORM_ABLATION=full'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires SNORM_STEP6_SRC=5'
            )
        try:
            _blend_legacy_ema = float(os.environ.get('SNORM_EMA', '0.85'))
        except ValueError:
            raise ValueError(
                'SNORM_EMA must be 0.85 for O1/O5 blend ablation'
            )
        if (not math.isfinite(_blend_legacy_ema)
                or abs(_blend_legacy_ema - 0.85) > 1e-12):
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires SNORM_EMA=0.85'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'SNORM_O1_O5_BLEND_ABLATION requires single-process '
                'evaluation'
            )
        os.environ['_SNORM_O1_O5_BLEND_ABLATION_ALLOWED'] = '1'
        print(
            '[SNorm O1/O5 Blend Ablation] alpha=%.6f'
            % _o1_o5_blend_alpha
        )
    else:
        os.environ.pop('_SNORM_O1_O5_BLEND_ABLATION_ALLOWED', None)
    try:
        _source_d1_calibration_audit = int(os.environ.get(
            'SNORM_SOURCE_D1_CALIBRATION_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_SOURCE_D1_CALIBRATION_AUDIT must be 0 or 1'
        )
    if _source_d1_calibration_audit not in (0, 1):
        raise ValueError(
            'SNORM_SOURCE_D1_CALIBRATION_AUDIT must be 0 or 1, got %s'
            % _source_d1_calibration_audit
        )
    if _source_d1_calibration_audit:
        if not args.test_only:
            raise RuntimeError(
                'Source D1 calibration audit requires --test-only'
            )
        if (_adaptive_steps_v1 or _adaptive_steps_v2
                or _inference_ablation_steps != 0
                or _lambda_stat_ablation is not None
                or _o1_o5_blend_alpha is not None
                or _step6_utility_audit
                or _step6_oracle_audit
                or _step6_signal_audit):
            raise RuntimeError(
                'Source D1 calibration audit cannot be combined with '
                'inference ablations or Step6 audits'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'Source D1 calibration audit requires SNORM_ABLATION=full'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'Source D1 calibration audit requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'Source D1 calibration audit requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'Source D1 calibration audit requires SNORM_STEP6_SRC=5'
            )
        if os.environ.get('SNORM_KERNEL_MODE', 'default') != 'default':
            raise RuntimeError(
                'Source D1 calibration audit requires default kernels'
            )
        try:
            _source_calibration_ema = float(
                os.environ.get('SNORM_EMA', '0.85')
            )
        except ValueError:
            raise ValueError(
                'SNORM_EMA must be 0.85 for source D1 calibration'
            )
        if (not math.isfinite(_source_calibration_ema)
                or abs(_source_calibration_ema - 0.85) > 1e-12):
            raise RuntimeError(
                'Source D1 calibration audit requires SNORM_EMA=0.85'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'Source D1 calibration audit requires single-process '
                'evaluation'
            )
        os.environ[
            '_SNORM_SOURCE_D1_CALIBRATION_AUDIT_ALLOWED'
        ] = '1'
        print('[Source D1 Calibration Audit] enabled')
    else:
        os.environ.pop(
            '_SNORM_SOURCE_D1_CALIBRATION_AUDIT_ALLOWED', None
        )
    try:
        _asan_source_step_audit = int(os.environ.get(
            'SNORM_ASAN_SOURCE_STEP_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_ASAN_SOURCE_STEP_AUDIT must be 0 or 1'
        )
    if _asan_source_step_audit not in (0, 1):
        raise ValueError(
            'SNORM_ASAN_SOURCE_STEP_AUDIT must be 0 or 1, got %s'
            % _asan_source_step_audit
        )
    if _asan_source_step_audit:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_SOURCE_STEP_AUDIT requires --test-only'
            )
        if (os.environ.get('SNORM_EXPERIMENT', 'E0') != 'ASAN_A0'
                or os.environ.get(
                    'SNORM_INPUT_NORMALIZER', 'legacy'
                ).strip().lower() != 'asan'):
            raise RuntimeError(
                'ASAN source step audit requires '
                'SNORM_EXPERIMENT=ASAN_A0 and '
                'SNORM_INPUT_NORMALIZER=asan'
            )
        _source_step_conflicts = []
        if _adaptive_steps_v1:
            _source_step_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _source_step_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _source_d1_calibration_audit:
            _source_step_conflicts.append(
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT'
            )
        if _step6_utility_audit:
            _source_step_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _source_step_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _source_step_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _inference_ablation_steps != 0:
            _source_step_conflicts.append(
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if os.environ.get('SNORM_RAW_FRCNN_EVAL', '0') == '1':
            _source_step_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _source_step_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _source_step_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            _source_step_conflicts.append(
                'SNORM_O1_O5_BLEND_ABLATION'
            )
        if _source_step_conflicts:
            raise RuntimeError(
                'SNORM_ASAN_SOURCE_STEP_AUDIT conflicts with: %s'
                % ', '.join(_source_step_conflicts)
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                'ASAN source step audit requires SNORM_ABLATION=full'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'ASAN source step audit requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get(
                'SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'ASAN source step audit requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'ASAN source step audit requires SNORM_STEP6_SRC=5'
            )
        if os.environ.get('SNORM_KERNEL_MODE', 'default') != 'default':
            raise RuntimeError(
                'ASAN source step audit requires default kernels'
            )
        if abs(float(os.environ.get(
                'SNORM_EMA', '0.85')) - 0.85) > 1e-12:
            raise RuntimeError(
                'ASAN source step audit requires SNORM_EMA=0.85'
            )
        if os.environ.get(
                'SNORM_ASAN_DEGRADATION', 'mixed'
        ).strip().lower() != 'mixed':
            raise RuntimeError(
                'ASAN source step audit requires '
                'SNORM_ASAN_DEGRADATION=mixed'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'ASAN source step audit requires single-process evaluation'
            )
        _source_step_max_samples = int(os.environ.get(
            'SNORM_ASAN_SOURCE_STEP_AUDIT_MAX_SAMPLES', '0'
        ))
        if _source_step_max_samples < 0:
            raise ValueError(
                'SNORM_ASAN_SOURCE_STEP_AUDIT_MAX_SAMPLES must be >= 0'
            )
        os.environ['_SNORM_ASAN_SOURCE_STEP_AUDIT_ALLOWED'] = '1'
        print('[ASAN SOURCE STEP AUDIT] source-only')
        print(
            '[ASAN SOURCE STEP AUDIT] dataset=bdd_daytime_clear_train'
        )
        print('[ASAN SOURCE STEP AUDIT] degradation=mixed')
        print(
            '[ASAN SOURCE STEP AUDIT] ASAN checkpoint=%s'
            % os.environ.get('SNORM_ASAN_CHECKPOINT', '')
        )
        print('[ASAN SOURCE STEP AUDIT] target loaders=DISABLED')
        print('[ASAN SOURCE STEP AUDIT] candidates=1,2,3,4,5,6')
        print(
            '[ASAN SOURCE STEP AUDIT] detector=frozen '
            'rpn_norm + box_head_norm'
        )
    else:
        _source_step_max_samples = 0
        os.environ.pop(
            '_SNORM_ASAN_SOURCE_STEP_AUDIT_ALLOWED', None
        )

    try:
        _u2_d1_source_rep_diagnostic = int(os.environ.get(
            'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC must be 0 or 1'
        )
    if _u2_d1_source_rep_diagnostic not in (0, 1):
        raise ValueError(
            'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC must be 0 or 1'
        )
    _u2_d1_max_images = int(os.environ.get(
        'SNORM_U2_D1_MAX_IMAGES', '0'
    ))
    if _u2_d1_max_images < 0:
        raise ValueError('SNORM_U2_D1_MAX_IMAGES must be >= 0')
    if _u2_d1_source_rep_diagnostic:
        if not args.test_only:
            raise RuntimeError(
                'U2-D1 source representation diagnostic requires '
                '--test-only'
            )
        if os.environ.get('SNORM_EXPERIMENT', 'E0') != 'ASAN_A0':
            raise RuntimeError('U2-D1 requires SNORM_EXPERIMENT=ASAN_A0')
        if os.environ.get(
                'SNORM_INPUT_NORMALIZER', 'legacy'
        ).strip().lower() != 'identity':
            raise RuntimeError(
                'U2-D1 requires SNORM_INPUT_NORMALIZER=identity'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'U2-D1 requires formal fixed AHDR Step1-6 settings'
            )
        _u2_conflicts = []
        for _u2_name in (
                'SNORM_ADAPTIVE_STEPS_V1',
                'SNORM_ADAPTIVE_STEPS_V2',
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT',
                'SNORM_ASAN_SOURCE_STEP_AUDIT',
                'SNORM_ASAN_ALPHA_ORACLE_AUDIT',
                'SNORM_STEP6_UTILITY_AUDIT',
                'SNORM_STEP6_ORACLE_AUDIT',
                'SNORM_STEP6_SIGNAL_AUDIT',
                'SNORM_RAW_FRCNN_EVAL',
                'SNORM_DETECTOR_ONLY_ABLATION',
                'SNORM_ASAN_SOURCE_STEP_AUDIT'):
            if os.environ.get(_u2_name, '0') != '0':
                _u2_conflicts.append(_u2_name)
        if int(os.environ.get(
                'SNORM_INFERENCE_STEP_ABLATION', '0')) != 0:
            _u2_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if _u2_conflicts:
            raise RuntimeError(
                'U2-D1 conflicts with: %s'
                % ', '.join(sorted(set(_u2_conflicts)))
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError('U2-D1 requires single-process evaluation')
        os.environ[
            '_SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC_ALLOWED'
        ] = '1'
        print('[U2-D1] source_only=True')
        print('[U2-D1] dataset=bdd_daytime_clear_train')
        print('[U2-D1] target loaders=DISABLED')
        print('[U2-D1] representations=P0,P1,P2,P3,P4,P5,P6')
        print('[U2-D1] detector=frozen ResNet101 + rpn_norm')
    else:
        os.environ.pop(
            '_SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC_ALLOWED', None
        )

    try:
        _u2_d2_source_stress_diagnostic = int(os.environ.get(
            'SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC must be 0 or 1'
        )
    if _u2_d2_source_stress_diagnostic not in (0, 1):
        raise ValueError(
            'SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC must be 0 or 1'
        )
    _u2_d2_max_images = int(os.environ.get(
        'SNORM_U2_D2_MAX_IMAGES', '0'
    ))
    if _u2_d2_max_images < 0:
        raise ValueError('SNORM_U2_D2_MAX_IMAGES must be >= 0')
    if _u2_d2_source_stress_diagnostic:
        if not args.test_only:
            raise RuntimeError('U2-D2 requires --test-only')
        if os.environ.get('SNORM_EXPERIMENT', 'E0') != 'ASAN_A0':
            raise RuntimeError(
                'U2-D2 requires SNORM_EXPERIMENT=ASAN_A0'
            )
        if os.environ.get(
                'SNORM_INPUT_NORMALIZER', 'legacy'
        ).strip().lower() != 'identity':
            raise RuntimeError(
                'U2-D2 requires SNORM_INPUT_NORMALIZER=identity'
            )
        if os.environ.get('SNORM_ASAN_CHECKPOINT', '').strip():
            raise RuntimeError(
                'U2-D2 forbids SNORM_ASAN_CHECKPOINT'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'U2-D2 requires formal fixed AHDR Step6 settings'
            )
        if list(det_cfg.DATASETS.TRAINS) != [
                'bdd_daytime_clear_train']:
            raise RuntimeError(
                'U2-D2 requires bdd_daytime_clear_train metadata'
            )
        _u2_d2_conflicts = []
        for _u2_name in (
                'SNORM_ADAPTIVE_STEPS_V1',
                'SNORM_ADAPTIVE_STEPS_V2',
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT',
                'SNORM_ASAN_SOURCE_STEP_AUDIT',
                'SNORM_ASAN_ALPHA_ORACLE_AUDIT',
                'SNORM_STEP6_UTILITY_AUDIT',
                'SNORM_STEP6_ORACLE_AUDIT',
                'SNORM_STEP6_SIGNAL_AUDIT',
                'SNORM_RAW_FRCNN_EVAL',
                'SNORM_DETECTOR_ONLY_ABLATION',
                'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC',
                'SNORM_INFERENCE_AUDIT'):
            if os.environ.get(_u2_name, '0') != '0':
                _u2_d2_conflicts.append(_u2_name)
        if int(os.environ.get(
                'SNORM_INFERENCE_STEP_ABLATION', '0')) != 0:
            _u2_d2_conflicts.append(
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if os.environ.get('SNORM_CDFKD_PRESET', '').strip():
            _u2_d2_conflicts.append('SNORM_CDFKD_PRESET')
        if os.environ.get('SNORM_ADVSP_PRESET', '').strip():
            _u2_d2_conflicts.append('SNORM_ADVSP_PRESET')
        if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
            _u2_d2_conflicts.append('C1_SOURCE_DIVERSIFICATION')
        if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
            _u2_d2_conflicts.append('SELECTIVE_AHDR')
        if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
            _u2_d2_conflicts.append('B2_OBJECT_AWARE')
        if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
            _u2_d2_conflicts.append('C2_STRUCTURE_GUIDANCE')
        if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
            _u2_d2_conflicts.append('C3_DETECTION_BENEFIT')
        if bool(det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
            _u2_d2_conflicts.append(
                'C3V2_DETECTION_SEMANTIC_BENEFIT'
            )
        if _u2_d2_conflicts:
            raise RuntimeError(
                'U2-D2 conflicts with: %s'
                % ', '.join(sorted(set(_u2_d2_conflicts)))
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError('U2-D2 requires single-process evaluation')
        os.environ[
            '_SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC_ALLOWED'
        ] = '1'
        print('[U2-D2] source_only=True')
        print('[U2-D2] dataset=bdd_daytime_clear_train')
        print('[U2-D2] target loaders=DISABLED')
        print('[U2-D2] object_protection=OFF')
        print('[U2-D2] source_adaptive=OFF')
        print('[U2-D2] conditions=13')
        print('[U2-D2] detector=frozen')
    else:
        os.environ.pop(
            '_SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC_ALLOWED', None
        )

    try:
        _raw_frcnn_eval = int(os.environ.get(
            'SNORM_RAW_FRCNN_EVAL', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_RAW_FRCNN_EVAL must be 0 or 1')
    if _raw_frcnn_eval not in (0, 1):
        raise ValueError(
            'SNORM_RAW_FRCNN_EVAL must be 0 or 1, got %s'
            % _raw_frcnn_eval
        )
    if _raw_frcnn_eval:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_RAW_FRCNN_EVAL requires --test-only'
            )
        raw_conflicts = []
        if _inference_ablation_steps != 0:
            raw_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if _adaptive_steps_v1:
            raw_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            raw_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _lambda_stat_ablation is not None:
            raw_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            raw_conflicts.append('SNORM_O1_O5_BLEND_ABLATION')
        if _source_d1_calibration_audit:
            raw_conflicts.append('SNORM_SOURCE_D1_CALIBRATION_AUDIT')
        if _asan_source_step_audit:
            raw_conflicts.append('SNORM_ASAN_SOURCE_STEP_AUDIT')
        if _step6_utility_audit:
            raw_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            raw_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            raw_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            raw_conflicts.append('SNORM_INFERENCE_AUDIT')
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raw_conflicts.append('SNORM_ABLATION')
        if raw_conflicts:
            raise RuntimeError(
                'SNORM_RAW_FRCNN_EVAL conflicts with: %s'
                % ', '.join(raw_conflicts)
            )
        os.environ['_SNORM_RAW_FRCNN_EVAL_ALLOWED'] = '1'
        print('[RAW FRCNN EVAL] enabled')
        print(
            '[RAW FRCNN EVAL] path: images -> ResNet101 backbone '
            '-> rpn_eval -> box_head_eval'
        )
        print(
            '[RAW FRCNN EVAL] bypassed: dist_prog / SNorm / AHDR / APR '
            '/ rpn_norm / box_head_norm'
        )
    else:
        os.environ.pop('_SNORM_RAW_FRCNN_EVAL_ALLOWED', None)

    _experiment_name = os.environ.get('SNORM_EXPERIMENT', 'E0')
    _input_normalizer = os.environ.get(
        'SNORM_INPUT_NORMALIZER', 'legacy'
    ).strip().lower()
    if _input_normalizer not in ('legacy', 'asan', 'identity'):
        raise ValueError(
            'SNORM_INPUT_NORMALIZER must be legacy, asan, or identity; '
            'got %s' % _input_normalizer
        )
    if _input_normalizer == 'identity':
        if not args.test_only:
            raise RuntimeError(
                'SNORM_INPUT_NORMALIZER=identity requires --test-only'
            )
        if _experiment_name != 'ASAN_A0':
            raise RuntimeError(
                'U1 AHDR-only requires SNORM_EXPERIMENT=ASAN_A0'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'U1 AHDR-only requires formal fixed-Step6 settings'
            )
        _u1_conflicts = []
        if _adaptive_steps_v1:
            _u1_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _u1_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _inference_ablation_steps != 0:
            _u1_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if _source_d1_calibration_audit:
            _u1_conflicts.append('SNORM_SOURCE_D1_CALIBRATION_AUDIT')
        if _asan_source_step_audit:
            _u1_conflicts.append('SNORM_ASAN_SOURCE_STEP_AUDIT')
        if _step6_utility_audit:
            _u1_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _u1_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _u1_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _raw_frcnn_eval:
            _u1_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _u1_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _u1_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            _u1_conflicts.append('SNORM_O1_O5_BLEND_ABLATION')
        if os.environ.get(
                'SNORM_A5_STAGE_RECALL_DIAGNOSTIC', '0') != '0':
            _u1_conflicts.append('SNORM_A5_STAGE_RECALL_DIAGNOSTIC')
        if _u1_conflicts:
            raise RuntimeError(
                'U1 AHDR-only conflicts with: %s'
                % ', '.join(_u1_conflicts)
            )
        os.environ['_SNORM_INPUT_NORMALIZER_IDENTITY_ALLOWED'] = '1'
        if dist_utils.is_main_process():
            print('[U1 AUDIT] input_normalizer=identity')
            print('[U1 AUDIT] ASAN=NOT_INSTANTIATED/NOT_LOADED')
            print('[U1 AUDIT] AHDR steps=6 res_w=0.6 step6_src=5 ema=0.85')
    else:
        os.environ.pop(
            '_SNORM_INPUT_NORMALIZER_IDENTITY_ALLOWED', None
        )
    _a5_stage_recall_raw = os.environ.get(
        'SNORM_A5_STAGE_RECALL_DIAGNOSTIC', '0'
    ).strip()
    if _a5_stage_recall_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_A5_STAGE_RECALL_DIAGNOSTIC must be 0 or 1'
        )
    _a5_stage_recall = _a5_stage_recall_raw == '1'
    if _a5_stage_recall:
        if not args.test_only:
            raise RuntimeError(
                'A5-D1 stage recall diagnostic requires --test-only'
            )
        if _experiment_name != 'ASAN_A0':
            raise RuntimeError(
                'A5-D1 uses the formal ASAN_A0 inference path'
            )
        if _input_normalizer != 'asan':
            raise RuntimeError(
                'A5-D1 requires SNORM_INPUT_NORMALIZER=asan'
            )
        _a5_d1_threshold = float(os.environ.get(
            'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
        ))
        if (not math.isfinite(_a5_d1_threshold)
                or _a5_d1_threshold <= 0.0
                or _a5_d1_threshold > 1.0):
            raise RuntimeError(
                'SNORM_A5_SMALL_AREA_THRESHOLD must be in (0, 1]'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'A5-D1 requires formal fixed-Step6 inference settings'
            )
        _a5_d1_conflicts = []
        for _a5_d1_name in (
                'SNORM_ADAPTIVE_STEPS_V1',
                'SNORM_ADAPTIVE_STEPS_V2',
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT',
                'SNORM_ASAN_SOURCE_STEP_AUDIT',
                'SNORM_STEP6_UTILITY_AUDIT',
                'SNORM_STEP6_ORACLE_AUDIT',
                'SNORM_STEP6_SIGNAL_AUDIT',
                'SNORM_RAW_FRCNN_EVAL',
                'SNORM_DETECTOR_ONLY_ABLATION',
                'SNORM_ASAN_ONLY_ABLATION',
                'SNORM_INFERENCE_AUDIT'):
            if os.environ.get(_a5_d1_name, '0') != '0':
                _a5_d1_conflicts.append(_a5_d1_name)
        if int(os.environ.get(
                'SNORM_INFERENCE_STEP_ABLATION', '0')) != 0:
            _a5_d1_conflicts.append(
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _a5_d1_conflicts:
            raise RuntimeError(
                'A5-D1 conflicts with: %s'
                % ', '.join(_a5_d1_conflicts)
            )
        if not args.resume:
            raise RuntimeError(
                'A5-D1 requires a fixed A5 detector checkpoint via --resume'
            )
        os.environ[
            '_SNORM_A5_STAGE_RECALL_DIAGNOSTIC_ALLOWED'
        ] = '1'
        os.environ[
            '_SNORM_A5_STAGE_RECALL_CHECKPOINT'
        ] = os.path.abspath(args.resume)
        print('[A5-D1] enabled: read-only Fog stage recall diagnostic')
        print('[A5-D1] model output and VOC evaluation are unchanged')
        print('[A5-D1] small area threshold = {}'.format(
            _a5_d1_threshold
        ))
        print('[A5-D1] checkpoint = {}'.format(
            os.path.abspath(args.resume)
        ))
    else:
        os.environ.pop(
            '_SNORM_A5_STAGE_RECALL_DIAGNOSTIC_ALLOWED', None
        )
        os.environ.pop(
            '_SNORM_A5_STAGE_RECALL_CHECKPOINT', None
        )
    try:
        _detector_only_ablation = int(os.environ.get(
            'SNORM_DETECTOR_ONLY_ABLATION', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_DETECTOR_ONLY_ABLATION must be 0 or 1'
        )
    if _detector_only_ablation not in (0, 1):
        raise ValueError(
            'SNORM_DETECTOR_ONLY_ABLATION must be 0 or 1, got %s'
            % _detector_only_ablation
        )
    if _detector_only_ablation:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_DETECTOR_ONLY_ABLATION requires --test-only'
            )
        if _experiment_name != 'E1':
            raise RuntimeError(
                'Detector-only ablation requires SNORM_EXPERIMENT=E1'
            )
        _detector_only_conflicts = []
        if _input_normalizer == 'asan':
            _detector_only_conflicts.append('SNORM_INPUT_NORMALIZER=asan')
        if _adaptive_steps_v1:
            _detector_only_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _detector_only_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _source_d1_calibration_audit:
            _detector_only_conflicts.append(
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT'
            )
        if _asan_source_step_audit:
            _detector_only_conflicts.append(
                'SNORM_ASAN_SOURCE_STEP_AUDIT'
            )
        if _step6_utility_audit:
            _detector_only_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _detector_only_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _detector_only_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _inference_ablation_steps != 0:
            _detector_only_conflicts.append(
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if _raw_frcnn_eval:
            _detector_only_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _detector_only_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _detector_only_conflicts.append(
                'SNORM_LAMBDA_STAT_ABLATION'
            )
        if _o1_o5_blend_alpha is not None:
            _detector_only_conflicts.append(
                'SNORM_O1_O5_BLEND_ABLATION'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            _detector_only_conflicts.append('SNORM_ABLATION')
        if _detector_only_conflicts:
            raise RuntimeError(
                'SNORM_DETECTOR_ONLY_ABLATION conflicts with: %s'
                % ', '.join(_detector_only_conflicts)
            )
        if list(det_cfg.DATASETS.TESTS) != [
                'bdd_daytime_fog_test', 'bdd_night_sun_test']:
            raise RuntimeError(
                'Detector-only ablation requires Fog/Night evaluation'
            )

        def _detector_only_transform_value(item, name, default=None):
            if hasattr(item, 'get'):
                return item.get(name, default)
            return getattr(item, name, default)

        _test_transforms = list(det_cfg.INPUT.TRANSFORMS_TEST)
        _resize_transforms = [
            item for item in _test_transforms
            if _detector_only_transform_value(item, 'name') == 'resize'
        ]
        _normalize_transforms = [
            item for item in _test_transforms
            if _detector_only_transform_value(item, 'name') == 'normalize'
        ]
        if (len(_resize_transforms) != 1
                or int(_detector_only_transform_value(
                    _resize_transforms[0], 'min_size', -1
                )) != 800):
            raise RuntimeError(
                'Detector-only ablation requires test resize min_size=800'
            )
        if len(_normalize_transforms) != 1:
            raise RuntimeError(
                'Detector-only ablation requires DataLoader normalize'
            )
        _normalizer_cfg = _normalize_transforms[0]
        _normalizer_mean = list(_detector_only_transform_value(
            _normalizer_cfg, 'mean', []
        ))
        _normalizer_std = list(_detector_only_transform_value(
            _normalizer_cfg, 'std', []
        ))
        _normalizer_to_01 = bool(_detector_only_transform_value(
            _normalizer_cfg, 'to_01', False
        ))
        if (_normalizer_mean != [0.5, 0.5, 0.5]
                or _normalizer_std != [0.5, 0.5, 0.5]
                or not _normalizer_to_01):
            raise RuntimeError(
                'Detector-only ablation requires the audited DataLoader '
                'normalize mean/std=0.5 and to_01=True'
            )
        os.environ['_SNORM_DETECTOR_ONLY_ABLATION_ALLOWED'] = '1'
        print('[DETECTOR ONLY ABLATION] enabled')
        print('[DETECTOR ONLY ABLATION] resolution=800')
        print(
            '[DETECTOR ONLY ABLATION] checkpoint='
            './debug/city_2_foggy/E2_R1_head_refine_lr5e6/E1/best.pth'
        )
        print('[DETECTOR ONLY ABLATION] dataloader_normalize=ENABLED')
        print('[DETECTOR ONLY ABLATION] input_normalizer=BYPASSED')
        print('[DETECTOR ONLY ABLATION] SNorm=BYPASSED')
        print('[DETECTOR ONLY ABLATION] ASAN=BYPASSED')
        print('[DETECTOR ONLY ABLATION] AHDR=BYPASSED')
        print('[DETECTOR ONLY ABLATION] APR=BYPASSED')
        print(
            '[DETECTOR ONLY ABLATION] detector='
            'ResNet101 + rpn_norm + box_head_norm'
        )
    else:
        os.environ.pop(
            '_SNORM_DETECTOR_ONLY_ABLATION_ALLOWED', None
        )

    try:
        _asan_only_ablation = int(os.environ.get(
            'SNORM_ASAN_ONLY_ABLATION', '0'
        ))
    except ValueError:
        raise ValueError('SNORM_ASAN_ONLY_ABLATION must be 0 or 1')
    if _asan_only_ablation not in (0, 1):
        raise ValueError(
            'SNORM_ASAN_ONLY_ABLATION must be 0 or 1, got %s'
            % _asan_only_ablation
        )
    if _asan_only_ablation:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_ONLY_ABLATION requires --test-only'
            )
        if (_experiment_name != 'ASAN_A0'
                or _input_normalizer != 'asan'):
            raise RuntimeError(
                'ASAN-only ablation requires SNORM_EXPERIMENT=ASAN_A0 '
                'and SNORM_INPUT_NORMALIZER=asan'
            )
        _asan_only_conflicts = []
        if _detector_only_ablation:
            _asan_only_conflicts.append(
                'SNORM_DETECTOR_ONLY_ABLATION'
            )
        if _raw_frcnn_eval:
            _asan_only_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if _adaptive_steps_v1:
            _asan_only_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _asan_only_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _source_d1_calibration_audit:
            _asan_only_conflicts.append(
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT'
            )
        if _asan_source_step_audit:
            _asan_only_conflicts.append(
                'SNORM_ASAN_SOURCE_STEP_AUDIT'
            )
        if _step6_utility_audit:
            _asan_only_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _asan_only_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _asan_only_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _inference_ablation_steps != 0:
            _asan_only_conflicts.append(
                'SNORM_INFERENCE_STEP_ABLATION'
            )
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _asan_only_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _asan_only_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            _asan_only_conflicts.append(
                'SNORM_O1_O5_BLEND_ABLATION'
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            _asan_only_conflicts.append('SNORM_ABLATION')
        if _asan_only_conflicts:
            raise RuntimeError(
                'SNORM_ASAN_ONLY_ABLATION conflicts with: %s'
                % ', '.join(_asan_only_conflicts)
            )
        if list(det_cfg.DATASETS.TESTS) != [
                'bdd_daytime_fog_test', 'bdd_night_sun_test']:
            raise RuntimeError(
                'ASAN-only ablation requires Fog/Night evaluation'
            )

        def _asan_only_transform_value(item, name, default=None):
            if hasattr(item, 'get'):
                return item.get(name, default)
            return getattr(item, name, default)

        _asan_only_test_transforms = list(
            det_cfg.INPUT.TRANSFORMS_TEST
        )
        _asan_only_resize = [
            item for item in _asan_only_test_transforms
            if _asan_only_transform_value(item, 'name') == 'resize'
        ]
        _asan_only_normalize = [
            item for item in _asan_only_test_transforms
            if _asan_only_transform_value(item, 'name') == 'normalize'
        ]
        if (len(_asan_only_resize) != 1
                or int(_asan_only_transform_value(
                    _asan_only_resize[0], 'min_size', -1
                )) != 800):
            raise RuntimeError(
                'ASAN-only ablation requires test resize min_size=800'
            )
        if len(_asan_only_normalize) != 1:
            raise RuntimeError(
                'ASAN-only ablation requires DataLoader normalize'
            )
        _asan_only_normalizer_cfg = _asan_only_normalize[0]
        if (list(_asan_only_transform_value(
                _asan_only_normalizer_cfg, 'mean', []
            )) != [0.5, 0.5, 0.5]
                or list(_asan_only_transform_value(
                    _asan_only_normalizer_cfg, 'std', []
                )) != [0.5, 0.5, 0.5]
                or not bool(_asan_only_transform_value(
                    _asan_only_normalizer_cfg, 'to_01', False
                ))):
            raise RuntimeError(
                'ASAN-only ablation requires DataLoader normalize '
                'mean/std=0.5 and to_01=True'
            )
        _asan_only_expected_checkpoint = os.path.abspath(
            './debug/city_2_foggy/ASAN_A0_sourceonly_ddp3/'
            'ASAN_A0/asan_epoch_01.pth'
        )
        _asan_only_requested_checkpoint = os.path.abspath(
            os.environ.get('SNORM_ASAN_CHECKPOINT', '')
        )
        if (_asan_only_requested_checkpoint
                != _asan_only_expected_checkpoint):
            raise RuntimeError(
                'ASAN-only ablation requires epoch01 checkpoint: %s'
                % _asan_only_expected_checkpoint
            )
        os.environ['_SNORM_ASAN_ONLY_ABLATION_ALLOWED'] = '1'
        if dist_utils.is_main_process():
            print('[ASAN ONLY ABLATION] enabled')
            print('[ASAN ONLY ABLATION] resolution=800')
            print(
                '[ASAN ONLY ABLATION] detector_checkpoint='
                './debug/city_2_foggy/'
                'E2_R1_head_refine_lr5e6/E1/best.pth'
            )
            print(
                '[ASAN ONLY ABLATION] asan_checkpoint='
                './debug/city_2_foggy/ASAN_A0_sourceonly_ddp3/'
                'ASAN_A0/asan_epoch_01.pth'
            )
            print(
                '[ASAN ONLY ABLATION] dataloader_normalize=ENABLED'
            )
            print('[ASAN ONLY ABLATION] ASAN=ENABLED')
            print(
                '[ASAN ONLY ABLATION] initial_user_norm_v2=BYPASSED'
            )
            print(
                '[ASAN ONLY ABLATION] multi_scale_SNorm=BYPASSED'
            )
            print('[ASAN ONLY ABLATION] AHDR=BYPASSED')
            print('[ASAN ONLY ABLATION] APR=BYPASSED')
            print(
                '[ASAN ONLY ABLATION] detector='
                'ResNet101 + rpn_norm + box_head_norm'
            )
    else:
        os.environ.pop('_SNORM_ASAN_ONLY_ABLATION_ALLOWED', None)

    try:
        _asan_alpha_oracle_audit = int(os.environ.get(
            'SNORM_ASAN_ALPHA_ORACLE_AUDIT', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_ASAN_ALPHA_ORACLE_AUDIT must be 0 or 1'
        )
    if _asan_alpha_oracle_audit not in (0, 1):
        raise ValueError(
            'SNORM_ASAN_ALPHA_ORACLE_AUDIT must be 0 or 1, got %s'
            % _asan_alpha_oracle_audit
        )
    if _asan_alpha_oracle_audit:
        if not args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_ALPHA_ORACLE_AUDIT requires --test-only'
            )
        if (_experiment_name != 'ASAN_A0'
                or _input_normalizer != 'asan'):
            raise RuntimeError(
                'ASAN alpha oracle requires SNORM_EXPERIMENT=ASAN_A0 '
                'and SNORM_INPUT_NORMALIZER=asan'
            )
        _alpha_conflicts = []
        if _detector_only_ablation:
            _alpha_conflicts.append('SNORM_DETECTOR_ONLY_ABLATION')
        if _asan_only_ablation:
            _alpha_conflicts.append('SNORM_ASAN_ONLY_ABLATION')
        if _raw_frcnn_eval:
            _alpha_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if _asan_source_step_audit:
            _alpha_conflicts.append('SNORM_ASAN_SOURCE_STEP_AUDIT')
        if _source_d1_calibration_audit:
            _alpha_conflicts.append(
                'SNORM_SOURCE_D1_CALIBRATION_AUDIT'
            )
        if _adaptive_steps_v1:
            _alpha_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _alpha_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _step6_utility_audit:
            _alpha_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _alpha_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _alpha_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _inference_ablation_steps != 0:
            _alpha_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _alpha_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _alpha_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            _alpha_conflicts.append('SNORM_O1_O5_BLEND_ABLATION')
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            _alpha_conflicts.append('SNORM_ABLATION')
        if _alpha_conflicts:
            raise RuntimeError(
                'SNORM_ASAN_ALPHA_ORACLE_AUDIT conflicts with: %s'
                % ', '.join(_alpha_conflicts)
            )
        try:
            _alpha_num_shards = int(os.environ.get(
                'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS', '1'
            ))
            _alpha_shard_id = int(os.environ.get(
                'SNORM_ASAN_ALPHA_ORACLE_SHARD_ID', '0'
            ))
        except ValueError:
            raise ValueError(
                'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS and '
                'SNORM_ASAN_ALPHA_ORACLE_SHARD_ID must be integers'
            )
        if _alpha_num_shards < 1:
            raise ValueError(
                'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS must be >= 1'
            )
        if (_alpha_shard_id < 0
                or _alpha_shard_id >= _alpha_num_shards):
            raise ValueError(
                'SNORM_ASAN_ALPHA_ORACLE_SHARD_ID must satisfy '
                '0 <= SHARD_ID < NUM_SHARDS'
            )
        if dist_utils.get_world_size() != 1:
            raise RuntimeError(
                'ASAN alpha oracle audit requires single-process evaluation'
            )
        if os.environ.get(
                'SNORM_ASAN_DEGRADATION', 'mixed'
        ).strip().lower() != 'mixed':
            raise RuntimeError(
                'ASAN alpha oracle audit requires mixed degradation'
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError(
                'ASAN alpha oracle audit requires SNORM_STEPS=6'
            )
        if abs(float(os.environ.get(
                'SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                'ASAN alpha oracle audit requires SNORM_RES_W=0.6'
            )
        if os.environ.get('SNORM_STEP6_SRC', '5') != '5':
            raise RuntimeError(
                'ASAN alpha oracle audit requires SNORM_STEP6_SRC=5'
            )
        if os.environ.get('SNORM_KERNEL_MODE', 'default') != 'default':
            raise RuntimeError(
                'ASAN alpha oracle audit requires default kernels'
            )
        if abs(float(os.environ.get(
                'SNORM_EMA', '0.85')) - 0.85) > 1e-12:
            raise RuntimeError(
                'ASAN alpha oracle audit requires SNORM_EMA=0.85'
            )
        _asan_alpha_expected_checkpoint = os.path.abspath(
            './debug/city_2_foggy/ASAN_A0_sourceonly_ddp3/'
            'ASAN_A0/asan_epoch_01.pth'
        )
        if os.path.abspath(os.environ.get(
                'SNORM_ASAN_CHECKPOINT', ''
        )) != _asan_alpha_expected_checkpoint:
            raise RuntimeError(
                'ASAN alpha oracle audit requires epoch01 checkpoint: %s'
                % _asan_alpha_expected_checkpoint
            )
        os.environ[
            '_SNORM_ASAN_ALPHA_ORACLE_AUDIT_ALLOWED'
        ] = '1'
        print('[ASAN ALPHA ORACLE AUDIT] source-only')
        print(
            '[ASAN ALPHA ORACLE AUDIT] dataset=bdd_daytime_clear_train'
        )
        print('[ASAN ALPHA ORACLE AUDIT] degradation=mixed')
        print('[ASAN ALPHA ORACLE AUDIT] seed=1337')
        print(
            '[ASAN ALPHA ORACLE AUDIT] shard=%d/%d'
            % (_alpha_shard_id, _alpha_num_shards)
        )
        print('[ASAN ALPHA ORACLE AUDIT] process_mode=independent')
        print('[ASAN ALPHA ORACLE AUDIT] target loaders=DISABLED')
        print(
            '[ASAN ALPHA ORACLE AUDIT] alphas=0.00,0.25,0.50,0.75,1.00'
        )
        print(
            '[ASAN ALPHA ORACLE AUDIT] detector='
            'frozen ResNet101 + rpn_norm + box_head_norm'
        )
    else:
        os.environ.pop(
            '_SNORM_ASAN_ALPHA_ORACLE_AUDIT_ALLOWED', None
        )

    _asan_a0 = _experiment_name == 'ASAN_A0'
    _a5 = _experiment_name in (
        'ASAN_A5_DET_REFINE', 'ASAN_A5_SMALL_OBJECT_REFINE'
    )
    _a5_small = _experiment_name == 'ASAN_A5_SMALL_OBJECT_REFINE'
    _asan_a0_training = _asan_a0 and not args.test_only
    _a5_training = _a5 and not args.test_only
    _a5_resume_path = os.environ.get(
        'SNORM_A5_RESUME_CHECKPOINT', ''
    ).strip()
    if _a5_resume_path and not _a5:
        raise RuntimeError(
            'SNORM_A5_RESUME_CHECKPOINT is only valid for A5'
        )
    _asan_degradation_mode = os.environ.get(
        'SNORM_ASAN_DEGRADATION', 'mixed'
    ).strip().lower()
    if _asan_degradation_mode not in (
            'haze', 'low_light', 'color', 'contrast',
            'mixed', 'no_lowlight', 'no_adverse_prior'):
        raise ValueError(
            'SNORM_ASAN_DEGRADATION must be haze, low_light, color, '
            'contrast, mixed, no_lowlight, or no_adverse_prior; got %s'
            % _asan_degradation_mode
        )
    _asan_no_lowlight = _asan_degradation_mode == 'no_lowlight'
    _asan_no_adverse_prior = (
        _asan_degradation_mode == 'no_adverse_prior'
    )
    if _asan_no_lowlight:
        if not _asan_a0:
            raise RuntimeError(
                'no_lowlight is only valid with SNORM_EXPERIMENT=ASAN_A0'
            )
        if (_asan_a0_training
                and os.environ.get('SNORM_ASAN_CHECKPOINT', '').strip()):
            raise RuntimeError(
                'NoLowLight training requires fresh ASAN initialization; '
                'SNORM_ASAN_CHECKPOINT must not be set'
            )
        print('[ASAN A0-NoLowLight] active')
        print('[ASAN A0-NoLowLight] source_only=True')
        print('[ASAN A0-NoLowLight] lowlight_prior=False')
        print(
            '[ASAN A0-NoLowLight] allowed operations='
            'haze,color,contrast'
        )
        print(
            '[ASAN A0-NoLowLight] lowlight operation prohibited'
        )
    if _asan_no_adverse_prior:
        if not (_asan_a0 or _a5):
            raise RuntimeError(
                'no_adverse_prior is only valid with ASAN_A0 or '
                'an A5 experiment'
            )
        if (_asan_a0_training
                and os.environ.get('SNORM_ASAN_CHECKPOINT', '').strip()):
            raise RuntimeError(
                'NoAdversePrior training requires fresh ASAN '
                'initialization; SNORM_ASAN_CHECKPOINT must not be set'
            )
        print('[ASAN A0-NoAdversePrior] active')
        print('[ASAN A0-NoAdversePrior] source_only=True')
        print(
            '[ASAN A0-NoAdversePrior] adverse_domain_prior=False'
        )
        print('[ASAN A0-NoAdversePrior] haze_prior=False')
        print('[ASAN A0-NoAdversePrior] lowlight_prior=False')
        print(
            '[ASAN A0-NoAdversePrior] allowed operations='
            'color,contrast'
        )
        print(
            '[ASAN A0-NoAdversePrior] haze operation prohibited'
        )
        print(
            '[ASAN A0-NoAdversePrior] lowlight operation prohibited'
        )
    _asan_feature_raw = os.environ.get(
        'SNORM_ASAN_FEATURE_CONSISTENCY', '0'
    ).strip()
    if _asan_feature_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_FEATURE_CONSISTENCY must be 0 or 1'
        )
    _asan_feature_consistency = _asan_feature_raw == '1'
    _asan_object_raw = os.environ.get(
        'SNORM_ASAN_OBJECT_AWARE_FEAT', '0'
    ).strip()
    if _asan_object_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_OBJECT_AWARE_FEAT must be 0 or 1'
        )
    _asan_object_aware_feat = _asan_object_raw == '1'
    if _asan_object_aware_feat and not _asan_feature_consistency:
        raise RuntimeError(
            'SNORM_ASAN_OBJECT_AWARE_FEAT requires '
            'SNORM_ASAN_FEATURE_CONSISTENCY=1'
        )
    _asan_ahdr_det_raw = os.environ.get(
        'SNORM_ASAN_AHDR_DET_SUPERVISION', '0'
    ).strip()
    if _asan_ahdr_det_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_AHDR_DET_SUPERVISION must be 0 or 1'
        )
    _asan_ahdr_det = _asan_ahdr_det_raw == '1'
    _asan_lambda_det = float(os.environ.get(
        'SNORM_ASAN_LAMBDA_DET', '0.05'
    ))
    _asan_a4_raw = os.environ.get(
        'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0'
    ).strip()
    if _asan_a4_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE must be 0 or 1'
        )
    _asan_a4 = _asan_a4_raw == '1'
    _asan_lambda_ahdr_guide = float(os.environ.get(
        'SNORM_ASAN_LAMBDA_AHDR_GUIDE', '0.05'
    ))
    _asan_ahdr_guide_eta = float(os.environ.get(
        'SNORM_ASAN_AHDR_GUIDE_ETA', '0.10'
    ))
    _asan_a3_checkpoint_raw = os.environ.get(
        'SNORM_ASAN_A3_GRAD_CHECKPOINT', '0'
    ).strip()
    if _asan_a3_checkpoint_raw not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_A3_GRAD_CHECKPOINT must be 0 or 1'
        )
    _asan_a3_grad_checkpoint = _asan_a3_checkpoint_raw == '1'
    _asan_a3_recompute_debug = os.environ.get(
        'SNORM_ASAN_A3_RECOMPUTE_DEBUG', '0'
    ).strip()
    if _asan_a3_recompute_debug not in ('0', '1'):
        raise ValueError(
            'SNORM_ASAN_A3_RECOMPUTE_DEBUG must be 0 or 1'
        )
    if (_asan_a3_recompute_debug == '1'
            and not _asan_a3_grad_checkpoint):
        raise RuntimeError(
            'A3 recompute debug requires gradient checkpointing'
        )
    os.environ.pop('_SNORM_ASAN_A3_RECOMPUTE_TRACE_ACTIVE', None)
    _asan_max_train_steps = int(os.environ.get(
        'SNORM_ASAN_MAX_TRAIN_STEPS', '0'
    ))
    if _asan_max_train_steps < 0:
        raise ValueError('SNORM_ASAN_MAX_TRAIN_STEPS must be >= 0')
    if (_asan_a3_grad_checkpoint or _asan_max_train_steps > 0) and not _asan_ahdr_det:
        raise RuntimeError(
            'A3 checkpoint/max-step controls require '
            'SNORM_ASAN_AHDR_DET_SUPERVISION=1'
        )
    if _asan_max_train_steps not in (0, 6440):
        raise RuntimeError(
            'A3 source-only fallback requires exactly 6440 optimizer steps'
        )
    if _asan_ahdr_det:
        if _asan_feature_consistency or _asan_object_aware_feat:
            raise RuntimeError(
                'ASAN A3 is mutually exclusive with A1/A2 feature losses'
            )
        if args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_AHDR_DET_SUPERVISION is training-only'
            )
        if (not _asan_a0 or _input_normalizer != 'asan'
                or not _asan_no_adverse_prior):
            raise RuntimeError(
                'ASAN A3 requires SNORM_EXPERIMENT=ASAN_A0, '
                'SNORM_INPUT_NORMALIZER=asan, and '
                'SNORM_ASAN_DEGRADATION=no_adverse_prior'
            )
        if (not math.isfinite(_asan_lambda_det)
                or abs(_asan_lambda_det - 0.05) > 1e-12):
            raise RuntimeError(
                'ASAN A3 first run requires SNORM_ASAN_LAMBDA_DET=0.05'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12):
            raise RuntimeError(
                'ASAN A3 requires fixed Official E2 Step6 settings'
            )
        print(
            'ASAN A3 AHDR-aware Source Detection Supervision active'
        )
        print('[ASAN A3] source_only=True')
        print('[ASAN A3] target_loader=None')
        print('[ASAN A3] degradation=no_adverse_prior')
        print('[ASAN A3] haze_prior=False')
        print('[ASAN A3] lowlight_prior=False')
        print('[ASAN A3] feature_consistency=False')
        print('[ASAN A3] object_aware_feature=False')
        print('[ASAN A3] ahdr_detection_supervision=True')
        print('[ASAN A3] lambda_det=0.05')
        print('[ASAN A3] ahdr_steps=6')
        print('[ASAN A3] res_w=0.6')
        print('[ASAN A3] step6_src=5')
        print('[ASAN A3] ema=0.85')
        print('[ASAN A3] detector trainable params=0')
        print('[ASAN A3] AHDR trainable params=0')
        if _asan_a3_grad_checkpoint:
            print('A3 memory-safe gradient checkpointing active')
            print('[ASAN A3] ahdr_checkpoint=True')
            print('[ASAN A3] detector_backbone_checkpoint=True')
            print(
                '[ASAN A3] checkpoint_backend='
                'legacy_fine_grained_recompute'
            )
            print('[ASAN A3] saved_tensors_hooks_required=False')
            print(
                '[ASAN A3] recompute_memory_debug={}'
                .format(_asan_a3_recompute_debug == '1')
            )
        if _asan_max_train_steps > 0:
            print(
                '[ASAN A3] fixed source-only optimizer updates={}'
                .format(_asan_max_train_steps)
            )
    if _asan_a4:
        if (_asan_feature_consistency or _asan_object_aware_feat
                or _asan_ahdr_det):
            raise RuntimeError(
                'ASAN A4 is mutually exclusive with A1/A2/A3'
            )
        if args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE is training-only'
            )
        if (not _asan_a0 or _input_normalizer != 'asan'
                or not _asan_no_adverse_prior):
            raise RuntimeError(
                'ASAN A4 requires SNORM_EXPERIMENT=ASAN_A0, '
                'SNORM_INPUT_NORMALIZER=asan, and '
                'SNORM_ASAN_DEGRADATION=no_adverse_prior'
            )
        if (not math.isfinite(_asan_lambda_ahdr_guide)
                or abs(_asan_lambda_ahdr_guide - 0.05) > 1e-12
                or not math.isfinite(_asan_ahdr_guide_eta)
                or abs(_asan_ahdr_guide_eta - 0.10) > 1e-12):
            raise RuntimeError(
                'ASAN A4 requires lambda_ahdr_guide=0.05 and eta=0.10'
            )
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'ASAN A4 requires fixed Official E2 full Step6 settings'
            )
        if abs(float(os.environ.get(
                'SNORM_ASAN_LR', '5e-5')) - 5e-5) > 1e-12:
            raise RuntimeError('ASAN A4 requires SNORM_ASAN_LR=5e-5')
        if int(det_cfg.SOLVER.EPOCHS) != 2:
            raise RuntimeError('ASAN A4 requires SOLVER.EPOCHS=2')
        if int(det_cfg.SOLVER.BATCH_SIZE) != 2:
            raise RuntimeError(
                'ASAN A4 requires per-rank SOLVER.BATCH_SIZE=2'
            )
        print('ASAN A4 Source-only AHDR Residual Guidance active')
        print('[ASAN A4] source_only=True')
        print('[ASAN A4] target_loader=None')
        print('[ASAN A4] degradation=no_adverse_prior')
        print('[ASAN A4] teacher=legacy formal AHDR fixed Step6')
        print('[ASAN A4] teacher_ASAN=BYPASSED')
        print('[ASAN A4] eta=0.10')
        print('[ASAN A4] lambda_ahdr_guide=0.05')
        print('[ASAN A4] detector trainable params=0')
        print('[ASAN A4] AHDR trainable params=0')
    _asan_lambda_feat = 0.05
    _asan_object_weight = 1.0
    _asan_background_weight = 0.1
    if _asan_feature_consistency:
        _asan_lambda_feat = float(os.environ.get(
            'SNORM_ASAN_LAMBDA_FEAT', '0.05'
        ))
        if args.test_only:
            raise RuntimeError(
                'SNORM_ASAN_FEATURE_CONSISTENCY is training-only'
            )
        if (not _asan_a0
                or _input_normalizer != 'asan'
                or not _asan_no_adverse_prior):
            raise RuntimeError(
                'ASAN A1 requires SNORM_EXPERIMENT=ASAN_A0, '
                'SNORM_INPUT_NORMALIZER=asan, and '
                'SNORM_ASAN_DEGRADATION=no_adverse_prior'
            )
        if (not math.isfinite(_asan_lambda_feat)
                or _asan_lambda_feat <= 0.0):
            raise ValueError(
                'SNORM_ASAN_LAMBDA_FEAT must be finite and positive'
            )
        if _asan_object_aware_feat:
            _asan_object_weight = float(os.environ.get(
                'SNORM_ASAN_OBJECT_WEIGHT', '1.0'
            ))
            _asan_background_weight = float(os.environ.get(
                'SNORM_ASAN_BACKGROUND_WEIGHT', '0.1'
            ))
            if (not math.isfinite(_asan_object_weight)
                    or not math.isfinite(_asan_background_weight)
                    or abs(_asan_lambda_feat - 0.05) > 1e-12
                    or abs(_asan_object_weight - 1.0) > 1e-12
                    or abs(_asan_background_weight - 0.1) > 1e-12):
                raise RuntimeError(
                    'ASAN A2 first run requires lambda_feat=0.05, '
                    'object_weight=1.0, background_weight=0.1'
                )
            print(
                'ASAN A2 Object-aware Feature Consistency active'
            )
            print('[ASAN A2] source_only=True')
            print('[ASAN A2] degradation=no_adverse_prior')
            print('[ASAN A2] haze_prior=False')
            print('[ASAN A2] lowlight_prior=False')
            print('[ASAN A2] feature_stage=backbone3')
            print('[ASAN A2] feature_normalization=channel_rms')
            print('[ASAN A2] object_weight=1.0')
            print('[ASAN A2] background_weight=0.1')
            print('[ASAN A2] lambda_feat=0.05')
            print('[ASAN A2] detector frozen=True')
            print('[ASAN A2] AHDR frozen=True')
            print('[ASAN A2] target_loader=None')
        else:
            print(
                'ASAN A1 Detector-aware Feature Consistency active'
            )
            print('[ASAN A1] source_only=True')
            print('[ASAN A1] degradation=no_adverse_prior')
            print('[ASAN A1] haze_prior=False')
            print('[ASAN A1] lowlight_prior=False')
            print('[ASAN A1] feature_stage=backbone3')
            print('[ASAN A1] lambda_feat={:.8g}'.format(
                _asan_lambda_feat
            ))
            print('[ASAN A1] detector frozen=True')
            print('[ASAN A1] AHDR frozen=True')
            print('[ASAN A1] target_loader=None')
    if _a5:
        if args.test_only:
            raise RuntimeError(
                'A5 detector refinement is training-only; evaluate its '
                'checkpoint with SNORM_EXPERIMENT=ASAN_A0'
            )
        if _input_normalizer != 'asan':
            raise RuntimeError('A5 requires SNORM_INPUT_NORMALIZER=asan')
        if _asan_degradation_mode != 'no_adverse_prior':
            raise RuntimeError(
                'A5 requires SNORM_ASAN_DEGRADATION=no_adverse_prior'
            )
        if list(det_cfg.DATASETS.TRAINS) != ['bdd_daytime_clear_train']:
            raise RuntimeError(
                'A5 requires only bdd_daytime_clear_train; got %s'
                % list(det_cfg.DATASETS.TRAINS)
            )
        if not os.environ.get('SNORM_ASAN_CHECKPOINT', '').strip():
            raise RuntimeError('A5 requires SNORM_ASAN_CHECKPOINT')
        if (int(os.environ.get('SNORM_STEPS', '6')) != 6
                or abs(float(os.environ.get(
                    'SNORM_RES_W', '0.6')) - 0.6) > 1e-12
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5'
                or abs(float(os.environ.get(
                    'SNORM_EMA', '0.85')) - 0.85) > 1e-12
                or os.environ.get('SNORM_ABLATION', 'full') != 'full'):
            raise RuntimeError(
                'A5 requires fixed formal ASAN/AHDR Step6 settings'
            )
        _a5_conflicts = []
        for _name in (
                'SNORM_ASAN_FEATURE_CONSISTENCY',
                'SNORM_ASAN_OBJECT_AWARE_FEAT',
                'SNORM_ASAN_AHDR_DET_SUPERVISION',
                'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE'):
            if os.environ.get(_name, '0') != '0':
                _a5_conflicts.append(_name)
        if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
            _a5_conflicts.append('C1_SOURCE_DIVERSIFICATION')
        if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
            _a5_conflicts.append('SELECTIVE_AHDR')
        if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
            _a5_conflicts.append('C2_STRUCTURE_GUIDANCE')
        if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
            _a5_conflicts.append('C3_DETECTION_BENEFIT')
        if bool(det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
            _a5_conflicts.append('C3V2_DETECTION_SEMANTIC_BENEFIT')
        if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
            _a5_conflicts.append('B2_OBJECT_AWARE')
        if _adaptive_steps_v1:
            _a5_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        if _adaptive_steps_v2:
            _a5_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _source_d1_calibration_audit:
            _a5_conflicts.append('SNORM_SOURCE_D1_CALIBRATION_AUDIT')
        if _asan_source_step_audit:
            _a5_conflicts.append('SNORM_ASAN_SOURCE_STEP_AUDIT')
        if _inference_ablation_steps != 0:
            _a5_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if _step6_utility_audit:
            _a5_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _a5_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _a5_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _raw_frcnn_eval:
            _a5_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if _detector_only_ablation:
            _a5_conflicts.append('SNORM_DETECTOR_ONLY_ABLATION')
        if _asan_only_ablation:
            _a5_conflicts.append('SNORM_ASAN_ONLY_ABLATION')
        if _a5_conflicts:
            raise RuntimeError(
                'A5 incompatible mechanisms enabled: %s'
                % _a5_conflicts
            )
        _a5_checkpoint_interval = int(os.environ.get(
            'SNORM_A5_CHECKPOINT_INTERVAL', '1500'
        ))
        if _a5_checkpoint_interval <= 0:
            raise RuntimeError(
                'SNORM_A5_CHECKPOINT_INTERVAL must be positive'
            )
        if int(det_cfg.SOLVER.EPOCHS) != 1:
            raise RuntimeError('A5 requires SOLVER.EPOCHS=1')
        _a5_lr = float(os.environ.get('SNORM_A5_LR', '5e-6'))
        if abs(_a5_lr - 5e-6) > 1e-12:
            raise RuntimeError('A5 requires SNORM_A5_LR=5e-6')
        if _a5_small:
            _a5_small_threshold = float(os.environ.get(
                'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
            ))
            _a5_small_weight = float(os.environ.get(
                'SNORM_A5_SMALL_POS_WEIGHT', '1.25'
            ))
            if (not math.isfinite(_a5_small_threshold)
                    or _a5_small_threshold <= 0.0
                    or _a5_small_threshold > 1.0):
                raise RuntimeError(
                    'SNORM_A5_SMALL_AREA_THRESHOLD must be in (0, 1]'
                )
            if (not math.isfinite(_a5_small_weight)
                    or _a5_small_weight < 1.0):
                raise RuntimeError(
                    'SNORM_A5_SMALL_POS_WEIGHT must be >= 1'
                )
        if dist_utils.is_main_process():
            print('[A5 SOURCE-ONLY AUDIT]')
            print('source dataset = bdd_daytime_clear_train')
            print('target loader = None')
            print('Fog used in training = False')
            print('Night used in training = False')
            print('[A5] fixed ASAN + formal AHDR Step6')
            print('[A5] loss = L_clean + L_transformed (1:1)')
            print('[A5] rolling checkpoint interval = {}'.format(
                _a5_checkpoint_interval
            ))
            if _a5_small:
                print('[A5-1 SMALL OBJECT AUDIT]')
                print('experiment = ASAN_A5_SMALL_OBJECT_REFINE')
                print('source dataset = bdd_daytime_clear_train')
                print('target loader = None')
                print('Fog used in training = False')
                print('Night used in training = False')
                print('small area threshold = {}'.format(
                    _a5_small_threshold
                ))
                print('small positive weight = {}'.format(
                    _a5_small_weight
                ))
                print('trainable modules = rpn_norm, box_head_norm')
                print('frozen ASAN = True')
                print('frozen AHDR = True')
                print('frozen backbone = True')
                print('clean/transformed balance = 1:1')

    if (_input_normalizer == 'asan'
            or _asan_a0_training or _a5):
        _asan_debug_sync = os.environ.get(
            'SNORM_ASAN_DEBUG_SYNC', '0'
        ).strip()
        if _asan_debug_sync not in ('0', '1'):
            raise ValueError('SNORM_ASAN_DEBUG_SYNC must be 0 or 1')
        if (not (_asan_a0 or _a5)
                or _input_normalizer != 'asan'):
            raise RuntimeError(
                'ASAN input normalization requires ASAN_A0 or '
                'an A5 experiment'
            )
        _asan_conflicts = []
        if _adaptive_steps_v1:
            _asan_conflicts.append('SNORM_ADAPTIVE_STEPS_V1')
        # APR V2 and source-D1 calibration are permitted only as distinct
        # test-only modes. ASAN training continues to reject both.
        if _adaptive_steps_v2 and _asan_a0_training:
            _asan_conflicts.append('SNORM_ADAPTIVE_STEPS_V2')
        if _source_d1_calibration_audit and _asan_a0_training:
            _asan_conflicts.append('SNORM_SOURCE_D1_CALIBRATION_AUDIT')
        if _asan_source_step_audit and _asan_a0_training:
            _asan_conflicts.append('SNORM_ASAN_SOURCE_STEP_AUDIT')
        if _inference_ablation_steps != 0:
            _asan_conflicts.append('SNORM_INFERENCE_STEP_ABLATION')
        if _step6_utility_audit:
            _asan_conflicts.append('SNORM_STEP6_UTILITY_AUDIT')
        if _step6_oracle_audit:
            _asan_conflicts.append('SNORM_STEP6_ORACLE_AUDIT')
        if _step6_signal_audit:
            _asan_conflicts.append('SNORM_STEP6_SIGNAL_AUDIT')
        if _raw_frcnn_eval:
            _asan_conflicts.append('SNORM_RAW_FRCNN_EVAL')
        if os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1':
            _asan_conflicts.append('SNORM_INFERENCE_AUDIT')
        if _lambda_stat_ablation is not None:
            _asan_conflicts.append('SNORM_LAMBDA_STAT_ABLATION')
        if _o1_o5_blend_alpha is not None:
            _asan_conflicts.append('SNORM_O1_O5_BLEND_ABLATION')
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            _asan_conflicts.append('SNORM_ABLATION')
        if _asan_conflicts:
            raise RuntimeError(
                'ASAN_A0 conflicts with: %s' % ', '.join(_asan_conflicts)
            )
        if _asan_a0_training:
            if list(det_cfg.DATASETS.TRAINS) != ['bdd_daytime_clear_train']:
                raise RuntimeError(
                    'ASAN_A0 training requires only '
                    'bdd_daytime_clear_train; got %s'
                    % list(det_cfg.DATASETS.TRAINS)
                )
            print('[ASAN A0] enabled')
            print('[ASAN A0] source-only training')
            print('[ASAN A0] trainable: ASAN only')
            print('[ASAN A0] frozen: AHDR / detector / legacy SNorm')
            print('[ASAN A0] target evaluation during training: DISABLED')
            print('[ASAN A0] checkpoint selection: fixed source-only epoch checkpoints')
        _asan_test_override = bool(
            _source_d1_calibration_audit
            or _adaptive_steps_v2
            or _asan_source_step_audit
            or _asan_only_ablation
            or _asan_alpha_oracle_audit
        )
        if (args.test_only and not _asan_test_override and (
                int(os.environ.get('SNORM_STEPS', '6')) != 6
                or os.environ.get('SNORM_STEP6_SRC', '5') != '5')):
            raise RuntimeError(
                'ASAN_A0 evaluation requires fixed original Step6 unless '
                'running source D1 calibration, APR V2, source step audit, '
                'or ASAN-only/alpha-oracle audit'
            )

    _step6_candidate_audit = bool(
        _step6_utility_audit or _step6_oracle_audit
    )
    if _step6_candidate_audit:
        os.environ['_SNORM_STEP6_CANDIDATE_AUDIT_ALLOWED'] = '1'
    else:
        os.environ.pop('_SNORM_STEP6_CANDIDATE_AUDIT_ALLOWED', None)
    print('----num_workers:', det_cfg.DATALOADER.NUM_WORKERS)
    
    # 只在非测试模式下加载训练数据
    if not args.test_only:
        train_loader = build_data_loaders(det_cfg.DATASETS.TRAINS, transforms=det_cfg.INPUT.TRANSFORMS_TRAIN, is_train=True, distributed=args.distributed,
                                      batch_size=det_cfg.SOLVER.BATCH_SIZE, num_workers=det_cfg.DATALOADER.NUM_WORKERS, shuffle=False)
        if _asan_a0_training or _a5_training:
            target_loader = None
        else:
            target_loader = build_data_loaders(det_cfg.DATASETS.TARGETS, transforms=det_cfg.INPUT.TRANSFORMS_TRAIN, is_train=True, distributed=args.distributed,
                                           batch_size=det_cfg.SOLVER.BATCH_SIZE, num_workers=0, shuffle=True)
        if ((_asan_feature_consistency or _asan_ahdr_det or _asan_a4
                or _a5_training) and target_loader is not None):
            raise RuntimeError(
                'ASAN A1/A2/A3/A4/A5 source-only protocol requires '
                'target_loader=None'
            )
        if os.environ.get('SNORM_EXPERIMENT', 'E0') in ('B1', 'B2', 'C1', 'C2', 'C3', 'C3V2'):
            _configured_batch = int(det_cfg.SOLVER.BATCH_SIZE)
            _loader_batch = int(train_loader.batch_sampler.batch_size)
            if _loader_batch != _configured_batch:
                raise RuntimeError(
                    '%s DataLoader batch mismatch: cfg=%s loader=%s'
                    % (os.environ.get('SNORM_EXPERIMENT', 'E0'), _configured_batch, _loader_batch)
                )
            if args.distributed and _configured_batch != 2:
                raise RuntimeError(
                    '%s DDP requires per-rank SOLVER.BATCH_SIZE=2; got %s'
                    % (os.environ.get('SNORM_EXPERIMENT', 'E0'), _configured_batch)
                )
            if dist_utils.is_main_process():
                _world_size = dist_utils.get_world_size()
                print('[{} DDP BATCH] cfg per-rank ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')), _configured_batch)
                print('[{} DDP BATCH] loader per-rank ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')), _loader_batch)
                print('[{} DDP BATCH] global ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')),
                      _loader_batch * _world_size)
                print('[{} DDP BATCH] dataset ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')),
                      len(train_loader.dataset))
                print('[{} DDP BATCH] sampler samples/rank ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')),
                      len(train_loader.batch_sampler.sampler))
                print('[{} DDP BATCH] optimizer steps/epoch ='.format(os.environ.get('SNORM_EXPERIMENT', 'E0')),
                      len(train_loader))
    
    # 加载测试数据；source calibration 使用 source images + eval transforms。
    source_calibration_loader = None
    source_step_audit_loader = None
    alpha_oracle_audit_loader = None
    u2_d1_representation_loader = None
    u2_d2_source_stress_loader = None
    test_loaders = None
    if _u2_d2_source_stress_diagnostic:
        source_loaders = build_data_loaders(
            ['bdd_daytime_clear_train'],
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=False,
            num_workers=0,
        )
        if len(source_loaders) != 1:
            raise RuntimeError(
                'U2-D2 requires exactly one source loader'
            )
        u2_d2_source_stress_loader = source_loaders[0]
        if u2_d2_source_stress_loader.dataset.dataset_name != (
                'bdd_daytime_clear_train'):
            raise RuntimeError(
                'U2-D2 target loader construction detected'
            )
    elif _u2_d1_source_rep_diagnostic:
        source_loaders = build_data_loaders(
            ['bdd_daytime_clear_train'],
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=False,
            num_workers=0,
        )
        if len(source_loaders) != 1:
            raise RuntimeError(
                'U2-D1 requires exactly one source loader'
            )
        u2_d1_representation_loader = source_loaders[0]
        if u2_d1_representation_loader.dataset.dataset_name != (
                'bdd_daytime_clear_train'):
            raise RuntimeError(
                'U2-D1 target loader construction detected'
            )
    elif _source_d1_calibration_audit:
        source_loaders = build_data_loaders(
            ['bdd_daytime_clear_train'],
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=False,
            num_workers=0,
        )
        if len(source_loaders) != 1:
            raise RuntimeError(
                'Source D1 calibration requires exactly one source loader'
            )
        source_calibration_loader = source_loaders[0]
    elif _asan_source_step_audit:
        source_loaders = build_data_loaders(
            ['bdd_daytime_clear_train'],
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=False,
            num_workers=0,
        )
        if len(source_loaders) != 1:
            raise RuntimeError(
                'ASAN source step audit requires exactly one source loader'
            )
        source_step_audit_loader = source_loaders[0]
        if source_step_audit_loader.dataset.dataset_name != (
                'bdd_daytime_clear_train'):
            raise RuntimeError(
                'ASAN source step audit target loader construction detected'
            )
    elif _asan_alpha_oracle_audit:
        source_loaders = build_data_loaders(
            ['bdd_daytime_clear_train'],
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=False,
            num_workers=0,
        )
        if len(source_loaders) != 1:
            raise RuntimeError(
                'ASAN alpha oracle requires exactly one source loader'
            )
        alpha_oracle_audit_loader = source_loaders[0]
        if alpha_oracle_audit_loader.dataset.dataset_name != (
                'bdd_daytime_clear_train'):
            raise RuntimeError(
                'ASAN alpha oracle target loader construction detected'
            )
    elif _asan_a0_training or _a5_training:
        # Strict SDG: never construct Fog/Night loaders during A0/A5 training.
        test_loaders = []
    else:
        test_loaders = build_data_loaders(
            det_cfg.DATASETS.TESTS,
            transforms=det_cfg.INPUT.TRANSFORMS_TEST,
            is_train=False,
            distributed=args.distributed,
            num_workers=0,
        )
    
    ###load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_det = build_detectors(det_cfg)
    model_det.to(device)

    if (args.distributed
            and os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD'):
        _pre_cdfkd_joint = bool(
            getattr(model_det.teacher, 'cdfkd_config', {}).get(
                'e2_joint', False
            )
        )
        for _pre_cdfkd_parameter in model_det.parameters():
            _pre_cdfkd_parameter.requires_grad_(False)
        for _, _pre_adapter in _cdfkd_named_adapters(model_det.teacher):
            for _pre_cdfkd_parameter in _pre_adapter.parameters():
                _pre_cdfkd_parameter.requires_grad_(True)
        if _pre_cdfkd_joint:
            for _pre_cdfkd_parameter in (
                    model_det.teacher.proj_norm.render_net.parameters()):
                _pre_cdfkd_parameter.requires_grad_(True)
        _pre_cdfkd_names = [
            name for name, parameter in model_det.named_parameters()
            if parameter.requires_grad
        ]
        _pre_allowed = (
            'teacher.cdfkd_adapter.',
            'teacher.cdfkd_feature_adapter.',
        )
        if _pre_cdfkd_joint:
            _pre_allowed = _pre_allowed + ('teacher.proj_norm.render_net.',)
        if (not _pre_cdfkd_names
                or any(not name.startswith(_pre_allowed)
                       for name in _pre_cdfkd_names)):
            raise RuntimeError(
                '[CDFKD PRE-DDP] trainable whitelist failed: %s'
                % _pre_cdfkd_names
            )
        print(
            '[CDFKD PRE-DDP] {} requires_grad policy applied'.format(
                'E2-render+adapter' if _pre_cdfkd_joint else 'adapter-only'
            )
        )

    # D1 has a stricter whitelist than every detector-training experiment.
    # Apply it before DDP constructs reducer hooks; optimizer setup below
    # repeats and audits the same policy.
    if (args.distributed
            and os.environ.get('SNORM_EXPERIMENT', 'E0') in ('D1', 'D2', 'D3')):
        for _pre_d1_parameter in model_det.teacher.parameters():
            _pre_d1_parameter.requires_grad_(False)
        for _pre_d1_parameter in model_det.dis.parameters():
            _pre_d1_parameter.requires_grad_(False)
        for _pre_d1_parameter in (
                model_det.teacher.proj_norm.render_net.parameters()):
            _pre_d1_parameter.requires_grad_(True)
        _pre_d1_unexpected = [
            name for name, parameter in model_det.teacher.named_parameters()
            if (parameter.requires_grad
                and not name.startswith('proj_norm.render_net.'))
        ]
        if _pre_d1_unexpected:
            raise RuntimeError(
                '[D1 PRE-DDP] unexpected trainable parameters: %s'
                % _pre_d1_unexpected
            )
        print('[D1 PRE-DDP] render_net-only requires_grad policy applied')

    # D4: preserve the complete E2 network and expose only the tiny
    # final residual adapter to DDP.
    if (args.distributed
            and os.environ.get('SNORM_EXPERIMENT', 'E0') == 'D4'):
        for _pre_d4_parameter in model_det.teacher.parameters():
            _pre_d4_parameter.requires_grad_(False)
        for _pre_d4_parameter in model_det.dis.parameters():
            _pre_d4_parameter.requires_grad_(False)
        for _pre_d4_parameter in (
                model_det.teacher.proj_norm.d4_adapter.parameters()):
            _pre_d4_parameter.requires_grad_(True)

        _pre_d4_trainable = [
            name for name, parameter in model_det.teacher.named_parameters()
            if parameter.requires_grad
        ]
        _pre_d4_unexpected = [
            name for name in _pre_d4_trainable
            if not name.startswith('proj_norm.d4_adapter.')
        ]
        if _pre_d4_unexpected:
            raise RuntimeError(
                '[D4 PRE-DDP] unexpected trainable parameters: %s'
                % _pre_d4_unexpected
            )
        print('[D4 PRE-DDP] d4_adapter-only requires_grad policy applied')

    # DDP must observe the final B1 requires_grad whitelist when reducer hooks
    # are constructed. The later optimizer setup repeats this idempotently.
    if (
            args.distributed
            and os.environ.get('SNORM_EXPERIMENT', 'E0') in ('B1', 'B2', 'C1', 'C2', 'C3', 'C3V2')):
        _pre_ddp_exp = os.environ.get('SNORM_EXPERIMENT', 'E0')
        if _pre_ddp_exp == 'B2':
            configure_b2_trainable_parameters(model_det)
        elif _pre_ddp_exp in ('C1', 'C2', 'C3', 'C3V2'):
            _pre_ddp_teacher = model_det.teacher
            if _pre_ddp_exp in ('C3', 'C3V2'):
                for p in _pre_ddp_teacher.parameters():
                    p.requires_grad_(False)
            for p in _pre_ddp_teacher.backbone_0.parameters(): p.requires_grad_(False)
            for p in _pre_ddp_teacher.backbone_1.parameters(): p.requires_grad_(False)
            for p in _pre_ddp_teacher.backbone_2.parameters(): p.requires_grad_(False)
            for p in _pre_ddp_teacher.backbone_3.parameters(): p.requires_grad_(True)
            for p in _pre_ddp_teacher.proj_norm.parameters(): p.requires_grad_(False)
            for p in _pre_ddp_teacher.rpn_norm.parameters(): p.requires_grad_(True)
            for p in _pre_ddp_teacher.box_head_norm.parameters(): p.requires_grad_(True)
            if _pre_ddp_exp == 'C3':
                for p in _pre_ddp_teacher.detection_benefit_predictor.parameters():
                    p.requires_grad_(True)
            elif _pre_ddp_exp == 'C3V2':
                for p in _pre_ddp_teacher.detection_semantic_benefit_predictor.parameters():
                    p.requires_grad_(True)
            for p in model_det.dis.parameters(): p.requires_grad_(False)
            print('[{} PRE-DDP] applied E2 detector requires_grad policy'.format(
                _pre_ddp_exp
            ))
        else:
            configure_b1_trainable_parameters(model_det)
    
    if (args.distributed
            and os.environ.get('SNORM_EXPERIMENT', 'E0') in (
                'ASAN_A5_DET_REFINE',
                'ASAN_A5_SMALL_OBJECT_REFINE')):
        for _parameter in model_det.parameters():
            _parameter.requires_grad_(False)
        for _parameter in model_det.teacher.rpn_norm.parameters():
            _parameter.requires_grad_(True)
        for _parameter in model_det.teacher.box_head_norm.parameters():
            _parameter.requires_grad_(True)
        _a5_pre_names = [
            name for name, parameter in model_det.named_parameters()
            if parameter.requires_grad
        ]
        if (not _a5_pre_names or any(
                not (name.startswith('teacher.rpn_norm.')
                     or name.startswith('teacher.box_head_norm.'))
                for name in _a5_pre_names)):
            raise RuntimeError(
                '[A5 PRE-DDP] trainable whitelist failed: %s'
                % _a5_pre_names
            )
        print('[A5 PRE-DDP] RPN/ROI-only requires_grad policy applied')

    model_without_ddp = model_det
    model_tran_without_ddp = None
    if args.distributed:
        print('--set distributed')
        model_det = DistributedDataParallel(
            convert_sync_batchnorm(model_det),
            device_ids=[args.gpu],
            output_device=args.gpu,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )

        if os.environ.get('SNORM_EXPERIMENT', 'E0') in ('D1', 'D2', 'D3'):
            model_det._set_static_graph()
            print('[D1/D2] DDP static graph enabled for reentrant AHDR checkpointing')
        elif (os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD'
              and bool(model_det.module.teacher.cdfkd_config.get(
                  'e2_joint', False))):
            model_det._set_static_graph()
            print('[CDFKD JOINT] DDP static graph enabled for E2 AHDR checkpointing')
       
        torch.autograd.set_detect_anomaly(True)
        torch.distributed.barrier()
        model_without_ddp = model_det.module
    
    current_epoch = -1
    _default_pretrain = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best.pth')
    _load_path = args.resume if args.resume else (_default_pretrain if os.path.exists(_default_pretrain) else '')
    _anchor_sizes = tuple(int(v) for v in det_cfg.MODEL.RPN.ANCHOR_SIZES)
    _aspect_ratios = tuple(float(v) for v in det_cfg.MODEL.RPN.ASPECT_RATIOS)
    _is_small_anchor_a = _anchor_sizes == (32, 64, 128, 256, 512)
    try:
        _git_sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], stderr=subprocess.STDOUT
        ).decode('utf-8').strip()
    except Exception:
        _git_sha = 'unavailable'
    if _u2_d1_source_rep_diagnostic:
        os.environ['_SNORM_U2_D1_COMMIT'] = _git_sha
    if _u2_d2_source_stress_diagnostic:
        os.environ['_SNORM_U2_D2_COMMIT'] = _git_sha
    _fixed_e2_checkpoint = (
        '/home/ubuntu/hdx/snorm_E2_repro/debug/city_2_foggy/'
        's0_dbias_color_E2_zdh_parallel/E2/best.pth'
    )
    _raw_frcnn_checkpoint = (
        '/home/ubuntu/hdx/snorm/weights/zdh_original/'
        'zdh_original_elNet_best.pth'
    )
    _detector_only_checkpoint = os.path.abspath(
        './debug/city_2_foggy/'
        'E2_R1_head_refine_lr5e6/E1/best.pth'
    )
    if _u2_d1_source_rep_diagnostic:
        _u2_expected_checkpoint = os.path.abspath(
            './debug/city_2_foggy/'
            'ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth'
        )
        if os.path.abspath(_load_path or '') != _u2_expected_checkpoint:
            raise RuntimeError(
                'U2-D1 requires the fixed A5-0 checkpoint: %s'
                % _u2_expected_checkpoint
            )
        os.environ['_SNORM_U2_D1_CHECKPOINT'] = (
            _u2_expected_checkpoint
        )
    if _u2_d2_source_stress_diagnostic:
        _u2_d2_expected_checkpoint = os.path.abspath(
            './debug/city_2_foggy/'
            'ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth'
        )
        if os.path.abspath(_load_path or '') != (
                _u2_d2_expected_checkpoint):
            raise RuntimeError(
                'U2-D2 requires the fixed A5-0 checkpoint: %s'
                % _u2_d2_expected_checkpoint
            )
        os.environ['_SNORM_U2_D2_CHECKPOINT'] = (
            _u2_d2_expected_checkpoint
        )
    if (_asan_no_lowlight or _asan_no_adverse_prior
            ) and _asan_a0_training:
        _asan_prior_ablation_name = (
            'NoAdversePrior'
            if _asan_no_adverse_prior else 'NoLowLight'
        )
        if os.path.abspath(_load_path or '') != _detector_only_checkpoint:
            raise RuntimeError(
                'ASAN A0-%s training must initialize from the '
                'R1 checkpoint: %s'
                % (_asan_prior_ablation_name, _detector_only_checkpoint)
            )
        if _is_small_anchor_a:
            raise RuntimeError(
                'ASAN A0-%s requires STANDARD_EXACT_LOAD'
                % _asan_prior_ablation_name
            )
    if (_detector_only_ablation or _asan_only_ablation
            or _asan_alpha_oracle_audit):
        if os.path.abspath(_load_path or '') != _detector_only_checkpoint:
            raise RuntimeError(
                'Detector-only/ASAN-only/alpha-oracle requires the R1 '
                'checkpoint: %s'
                % _detector_only_checkpoint
            )
        if _is_small_anchor_a:
            raise RuntimeError(
                'Detector-only/ASAN-only/alpha-oracle requires '
                'STANDARD_EXACT_LOAD; '
                'anchor compatibility conversion is forbidden'
            )
    if _raw_frcnn_eval:
        if os.path.abspath(_load_path or '') != _raw_frcnn_checkpoint:
            raise RuntimeError(
                'SNORM_RAW_FRCNN_EVAL requires the audited original '
                'checkpoint: %s' % _raw_frcnn_checkpoint
            )
        if _is_small_anchor_a:
            raise RuntimeError(
                'SNORM_RAW_FRCNN_EVAL forbids anchor compatibility '
                'conversion; use the original detector anchor config'
            )
    if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
        'D1', 'D2', 'D3', 'D4', 'CDFKD'
    ):
        if os.path.abspath(_load_path or '') != _fixed_e2_checkpoint:
            raise RuntimeError(
                'D1 must initialize from read-only E2 checkpoint: %s'
                % _fixed_e2_checkpoint
            )
    if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
        'B1', 'B2', 'C1', 'C2', 'C3', 'C3V2',
        'D1', 'D2', 'D3', 'D4', 'CDFKD'
    ):
        _protected_exp = os.environ.get('SNORM_EXPERIMENT', 'E0')
        if os.path.abspath(_load_path or '') != _fixed_e2_checkpoint:
            raise RuntimeError(
                '%s must initialize from fixed E2 checkpoint: %s'
                % (_protected_exp, _fixed_e2_checkpoint)
            )
        if os.environ.get('SNORM_ABLATION', 'full') != 'full':
            raise RuntimeError(
                '%s requires full six-step AHDR' % _protected_exp
            )
        if int(os.environ.get('SNORM_STEPS', '6')) != 6:
            raise RuntimeError('%s requires SNORM_STEPS=6' % _protected_exp)
        if abs(float(os.environ.get('SNORM_RES_W', '0.6')) - 0.6) > 1e-12:
            raise RuntimeError(
                '%s requires SNORM_RES_W=0.6' % _protected_exp
            )
        if list(det_cfg.DATASETS.TRAINS) != ['bdd_daytime_clear_train']:
            raise RuntimeError(
                '%s training must remain clear-source-only' % _protected_exp
            )
        if list(det_cfg.DATASETS.TESTS) != [
                'bdd_daytime_fog_test', 'bdd_night_sun_test']:
            raise RuntimeError(
                '%s Fog/Night evaluation protocol changed' % _protected_exp
            )

        if _protected_exp in (
            'D1', 'D2', 'D3', 'D4', 'CDFKD'
        ):
            if _anchor_sizes != (64, 128, 256, 512):
                raise RuntimeError(
                    'D1 must use original 12-anchor configuration '
                    '(64, 128, 256, 512), got %s'
                    % (str(_anchor_sizes),)
                )
        if _protected_exp == 'C1':
            if _anchor_sizes != (64, 128, 256, 512):
                raise RuntimeError(
                    'C1 must use original 12-anchor configuration '
                    '(64, 128, 256, 512), got %s'
                    % (str(_anchor_sizes),)
                )
            if not bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                raise RuntimeError(
                    'C1_SOURCE_DIVERSIFICATION.ENABLED must be True'
                )
        if _protected_exp == 'C2':
            if _anchor_sizes != (64, 128, 256, 512):
                raise RuntimeError(
                    'C2 must use original 12-anchor configuration '
                    '(64, 128, 256, 512), got %s' % (str(_anchor_sizes),)
                )
            if not bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                raise RuntimeError('C2_STRUCTURE_GUIDANCE.ENABLED must be True')
            if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                raise RuntimeError('C2 must not enable C1 source diversification')
            if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                raise RuntimeError('C2 must not enable B1/B2 Selective-AHDR')
        if _protected_exp == 'C3':
            if _anchor_sizes != (64, 128, 256, 512):
                raise RuntimeError(
                    'C3 must use original 12-anchor configuration '
                    '(64, 128, 256, 512), got %s' % (str(_anchor_sizes),)
                )
            if not bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
                raise RuntimeError('C3_DETECTION_BENEFIT.ENABLED must be True')
            if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                raise RuntimeError('C3 must not enable C1 source diversification')
            if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                raise RuntimeError('C3 must not enable C2 structure guidance')
            if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                raise RuntimeError('C3 must not enable B1/B2 Selective-AHDR')
            if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
                raise RuntimeError('C3 must not enable B2 object-aware losses')
        if _protected_exp == 'C3V2':
            if _anchor_sizes != (64, 128, 256, 512):
                raise RuntimeError(
                    'C3-V2 must use original 12-anchor configuration '
                    '(64, 128, 256, 512), got %s' % (str(_anchor_sizes),)
                )
            if not bool(
                    det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
                raise RuntimeError(
                    'C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED must be True'
                )
            if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
                raise RuntimeError('C3-V2 must not enable C3-V1 predictor')
            if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                raise RuntimeError('C3-V2 must not enable C1')
            if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                raise RuntimeError('C3-V2 must not enable C2')
            if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                raise RuntimeError('C3-V2 must not enable B1/B2 Selective-AHDR')
            if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
                raise RuntimeError('C3-V2 must not enable B2 object-aware losses')
        if (
                _protected_exp == 'B2'
                and not bool(det_cfg.B2_OBJECT_AWARE.ENABLED)):
            raise RuntimeError('B2_OBJECT_AWARE.ENABLED must be True')
    print('[EXPERIMENT START]')
    print('experiment =', (
        'C3V2_DETECTION_SEMANTIC_BENEFIT_AHDR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C3V2'
        else 'C3_DETECTION_BENEFIT_AWARE_AHDR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C3'
        else 'C2_STRUCTURE_GUIDED_AHDR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C2'
        else 'C1_SOURCE_ADAPTIVE_DIVERSIFICATION'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C1'
        else 'B2_OBJECT_AWARE_SELECTIVE_AHDR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'B2'
        else 'B1_PROTECTED_SMALLANCHOR_SELECTIVE_AHDR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'B1'
        else 'A4_PROTECTED_RPN'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'A4'
        else 'A3_PROTECTED_SMALLANCHOR'
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'A3'
        else 'A_SMALLANCHOR' if _is_small_anchor_a
        else os.environ.get('SNORM_EXPERIMENT', 'E0')
    ))
    print('git SHA =', _git_sha)
    print('anchor sizes =', _anchor_sizes)
    print('number of anchors =', len(_anchor_sizes) * len(_aspect_ratios))
    print('source train dataset =', list(det_cfg.DATASETS.TRAINS))
    print('target/test datasets =', list(det_cfg.DATASETS.TESTS))
    print('checkpoint =', _load_path if _load_path else '<none>')
    print('checkpoint initialization mode =', (
        'AUDITED_SMALL_ANCHOR_COMPAT' if _is_small_anchor_a and _load_path
        else 'STANDARD_EXACT_LOAD' if _load_path else 'RANDOM_INITIALIZATION'
    ))
    if _load_path:
        print('Loading checkpoint from {} ...'.format(_load_path))
        if _is_small_anchor_a:
            _load_result = load_small_anchor_checkpoint(
                model_without_ddp, _load_path,
                old_anchor_sizes=(64, 128, 256, 512),
                new_anchor_sizes=_anchor_sizes,
            )
            checkpoint = _load_result['checkpoint']
        else:
            checkpoint = torch.load(_load_path, map_location='cpu')
            _state = checkpoint['model'] if 'model' in checkpoint else checkpoint
            _incompatible = model_without_ddp.load_state_dict(
                _state, strict=False
            )
            _experiment = os.environ.get(
                'SNORM_EXPERIMENT', 'E0'
            )
            if _a5_stage_recall:
                _diagnostic_checkpoint_experiment = checkpoint.get(
                    'a5_experiment', 'ASAN_A5_DET_REFINE'
                )
                if (not checkpoint.get(
                        'a5_detector_refinement', False)
                        or _diagnostic_checkpoint_experiment not in (
                            'ASAN_A5_DET_REFINE',
                            'ASAN_A5_SMALL_OBJECT_REFINE')):
                    raise RuntimeError(
                        'A5-D1 requires an A5-0 or A5-1 detector checkpoint'
                    )
                print(
                    '[A5-D1] checkpoint experiment = {}'.format(
                        _diagnostic_checkpoint_experiment
                    )
                )

            if _detector_only_ablation:
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)
                if _missing or _unexpected:
                    raise RuntimeError(
                        'Detector-only R1 STANDARD_EXACT_LOAD mismatch: '
                        'missing=%s unexpected=%s'
                        % (sorted(_missing), sorted(_unexpected))
                    )
                _detector_required_prefixes = (
                    'teacher.backbone_0.',
                    'teacher.backbone_1.',
                    'teacher.backbone_2.',
                    'teacher.backbone_3.',
                    'teacher.rpn_norm.',
                    'teacher.box_head_norm.',
                )
                _detector_missing_prefixes = [
                    prefix for prefix in _detector_required_prefixes
                    if not any(
                        key.startswith(prefix) for key in _state.keys()
                    )
                ]
                if _detector_missing_prefixes:
                    raise RuntimeError(
                        'Detector-only R1 checkpoint is missing: %s'
                        % _detector_missing_prefixes
                    )
                print(
                    '[DETECTOR ONLY ABLATION] '
                    'checkpoint initialization mode=STANDARD_EXACT_LOAD'
                )
                print(
                    '[DETECTOR ONLY ABLATION] checkpoint groups verified: '
                    'backbone_0..3 / rpn_norm / box_head_norm'
                )

            elif _experiment in (
                    'ASAN_A5_DET_REFINE',
                    'ASAN_A5_SMALL_OBJECT_REFINE'):
                _asan_missing = set(
                    'teacher.proj_norm.asan.' + name
                    for name in
                    model_without_ddp.teacher.proj_norm.asan.state_dict().keys()
                )
                _allowed_missing = _asan_missing | {
                    'teacher.proj_norm.d4_adapter.0.weight',
                    'teacher.proj_norm.d4_adapter.0.bias',
                    'teacher.proj_norm.d4_adapter.2.weight',
                    'teacher.proj_norm.d4_adapter.2.bias',
                }
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)
                _a5_required_prefixes = (
                    'teacher.backbone_0.',
                    'teacher.backbone_1.',
                    'teacher.backbone_2.',
                    'teacher.backbone_3.',
                    'teacher.rpn_norm.',
                    'teacher.box_head_norm.',
                )
                _a5_missing_groups = [
                    prefix for prefix in _a5_required_prefixes
                    if not any(
                        key.startswith(prefix) for key in _state.keys()
                    )
                ]
                _a5_missing_loaded = [
                    key for key in _missing
                    if any(
                        key.startswith(prefix)
                        for prefix in _a5_required_prefixes
                    )
                ]
                if (not _missing.issubset(_allowed_missing)
                        or _unexpected or _a5_missing_groups
                        or _a5_missing_loaded):
                    raise RuntimeError(
                        'A5 R1 base checkpoint incompatibility: '
                        'missing=%s unexpected=%s missing_groups=%s '
                        'missing_detector_keys=%s'
                        % (
                            sorted(_missing), sorted(_unexpected),
                            _a5_missing_groups, _a5_missing_loaded,
                        )
                    )
                print(
                    '[A5 CHECKPOINT] R1 base loaded; ASAN will be loaded '
                    'strictly from SNORM_ASAN_CHECKPOINT'
                )

            elif _experiment == 'ASAN_A0':
                _asan_missing = set()
                if model_without_ddp.teacher.proj_norm.asan is not None:
                    _asan_missing = set(
                        'teacher.proj_norm.asan.' + name
                        for name in
                        model_without_ddp.teacher.proj_norm.asan.state_dict().keys()
                    )
                _asan_optional_legacy = {
                    'teacher.proj_norm.d4_adapter.0.weight',
                    'teacher.proj_norm.d4_adapter.0.bias',
                    'teacher.proj_norm.d4_adapter.2.weight',
                    'teacher.proj_norm.d4_adapter.2.bias',
                }
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)
                if ((bool(_missing & _asan_missing)
                         and not _asan_missing.issubset(_missing))
                        or not _missing.issubset(
                            _asan_missing | _asan_optional_legacy
                        )
                        or _unexpected):
                    raise RuntimeError(
                        'ASAN_A0 base checkpoint incompatibility: '
                        'missing=%s unexpected=%s'
                        % (sorted(_missing), sorted(_unexpected))
                    )
                print(
                    '[ASAN A0 CHECKPOINT] base model loaded; '
                    'ASAN is the only permitted new module'
                )
                if _asan_only_ablation or _asan_alpha_oracle_audit:
                    _detector_required_prefixes = (
                        'teacher.backbone_0.',
                        'teacher.backbone_1.',
                        'teacher.backbone_2.',
                        'teacher.backbone_3.',
                        'teacher.rpn_norm.',
                        'teacher.box_head_norm.',
                    )
                    _detector_missing_prefixes = [
                        prefix for prefix in _detector_required_prefixes
                        if not any(
                            key.startswith(prefix) for key in _state.keys()
                        )
                    ]
                    _detector_missing_loaded = [
                        key for key in _incompatible.missing_keys
                        if any(
                            key.startswith(prefix)
                            for prefix in _detector_required_prefixes
                        )
                    ]
                    if (_detector_missing_prefixes
                            or _detector_missing_loaded):
                        raise RuntimeError(
                            'ASAN diagnostic R1 detector load mismatch: '
                            'missing_groups=%s missing_keys=%s'
                            % (
                                _detector_missing_prefixes,
                                _detector_missing_loaded,
                            )
                        )
                    _asan_detector_log_prefix = (
                        '[ASAN ALPHA ORACLE AUDIT]'
                        if _asan_alpha_oracle_audit
                        else '[ASAN ONLY ABLATION]'
                    )
                    print(
                        _asan_detector_log_prefix
                        + ' detector checkpoint mode=STANDARD_EXACT_LOAD'
                    )
                    print(
                        _asan_detector_log_prefix
                        + ' detector groups loaded: '
                        'backbone_0..3 / rpn_norm / box_head_norm'
                    )

            elif _experiment == 'D4':
                _allowed_missing = {
                    'teacher.proj_norm.d4_adapter.0.weight',
                    'teacher.proj_norm.d4_adapter.0.bias',
                    'teacher.proj_norm.d4_adapter.2.weight',
                    'teacher.proj_norm.d4_adapter.2.bias',
                }
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)

                if _missing != _allowed_missing or _unexpected:
                    raise RuntimeError(
                        'D4 checkpoint incompatibility: '
                        'missing=%s unexpected=%s'
                        % (
                            sorted(_missing),
                            sorted(_unexpected),
                        )
                    )

                print(
                    '[D4 CHECKPOINT] official E2 loaded; '
                    'only zero-init adapter parameters are new'
                )

            elif _experiment == 'CDFKD':
                _allowed_missing = {
                    'teacher.proj_norm.d4_adapter.0.weight',
                    'teacher.proj_norm.d4_adapter.0.bias',
                    'teacher.proj_norm.d4_adapter.2.weight',
                    'teacher.proj_norm.d4_adapter.2.bias',
                }
                for _adapter_name, _adapter_module in _cdfkd_named_adapters(
                        model_without_ddp.teacher):
                    _allowed_missing.update(
                        'teacher.{}.{}'.format(_adapter_name, name)
                        for name, _ in _adapter_module.named_parameters())
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)

                if _missing != _allowed_missing or _unexpected:
                    raise RuntimeError(
                        'CDFKD checkpoint incompatibility: '
                        'missing=%s unexpected=%s'
                        % (
                            sorted(_missing),
                            sorted(_unexpected),
                        )
                    )

                print(
                    '[CDFKD CHECKPOINT] only spatial adapter is new'
                )

            elif os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C3':
                _allowed_missing = {
                    'teacher.detection_benefit_predictor.encoder.weight',
                    'teacher.detection_benefit_predictor.encoder.bias',
                    'teacher.detection_benefit_predictor.predictor.weight',
                    'teacher.detection_benefit_predictor.predictor.bias',
                }
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)
                if _missing != _allowed_missing or _unexpected:
                    raise RuntimeError(
                        'C3 checkpoint incompatibility: missing=%s unexpected=%s'
                        % (sorted(_missing), sorted(_unexpected))
                    )
                print('[C3 CHECKPOINT] only predictor parameters are new')
            elif os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C3V2':
                _allowed_missing = {
                    'teacher.detection_semantic_benefit_predictor.projection.weight',
                    'teacher.detection_semantic_benefit_predictor.projection.bias',
                    'teacher.detection_semantic_benefit_predictor.encoder.weight',
                    'teacher.detection_semantic_benefit_predictor.encoder.bias',
                    'teacher.detection_semantic_benefit_predictor.predictor.weight',
                    'teacher.detection_semantic_benefit_predictor.predictor.bias',
                }
                _missing = set(_incompatible.missing_keys)
                _unexpected = set(_incompatible.unexpected_keys)
                if _missing != _allowed_missing or _unexpected:
                    raise RuntimeError(
                        'C3-V2 checkpoint incompatibility: '
                        'missing=%s unexpected=%s'
                        % (sorted(_missing), sorted(_unexpected))
                    )
                print('[C3-V2 CHECKPOINT] only semantic predictor parameters are new')
        if _raw_frcnn_eval:
            _raw_state = (
                checkpoint['model'] if 'model' in checkpoint
                else checkpoint
            )
            _raw_required_prefixes = (
                'teacher.backbone_0.',
                'teacher.backbone_1.',
                'teacher.backbone_2.',
                'teacher.backbone_3.',
                'teacher.rpn_eval.',
                'teacher.box_head_eval.',
            )
            _raw_missing_prefixes = [
                prefix for prefix in _raw_required_prefixes
                if not any(
                    key.startswith(prefix) for key in _raw_state.keys()
                )
            ]
            if _raw_missing_prefixes:
                raise RuntimeError(
                    'Raw Faster R-CNN checkpoint is missing required '
                    'parameter groups: %s' % _raw_missing_prefixes
                )
            print(
                '[RAW FRCNN EVAL] checkpoint groups verified: '
                'backbone_0..3 / rpn_eval / box_head_eval'
            )
        if ((_asan_a0 and args.test_only
                and _input_normalizer == 'asan') or _a5_training):
            _asan_checkpoint_path = os.environ.get(
                'SNORM_ASAN_CHECKPOINT', ''
            ).strip()
            if not _asan_checkpoint_path:
                raise RuntimeError(
                    'ASAN_A0/A5 requires SNORM_ASAN_CHECKPOINT'
                )
            if (_asan_only_ablation
                    and os.path.abspath(_asan_checkpoint_path)
                    != _asan_only_expected_checkpoint):
                raise RuntimeError(
                    'ASAN-only ablation must load epoch01: %s'
                    % _asan_only_expected_checkpoint
                )
            if (_asan_alpha_oracle_audit
                    and os.path.abspath(_asan_checkpoint_path)
                    != _asan_alpha_expected_checkpoint):
                raise RuntimeError(
                    'ASAN alpha oracle must load epoch01: %s'
                    % _asan_alpha_expected_checkpoint
                )
            _asan_checkpoint = torch.load(
                _asan_checkpoint_path, map_location='cpu'
            )
            _asan_state_all = (
                _asan_checkpoint['model']
                if 'model' in _asan_checkpoint else _asan_checkpoint
            )
            _asan_prefix = 'teacher.proj_norm.asan.'
            _asan_state = {
                key[len(_asan_prefix):]: value
                for key, value in _asan_state_all.items()
                if key.startswith(_asan_prefix)
            }
            _asan_expected = set(
                model_without_ddp.teacher.proj_norm.asan.state_dict().keys()
            )
            if set(_asan_state.keys()) != _asan_expected:
                raise RuntimeError(
                    'ASAN checkpoint keys mismatch: missing=%s unexpected=%s'
                    % (
                        sorted(_asan_expected - set(_asan_state.keys())),
                        sorted(set(_asan_state.keys()) - _asan_expected),
                    )
                )
            model_without_ddp.teacher.proj_norm.asan.load_state_dict(
                _asan_state, strict=True
            )
            print(
                '[ASAN CHECKPOINT] loaded ASAN-only parameters from %s'
                % _asan_checkpoint_path
            )
            if _asan_only_ablation and dist_utils.is_main_process():
                print(
                    '[ASAN ONLY ABLATION] epoch01 ASAN parameters '
                    'loaded strictly: teacher.proj_norm.asan.*'
                )
            if (_asan_alpha_oracle_audit
                    and dist_utils.is_main_process()):
                print(
                    '[ASAN ALPHA ORACLE AUDIT] epoch01 ASAN parameters '
                    'loaded strictly: teacher.proj_norm.asan.*'
                )
        print('checkpoint load completed')
        if (
                os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD'
                and bool(
                    model_without_ddp.teacher.cdfkd_config.get('e2_anchor', False)
                    or model_without_ddp.teacher.cdfkd_config.get('e2_consistency', False)
                    or model_without_ddp.teacher.cdfkd_config.get('object_feature_consistency', False)
                )):
            model_without_ddp.teacher.snapshot_cdfkd_e2_anchor()
        if 'current_epoch' in checkpoint and args.use_current_epoch:
            current_epoch = int(checkpoint['current_epoch'])
    else:
        if _raw_frcnn_eval:
            raise RuntimeError(
                'SNORM_RAW_FRCNN_EVAL requires a pretrained checkpoint'
            )
        if _detector_only_ablation:
            raise RuntimeError(
                'SNORM_DETECTOR_ONLY_ABLATION requires the R1 checkpoint'
            )
        if _asan_a0 or _a5:
            raise RuntimeError(
                'ASAN_A0/A5 requires the base R1 checkpoint via --resume'
            )
        print('WARNING: no pretrained checkpoint; using random initialization')
    
    work_dir = det_cfg.WORK_DIR
    _exp_wd = os.environ.get('SNORM_EXPERIMENT', 'E0')
    if _exp_wd in (
            'ASAN_A5_DET_REFINE',
            'ASAN_A5_SMALL_OBJECT_REFINE'):
        work_dir = os.path.abspath(
            './debug/city_2_foggy/'
            + (
                'ASAN_A5_SmallObjectRefine_sourceonly'
                if _exp_wd == 'ASAN_A5_SMALL_OBJECT_REFINE'
                else 'ASAN_A5_DetRefine_sourceonly'
            )
        )
        print('[A5 WORK_DIR] {}'.format(work_dir))
        if _exp_wd == 'ASAN_A5_SMALL_OBJECT_REFINE':
            os.makedirs(work_dir, exist_ok=True)
    if _exp_wd != 'E0' and _exp_wd not in (
            'ASAN_A5_DET_REFINE',
            'ASAN_A5_SMALL_OBJECT_REFINE'):
        _work_suffix = 'E2' if _exp_wd in ('A3', 'A4', 'B1', 'B2', 'C1', 'C2', 'C3', 'C3V2') else _exp_wd
        if not (
                _exp_wd == 'ASAN_A0'
                and (_asan_no_lowlight or _asan_no_adverse_prior)):
            work_dir = os.path.join(work_dir, _work_suffix)
        if (_exp_wd == 'ASAN_A0'
                and _input_normalizer == 'identity'):
            work_dir = os.path.abspath(
                './debug/city_2_foggy/U1_AHDR_ONLY'
            )
            print('[U1 AUDIT] work_dir=%s' % work_dir)

        # Isolate CDFKD presets so checkpoints and evaluation logs do not mix.
        if _exp_wd == 'CDFKD':
            _cdfkd_preset_wd = os.environ.get(
                'SNORM_ADVSP_PRESET',
                os.environ.get('SNORM_CDFKD_PRESET', 'baseline')
            ).strip().lower()
            work_dir = os.path.join(work_dir, _cdfkd_preset_wd)
            print(
                f'  [WORK_DIR] SNORM_EXPERIMENT={_exp_wd}, '
                f'preset={_cdfkd_preset_wd}, work_dir={work_dir}'
            )
        else:
            print(
                f'  [WORK_DIR] SNORM_EXPERIMENT={_exp_wd}, '
                f'work_dir={work_dir}'
            )

        if (_asan_no_lowlight or _asan_no_adverse_prior
                ) and _asan_a0_training:
            _asan_prior_work_dir = os.path.abspath(
                './debug/city_2_foggy/'
                + (
                    'ASAN_A4_AHDRResidual_sourceonly_ddp3'
                    if _asan_a4
                    else (
                    'ASAN_A3_AHDRAwareDet_sourceonly_ddp3'
                    if _asan_ahdr_det
                    else (
                        'ASAN_A2_ObjectAwareFeat_sourceonly_ddp3'
                        if _asan_object_aware_feat
                        else (
                        'ASAN_A1_NoAdversePrior_FeatCons_sourceonly_ddp3'
                        if _asan_feature_consistency
                        else (
                            'ASAN_A0_NoAdversePrior_sourceonly_ddp3'
                            if _asan_no_adverse_prior
                            else 'ASAN_A0_NoLowLight_sourceonly_ddp3'
                        )
                    )
                    )
                    )
                )
            )
            _asan_prior_label = (
                'A4-AHDRResidual'
                if _asan_a4
                else (
                'A3-AHDRAwareDet'
                if _asan_ahdr_det
                else (
                    'A2-ObjectAwareFeat'
                    if _asan_object_aware_feat
                    else (
                    'A1-NoAdversePrior-FeatCons'
                    if _asan_feature_consistency
                    else (
                        'NoAdversePrior'
                        if _asan_no_adverse_prior else 'NoLowLight'
                    )
                )
                )
                )
            )
            if os.path.abspath(work_dir) != _asan_prior_work_dir:
                raise RuntimeError(
                    'ASAN A0-%s requires isolated WORK_DIR: %s'
                    % (_asan_prior_label, _asan_prior_work_dir)
                )
            print(
                '[ASAN A0-%s] WORK_DIR=%s'
                % (_asan_prior_label, work_dir)
            )
        os.makedirs(work_dir, exist_ok=True)
    if _exp_wd in ('D1', 'D2', 'D3', 'D4'):
        _d1_best_path = os.path.join(work_dir, 'best.txt')
        if _exp_wd in ('D2', 'D3', 'D4'):
            # D2/D3 both start from the official E2 best checkpoint.
            # Therefore E2 is the true step-0 baseline and a degraded
            # D2/D3 evaluation must never be saved as best.
            current_foggy_mAP = 0.4123
            current_night_mAP = 0.4196
            best_sum_mAP = 0.8318
            best_mAP = best_sum_mAP
            best_step = 0
        else:
            best_mAP = 0.0
            best_sum_mAP = 0.0
            best_step = -1
            current_foggy_mAP = 0.0
            current_night_mAP = 0.0
        if os.path.exists(_d1_best_path):
            try:
                with open(_d1_best_path, 'r') as _d1_best_file:
                    _d1_best_values = {}
                    for _d1_line in _d1_best_file:
                        _d1_line = _d1_line.strip()
                        if not _d1_line:
                            continue
                        _d1_key, _d1_value = _d1_line.split(':', 1)
                        _d1_best_values[_d1_key.strip()] = _d1_value.strip()
                _d1_required_best_keys = (
                    'best step', 'Fog mAP', 'Night mAP', 'Sum'
                )
                _d1_missing_best_keys = [
                    key for key in _d1_required_best_keys
                    if key not in _d1_best_values
                ]
                if _d1_missing_best_keys:
                    raise ValueError(
                        'missing keys: %s' % _d1_missing_best_keys
                    )
                best_step = int(_d1_best_values['best step'])
                current_foggy_mAP = float(_d1_best_values['Fog mAP'])
                current_night_mAP = float(_d1_best_values['Night mAP'])
                best_sum_mAP = float(_d1_best_values['Sum'])
                if not all(math.isfinite(value) for value in (
                        current_foggy_mAP, current_night_mAP,
                        best_sum_mAP)):
                    raise ValueError('non-finite metric')
                best_mAP = best_sum_mAP
            except Exception as _d1_best_error:
                raise RuntimeError(
                    '[D1] failed to parse historical best file %s: %s'
                    % (_d1_best_path, _d1_best_error)
                )
            print('[D1] historical best Sum: {:.4f}'.format(
                best_sum_mAP
            ))
        else:
            if _exp_wd in ('D2', 'D3'):
                print('[{}] step-0 E2 baseline: Fog=0.4123 Night=0.4196 Sum=0.8318'.format(
                    _exp_wd
                ))
            else:
                print('[D1] no historical best found')
    if args.test_only:
        if _u2_d2_source_stress_diagnostic:
            run_u2_d2_source_stress_diagnostic(
                model_det,
                u2_d2_source_stress_loader,
                device,
                os.environ.get(
                    'SNORM_U2_D2_OUTPUT_DIR',
                    './debug/city_2_foggy/'
                    'U2_D2_SourceStress',
                ),
                max_images=_u2_d2_max_images,
            )
        elif _u2_d1_source_rep_diagnostic:
            run_u2_d1_source_representation_diagnostic(
                model_det,
                u2_d1_representation_loader,
                device,
                os.environ.get(
                    'SNORM_U2_D1_OUTPUT_DIR',
                    './debug/city_2_foggy/'
                    'U2_D1_SourceRepresentation',
                ),
                max_images=_u2_d1_max_images,
            )
        elif _source_d1_calibration_audit:
            _run_source_d1_calibration(
                model_without_ddp,
                source_calibration_loader,
                device,
            )
        elif _asan_source_step_audit:
            run_asan_source_step_audit(
                model_det,
                source_step_audit_loader,
                device,
                os.environ.get(
                    'SNORM_ASAN_SOURCE_STEP_AUDIT_DIR',
                    './debug/asan_source_step_audit',
                ),
                max_samples=_source_step_max_samples,
            )
        elif _asan_alpha_oracle_audit:
            run_asan_alpha_oracle_audit(
                model_det,
                alpha_oracle_audit_loader,
                device,
                os.environ.get(
                    'SNORM_ASAN_ALPHA_ORACLE_AUDIT_DIR',
                    './debug/asan_alpha_oracle_audit',
                ),
            )
        else:
            evaluation(
                model_det, test_loaders, device,
                types=det_cfg.TEST.EVAL_TYPES,
                output_dir=work_dir,
            )
        return
    
    ##set optimizer##
    print('--set optimizer')
    model_paramters = []
    model_eval_parameters = []
    a3_controller = None
    if det_cfg.MODEL.MODE.TRAIN_PROCESS == 'S0':
          if det_cfg.MODEL.MODE.PJOTYPE == 'BN':
              model_paramters += [{'params': model_without_ddp.teacher.parameters(),'lr':det_cfg.SOLVER.LR}]
          else:
              _exp = os.environ.get('SNORM_EXPERIMENT', 'E0')
              _base_lr = det_cfg.SOLVER.LR
              _teacher = model_without_ddp.teacher
              _dis = model_without_ddp.dis
              _proj = _teacher.proj_norm
              _rn = _proj.render_net
              _sp = getattr(_proj, 'sigma_weight_pred', None)
              def _count(_params): return sum(p.numel() for p in _params)

              if _exp == 'D4':
                  _d4_incompatible = []
                  if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                      _d4_incompatible.append('C1_SOURCE_DIVERSIFICATION')
                  if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                      _d4_incompatible.append('SELECTIVE_AHDR')
                  if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                      _d4_incompatible.append('C2_STRUCTURE_GUIDANCE')
                  if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
                      _d4_incompatible.append('C3_DETECTION_BENEFIT')
                  if bool(det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
                      _d4_incompatible.append(
                          'C3V2_DETECTION_SEMANTIC_BENEFIT')
                  if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
                      _d4_incompatible.append('B2_OBJECT_AWARE')
                  if _d4_incompatible:
                      raise RuntimeError(
                          '[D4] incompatible mechanisms must be disabled: %s'
                          % _d4_incompatible
                      )

                  for _parameter in _teacher.parameters():
                      _parameter.requires_grad_(False)
                  for _parameter in _dis.parameters():
                      _parameter.requires_grad_(False)

                  _d4_adapter = _proj.d4_adapter
                  _d4_parameters = list(_d4_adapter.parameters())
                  for _parameter in _d4_parameters:
                      _parameter.requires_grad_(True)

                  _d4_trainable_names = [
                      name for name, parameter in _teacher.named_parameters()
                      if parameter.requires_grad
                  ]
                  _d4_unexpected = [
                      name for name in _d4_trainable_names
                      if not name.startswith('proj_norm.d4_adapter.')
                  ]
                  if _d4_unexpected:
                      raise RuntimeError(
                          '[D4] unexpected trainable teacher parameters: %s'
                          % _d4_unexpected
                      )

                  _d4_adapter_count = _count(
                      parameter for parameter in _d4_parameters
                      if parameter.requires_grad
                  )
                  _d4_render_count = _count(
                      parameter for parameter in _rn.parameters()
                      if parameter.requires_grad
                  )
                  _d4_teacher_count = _count(
                      parameter for parameter in _teacher.parameters()
                      if parameter.requires_grad
                  )

                  _d4_detector_modules = (
                      ('backbone_0', _teacher.backbone_0),
                      ('backbone_1', _teacher.backbone_1),
                      ('backbone_2', _teacher.backbone_2),
                      ('backbone_3', _teacher.backbone_3),
                      ('rpn_norm', _teacher.rpn_norm),
                      ('box_head_norm', _teacher.box_head_norm),
                      ('rpn_eval', _teacher.rpn_eval),
                      ('box_head_eval', _teacher.box_head_eval),
                  )
                  _d4_detector_count = sum(
                      parameter.numel()
                      for _, module in _d4_detector_modules
                      for parameter in module.parameters()
                      if parameter.requires_grad
                  )

                  if _d4_adapter_count != 59:
                      raise RuntimeError(
                          '[D4] adapter trainable parameter count must be 59; '
                          'got %s' % _d4_adapter_count
                      )
                  if _d4_render_count != 0:
                      raise RuntimeError(
                          '[D4] E2 render_net must remain frozen; got %s'
                          % _d4_render_count
                      )
                  if _d4_detector_count != 0:
                      raise RuntimeError(
                          '[D4] detector must remain frozen; got %s'
                          % _d4_detector_count
                      )
                  if _d4_teacher_count != 59:
                      raise RuntimeError(
                          '[D4] total teacher trainable params must be 59; '
                          'got %s' % _d4_teacher_count
                      )

                  _d4_lr = float(os.environ.get('SNORM_D4_LR', '1e-4'))
                  if _d4_lr <= 0.0:
                      raise RuntimeError('[D4] SNORM_D4_LR must be positive')

                  model_paramters += [{
                      'params': _d4_parameters,
                      'lr': _d4_lr,
                      'name': 'd4_final_residual_adapter',
                  }]

                  print('  [D4] Frozen-E2 Final Residual Adaptation')
                  print('  [D4] E2 render_net trainable params:',
                        _d4_render_count)
                  print('  [D4] detector trainable params:',
                        _d4_detector_count)
                  print('  [D4] adapter trainable params:',
                        _d4_adapter_count)
                  print('  [D4] total teacher trainable params:',
                        _d4_teacher_count)
                  print('  [D4] LR:', _d4_lr)
                  print('  [D4] ALPHA:',
                        float(os.environ.get('SNORM_D4_ALPHA', '0.05')))
                  a3_controller = None



              elif _exp == 'CDFKD':
                  _cfg = _teacher.cdfkd_config
                  _cdfkd_incompatible = []
                  if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                      _cdfkd_incompatible.append('C1_SOURCE_DIVERSIFICATION')
                  if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                      _cdfkd_incompatible.append('SELECTIVE_AHDR')
                  if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                      _cdfkd_incompatible.append('C2_STRUCTURE_GUIDANCE')
                  if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
                      _cdfkd_incompatible.append('C3_DETECTION_BENEFIT')
                  if bool(
                          det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
                      _cdfkd_incompatible.append(
                          'C3V2_DETECTION_SEMANTIC_BENEFIT'
                      )
                  if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
                      _cdfkd_incompatible.append('B2_OBJECT_AWARE')
                  if _cdfkd_incompatible:
                      raise RuntimeError(
                          '[CDFKD] incompatible legacy mechanisms must be '
                          'disabled: %s' % _cdfkd_incompatible
                      )
                  print('[CDFKD ISOLATION AUDIT] legacy mechanisms disabled')
                  _cdfkd_joint = bool(_cfg.get('e2_joint', False))
                  for _parameter in model_without_ddp.parameters():
                      _parameter.requires_grad_(False)
                  _cdfkd_adapters = _cdfkd_named_adapters(_teacher)
                  _cdfkd_adapter_parameters = [
                      p for _, module in _cdfkd_adapters
                      for p in module.parameters()
                  ]
                  for _parameter in _cdfkd_adapter_parameters:
                      _parameter.requires_grad_(True)

                  _e2_render_parameters = []
                  if _cdfkd_joint:
                      _e2_render_parameters = list(
                          _teacher.proj_norm.render_net.parameters()
                      )
                      for _parameter in _e2_render_parameters:
                          _parameter.requires_grad_(True)

                  _cdfkd_trainable_names = [
                      name for name, parameter in
                      model_without_ddp.named_parameters()
                      if parameter.requires_grad
                  ]
                  _allowed = (
                      'teacher.cdfkd_adapter.',
                      'teacher.cdfkd_feature_adapter.',
                  )
                  if _cdfkd_joint:
                      _allowed = _allowed + (
                          'teacher.proj_norm.render_net.',
                      )
                  if (not _cdfkd_trainable_names
                          or any(not name.startswith(_allowed)
                                 for name in _cdfkd_trainable_names)):
                      raise RuntimeError(
                          '[CDFKD] trainable whitelist failed: %s'
                          % _cdfkd_trainable_names
                      )

                  _cdfkd_count = _count(_cdfkd_adapter_parameters)
                  if _cdfkd_count <= 0:
                      raise RuntimeError('[CDFKD] adapter has no parameters')
                  _cdfkd_lr = float(os.environ.get(
                      'SNORM_CDFKD_LR', '1e-4'
                  ))
                  if _cdfkd_lr <= 0.0:
                      raise RuntimeError('[CDFKD] LR must be positive')
                  model_paramters += [{
                      'params': _cdfkd_adapter_parameters,
                      'lr': _cdfkd_lr,
                      'name': 'cdfkd_spatial_adapter',
                  }]

                  _e2_count = _count(_e2_render_parameters)
                  if _cdfkd_joint:
                      _e2_lr = float(os.environ.get(
                          'SNORM_CDFKD_E2_LR', '1e-5'
                      ))
                      if _e2_lr <= 0.0:
                          raise RuntimeError(
                              '[CDFKD] E2 joint LR must be positive'
                          )
                      if _e2_count <= 0:
                          raise RuntimeError(
                              '[CDFKD] E2 render_net has no parameters'
                          )
                      model_paramters += [{
                          'params': _e2_render_parameters,
                          'lr': _e2_lr,
                          'name': 'cdfkd_e2_render',
                      }]
                  else:
                      _e2_lr = 0.0

                  print(
                      '  [CDFKD] Spatial Adapter trainable params:',
                      _cdfkd_count
                  )
                  print(
                      '  [CDFKD] E2 render trainable params:', _e2_count
                  )
                  print(
                      '  [CDFKD] detector trainable params: 0'
                  )
                  print('  [CDFKD] Adapter LR:', _cdfkd_lr)
                  print('  [CDFKD] E2 LR:', _e2_lr)
                  print('[CDFKD ACCURACY CONFIG]', _cfg)
                  if bool(_cfg.get('detection_benefit_gate', False)):
                      print(
                          '[CDFKD GATE CONFIG] preset={} margin={:.4f} '
                          'floor={:.4f} sensitivity={:.4f} advsp_mu={:.4f} '
                          'adapter_anchor_weight={:.4f}'.format(
                              _cfg['preset'], _cfg['detection_gate_margin'],
                              _cfg['detection_gate_floor'],
                              _cfg['detection_gate_sensitivity'],
                              _cfg['advsp_mu'],
                              _cfg['adapter_anchor_weight'],
                          )
                      )
                  print(
                      '[CDFKD TRAINABLE PARAMS]',
                      [(name, _count(module.parameters()))
                       for name, module in _cdfkd_adapters]
                  )
                  a3_controller = None

              elif _exp in (
                      'ASAN_A5_DET_REFINE',
                      'ASAN_A5_SMALL_OBJECT_REFINE'):
                  for _parameter in model_without_ddp.parameters():
                      _parameter.requires_grad_(False)
                  _a5_rpn_parameters = list(
                      _teacher.rpn_norm.parameters()
                  )
                  _a5_roi_parameters = list(
                      _teacher.box_head_norm.parameters()
                  )
                  for _parameter in (
                          _a5_rpn_parameters + _a5_roi_parameters):
                      _parameter.requires_grad_(True)
                  _a5_trainable_names = [
                      name for name, parameter in
                      model_without_ddp.named_parameters()
                      if parameter.requires_grad
                  ]
                  _a5_unexpected = [
                      name for name in _a5_trainable_names
                      if not (
                          name.startswith('teacher.rpn_norm.')
                          or name.startswith('teacher.box_head_norm.'))
                  ]
                  if (not _a5_trainable_names or _a5_unexpected):
                      raise RuntimeError(
                          '[A5] optimizer whitelist failed: %s'
                          % _a5_trainable_names
                      )
                  _a5_asan_trainable = _count(
                      parameter for parameter
                      in _teacher.proj_norm.asan.parameters()
                      if parameter.requires_grad
                  )
                  _a5_ahdr_trainable = _count(
                      parameter for parameter
                      in _teacher.proj_norm.render_net.parameters()
                      if parameter.requires_grad
                  )
                  _a5_backbone_trainable = _count(itertools.chain(
                      (parameter for parameter
                       in _teacher.backbone_0.parameters()
                       if parameter.requires_grad),
                      (parameter for parameter
                       in _teacher.backbone_1.parameters()
                       if parameter.requires_grad),
                      (parameter for parameter
                       in _teacher.backbone_2.parameters()
                       if parameter.requires_grad),
                      (parameter for parameter
                       in _teacher.backbone_3.parameters()
                       if parameter.requires_grad),
                  ))
                  _a5_rpn_count = _count(_a5_rpn_parameters)
                  _a5_roi_count = _count(_a5_roi_parameters)
                  if (_a5_asan_trainable != 0
                          or _a5_ahdr_trainable != 0
                          or _a5_backbone_trainable != 0
                          or _a5_rpn_count <= 0
                          or _a5_roi_count <= 0):
                      raise RuntimeError('[A5] parameter audit failed')
                  _a5_lr = float(os.environ.get('SNORM_A5_LR', '5e-6'))
                  model_paramters += [{
                      'params': _a5_rpn_parameters + _a5_roi_parameters,
                      'lr': _a5_lr,
                      'name': 'a5_rpn_roi',
                  }]
                  if dist_utils.is_main_process():
                      print('[A5 PARAM AUDIT]')
                      print('ASAN trainable =', _a5_asan_trainable)
                      print('AHDR trainable =', _a5_ahdr_trainable)
                      print('backbone trainable =', _a5_backbone_trainable)
                      print('RPN trainable =', _a5_rpn_count)
                      print('ROI trainable =', _a5_roi_count)
                      print('[A5 OPTIMIZER] LR=5e-6 groups=RPN+ROI')
                  a3_controller = None

              elif _exp == 'ASAN_A0':
                  for _parameter in model_without_ddp.parameters():
                      _parameter.requires_grad_(False)
                  _asan_module = _teacher.proj_norm.asan
                  if _asan_module is None:
                      raise RuntimeError(
                          'ASAN_A0 requires initialized ASAN module'
                      )
                  for _parameter in _asan_module.parameters():
                      _parameter.requires_grad_(True)
                  _asan_parameters = list(_asan_module.parameters())
                  _asan_count = _count(_asan_parameters)
                  if _asan_count != 1713:
                      raise RuntimeError(
                          '[ASAN A0] expected 1713 trainable ASAN '
                          'parameters, got %d' % _asan_count
                      )
                  _total_count = _count(model_without_ddp.parameters())
                  _asan_names = [
                      name for name, parameter in
                      model_without_ddp.named_parameters()
                      if parameter.requires_grad
                  ]
                  if (not _asan_names or any(
                          not name.startswith('teacher.proj_norm.asan.')
                          for name in _asan_names)):
                      raise RuntimeError(
                          '[ASAN A0] trainable parameters are not ASAN-only: %s'
                          % _asan_names
                      )
                  _asan_lr = float(os.environ.get(
                      'SNORM_ASAN_LR', str(_base_lr)
                  ))
                  print('[ASAN A0] ASAN trainable parameters:', _asan_count)
                  if (_asan_feature_consistency or _asan_ahdr_det
                          or _asan_a4):
                      print(
                          '[ASAN {}] ASAN trainable params=1713'.format(
                              'A4' if _asan_a4 else (
                                  'A3' if _asan_ahdr_det else (
                                      'A2' if _asan_object_aware_feat else 'A1'
                                  )
                              )
                          )
                      )
                  print('[ASAN A0] total model parameters:', _total_count)
                  print(
                      '[ASAN A0] degradation mode:',
                      os.environ.get('SNORM_ASAN_DEGRADATION', 'mixed')
                  )
                  print(
                      '[ASAN A0] loss weights: rec=1.0 ssim={} edge={} id={}'
                      .format(
                          os.environ.get('SNORM_ASAN_LAMBDA_SSIM', '0.2'),
                          os.environ.get('SNORM_ASAN_LAMBDA_EDGE', '0.1'),
                          os.environ.get('SNORM_ASAN_LAMBDA_ID', '0.5'),
                      )
                  )
                  model_paramters += [{
                      'params': _asan_parameters,
                      'lr': _asan_lr,
                      'name': 'asan_a0',
                  }]
                  a3_controller = None

              elif _exp in ('D1', 'D2', 'D3'):
                  _d1_incompatible = []
                  if bool(det_cfg.C1_SOURCE_DIVERSIFICATION.ENABLED):
                      _d1_incompatible.append('C1_SOURCE_DIVERSIFICATION')
                  if bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                      _d1_incompatible.append('SELECTIVE_AHDR')
                  if bool(det_cfg.C2_STRUCTURE_GUIDANCE.ENABLED):
                      _d1_incompatible.append('C2_STRUCTURE_GUIDANCE')
                  if bool(det_cfg.C3_DETECTION_BENEFIT.ENABLED):
                      _d1_incompatible.append('C3_DETECTION_BENEFIT')
                  if bool(
                          det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
                      _d1_incompatible.append(
                          'C3V2_DETECTION_SEMANTIC_BENEFIT'
                      )
                  if bool(det_cfg.B2_OBJECT_AWARE.ENABLED):
                      _d1_incompatible.append('B2_OBJECT_AWARE')
                  if _d1_incompatible:
                      raise RuntimeError(
                          '[D1] incompatible mechanisms must be disabled: %s'
                          % _d1_incompatible
                      )

                  for _parameter in _teacher.parameters():
                      _parameter.requires_grad_(False)
                  for _parameter in _dis.parameters():
                      _parameter.requires_grad_(False)
                  _d1_render_parameters = list(_rn.parameters())
                  for _parameter in _d1_render_parameters:
                      _parameter.requires_grad_(True)

                  _d1_trainable_names = [
                      name for name, parameter in
                      _teacher.named_parameters()
                      if parameter.requires_grad
                  ]
                  for _name in _d1_trainable_names:
                      if not _name.startswith('proj_norm.render_net.'):
                          raise RuntimeError(
                              '[D1] unexpected trainable teacher parameter: '
                              + _name
                          )
                  _d1_render_count = _count(
                      parameter for parameter in _d1_render_parameters
                      if parameter.requires_grad
                  )
                  if _d1_render_count == 0:
                      raise RuntimeError(
                          '[D1] render_net has no trainable parameters'
                      )

                  _d1_detector_modules = (
                      ('backbone_0', _teacher.backbone_0),
                      ('backbone_1', _teacher.backbone_1),
                      ('backbone_2', _teacher.backbone_2),
                      ('backbone_3', _teacher.backbone_3),
                      ('rpn_norm', _teacher.rpn_norm),
                      ('box_head_norm', _teacher.box_head_norm),
                      ('rpn_eval', _teacher.rpn_eval),
                      ('box_head_eval', _teacher.box_head_eval),
                  )
                  _d1_detector_count = sum(
                      parameter.numel()
                      for _, module in _d1_detector_modules
                      for parameter in module.parameters()
                      if parameter.requires_grad
                  )
                  if _d1_detector_count != 0:
                      raise RuntimeError(
                          '[D1] detector trainable parameter count must be 0; '
                          'got %s' % _d1_detector_count
                      )
                  if _exp == 'D3':
                      _d1_det_weight = float(os.environ.get(
                          'SNORM_D3_DET_WEIGHT', '0.01'
                      ))
                  elif _exp == 'D2':
                      _d1_det_weight = float(os.environ.get(
                          'SNORM_D2_DET_WEIGHT', '0.005'
                      ))
                  else:
                      _d1_det_weight = float(os.environ.get(
                          'SNORM_D1_DET_WEIGHT', '0.01'
                      ))
                  if _d1_det_weight <= 0.0:
                      raise RuntimeError(
                          '[D1] SNORM_D1_DET_WEIGHT must be positive'
                      )
                  _d1_lr = _base_lr
                  if _exp == 'D2':
                      _d1_lr = float(os.environ.get('SNORM_D2_LR', '5e-6'))
                      for _parameter in _d1_render_parameters:
                          _parameter._d2_e2_anchor = _parameter.detach().clone()
                  elif _exp == 'D3':
                      _d1_lr = float(os.environ.get('SNORM_D3_LR', '1e-6'))
                      for _parameter in _d1_render_parameters:
                          # Fixed E2 center. Plain tensor by design: it must not
                          # enter the optimizer or receive gradients.
                          _parameter._d3_e2_center = _parameter.detach().clone()
                  model_paramters += [{
                      'params': _d1_render_parameters,
                      'lr': _d1_lr,
                      'name': ('d3_render_net' if _exp == 'D3'
                               else 'd2_render_net' if _exp == 'D2'
                               else 'd1_render_net'),
                  }]
                  print('  [D1] Frozen-Detector Task-Guided AHDR')
                  print('  [D1] render_net trainable params:',
                        _d1_render_count)
                  print('  [D1] detector trainable params:',
                        _d1_detector_count)
                  print('  [D1] optimizer params:', _d1_render_count)
                  print('  [D1] sigma_weight_pred trainable:',
                        bool(_sp is not None and any(
                            parameter.requires_grad
                            for parameter in _sp.parameters()
                        )))
                  print('  [{}] DET_WEIGHT:'.format(_exp), _d1_det_weight)
                  if _exp == 'D2':
                      print('  [D2] LR:', _d1_lr)
                      print('  [D2] ANCHOR_WEIGHT:', float(os.environ.get('SNORM_D2_ANCHOR_WEIGHT', '10.0')))
                  elif _exp == 'D3':
                      print('  [D3] LR:', _d1_lr)
                      print('  [D3] MAX_REL_DRIFT:',
                            float(os.environ.get('SNORM_D3_MAX_REL_DRIFT', '0.002')))
                  a3_controller = None
              elif _exp in ('B1', 'B2'):
                  if not _is_small_anchor_a:
                      raise RuntimeError(
                          '%s requires protected anchor sizes' % _exp
                      )
                  if not bool(det_cfg.SELECTIVE_AHDR.ENABLED):
                      raise RuntimeError(
                          '%s requires SELECTIVE_AHDR.ENABLED' % _exp
                      )
                  if float(_base_lr) != float(B2_OUTPUT_LR if _exp == 'B2' else B1_OUTPUT_LR):
                      raise RuntimeError(
                          '%s requires SOLVER.LR=%s; got %s'
                          % (_exp, B2_OUTPUT_LR if _exp == 'B2' else B1_OUTPUT_LR, _base_lr)
                      )
                  _gate_lr = float(det_cfg.SELECTIVE_AHDR.GATE_LR)
                  if _exp == 'B2':
                      _outputs, _gate, _gate_names = (
                          configure_b2_trainable_parameters(
                              model_without_ddp
                          )
                      )
                      _output_group = 'b2_new_32_anchor_output'
                      _gate_group = 'b2_object_aware_gate'
                  else:
                      _outputs, _gate, _gate_names = (
                          configure_b1_trainable_parameters(
                              model_without_ddp
                          )
                      )
                      _output_group = 'b1_new_32_anchor_output'
                      _gate_group = 'b1_selective_ahdr_gate'
                  model_paramters += [{
                      'params': _outputs,
                      'lr': B2_OUTPUT_LR if _exp == 'B2' else B1_OUTPUT_LR,
                      'name': _output_group,
                  }, {
                      'params': _gate,
                      'lr': _gate_lr,
                      'name': _gate_group,
                  }]
                  a3_controller = ProtectedSmallAnchorStep(
                      model_without_ddp,
                      extra_trainable_names=_gate_names,
                  )
              elif _exp in ('C1', 'C2', 'C3', 'C3V2'):
                  print('  [{}] 12-anchor detector training policy = E2'.format(_exp))
                  if _exp in ('C3', 'C3V2'):
                      for p in _teacher.parameters():
                          p.requires_grad_(False)
                  for p in _teacher.backbone_0.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_1.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_2.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_3.parameters(): p.requires_grad_(True)
                  for p in _teacher.proj_norm.parameters(): p.requires_grad_(False)
                  for p in _teacher.rpn_norm.parameters(): p.requires_grad_(True)
                  for p in _teacher.box_head_norm.parameters(): p.requires_grad_(True)
                  for p in _dis.parameters(): p.requires_grad_(False)
                  if _exp == 'C3':
                      for p in _teacher.detection_benefit_predictor.parameters():
                          p.requires_grad_(True)
                  elif _exp == 'C3V2':
                      for p in _teacher.detection_semantic_benefit_predictor.parameters():
                          p.requires_grad_(True)

                  _b3p = _count(_teacher.backbone_3.parameters())
                  _rp = _count(_teacher.rpn_norm.parameters())
                  _bp = _count(_teacher.box_head_norm.parameters())

                  print('  [{}] backbone_3 params:'.format(_exp), _b3p,
                        'rpn_norm params:', _rp,
                        'box_head_norm params:', _bp)
                  print('  [{}] backbone_3 lr:'.format(_exp), _base_lr * 0.1,
                        'detector head lr:', _base_lr)

                  model_paramters += [{
                      'params': _teacher.backbone_3.parameters(),
                      'lr': _base_lr * 0.1,
                      'name': _exp.lower() + '_backbone_3',
                  }]
                  model_paramters += [{
                      'params': _teacher.rpn_norm.parameters(),
                      'lr': _base_lr,
                      'name': _exp.lower() + '_rpn_norm',
                  }]
                  model_paramters += [{
                      'params': _teacher.box_head_norm.parameters(),
                      'lr': _base_lr,
                      'name': _exp.lower() + '_box_head_norm',
                  }]
                  if _exp == 'C3':
                      _predictor = _teacher.detection_benefit_predictor
                      _predictor_lr = float(
                          det_cfg.C3_DETECTION_BENEFIT.PREDICTOR_LR
                      )
                      _predictor_params = _count(_predictor.parameters())
                      print('  [C3] benefit predictor params:',
                            _predictor_params, 'lr:', _predictor_lr)
                      model_paramters += [{
                          'params': _predictor.parameters(),
                          'lr': _predictor_lr,
                          'name': 'c3_detection_benefit_predictor',
                      }]
                  elif _exp == 'C3V2':
                      _predictor = (
                          _teacher.detection_semantic_benefit_predictor
                      )
                      _predictor_lr = float(
                          det_cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.PREDICTOR_LR
                      )
                      _predictor_params = _count(_predictor.parameters())
                      print('  [C3-V2] semantic predictor params:',
                            _predictor_params, 'lr:', _predictor_lr)
                      model_paramters += [{
                          'params': _predictor.parameters(),
                          'lr': _predictor_lr,
                          'name': 'c3v2_detection_semantic_predictor',
                      }]

                  a3_controller = None
              elif _exp == 'A4':
                  if not _is_small_anchor_a:
                      raise RuntimeError('A4 requires anchor sizes (32,64,128,256,512)')
                  if float(_base_lr) != float(A4_OUTPUT_LR):
                      raise RuntimeError(
                          'A4 requires SOLVER.LR=%s; got %s'
                          % (A4_OUTPUT_LR, _base_lr)
                      )
                  _a4_outputs, _a4_conv, _a4_conv_names = (
                      configure_a4_trainable_parameters(model_without_ddp)
                  )
                  model_paramters += [{
                      'params': _a4_outputs,
                      'lr': A4_OUTPUT_LR,
                      'name': 'a4_new_32_anchor_output',
                  }, {
                      'params': _a4_conv,
                      'lr': A4_SHARED_CONV_LR,
                      'name': 'a4_rpn_shared_conv',
                  }]
                  a3_controller = ProtectedSmallAnchorStep(
                      model_without_ddp,
                      extra_trainable_names=_a4_conv_names,
                  )
              elif _exp == 'A3':
                  if not _is_small_anchor_a:
                      raise RuntimeError('A3 requires anchor sizes (32,64,128,256,512)')
                  _a3_parameters = configure_a3_trainable_parameters(model_without_ddp)
                  model_paramters += [{
                      'params': _a3_parameters,
                      'lr': _base_lr,
                      'name': 'a3_new_32_anchor_output_channels',
                  }]
                  a3_controller = ProtectedSmallAnchorStep(model_without_ddp)
              elif _exp == 'E1':
                  print('  [E1] SNORM_EXPERIMENT=E1: 冻结 backbone+proj_norm；训练 rpn_norm + box_head_norm')
                  for p in _teacher.backbone_0.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_1.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_2.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_3.parameters(): p.requires_grad_(False)
                  for p in _teacher.proj_norm.parameters(): p.requires_grad_(False)
                  for p in _teacher.rpn_norm.parameters(): p.requires_grad_(True)
                  for p in _teacher.box_head_norm.parameters(): p.requires_grad_(True)
                  for p in _dis.parameters(): p.requires_grad_(False)
                  _rp = _count(_teacher.rpn_norm.parameters())
                  _bp = _count(_teacher.box_head_norm.parameters())
                  print('  [E1] rpn_norm params:', _rp, 'box_head_norm params:', _bp, 'total:', _rp + _bp)
                  model_paramters += [{'params': _teacher.rpn_norm.parameters(), 'lr': _base_lr}]
                  model_paramters += [{'params': _teacher.box_head_norm.parameters(), 'lr': _base_lr}]
              elif _exp == 'E2':
                  print('  [E2] SNORM_EXPERIMENT=E2: 冻结 backbone_0/1/2+proj_norm；训练 backbone_3(lr×0.1) + rpn_norm + box_head_norm')
                  for p in _teacher.backbone_0.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_1.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_2.parameters(): p.requires_grad_(False)
                  for p in _teacher.proj_norm.parameters(): p.requires_grad_(False)
                  for p in _teacher.backbone_3.parameters(): p.requires_grad_(True)
                  for p in _teacher.rpn_norm.parameters(): p.requires_grad_(True)
                  for p in _teacher.box_head_norm.parameters(): p.requires_grad_(True)
                  for p in _dis.parameters(): p.requires_grad_(False)
                  _b3p = _count(_teacher.backbone_3.parameters())
                  _rp = _count(_teacher.rpn_norm.parameters())
                  _bp = _count(_teacher.box_head_norm.parameters())
                  print('  [E2] backbone_3 params:', _b3p, '(lr×0.1), rpn_norm:', _rp, 'box_head_norm:', _bp, 'total:', _b3p + _rp + _bp)
                  model_paramters += [{'params': _teacher.backbone_3.parameters(), 'lr': _base_lr * 0.1}]
                  model_paramters += [{'params': _teacher.rpn_norm.parameters(), 'lr': _base_lr}]
                  model_paramters += [{'params': _teacher.box_head_norm.parameters(), 'lr': _base_lr}]
              else:
                  _exp = 'E0'
                  if _sp is not None:
                      print('  [E0] baseline: 冻结 teacher+dis；训练 render_net + sigma_weight_pred')
                      for p in _teacher.parameters(): p.requires_grad_(False)
                      for p in _dis.parameters(): p.requires_grad_(False)
                      for p in _rn.parameters(): p.requires_grad_(True)
                      for p in _sp.parameters(): p.requires_grad_(True)
                      _rn_params = _count(_rn.parameters())
                      _sg_params = _count(_sp.parameters())
                      print('  [E0] render_net params:', _rn_params, 'sigma_weight_pred params:', _sg_params)
                      model_paramters += [{'params': _rn.parameters(), 'lr': _base_lr}]
                      model_paramters += [{'params': _sp.parameters(), 'lr': _base_lr}]
                  else:
                      for p in _teacher.parameters(): p.requires_grad_(False)
                      for p in _dis.parameters(): p.requires_grad_(False)
                      for p in _rn.parameters(): p.requires_grad_(True)
                      model_paramters += [{'params': _rn.parameters(), 'lr': _base_lr}]
                      model_paramters += [{'params': _dis.parameters(), 'lr': _base_lr}]
              print('  [SNORM_EXPERIMENT] active =', _exp)
          if _is_small_anchor_a:
              print('[A_SMALLANCHOR TRAINABLE GROUPS]')
              for _group_index, _group in enumerate(model_paramters):
                  _group_params = list(_group['params'])
                  _group['params'] = _group_params
                  print('group={} lr={} trainable_params={}'.format(
                      _group_index, _group.get('lr', det_cfg.SOLVER.LR),
                      sum(p.numel() for p in _group_params if p.requires_grad)
                  ))
          optimizer_model = torch.optim.Adam(model_paramters, det_cfg.SOLVER.LR, betas=(0.9, 0.999), weight_decay=det_cfg.SOLVER.WEIGHT_DECAY)
          if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD':
              _cdfkd_teacher = model_without_ddp.teacher
              _cdfkd_joint = bool(
                  _cdfkd_teacher.cdfkd_config.get('e2_joint', False)
              )
              _cdfkd_allowed_optimizer_ids = set(
                  id(parameter) for _, module in _cdfkd_named_adapters(
                      _cdfkd_teacher) for parameter in module.parameters()
              )
              if _cdfkd_joint:
                  _cdfkd_allowed_optimizer_ids.update(
                      id(parameter) for parameter in
                      _cdfkd_teacher.proj_norm.render_net.parameters()
                  )
              _cdfkd_optimizer_ids = set(
                  id(parameter)
                  for group in optimizer_model.param_groups
                  for parameter in group['params']
              )
              if _cdfkd_optimizer_ids != _cdfkd_allowed_optimizer_ids:
                  raise RuntimeError(
                      '[CDFKD] optimizer parameters do not match {} whitelist'
                      .format(
                          'adapter+E2-render'
                          if _cdfkd_joint else 'adapter-only'
                      )
                  )
              print(
                  '[CDFKD OPTIMIZER AUDIT] exact {} whitelist passed'.format(
                      'adapter+E2-render'
                      if _cdfkd_joint else 'adapter-only'
                  )
              )
          if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'D1':
              _d1_allowed_optimizer_ids = set(
                  id(parameter)
                  for parameter in
                  model_without_ddp.teacher.proj_norm.render_net.parameters()
              )
              _d1_optimizer_ids = set(
                  id(parameter)
                  for group in optimizer_model.param_groups
                  for parameter in group['params']
              )
              if _d1_optimizer_ids != _d1_allowed_optimizer_ids:
                  raise RuntimeError(
                      '[D1] optimizer parameters are not exactly render_net'
                  )
          if a3_controller is not None:
              if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'B2':
                  audit_b2_trainable_parameters(
                      model_without_ddp, optimizer_model,
                      output_lr=B2_OUTPUT_LR,
                      gate_lr=float(det_cfg.SELECTIVE_AHDR.GATE_LR),
                  )
              elif os.environ.get('SNORM_EXPERIMENT', 'E0') == 'B1':
                  audit_b1_trainable_parameters(
                      model_without_ddp, optimizer_model,
                      output_lr=B1_OUTPUT_LR,
                      gate_lr=float(det_cfg.SELECTIVE_AHDR.GATE_LR),
                  )
              elif os.environ.get('SNORM_EXPERIMENT', 'E0') == 'A4':
                  audit_a4_trainable_parameters(model_without_ddp, optimizer_model)
              else:
                  audit_a3_trainable_parameters(model_without_ddp, optimizer_model)
          _total_epochs = det_cfg.SOLVER.EPOCHS
          _t_max = max(1, _total_epochs * len(train_loader))
          if os.environ.get('SNORM_EXPERIMENT', 'E0') in ('A4', 'B1', 'B2'):
              _a4_min_factor = 1e-6 / A4_OUTPUT_LR
              def _a4_lr_factor(_step):
                  _progress = min(float(_step), float(_t_max)) / float(_t_max)
                  return _a4_min_factor + 0.5 * (1.0 - _a4_min_factor) * (
                      1.0 + math.cos(math.pi * _progress)
                  )
              schedulers = [
                  torch.optim.lr_scheduler.LambdaLR(
                      optimizer_model, lr_lambda=_a4_lr_factor
                  ),
              ]
          else:
              schedulers = [
                 torch.optim.lr_scheduler.CosineAnnealingLR(
                     optimizer_model, T_max=_t_max, eta_min=1e-6
                 ),
              ]

          optimizers = [optimizer_model]
          optimizers_evaluation = []

    else:
          if det_cfg.MODEL.MODE.PJOTYPE == 'BN':
              _base = model_without_ddp.teacher
              model_paramters += [{'params': _base.parameters(),'lr':det_cfg.SOLVER.LR}]
          else:
              _base = model_without_ddp.student if hasattr(model_without_ddp, 'student') else model_without_ddp.teacher
              model_paramters += [{'params': _base.backbone.parameters(),'lr':det_cfg.SOLVER.LR}]
              model_paramters += [{'params': _base.rpn.parameters(),'lr':det_cfg.SOLVER.LR}]
              for name, module in _base.box_head.named_children():
                model_paramters += [{'params': module.parameters(),'lr':det_cfg.SOLVER.LR}]
          optimizer_model = torch.optim.Adam(model_paramters, det_cfg.SOLVER.LR, betas=(0.9, 0.999), weight_decay=det_cfg.SOLVER.WEIGHT_DECAY)
          schedulers = [
             torch.optim.lr_scheduler.MultiStepLR(optimizer_model, det_cfg.SOLVER.STEPS, gamma=det_cfg.SOLVER.GAMMA)
          ]
          optimizers = [optimizer_model]

    _a5_resume_epoch = None
    _a5_resume_consumed = 0
    _a5_resume_rng_state = None
    if _a5_resume_path:
        _a5_checkpoint = torch.load(
            _a5_resume_path, map_location='cpu'
        )
        _a5_required_keys = {
            'model', 'optimizer', 'scheduler', 'epoch',
            'global_step', 'consumed_iterations', 'world_size',
            'rng_states', 'a5_checkpoint_version',
        }
        _a5_missing_keys = sorted(
            _a5_required_keys - set(_a5_checkpoint.keys())
        )
        if _a5_missing_keys:
            raise RuntimeError(
                '[A5][resume] missing checkpoint keys: %s'
                % _a5_missing_keys
            )
        _a5_saved_experiment = _a5_checkpoint.get(
            'a5_experiment', 'ASAN_A5_DET_REFINE'
        )
        if (_a5_checkpoint['a5_checkpoint_version'] != 1
                or not _a5_checkpoint.get(
                    'a5_detector_refinement', False)
                or not _a5_checkpoint.get(
                    'asan_checkpoint_external', False)
                or _a5_saved_experiment != _experiment_name):
            raise RuntimeError(
                '[A5][resume] incompatible checkpoint identifier: '
                'saved={} current={}'.format(
                    _a5_saved_experiment, _experiment_name
                )
            )
        _a5_saved_world_size = int(_a5_checkpoint['world_size'])
        if _a5_saved_world_size != dist_utils.get_world_size():
            raise RuntimeError(
                '[A5][resume] world size mismatch: saved={} current={}'
                .format(
                    _a5_saved_world_size,
                    dist_utils.get_world_size(),
                )
            )
        _a5_incompatible = model_without_ddp.load_state_dict(
            _a5_checkpoint['model'], strict=False
        )
        _a5_expected_missing = set(
            'teacher.proj_norm.asan.' + name
            for name in model_without_ddp.teacher.proj_norm.asan.state_dict().keys()
        )
        if (set(_a5_incompatible.missing_keys)
                != _a5_expected_missing
                or _a5_incompatible.unexpected_keys):
            raise RuntimeError(
                '[A5][resume] model state mismatch: missing=%s '
                'unexpected=%s'
                % (
                    sorted(_a5_incompatible.missing_keys),
                    sorted(_a5_incompatible.unexpected_keys),
                )
            )
        optimizers[0].load_state_dict(_a5_checkpoint['optimizer'])
        schedulers[0].load_state_dict(_a5_checkpoint['scheduler'])
        global_step = int(_a5_checkpoint['global_step'])
        _a5_resume_epoch = int(_a5_checkpoint['epoch'])
        _a5_resume_consumed = int(
            _a5_checkpoint['consumed_iterations']
        )
        if (_a5_resume_epoch < 0
                or _a5_resume_epoch >= int(det_cfg.SOLVER.EPOCHS)
                or _a5_resume_consumed < 0
                or _a5_resume_consumed > len(train_loader)):
            raise RuntimeError(
                '[A5][resume] invalid epoch/iteration progress'
            )
        _a5_rng_states = _a5_checkpoint['rng_states']
        if len(_a5_rng_states) != dist_utils.get_world_size():
            raise RuntimeError(
                '[A5][resume] RNG world-size mismatch'
            )
        _a5_resume_rng_state = _a5_rng_states[
            dist_utils.get_rank()
        ]
        if dist_utils.get_world_size() > 1:
            torch.distributed.barrier()
        if dist_utils.is_main_process():
            print(
                '[A5][resume] checkpoint={} epoch={} global_step={}'
                .format(
                    _a5_resume_path, _a5_resume_epoch, global_step
                ),
                flush=True,
            )
            print(
                '[A5][resume] optimizer LR={} consumed_iterations={} '
                'next_iteration={}'.format(
                    [group['lr']
                     for group in optimizers[0].param_groups],
                    _a5_resume_consumed,
                    _a5_resume_consumed,
                ),
                flush=True,
            )
        del _a5_checkpoint, _a5_rng_states

    losses_writer = None
    if dist_utils.is_main_process():
        losses_writer = SummaryWriter(os.path.join(work_dir, 'losses'))
        losses_writer.add_text('config', '{}'.format(str(det_cfg).replace('\n', '  \n')))
        losses_writer.add_text('args', str(args))

    metrics_writers = {}
    if dist_utils.is_main_process():
        test_dataset_names = [
            loader.dataset.dataset_name for loader in (test_loaders or [])
        ]
        for dataset_name in test_dataset_names:
            metrics_writers[dataset_name] = SummaryWriter(os.path.join(work_dir, 'metrics', dataset_name))

    start_time = time.time()
    epochs = det_cfg.SOLVER.EPOCHS
    global total_steps
    global global_end
    start_epoch = (
        _a5_resume_epoch
        if _a5_resume_epoch is not None
        else current_epoch + 1
    )
    total_steps = (epochs - start_epoch) * len(train_loader)
    print("Start training, total epochs: {} ({} - {}), total steps: {}".format(epochs - start_epoch, start_epoch, epochs - 1, total_steps))

    ##start memory process
    for epoch in range(start_epoch, epochs):
        if global_end:
              break
              
        if args.distributed:
            train_loader.batch_sampler.sampler.set_epoch(epoch)
            if target_loader is not None:
                target_loader.batch_sampler.sampler.set_epoch(epoch)

        def test_func():
            global best_mAP, current_foggy_mAP, current_night_mAP
            global best_sum_mAP, best_step, best_foggy_mAP, best_night_mAP
            updated = False
            model_det.eval()
            metrics = evaluation(model_det, test_loaders, device, det_cfg.TEST.EVAL_TYPES, output_dir=work_dir, iteration=global_step)
            if dist_utils.is_main_process() and losses_writer:
                for dataset_name, metric in metrics.items():
                    for k, v in metric.items():
                        metrics_writers[dataset_name].add_scalar('metrics/' + k, v, global_step=global_step)
                        if k == 'mAP':
                            if 'fog' in dataset_name.lower():
                                current_foggy_mAP = v
                            elif 'night' in dataset_name.lower():
                                current_night_mAP = v
                if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD':
                    current_sum = current_foggy_mAP + current_night_mAP
                    with open(os.path.join(work_dir, 'cdfkd_eval.txt'), 'a',
                              buffering=1) as _cdfkd_log:
                        _cdfkd_log.write('step={} fog={:.4f} night={:.4f} sum={:.4f}\n'.format(
                            global_step, current_foggy_mAP, current_night_mAP, current_sum))
                        _cdfkd_log.flush()
                    losses_writer.add_scalar('CDFKD/fog_mAP', current_foggy_mAP, global_step)
                    losses_writer.add_scalar('CDFKD/night_mAP', current_night_mAP, global_step)
                    losses_writer.add_scalar('CDFKD/sum_mAP', current_sum, global_step)
                if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'D1':
                    current_sum = current_foggy_mAP + current_night_mAP
                    if current_sum > best_sum_mAP:
                        best_sum_mAP = current_sum
                        best_mAP = current_sum
                        best_step = global_step
                        updated = True
                        print(
                            '[D1 BEST] step={} fog={:.4f} night={:.4f} '
                            'sum={:.4f}'.format(
                                best_step, current_foggy_mAP,
                                current_night_mAP, current_sum,
                            )
                        )
                else:
                    if current_foggy_mAP > 0.4 and current_night_mAP > 0.4:
                        current_sum = current_foggy_mAP + current_night_mAP
                        if current_sum > best_sum_mAP:
                            best_sum_mAP = current_sum
                            best_mAP = current_sum
                            best_step = global_step
                            best_foggy_mAP = current_foggy_mAP
                            best_night_mAP = current_night_mAP
                            updated = True
                            print('Both foggy ({:.4f}) and night ({:.4f}) mAP > 0.4, sum improved to {:.4f}'.format(
                                current_foggy_mAP, current_night_mAP, current_sum))
                    else:
                        print('Waiting for both foggy ({:.4f}) and night ({:.4f}) mAP to reach 0.4'.format(
                            current_foggy_mAP, current_night_mAP))
            model_det.train()
            set_d1_frozen_detector_bn_eval(model_det)
            return updated

        def save_func(
                filename=None, save_str=None, a5_rolling=False,
                a5_consumed_iterations=None, a5_rng_states=None):
            if a5_rolling and not dist_utils.is_main_process():
                return
            _save_model_state = model_without_ddp.state_dict()
            if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
                    'ASAN_A5_DET_REFINE',
                    'ASAN_A5_SMALL_OBJECT_REFINE'):
                _save_model_state = {
                    key: value
                    for key, value in _save_model_state.items()
                    if not key.startswith('teacher.proj_norm.asan.')
                }
            state_dict = {
                'model': _save_model_state,
                'current_epoch': epoch,
            }
            if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
                    'ASAN_A5_DET_REFINE',
                    'ASAN_A5_SMALL_OBJECT_REFINE'):
                state_dict['a5_detector_refinement'] = True
                state_dict['a5_experiment'] = os.environ.get(
                    'SNORM_EXPERIMENT', 'E0'
                )
                state_dict['asan_checkpoint_external'] = True
            filename = (
                filename if filename
                else 'model_epoch_{:02d}.pth'.format(epoch)
            )
            save_path = os.path.join(work_dir, filename)
            if a5_rolling:
                _expected_rolling_name = (
                    'a5_small_latest.pth'
                    if os.environ.get(
                        'SNORM_EXPERIMENT', 'E0'
                    ) == 'ASAN_A5_SMALL_OBJECT_REFINE'
                    else 'a5_latest.pth'
                )
                if filename != _expected_rolling_name:
                    raise RuntimeError(
                        '[A5][checkpoint] rolling filename must be %s'
                        % _expected_rolling_name
                    )
                if (a5_consumed_iterations is None
                        or a5_rng_states is None):
                    raise RuntimeError(
                        '[A5][checkpoint] incomplete rolling state'
                    )
                state_dict.update({
                    'optimizer': optimizers[0].state_dict(),
                    'scheduler': schedulers[0].state_dict(),
                    'epoch': epoch,
                    'global_step': global_step,
                    'consumed_iterations': int(
                        a5_consumed_iterations
                    ),
                    'world_size': dist_utils.get_world_size(),
                    'rng_states': a5_rng_states,
                    'a5_checkpoint_version': 1,
                })
                temporary_path = save_path + '.tmp'
                torch.save(state_dict, temporary_path)
                os.replace(temporary_path, save_path)
                print(
                    '[A5][checkpoint] saved rolling checkpoint: '
                    'step={} path={}'.format(global_step, save_path),
                    flush=True,
                )
            else:
                dist_utils.save_on_master(state_dict, save_path)
                if dist_utils.is_main_process():
                    print('Saved to {}'.format(save_path))
            if dist_utils.is_main_process() and save_str is not None:
                with open(os.path.join(work_dir, 'best.txt'), 'w') as f:
                    f.write(save_str)
            del state_dict, _save_model_state

        epoch_start = time.time()
        _resume_skip = (
            _a5_resume_consumed
            if _a5_resume_epoch is not None
            and epoch == _a5_resume_epoch else 0
        )
        _resume_rng = (
            _a5_resume_rng_state
            if _a5_resume_epoch is not None else None
        )
        train_one_epoch(model_det, None, optimizers, schedulers, train_loader, target_loader, device, epoch,
                writer=losses_writer, test_func=test_func, save_func=save_func, det_cfg=det_cfg, args=args,
                a3_controller=a3_controller,
                resume_skip_iterations=_resume_skip,
                resume_rng_state=_resume_rng)
        _a5_resume_epoch = None
        _a5_resume_consumed = 0
        _a5_resume_rng_state = None
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'ASAN_A0':
            print(
                '[ASAN DEBUG] main received train_one_epoch return',
                flush=True,
            )

 
        #if epoch> 0 and epoch % 4 ==0:
        if (epoch > -1
                and os.environ.get('SNORM_EXPERIMENT', 'E0')
                not in ('D1', 'CDFKD', 'ASAN_A0',
                        'ASAN_A5_DET_REFINE',
                        'ASAN_A5_SMALL_OBJECT_REFINE')):
            updated = test_func()
            if updated:
                save_func('best.pth', 'sum_mAP: {:.4f} (foggy: {:.4f}, night: {:.4f})'.format(best_mAP, current_foggy_mAP, current_night_mAP))
            print('Best sum mAP: {:.4f} (foggy: {:.4f}, night: {:.4f})'.format(best_mAP, current_foggy_mAP, current_night_mAP))
            
        # ASAN_A0 selection is source-only: fixed epoch, never target mAP.
        if os.environ.get('SNORM_EXPERIMENT', 'E0') in (
                'ASAN_A5_DET_REFINE',
                'ASAN_A5_SMALL_OBJECT_REFINE'):
            save_func(
                'a5_small_epoch_01.pth'
                if os.environ.get(
                    'SNORM_EXPERIMENT', 'E0'
                ) == 'ASAN_A5_SMALL_OBJECT_REFINE'
                else 'a5_epoch_01.pth'
            )
        elif os.environ.get('SNORM_EXPERIMENT', 'E0') == 'ASAN_A0':
            save_func('asan_epoch_{:02d}.pth'.format(epoch))
            _asan_fixed_steps = int(os.environ.get(
                'SNORM_ASAN_MAX_TRAIN_STEPS', '0'
            ))
            if (_asan_ahdr_det and _asan_fixed_steps > 0
                    and global_step >= _asan_fixed_steps):
                save_func(
                    'asan_fixed_step_{:05d}.pth'.format(
                        _asan_fixed_steps
                    )
                )
        elif (epoch > -1
                and os.environ.get('SNORM_EXPERIMENT', 'E0')
                not in ('D1', 'CDFKD')):
            if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'C3V2':
                save_func('model_epoch_latest.pth')
            else:
                save_func()

        epoch_cost = time.time() - epoch_start
        left = epochs - epoch - 1
        print('Epoch {} ended, cost {}. Left {} epochs, may cost {}'.format(epoch,
                                                                            str(datetime.timedelta(seconds=int(epoch_cost))),
                                                                            left,
                                                                            str(datetime.timedelta(seconds=int(left * epoch_cost)))))

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Total training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch Object Detection Training")
    parser.add_argument("--config-file", help="path to config file", type=str)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument("--test-only", help="Only test the model", action="store_true")
    parser.add_argument("--use_current_epoch", help="if use resume epoch", action="store_true")
    parser.add_argument("--config-gan", default='./gan/EFDM/configs/base_train.yaml', help="path to config file", type=str)
    parser.add_argument("--config-save", default='./configs/domain/save/save_MGUIT.yaml', help="path to config file", type=str)
    parser.add_argument("--GAN_TYPE", default='MGUIT', help="types of the transfer model", type=str)
    parser.add_argument('--Gan_TrInterval', default=100000, type=int, help='number of training interval on gan')
    parser.add_argument('--Special_Setting', default=['UNSB'], type=list, help='special types of the transfer model')
    parser.add_argument('--use_i2i', default="train", type=str, help='number of training interval on gan')

    # distributed training parameters
    parser.add_argument('--world-size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')

    parser.add_argument("opts", help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", type=int, default=0)
    #parser.add_argument("--local-rank", type=int, default=0)

    args = parser.parse_args()
    det_cfg.merge_from_file(args.config_file)
    det_cfg.merge_from_list(args.opts)
    det_cfg.freeze()
    dist_utils.init_distributed_mode(args)

    print(args)
    '''
    world_size = dist_utils.get_world_size()
    if world_size != 4:
        lr = cfg.SOLVER.LR * (float(world_size) / 4)
        print('Change lr from {} to {}'.format(cfg.SOLVER.LR, lr))
        cfg.merge_from_list(['SOLVER.LR', lr])
    '''
    print(det_cfg)
    os.makedirs(det_cfg.WORK_DIR, exist_ok=True)
    if dist_utils.is_main_process():
        with open(os.path.join(det_cfg.WORK_DIR, 'config.yaml'), 'w') as fid:
            fid.write(str(det_cfg))
    
    #signal.signal(signal.SIGTERM, term_sig_hanlder)
    main(det_cfg, args)
