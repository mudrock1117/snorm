import csv
import hashlib
import json
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
import pycocotools.mask as mask_util

from detection import utils
from detection.engine import error_audit
from detection.data.evaluations import coco_evaluation, voc_evaluation
from detection.data.transforms import de_normalize
from detection.data.source_diversification import (
    apply_controlled_source_stress,
    controlled_source_stress_conditions,
)
from detection.layers.mask_ops import paste_masks_in_image
from detection.utils import colormap
from detection.utils.dist_utils import is_main_process, all_gather, get_world_size
from detection.utils.visualizer import Visualizer


def _compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _match_predictions_to_gt(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, iou_thresh=0.5):
    num_pred = len(pred_boxes)
    num_gt = len(gt_boxes)
    if num_pred == 0 or num_gt == 0:
        return [], [], [], list(range(num_gt)), list(range(num_pred))

    iou_matrix = np.zeros((num_pred, num_gt))
    for i in range(num_pred):
        for j in range(num_gt):
            iou_matrix[i, j] = _compute_iou(pred_boxes[i], gt_boxes[j])

    matched_gt = set()
    matched_pred = set()
    matches = []

    order = np.argsort(-np.array(pred_scores))
    for pred_idx in order:
        best_iou = 0
        best_gt = -1
        for gt_idx in range(num_gt):
            if gt_idx in matched_gt:
                continue
            if iou_matrix[pred_idx, gt_idx] > best_iou:
                best_iou = iou_matrix[pred_idx, gt_idx]
                best_gt = gt_idx
        if best_iou >= iou_thresh:
            matched_gt.add(best_gt)
            matched_pred.add(pred_idx)
            matches.append((pred_idx, best_gt, best_iou))

    unmatched_gt = [i for i in range(num_gt) if i not in matched_gt]
    unmatched_pred = [i for i in range(num_pred) if i not in matched_pred]
    return matches, unmatched_gt, unmatched_pred, unmatched_gt, unmatched_pred


def save_error_analysis(image, img_meta, pred_boxes, pred_labels, pred_scores,
                        gt_boxes, gt_labels, dataset, output_dir, file_stem, threshold=0.5):
    if not is_main_process():
        return

    error_dir = os.path.join(output_dir, 'error_analysis')
    os.makedirs(error_dir, exist_ok=True)

    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return

    pred_boxes_list = pred_boxes.tolist() if hasattr(pred_boxes, 'tolist') else list(pred_boxes)
    pred_labels_list = pred_labels.tolist() if hasattr(pred_labels, 'tolist') else list(pred_labels)
    pred_scores_list = pred_scores.tolist() if hasattr(pred_scores, 'tolist') else list(pred_scores)
    gt_boxes_list = gt_boxes.tolist() if hasattr(gt_boxes, 'tolist') else list(gt_boxes)
    gt_labels_list = gt_labels.tolist() if hasattr(gt_labels, 'tolist') else list(gt_labels)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(12, 9))

    image_np = de_normalize(image, img_meta)
    ax.imshow(image_np)

    if len(gt_boxes_list) > 0:
        for i, (x1, y1, x2, y2) in enumerate(gt_boxes_list):
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            gt_cls_id = gt_labels_list[i]
            if hasattr(dataset, 'label2cat'):
                gt_cls_id = dataset.label2cat.get(gt_cls_id, gt_cls_id)
            gt_cls = dataset.CLASSES[gt_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= gt_cls_id < len(dataset.CLASSES) else str(gt_labels_list[i])
            ax.text(x1, max(0, y1 - 5), 'GT:{}'.format(gt_cls),
                    color='lime', fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    if len(pred_boxes_list) > 0:
        for i, (x1, y1, x2, y2) in enumerate(pred_boxes_list):
            score = pred_scores_list[i] if i < len(pred_scores_list) else 0
            if score < threshold:
                continue
            pred_cls_id = pred_labels_list[i] if i < len(pred_labels_list) else -1
            if hasattr(dataset, 'label2cat'):
                pred_cls_id = dataset.label2cat.get(pred_cls_id, pred_cls_id)
            pred_cls = dataset.CLASSES[pred_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= pred_cls_id < len(dataset.CLASSES) else str(pred_cls_id)
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=2, edgecolor='red', facecolor='none', linestyle='--')
            ax.add_patch(rect)
            ax.text(x1, min(image.shape[-2] - 5, y2 + 15), 'Pred:{}:{:.2f}'.format(pred_cls, score),
                    color='red', fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    matches, unmatched_gt, unmatched_pred, _, _ = _match_predictions_to_gt(
        pred_boxes_list, pred_labels_list, pred_scores_list,
        gt_boxes_list, gt_labels_list, iou_thresh=0.5
    )

    error_info = []

    for pred_idx, gt_idx, iou in matches:
        pred_cls_id = pred_labels_list[pred_idx]
        gt_cls_id = gt_labels_list[gt_idx]
        if hasattr(dataset, 'label2cat'):
            pred_cls_id = dataset.label2cat.get(pred_cls_id, pred_cls_id)
            gt_cls_id = dataset.label2cat.get(gt_cls_id, gt_cls_id)
        if pred_cls_id != gt_cls_id:
            pred_cls_name = dataset.CLASSES[pred_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= pred_cls_id < len(dataset.CLASSES) else str(pred_cls_id)
            gt_cls_name = dataset.CLASSES[gt_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= gt_cls_id < len(dataset.CLASSES) else str(gt_cls_id)
            error_info.append('  [ClsErr] Pred={} GT={} IoU={:.2f} Score={:.2f}'.format(
                pred_cls_name, gt_cls_name, iou, pred_scores_list[pred_idx]))
            x1, y1, x2, y2 = pred_boxes_list[pred_idx]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=3, edgecolor='magenta', facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1, 'ERR', color='magenta', fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

    for gt_idx in unmatched_gt:
        gt_cls_id = gt_labels_list[gt_idx]
        if hasattr(dataset, 'label2cat'):
            gt_cls_id = dataset.label2cat.get(gt_cls_id, gt_cls_id)
        gt_cls_name = dataset.CLASSES[gt_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= gt_cls_id < len(dataset.CLASSES) else str(gt_labels_list[gt_idx])
        error_info.append('  [Miss] GT={}'.format(gt_cls_name))
        x1, y1, x2, y2 = gt_boxes_list[gt_idx]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=3, edgecolor='yellow', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, max(0, y1 - 20), 'MISS', color='yellow', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8))

    for pred_idx in unmatched_pred:
        if pred_scores_list[pred_idx] < threshold:
            continue
        pred_cls_id = pred_labels_list[pred_idx]
        if hasattr(dataset, 'label2cat'):
            pred_cls_id = dataset.label2cat.get(pred_cls_id, pred_cls_id)
        pred_cls_name = dataset.CLASSES[pred_cls_id] if hasattr(dataset, 'CLASSES') and 0 <= pred_cls_id < len(dataset.CLASSES) else str(pred_cls_id)
        error_info.append('  [FP] Pred={} Score={:.2f}'.format(pred_cls_name, pred_scores_list[pred_idx]))
        x1, y1, x2, y2 = pred_boxes_list[pred_idx]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=3, edgecolor='cyan', facecolor='none', linestyle=':')
        ax.add_patch(rect)
        ax.text(x1, min(image.shape[-2] - 20, y2 + 30), 'FP', color='cyan', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8))

    n_errors = len(error_info)
    ax.set_title('Error Analysis ({} errors)\n'.format(n_errors) +
                 '\n'.join(error_info[:5]) +
                 ('\n...and {} more'.format(n_errors - 5) if n_errors > 5 else ''),
                 fontsize=9, loc='left')
    ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(error_dir, '{}_errors.png'.format(file_stem))
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def _cpu_prediction_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {
            key: _cpu_prediction_copy(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_cpu_prediction_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_prediction_copy(item) for item in value)
    return value


def _dump_eval_predictions(dataset, predictions, output_dir):
    try:
        enabled = int(os.environ.get(
            'SNORM_DUMP_EVAL_PREDICTIONS', '0'
        ))
    except ValueError:
        raise ValueError(
            'SNORM_DUMP_EVAL_PREDICTIONS must be 0 or 1'
        )
    if enabled not in (0, 1):
        raise ValueError(
            'SNORM_DUMP_EVAL_PREDICTIONS must be 0 or 1, got %s'
            % enabled
        )
    if not enabled:
        return

    prediction_dir = os.environ.get(
        'SNORM_DUMP_EVAL_PREDICTIONS_DIR', ''
    ).strip()
    if not prediction_dir:
        prediction_dir = os.path.join(output_dir, 'prediction_dumps')
    tag = os.environ.get(
        'SNORM_DUMP_EVAL_PREDICTIONS_TAG', 'eval'
    ).strip() or 'eval'
    dataset_name = str(dataset.dataset_name)
    for separator in (os.sep, os.altsep, '/', '\\'):
        if separator:
            tag = tag.replace(separator, '_')
            dataset_name = dataset_name.replace(separator, '_')
    os.makedirs(prediction_dir, exist_ok=True)
    dump_path = os.path.join(
        prediction_dir,
        '%s_%s_predictions.pkl' % (tag, dataset_name),
    )
    dump_predictions = _cpu_prediction_copy(predictions)
    if len(dump_predictions) != len(predictions):
        raise RuntimeError(
            'Prediction dump sample count changed during CPU conversion'
        )
    with open(dump_path, 'wb') as stream:
        pickle.dump(
            dump_predictions, stream, protocol=pickle.HIGHEST_PROTOCOL
        )
    print(
        '[EVAL PREDICTION DUMP] dataset=%s samples=%d path=%s'
        % (dataset.dataset_name, len(predictions), dump_path)
    )


def _accumulate_predictions_from_multiple_gpus(predictions_per_gpu):
    all_predictions = all_gather(predictions_per_gpu)
    if not is_main_process():
        return
    # merge the list of dicts
    predictions = {}
    for p in all_predictions:
        predictions.update(p)
    return predictions



def _asan_source_step_utility(detection, target, iou_threshold=0.5,
                              score_threshold=0.05):
    pred_boxes = detection['boxes'].detach().cpu().numpy()
    pred_scores = detection['scores'].detach().cpu().numpy()
    pred_labels = detection['labels'].detach().cpu().numpy()
    gt_boxes = target['boxes']
    gt_labels = target['labels']
    if isinstance(gt_boxes, torch.Tensor):
        gt_boxes = gt_boxes.detach().cpu().numpy()
    else:
        gt_boxes = np.asarray(gt_boxes)
    if isinstance(gt_labels, torch.Tensor):
        gt_labels = gt_labels.detach().cpu().numpy()
    else:
        gt_labels = np.asarray(gt_labels)

    valid = np.where(pred_scores >= score_threshold)[0]
    valid = valid[np.argsort(-pred_scores[valid])]
    matched_gt = set()
    matched_ious = []
    matched_scores = []
    for pred_index in valid:
        best_gt = None
        best_iou = 0.0
        for gt_index in range(len(gt_boxes)):
            if gt_index in matched_gt:
                continue
            if int(pred_labels[pred_index]) != int(gt_labels[gt_index]):
                continue
            iou = _compute_iou(
                pred_boxes[pred_index], gt_boxes[gt_index]
            )
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_index
        if best_gt is not None and best_iou >= iou_threshold:
            matched_gt.add(best_gt)
            matched_ious.append(float(best_iou))
            matched_scores.append(float(pred_scores[pred_index]))

    recall = (
        float(len(matched_gt)) / float(len(gt_boxes))
        if len(gt_boxes) else 1.0
    )
    mean_iou = (
        float(sum(matched_ious)) / float(len(matched_ious))
        if matched_ious else 0.0
    )
    mean_score = (
        float(sum(matched_scores)) / float(len(matched_scores))
        if matched_scores else 0.0
    )
    return (recall + mean_iou + mean_score) / 3.0


def _asan_source_step_prediction(detection, img_meta, dataset):
    boxes = detection['boxes'].detach().cpu().clone()
    boxes /= img_meta['scale_factor']
    labels = detection['labels'].detach().cpu().tolist()
    if hasattr(dataset, 'label2cat'):
        labels = [dataset.label2cat[label] for label in labels]
    return {
        'boxes': boxes.tolist(),
        'scores': detection['scores'].detach().cpu().tolist(),
        'labels': labels,
    }


@torch.no_grad()
def run_asan_source_step_audit(model, data_loader, device, output_dir,
                               max_samples=0):
    dataset = data_loader.dataset
    if dataset.dataset_name != 'bdd_daytime_clear_train':
        raise RuntimeError(
            'ASAN source step audit requires bdd_daytime_clear_train, got %s'
            % dataset.dataset_name
        )
    if get_world_size() != 1:
        raise RuntimeError(
            'ASAN source step audit requires single-process evaluation'
        )
    model.eval()
    model_inner = model.module if hasattr(model, 'module') else model
    teacher = model_inner.teacher
    teacher.proj_norm.eval()
    for parameter in teacher.proj_norm.parameters():
        parameter.requires_grad_(False)
    detector_modules = (
        teacher.backbone_0, teacher.backbone_1,
        teacher.backbone_2, teacher.backbone_3,
        teacher.rpn_norm, teacher.box_head_norm,
    )
    for module in detector_modules:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    seed = int(os.environ.get(
        'SNORM_ASAN_SOURCE_STEP_AUDIT_SEED', '1337'
    ))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    predictions = {step: {} for step in range(1, 7)}
    rows = []
    comparison_steps = tuple(range(1, 6))
    comparisons = {
        step: {'win': 0, 'tie': 0, 'loss': 0,
               'win_d1': [], 'tie_d1': [], 'loss_d1': []}
        for step in comparison_steps
    }
    best_counts = {step: 0 for step in range(1, 7)}
    best_d1 = {step: [] for step in range(1, 7)}
    processed = 0
    header = 'ASAN source Step1-6 audit:'
    for images, img_metas, targets, _, _, _, _, _ in data_loader:
        if max_samples > 0 and processed >= max_samples:
            break
        if len(img_metas) != 1 or len(targets) != 1:
            raise RuntimeError(
                'ASAN source step audit requires evaluation batch size 1'
            )
        images = images.to(device)
        model(images, img_metas, targets, moe_mode=7)
        batch = getattr(
            teacher, '_asan_source_step_audit_batch', None
        )
        if batch is None:
            raise RuntimeError(
                'ASAN source step audit batch was not produced'
            )
        detections = batch['detections']
        d1_values = batch['d1']
        if len(d1_values) != 1:
            raise RuntimeError('ASAN source step audit D1 batch mismatch')

        img_meta = img_metas[0]
        image_id = img_meta['img_info']['id']
    if hasattr(image_id, 'item'):
        image_id = image_id.item()
        utilities = {}
        for step in range(1, 7):
            if step not in detections or len(detections[step]) != 1:
                raise RuntimeError(
                    'ASAN source step %d detection batch mismatch' % step
                )
            detection = detections[step][0]
            utilities[step] = _asan_source_step_utility(
                detection, targets[0]
            )
            predictions[step][image_id] = _asan_source_step_prediction(
                detection, img_meta, dataset
            )

        d1 = float(d1_values[0])
        best_step = max(
            range(1, 7), key=lambda step: (utilities[step], -step)
        )
        best_counts[best_step] += 1
        best_d1[best_step].append(d1)
        row = {
            'sample_id': image_id,
            'd1': d1,
            'best_step': best_step,
        }
        for step in range(1, 7):
            row['step%d_utility' % step] = utilities[step]
        rows.append(row)

        for candidate_step in comparison_steps:
            difference = utilities[6] - utilities[candidate_step]
            if abs(difference) <= 1e-12:
                outcome = 'tie'
            elif difference > 0.0:
                outcome = 'win'
            else:
                outcome = 'loss'
            comparisons[candidate_step][outcome] += 1
            comparisons[candidate_step][outcome + '_d1'].append(d1)
        processed += 1
        if processed % 100 == 0:
            print('%s %d samples' % (header, processed))

    if processed == 0:
        raise RuntimeError('ASAN source step audit produced no samples')
    if any(len(predictions[step]) != processed for step in range(1, 7)):
        raise RuntimeError(
            'ASAN source step audit prediction count mismatch'
        )

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(
        output_dir, 'asan_source_step_audit.csv'
    )
    fieldnames = (
        ['sample_id', 'd1', 'best_step']
        + ['step%d_utility' % step for step in range(1, 7)]
    )
    with open(csv_path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metrics = {}
    for step in range(1, 7):
        step_dir = os.path.join(output_dir, 'step%d' % step)
        os.makedirs(step_dir, exist_ok=True)
        metrics[step] = voc_evaluation(
            dataset, predictions[step], step_dir,
            iteration=step, use_07_metric=False,
        )

    summary_path = os.path.join(
        output_dir, 'asan_source_step_summary.txt'
    )
    summary_lines = [
        'dataset=bdd_daytime_clear_train',
        'source_only=True',
        'degradation=%s' % os.environ.get(
            'SNORM_ASAN_DEGRADATION', 'mixed'
        ),
        'seed=%d' % seed,
        'samples=%d' % processed,
        'max_samples=%d' % max_samples,
        'utility=(class-aware matched recall + mean matched IoU + '
        'mean matched confidence) / 3',
    ]
    for step in range(1, 7):
        summary_lines.append(
            'Step%d mAP=%.8f mREC=%.8f best_ratio=%.8f '
            'best_mean_d1=%.8f'
            % (
                step, metrics[step]['mAP'], metrics[step]['mREC'],
                float(best_counts[step]) / float(processed),
                (
                    float(sum(best_d1[step])) / len(best_d1[step])
                    if best_d1[step] else 0.0
                ),
            )
        )
    for candidate_step in comparison_steps:
        item = comparisons[candidate_step]
        summary_lines.append(
            'Step6_vs_Step%d win=%d tie=%d loss=%d '
            'win_mean_d1=%.8f tie_mean_d1=%.8f loss_mean_d1=%.8f'
            % (
                candidate_step, item['win'], item['tie'], item['loss'],
                (
                    float(sum(item['win_d1'])) / len(item['win_d1'])
                    if item['win_d1'] else 0.0
                ),
                (
                    float(sum(item['tie_d1'])) / len(item['tie_d1'])
                    if item['tie_d1'] else 0.0
                ),
                (
                    float(sum(item['loss_d1'])) / len(item['loss_d1'])
                    if item['loss_d1'] else 0.0
                ),
            )
        )
    overall_best = max(
        range(1, 7), key=lambda step: metrics[step]['mAP']
    )
    complement_best = max(
        comparison_steps, key=lambda step: comparisons[step]['loss']
    )
    summary_lines.append('overall_best_step=%d' % overall_best)
    summary_lines.append(
        'step6_best_complement_candidate=%d' % complement_best
    )
    with open(summary_path, 'w') as stream:
        stream.write('\n'.join(summary_lines) + '\n')
    print(
        '[ASAN SOURCE STEP AUDIT] samples=%d csv=%s summary=%s'
        % (processed, csv_path, summary_path)
    )
    return metrics




@torch.no_grad()
def run_asan_alpha_oracle_audit(model, data_loader, device, output_dir):
    dataset = data_loader.dataset
    if dataset.dataset_name != 'bdd_daytime_clear_train':
        raise RuntimeError(
            'ASAN alpha oracle audit requires bdd_daytime_clear_train, got %s'
            % dataset.dataset_name
        )
    if get_world_size() != 1:
        raise RuntimeError(
            'ASAN alpha oracle audit requires single-process evaluation'
        )
    num_shards = int(os.environ.get(
        'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS', '1'
    ))
    shard_id = int(os.environ.get(
        'SNORM_ASAN_ALPHA_ORACLE_SHARD_ID', '0'
    ))
    if num_shards < 1:
        raise ValueError(
            'SNORM_ASAN_ALPHA_ORACLE_NUM_SHARDS must be >= 1'
        )
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(
            'SNORM_ASAN_ALPHA_ORACLE_SHARD_ID must satisfy '
            '0 <= SHARD_ID < NUM_SHARDS'
        )

    model.eval()
    model_inner = model.module if hasattr(model, 'module') else model
    teacher = model_inner.teacher
    teacher.proj_norm.eval()
    frozen_modules = (
        teacher.proj_norm,
        teacher.backbone_0, teacher.backbone_1,
        teacher.backbone_2, teacher.backbone_3,
        teacher.rpn_norm, teacher.box_head_norm,
    )
    for module in frozen_modules:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    seed = int(os.environ.get(
        'SNORM_ASAN_ALPHA_ORACLE_AUDIT_SEED', '1337'
    ))
    alpha_grid = (
        ('000', 0.00), ('025', 0.25), ('050', 0.50),
        ('075', 0.75), ('100', 1.00),
    )
    utility_sums = {tag: 0.0 for tag, _ in alpha_grid}
    best_counts = {tag: 0 for tag, _ in alpha_grid}
    best_d1 = {tag: [] for tag, _ in alpha_grid}
    rows = []
    sample_ids = set()
    global_candidate_count = 0
    oracle_utility_sum = 0.0
    less_than_one_d1 = []
    alpha_one_best_d1 = []
    alpha100_vs_alpha000 = {'win': 0, 'tie': 0, 'loss': 0}
    endpoint_max = {'alpha0': 0.0, 'alpha1': 0.0}

    for images, img_metas, targets, _, _, _, _, _ in data_loader:
        if len(img_metas) != 1 or len(targets) != 1:
            raise RuntimeError(
                'ASAN alpha oracle audit requires evaluation batch size 1'
            )
        image_id = img_metas[0]['img_info']['id']
        stable_sample_id = str(image_id)
        global_candidate_count += 1
        bucket = (
            int(hashlib.sha1(
                stable_sample_id.encode('utf-8')
            ).hexdigest()[:8], 16)
            % num_shards
        )
        if bucket != shard_id:
            continue
        if stable_sample_id in sample_ids:
            raise RuntimeError(
                'Duplicate source sample_id in shard: %s'
                % stable_sample_id
            )
        sample_ids.add(stable_sample_id)

        sample_seed = int(hashlib.sha1(
            ('%d:%s' % (seed, stable_sample_id)).encode('utf-8')
        ).hexdigest()[:8], 16)
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_seed)

        images = images.to(device)
        model(images, img_metas, targets, moe_mode=7)
        batch = getattr(
            teacher, '_asan_alpha_oracle_audit_batch', None
        )
        if batch is None:
            raise RuntimeError(
                'ASAN alpha oracle audit batch was not produced'
            )
        detections = batch['detections']
        d1_values = batch['d1']
        endpoint_errors = batch['endpoint_errors']
        if len(d1_values) != 1:
            raise RuntimeError('ASAN alpha oracle D1 batch mismatch')
        endpoint_max['alpha0'] = max(
            endpoint_max['alpha0'], float(endpoint_errors['alpha0'])
        )
        endpoint_max['alpha1'] = max(
            endpoint_max['alpha1'], float(endpoint_errors['alpha1'])
        )

        utilities = {}
        for alpha_tag, _ in alpha_grid:
            if alpha_tag not in detections or len(
                    detections[alpha_tag]) != 1:
                raise RuntimeError(
                    'ASAN alpha %s detection batch mismatch' % alpha_tag
                )
            utilities[alpha_tag] = _asan_source_step_utility(
                detections[alpha_tag][0], targets[0]
            )
            utility_sums[alpha_tag] += utilities[alpha_tag]

        d1 = float(d1_values[0])
        # Conservative tie-break: prefer the larger alpha, including Step6.
        best_tag, best_alpha = max(
            alpha_grid,
            key=lambda item: (utilities[item[0]], item[1]),
        )
        best_utility = utilities[best_tag]
        best_counts[best_tag] += 1
        best_d1[best_tag].append(d1)
        oracle_utility_sum += best_utility
        if best_alpha < 1.0:
            less_than_one_d1.append(d1)
        else:
            alpha_one_best_d1.append(d1)

        difference = utilities['100'] - utilities['000']
        if abs(difference) <= 1e-12:
            outcome = 'tie'
        elif difference > 0.0:
            outcome = 'win'
        else:
            outcome = 'loss'
        alpha100_vs_alpha000[outcome] += 1

        row = {
            'sample_id': stable_sample_id,
            'd1': d1,
            'best_alpha': best_alpha,
            'best_utility': best_utility,
            'delta_best_vs_alpha100': (
                best_utility - utilities['100']
            ),
        }
        for alpha_tag, _ in alpha_grid:
            row['utility_alpha_%s' % alpha_tag] = utilities[alpha_tag]
        rows.append(row)

    sample_count = len(rows)
    if sample_count == 0:
        raise RuntimeError(
            'ASAN alpha oracle shard %d/%d produced no samples'
            % (shard_id, num_shards)
        )
    if sample_count != len(sample_ids):
        raise RuntimeError('ASAN alpha oracle shard sample IDs are not unique')
    os.makedirs(output_dir, exist_ok=True)
    if num_shards == 1:
        csv_name = 'asan_alpha_oracle_audit.csv'
        summary_name = 'asan_alpha_oracle_summary.txt'
    else:
        suffix = 'shard%02d_of_%02d' % (shard_id, num_shards)
        csv_name = 'asan_alpha_oracle_audit_%s.csv' % suffix
        summary_name = 'asan_alpha_oracle_summary_%s.txt' % suffix
    csv_path = os.path.join(output_dir, csv_name)
    fieldnames = (
        ['sample_id', 'd1']
        + ['utility_alpha_%s' % tag for tag, _ in alpha_grid]
        + ['best_alpha', 'best_utility', 'delta_best_vs_alpha100']
    )
    with open(csv_path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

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
    _, overall_best_alpha = max(
        alpha_grid,
        key=lambda item: (mean_utilities[item[0]], item[1]),
    )

    def _mean(values):
        return (
            float(sum(values)) / float(len(values)) if values else 0.0
        )

    summary_lines = [
        'dataset=bdd_daytime_clear_train',
        'source_only=True',
        'degradation=%s' % os.environ.get(
            'SNORM_ASAN_DEGRADATION', 'mixed'
        ),
        'NUM_SHARDS=%d' % num_shards,
        'SHARD_ID=%d' % shard_id,
        'seed=%d' % seed,
        'global_candidate_count=%d' % global_candidate_count,
        'processed_sample_count=%d' % sample_count,
        'unique_sample_count=%d' % len(sample_ids),
        'N=%d' % sample_count,
        'utility=(class-consistent matched recall + mean matched IoU + '
        'mean matched confidence) / 3',
        'endpoint_alpha0_max_abs=%.12g' % endpoint_max['alpha0'],
        'endpoint_alpha1_max_abs=%.12g' % endpoint_max['alpha1'],
        'shard_summary_is_final=False',
    ]
    for alpha_tag, alpha in alpha_grid:
        summary_lines.append(
            'alpha=%.2f mean_utility=%.10f best_count=%d '
            'best_ratio=%.10f mean_d1=%.10f'
            % (
                alpha,
                mean_utilities[alpha_tag],
                best_counts[alpha_tag],
                float(best_counts[alpha_tag]) / float(sample_count),
                _mean(best_d1[alpha_tag]),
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
    summary_path = os.path.join(output_dir, summary_name)
    with open(summary_path, 'w') as stream:
        stream.write('\n'.join(summary_lines) + '\n')
    print(
        '[ASAN ALPHA ORACLE AUDIT] shard=%d/%d samples=%d '
        'global_candidates=%d csv=%s summary=%s'
        % (
            shard_id, num_shards, sample_count,
            global_candidate_count, csv_path, summary_path,
        )
    )
    return {
        'mean_utilities': mean_utilities,
        'oracle_mean': oracle_mean,
        'oracle_gain': oracle_gain,
        'overall_best_fixed_alpha': overall_best_alpha,
        'num_shards': num_shards,
        'shard_id': shard_id,
    }




def _a5_stage_recall_enabled():
    raw = os.environ.get(
        'SNORM_A5_STAGE_RECALL_DIAGNOSTIC', '0'
    ).strip()
    if raw not in ('0', '1'):
        raise ValueError(
            'SNORM_A5_STAGE_RECALL_DIAGNOSTIC must be 0 or 1'
        )
    return raw == '1'


def _a5_stage_max_iou(gt_box, candidate_boxes):
    if len(candidate_boxes) == 0:
        return 0.0
    return max(
        _compute_iou(gt_box, candidate_box)
        for candidate_box in candidate_boxes
    )


def _a5_stage_class_name(dataset, label):
    category = int(label)
    if hasattr(dataset, 'label2cat'):
        category = int(dataset.label2cat.get(category, category))
    if (hasattr(dataset, 'CLASSES')
            and 0 <= category < len(dataset.CLASSES)):
        return str(dataset.CLASSES[category])
    return str(category)


def _a5_stage_build_records(
        dataset, img_meta, targets, detection, proposal_payload):
    if not proposal_payload.get(
            'roi_input_is_rpn_post_nms', False):
        raise RuntimeError(
            'A5-D1 requires ROI input to be the captured RPN proposals'
        )
    proposals = proposal_payload.get('rpn_post_nms_proposals')
    if proposals is None or len(proposals) != 1:
        raise RuntimeError(
            'A5-D1 requires one captured proposal tensor per eval sample'
        )
    proposal_boxes = proposals[0].numpy().tolist()
    final_boxes = detection['boxes'].detach().cpu().numpy().tolist()
    final_labels = detection[
        'labels'].detach().cpu().numpy().tolist()
    gt_boxes = targets[0]['boxes']
    gt_labels = targets[0]['labels']
    if torch.is_tensor(gt_boxes):
        gt_boxes = gt_boxes.detach().cpu().numpy().tolist()
    else:
        gt_boxes = np.asarray(gt_boxes).tolist()
    if torch.is_tensor(gt_labels):
        gt_labels = gt_labels.detach().cpu().numpy().tolist()
    else:
        gt_labels = np.asarray(gt_labels).tolist()

    img_width, img_height = img_meta['img_shape']
    image_area = float(img_width) * float(img_height)
    if image_area <= 0.0:
        raise RuntimeError('A5-D1 received invalid effective image size')
    threshold = float(os.environ.get(
        'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
    ))
    image_id = img_meta['img_info']['id']
    records = []
    for gt_index, (gt_box, gt_label) in enumerate(
            zip(gt_boxes, gt_labels)):
        gt_area = max(
            0.0, float(gt_box[2]) - float(gt_box[0])
        ) * max(0.0, float(gt_box[3]) - float(gt_box[1]))
        relative_area = gt_area / image_area
        rpn_max = {}
        for top_k in (100, 300, 1000):
            effective_k = min(top_k, len(proposal_boxes))
            rpn_max[str(top_k)] = _a5_stage_max_iou(
                gt_box, proposal_boxes[:effective_k]
            )
        roi_max = _a5_stage_max_iou(gt_box, proposal_boxes)
        rpn_full_max = roi_max
        final_loc_max = _a5_stage_max_iou(gt_box, final_boxes)
        class_boxes = [
            box for box, label in zip(final_boxes, final_labels)
            if int(label) == int(gt_label)
        ]
        final_class_max = _a5_stage_max_iou(gt_box, class_boxes)
        rpn_recalled = rpn_full_max >= 0.5
        roi_recalled = roi_max >= 0.5
        final_loc_recalled = final_loc_max >= 0.5
        final_class_recalled = final_class_max >= 0.5
        if not rpn_recalled:
            stage_status = 'rpn_miss'
        elif not roi_recalled:
            stage_status = 'rpn_to_roi_drop'
        elif not final_loc_recalled:
            stage_status = 'roi_to_final_localization_drop'
        elif not final_class_recalled:
            stage_status = 'localization_to_class_drop'
        else:
            stage_status = 'final_recalled'
        records.append({
            'record_key': '%s:%d' % (str(image_id), gt_index),
            'image_id': image_id,
            'gt_index': gt_index,
            'class_id': int(gt_label),
            'class': _a5_stage_class_name(dataset, gt_label),
            'relative_area': relative_area,
            'is_small': relative_area <= threshold,
            'rpn_max_iou': rpn_max,
            'rpn_full_max_iou': rpn_full_max,
            'rpn_recalled': rpn_recalled,
            'roi_max_iou': roi_max,
            'roi_recalled': roi_recalled,
            'final_loc_max_iou': final_loc_max,
            'final_loc_recalled': final_loc_recalled,
            'final_class_max_iou': final_class_max,
            'final_class_recalled': final_class_recalled,
            'stage_status': stage_status,
        })
    return records


def _a5_stage_count_ratio(count, total):
    return {
        'count': int(count),
        'total': int(total),
        'ratio': (
            float(count) / float(total) if total > 0 else 0.0
        ),
    }


def _a5_stage_iou_summary(values):
    return {
        'mean_max_iou': (
            float(np.mean(values)) if values else 0.0
        ),
        'median_max_iou': (
            float(np.median(values)) if values else 0.0
        ),
    }


def _a5_stage_subset_summary(records):
    total = len(records)
    summary = {'gt_count': total, 'rpn': {}}
    for top_k in ('100', '300', '1000'):
        values = [
            float(record['rpn_max_iou'][top_k])
            for record in records
        ]
        item = _a5_stage_iou_summary(values)
        item['iou50'] = _a5_stage_count_ratio(
            sum(value >= 0.5 for value in values), total
        )
        item['iou75'] = _a5_stage_count_ratio(
            sum(value >= 0.75 for value in values), total
        )
        summary['rpn'][top_k] = item

    for name, key in (
            ('roi', 'roi_max_iou'),
            ('final_localization', 'final_loc_max_iou'),
            ('final_class_aware', 'final_class_max_iou')):
        values = [float(record[key]) for record in records]
        item = _a5_stage_iou_summary(values)
        item['iou50'] = _a5_stage_count_ratio(
            sum(value >= 0.5 for value in values), total
        )
        item['iou75'] = _a5_stage_count_ratio(
            sum(value >= 0.75 for value in values), total
        )
        summary[name] = item

    stage_names = (
        'rpn_miss',
        'rpn_to_roi_drop',
        'roi_to_final_localization_drop',
        'localization_to_class_drop',
        'final_recalled',
    )
    summary['stage_drop'] = dict(
        (name, _a5_stage_count_ratio(
            sum(record['stage_status'] == name for record in records),
            total,
        ))
        for name in stage_names
    )
    if sum(
            summary['stage_drop'][name]['count']
            for name in stage_names) != total:
        raise RuntimeError(
            'A5-D1 stage decomposition does not partition GT'
        )
    return summary


def _write_a5_stage_recall_diagnostic(
        dataset, local_records, output_dir):
    gathered = all_gather(local_records)
    if not is_main_process():
        return
    merged = {}
    for rank_records in gathered:
        for record in rank_records:
            key = record['record_key']
            if key in merged:
                previous = merged[key]
                identity_matches = (
                    previous['class_id'] == record['class_id']
                    and previous['is_small'] == record['is_small']
                    and previous['stage_status'] == record['stage_status']
                )
                numeric_fields = (
                    'relative_area', 'rpn_full_max_iou',
                    'roi_max_iou', 'final_loc_max_iou',
                    'final_class_max_iou',
                )
                numeric_matches = all(
                    abs(float(previous[name])
                        - float(record[name])) <= 1e-6
                    for name in numeric_fields
                )
                topk_matches = all(
                    abs(float(previous['rpn_max_iou'][top_k])
                        - float(record['rpn_max_iou'][top_k]))
                    <= 1e-6
                    for top_k in ('100', '300', '1000')
                )
                if not (
                        identity_matches
                        and numeric_matches
                        and topk_matches):
                    raise RuntimeError(
                        'A5-D1 duplicate GT record differs across ranks: %s'
                        % key
                    )
                continue
            merged[key] = record
    records = [
        merged[key] for key in sorted(merged.keys())
    ]
    all_records = records
    small_records = [
        record for record in records if record['is_small']
    ]
    non_small_records = [
        record for record in records if not record['is_small']
    ]
    requested_classes = (
        'bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck'
    )
    per_class = {}
    for class_name in requested_classes:
        class_records = [
            record for record in small_records
            if record['class'].lower() == class_name
        ]
        class_summary = _a5_stage_subset_summary(class_records)
        per_class[class_name] = {
            'gt_count': class_summary['gt_count'],
            'rpn_300_iou50': class_summary[
                'rpn']['300']['iou50'],
            'final_localization_iou50': class_summary[
                'final_localization']['iou50'],
            'final_class_aware_iou50': class_summary[
                'final_class_aware']['iou50'],
        }

    summary = {
        'checkpoint': os.environ.get(
            '_SNORM_A5_STAGE_RECALL_CHECKPOINT', ''
        ),
        'dataset': str(dataset.dataset_name),
        'small_area_threshold': float(os.environ.get(
            'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
        )),
        'roi_input_is_rpn_post_nms': True,
        'stage_decomposition_reference': (
            'full post-NMS RPN/ROI input IoU>=0.50'
        ),
        'all': _a5_stage_subset_summary(all_records),
        'small': _a5_stage_subset_summary(small_records),
        'non_small': _a5_stage_subset_summary(non_small_records),
        'per_class': per_class,
        'records': records,
    }
    diagnostic_dir = os.environ.get(
        'SNORM_A5_STAGE_RECALL_DIAGNOSTIC_DIR', ''
    ).strip() or output_dir
    os.makedirs(diagnostic_dir, exist_ok=True)
    path = os.path.join(
        diagnostic_dir, 'a5_stage_recall_diagnostic.json'
    )
    with open(path, 'w') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    small = summary['small']
    print('[A5-D1][small]')
    print('GT                         = %d' % small['gt_count'])
    for top_k in ('100', '300', '1000'):
        item = small['rpn'][top_k]['iou50']
        print(
            'RPN@%s IoU50                 = %d / %d = %.2f%%'
            % (top_k, item['count'], item['total'],
               100.0 * item['ratio'])
        )
    for label, key in (
            ('ROI candidate IoU50', 'roi'),
            ('Final localization IoU50', 'final_localization'),
            ('Final class-aware IoU50', 'final_class_aware')):
        item = small[key]['iou50']
        print(
            '%-28s = %d / %d = %.2f%%'
            % (label, item['count'], item['total'],
               100.0 * item['ratio'])
        )
    for label, key in (
            ('RPN miss count', 'rpn_miss'),
            ('RPN -> ROI additional drop', 'rpn_to_roi_drop'),
            ('ROI -> final localization drop',
             'roi_to_final_localization_drop'),
            ('localization -> class-aware drop',
             'localization_to_class_drop'),
            ('final recalled', 'final_recalled')):
        print(
            '%-36s = %d'
            % (label, small['stage_drop'][key]['count'])
        )
    print('[A5-D1] JSON=%s' % path)


def _u2_d1_distribution(values):
    if not values:
        return {
            'count': 0, 'mean': 0.0, 'median': 0.0,
            'p25': 0.0, 'p50': 0.0, 'p75': 0.0,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        'count': int(array.size),
        'mean': float(array.mean()),
        'median': float(np.median(array)),
        'p25': float(np.percentile(array, 25)),
        'p50': float(np.percentile(array, 50)),
        'p75': float(np.percentile(array, 75)),
    }


def _u2_d1_group_summary(group):
    total = len(group['best_iou'][1000])
    result = {
        'gt_count': int(total),
        'rpn_recall': {},
        'best_proposal_iou': _u2_d1_distribution(
            group['best_iou'][1000]
        ),
        'best_proposal_iou_bins': {},
        'features': {},
    }
    for topk in (100, 300, 1000):
        values = group['best_iou'][topk]
        result['rpn_recall'][str(topk)] = {
            'iou50': (
                float(sum(value >= 0.50 for value in values))
                / len(values) if values else 0.0
            ),
            'iou75': (
                float(sum(value >= 0.75 for value in values))
                / len(values) if values else 0.0
            ),
        }
    values = group['best_iou'][1000]
    result['best_proposal_iou_bins'] = {
        'lt_0.30': (
            float(sum(value < 0.30 for value in values)) / total
            if total else 0.0
        ),
        '0.30_to_0.50': (
            float(sum(0.30 <= value < 0.50 for value in values)) / total
            if total else 0.0
        ),
        '0.50_to_0.75': (
            float(sum(0.50 <= value < 0.75 for value in values)) / total
            if total else 0.0
        ),
        'ge_0.75': (
            float(sum(value >= 0.75 for value in values)) / total
            if total else 0.0
        ),
    }
    for layer in (1, 2, 3):
        layer_values = group['features'][layer]
        result['features']['layer%d' % layer] = {
            'cosine': _u2_d1_distribution(layer_values['cosine']),
            'normalized_l1': _u2_d1_distribution(
                layer_values['normalized_l1']
            ),
            'norm_ratio': _u2_d1_distribution(
                layer_values['norm_ratio']
            ),
            'cell_count': _u2_d1_distribution(
                layer_values['cells']
            ),
        }
    return result



def run_u2_d2_source_stress_diagnostic(
        model, data_loader, device, output_dir, max_images=0):
    dataset = data_loader.dataset
    if dataset.dataset_name != 'bdd_daytime_clear_train':
        raise RuntimeError(
            'U2-D2 requires bdd_daytime_clear_train, got %s'
            % dataset.dataset_name
        )
    if get_world_size() != 1:
        raise RuntimeError('U2-D2 requires single-process evaluation')
    if max_images < 0:
        raise ValueError('SNORM_U2_D2_MAX_IMAGES must be >= 0')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model_inner = model.module if hasattr(model, 'module') else model
    teacher = model_inner.teacher
    conditions = controlled_source_stress_conditions()
    if len(conditions) != 13:
        raise RuntimeError('U2-D2 requires exactly 13 conditions')

    def _new_group():
        return {
            'best_iou': {100: [], 300: [], 1000: []},
            'features': {
                layer: {
                    'cosine': [], 'normalized_l1': [],
                    'norm_ratio': [], 'cells': [],
                }
                for layer in (1, 2, 3)
            },
        }

    aggregates = dict(
        (name, {'small': _new_group(), 'non_small': _new_group()})
        for name, _, _ in conditions
    )
    proposal_counts = dict((name, []) for name, _, _ in conditions)
    image_count = 0
    total_gt = 0
    small_gt = 0
    small_threshold = 0.01

    with torch.no_grad():
        for batch in data_loader:
            if max_images and image_count >= max_images:
                break
            images, img_metas, targets, _, _, _, _, _ = batch
            if len(targets) != 1 or images.shape[0] != 1:
                raise RuntimeError('U2-D2 requires batch size 1')
            images = images.to(device)
            img_width = float(img_metas[0]['img_shape'][0])
            img_height = float(img_metas[0]['img_shape'][1])
            image_area = max(img_width * img_height, 1.0)
            gt_boxes = targets[0]['boxes']
            if torch.is_tensor(gt_boxes):
                gt_boxes = gt_boxes.detach().cpu().tolist()
            groups = []
            for box in gt_boxes:
                box_area = max(
                    0.0, float(box[2]) - float(box[0])
                ) * max(0.0, float(box[3]) - float(box[1]))
                group_name = (
                    'small'
                    if box_area / image_area <= small_threshold
                    else 'non_small'
                )
                groups.append(group_name)
                total_gt += 1
                if group_name == 'small':
                    small_gt += 1

            valid_mask = torch.zeros_like(images[:, :1])
            valid_mask[:, :, :int(img_height), :int(img_width)] = 1.0
            for condition_name, _, _ in conditions:
                stressed = apply_controlled_source_stress(
                    images, condition_name
                )
                stressed = (
                    stressed * valid_mask
                    + images * (1.0 - valid_mask)
                )
                features_prev = teacher.prev_norm(stressed)
                p6, feat_dict = teacher.dist_prog(
                    features_prev.detach(), targets, stride=8,
                    domain='source', moe_mode=7,
                )
                features = teacher.back_norm_w_snorm(p6)
                proposals, _, _, _ = teacher.rpn_norm(
                    stressed, features, img_metas, targets
                )
                proposal_boxes = proposals[0].detach().cpu().tolist()
                proposal_counts[condition_name].append(
                    len(proposal_boxes)
                )
                for gt_index, gt_box in enumerate(gt_boxes):
                    group = aggregates[condition_name][groups[gt_index]]
                    for topk in (100, 300, 1000):
                        group['best_iou'][topk].append(
                            _a5_stage_max_iou(
                                gt_box, proposal_boxes[:topk]
                            )
                        )
                del stressed, features_prev, p6, feat_dict
                del features, proposals, proposal_boxes
            del valid_mask, images
            image_count += 1

    summaries = {}
    for condition_name, operation, strength in conditions:
        summaries[condition_name] = {
            'operation': operation,
            'strength': float(strength),
            'small': _u2_d1_group_summary(
                aggregates[condition_name]['small']
            ),
            'non_small': _u2_d1_group_summary(
                aggregates[condition_name]['non_small']
            ),
            'available_post_nms_proposals': {
                'min': int(min(proposal_counts[condition_name]))
                if proposal_counts[condition_name] else 0,
                'max': int(max(proposal_counts[condition_name]))
                if proposal_counts[condition_name] else 0,
                'mean': (
                    float(np.mean(proposal_counts[condition_name]))
                    if proposal_counts[condition_name] else 0.0
                ),
                'note': (
                    'RPN@1000 uses all available post-NMS proposals; '
                    'the configured maximum is 300.'
                ),
            },
        }

    clear = summaries['CLEAR']
    for condition_name, _, _ in conditions:
        condition = summaries[condition_name]
        condition['delta_from_clear'] = {}
        for group_name in ('small', 'non_small'):
            current = condition[group_name]
            reference = clear[group_name]
            condition['delta_from_clear'][group_name] = {
                'rpn300_iou50': (
                    current['rpn_recall']['300']['iou50']
                    - reference['rpn_recall']['300']['iou50']
                ),
                'rpn300_iou75': (
                    current['rpn_recall']['300']['iou75']
                    - reference['rpn_recall']['300']['iou75']
                ),
                'best_iou_mean': (
                    current['best_proposal_iou']['mean']
                    - reference['best_proposal_iou']['mean']
                ),
            }
        small_delta = condition['delta_from_clear']['small']
        non_small_delta = condition[
            'delta_from_clear']['non_small']
        small_drop50 = -small_delta['rpn300_iou50']
        non_small_drop50 = -non_small_delta['rpn300_iou50']
        small_drop75 = -small_delta['rpn300_iou75']
        non_small_drop75 = -non_small_delta['rpn300_iou75']
        condition['selectivity'] = {
            'small_drop50': float(small_drop50),
            'non_small_drop50': float(non_small_drop50),
            'selective_drop50': float(
                small_drop50 - max(non_small_drop50, 0.0)
            ),
            'small_drop75': float(small_drop75),
            'non_small_drop75': float(non_small_drop75),
            'selective_drop75': float(
                small_drop75 - max(non_small_drop75, 0.0)
            ),
        }

    reference = {
        'num_images': 1000,
        'num_gt': 13570,
        'num_small_gt': 11311,
        'num_non_small_gt': 2259,
        'small': {
            'rpn300_iou50': 0.791354,
            'rpn300_iou75': 0.486606,
            'best_iou_mean': 0.671634,
        },
        'non_small': {
            'rpn300_iou50': 1.000000,
            'rpn300_iou75': 0.986720,
            'best_iou_mean': 0.904798,
        },
    }
    clear_check = {
        'reference': reference,
        'status': 'NOT_APPLICABLE_REQUIRES_1000_IMAGES',
        'tolerance': 1e-5,
        'deltas': {},
    }
    if image_count == 1000:
        clear_check['deltas'] = {
            'small_rpn300_iou50': (
                clear['small']['rpn_recall']['300']['iou50']
                - reference['small']['rpn300_iou50']
            ),
            'small_rpn300_iou75': (
                clear['small']['rpn_recall']['300']['iou75']
                - reference['small']['rpn300_iou75']
            ),
            'small_best_iou': (
                clear['small']['best_proposal_iou']['mean']
                - reference['small']['best_iou_mean']
            ),
            'non_small_rpn300_iou50': (
                clear['non_small']['rpn_recall']['300']['iou50']
                - reference['non_small']['rpn300_iou50']
            ),
            'non_small_rpn300_iou75': (
                clear['non_small']['rpn_recall']['300']['iou75']
                - reference['non_small']['rpn300_iou75']
            ),
            'non_small_best_iou': (
                clear['non_small']['best_proposal_iou']['mean']
                - reference['non_small']['best_iou_mean']
            ),
        }
        counts_match = (
            total_gt == reference['num_gt']
            and small_gt == reference['num_small_gt']
            and total_gt - small_gt == reference['num_non_small_gt']
        )
        metrics_match = all(
            abs(value) <= clear_check['tolerance']
            for value in clear_check['deltas'].values()
        )
        clear_check['status'] = (
            'PASS' if counts_match and metrics_match else 'FAIL'
        )
        clear_check['counts_match'] = bool(counts_match)

    ranked = sorted(
        (
            (name, summaries[name]['selectivity']['selective_drop50'])
            for name, _, _ in conditions if name != 'CLEAR'
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_candidates = [
        {'condition': name, 'selective_drop50': float(score)}
        for name, score in ranked
    ]
    if clear_check['status'] == 'FAIL':
        top_candidates = []

    rpn_cfg = teacher.rpn_norm.cfg.MODEL.RPN
    severity_order = {
        'BLUR': ['BLUR_0.40', 'BLUR_0.70', 'BLUR_1.00'],
        'DETAIL_SUPPRESS': [
            'DETAIL_0.90', 'DETAIL_0.78', 'DETAIL_0.65'
        ],
        'ATTENUATION': [
            'ATTEN_0.07', 'ATTEN_0.14', 'ATTEN_0.22'
        ],
        'CONTRAST_REDUCTION': [
            'CONTRAST_0.90', 'CONTRAST_0.81',
            'CONTRAST_0.72'
        ],
    }
    report = {
        'experiment': 'U2-D2 Source-only Controlled Adverse Stress',
        'git_sha': os.environ.get('_SNORM_U2_D2_COMMIT', 'unavailable'),
        'dataset': dataset.dataset_name,
        'checkpoint': os.environ.get('_SNORM_U2_D2_CHECKPOINT', ''),
        'num_images': int(image_count),
        'num_gt': int(total_gt),
        'num_small_gt': int(small_gt),
        'num_non_small_gt': int(total_gt - small_gt),
        'small_area_threshold': float(small_threshold),
        'input_normalizer': 'identity',
        'asan_state': 'ABSENT_NOT_LOADED',
        'ahdr': {
            'steps': 6, 'res_w': 0.6,
            'step6_src': 5, 'ema': 0.85,
            'structure_guidance': 'C2_DISABLED',
        },
        'detector_frozen': True,
        'rpn_config': {
            'anchor_sizes': list(rpn_cfg.ANCHOR_SIZES),
            'anchor_stride': int(rpn_cfg.ANCHOR_STRIDE),
            'aspect_ratios': list(rpn_cfg.ASPECT_RATIOS),
            'pre_nms_top_n_test': int(
                rpn_cfg.PRE_NMS_TOP_N_TEST
            ),
            'post_nms_top_n_test': int(
                rpn_cfg.POST_NMS_TOP_N_TEST
            ),
            'nms_threshold': float(rpn_cfg.NMS_THRESH),
        },
        'object_protection': 'OFF_NO_GT_READ_BY_STRESS',
        'source_adaptive': 'OFF',
        'condition_definitions': [
            {
                'name': name, 'operation': operation,
                'strength': float(strength),
            }
            for name, operation, strength in conditions
        ],
        'severity_order': severity_order,
        'condition_metrics': summaries,
        'clear_consistency_check': clear_check,
        'top_source_side_selective_stress_candidates': (
            top_candidates
        ),
        'interpretation': (
            'Source-only diagnostic ranking; no target statistics '
            'or target-domain selection.'
        ),
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(
        output_dir, 'u2_d2_source_stress.json'
    )
    text_path = os.path.join(
        output_dir, 'u2_d2_source_stress.txt'
    )
    with open(json_path, 'w') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    lines = [
        'U2-D2 Source-only Controlled Adverse Stress Diagnostic',
        'git_sha=%s' % report['git_sha'],
        'dataset=%s' % dataset.dataset_name,
        'checkpoint=%s' % report['checkpoint'],
        'images=%d gt=%d small=%d non_small=%d'
        % (image_count, total_gt, small_gt, total_gt - small_gt),
        'input_normalizer=identity ASAN=ABSENT_NOT_LOADED',
        'AHDR steps=6 res_w=0.6 step6_src=5 ema=0.85',
        'object_protection=OFF source_adaptive=OFF',
        'clear_consistency_check=%s'
        % clear_check['status'],
        '',
    ]
    for group_name in ('small', 'non_small'):
        lines.append('[%s]' % group_name)
        lines.append(
            'Condition RPN300@50 RPN300@75 BestIoU '
            'Delta50 Delta75 DeltaIoU'
        )
        for condition_name, _, _ in conditions:
            summary = summaries[condition_name]
            group = summary[group_name]
            delta = summary['delta_from_clear'][group_name]
            lines.append(
                '%s %.6f %.6f %.6f %+.6f %+.6f %+.6f'
                % (
                    condition_name,
                    group['rpn_recall']['300']['iou50'],
                    group['rpn_recall']['300']['iou75'],
                    group['best_proposal_iou']['mean'],
                    delta['rpn300_iou50'],
                    delta['rpn300_iou75'],
                    delta['best_iou_mean'],
                )
            )
        lines.append('')
    lines.append('[selectivity]')
    lines.append(
        'Condition SmallDrop50 NonSmallDrop50 SelectiveDrop50 '
        'SmallDrop75 NonSmallDrop75 SelectiveDrop75'
    )
    for condition_name, _, _ in conditions:
        if condition_name == 'CLEAR':
            continue
        values = summaries[condition_name]['selectivity']
        lines.append(
            '%s %.6f %.6f %.6f %.6f %.6f %.6f'
            % (
                condition_name,
                values['small_drop50'],
                values['non_small_drop50'],
                values['selective_drop50'],
                values['small_drop75'],
                values['non_small_drop75'],
                values['selective_drop75'],
            )
        )
    lines.extend([
        '',
        '[severity_order]',
        json.dumps(severity_order, sort_keys=True),
        '',
        '[Top source-side selective stress candidates]',
    ])
    if top_candidates:
        for item in top_candidates:
            lines.append(
                '%s %.6f'
                % (
                    item['condition'],
                    item['selective_drop50'],
                )
            )
    else:
        lines.append(
            'UNAVAILABLE: CLEAR consistency check failed'
        )
    with open(text_path, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('[U2-D2] JSON=%s' % json_path)
    print('[U2-D2] TXT=%s' % text_path)
    return report


def run_u2_d1_source_representation_diagnostic(
        model, data_loader, device, output_dir, max_images=0):
    dataset = data_loader.dataset
    if dataset.dataset_name != 'bdd_daytime_clear_train':
        raise RuntimeError(
            'U2-D1 requires bdd_daytime_clear_train, got %s'
            % dataset.dataset_name
        )
    if get_world_size() != 1:
        raise RuntimeError('U2-D1 requires single-process evaluation')
    if max_images < 0:
        raise ValueError('SNORM_U2_D1_MAX_IMAGES must be >= 0')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model_inner = model.module if hasattr(model, 'module') else model
    teacher = model_inner.teacher
    threshold = float(os.environ.get(
        'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
    ))
    if abs(threshold - 0.01) > 1e-12:
        raise RuntimeError(
            'U2-D1 requires A5-D1 small-area threshold 0.01'
        )

    def _new_group():
        return {
            'best_iou': {100: [], 300: [], 1000: []},
            'features': {
                layer: {
                    'cosine': [], 'normalized_l1': [],
                    'norm_ratio': [], 'cells': [],
                }
                for layer in (1, 2, 3)
            },
        }

    aggregates = {
        rep: {'small': _new_group(), 'non_small': _new_group()}
        for rep in range(0, 7)
    }
    image_count = 0
    total_gt = 0
    small_gt = 0
    objectness = None
    with torch.no_grad():
        for batch in data_loader:
            if max_images and image_count >= max_images:
                break
            images, img_metas, targets, _, _, _, _, _ = batch
            if len(targets) != 1:
                raise RuntimeError('U2-D1 requires batch size 1')
            images = images.to(device)
            model(images, img_metas, targets, moe_mode=7)
            payload = getattr(
                teacher, '_u2_d1_source_representation_batch', None
            )
            if payload is None:
                raise RuntimeError(
                    'U2-D1 model payload was not produced'
                )
            delattr(teacher, '_u2_d1_source_representation_batch')
            objectness = payload['objectness']
            proposals = payload['proposals']
            feature_records = payload['feature_records']
            gt_boxes = targets[0]['boxes']
            if torch.is_tensor(gt_boxes):
                gt_boxes = gt_boxes.detach().cpu().tolist()
            img_width = float(img_metas[0]['img_shape'][0])
            img_height = float(img_metas[0]['img_shape'][1])
            image_area = max(img_width * img_height, 1.0)
            groups = []
            for box in gt_boxes:
                box_area = max(
                    0.0, float(box[2]) - float(box[0])
                ) * max(0.0, float(box[3]) - float(box[1]))
                group_name = (
                    'small' if box_area / image_area <= threshold
                    else 'non_small'
                )
                groups.append(group_name)
                total_gt += 1
                if group_name == 'small':
                    small_gt += 1
            for rep in range(0, 7):
                proposal_boxes = proposals[rep][0].numpy().tolist()
                for gt_index, gt_box in enumerate(gt_boxes):
                    group = aggregates[rep][groups[gt_index]]
                    for topk in (100, 300, 1000):
                        group['best_iou'][topk].append(
                            _a5_stage_max_iou(
                                gt_box, proposal_boxes[:topk]
                            )
                        )
                for record in feature_records[rep]:
                    group = aggregates[rep][
                        groups[record['gt_index']]
                    ]
                    layer_values = group['features'][record['layer']]
                    for name in (
                            'cosine', 'normalized_l1',
                            'norm_ratio', 'cells'):
                        layer_values[name].append(record[name])
            image_count += 1
            del payload, proposals, feature_records, images

    representations = {}
    for rep in range(0, 7):
        representations['P%d' % rep] = {
            group_name: _u2_d1_group_summary(
                aggregates[rep][group_name]
            )
            for group_name in ('small', 'non_small')
        }
    p0 = representations['P0']['small']
    p6 = representations['P6']['small']
    delta_rpn300_iou50 = (
        p6['rpn_recall']['300']['iou50']
        - p0['rpn_recall']['300']['iou50']
    )
    delta_best_iou = (
        p6['best_proposal_iou']['mean']
        - p0['best_proposal_iou']['mean']
    )
    if delta_rpn300_iou50 <= -0.05:
        evidence = (
            'AHDR-associated small-object proposal degradation is '
            'substantial on source data.'
        )
    elif abs(delta_rpn300_iou50) <= 0.01:
        evidence = (
            'P0 and P6 small-object proposal recall are close; the '
            'evidence favors an intrinsic detector limitation.'
        )
    else:
        evidence = (
            'The source trajectory is mixed or modest; inspect '
            'intermediate P1-P5 before attributing the gap.'
        )
    report = {
        'schema_version': 'u2_d1_source_representation_v1',
        'dataset': dataset.dataset_name,
        'source_only': True,
        'checkpoint': os.environ.get(
            '_SNORM_U2_D1_CHECKPOINT', ''
        ),
        'commit': os.environ.get('_SNORM_U2_D1_COMMIT', 'unavailable'),
        'max_images': int(max_images),
        'small_area_threshold': float(threshold),
        'num_images': int(image_count),
        'num_gt': int(total_gt),
        'num_small_gt': int(small_gt),
        'num_non_small_gt': int(total_gt - small_gt),
        'processed_images': int(image_count),
        'total_gt': int(total_gt),
        'small_gt': int(small_gt),
        'non_small_gt': int(total_gt - small_gt),
        'small_definition': (
            'box_area / (img_shape_width * img_shape_height) <= 0.01'
        ),
        'representations': representations,
        'objectness': objectness,
        'p6_minus_p0': {
            'small_rpn300_iou50': float(delta_rpn300_iou50),
            'small_best_proposal_iou_mean': float(delta_best_iou),
        },
        'evidence_summary': evidence,
    }
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(
        output_dir, 'u2_d1_source_representation.json'
    )
    text_path = os.path.join(
        output_dir, 'u2_d1_source_representation.txt'
    )
    with open(json_path, 'w') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    lines = [
        'U2-D1 Source-side AHDR Stepwise Small-object '
        'Representation Diagnostic',
        'dataset=%s images=%d gt=%d small=%d non_small=%d'
        % (
            dataset.dataset_name, image_count, total_gt,
            small_gt, total_gt - small_gt,
        ),
        'objectness=%s' % objectness['status'],
        '',
    ]
    for group_name in ('small', 'non_small'):
        lines.append('[%s]' % group_name)
        lines.append(
            'Rep RPN300@50 RPN300@75 BestIoU '
            'L1Cos L2Cos L3Cos'
        )
        for rep in range(0, 7):
            summary = representations['P%d' % rep][group_name]
            lines.append(
                'P%d %.6f %.6f %.6f %.6f %.6f %.6f'
                % (
                    rep,
                    summary['rpn_recall']['300']['iou50'],
                    summary['rpn_recall']['300']['iou75'],
                    summary['best_proposal_iou']['mean'],
                    summary['features']['layer1']['cosine']['mean'],
                    summary['features']['layer2']['cosine']['mean'],
                    summary['features']['layer3']['cosine']['mean'],
                )
            )
        lines.append('')
    lines.extend([
        '[P6-P0 small]',
        'RPN300@50=%+.6f' % delta_rpn300_iou50,
        'BestIoUMean=%+.6f' % delta_best_iou,
        'Evidence=%s' % evidence,
    ])
    with open(text_path, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('[U2-D1] JSON=%s' % json_path)
    print('[U2-D1] TXT=%s' % text_path)
    return report


def evaluation(model, data_loaders, device, types=('coco',), output_dir='./evaluations/', iteration=None, viz=False):
    if not isinstance(data_loaders, (list, tuple)):
        data_loaders = (data_loaders,)
    _structured_error_audit = error_audit.enabled()
    if is_main_process():
        for root, dirs, files in os.walk(output_dir):
            for d in dirs:
                if (d == 'error_analysis'
                        or (_structured_error_audit
                            and d == 'error_analysis_structured')):
                    import shutil
                    shutil.rmtree(
                        os.path.join(root, d), ignore_errors=True
                    )
    if get_world_size() > 1:
        dist.barrier()
    results = dict()
    _structured_summaries = {}
    for data_loader in data_loaders:
        dataset = data_loader.dataset
        _output_dir = os.path.join(
            output_dir, 'evaluations', dataset.dataset_name
        )
        if is_main_process():
            os.makedirs(_output_dir, exist_ok=True)
        if get_world_size() > 1:
            dist.barrier()
        result = do_evaluation(model, data_loader, device, types=types, output_dir=_output_dir, iteration=iteration, viz=viz)
        results[dataset.dataset_name] = result
        if _structured_error_audit and is_main_process():
            _summary_path = os.path.join(
                _output_dir, 'error_analysis_structured', 'summary.json'
            )
            with open(_summary_path, 'r') as _summary_stream:
                _summary = json.load(_summary_stream)
            _dataset_key = str(dataset.dataset_name).lower()
            if 'fog' in _dataset_key:
                _structured_summaries['fog'] = _summary
            if 'night' in _dataset_key:
                _structured_summaries['night'] = _summary
    if _structured_error_audit and is_main_process():
        error_audit.write_fog_night_comparison(
            output_dir, _structured_summaries
        )
    return results


COLORMAP = colormap.colormap(rgb=True, maximum=1)


def save_visualization(dataset, img_meta, result, output_dir, threshold=0.8, fmt='.pdf'):
    save_dir = os.path.join(output_dir, 'visualizations')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    file_name = img_meta['img_info']['file_name']
    img = Image.open(os.path.join(dataset.images_dir, file_name))
    w, h = img.size
    scale = 1.0
    # w, h = int(w * scale), int(h * scale)
    # img = img.resize((w, h))

    vis = Visualizer(img, metadata=None)

    boxes = np.array(result['boxes']) * scale
    labels = np.array(result['labels'])
    scores = np.array(result['scores'])
    #masks = result['masks']
    indices = scores > threshold
    boxes = boxes[indices]
    scores = scores[indices]
    labels = labels[indices]
    #masks = [m for m, b in zip(masks, indices) if b]

    # colors = COLORMAP[(labels + 2) % len(COLORMAP)]

    colors = [np.array([1.0, 0, 0])] * len(labels)

    labels = ['{}:{:.0f}%'.format(dataset.CLASSES[label], score * 100) for label, score in zip(labels, scores)]
    out = vis.overlay_instances(
        boxes=boxes,
        labels=labels,
        masks=None,
        assigned_colors=colors,
        alpha=0.8,
    )
    out.save(os.path.join(save_dir, os.path.basename(file_name).replace('.', '_') + fmt))


@torch.no_grad()
def do_evaluation(model, data_loader, device, types, output_dir, iteration=None, viz=False):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    dataset = data_loader.dataset
    header = 'Testing {}:'.format(dataset.dataset_name)
    results_dict = {}
    has_mask = False
    error_counts = {'saved': 0}
    MAX_ERROR_IMAGES = 5
    _structured_error_audit = error_audit.enabled()
    
    _debug_det = os.environ.get('SNORM_DEBUG_DET', '0') == '1'
    _debug_det_dir = os.environ.get('SNORM_DEBUG_DET_DIR', './debug_dets')
    _debug_dets = {}
    _debug_gts = {}
    _a5_stage_recall = _a5_stage_recall_enabled()
    _a5_stage_records = []
    _a5_stage_image_count = 0
    _a5_stage_max_images = int(os.environ.get(
        'SNORM_A5_STAGE_RECALL_MAX_IMAGES', '0'
    ))
    if _a5_stage_max_images < 0:
        raise ValueError(
            'SNORM_A5_STAGE_RECALL_MAX_IMAGES must be >= 0'
        )
    if (_a5_stage_recall
            and str(dataset.dataset_name) != 'bdd_daytime_fog_test'):
        raise RuntimeError(
            'A5-D1 is restricted to bdd_daytime_fog_test'
        )
    
    for images, img_metas, targets, _, _, _, _, _ in metric_logger.log_every(data_loader, 10, header):
        assert len(targets) == 1
        images = images.to(device)
        model_time = time.time()
        
        det = model(images, img_metas, targets, moe_mode=7)[0]
        if _a5_stage_recall:
            _model_inner = (
                model.module if hasattr(model, 'module') else model
            )
            _stage_payload = getattr(
                _model_inner.teacher,
                '_a5_stage_recall_batch',
                None,
            )
            if _stage_payload is None:
                raise RuntimeError(
                    'A5-D1 proposal payload was not produced'
                )
            delattr(
                _model_inner.teacher,
                '_a5_stage_recall_batch',
            )
            _a5_stage_records.extend(
                _a5_stage_build_records(
                    dataset, img_metas[0], targets, det,
                    _stage_payload,
                )
            )
            _a5_stage_image_count += 1
            
        boxes, scores, labels = det['boxes'], det['scores'], det['labels']

        model_time = time.time() - model_time

        img_meta = img_metas[0]
        scale_factor = img_meta['scale_factor']
        img_info = img_meta['img_info']
        file_name = img_info.get('file_name', 'unknown')
        file_stem = os.path.splitext(os.path.basename(file_name))[0] if file_name else str(img_info.get('id', 'unknown'))

        gt_boxes_raw = targets[0]['boxes']
        gt_labels_raw = targets[0]['labels']

        pred_boxes_raw = boxes.clone()
        pred_labels_raw = labels.clone()

        if is_main_process() and not _structured_error_audit:
            pred_boxes_np = pred_boxes_raw.cpu().numpy()
            pred_labels_np = pred_labels_raw.cpu().numpy()
            pred_scores_np = scores.cpu().numpy()
            gt_boxes_np = gt_boxes_raw.cpu().numpy() if isinstance(gt_boxes_raw, torch.Tensor) else np.array(gt_boxes_raw)
            gt_labels_np = gt_labels_raw.cpu().numpy() if isinstance(gt_labels_raw, torch.Tensor) else np.array(gt_labels_raw)

            if _debug_det:
                _debug_dets[file_name] = {'boxes': pred_boxes_np, 'scores': pred_scores_np, 'labels': pred_labels_np}
                _debug_gts[file_name] = {'boxes': gt_boxes_np, 'labels': gt_labels_np}

            matches, unmatched_gt, unmatched_pred, _, _ = _match_predictions_to_gt(
                pred_boxes_np, pred_labels_np, pred_scores_np,
                gt_boxes_np, gt_labels_np, iou_thresh=0.5
            )

            _label2cat = getattr(dataset, 'label2cat', None)
            has_cls_error = False
            for m in matches:
                pred_cls = pred_labels_np[m[0]]
                gt_cls = gt_labels_np[m[1]]
                if _label2cat is not None:
                    pred_cls = _label2cat.get(pred_cls, pred_cls)
                    gt_cls = _label2cat.get(gt_cls, gt_cls)
                if pred_cls != gt_cls:
                    has_cls_error = True
                    break
            has_miss = len(unmatched_gt) > 0
            fp_indices = [p for p in unmatched_pred if pred_scores_np[p] >= 0.5]
            has_fp = len(fp_indices) > 0

            if (has_cls_error or has_miss or has_fp) and error_counts['saved'] < MAX_ERROR_IMAGES:
                save_error_analysis(
                    images[0].cpu(), img_meta,
                    pred_boxes_np, pred_labels_np, pred_scores_np,
                    gt_boxes_np, gt_labels_np,
                    dataset, output_dir, file_stem, threshold=0.5
                )
                error_counts['saved'] += 1

        if viz:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            plt.switch_backend('TKAgg')
            image = de_normalize(images[0], img_meta)
            plt.subplot(122)
            plt.imshow(image)
            plt.title('Predict')
            for i, ((x1, y1, x2, y2), label) in enumerate(zip(boxes.tolist(), labels.tolist())):
                if scores[i] > 0.65:
                    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor='none', edgecolor='g')
                    category_id = dataset.label2cat[label]
                    plt.text(x1, y1, '{}:{:.2f}'.format(dataset.CLASSES[category_id], scores[i]), color='r')
                    plt.gca().add_patch(rect)

            plt.subplot(121)
            plt.imshow(image)
            plt.title('GT')
            for i, ((x1, y1, x2, y2), label) in enumerate(zip(targets[0]['boxes'].tolist(), targets[0]['labels'].tolist())):
                category_id = dataset.label2cat[label]
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor='none', edgecolor='g')
                plt.text(x1, y1, '{}'.format(dataset.CLASSES[category_id]))
                plt.gca().add_patch(rect)
            plt.show()

        boxes /= scale_factor
        result = {}

        if 'masks' in det:
            has_mask = True
            (w, h) = img_meta['origin_img_shape']
            masks = paste_masks_in_image(det['masks'], boxes, (h, w))
            rles = []
            for mask in masks.cpu().numpy():
                mask = mask >= 0.5
                mask = mask_util.encode(np.array(mask[0][:, :, None], order='F', dtype='uint8'))[0]
                mask['counts'] = mask['counts'].decode('utf-8')
                rles.append(mask)
            result['masks'] = rles

        boxes = boxes.tolist()
        if hasattr(labels, 'tolist'):
            labels = labels.tolist()
        if hasattr(dataset, 'label2cat'):
            labels = [dataset.label2cat[label.item() if hasattr(label, 'item') else label] for label in labels]
        scores = scores.tolist()

        result['boxes'] = boxes
        result['scores'] = scores
        result['labels'] = labels

        results_dict.update({
            img_info['id']: result
        })
        metric_logger.update(model_time=model_time)
        if (_a5_stage_recall
                and _a5_stage_max_images > 0
                and _a5_stage_image_count >= _a5_stage_max_images):
            break

    if get_world_size() > 1:
        dist.barrier()

    if _a5_stage_recall:
        _write_a5_stage_recall_diagnostic(
            dataset, _a5_stage_records, output_dir
        )
        if _a5_stage_max_images > 0:
            if is_main_process():
                print(
                    '[A5-D1] smoke mode stopped after %d images/rank; '
                    'formal VOC evaluation skipped'
                    % _a5_stage_image_count
                )
                return {
                    'a5_stage_recall_smoke': {
                        'images_per_rank': _a5_stage_image_count
                    }
                }
            return {}

    predictions = _accumulate_predictions_from_multiple_gpus(results_dict)
    if not is_main_process():
        return {}
    _dump_eval_predictions(dataset, predictions, output_dir)
    if error_counts['saved'] > 0:
        print('Error images saved: {} -> {}'.format(error_counts['saved'], os.path.join(output_dir, 'error_analysis')))
    results = {}
    if has_mask:
        result = coco_evaluation(dataset, predictions, output_dir, iteration=iteration)
        results.update(result)
    if 'voc' in types:
        result = voc_evaluation(dataset, predictions, output_dir, iteration=iteration, use_07_metric=False)
        results.update(result)
    if _structured_error_audit:
        error_audit.run(dataset, predictions, output_dir)
    
    if _debug_det and is_main_process():
        import pickle as _pickle
        os.makedirs(_debug_det_dir, exist_ok=True)
        _pickle.dump(_debug_dets, open(os.path.join(_debug_det_dir, 'detections.pkl'), 'wb'))
        _pickle.dump(_debug_gts, open(os.path.join(_debug_det_dir, 'ground_truths.pkl'), 'wb'))
        print(f'Saved {len(_debug_dets)} dets + {len(_debug_gts)} gts to {_debug_det_dir}')
    
    return results