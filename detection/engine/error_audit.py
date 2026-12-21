from __future__ import division

import json
import os
import shutil
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from detection.data.evaluations.voc_eval import eval_detection_voc


MATCH_IOU = 0.50
LOCALIZATION_IOU_LOW = 0.10
SIZE_THRESHOLDS = (0.01, 0.05)
ERROR_TYPES = ('correct', 'classification', 'localization', 'pure_miss')
REPRESENTATIVE_TYPES = (
    'pure_miss', 'classification', 'localization', 'false_positive',
)


def enabled():
    raw = os.environ.get('SNORM_ERROR_AUDIT', '0').strip()
    if raw not in ('0', '1'):
        raise ValueError('SNORM_ERROR_AUDIT must be 0 or 1')
    return raw == '1'


def _flag(name, default):
    raw = os.environ.get(name, default).strip()
    if raw not in ('0', '1'):
        raise ValueError('%s must be 0 or 1' % name)
    return raw == '1'


def _iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(
        0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(
        0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _class_name(dataset, label):
    label = int(label)
    if 0 <= label < len(dataset.CLASSES):
        return str(dataset.CLASSES[label])
    return str(label)


def _image_path(dataset, img_info):
    file_name = img_info.get('file_name', '')
    if os.path.isabs(file_name):
        return file_name
    return os.path.join(dataset.images_dir, file_name)


def _image_size(dataset, img_info):
    width = img_info.get('width')
    height = img_info.get('height')
    if width and height:
        return int(width), int(height)
    shape = img_info.get('origin_img_shape', img_info.get('img_shape'))
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    with Image.open(_image_path(dataset, img_info)) as image:
        return image.size


def _size_name(box, image_area):
    area = max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1]))
    ratio = area / float(max(1.0, image_area))
    if ratio < SIZE_THRESHOLDS[0]:
        return 'small', ratio
    if ratio < SIZE_THRESHOLDS[1]:
        return 'medium', ratio
    return 'large', ratio


def _counter():
    return {
        'gt': 0, 'correct': 0, 'classification': 0,
        'localization': 0, 'pure_miss': 0, 'false_positive': 0,
    }


def _match_image(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels):
    """Stable confidence-first greedy matching; each prediction and GT is used once.

    Priority is correct -> classification -> localization -> pure_miss.
    Remaining predictions are false positives. This makes primary GT errors and
    FP assignments mutually exclusive and prevents double counting.
    """
    pred_order = sorted(
        range(len(pred_boxes)),
        key=lambda index: (-float(pred_scores[index]), index),
    )
    remaining_pred = set(pred_order)
    remaining_gt = set(range(len(gt_boxes)))
    events = []

    def consume(kind, same_class, low_iou, high_iou):
        for pred_index in pred_order:
            if pred_index not in remaining_pred:
                continue
            best = None
            for gt_index in sorted(remaining_gt):
                is_same = int(pred_labels[pred_index]) == int(
                    gt_labels[gt_index])
                if is_same != same_class:
                    continue
                value = _iou(pred_boxes[pred_index], gt_boxes[gt_index])
                if value < low_iou or value >= high_iou:
                    continue
                candidate = (value, -gt_index, gt_index)
                if best is None or candidate > best:
                    best = candidate
            if best is not None:
                gt_index = best[2]
                remaining_pred.remove(pred_index)
                remaining_gt.remove(gt_index)
                events.append({
                    'type': kind, 'gt_index': gt_index,
                    'pred_index': pred_index, 'iou': float(best[0]),
                })

    consume('correct', True, MATCH_IOU, float('inf'))
    consume('classification', False, MATCH_IOU, float('inf'))
    consume('localization', True, LOCALIZATION_IOU_LOW, MATCH_IOU)

    for gt_index in sorted(remaining_gt):
        events.append({
            'type': 'pure_miss', 'gt_index': gt_index,
            'pred_index': None, 'iou': 0.0,
        })

    false_positives = []
    for pred_index in pred_order:
        if pred_index not in remaining_pred:
            continue
        best_iou = 0.0
        nearest_gt = None
        for gt_index in range(len(gt_boxes)):
            value = _iou(pred_boxes[pred_index], gt_boxes[gt_index])
            if value > best_iou:
                best_iou = value
                nearest_gt = gt_index
        false_positives.append({
            'type': 'false_positive', 'gt_index': nearest_gt,
            'pred_index': pred_index, 'iou': float(best_iou),
        })
    return events, false_positives


def _draw_representative(dataset, record, output_path):
    image = Image.open(record['image_path']).convert('RGB')
    draw = ImageDraw.Draw(image)
    for event in record['events']:
        gt_index = event.get('gt_index')
        pred_index = event.get('pred_index')
        kind = event['type']
        if gt_index is not None:
            box = record['gt_boxes'][gt_index]
            gt_name = _class_name(dataset, record['gt_labels'][gt_index])
            draw.rectangle(tuple(box), outline=(0, 255, 0), width=2)
            label = 'GT: %s' % gt_name
            if kind == 'pure_miss':
                label += ' MISS'
            draw.text((box[0], max(0, box[1] - 12)), label,
                      fill=(0, 255, 0))
        if pred_index is not None:
            box = record['pred_boxes'][pred_index]
            pred_name = _class_name(
                dataset, record['pred_labels'][pred_index])
            score = record['pred_scores'][pred_index]
            color = (0, 128, 255) if kind == 'correct' else (255, 0, 0)
            draw.rectangle(tuple(box), outline=color, width=2)
            label = 'Pred: %s %.2f' % (pred_name, score)
            if kind != 'correct':
                label += ' IoU=%.2f' % event['iou']
            draw.text((box[0], min(image.size[1] - 12, box[3] + 2)),
                      label, fill=color)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)


def _rates(counter):
    denominator = float(counter['gt'])
    result = {}
    for name in ('correct', 'classification', 'localization', 'pure_miss'):
        result[name + '_rate'] = (
            float(counter[name]) / denominator if denominator else 0.0)
    return result


def run(dataset, predictions, output_dir):
    if not enabled():
        return None
    topk = int(os.environ.get('SNORM_ERROR_AUDIT_TOPK', '8'))
    if topk < 0:
        raise ValueError('SNORM_ERROR_AUDIT_TOPK must be >= 0')
    save_images = _flag('SNORM_ERROR_AUDIT_SAVE_IMAGES', '1')
    audit_dir = os.path.join(output_dir, 'error_analysis_structured')
    if os.path.isdir(audit_dir):
        shutil.rmtree(audit_dir)
    os.makedirs(audit_dir)

    overall = _counter()
    per_class = defaultdict(_counter)
    per_size = defaultdict(_counter)
    class_size = defaultdict(_counter)
    confusions = defaultdict(int)
    records = []
    pred_lists = []
    score_lists = []
    pred_label_lists = []
    gt_lists = []
    gt_label_lists = []
    gt_difficult_lists = []
    has_difficult = True

    for image_id, prediction in predictions.items():
        annotation = dataset.get_annotations_by_image_id(image_id)
        img_info = annotation['img_info']
        gt_boxes = np.asarray(annotation['boxes'], dtype=np.float32)
        gt_labels = np.asarray(annotation['labels'], dtype=np.int64)
        if 'difficult' in annotation:
            gt_difficult = np.asarray(
                annotation['difficult'], dtype=np.bool_)
        else:
            gt_difficult = None
            has_difficult = False
        pred_boxes = np.asarray(prediction['boxes'], dtype=np.float32)
        pred_labels = np.asarray(prediction['labels'], dtype=np.int64)
        pred_scores = np.asarray(prediction['scores'], dtype=np.float32)
        if gt_boxes.size == 0:
            gt_boxes = gt_boxes.reshape(0, 4)
        if pred_boxes.size == 0:
            pred_boxes = pred_boxes.reshape(0, 4)
        if not (len(pred_boxes) == len(pred_labels) == len(pred_scores)):
            raise RuntimeError('Error Audit prediction length mismatch')
        width, height = _image_size(dataset, img_info)
        image_area = float(max(1, width * height))
        events, false_positives = _match_image(
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels)

        image_events = []
        severity = dict((name, None) for name in REPRESENTATIVE_TYPES)
        for event in events:
            gt_index = event['gt_index']
            label = int(gt_labels[gt_index])
            name = _class_name(dataset, label)
            size, ratio = _size_name(gt_boxes[gt_index], image_area)
            kind = event['type']
            overall['gt'] += 1
            overall[kind] += 1
            per_class[name]['gt'] += 1
            per_class[name][kind] += 1
            per_size[size]['gt'] += 1
            per_size[size][kind] += 1
            class_size[name + '|' + size]['gt'] += 1
            class_size[name + '|' + size][kind] += 1
            item = dict(event)
            item['gt_class'] = name
            item['size'] = size
            item['area_ratio'] = float(ratio)
            if event['pred_index'] is not None:
                pred_index = event['pred_index']
                item['pred_class'] = _class_name(
                    dataset, pred_labels[pred_index])
                item['score'] = float(pred_scores[pred_index])
            if kind == 'classification':
                key = name + ' -> ' + item['pred_class']
                confusions[key] += 1
                value = item['score'] * item['iou']
                severity[kind] = max(
                    value, severity[kind] if severity[kind] is not None
                    else value)
            elif kind == 'localization':
                value = MATCH_IOU - item['iou']
                severity[kind] = max(
                    value, severity[kind] if severity[kind] is not None
                    else value)
            elif kind == 'pure_miss':
                value = ratio
                severity[kind] = max(
                    value, severity[kind] if severity[kind] is not None
                    else value)
            image_events.append(item)

        for event in false_positives:
            pred_index = event['pred_index']
            pred_name = _class_name(dataset, pred_labels[pred_index])
            overall['false_positive'] += 1
            per_class[pred_name]['false_positive'] += 1
            item = dict(event)
            item['pred_class'] = pred_name
            item['score'] = float(pred_scores[pred_index])
            if event['gt_index'] is not None:
                item['nearest_gt_class'] = _class_name(
                    dataset, gt_labels[event['gt_index']])
            else:
                item['nearest_gt_class'] = None
            severity['false_positive'] = max(
                item['score'],
                severity['false_positive']
                if severity['false_positive'] is not None else item['score'])
            image_events.append(item)

        records.append({
            'image_id': image_id,
            'file_name': img_info.get('file_name', str(image_id)),
            'image_path': _image_path(dataset, img_info),
            'events': image_events,
            'severity': severity,
            'gt_boxes': gt_boxes.tolist(),
            'gt_labels': gt_labels.tolist(),
            'pred_boxes': pred_boxes.tolist(),
            'pred_labels': pred_labels.tolist(),
            'pred_scores': pred_scores.tolist(),
        })
        pred_lists.append(pred_boxes)
        pred_label_lists.append(pred_labels)
        score_lists.append(pred_scores)
        gt_lists.append(gt_boxes)
        gt_label_lists.append(gt_labels)
        gt_difficult_lists.append(gt_difficult)

    voc = eval_detection_voc(
        pred_lists, pred_label_lists, score_lists,
        gt_lists, gt_label_lists,
        gt_difficults=(gt_difficult_lists if has_difficult else None),
        iou_thresh=MATCH_IOU, use_07_metric=False,
    )
    ap_values = voc['ap']
    for class_id in range(1, min(
            len(dataset.CLASSES), len(ap_values))):
        name = _class_name(dataset, class_id)
        value = ap_values[class_id]
        per_class[name]['ap'] = (
            None if value is None or np.isnan(value) else float(value))

    candidates = defaultdict(list)
    for record in records:
        for kind in REPRESENTATIVE_TYPES:
            value = record['severity'][kind]
            if value is not None:
                candidates[kind].append((float(value), record))
    selected = []
    used_images = set()
    for kind in REPRESENTATIVE_TYPES:
        ordered = sorted(
            candidates[kind],
            key=lambda item: (-item[0], str(item[1]['image_id'])),
        )
        count = 0
        for severity_value, record in ordered:
            if record['image_id'] in used_images:
                continue
            used_images.add(record['image_id'])
            count += 1
            file_stem = os.path.splitext(
                os.path.basename(record['file_name']))[0]
            relative = os.path.join(
                'representative', kind,
                '%02d_%s.jpg' % (count, file_stem),
            )
            selected.append({
                'type': kind, 'severity': severity_value,
                'image_id': record['image_id'],
                'file_name': record['file_name'],
                'path': relative,
                'other_error_types': sorted(set(
                    event['type'] for event in record['events']
                    if event['type'] != kind and event['type'] != 'correct'
                )),
                'events': record['events'],
            })
            if save_images:
                _draw_representative(
                    dataset, record, os.path.join(audit_dir, relative))
            if count >= topk:
                break

    summary = {
        'dataset': str(dataset.dataset_name),
        'number_of_images': len(predictions),
        'number_of_gt_objects': overall['gt'],
        'number_of_predictions': int(sum(
            len(prediction['boxes']) for prediction in predictions.values())),
        'match_iou': MATCH_IOU,
        'localization_iou_low': LOCALIZATION_IOU_LOW,
        'size_thresholds': {
            'small_max': SIZE_THRESHOLDS[0],
            'medium_max': SIZE_THRESHOLDS[1],
        },
        'overall': overall,
        'rates': _rates(overall),
        'per_class': {},
        'per_size': {},
        'class_size': {},
        'classification_confusions': [
            {'pair': key, 'count': int(value)}
            for key, value in sorted(
                confusions.items(), key=lambda item: (-item[1], item[0]))
        ],
        'representative_images': selected,
        'read_only_diagnostic': True,
    }
    for name, counter in sorted(per_class.items()):
        item = dict(counter)
        item.update(_rates(counter))
        summary['per_class'][name] = item
    for name in ('small', 'medium', 'large'):
        counter = per_size[name]
        item = dict(counter)
        item.update(_rates(counter))
        summary['per_size'][name] = item
    for key, counter in sorted(class_size.items()):
        item = dict(counter)
        item.update(_rates(counter))
        summary['class_size'][key] = item

    json_path = os.path.join(audit_dir, 'summary.json')
    with open(json_path, 'w') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    metadata_dir = os.path.join(audit_dir, 'metadata')
    os.makedirs(metadata_dir, exist_ok=True)
    with open(os.path.join(
            metadata_dir, 'representative_errors.json'), 'w') as stream:
        json.dump(selected, stream, indent=2, sort_keys=True)

    lines = [
        'Dataset: %s' % summary['dataset'],
        'Number of images: %d' % summary['number_of_images'],
        'Number of GT objects: %d' % summary['number_of_gt_objects'],
        'Number of predictions: %d' % summary['number_of_predictions'],
        '',
        'Overall:',
    ]
    for key in ('correct', 'pure_miss', 'localization',
                'classification', 'false_positive'):
        lines.append('  %s = %d' % (key, overall[key]))
    lines.extend(['', 'Rates:'])
    for key, value in sorted(summary['rates'].items()):
        lines.append('  %s = %.6f' % (key, value))
    lines.extend(['', 'Per-class:'])
    for name, item in sorted(summary['per_class'].items()):
        lines.append(
            '  %s: GT=%d correct=%d pure_miss=%d localization=%d '
            'classification=%d FP=%d recall-like=%.6f AP=%s'
            % (
                name, item['gt'], item['correct'], item['pure_miss'],
                item['localization'], item['classification'],
                item['false_positive'], item['correct_rate'],
                'N/A' if item.get('ap') is None
                else '%.6f' % item['ap'],
            )
        )
    lines.extend(['', 'Object size:'])
    for name in ('small', 'medium', 'large'):
        item = summary['per_size'][name]
        lines.append(
            '  %s: GT=%d correct=%d pure_miss=%d localization=%d '
            'classification=%d' % (
                name, item['gt'], item['correct'], item['pure_miss'],
                item['localization'], item['classification']))
    lines.extend(['', 'Top classification confusions:'])
    for item in summary['classification_confusions'][:20]:
        lines.append('  %s : %d' % (item['pair'], item['count']))
    lines.extend(['', 'Top representative error image paths:'])
    for item in selected:
        lines.append('  %s: %s' % (item['type'], item['path']))
    with open(os.path.join(audit_dir, 'summary.txt'), 'w') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(
        '[STRUCTURED ERROR AUDIT] dataset=%s images=%d path=%s'
        % (dataset.dataset_name, len(predictions), audit_dir)
    )
    return summary


def write_fog_night_comparison(output_dir, summaries):
    if 'fog' not in summaries or 'night' not in summaries:
        return
    fog = summaries['fog']
    night = summaries['night']
    names = sorted(set(fog['per_class']) | set(night['per_class']))
    comparison = {
        'fog_dataset': fog['dataset'],
        'night_dataset': night['dataset'],
        'per_class': {},
        'read_only_diagnostic': True,
    }
    for name in names:
        f = fog['per_class'].get(name, _counter())
        n = night['per_class'].get(name, _counter())
        comparison['per_class'][name] = {
            'fog_recall': f.get('correct_rate', 0.0),
            'night_recall': n.get('correct_rate', 0.0),
            'recall_delta_fog_minus_night': (
                f.get('correct_rate', 0.0) - n.get('correct_rate', 0.0)),
            'fog_pure_miss_rate': f.get('pure_miss_rate', 0.0),
            'night_pure_miss_rate': n.get('pure_miss_rate', 0.0),
            'pure_miss_delta_fog_minus_night': (
                f.get('pure_miss_rate', 0.0)
                - n.get('pure_miss_rate', 0.0)),
            'fog_localization_rate': f.get('localization_rate', 0.0),
            'night_localization_rate': n.get('localization_rate', 0.0),
            'localization_delta_fog_minus_night': (
                f.get('localization_rate', 0.0)
                - n.get('localization_rate', 0.0)),
            'fog_classification_rate': f.get('classification_rate', 0.0),
            'night_classification_rate': n.get(
                'classification_rate', 0.0),
            'classification_delta_fog_minus_night': (
                f.get('classification_rate', 0.0)
                - n.get('classification_rate', 0.0)),
            'fog_fp_count': f.get('false_positive', 0),
            'night_fp_count': n.get('false_positive', 0),
            'fp_delta_fog_minus_night': (
                f.get('false_positive', 0)
                - n.get('false_positive', 0)),
            'fog_ap': f.get('ap'),
            'night_ap': n.get('ap'),
        }
    f_small = fog['per_size']['small']
    n_small = night['per_size']['small']
    comparison['small_object_pure_miss_rate'] = {
        'fog': f_small['pure_miss_rate'],
        'night': n_small['pure_miss_rate'],
        'delta_fog_minus_night': (
            f_small['pure_miss_rate'] - n_small['pure_miss_rate']),
    }

    per_class = comparison['per_class']
    weakest_recall = sorted(
        names, key=lambda name: per_class[name]['fog_recall'])[:5]
    weakest_ap = sorted(
        [name for name in names if per_class[name]['fog_ap'] is not None],
        key=lambda name: per_class[name]['fog_ap'])[:5]
    recall_gap = sorted(
        names,
        key=lambda name: abs(
            per_class[name]['recall_delta_fog_minus_night']),
        reverse=True)[:5]
    miss_gap = sorted(
        names,
        key=lambda name: abs(
            per_class[name]['pure_miss_delta_fog_minus_night']),
        reverse=True)[:5]
    loc_gap = sorted(
        names,
        key=lambda name: abs(
            per_class[name]['localization_delta_fog_minus_night']),
        reverse=True)[:5]
    comparison['rankings'] = {
        'fog_weakest_by_recall': weakest_recall,
        'fog_weakest_by_ap': weakest_ap,
        'largest_recall_gap': recall_gap,
        'largest_pure_miss_gap': miss_gap,
        'largest_localization_gap': loc_gap,
    }

    evaluation_dir = os.path.join(output_dir, 'evaluations')
    os.makedirs(evaluation_dir, exist_ok=True)
    with open(os.path.join(
            evaluation_dir, 'fog_vs_night_comparison.json'), 'w') as stream:
        json.dump(comparison, stream, indent=2, sort_keys=True)
    lines = [
        'Fog dataset: %s' % fog['dataset'],
        'Night dataset: %s' % night['dataset'],
        '',
    ]
    for name in names:
        item = per_class[name]
        lines.append(
            '%s: recall Fog=%.6f Night=%.6f delta=%.6f; '
            'pure_miss Fog=%.6f Night=%.6f delta=%.6f; '
            'localization Fog=%.6f Night=%.6f delta=%.6f; '
            'classification Fog=%.6f Night=%.6f delta=%.6f; '
            'FP Fog=%d Night=%d delta=%d'
            % (
                name, item['fog_recall'], item['night_recall'],
                item['recall_delta_fog_minus_night'],
                item['fog_pure_miss_rate'],
                item['night_pure_miss_rate'],
                item['pure_miss_delta_fog_minus_night'],
                item['fog_localization_rate'],
                item['night_localization_rate'],
                item['localization_delta_fog_minus_night'],
                item['fog_classification_rate'],
                item['night_classification_rate'],
                item['classification_delta_fog_minus_night'],
                item['fog_fp_count'], item['night_fp_count'],
                item['fp_delta_fog_minus_night'],
            )
        )
    small = comparison['small_object_pure_miss_rate']
    lines.append(
        'small-object pure-miss: Fog=%.6f Night=%.6f delta=%.6f'
        % (small['fog'], small['night'], small['delta_fog_minus_night']))
    for title, key in (
            ('Fog weakest classes by recall', 'fog_weakest_by_recall'),
            ('Fog weakest classes by AP', 'fog_weakest_by_ap'),
            ('Largest recall gap vs Night', 'largest_recall_gap'),
            ('Largest pure-miss gap vs Night', 'largest_pure_miss_gap'),
            ('Largest localization gap vs Night',
             'largest_localization_gap')):
        lines.append('%s: %s' % (
            title, ', '.join(comparison['rankings'][key])))
    for name in names:
        item = per_class[name]
        if item['pure_miss_delta_fog_minus_night'] > 0.0:
            lines.append(
                '[DIAGNOSTIC] Fog has a larger pure-miss rate for class=%s'
                % name)
    if small['delta_fog_minus_night'] > 0.0:
        lines.append('[DIAGNOSTIC] Fog small-object misses exceed Night')
    with open(os.path.join(
            evaluation_dir, 'fog_vs_night_comparison.txt'), 'w') as stream:
        stream.write('\n'.join(lines) + '\n')
