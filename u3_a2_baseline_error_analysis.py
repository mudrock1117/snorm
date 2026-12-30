"""Pure helpers for full-set U3-A2 Baseline detection error analysis.

Coordinates are original-image VOC xyxy coordinates. Primary events are
mutually exclusive: TP, class_confusion, localization_error, false_negative,
duplicate_detection, background_fp.
"""
from __future__ import division

import math
import hashlib
import json

import numpy as np

MATCH_IOU = 0.50
LOCALIZATION_IOU_LOW = 0.10
SIZE_THRESHOLDS = (0.01, 0.05)


def box_iou(a, b):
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


def size_name(box, image_width, image_height):
    area = max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1]))
    ratio = area / float(max(1, int(image_width) * int(image_height)))
    if ratio < SIZE_THRESHOLDS[0]:
        return 'small', ratio
    if ratio < SIZE_THRESHOLDS[1]:
        return 'medium', ratio
    return 'large', ratio


def _greedy_pairs(pred_indices, gt_indices, pred_boxes, pred_labels,
                  pred_scores, gt_boxes, gt_labels, predicate,
                  minimum, maximum):
    remaining_pred = set(pred_indices)
    remaining_gt = set(gt_indices)
    pairs = []
    order = sorted(pred_indices, key=lambda i: (-float(pred_scores[i]), i))
    for pred_index in order:
        if pred_index not in remaining_pred:
            continue
        candidates = []
        for gt_index in sorted(remaining_gt):
            iou = box_iou(pred_boxes[pred_index], gt_boxes[gt_index])
            if minimum <= iou < maximum and predicate(
                    int(pred_labels[pred_index]), int(gt_labels[gt_index])):
                candidates.append((iou, -gt_index, gt_index))
        if candidates:
            best = max(candidates)
            gt_index = best[2]
            remaining_pred.remove(pred_index)
            remaining_gt.remove(gt_index)
            pairs.append((pred_index, gt_index, float(best[0])))
    return pairs, remaining_pred, remaining_gt


def match_image(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels,
                iou_threshold=MATCH_IOU,
                localization_iou_low=LOCALIZATION_IOU_LOW):
    """Confidence-first one-to-one pairing with deterministic error priority.

    Correct same-class matches are assigned first. Remaining high-IoU
    cross-class pairs become class confusion. Remaining same-class partial
    overlaps become localization errors. Unmatched predictions overlapping
    an already-consumed GT at IoU >= threshold are duplicates; other
    unmatched predictions are background FP. Remaining GT are FN.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    pred_labels = np.asarray(pred_labels, dtype=np.int64).reshape(-1)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gt_labels = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    if not (len(pred_boxes) == len(pred_labels) == len(pred_scores)):
        raise ValueError('Prediction boxes/labels/scores length mismatch')
    if len(gt_boxes) != len(gt_labels):
        raise ValueError('GT boxes/labels length mismatch')
    if not np.isfinite(pred_boxes).all() or not np.isfinite(gt_boxes).all():
        raise ValueError('Non-finite box coordinates')
    if not np.isfinite(pred_scores).all():
        raise ValueError('Non-finite prediction scores')
    if (pred_boxes.size and (pred_boxes[:, 2:] < pred_boxes[:, :2]).any()) or (
            gt_boxes.size and (gt_boxes[:, 2:] < gt_boxes[:, :2]).any()):
        raise ValueError('Invalid xyxy box coordinates')

    remaining_pred = set(range(len(pred_boxes)))
    remaining_gt = set(range(len(gt_boxes)))
    events = []

    def consume(kind, predicate, low, high):
        pairs, unused_pred, unused_gt = _greedy_pairs(
            sorted(remaining_pred), sorted(remaining_gt),
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels,
            predicate, low, high)
        for pred_index, gt_index, iou in pairs:
            remaining_pred.remove(pred_index)
            remaining_gt.remove(gt_index)
            events.append({
                'type': kind, 'pred_index': int(pred_index),
                'gt_index': int(gt_index), 'iou': float(iou),
            })

    consume('true_positive', lambda p, g: p == g, iou_threshold, float('inf'))
    consume('class_confusion', lambda p, g: p != g,
            iou_threshold, float('inf'))
    consume('localization_error', lambda p, g: p == g,
            localization_iou_low, iou_threshold)

    for gt_index in sorted(remaining_gt):
        events.append({
            'type': 'false_negative', 'pred_index': None,
            'gt_index': int(gt_index), 'iou': 0.0,
        })

    for pred_index in sorted(
            remaining_pred, key=lambda i: (-float(pred_scores[i]), i)):
        best_any = 0.0
        best_gt = None
        for gt_index in range(len(gt_boxes)):
            value = box_iou(pred_boxes[pred_index], gt_boxes[gt_index])
            if value > best_any:
                best_any = value
                best_gt = gt_index
        kind = ('duplicate_detection'
                if best_any >= iou_threshold else 'background_fp')
        events.append({
            'type': kind, 'pred_index': int(pred_index),
            'gt_index': None,
            'nearest_gt_index': None if best_gt is None else int(best_gt),
            'iou': float(best_any),
        })
    return events


def counts_from_events(events):
    counts = {
        'images': 0, 'gt': 0, 'predictions': 0,
        'tp': 0, 'fp': 0, 'fn': 0,
        'class_confusion': 0, 'localization_error': 0,
        'duplicate_detection': 0, 'background_fp': 0,
    }
    for event in events:
        kind = event['type']
        if kind == 'true_positive':
            counts['tp'] += 1
        elif kind == 'class_confusion':
            counts['class_confusion'] += 1
            counts['fp'] += 1
            counts['fn'] += 1
        elif kind == 'localization_error':
            counts['localization_error'] += 1
            counts['fp'] += 1
            counts['fn'] += 1
        elif kind == 'false_negative':
            counts['fn'] += 1
        elif kind == 'duplicate_detection':
            counts['duplicate_detection'] += 1
            counts['fp'] += 1
        elif kind == 'background_fp':
            counts['background_fp'] += 1
            counts['fp'] += 1
        else:
            raise ValueError('Unknown event type: ' + str(kind))
    counts['gt'] = counts['tp'] + counts['fn']
    counts['predictions'] = counts['tp'] + counts['fp']
    return counts


def prf(tp, fp, fn):
    precision = float(tp) / float(tp + fp) if tp + fp else 0.0
    recall = float(tp) / float(tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {'precision': precision, 'recall': recall, 'f1': f1}


def assert_accounting(events, expected_gt, expected_predictions):
    for field, number in [('gt_index', expected_gt), ('pred_index', expected_predictions)]:
        used = [event[field] for event in events if event[field] is not None]
        if sorted(used) != list(range(number)):
            raise RuntimeError('Duplicate or missing ' + field)
    counts = counts_from_events(events)
    if counts['gt'] != int(expected_gt):
        raise RuntimeError('GT accounting mismatch: %d != %d' % (
            counts['gt'], expected_gt))
    if counts['predictions'] != int(expected_predictions):
        raise RuntimeError('Prediction accounting mismatch: %d != %d' % (
            counts['predictions'], expected_predictions))
    if counts['tp'] + counts['fp'] != counts['predictions']:
        raise RuntimeError('TP/FP accounting mismatch')
    if counts['tp'] + counts['fn'] != counts['gt']:
        raise RuntimeError('TP/FN accounting mismatch')
    return counts


def select_case_records(records, limit=32):
    """Deterministic round-robin error coverage with unique images."""
    priorities = (
        'false_negative', 'background_fp', 'class_confusion',
        'duplicate_detection', 'localization_error',
        'small_object_miss', 'occlusion_miss', 'low_light_miss',
        'low_contrast_miss', 'dense_scene_miss',
    )
    by_type = {}
    for kind in priorities:
        candidates = []
        for record in records:
            types = set(event['type'] for event in record.get('events', []))
            attrs = set()
            for event in record.get('events', []):
                attrs.update(event.get('attributes', []))
            if (kind in types or kind in attrs) and types - {'true_positive'}:
                severity = sum(event['type'] == kind or kind in event.get('attributes', [])
                               for event in record['events'])
                candidates.append((-severity, str(record['image_id']), record))
        by_type[kind] = [item[2] for item in sorted(candidates)]
    selected = []
    used = set()
    while len(selected) < limit:
        progressed = False
        for kind in priorities:
            for record in by_type[kind]:
                image_id = str(record['image_id'])
                if image_id not in used:
                    record['selected_for'] = kind
                    selected.append(record)
                    used.add(image_id)
                    progressed = True
                    break
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected


CLASSES = ('bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck')


def canonical(name):
    return {'bicycle': 'bike', 'motorcycle': 'motor'}.get(str(name), str(name))


def check_classes(dataset):
    if tuple(map(canonical, dataset.CLASSES)) != CLASSES:
        raise RuntimeError('Expected bus=0 through truck=6 in BDD order')
    if hasattr(dataset, 'IS_USE') and not all(dataset.IS_USE[:7]):
        raise RuntimeError('Inactive BDD category')


def ids_digest(ids):
    ids = list(map(str, ids))
    if not ids or len(set(ids)) != len(ids):
        raise RuntimeError('Missing or duplicate split IDs')
    return hashlib.sha256(json.dumps(ids).encode('ascii')).hexdigest()


def check_coverage(dataset, predictions):
    ids = list(map(str, dataset.ids))
    ids_digest(ids)
    if len(ids) != len(dataset) or set(ids) != set(predictions):
        raise RuntimeError('Prediction coverage mismatch: missing=%d extra=%d' %
                           (len(set(ids) - set(predictions)), len(set(predictions) - set(ids))))


def voc_recalls(result):
    values = {}
    for i, name in enumerate(CLASSES):
        r = result['recall'][i] if i < len(result['recall']) else None
        values[name] = float(max(r)) if r is not None and len(r) else 0.
    return values


def add_rates(row):
    row['predictions'] = row['tp'] + row['fp']
    row['fn_rate'] = float(row['fn']) / row['gt'] if row['gt'] else None
    row['fp_rate'] = float(row['fp']) / row['predictions'] if row['predictions'] else None
    row.update(prf(row['tp'], row['fp'], row['fn']))
    if row['tp'] + row['fn'] != row['gt']:
        raise RuntimeError('Class accounting mismatch')
    return row


def class_counts(events, gt, pred):
    rows = {name: dict(gt=gt.count(name), tp=0, fp=0, fn=0) for name in CLASSES}
    for e in events:
        if e['type'] == 'true_positive':
            rows[e['gt_class']]['tp'] += 1
        else:
            if e['gt_index'] is not None:
                rows[e['gt_class']]['fn'] += 1
            if e['pred_index'] is not None:
                rows[e['pred_class']]['fp'] += 1
    for name, row in rows.items():
        if add_rates(row)['predictions'] != pred.count(name):
            raise RuntimeError('Class prediction accounting mismatch: ' + name)
    return rows


def slice_metrics(records):
    # GT-associated errors use GT denominators. For unmatched predictions
    # the class/scale is the prediction's; unknown GT flags are never inferred.
    from collections import Counter, defaultdict
    groups = defaultdict(Counter)
    confusion = {cls: dict.fromkeys(CLASSES, 0) for cls in CLASSES}
    for row in records:
        flags = row['image_attributes']
        scenes = ['light_' + str(int(flags['low_light_proxy'])),
                  'contrast_' + str(int(flags['low_contrast_proxy'])),
                  'dense_' + str(int(row['dense_scene_heuristic']))]
        for group in scenes:
            groups[group]['images'] += 1
            groups[group]['predictions'] += row['counts']['predictions']
        for e in row['events']:
            kind = e['type']
            if kind == 'class_confusion':
                confusion[e['gt_class']][e['pred_class']] += 1
            for group in scenes:
                groups[group][kind] += 1
            idx = e['gt_index']
            pred_index = e['pred_index']
            if pred_index is not None:
                pred = row['predictions'][pred_index]
                for key in ('size_' + pred['size'], 'class_' + pred['class']):
                    groups[key]['predictions'] += 1
                    if idx is None:
                        groups[key][kind] += 1
            if idx is None:
                continue
            obj = row['gt_objects'][idx]
            attrs = obj['attributes'] or {}
            keys = ['size_' + obj['size'], 'class_' + obj['class']]
            for flag in ('occluded', 'truncated', 'difficult'):
                if attrs.get(flag) is not None:
                    keys.append(flag + '_' + str(int(attrs[flag])))
            for key in scenes + keys:
                groups[key]['gt'] += 1
                groups[key]['fn'] += int(kind != 'true_positive')
            for key in keys:
                groups[key][kind] += 1
    for flag in ('light', 'contrast', 'dense', 'occluded', 'truncated', 'difficult'):
        for state in (0, 1):
            groups[flag + '_' + str(state)]
    for key in ('small', 'medium', 'large'):
        groups['size_' + key]
    for key, counts in groups.items():
        for metric in ('gt', 'images', 'fn', 'predictions', 'duplicate_detection',
                       'class_confusion', 'localization_error', 'false_negative', 'background_fp'):
            counts.setdefault(metric, 0)
        for metric in ('fn', 'class_confusion', 'localization_error', 'false_negative'):
            counts[metric + '_rate'] = (counts[metric] / counts['gt'] if counts['gt'] else None)
        counts['duplicate_rate'] = (counts['duplicate_detection'] / counts['predictions']
                                    if counts['predictions'] else None)
    return dict(groups), confusion
