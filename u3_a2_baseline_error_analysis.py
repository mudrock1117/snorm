"""Pure helpers for full-set U3-A2 Baseline detection error analysis.

Coordinates are original-image VOC xyxy coordinates. Primary events are
mutually exclusive: TP, class_confusion, localization_error, false_negative,
duplicate_detection, background_fp.
"""
from __future__ import division

import math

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
        'small_object_miss', 'occlusion_miss', 'dense_scene_miss',
    )
    by_type = {}
    for kind in priorities:
        candidates = []
        for record in records:
            types = set(event['type'] for event in record.get('events', []))
            attrs = set()
            for event in record.get('events', []):
                attrs.update(event.get('attributes', []))
            if kind in types or kind in attrs:
                severity = len(record.get('events', []))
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
                    selected.append(record)
                    used.add(image_id)
                    progressed = True
                    break
            if len(selected) >= limit:
                break
        if not progressed:
            break
    if len(selected) < limit:
        rest = sorted(
            (record for record in records
             if str(record['image_id']) not in used),
            key=lambda record: (
                -len(record.get('events', [])), str(record['image_id'])))
        selected.extend(rest[:limit - len(selected)])
    return selected
