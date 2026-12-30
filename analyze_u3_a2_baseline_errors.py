"""Analyze complete U1 AHDR-only prediction dumps for Fog and Night."""
from __future__ import division

import argparse
import csv
import hashlib
import json
import os
import pickle
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

import u3_a2_baseline_error_analysis as core


DOMAINS = (
    ('fog', 'bdd_daytime_fog_test'),
    ('night', 'bdd_night_sun_test'),
)
ERROR_TYPES = (
    'true_positive', 'class_confusion', 'localization_error',
    'false_negative', 'duplicate_detection', 'background_fp',
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, 'w', encoding='utf-8', newline='') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows, fields):
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict((key, row.get(key, '')) for key in fields))


def _array(value, dtype=None):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _image_path(dataset, img_info, root):
    name = img_info.get('file_name', '')
    if not name:
        raise RuntimeError('Missing GT image filename')
    if os.path.isabs(name):
        return name
    base = getattr(dataset, 'images_dir', None)
    if base:
        candidate = os.path.join(base, name)
        if os.path.isfile(candidate):
            return candidate
    candidate = os.path.join(root, 'JPEGImages', name)
    if os.path.isfile(candidate):
        return candidate
    return os.path.join(root, name)


def _xml_attributes(root, image_id, boxes, labels, dataset):
    object_count = len(boxes)
    path = os.path.join(root, 'Annotations', str(image_id) + '.xml')
    if not os.path.isfile(path):
        return None, path
    try:
        objects = ET.parse(path).getroot().findall('object')
        if len(objects) != object_count:
            return None, path
        values, seen = [], []
        for index, obj in enumerate(objects):
            # Reject any ambiguity about ordering, class or coordinate convention.
            if core.canonical(obj.findtext('name')) != _class_name(dataset, labels[index]):
                return None, path
            coords = [float(obj.findtext('bndbox/' + k)) for k in
                      ('xmin', 'ymin', 'xmax', 'ymax')]
            if not np.array_equal(coords, boxes[index]) or coords in seen:
                return None, path
            seen.append(coords)
            occ = obj.findtext('occluded')
            trunc = obj.findtext('truncated')
            difficult = obj.findtext('difficult')
            if any(flag not in (None, '0', '1') for flag in (occ, trunc, difficult)):
                return None, path
            values.append({
                'occluded': None if occ is None else bool(int(float(occ))),
                'truncated': None if trunc is None else bool(int(float(trunc))),
                'difficult': None if difficult is None else bool(int(float(difficult))),
            })
        return values, path
    except (IOError, TypeError, ValueError, OverflowError, ET.ParseError):
        return None, path


def _image_attributes(path, low_light_threshold, low_contrast_threshold):
    with Image.open(path) as source:
        gray = np.asarray(source.convert('L'), dtype=np.uint8)
    mean_luminance = float(gray.mean()) if gray.size else 0.0
    p10 = float(np.percentile(gray, 10)) if gray.size else 0.0
    p90 = float(np.percentile(gray, 90)) if gray.size else 0.0
    contrast = p90 - p10
    return {
        'mean_luminance_0_255': mean_luminance,
        'luminance_p90_minus_p10': contrast,
        'low_light_proxy': mean_luminance < low_light_threshold,
        'low_contrast_proxy': contrast < low_contrast_threshold,
    }


def _class_name(dataset, label):
    label = int(label)
    names = getattr(dataset, 'CLASSES', ())
    if 0 <= label < len(names):
        return core.canonical(names[label])
    return str(label)


def _safe_rate(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def _case_attributes(event, gt_attr, image_attr, dense_scene):
    attrs = []
    gt_failure = event['type'] in (
        'false_negative', 'class_confusion', 'localization_error')
    if gt_failure:
        if event.get('gt_size') == 'small':
            attrs.append('small_object_miss')
        if gt_attr and gt_attr.get('occluded') is True:
            attrs.append('occlusion_miss')
        if dense_scene:
            attrs.append('dense_scene_miss')
        if image_attr['low_light_proxy']:
            attrs.append('low_light_miss')
        if image_attr['low_contrast_proxy']:
            attrs.append('low_contrast_miss')
    else:
        if dense_scene:
            attrs.append('dense_scene')
        if image_attr['low_light_proxy']:
            attrs.append('low_light_scene')
        if image_attr['low_contrast_proxy']:
            attrs.append('low_contrast_scene')
    return attrs


def _low_confidence_candidate(gt_box, gt_label, pred_boxes, pred_labels,
                              pred_scores, threshold):
    best = None
    for index, (box, label, score) in enumerate(zip(
            pred_boxes, pred_labels, pred_scores)):
        if int(label) != int(gt_label) or float(score) >= threshold:
            continue
        overlap = core.box_iou(gt_box, box)
        if overlap < core.LOCALIZATION_IOU_LOW:
            continue
        candidate = (float(score), float(overlap), -index, index)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return None
    return {'prediction_index': int(best[3]), 'score': float(best[0]),
            'iou': float(best[1]), 'threshold': float(threshold)}


def _draw_case(dataset, record, output_dir):
    os.makedirs(output_dir)
    with Image.open(record['image_path']) as source:
        original = source.convert('RGB')
    gt_only = original.copy()
    pred_only = original.copy()
    overlay = original.copy()
    gt_draw = ImageDraw.Draw(gt_only)
    pred_draw = ImageDraw.Draw(pred_only)
    overlay_draw = ImageDraw.Draw(overlay)
    gt_status = {}
    pred_status = {}
    for event in record['events']:
        if event.get('gt_index') is not None:
            gt_status[event['gt_index']] = event['type']
        if event.get('pred_index') is not None:
            pred_status[event['pred_index']] = event['type']
    for index, box in enumerate(record['gt_boxes']):
        kind = gt_status.get(index, 'false_negative')
        color = (0, 255, 0) if kind == 'true_positive' else (255, 220, 0)
        label = 'GT %s %s' % (
            _class_name(dataset, record['gt_labels'][index]), kind)
        for draw in (gt_draw, overlay_draw):
            draw.rectangle(tuple(box), outline=color, width=3)
            draw.text((box[0], max(0, box[1] - 12)), label, fill=color)
    for index, box in enumerate(record['pred_boxes']):
        kind = pred_status.get(index, 'background_fp')
        color = (0, 160, 255) if kind == 'true_positive' else (255, 40, 40)
        label = 'P %s %.2f %s' % (
            _class_name(dataset, record['pred_labels'][index]),
            record['pred_scores'][index], kind)
        for draw in (pred_draw, overlay_draw):
            draw.rectangle(tuple(box), outline=color, width=3)
            draw.text((box[0], min(original.size[1] - 12, box[3] + 2)),
                      label, fill=color)
    for image, draw, legend in (
            (gt_only, gt_draw, 'GT TP: green | GT FN/error: yellow'),
            (pred_only, pred_draw, 'TP prediction: blue | FP prediction: red'),
            (overlay, overlay_draw,
             'GT TP: green | GT FN/error: yellow | TP prediction: blue | FP: red')):
        draw.rectangle((0, 0, image.size[0], 15), fill=(0, 0, 0))
        draw.text((4, 3), legend, fill=(255, 255, 255))
    original.save(os.path.join(output_dir, 'original.png'))
    # Preserve the standard four-colour overlay and expose paired errors separately.
    for e in record['events']:
        if e['type'] not in ('class_confusion', 'localization_error'):
            continue
        gt, pred = record['gt_boxes'][e['gt_index']], record['pred_boxes'][e['pred_index']]
        overlay_draw.line(((gt[0]+gt[2])/2, (gt[1]+gt[3])/2,
                           (pred[0]+pred[2])/2, (pred[1]+pred[3])/2), fill='white', width=2)
    gt_only.save(os.path.join(output_dir, 'gt.png'))
    # The requested prediction layer always distinguishes TP blue / errors red.
    pred_only.save(os.path.join(output_dir, 'prediction.png'))
    overlay.save(os.path.join(output_dir, 'overlay.png'))
    write_json(os.path.join(output_dir, 'error.json'), record)


def _load_predictions(path):
    with open(path, 'rb') as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, dict):
        raise RuntimeError('Prediction dump must be an image-id dictionary: ' + path)
    normalized = {}
    for key, value in payload.items():
        image_id = str(key)
        if image_id in normalized:
            raise RuntimeError('Duplicate normalized prediction image ID: ' + image_id)
        if not isinstance(value, dict) or not all(
                name in value for name in ('boxes', 'scores', 'labels')):
            raise RuntimeError('Malformed prediction entry: ' + image_id)
        normalized[image_id] = value
    return normalized

def analyze_domain(alias, dataset_name, dataset, prediction_path, root,
                   output_root, low_confidence_threshold,
                   low_light_threshold, low_contrast_threshold):
    core.check_classes(dataset)
    predictions = _load_predictions(prediction_path)
    core.check_coverage(dataset, predictions)
    raw_ids = list(dataset.ids)
    raw_id_by_string = dict((str(value), value) for value in raw_ids)
    # Preserve VOC insertion order for equal scores. Engine keys are the
    # original dataset IDs; no detector-space inverse scaling is needed here.
    ids = list(predictions)

    domain_dir = os.path.join(output_root, alias)
    metrics_dir = os.path.join(domain_dir, 'metrics')
    cases_dir = os.path.join(domain_dir, alias + '_32_cases')
    for directory in (metrics_dir, cases_dir):
        os.makedirs(directory)

    from detection.data.evaluations.voc_eval import eval_detection_voc

    pred_boxes_all, pred_labels_all, pred_scores_all = [], [], []
    gt_boxes_all, gt_labels_all, gt_difficults_all = [], [], []
    has_difficult = True
    records = []
    per_class = defaultdict(lambda: {
        'gt': 0, 'tp': 0, 'fp': 0, 'fn': 0,
        'class_confusion_fp': 0, 'class_confusion_fn': 0,
        'localization_fp': 0, 'localization_fn': 0,
        'duplicate_fp': 0, 'background_fp': 0,
    })
    per_size = defaultdict(lambda: {
        'gt': 0, 'tp': 0, 'fp': 0, 'fn': 0,
    })
    overall_events = []
    total_gt = 0
    total_predictions = 0
    total_difficult = 0
    low_light_images = 0
    low_contrast_images = 0
    occlusion_available = True
    occlusion_field_seen = False
    occlusion_field_complete = True

    for image_id in ids:
        annotation = dataset.get_annotations_by_image_id(
            raw_id_by_string[image_id])
        img_info = annotation['img_info']
        gt_boxes = _array(annotation['boxes'], np.float32).reshape(-1, 4)
        gt_labels = _array(annotation['labels'], np.int64).reshape(-1)
        pred = predictions[image_id]
        if str(img_info.get('id', image_id)) != image_id:
            raise ValueError('Annotation ID mismatch: ' + image_id)
        if len(gt_boxes) != len(gt_labels) or not np.isfinite(gt_boxes).all():
            raise RuntimeError('Invalid GT: ' + image_id)
        for labels in (annotation['labels'], pred['labels']):
            raw = _array(labels)
            if raw.size and (not np.isfinite(raw).all() or not np.equal(raw, raw.astype(int)).all()):
                raise ValueError('Invalid label for ' + image_id)
        pred_boxes = _array(pred['boxes'], np.float32).reshape(-1, 4)
        pred_labels = _array(pred['labels'], np.int64).reshape(-1)
        pred_scores = _array(pred['scores'], np.float32).reshape(-1)
        if not (len(pred_boxes) == len(pred_labels) == len(pred_scores)):
            raise RuntimeError('Prediction array lengths differ for ' + image_id)
        if (pred_labels.size and (
                (pred_labels < 0).any()
                or (pred_labels >= len(dataset.CLASSES)).any())):
            raise RuntimeError('Prediction label outside dataset class map: ' + image_id)
        if (gt_labels.size and (
                (gt_labels < 0).any()
                or (gt_labels >= len(dataset.CLASSES)).any())):
            raise RuntimeError('GT label outside dataset class map: ' + image_id)
        if not np.isfinite(pred_boxes).all() or not np.isfinite(pred_scores).all():
            raise RuntimeError('Non-finite prediction for ' + image_id)
        image_path = _image_path(dataset, img_info, root)
        if not os.path.isfile(image_path):
            raise RuntimeError('Missing source image: ' + image_path)
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        if ('width' in img_info and int(img_info['width']) != image_width) or (
                'height' in img_info and int(img_info['height']) != image_height):
            raise RuntimeError('Original image size mismatch: ' + image_id)
        image_attr = _image_attributes(
            image_path, low_light_threshold, low_contrast_threshold)
        low_light_images += int(image_attr['low_light_proxy'])
        low_contrast_images += int(image_attr['low_contrast_proxy'])
        object_attrs, xml_path = _xml_attributes(root, image_id, gt_boxes, gt_labels, dataset)
        if object_attrs is None:
            occlusion_available = False
            object_attrs = [None] * len(gt_boxes)
        elif any(item is not None and item.get('occluded') is not None
                 for item in object_attrs):
            occlusion_field_seen = True
            if any(item is None or item.get('occluded') is None
                   for item in object_attrs):
                occlusion_field_complete = False
        elif len(gt_boxes) > 0:
            occlusion_field_complete = False
        dense_scene = len(gt_boxes) >= 5
        events = core.match_image(
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels)
        core.assert_accounting(events, len(gt_boxes), len(pred_boxes))
        total_gt += len(gt_boxes)
        total_predictions += len(pred_boxes)
        if 'difficult' in annotation:
            difficult_values = _array(
                annotation['difficult'], np.bool_).reshape(-1)
            if len(difficult_values) != len(gt_boxes):
                raise RuntimeError('Difficult flag count mismatch for ' + image_id)
            total_difficult += int(difficult_values.sum())
            difficult_record = difficult_values.tolist()
        else:
            difficult_record = [
                item.get('difficult') if item else None
                for item in object_attrs]
            total_difficult += sum(
                1 for value in difficult_record if value is True)

        for j, obj in enumerate(object_attrs):
            if obj is None:
                object_attrs[j] = dict(occluded=None, truncated=None, difficult=difficult_record[j])
            elif 'difficult' in annotation:
                obj['difficult'] = difficult_record[j]

        gt_sizes = [core.size_name(box, image_width, image_height)
                    for box in gt_boxes]
        pred_sizes = [core.size_name(box, image_width, image_height)
                      for box in pred_boxes]
        image_events = []
        for event in events:
            item = dict(event)
            item.update(gt_class=None, pred_class=None, score=None, gt_size=None, pred_size=None)
            gt_index = event['gt_index']
            pred_index = event['pred_index']
            if gt_index is not None:
                gt_name = _class_name(dataset, gt_labels[gt_index])
                gt_size, gt_ratio = gt_sizes[gt_index]
                item['gt_class'] = gt_name
                item['gt_size'] = gt_size
                item['gt_area_ratio'] = float(gt_ratio)
                item['gt_attributes'] = object_attrs[gt_index]
                per_class[gt_name]['gt'] += 1
                per_size[gt_size]['gt'] += 1
            else:
                gt_name = None
                gt_size = None
            if pred_index is not None:
                pred_name = _class_name(dataset, pred_labels[pred_index])
                pred_size, pred_ratio = pred_sizes[pred_index]
                item['pred_class'] = pred_name
                item['score'] = float(pred_scores[pred_index])
                item['pred_size'] = pred_size
                item['pred_area_ratio'] = float(pred_ratio)
            else:
                pred_name = None
                pred_size = None
            kind = event['type']
            if kind == 'true_positive':
                per_class[gt_name]['tp'] += 1
                per_size[gt_size]['tp'] += 1
            elif kind == 'false_negative':
                per_class[gt_name]['fn'] += 1
                per_size[gt_size]['fn'] += 1
                item['low_confidence_candidate'] = _low_confidence_candidate(
                    gt_boxes[gt_index], gt_labels[gt_index],
                    pred_boxes, pred_labels, pred_scores,
                    low_confidence_threshold)
            elif kind == 'class_confusion':
                per_class[gt_name]['fn'] += 1
                per_class[gt_name]['class_confusion_fn'] += 1
                per_class[pred_name]['fp'] += 1
                per_class[pred_name]['class_confusion_fp'] += 1
                per_size[gt_size]['fn'] += 1
                per_size[pred_size]['fp'] += 1
            elif kind == 'localization_error':
                per_class[gt_name]['fn'] += 1
                per_class[gt_name]['localization_fn'] += 1
                per_class[pred_name]['fp'] += 1
                per_class[pred_name]['localization_fp'] += 1
                per_size[gt_size]['fn'] += 1
                per_size[pred_size]['fp'] += 1
            elif kind == 'duplicate_detection':
                per_class[pred_name]['fp'] += 1
                per_class[pred_name]['duplicate_fp'] += 1
                per_size[pred_size]['fp'] += 1
            elif kind == 'background_fp':
                per_class[pred_name]['fp'] += 1
                per_class[pred_name]['background_fp'] += 1
                per_size[pred_size]['fp'] += 1
            item['attributes'] = _case_attributes(
                item, object_attrs[gt_index] if gt_index is not None else None,
                image_attr, dense_scene)
            if kind == 'false_negative' and item.get('low_confidence_candidate'):
                item['attributes'].append('low_confidence_miss')
            image_events.append(item)
            overall_events.append(item)

        image_counts = core.assert_accounting(
            image_events, len(gt_boxes), len(pred_boxes))
        core.add_rates(image_counts)
        image_counts['images'] = 1
        record = {
            'image_id': image_id,
            'counts': image_counts,
            'file_name': img_info.get('file_name', os.path.basename(image_path)),
            'image_path': image_path,
            'image_width': int(image_width),
            'image_height': int(image_height),
            'image_attributes': image_attr,
            'dense_scene_heuristic': bool(dense_scene),
            'gt_boxes': gt_boxes.tolist(),
            'gt_labels': gt_labels.tolist(),
            'gt_difficult': difficult_record,
            'gt_objects': [
                {'class': _class_name(dataset, gt_labels[i]),
                 'box': gt_boxes[i].tolist(),
                 'size': gt_sizes[i][0],
                 'area_ratio': float(gt_sizes[i][1]),
                 'attributes': object_attrs[i]}
                for i in range(len(gt_boxes))],
            'pred_boxes': pred_boxes.tolist(),
            'pred_labels': pred_labels.tolist(),
            'pred_scores': pred_scores.tolist(),
            'predictions': [
                {'class': _class_name(dataset, pred_labels[i]),
                 'box': pred_boxes[i].tolist(),
                 'score': float(pred_scores[i]),
                 'size': pred_sizes[i][0]}
                for i in range(len(pred_boxes))],
            'events': image_events,
            'xml_path': xml_path,
        }
        record['per_class'] = core.class_counts(
            image_events, [g['class'] for g in record['gt_objects']],
            [p['class'] for p in record['predictions']])
        for event in image_events:
            if event['gt_index'] is None:
                event['nearest_gt'] = (record['gt_objects'][event['nearest_gt_index']]
                                       if event.get('nearest_gt_index') is not None else None)
            else:
                event['difficult'] = difficult_record[event['gt_index']]
            event['gt_box'] = gt_boxes[event['gt_index']].tolist() if event['gt_index'] is not None else None
            event['pred_box'] = pred_boxes[event['pred_index']].tolist() if event['pred_index'] is not None else None
            event['image_id'] = image_id
            event['brightness'] = image_attr['mean_luminance_0_255']
            event['contrast'] = image_attr['luminance_p90_minus_p10']
            event['error_class'] = event['type']
            gt_i = event['gt_index']
            event['dense_scene'] = bool(dense_scene)
            event['score_source'] = 'post_nms_only'
            event['post_nms_candidate_status'] = 'NOT_APPLICABLE'
            if gt_i is not None and event['type'] != 'true_positive':
                near = [(core.box_iou(gt_boxes[gt_i], pred_boxes[k]), k)
                        for k in range(len(pred_boxes)) if pred_labels[k] == gt_labels[gt_i]]
                nearby = sorted((iou, k) for iou, k in near if iou >= .10)
                event['same_class_post_nms'] = [
                    dict(pred_index=k, iou=iou, score=float(pred_scores[k]),
                         box=pred_boxes[k].tolist(), localization_gap=iou < .5,
                         low_score=bool(pred_scores[k] < low_confidence_threshold))
                    for iou, k in reversed(nearby)]
                event['pre_nms_candidates'] = 'UNAVAILABLE'
                event['post_nms_candidate_status'] = ('SAME_CLASS_IOU_GE_0.10'
                    if nearby else 'NONE_RETAINED_AT_IOU_0.10')
        records.append(record)
        pred_boxes_all.append(_array(pred['boxes']).reshape(-1, 4))
        pred_labels_all.append(_array(pred['labels']).reshape(-1))
        pred_scores_all.append(_array(pred['scores']).reshape(-1))
        gt_boxes_all.append(_array(annotation['boxes']).reshape(-1, 4))
        gt_labels_all.append(_array(annotation['labels']).reshape(-1))
        if 'difficult' in annotation:
            gt_difficults_all.append(_array(annotation['difficult'], np.bool_))
        else:
            has_difficult = False
            gt_difficults_all.append(None)

    voc = eval_detection_voc(
        pred_boxes_all, pred_labels_all, pred_scores_all,
        gt_boxes_all, gt_labels_all,
        gt_difficults=(gt_difficults_all if has_difficult else None),
        iou_thresh=0.5, use_07_metric=False)
    ap_values = voc['ap']
    if not np.isfinite(float(voc['map'])):
        raise RuntimeError('Project VOC evaluator returned non-finite mAP')
    class_ids = list(range(len(core.CLASSES)))
    class_names = dict((class_id, _class_name(dataset, class_id))
                       for class_id in class_ids)
    ap_by_name = {}
    for class_id, name in class_names.items():
        value = ap_values[class_id] if class_id < len(ap_values) else np.nan
        ap_by_name[name] = (
            None if value is None or not np.isfinite(float(value))
            else float(value))

    recalls = core.voc_recalls(voc)
    totals = core.counts_from_events(overall_events)
    if totals['gt'] != total_gt or totals['predictions'] != total_predictions:
        raise RuntimeError('Full-set event totals disagree with dataset/prediction counts')
    overall = dict(totals)
    core.add_rates(overall)
    overall['mREC'] = sum(recalls.values()) / len(recalls)
    overall.update({
        'mAP': float(voc['map']),
        'mAP_protocol': 'project eval_detection_voc, IoU=0.50, use_07_metric=False',
        'difficult_gt_count': int(total_difficult),
        'images': len(ids),
        'low_light_proxy_images': int(low_light_images),
        'low_contrast_proxy_images': int(low_contrast_images),
        'occlusion_annotations_available': bool(
            occlusion_available and occlusion_field_seen
            and occlusion_field_complete),
    })

    per_class_rows = []
    for class_id in class_ids:
        name = class_names[class_id]
        item = per_class[name]
        class_is_use = (
            not hasattr(dataset, 'IS_USE')
            or class_id >= len(dataset.IS_USE)
            or bool(dataset.IS_USE[class_id]))
        row = dict(class_id=class_id, class_name=name,
                   is_use=bool(class_is_use), ap=ap_by_name.get(name),
                   gt=item['gt'], tp=item['tp'], fp=item['fp'], fn=item['fn'],
                   class_confusion_fp=item['class_confusion_fp'],
                   class_confusion_fn=item['class_confusion_fn'],
                   localization_fp=item['localization_fp'],
                   localization_fn=item['localization_fn'],
                   duplicate_fp=item['duplicate_fp'],
                   background_fp=item['background_fp'])
        pure_fn = item['fn'] - item['class_confusion_fn'] - item['localization_fn']
        row.update({
            'pure_fn': pure_fn,
            'class_confusion_fp_share': _safe_rate(
                item['class_confusion_fp'], item['fp']),
            'localization_fp_share': _safe_rate(
                item['localization_fp'], item['fp']),
            'duplicate_fp_share': _safe_rate(
                item['duplicate_fp'], item['fp']),
            'background_fp_share': _safe_rate(
                item['background_fp'], item['fp']),
            'class_confusion_fn_share': _safe_rate(
                item['class_confusion_fn'], item['fn']),
            'localization_fn_share': _safe_rate(
                item['localization_fn'], item['fn']),
            'pure_fn_share': _safe_rate(pure_fn, item['fn']),
        })
        core.add_rates(row)
        if row['predictions'] != sum(r['pred_labels'].count(class_id) for r in records):
            raise RuntimeError('Per-class prediction count mismatch: ' + name)
        row['voc_recall'] = recalls[name]
        per_class_rows.append(row)

    per_size_rows = []
    for name in ('small', 'medium', 'large'):
        item = per_size[name]
        row = dict(size=name, gt=item['gt'], tp=item['tp'],
                   fp=item['fp'], fn=item['fn'])
        core.add_rates(row)
        per_size_rows.append(row)

    for metric in ('tp', 'fp', 'fn'):
        if sum(row[metric] for row in per_class_rows) != totals[metric]:
            raise RuntimeError('Per-class %s totals do not reconcile' % metric)
        if sum(row[metric] for row in per_size_rows) != totals[metric]:
            raise RuntimeError('Per-size %s totals do not reconcile' % metric)
    if sum(row['gt'] for row in per_class_rows) != total_gt:
        raise RuntimeError('Per-class GT totals do not reconcile')
    if sum(row['gt'] for row in per_size_rows) != total_gt:
        raise RuntimeError('Per-size GT totals do not reconcile')

    strata, confusion = core.slice_metrics(records)
    for row in per_class_rows + per_size_rows:
        if row['tp'] + row['fp'] != row['predictions'] or row['tp'] + row['fn'] != row['gt']:
            raise RuntimeError('Inconsistent class or scale partition')
    primary_error_total = sum(e['type'] != 'true_positive' for e in overall_events)
    primary_error_shares = dict(
        (name, _safe_rate(sum(e['type'] == name for e in overall_events),
                          primary_error_total))
        for name in ERROR_TYPES if name != 'true_positive')
    summary = {
        'domain': alias, 'dataset_name': dataset_name,
        'images': len(ids), 'gt_objects': total_gt,
        'predictions': total_predictions, 'overall': overall,
        'per_class': dict((row['class_name'], row) for row in per_class_rows),
        'per_size': dict((row['size'], row) for row in per_size_rows),
        'strata': strata, 'confusion_matrix': confusion,
        'attributes_status': {flag: ('UNAVAILABLE' if not coverage else
                                     'COMPLETE' if coverage == total_gt else 'PARTIAL')
                              for flag, coverage in
                              ((f, strata[f + '_1']['gt'] + strata[f + '_0']['gt'])
                               for f in ('occluded', 'truncated', 'difficult'))},
        'primary_error_types': {
            name: sum(1 for event in overall_events if event['type'] == name)
            for name in ERROR_TYPES},
        'primary_error_shares': primary_error_shares,
        'auxiliary_attributes': {
            name: sum(1 for event in overall_events
                      if name in event.get('attributes', []))
            for name in ('low_confidence_miss', 'small_object_miss',
                         'occlusion_miss', 'dense_scene_miss',
                         'low_light_miss', 'low_contrast_miss',
                         'low_light_scene', 'low_contrast_scene')},
        'occlusion_annotation_available': bool(
            occlusion_available and occlusion_field_seen),
        'thresholds': {
            'match_iou': 0.5, 'localization_iou_low': 0.1,
            'small_area_ratio_lt': core.SIZE_THRESHOLDS[0],
            'medium_area_ratio_lt': core.SIZE_THRESHOLDS[1],
            'dense_scene_gt_count_ge': 5,
            'low_confidence_score_lt': float(low_confidence_threshold),
            'low_light_mean_luminance_lt': float(low_light_threshold),
            'low_contrast_p90_p10_lt': float(low_contrast_threshold),
        },
        'interpretation_limits': [
            'Low-light and low-contrast are image-level luminance proxies, not causal labels.',
            'Occlusion miss statistics are available only when VOC XML exposes aligned occluded flags.',
            'Low-confidence miss is detectable only among predictions retained by the detector postprocessor.',
            'Object-level TP/FP/FN uses the documented exclusive matcher; mAP is computed by the project VOC evaluator.',
        ],
    }
    write_json(os.path.join(metrics_dir, alias + '_per_image_errors.json'), records)
    write_csv(os.path.join(metrics_dir, alias + '_per_image_counts.csv'),
              [dict(r['counts'], image_id=r['image_id']) for r in records],
              ['image_id'] + list(records[0]['counts']))
    write_csv(os.path.join(metrics_dir, alias + '_full_metrics.csv'), [overall], list(overall))
    write_csv(os.path.join(metrics_dir, alias + '_per_class_errors.csv'),
              per_class_rows, list(per_class_rows[0]))
    write_csv(os.path.join(metrics_dir, alias + '_confusion_matrix.csv'),
              [dict(confusion[name], gt_class=name) for name in core.CLASSES],
              ['gt_class'] + list(core.CLASSES))
    write_csv(os.path.join(metrics_dir, alias + '_strata.csv'),
              [dict(strata[key], group=key) for key in sorted(strata)],
              ['group'] + sorted(set().union(*(set(x) for x in strata.values()))))
    write_csv(os.path.join(metrics_dir, alias + '_per_size_metrics.csv'),
              per_size_rows, list(per_size_rows[0]))

    selected = core.select_case_records(records, 32)
    summary['representative_cases'] = []
    for index, record in enumerate(selected, 1):
        name = 'case_%03d' % index
        _draw_case(dataset, record, os.path.join(cases_dir, name))
        summary['representative_cases'].append(dict(
            case=name, image_id=record['image_id'], selected_for=record['selected_for'],
            counts=record['counts'], image_attributes=record['image_attributes']))
    summary['representative_case_count'] = len(selected)
    write_json(os.path.join(metrics_dir, alias + '_error_summary.json'), summary)
    return summary


def _build_datasets(config_file):
    from detection.config import cfg
    from detection.data.build import build_data_loaders
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(['DATASETS.TESTS', repr([name for _, name in DOMAINS])])
    cfg.freeze()
    expected = tuple(name for _, name in DOMAINS)
    if tuple(cfg.DATASETS.TESTS) != expected:
        raise RuntimeError('Config DATASETS.TESTS must be exactly %r, got %r' % (
            expected, tuple(cfg.DATASETS.TESTS)))
    loaders = build_data_loaders(
        list(expected), transforms=cfg.INPUT.TRANSFORMS_TEST,
        is_train=False, distributed=False, num_workers=0)
    if tuple(loader.dataset.dataset_name for loader in loaders) != expected:
        raise RuntimeError('Dataset loader order/name mismatch')
    return cfg, [loader.dataset for loader in loaders]




ERROR_NAMES = {'true_positive': '正确检测', 'false_negative': '纯漏检',
               'class_confusion': '类别混淆', 'localization_error': '定位偏差',
               'duplicate_detection': '重复检测', 'background_fp': '背景误检'}
GROUPS = (('size_small', 'size_large', '小目标与大目标'),
          ('size_medium', 'size_large', '中目标与大目标'),
          ('light_1', 'light_0', '低照度与其他图像'),
          ('contrast_1', 'contrast_0', '低对比度与其他图像'),
          ('dense_1', 'dense_0', '密集与其他图像'),
          ('occluded_1', 'occluded_0', '标注遮挡与无遮挡'),
          ('truncated_1', 'truncated_0', '标注截断与未截断'),
          ('difficult_1', 'difficult_0', '困难与普通标注'))


def percent(value):
    return 'UNAVAILABLE' if value is None else '%.3f%%' % (100 * value)


def paired(left, right, key='fn'):
    denominator = 'predictions' if key == 'duplicate_detection' else 'gt'
    n, m = left[denominator], right[denominator]
    a = float(left[key]) / n if n else None
    b = float(right[key]) / m if m else None
    # Descriptive coverage only. Correlated objects within images preclude
    # interpreting this support flag as statistical significance.
    level = 'UNAVAILABLE' if not n or not m else (
        '样本有限' if min(n, m) < 30 else '描述性对照')
    return '%d/%d (%s) 对 %d/%d (%s)，%s' % (
        left[key], n, percent(a), right[key], m, percent(b), level)


def bottlenecks(summary):
    shares = summary['primary_error_shares']
    suggestions = {
        'false_negative': '源域检查候选覆盖、ROI 得分及尺度分布，再决定是否研究细节保留。',
        'class_confusion': '固定同一 ROI 核对类别分数与增强前后的语义一致性。',
        'localization_error': '比较源域框回归误差和原图边界，核查边缘传播。',
        'duplicate_detection': '优先检查已有候选重叠和抑制记录，图像增强的依据弱。',
        'background_fp': '在晴天源图核查背景纹理响应和分类置信度，先排除漏标。'}
    ordered = sorted(suggestions, key=lambda k: (-summary['primary_error_types'][k], k))
    for kind in ordered[:3]:
        number = summary['primary_error_types'][kind]
        if not number:
            break
        yield '{} {} 次，占错误事件 {}。{}'.format(
            ERROR_NAMES[kind], number, percent(shares[kind]), suggestions[kind])


def report(output, domains, provenance):
    compare = os.path.join(output, 'comparison')
    final = os.path.join(output, 'final_report')
    os.makedirs(compare)
    os.makedirs(final)
    identity = provenance['identity']
    lines = ['# U1 AHDR-only 全量检测错误报告', '',
             'Git \x60%s\x60，A5-0 SHA256 \x60%s\x60，YAML SHA256 \x60%s\x60。' % (
                 provenance['git_sha'], identity['checkpoint_sha256'], identity['config_sha256']),
             '输入 identity，无外置 ASAN，六步 AHDR，残差 0.6，Step6 参考 5，EMA 0.85。'
             '检测输出保留原后处理。VOC IoU=0.50，连续 AP。', '',
             '诊断按置信度优先一对一匹配；混淆与定位各占一个事件，同时记预测类 FP 和真实类 FN。'
             '纯漏检只计剩余 GT。VOC 使用原困难标注和像素闭区间；诊断按原工具连续框计算，'
             '包含数据集返回的所有 GT。FN 率为 FN/GT，FP 率为 FP/预测数。', '',
             '|域|实际 split|图像|GT|预测|TP|FP|FN|Precision|Recall|F1|mAP|mREC|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    full, classes, scales = [], [], []
    for alias, summary in domains.items():
        r = summary['overall']
        domain = provenance['domains'][alias]
        full.append(dict(r, domain=alias))
        lines.append('|%s|%s|%d|%d|%d|%d|%d|%d|%s|' % (
            alias, domain['registration']['split'], r['images'], r['gt'], r['predictions'],
            r['tp'], r['fp'], r['fn'], '|'.join(percent(r[k]) for k in
                                               ('precision', 'recall', 'f1', 'mAP', 'mREC'))))
        for name in core.CLASSES:
            classes.append(dict(summary['per_class'][name], domain=alias))
        for name in ('small', 'medium', 'large'):
            scales.append(dict(summary['per_size'][name], domain=alias))
    for name, rows in [('comparison', full), ('class_comparison', classes),
                       ('scale_comparison', scales)]:
        write_csv(os.path.join(compare, 'fog_night_' + name + '.csv'), rows, list(rows[0]))

    for alias, summary in domains.items():
        lines.extend(['', '## ' + alias.title(), '',
                      '|类别|GT|预测|TP|FP|FN|AP|VOC Recall|Precision|Recall|F1|FN率|FP率|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for cls in core.CLASSES:
            row = summary['per_class'][cls]
            lines.append('|%s|%d|%d|%d|%d|%d|%s|' % (
                cls, row['gt'], row['predictions'], row['tp'], row['fp'], row['fn'],
                '|'.join(percent(row[key]) for key in
                         ('ap', 'voc_recall', 'precision', 'recall', 'f1', 'fn_rate', 'fp_rate'))))
        counts = summary['primary_error_types']
        totals = summary['overall']
        lines.append('错误总量中直接漏检 %d，错类 %d，定位偏差 %d。'
                     '同类保留低分框线索 %d 个。三者共同构成 %d 个 FN。' % (
                         counts['false_negative'], counts['class_confusion'],
                         counts['localization_error'], summary['auxiliary_attributes']['low_confidence_miss'],
                         totals['fn']))
        lines.append('低亮度图片 %d/%d，低对比度图片 %d/%d；GT 困难标记 %d 个。' % (
            totals['low_light_proxy_images'], totals['images'], totals['low_contrast_proxy_images'],
            totals['images'], totals['difficult_gt_count']))
        lines.append('尺寸按 GT 面积占原图面积分组：小 <1%，中 1% 至不足 5%，大 ≥5%。')
        lines.extend(['', '### 互斥事件（含 TP 的事件总数为分母）', ''])
        for key, label in ERROR_NAMES.items():
            lines.append('- %s [%s] %d / %d，%s' % (
                label, key, counts[key], sum(counts.values()),
                percent(_safe_rate(counts[key], sum(counts.values())))))
        lines.extend(['', '### 各类最常见错误与对照', ''])
        for name in core.CLASSES:
            row = summary['per_class'][name]
            others = dict((k, summary['overall'][k] - row[k]) for k in ('gt', 'fn', 'predictions', 'fp'))
            top = max(('pure_fn', 'class_confusion_fn', 'localization_fn', 'duplicate_fp',
                       'background_fp', 'class_confusion_fp', 'localization_fp'), key=row.get)
            lines.append('- %s：%s。FN 对其余类 %s；FP 对其余类 %s。' % (
                name, ('%s=%d' % (top, row[top]) if row[top] else '无错误'),
                paired(row, others), paired(row, others, 'fp')))
        lines.extend(['', '### 目标尺度、外观与场景分层', '',
                      '亮度均值 <60，灰度 P90−P10 <40，密集场景 GT≥5。'
                      '每行依次列出本组与对照组的事件数、分母和比率。'
                      'UNAVAILABLE 表示缺失、未可靠对齐或分母为空。', ''])
        groups = summary['strata']
        for one, zero, title in GROUPS:
            a, b = groups[one], groups[zero]
            lines.append('- %s：FN %s；定位 %s；混淆 %s。' % (
                title, paired(a, b), paired(a, b, 'localization_error'), paired(a, b, 'class_confusion')))
            if one.startswith(('light', 'contrast', 'dense')):
                lines.append('  覆盖 %d / %d 张图；重复检测占预测比例 %s。' %
                             (a['images'], b['images'], paired(a, b, 'duplicate_detection')))
        for size in ('small', 'medium', 'large'):
            group = groups['size_' + size]
            lines.append('- %s：GT %d，FN %d，定位 %d，混淆 %d。' % (
                size, group['gt'], group['fn'], group['localization_error'], group['class_confusion']))
        lines.extend(['', '### 典型错误（按错误类型轮转，最多 32 张）', ''])
        lines.append('可核验 XML 属性：%s。' % json.dumps(summary['attributes_status'], sort_keys=True))
        for case in summary['representative_cases']:
            rel = '../{0}/{0}_32_cases/{1}'.format(alias, case['case'])
            desc = '，'.join('%s %d' % (label, case['counts'].get('tp' if key == 'true_positive' else key))
                            for key, label in ERROR_NAMES.items() if case['counts'].get('tp' if key == 'true_positive' else key))
            lines.append('- %s（%s）：%s。[叠加图](%s/overlay.png) · [详情](%s/error.json)' %
                         (case['image_id'], case['selected_for'], desc, rel, rel))
    fog, night = domains['fog'], domains['night']
    lines.extend(['', '## Fog 与 Night 的差异', '',
                  'Fog − Night mAP：%+.3f 个百分点。以下顺序均为 Fog 对 Night。' %
                  (100 * (fog['overall']['mAP'] - night['overall']['mAP'])), ''])
    for cls in core.CLASSES:
        a, b = fog['per_class'][cls], night['per_class'][cls]
        lines.append('- %s：AP %s / %s；FN %s；FP %s。' % (
            cls, percent(a['ap']), percent(b['ap']), paired(a, b), paired(a, b, 'fp')))
    for key, label in [('fn', '漏检'), ('fp', '误检'), ('class_confusion', '混淆'),
                       ('localization_error', '定位'), ('duplicate_detection', '重复检测')]:
        denom = 'predictions' if key in ('fp', 'duplicate_detection') else 'gt'
        left, right = (dict(s['overall'], **s['primary_error_types']) for s in (fog, night))
        lines.append('- %s：%s' % (label, paired(left, right, key)))
    lines.extend(['', '## 两域合计前三项错误及研究建议', ''])
    combined = {k: sum(x['primary_error_types'][k] for x in domains.values()) for k in ERROR_TYPES}
    total = sum(combined.values()) - combined['true_positive']
    shares = {k: _safe_rate(n, total) for k, n in combined.items()}
    for item in bottlenecks(dict(primary_error_types=combined, primary_error_shares=shares)):
        lines.append('- ' + item)
    if not total:
        lines.append('无错误事件，无法识别瓶颈。')
    lines.extend(['', '### AHDR 后续验证优先级', ''])
    for first, other, topic in [('size_small', 'size_large', '小目标细节'),
                                ('contrast_1', 'contrast_0', '低对比度区域'),
                                ('light_1', 'light_0', '弱光区域')]:
        available = []
        for name, domain in domains.items():
            left, right = domain['strata'][first], domain['strata'][other]
            if min(left['gt'], right['gt']) >= 30:
                available.append((name, left['fn_rate'] - right['fn_rate']))
        status = ('优先在源域验证' if len(available) == 2 and all(d > 0 for _, d in available)
                  else '样本不足或方向不一致，暂不优先')
        lines.append('- %s：%s。组间 FN 差（百分点）%s。' % (
            topic, status, '，'.join('%s %+.2f' % (n, 100 * d) for n, d in available) or 'UNAVAILABLE'))
    lines.extend(['', '### 证据限制', '',
                  '所有分层均为描述性关联，30 个分母单位只用于标记稀疏组。'
                  '场景内目标相关，照度、尺度和遮挡可能共同变化。'
                  '仅有后处理保留框，无法重建被 NMS 或分数过滤的候选。'
                  '典型图不能用于估计发生率。上述研究建议须在源域独立验证，不据此调整目标域参数。'])
    lines.extend(['', '### 可解释范围', '',
                  '每图保留的低置信同类框仅作复核线索，详见同类候选字段。'
                  '亮度与对比度是全图代理，不能表示目标内部光照或天气的因果效应。'
                  '高定位错误率可在源域验证轮廓保持。类别混淆需对照同一 ROI 的分类响应。'
                  '重复框、背景与采样问题需分别核查，增强本身不保证消除这些错误。'])
    with open(os.path.join(final, 'final_error_analysis_report.md'), 'x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')


def main():
    import evaluate_u3_a2_baseline_full as u1
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir', 'manifest', 'config-file', 'checkpoint'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root = args.run_dir
    with open(args.manifest) as stream:
        identity = json.load(stream)
    u1.verify_identity(identity, args.checkpoint, args.config_file)
    with open(os.path.join(root, 'provenance.json')) as stream:
        provenance = json.load(stream)
    with open(os.path.join(root, 'checkpoint_audit.json')) as stream:
        audit = json.load(stream)
    if (provenance['checkpoint_audit_sha256'] != sha256_file(os.path.join(root, 'checkpoint_audit.json'))
            or audit['identity'] != identity or audit['asan_loaded'] is not False
            or provenance['manifest_sha256'] != sha256_file(args.manifest)
            or provenance['git_sha'] != subprocess.check_output(
                ['git', 'rev-parse', 'HEAD']).decode('ascii').strip()):
        raise RuntimeError('Unverified U1 lineage')
    u1.verify_cache(root, provenance, identity)
    # Exclusive lock also prevents a second CPU worker from overwriting partial results.
    with open(os.path.join(root, 'analysis.log'), 'x', encoding='utf8') as stream:
        from detection.data.build import DATASETS
        _, datasets = _build_datasets(args.config_file)
        summaries = {}
        for (alias, name), dataset in zip(DOMAINS, datasets):
            meta = provenance['domains'][alias]
            if (DATASETS[name] != meta['registration']
                    or core.ids_digest(dataset.ids) != meta['ids_sha256']):
                raise RuntimeError('Dataset registration or split IDs changed')
            path = os.path.join(root, 'predictions', 'u1_' + name + '_predictions.pkl')
            data = analyze_domain(alias, name, dataset, path, DATASETS[name]['root'],
                                  root, .5, 60., 40.)
            official = meta['voc']
            for key in ('images', 'mAP', 'mREC'):
                if abs(data['overall'][key] - official[key]) > 1e-10:
                    raise RuntimeError('Project VOC parity failed: ' + key)
            for cls in core.CLASSES:
                for field, key in [('AP', 'ap'), ('Recall', 'voc_recall')]:
                    a, b = official['per_class'][cls][field], data['per_class'][cls][key]
                    if a != b and (a is None or b is None or abs(a - b) > 1e-10):
                        raise RuntimeError('Class VOC mismatch: ' + cls)
            summaries[alias] = data
            stream.write(json.dumps(data['overall'], sort_keys=True) + '\n')
            stream.flush()
        u1.verify_cache(root, provenance, identity)
        u1.verify_identity(identity, args.checkpoint, args.config_file)
        report(root, summaries, provenance)
        write_json(os.path.join(root, 'analysis_complete.json'),
                   dict(status='FULL_VOC_PARITY', images={
                       alias: summary['images'] for alias, summary in summaries.items()}))


if __name__ == '__main__':
    main()
