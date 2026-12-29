"""Analyze complete U3-A2 Baseline prediction dumps for Fog and Night."""
from __future__ import division

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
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
    with open(path, 'w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows, fields):
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, 'w') as stream:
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


def _xml_attributes(root, image_id, object_count):
    path = os.path.join(root, 'Annotations', str(image_id) + '.xml')
    if not os.path.isfile(path):
        return None, path
    try:
        objects = ET.parse(path).getroot().findall('object')
        if len(objects) != object_count:
            return None, path
        values = []
        for obj in objects:
            occ = obj.findtext('occluded')
            trunc = obj.findtext('truncated')
            difficult = obj.findtext('difficult')
            values.append({
                'occluded': None if occ is None else bool(int(float(occ))),
                'truncated': None if trunc is None else bool(int(float(trunc))),
                'difficult': None if difficult is None else bool(int(float(difficult))),
            })
        return values, path
    except (IOError, ValueError, ET.ParseError):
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
        return str(names[label])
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
    original.save(os.path.join(output_dir, 'original.png'))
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
    legend_y = min(20, max(0, original.size[1] - 1))
    for image, draw, legend in (
            (gt_only, gt_draw, 'GT TP: green | GT FN/error: yellow'),
            (pred_only, pred_draw, 'TP prediction: blue | FP prediction: red'),
            (overlay, overlay_draw,
             'GT TP: green | GT FN/error: yellow | TP prediction: blue | FP: red')):
        draw.rectangle((0, 0, image.size[0], legend_y + 18), fill=(0, 0, 0))
        draw.text((4, 3), legend, fill=(255, 255, 255))
    gt_only.save(os.path.join(output_dir, 'gt.png'))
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
    predictions = _load_predictions(prediction_path)
    raw_ids = list(dataset.ids)
    dataset_ids = [str(value) for value in raw_ids]
    raw_id_by_string = dict((str(value), value) for value in raw_ids)
    if len(dataset_ids) != len(set(dataset_ids)):
        raise RuntimeError('Dataset contains duplicate image IDs: ' + dataset_name)
    prediction_ids = list(predictions.keys())
    missing = sorted(set(dataset_ids) - set(prediction_ids))
    extra = sorted(set(prediction_ids) - set(dataset_ids))
    if missing or extra:
        raise RuntimeError(
            'Prediction coverage mismatch %s: missing=%d extra=%d first_missing=%s first_extra=%s'
            % (dataset_name, len(missing), len(extra),
               missing[:3], extra[:3]))
    # Preserve the prediction dictionary insertion order used by the original
    # VOC evaluator, including deterministic tie ordering across images.
    ids = prediction_ids
    if len(ids) != len(dataset):
        raise RuntimeError('Full prediction count differs from dataset length')

    domain_dir = os.path.join(output_root, alias)
    metrics_dir = os.path.join(domain_dir, 'metrics')
    predictions_dir = os.path.join(domain_dir, 'predictions')
    error_images_dir = os.path.join(domain_dir, 'error_images')
    reports_dir = os.path.join(domain_dir, 'reports')
    cases_dir = os.path.join(domain_dir, alias + '_32_cases')
    for directory in (metrics_dir, predictions_dir, error_images_dir,
                      reports_dir, cases_dir):
        os.makedirs(directory)
    shutil.copy2(prediction_path, os.path.join(
        predictions_dir, os.path.basename(prediction_path)))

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
        image_attr = _image_attributes(
            image_path, low_light_threshold, low_contrast_threshold)
        low_light_images += int(image_attr['low_light_proxy'])
        low_contrast_images += int(image_attr['low_contrast_proxy'])
        object_attrs, xml_path = _xml_attributes(root, image_id, len(gt_boxes))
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

        gt_sizes = [core.size_name(box, image_width, image_height)
                    for box in gt_boxes]
        pred_sizes = [core.size_name(box, image_width, image_height)
                      for box in pred_boxes]
        image_events = []
        for event in events:
            item = dict(event)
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
    observed_class_ids = set(
        int(value) for labels in gt_labels_all + pred_labels_all
        for value in labels.tolist()
        if 0 <= int(value) < len(dataset.CLASSES))
    active_class_ids = set(
        class_id for class_id in range(0, len(dataset.CLASSES))
        if (not hasattr(dataset, 'IS_USE')
            or class_id >= len(dataset.IS_USE)
            or bool(dataset.IS_USE[class_id])))
    class_ids = sorted(observed_class_ids | active_class_ids)
    class_names = dict((class_id, _class_name(dataset, class_id))
                       for class_id in class_ids)
    ap_by_name = {}
    for class_id, name in class_names.items():
        value = ap_values[class_id] if class_id < len(ap_values) else np.nan
        ap_by_name[name] = (
            None if value is None or not np.isfinite(float(value))
            else float(value))

    totals = core.counts_from_events(overall_events)
    if totals['gt'] != total_gt or totals['predictions'] != total_predictions:
        raise RuntimeError('Full-set event totals disagree with dataset/prediction counts')
    rates = core.prf(totals['tp'], totals['fp'], totals['fn'])
    overall = dict(totals)
    overall.update(rates)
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
        row.update(core.prf(item['tp'], item['fp'], item['fn']))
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
        per_class_rows.append(row)

    per_size_rows = []
    for name in ('small', 'medium', 'large'):
        item = per_size[name]
        row = dict(size=name, gt=item['gt'], tp=item['tp'],
                   fp=item['fp'], fn=item['fn'])
        row.update(core.prf(item['tp'], item['fp'], item['fn']))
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

    full_rows = [dict(scope='overall', class_name='', size='',
                      gt=overall['gt'], predictions=overall['predictions'],
                      tp=overall['tp'], fp=overall['fp'], fn=overall['fn'],
                      precision=overall['precision'], recall=overall['recall'],
                      f1=overall['f1'], ap=overall['mAP'])]
    for row in per_class_rows:
        full_rows.append(dict(scope='class', class_name=row['class_name'],
                              size='', gt=row['gt'], predictions='',
                              tp=row['tp'], fp=row['fp'], fn=row['fn'],
                              precision=row['precision'], recall=row['recall'],
                              f1=row['f1'], ap=row['ap']))
    for row in per_size_rows:
        full_rows.append(dict(scope='size', class_name='', size=row['size'],
                              gt=row['gt'], predictions='', tp=row['tp'],
                              fp=row['fp'], fn=row['fn'],
                              precision=row['precision'], recall=row['recall'],
                              f1=row['f1'], ap=''))

    scene_strata = {}
    for attribute, getter in (
            ('low_light', lambda record: record['image_attributes']['low_light_proxy']),
            ('low_contrast', lambda record: record['image_attributes']['low_contrast_proxy']),
            ('dense_scene', lambda record: record['dense_scene_heuristic'])):
        for state in (True, False):
            key = attribute + ('_yes' if state else '_no')
            group = [record for record in records if bool(getter(record)) == state]
            gt_count = sum(len(record['gt_boxes']) for record in group)
            fn_count = sum(
                1 for record in group for event in record['events']
                if event['type'] in (
                    'false_negative', 'class_confusion',
                    'localization_error'))
            scene_strata[key] = {
                'images': len(group), 'gt': gt_count, 'fn': fn_count,
                'fn_rate': _safe_rate(fn_count, gt_count),
            }
    occlusion_strata = {}
    for state in (True, False):
        group_gt = 0
        group_fn = 0
        for record in records:
            for gt_index, obj in enumerate(record['gt_objects']):
                attrs = obj.get('attributes')
                if attrs is None or attrs.get('occluded') is None:
                    continue
                if bool(attrs.get('occluded')) != state:
                    continue
                group_gt += 1
                event = next((item for item in record['events']
                              if item.get('gt_index') == gt_index), None)
                if event is not None and event['type'] in (
                        'false_negative', 'class_confusion',
                        'localization_error'):
                    group_fn += 1
        occlusion_strata['occluded' if state else 'not_occluded'] = {
            'gt': group_gt, 'fn': group_fn,
            'fn_rate': _safe_rate(group_fn, group_gt),
        }
    primary_error_total = sum(
        1 for event in overall_events
        if event['type'] in (
            'false_negative', 'background_fp', 'class_confusion',
            'duplicate_detection', 'localization_error'))
    primary_error_shares = dict(
        (name, _safe_rate(
            sum(1 for event in overall_events if event['type'] == name),
            primary_error_total))
        for name in ('false_negative', 'background_fp', 'class_confusion',
                     'duplicate_detection', 'localization_error'))
    summary = {
        'domain': alias, 'dataset_name': dataset_name,
        'images': len(ids), 'gt_objects': total_gt,
        'predictions': total_predictions, 'overall': overall,
        'per_class': dict((row['class_name'], row) for row in per_class_rows),
        'per_size': dict((row['size'], row) for row in per_size_rows),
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
    write_json(os.path.join(metrics_dir, alias + '_error_summary.json'), summary)
    write_csv(os.path.join(metrics_dir, alias + '_full_metrics.csv'), full_rows,
              ('scope', 'class_name', 'size', 'gt', 'predictions', 'tp',
               'fp', 'fn', 'precision', 'recall', 'f1', 'ap'))
    write_csv(os.path.join(metrics_dir, alias + '_per_class_errors.csv'),
              per_class_rows,
              ('class_id', 'class_name', 'is_use', 'gt', 'tp', 'fp', 'fn', 'precision',
               'recall', 'f1', 'ap', 'class_confusion_fp',
               'class_confusion_fn', 'localization_fp', 'localization_fn',
               'duplicate_fp', 'background_fp'))
    write_csv(os.path.join(metrics_dir, alias + '_per_size_metrics.csv'),
              per_size_rows,
              ('size', 'gt', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1'))

    selected = core.select_case_records(records, 32)
    if len(ids) >= 32 and len(selected) != 32:
        raise RuntimeError('Expected exactly 32 unique representative images')
    for index, record in enumerate(selected, 1):
        case_path = os.path.join(cases_dir, '%02d_%s' % (
            index, os.path.splitext(os.path.basename(record['file_name']))[0]))
        _draw_case(dataset, record, case_path)
        shutil.copy2(
            os.path.join(case_path, 'overlay.png'),
            os.path.join(error_images_dir, '%02d_%s_overlay.png' % (
                index, os.path.splitext(os.path.basename(record['file_name']))[0])))
    summary['representative_cases'] = [
        {'rank': index, 'image_id': record['image_id'],
         'events': [event['type'] for event in record['events']]}
        for index, record in enumerate(selected, 1)]
    summary['representative_case_count'] = len(selected)
    write_json(os.path.join(metrics_dir, alias + '_error_summary.json'), summary)

    report_lines = [
        '# %s Baseline error analysis' % alias.title(), '',
        '- Images: %d' % overall['images'],
        '- GT objects: %d' % overall['gt'],
        '- Predictions: %d' % overall['predictions'],
        '- TP / FP / FN: %d / %d / %d' % (
            overall['tp'], overall['fp'], overall['fn']),
        '- Precision / Recall / F1: %.4f / %.4f / %.4f' % (
            overall['precision'], overall['recall'], overall['f1']),
        '- VOC mAP: %.4f' % overall['mAP'],
        '', '## Primary mutually exclusive errors', '',
    ]
    for name in ('class_confusion', 'localization_error', 'false_negative',
                 'duplicate_detection', 'background_fp'):
        report_lines.append('- %s: %d' % (
            name, summary['primary_error_types'][name]))
    report_lines.extend(['', '## Per-class', '',
                         '| Class | GT | TP | FP | FN | Precision | Recall | F1 | AP |',
                         '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for row in per_class_rows:
        row_text = dict(row)
        row_text['ap'] = 'N/A' if row['ap'] is None else '%.3f' % row['ap']
        report_lines.append(
            '| {class_name} | {gt} | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {ap} |'.format(**row_text))
    report_lines.extend([
        '', '## Scale', '',
        '| Size | GT | TP | FP | FN | Precision | Recall | F1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in per_size_rows:
        report_lines.append(
            '| {size} | {gt} | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | {f1:.3f} |'.format(**row))
    report_lines.extend([
        '', '## Image attributes and limitations', '',
        '- Low-light proxy images: %d (mean grayscale luminance < %.1f).' % (
            low_light_images, low_light_threshold),
        '- Low-contrast proxy images: %d (P90-P10 grayscale < %.1f).' % (
            low_contrast_images, low_contrast_threshold),
        '- Occlusion XML attributes available: %s.' % occlusion_available,
        '- Dense-scene heuristic: at least five annotated objects in one image.',
        '- Attribute counts are diagnostic associations, not causal estimates.',
        '', '## Representative cases', '',
        '- Saved %d deterministic cases under %s.' % (len(selected), cases_dir),
    ])
    with open(os.path.join(reports_dir, alias + '_report.md'), 'w') as stream:
        stream.write('\n'.join(report_lines) + '\n')

    return summary


def _build_datasets(config_file):
    from detection.config import cfg
    from detection.data.build import build_data_loaders
    cfg.merge_from_file(config_file)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--fog-predictions', required=True)
    parser.add_argument('--night-predictions', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--low-confidence-threshold', type=float, default=0.5)
    parser.add_argument('--low-light-threshold', type=float, default=60.0)
    parser.add_argument('--low-contrast-threshold', type=float, default=40.0)
    args = parser.parse_args()
    if not (0.0 <= args.low_confidence_threshold <= 1.0):
        raise ValueError('low-confidence threshold must be in [0,1]')
    if not os.path.isdir(args.output):
        os.makedirs(args.output)
    if os.path.exists(os.path.join(args.output, 'final_report')):
        raise RuntimeError('Output already contains a completed analysis')
    cfg, datasets = _build_datasets(args.config_file)
    summaries = {}
    roots = {
        name: __import__('detection.data.build', fromlist=['DATASETS']).DATASETS[name]['root']
        for _, name in DOMAINS
    }
    for (alias, dataset_name), dataset, prediction_path in zip(
            DOMAINS, datasets,
            (args.fog_predictions, args.night_predictions)):
        if not os.path.isfile(prediction_path):
            raise IOError('Missing prediction dump: ' + prediction_path)
        summaries[alias] = analyze_domain(
            alias, dataset_name, dataset, prediction_path, roots[dataset_name],
            args.output, args.low_confidence_threshold,
            args.low_light_threshold, args.low_contrast_threshold)

    comparison_dir = os.path.join(args.output, 'comparison')
    final_dir = os.path.join(args.output, 'final_report')
    os.makedirs(comparison_dir)
    os.makedirs(final_dir)
    comparison = {
        'fog': summaries['fog']['overall'],
        'night': summaries['night']['overall'],
        'primary_error_types': {
            'fog': summaries['fog']['primary_error_types'],
            'night': summaries['night']['primary_error_types'],
        },
        'primary_error_shares': {
            'fog': summaries['fog']['primary_error_shares'],
            'night': summaries['night']['primary_error_shares'],
        },
        'per_size': {
            'fog': summaries['fog']['per_size'],
            'night': summaries['night']['per_size'],
        },
        'per_class': {},
    }
    class_names = sorted(
        set(summaries['fog']['per_class']) |
        set(summaries['night']['per_class']))
    for name in class_names:
        fog = summaries['fog']['per_class'].get(name, {})
        night = summaries['night']['per_class'].get(name, {})
        comparison['per_class'][name] = {
            'fog': fog, 'night': night,
            'ap_delta_fog_minus_night': (
                None if fog.get('ap') is None or night.get('ap') is None
                else fog['ap'] - night['ap']),
            'recall_delta_fog_minus_night': (
                fog.get('recall', 0.0) - night.get('recall', 0.0)),
            'fn_delta_fog_minus_night': (
                fog.get('fn', 0) - night.get('fn', 0)),
            'fp_delta_fog_minus_night': (
                fog.get('fp', 0) - night.get('fp', 0)),
        }
    write_json(os.path.join(comparison_dir, 'fog_night_comparison.json'),
               comparison)
    comparison_rows = []
    for name in class_names:
        item = comparison['per_class'][name]
        comparison_rows.append({
            'class_name': name,
            'fog_ap': item['fog'].get('ap'),
            'night_ap': item['night'].get('ap'),
            'fog_recall': item['fog'].get('recall'),
            'night_recall': item['night'].get('recall'),
            'fog_fn': item['fog'].get('fn'),
            'night_fn': item['night'].get('fn'),
            'fog_fp': item['fog'].get('fp'),
            'night_fp': item['night'].get('fp'),
        })
    write_csv(os.path.join(comparison_dir, 'fog_night_comparison.csv'),
              comparison_rows,
              ('class_name', 'fog_ap', 'night_ap', 'fog_recall',
               'night_recall', 'fog_fn', 'night_fn', 'fog_fp', 'night_fp'))
    scale_rows = []
    for size_name in ('small', 'medium', 'large'):
        fog_size = summaries['fog']['per_size'][size_name]
        night_size = summaries['night']['per_size'][size_name]
        scale_rows.append({
            'size': size_name,
            'fog_gt': fog_size['gt'], 'night_gt': night_size['gt'],
            'fog_tp': fog_size['tp'], 'night_tp': night_size['tp'],
            'fog_fp': fog_size['fp'], 'night_fp': night_size['fp'],
            'fog_fn': fog_size['fn'], 'night_fn': night_size['fn'],
            'fog_recall': fog_size['recall'],
            'night_recall': night_size['recall'],
            'recall_delta_fog_minus_night': (
                fog_size['recall'] - night_size['recall']),
        })
    write_csv(os.path.join(comparison_dir, 'fog_night_scale_comparison.csv'),
              scale_rows,
              ('size', 'fog_gt', 'night_gt', 'fog_tp', 'night_tp',
               'fog_fp', 'night_fp', 'fog_fn', 'night_fn',
               'fog_recall', 'night_recall',
               'recall_delta_fog_minus_night'))

    report = [
        '# U3-A2 Baseline 全量检测错误分析', '',
        '本报告只描述当前 Baseline 在完整 Fog/Night 测试集上的统计结果。',
        '没有进行模型训练或频率调制比较。', '',
        '## Overall', '',
        '| Domain | Images | GT | Predictions | TP | FP | FN | Precision | Recall | F1 | mAP |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for alias in ('fog', 'night'):
        item = summaries[alias]['overall']
        report.append(
            '| %s | %d | %d | %d | %d | %d | %d | %.4f | %.4f | %.4f | %.4f |' % (
                alias, item['images'], item['gt'], item['predictions'],
                item['tp'], item['fp'], item['fn'], item['precision'],
                item['recall'], item['f1'], item['mAP']))
    report.extend(['', '## Primary error counts', '',
                   '| Domain | Class confusion | Localization | FN | Duplicate | Background FP |',
                   '|---|---:|---:|---:|---:|---:|'])
    for alias in ('fog', 'night'):
        item = summaries[alias]['primary_error_types']
        report.append('| %s | %d | %d | %d | %d | %d |' % (
            alias, item['class_confusion'], item['localization_error'],
            item['false_negative'], item['duplicate_detection'],
            item['background_fp']))
    report.extend([
        '', '## Class-level comparison', '',
        '| Class | Fog AP | Night AP | Fog Recall | Night Recall | Fog FN | Night FN | Fog FP | Night FP |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name in class_names:
        item = comparison['per_class'][name]
        report.append('| %s | %s | %s | %.3f | %.3f | %d | %d | %d | %d |' % (
            name,
            'N/A' if item['fog'].get('ap') is None else '%.3f' % item['fog']['ap'],
            'N/A' if item['night'].get('ap') is None else '%.3f' % item['night']['ap'],
            item['fog'].get('recall', 0.0), item['night'].get('recall', 0.0),
            item['fog'].get('fn', 0), item['night'].get('fn', 0),
            item['fog'].get('fp', 0), item['night'].get('fp', 0)))
    fog_overall = summaries['fog']['overall']
    night_overall = summaries['night']['overall']
    report.extend([
        '', '## Fog minus Night overall deltas', '',
        '- mAP: %+.4f.' % (fog_overall['mAP'] - night_overall['mAP']),
        '- Precision: %+.4f.' % (fog_overall['precision'] - night_overall['precision']),
        '- Recall: %+.4f.' % (fog_overall['recall'] - night_overall['recall']),
        '- F1: %+.4f.' % (fog_overall['f1'] - night_overall['f1']),
        '',
    ])
    report.extend([
        '', '## Primary error shares (share of all non-TP primary events)', '',
        '| Domain | Error | Count | Share |',
        '|---|---|---:|---:|'])
    for alias in ('fog', 'night'):
        summary = summaries[alias]
        for name in ('false_negative', 'background_fp', 'class_confusion',
                     'duplicate_detection', 'localization_error'):
            report.append('| %s | %s | %d | %.3f |' % (
                alias, name, summary['primary_error_types'][name],
                summary['primary_error_shares'][name]))
    report.extend(['', '## Main findings from full-set counts', ''])
    for alias in ('fog', 'night'):
        item = summaries[alias]
        primary = item['primary_error_types']
        dominant = sorted(primary.items(), key=lambda pair: (-pair[1], pair[0]))[0]
        weak_recall = sorted(
            (row for row in item['per_class'].values() if row['gt'] > 0),
            key=lambda row: (row['recall'], row['class_name']))[:3]
        high_fn = sorted(
            item['per_class'].values(),
            key=lambda row: (-row['fn'], row['class_name']))[:3]
        hard_scale = sorted(
            (row for row in item['per_size'].values() if row['gt'] > 0),
            key=lambda row: (row['recall'], row['size']))
        report.append('### %s' % alias.title())
        report.append('- Dominant primary error: %s (%d).' % dominant)
        report.append('- Lowest-recall classes: %s.' % (
            ', '.join('%s %.3f' % (row['class_name'], row['recall'])
                      for row in weak_recall) or 'unavailable'))
        report.append('- Largest FN classes: %s.' % (
            ', '.join('%s %d' % (row['class_name'], row['fn'])
                      for row in high_fn) or 'unavailable'))
        report.append('- Hardest scale by object-level recall: %s.' % (
            '%s %.3f' % (hard_scale[0]['size'], hard_scale[0]['recall'])
            if hard_scale else 'unavailable'))
        strata = item['scene_strata']
        report.append('- Low-light proxy FN rate: %.3f (GT=%d, FN=%d); other images: %.3f (GT=%d, FN=%d).' % (
            strata['low_light_yes']['fn_rate'], strata['low_light_yes']['gt'],
            strata['low_light_yes']['fn'], strata['low_light_no']['fn_rate'],
            strata['low_light_no']['gt'], strata['low_light_no']['fn']))
        report.append('- Low-contrast proxy FN rate: %.3f (GT=%d, FN=%d); other images: %.3f (GT=%d, FN=%d).' % (
            strata['low_contrast_yes']['fn_rate'], strata['low_contrast_yes']['gt'],
            strata['low_contrast_yes']['fn'], strata['low_contrast_no']['fn_rate'],
            strata['low_contrast_no']['gt'], strata['low_contrast_no']['fn']))
        occ = item['occlusion_strata']
        occlusion_ok = item['occlusion_annotation_available']
        report.append('- Occluded GT FN rate: %s; non-occluded GT FN rate: %s.' % (
            ('%.3f (GT=%d)' % (occ['occluded']['fn_rate'], occ['occluded']['gt']))
            if occlusion_ok and occ['occluded']['gt'] else 'UNAVAILABLE',
            ('%.3f (GT=%d)' % (occ['not_occluded']['fn_rate'], occ['not_occluded']['gt']))
            if occlusion_ok and occ['not_occluded']['gt'] else 'UNAVAILABLE'))
        auxiliary = item['auxiliary_attributes']
        report.append('- Auxiliary misses: low-confidence=%d, small=%d, occlusion=%d, dense-scene=%d.' % (
            auxiliary['low_confidence_miss'], auxiliary['small_object_miss'],
            auxiliary['occlusion_miss'], auxiliary['dense_scene_miss']))
        report.append('')
    report.extend([
        '## Evidence limits', '',
        '- Fog and Night statistics use every dataset image; the 32 cases per domain are visualization-only.',
        '- AP comes directly from the repository VOC evaluator with IoU=0.50 and use_07_metric=False.',
        '- Low-light and low-contrast are image luminance proxies and cannot establish causality.',
        '- Occlusion statistics are only available when XML occluded flags align one-to-one with dataset GT objects.',
        '- Low-confidence misses are observable only for candidates retained by the detector postprocessor.',
        '- Error-count rankings identify where errors accumulate; they do not establish a model-mechanism cause.',
        '- Targeted optimization priorities must be selected after reviewing the per-image JSON and case images.',
    ])
    final_path = os.path.join(final_dir, 'final_error_analysis_report.md')
    with open(final_path, 'w') as stream:
        stream.write('\n'.join(report) + '\n')
    shutil.copy2(final_path, os.path.join(
        args.output, 'final_error_analysis_report.md'))

    provenance = {
        'config_file': os.path.abspath(args.config_file),
        'config_sha256': sha256_file(args.config_file),
        'git_sha': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD']).decode('ascii').strip(),
        'domains': {
            alias: {
                'dataset_name': dataset_name,
                'images': summaries[alias]['images'],
                'prediction_file': os.path.abspath(path),
                'prediction_sha256': sha256_file(path),
            }
            for (alias, dataset_name), path in zip(
                DOMAINS, (args.fog_predictions, args.night_predictions))
        },
        'matching': {
            'iou': 0.5, 'localization_iou_low': 0.1,
            'priority': ['true_positive', 'class_confusion',
                         'localization_error', 'false_negative',
                         'duplicate_detection', 'background_fp'],
        },
        'scale_thresholds_relative_to_image_area': {
            'small_lt': core.SIZE_THRESHOLDS[0],
            'medium_lt': core.SIZE_THRESHOLDS[1],
            'large_gte': core.SIZE_THRESHOLDS[1],
        },
        'image_attribute_heuristics': {
            'low_light_mean_gray_lt': args.low_light_threshold,
            'low_contrast_p90_minus_p10_lt': args.low_contrast_threshold,
            'dense_scene_gt_count_ge': 5,
        },
        'scientific_claims': 'DESCRIPTIVE_ONLY',
    }
    write_json(os.path.join(args.output, 'provenance.json'), provenance)
    print(json.dumps({
        'output': os.path.abspath(args.output),
        'fog': summaries['fog']['overall'],
        'night': summaries['night']['overall'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
