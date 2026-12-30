import unittest
import io
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import analyze_u3_a2_baseline_errors as analysis
import evaluate_u3_a2_baseline_full as runner

import numpy as np

import u3_a2_baseline_error_analysis as core


class BaselineErrorAnalysisCoreTest(unittest.TestCase):
    def test_true_positive(self):
        events = core.match_image(
            [[0, 0, 10, 10]], [1], [0.9],
            [[0, 0, 10, 10]], [1])
        self.assertEqual([item['type'] for item in events], ['true_positive'])
        core.assert_accounting(events, 1, 1)

    def test_zero_based_first_dataset_class_is_valid(self):
        events = core.match_image(
            [[0, 0, 10, 10]], [0], [0.9],
            [[0, 0, 10, 10]], [0])
        self.assertEqual(events[0]['type'], 'true_positive')

    def test_false_negative(self):
        events = core.match_image(
            [], [], [], [[0, 0, 10, 10]], [1])
        self.assertEqual([item['type'] for item in events], ['false_negative'])
        core.assert_accounting(events, 1, 0)

    def test_background_false_positive(self):
        events = core.match_image(
            [[30, 30, 40, 40]], [1], [0.8],
            [[0, 0, 10, 10]], [1])
        self.assertEqual([item['type'] for item in events], ['false_negative',
                                                             'background_fp'])
        core.assert_accounting(events, 1, 1)

    def test_class_confusion(self):
        events = core.match_image(
            [[0, 0, 10, 10]], [2], [0.9],
            [[0, 0, 10, 10]], [1])
        self.assertEqual([item['type'] for item in events], ['class_confusion'])
        counts = core.assert_accounting(events, 1, 1)
        self.assertEqual((counts['fp'], counts['fn']), (1, 1))

    def test_duplicate_detection(self):
        events = core.match_image(
            [[0, 0, 10, 10], [0, 0, 10, 10]], [1, 1], [0.9, 0.7],
            [[0, 0, 10, 10]], [1])
        self.assertEqual(
            sorted(item['type'] for item in events),
            ['duplicate_detection', 'true_positive'])
        core.assert_accounting(events, 1, 2)

    def test_localization_error(self):
        events = core.match_image(
            [[5, 0, 15, 10]], [1], [0.9],
            [[0, 0, 10, 10]], [1])
        self.assertEqual([item['type'] for item in events],
                         ['localization_error'])
        core.assert_accounting(events, 1, 1)

    def test_multi_class_matching_is_one_to_one(self):
        events = core.match_image(
            [[0, 0, 10, 10], [20, 0, 30, 10]],
            [1, 2], [0.9, 0.8],
            [[0, 0, 10, 10], [20, 0, 30, 10]], [1, 2])
        self.assertEqual(sum(x['type'] == 'true_positive' for x in events), 2)
        self.assertEqual(len(set(x['pred_index'] for x in events)), 2)

    def test_iou_exact_threshold_is_match(self):
        events = core.match_image(
            [[0, 0, 5, 10]], [1], [0.9],
            [[0, 0, 10, 10]], [1], iou_threshold=0.5)
        self.assertEqual(events[0]['type'], 'true_positive')
        self.assertAlmostEqual(events[0]['iou'], 0.5)

    def test_precision_recall_f1(self):
        result = core.prf(8, 2, 4)
        self.assertAlmostEqual(result['precision'], 0.8)
        self.assertAlmostEqual(result['recall'], 2.0 / 3.0)
        self.assertAlmostEqual(result['f1'], 0.7272727272, places=6)

    def test_event_accounting_is_mutually_exclusive(self):
        events = core.match_image(
            [[0, 0, 10, 10], [0, 0, 10, 10], [30, 30, 40, 40]],
            [1, 1, 2], [0.95, 0.7, 0.6],
            [[0, 0, 10, 10], [50, 50, 60, 60]], [1, 2])
        counts = core.assert_accounting(events, 2, 3)
        self.assertEqual(counts['tp'] + counts['fp'], 3)
        self.assertEqual(counts['tp'] + counts['fn'], 2)
        self.assertEqual(len(events), 4)
        self.assertEqual(
            set(item['type'] for item in events),
            set(['true_positive', 'false_negative',
                 'duplicate_detection', 'background_fp']))

    def test_scale_partition(self):
        self.assertEqual(core.size_name([0, 0, 9, 10], 100, 100)[0], 'small')
        self.assertEqual(core.size_name([0, 0, 20, 20], 100, 100)[0], 'medium')
        self.assertEqual(core.size_name([0, 0, 30, 30], 100, 100)[0], 'large')

    def test_case_selection_is_deterministic_and_unique(self):
        records = [
            {'image_id': 'a', 'events': [{'type': 'false_negative',
                                         'attributes': ['small_object_miss']}]},
            {'image_id': 'b', 'events': [{'type': 'background_fp',
                                         'attributes': []}]},
            {'image_id': 'c', 'events': [{'type': 'class_confusion',
                                         'attributes': []}]},
        ]
        first = core.select_case_records(records, 3)
        second = core.select_case_records(records, 3)
        self.assertEqual([x['image_id'] for x in first],
                         [x['image_id'] for x in second])
        self.assertEqual(len(set(x['image_id'] for x in first)), 3)

    def test_non_finite_values_raise(self):
        with self.assertRaises(ValueError):
            core.match_image(
                [[np.nan, 0, 10, 10]], [1], [0.9],
                [[0, 0, 10, 10]], [1])
        with self.assertRaises(ValueError):
            core.match_image(
                [[0, 0, 10, 10]], [1], [np.inf],
                [[0, 0, 10, 10]], [1])





class FakeBDD:
    CLASSES = core.CLASSES
    IS_USE = [True] * 7
    ids = ['one', 'two', 'three']

    def __len__(self):
        return len(self.ids)

    def get_annotations_by_image_id(self, image_id):
        boxes = [[0, 0, 14, 14], [23, 23, 52, 53]] if image_id == 'one' else []
        return dict(img_info=dict(file_name=image_id + '.jpg', id=image_id),
                    boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    labels=np.arange(len(boxes), dtype=np.int32),
                    difficult=np.zeros(len(boxes), dtype=bool))


class U1FullTest(unittest.TestCase):
    def test_image_ids_classes_and_empty(self):
        core.check_classes(FakeBDD())
        for names in (['one', 'two'], ['one', 'two', 'three', 'extra']):
            with self.assertRaises(RuntimeError):
                core.check_coverage(FakeBDD(), names)
        with self.assertRaises(RuntimeError):
            core.ids_digest(['one', 'one'])
        self.assertEqual(core.assert_accounting(core.match_image([], [], [], [], []), 0, 0)['gt'], 0)
        with self.assertRaises(RuntimeError):
            core.check_classes(SimpleNamespace(CLASSES=('background',) + core.CLASSES))
        self.assertEqual(len(core.CLASSES), 7)
        self.assertEqual(core.CLASSES[0], 'bus')

    def test_identity_and_cache(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, os.path.basename(runner.DEFAULT_CHECKPOINT))
            Path(path).write_bytes(b'synthetic')
            digest = analysis.sha256_file(path)
            ref = dict(baseline='U1_AHDR_ONLY', settings=runner.SETTINGS,
                       checkpoint_sha256=digest, config_sha256=digest)
            runner.verify_identity(ref, path, path)
            for change in (dict(baseline='U0'), dict(checkpoint_sha256='0' * 64),
                           dict(settings={}), dict(config_sha256='')):
                with self.assertRaises(RuntimeError):
                    runner.verify_identity(dict(ref, **change), path, path)
            directory = runner.new_run(root, 'run1')
            with self.assertRaises(OSError):
                runner.new_run(root, 'run1')
            with self.assertRaises(ValueError):
                runner.new_run(root, '../old')
            dumps = Path(directory) / 'predictions'
            dumps.mkdir()
            provenance = dict(identity=ref, status='U1_EVALUATED', domains={})
            for alias, name in analysis.DOMAINS:
                dump = dumps / ('u1_' + name + '_predictions.pkl')
                dump.write_bytes(b'synthetic')
                provenance['domains'][alias] = dict(dataset_name=name, prediction_sha256=digest)
            runner.verify_cache(directory, provenance, ref)
            with self.assertRaises(RuntimeError):
                runner.verify_cache(directory, provenance, dict(ref, checkpoint_sha256='a' * 64))
            dump.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                runner.verify_cache(directory, provenance, ref)

    def test_full_synthetic_pipeline(self):
        # Use the project's VOC code without importing CUDA extensions.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'voc_cpu', 'detection/data/evaluations/voc_eval.py')
        voc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(voc)
        dataset = FakeBDD()
        predictions = dict(one=dict(boxes=[[0, 0, 14, 14], [23, 23, 52, 53]],
                                    labels=[0, 2], scores=[.9, .8]),
                           two=dict(boxes=[[5, 5, 15, 15]], labels=[6], scores=[.4]),
                           three=dict(boxes=[], labels=[], scores=[]))
        with tempfile.TemporaryDirectory() as root, patch.dict(
                sys.modules, {'detection.data.evaluations.voc_eval': voc}):
            base = Path(root)
            for name in dataset.ids:
                Image.new('RGB', (96, 80), (30, 30, 30)).save(str(base / (name + '.jpg')))
            cache = base / 'cache.pkl'
            with cache.open('wb') as stream:
                pickle.dump(predictions, stream)
            summaries, metadata = {}, {}
            for alias, name in analysis.DOMAINS:
                dataset.dataset_name = name
                summaries[alias] = analysis.analyze_domain(
                    alias, name, dataset, str(cache), root, root, .5, 60, 40)
                metadata[alias] = dict(registration=dict(split='train' if alias == 'fog' else 'test'))
                item = summaries[alias]
                self.assertEqual(item['images'], 3)
                self.assertEqual(item['per_class']['bus']['tp'], 1)
                self.assertEqual(item['per_class']['bus']['ap'], 1.)
                self.assertEqual(item['confusion_matrix']['bike']['car'], 1)
                self.assertEqual(item['per_class']['bike']['fn'], 1)
                self.assertEqual(item['per_class']['car']['fp'], 1)
                self.assertEqual(item['overall']['fp'], 2)
                self.assertEqual(item['strata']['occluded_1']['gt'], 0)
                self.assertEqual(item['strata']['size_small']['gt'], 0)
                self.assertEqual(item['representative_case_count'], 2)
                case = base / alias / (alias + '_32_cases') / 'case_001'
                for file in ('original.png', 'gt.png', 'prediction.png', 'overlay.png'):
                    with Image.open(str(case / file)) as image:
                        self.assertEqual(image.size, (96, 80))
                self.assertIn('events', json.loads((case / 'error.json').read_text()))
                folder = base / 'voc'
                folder.mkdir(exist_ok=True)
                with patch('sys.stdout', new=io.StringIO()):
                    formal = voc.voc_evaluation(dataset, predictions, str(folder))
                self.assertAlmostEqual(formal['mAP'], item['overall']['mAP'])
                self.assertAlmostEqual(formal['mREC'], item['overall']['mREC'])
            analysis.report(root, summaries, dict(git_sha='test', domains=metadata,
                            identity=dict(checkpoint_sha256='test', config_sha256='test')))
            path = base / 'final_report' / 'final_error_analysis_report.md'
            self.assertIn('UNAVAILABLE', path.read_text(encoding='utf8'))
            with self.assertRaises(FileExistsError):
                analysis.report(root, summaries, dict())
            for report in summaries.values():
                for row in report['per_class'].values():
                    self.assertEqual(row['tp'] + row['fn'], row['gt'])
                    self.assertEqual(row['tp'] + row['fp'], row['predictions'])
            self.assertEqual(summaries['fog']['strata']['light_1']['images'], 3)
            self.assertEqual(summaries['night']['strata']['contrast_1']['images'], 3)


    def test_xml_requires_verified_objects(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / 'Annotations'
            base.mkdir()
            args = (root, 'example', np.array([[1, 2, 10, 12]]), [0], FakeBDD())
            self.assertIsNone(analysis._xml_attributes(*args)[0])
            xml = ('<annotation><object><name>bus</name><bndbox><xmin>1</xmin><ymin>2</ymin>'
                   '<xmax>10</xmax><ymax>12</ymax></bndbox><occluded>1</occluded>'
                   '<truncated>0</truncated></object></annotation>')
            path = base / 'example.xml'
            path.write_text(xml)
            item = analysis._xml_attributes(*args)[0][0]
            self.assertTrue(item['occluded'])
            self.assertFalse(item['truncated'])
            self.assertIsNone(item['difficult'])
            for bad in (xml.replace('bus', 'truck'), xml.replace('>12<', '>13<'),
                        xml.replace('>1</occluded>', '>2</occluded>'), '<annotation/>'):
                path.write_text(bad)
                self.assertIsNone(analysis._xml_attributes(*args)[0])

    def test_zero_based_g2_capture(self):
        from types import ModuleType
        import eval_u3_a0_detection as g2
        voc = ModuleType('fake_u1_voc')
        voc.eval_detection_voc = lambda **kwargs: dict(
            ap=[.5] * 7, recall=[np.asarray([.8])] * 7)
        voc.voc_evaluation = lambda: None
        voc.voc_evaluation.__module__ = voc.__name__

        def evaluate(*args, **kwargs):
            voc.eval_detection_voc(iou_thresh=.5, use_07_metric=False)
            return {'bdd_daytime_fog_test': dict(mAP=.5, mREC=.8)}

        engine = SimpleNamespace(voc_evaluation=voc.voc_evaluation, evaluation=evaluate)
        dataset = FakeBDD()
        dataset.dataset_name = 'bdd_daytime_fog_test'
        with patch.dict(sys.modules, {voc.__name__: voc}):
            item = g2.evaluate_domain(engine, None, SimpleNamespace(dataset=dataset), 'cpu', '.')
        self.assertEqual(item['per_class']['bus']['Recall'], .8)
        self.assertEqual(len(item['per_class']), 7)

    def test_u1_checkpoint_loading(self):
        import torch
        import train_u3_a0_detection_finetune as a0
        self.assertEqual(runner.SETTINGS, a0.SETTINGS)
        teacher = torch.nn.Module()
        for part in ['backbone_0', 'backbone_1', 'backbone_2', 'backbone_3',
                     'rpn_norm', 'box_head_norm']:
            setattr(teacher, part, torch.nn.Linear(2, 2))
        norm = teacher.proj_norm = torch.nn.Module()
        norm._input_normalizer = 'identity'
        norm._d4_enabled = False
        norm.asan = None
        norm.render_net = torch.nn.Linear(2, 2)
        payload = dict(a5_detector_refinement=True, a5_experiment='ASAN_A5_DET_REFINE',
                       model={'teacher.' + k: v.clone() for k, v in teacher.state_dict().items()})
        payload['model']['teacher.proj_norm.asan.unused'] = torch.ones(1)
        audit = runner.load_u1(teacher, payload, a0)
        self.assertFalse(audit['asan_loaded'])
        self.assertEqual(len(audit['excluded_asan_keys']), 1)
        norm.asan = torch.nn.Identity()
        with self.assertRaises(RuntimeError):
            runner.load_u1(teacher, payload, a0)
        norm.asan = None
        del payload['model']['teacher.proj_norm.render_net.weight']
        with self.assertRaises(RuntimeError):
            runner.load_u1(teacher, payload, a0)

    def test_one_to_one_and_boundary_cases(self):
        gt = [[0, 0, 10, 10], [30, 0, 40, 10]]
        # Same-class first, higher-confidence duplicates cannot displace a TP.
        events = core.match_image(gt + [gt[0]], [0, 2, 1], [.2, .5, .99], gt, [0, 1])
        self.assertEqual(core.assert_accounting(events, 2, 3)['tp'], 1)
        self.assertEqual(len(set(e['pred_index'] for e in events)), 3)
        with self.assertRaises(RuntimeError):
            core.assert_accounting([events[0], events[0]], 2, 2)
        self.assertEqual(core.match_image([[0, 0, 1, 10]], [0], [.8], [gt[0]], [0])[0]['type'],
                         'localization_error')
        self.assertEqual(core.size_name([0, 0, 10, 10], 100, 100)[0], 'medium')
        self.assertEqual(core.size_name([0, 0, 50, 10], 100, 100)[0], 'large')
        self.assertEqual(core.select_case_records([dict(image_id=0, events=[
            dict(type='true_positive', attributes=['low_light_scene'])])]), [])
