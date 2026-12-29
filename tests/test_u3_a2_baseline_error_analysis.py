import unittest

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


if __name__ == '__main__':
    unittest.main()
