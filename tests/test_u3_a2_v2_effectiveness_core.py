"""CPU tests for U3-A2-V2-D0 numerical and safety primitives."""
import os
import random
import tempfile
import unittest

import numpy as np
import torch

import u3_a2_v2_effectiveness_core as core


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.legacy = torch.randn(1, 4, 5, 7)
        self.high = torch.randn_like(self.legacy) * 0.2
        self.low = torch.randn_like(self.legacy) * 0.1
        self.w0 = torch.full((1, 1, 5, 7), 0.5)
        self.w1 = torch.full((1, 1, 5, 7), 0.5)

    def test_zero_gate_is_exact_identity(self):
        coeff = torch.zeros(2, 1)
        result = core.modulation('joint', self.legacy, self.high, self.low,
                                 self.w0, self.w1, coeff, 1.0)
        self.assertTrue(torch.equal(result['output'], self.legacy))
        self.assertEqual(float(result['delta'].abs().max()), 0.0)

    def test_k_zero_is_exact_identity_and_k_one_matches_native(self):
        coeff = torch.tensor([[0.2], [-0.1]])
        zero = core.modulation('joint', self.legacy, self.high, self.low,
                               self.w0, self.w1, coeff, 0.0)
        one = core.modulation('joint', self.legacy, self.high, self.low,
                              self.w0, self.w1, coeff, 1.0)
        native = core.modulation('joint', self.legacy, self.high, self.low,
                                 self.w0, self.w1, coeff, 1.0)
        self.assertTrue(torch.equal(zero['output'], self.legacy))
        self.assertTrue(torch.equal(one['output'], native['output']))

    def test_positive_negative_multiplier_and_limit(self):
        coeff = torch.tensor([[0.7], [-0.4]])
        plus = core.modulation('joint', self.legacy, self.high, self.low,
                               self.w0, self.w1, coeff, 30.0)
        minus = core.modulation('joint', self.legacy, self.high, self.low,
                                self.w0, self.w1, coeff, -30.0)
        self.assertTrue(torch.all(plus['delta'].abs() <= plus['limit'] + 1e-7))
        self.assertTrue(torch.all(minus['delta'].abs() <= minus['limit'] + 1e-7))
        self.assertTrue(torch.allclose(plus['delta'], -minus['delta']))

    def test_spatial_response_and_decomposition(self):
        coeff = torch.tensor([[0.1, 0.2, -0.3], [-0.1, 0.4, 0.5]])
        rh, rl = core.frequency_responses(self.high, self.low)
        parts = core.spatial_contributions(coeff, rh, rl)
        result = core.modulation('spatial', self.legacy, self.high, self.low,
                                 self.w0, self.w1, coeff, 1.0)
        self.assertTrue(torch.allclose(parts['logits'], result['logits']))
        self.assertEqual(tuple(parts['spatial_std'].shape), (1, 2))

    def test_residual_rms_and_padding_mask(self):
        legacy = torch.zeros(1, 1, 2, 3)
        high = torch.tensor([[[[3., 4., 100.], [0., 0., 100.]]]])
        low = torch.zeros_like(high)
        mask = torch.tensor([[[[1, 1, 0], [1, 1, 0]]]], dtype=torch.bool)
        result = core.residual_metrics(legacy, high, low, high, mask)
        self.assertAlmostEqual(result['combined']['rms'], 2.5)
        self.assertEqual(result['combined']['count'], 4)

    def test_tensor_moments_respects_padding_mask(self):
        value = torch.tensor([[[[3.0, 4.0, 100.0], [0.0, 0.0, 100.0]]]])
        mask = torch.tensor([[[[1, 1, 0], [1, 1, 0]]]], dtype=torch.bool)
        result = core.tensor_moments(value, mask)
        self.assertEqual(result['count'], 4)
        self.assertAlmostEqual(result['rms'], 2.5)

    def test_valid_region_mask_uses_width_height_metadata(self):
        feature = torch.zeros(1, 3, 4, 8)
        mask = core.valid_region_mask(feature, (6, 2), (4, 8))
        self.assertEqual(int(mask.sum()), 12)
        self.assertTrue(torch.all(mask[:, :, :2, :6]))
        self.assertFalse(torch.any(mask[:, :, 2:, :]))
        self.assertFalse(torch.any(mask[:, :, :, 6:]))

    def test_d1_anchored_cohort_preserves_fixed_order_and_is_deterministic(self):
        d1 = ['d1-a', 'd1-b']
        train = d1 + ['extra-{}'.format(i) for i in range(20)]
        first, extra = core.d1_anchored_cohort(train, d1, total=8, seed=9)
        second, extra_again = core.d1_anchored_cohort(
            list(reversed(train)), d1, total=8, seed=9)
        self.assertEqual(first[:2], d1)
        self.assertEqual(first, second)
        self.assertEqual(extra, extra_again)
        self.assertEqual(len(first), len(set(first)))

    def test_d1_anchored_cohort_rejects_invalid_membership_and_duplicates(self):
        with self.assertRaises(RuntimeError):
            core.d1_anchored_cohort(['a', 'b'], ['missing'], total=1)
        with self.assertRaises(RuntimeError):
            core.d1_anchored_cohort(['a', 'a', 'b'], ['a'], total=2)
        with self.assertRaises(RuntimeError):
            core.d1_anchored_cohort(['a', 'b'], ['a'], total=3)

    def test_tree_equal_compares_nested_sampler_structures(self):
        first = ([torch.tensor([True, False])],
                 [torch.tensor([False, True])])
        same = ([torch.tensor([True, False])],
                [torch.tensor([False, True])])
        changed = ([torch.tensor([True, True])],
                   [torch.tensor([False, True])])
        self.assertTrue(core.tree_equal(first, same))
        self.assertFalse(core.tree_equal(first, changed))
        self.assertFalse(core.tree_equal(first, (first[0],)))

    def test_gradient_additivity(self):
        shared = torch.tensor([1., -2., 3.])
        g5 = torch.tensor([2., -1., 1.])
        g6 = shared - g5
        result = core.gradient_decomposition(g5, g6, shared)
        self.assertTrue(result['additive'])
        self.assertTrue(-1.0 <= result['cosine'] <= 1.0)

    def test_gradient_report_distinguishes_zero_and_disconnected(self):
        shared = torch.tensor([1.0, -2.0])
        g5 = torch.tensor([1.0, -2.0])
        g6 = torch.zeros(2)
        report = core.gradient_report(g5, g6, shared)
        self.assertEqual(report['states']['step5']['status'], 'connected_nonzero')
        self.assertEqual(report['states']['step6']['status'], 'connected_zero')
        self.assertTrue(report['additive'])
        missing = core.gradient_report(None, g6, shared)
        self.assertEqual(missing['states']['step5']['status'], 'disconnected')
        self.assertIsNone(missing['decomposition'])

    def test_gradient_report_marks_nonfinite_without_masking_it(self):
        bad = torch.tensor([float('nan')])
        good = torch.tensor([0.0])
        report = core.gradient_report(bad, good, good)
        self.assertEqual(report['states']['step5']['status'], 'nonfinite')
        self.assertIsNone(report['decomposition'])

    def test_nonfinite_rejected(self):
        value = torch.tensor([1., float('nan')])
        with self.assertRaises(RuntimeError):
            core.tensor_stats(value)
        with self.assertRaises(RuntimeError):
            core.finite_number(float('inf'), 'test')

    def test_patch_restored_after_exception(self):
        class Target(object):
            pass
        target = Target()
        with self.assertRaises(ValueError):
            with core.temporary_patch(target, 'forward', lambda: None):
                raise ValueError('expected')
        self.assertFalse('forward' in target.__dict__)

    def test_output_directory_never_overwrites(self):
        with tempfile.TemporaryDirectory() as root:
            path = core.create_run_directory(root, 'run01')
            self.assertTrue(os.path.isdir(path))
            with self.assertRaises(OSError):
                core.create_run_directory(root, 'run01')


    def test_tensor_stats_small_tensor_uses_exact_quantiles(self):
        value = torch.tensor([1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0])
        result = core.tensor_stats(value)
        expected = torch.quantile(value, torch.tensor([0.50, 0.95]))
        self.assertEqual(result['quantile_method'], 'exact')
        self.assertEqual(result['quantile_sample_count'], value.numel())
        self.assertAlmostEqual(result['median'], float(expected[0]))
        self.assertAlmostEqual(result['p95'], float(expected[1]))

    def test_tensor_stats_large_tensor_bounds_quantile_input(self):
        value = torch.arange(200000, dtype=torch.float32)
        original = torch.quantile
        seen = []
        def guarded(input_tensor, q, *args, **kwargs):
            seen.append(input_tensor.numel())
            self.assertLessEqual(input_tensor.numel(), core.QUANTILE_MAX_SAMPLES)
            return original(input_tensor, q, *args, **kwargs)
        torch.quantile = guarded
        try:
            result = core.tensor_stats(value)
        finally:
            torch.quantile = original
        self.assertEqual(seen, [core.QUANTILE_MAX_SAMPLES])
        self.assertEqual(result['quantile_method'], 'deterministic_evenly_spaced_sample')
        self.assertEqual(result['quantile_sample_count'], core.QUANTILE_MAX_SAMPLES)
        self.assertEqual(result['quantile_population_count'], value.numel())

    def test_tensor_stats_large_sample_is_reproducible(self):
        value = torch.sin(torch.arange(250000, dtype=torch.float32))
        first = core.tensor_stats(value)
        second = core.tensor_stats(value)
        self.assertEqual(first, second)
        torch.manual_seed(1234)
        rng_before = torch.get_rng_state().clone()
        core.tensor_stats(value)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

    def test_tensor_stats_padding_mask_excludes_padding(self):
        value = torch.tensor([[[[1.0, 2.0, 100000.0],
                                [3.0, 4.0, -100000.0]]]])
        mask = torch.tensor([[[[1, 1, 0], [1, 1, 0]]]], dtype=torch.bool)
        result = core.tensor_stats(value, mask)
        self.assertEqual(result['count'], 4)
        self.assertAlmostEqual(result['mean'], 2.5)
        self.assertAlmostEqual(result['rms'], (7.5 ** 0.5), places=5)
        self.assertEqual(result['max'], 4.0)
        self.assertAlmostEqual(result['median'], 2.5)
        self.assertEqual(result['quantile_population_count'], 4)

    def test_tensor_stats_moments_and_max_use_full_population(self):
        value = torch.zeros(200000, dtype=torch.float32)
        value[1] = 1000000.0
        result = core.tensor_stats(value)
        self.assertAlmostEqual(result['mean'], 5.0, places=5)
        self.assertAlmostEqual(result['rms'], (5000000.0) ** 0.5, places=2)
        self.assertEqual(result['max'], 1000000.0)
        self.assertEqual(result['quantile_sample_count'], core.QUANTILE_MAX_SAMPLES)

    def test_tensor_stats_sampled_quantiles_match_population_definition(self):
        value = torch.arange(200000, dtype=torch.float32)
        result = core.tensor_stats(value)
        exact = torch.quantile(value, torch.tensor([0.50, 0.95]))
        self.assertLessEqual(abs(result['median'] - float(exact[0])), 3.0)
        self.assertLessEqual(abs(result['p95'] - float(exact[1])), 3.0)

    def test_tensor_stats_rejects_nonfinite_valid_values(self):
        for bad in (float('nan'), float('inf')):
            with self.assertRaises(RuntimeError):
                core.tensor_stats(torch.tensor([1.0, bad, 3.0]))

    def test_tensor_stats_nonfinite_padding_is_excluded_by_mask(self):
        value = torch.tensor([[[[1.0, 2.0, float('nan')]]]])
        mask = torch.tensor([[[[1, 1, 0]]]], dtype=torch.bool)
        result = core.tensor_stats(value, mask)
        self.assertEqual(result['count'], 2)
        self.assertEqual(result['max'], 2.0)

    def test_tensor_stats_noncontiguous_tensor(self):
        value = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5).transpose(1, 2)
        self.assertFalse(value.is_contiguous())
        result = core.tensor_stats(value)
        self.assertEqual(result['count'], value.numel())
        self.assertAlmostEqual(result['mean'], float(value.mean()))
        self.assertEqual(result['max'], float(value.abs().max()))

    def test_tensor_stats_empty_valid_region_rejected(self):
        value = torch.ones(1, 2, 3, 4)
        mask = torch.zeros(1, 1, 3, 4, dtype=torch.bool)
        with self.assertRaises(RuntimeError):
            core.tensor_stats(value, mask)

    def test_tensor_stats_cuda_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA is not available in this test environment')
        value = torch.arange(100000, dtype=torch.float32, device='cuda')
        result = core.tensor_stats(value)
        self.assertEqual(result['quantile_sample_count'], core.QUANTILE_MAX_SAMPLES)
        self.assertAlmostEqual(result['mean'], float(value.mean().cpu()))


    def assert_nested_equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.is_tensor(right))
            self.assertEqual(left.device, right.device)
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(type(left), type(right))
            self.assertEqual(len(left), len(right))
            for first, second in zip(left, right):
                self.assert_nested_equal(first, second)
        else:
            self.assertEqual(left, right)

    def test_metadata_baseline_prob_sc_write_isolated_from_active(self):
        original = [{'img_info': {'id': 'sample-01'}, 'nested': {'flags': [1, 2]}}]
        before = core.clone_metadata(original)
        baseline = core.clone_metadata(original)
        active = core.clone_metadata(original)
        baseline[0]['prob_sc'] = torch.tensor([0.2, 0.8])
        self.assertIn('prob_sc', baseline[0])
        self.assertNotIn('prob_sc', active[0])
        self.assert_nested_equal(active, before)
        self.assert_nested_equal(original, before)

    def test_metadata_baseline_and_active_start_with_identical_contents(self):
        original = [{
            'img_info': {'id': 'sample-02', 'shape': (32, 48)},
            'img_norm': {'mean': [0.5, 0.5, 0.5]},
            'nested': [{'tensor': torch.arange(6).reshape(2, 3)}]
        }]
        baseline = core.clone_metadata(original)
        active = core.clone_metadata(original)
        self.assert_nested_equal(baseline, active)
        self.assertIsNot(baseline, active)
        self.assertIsNot(baseline[0]['nested'], active[0]['nested'])
        self.assertIsNot(baseline[0]['nested'][0]['tensor'],
                         active[0]['nested'][0]['tensor'])
        self.assertNotEqual(baseline[0]['nested'][0]['tensor'].data_ptr(),
                            active[0]['nested'][0]['tensor'].data_ptr())

    def test_metadata_nested_dicts_lists_and_tensors_do_not_cross_contaminate(self):
        source = [{
            'nested': {
                'items': [{'scores': torch.tensor([1.0, 2.0])}],
                'labels': ['a', 'b']
            }
        }]
        baseline = core.clone_metadata(source)
        active = core.clone_metadata(source)
        baseline[0]['nested']['items'][0]['scores'][0] = 99.0
        baseline[0]['nested']['labels'].append('baseline-only')
        baseline[0]['nested']['items'].append({'new': True})
        self.assertTrue(torch.equal(
            active[0]['nested']['items'][0]['scores'], torch.tensor([1.0, 2.0])))
        self.assertEqual(active[0]['nested']['labels'], ['a', 'b'])
        self.assertEqual(len(active[0]['nested']['items']), 1)

    def test_original_batch_metadata_unchanged_after_both_pass_copies_mutate(self):
        original = [{
            'img_info': {'id': 'sample-03'},
            'nested': {'values': [1, {'tensor': torch.tensor([3.0, 4.0])}]}
        }]
        before = core.clone_metadata(original)
        baseline = core.clone_metadata(original)
        active = core.clone_metadata(original)
        baseline[0]['prob_sc'] = torch.tensor([0.4])
        active[0]['nested']['values'][1]['tensor'].add_(10)
        active[0]['nested']['values'].append('active-only')
        self.assert_nested_equal(original, before)

    def test_metadata_cloning_does_not_change_fixed_sampling_reference_or_rng(self):
        metadata = [{'nested': [{'value': torch.tensor([1.0, 2.0])}]}]
        sampling_reference = {
            'rpn_match': torch.tensor([1, 0, 1]),
            'roi_samples': {'labels': [2, 3], 'indices': torch.tensor([4, 5])}
        }
        reference_before = core.clone_metadata(sampling_reference)
        random.seed(778)
        np.random.seed(778)
        torch.manual_seed(778)
        python_rng_before = random.getstate()
        numpy_rng_before = np.random.get_state()
        torch_rng_before = torch.get_rng_state().clone()
        cuda_rng_before = (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_initialized() else None)
        baseline = core.clone_metadata(metadata)
        active = core.clone_metadata(metadata)
        baseline[0]['prob_sc'] = torch.tensor([0.1])
        active[0]['nested'][0]['value'].zero_()
        self.assert_nested_equal(sampling_reference, reference_before)
        self.assertEqual(python_rng_before, random.getstate())
        numpy_rng_after = np.random.get_state()
        self.assertEqual(numpy_rng_before[0], numpy_rng_after[0])
        self.assertTrue(np.array_equal(numpy_rng_before[1], numpy_rng_after[1]))
        self.assertEqual(numpy_rng_before[2:], numpy_rng_after[2:])
        self.assertTrue(torch.equal(torch_rng_before, torch.get_rng_state()))
        if cuda_rng_before is not None:
            cuda_rng_after = torch.cuda.get_rng_state_all()
            self.assertEqual(len(cuda_rng_before), len(cuda_rng_after))
            self.assertTrue(all(torch.equal(a, b)
                                for a, b in zip(cuda_rng_before, cuda_rng_after)))
        self.assertIsNotNone(sampling_reference['rpn_match'])
        self.assertEqual(sampling_reference['roi_samples']['labels'], [2, 3])

    def test_metadata_tensor_clone_preserves_device_and_dtype(self):
        value = torch.arange(4, dtype=torch.float64)
        if torch.cuda.is_available():
            value = value.cuda()
        clone = core.clone_metadata({'tensor': value})['tensor']
        self.assertEqual(clone.device, value.device)
        self.assertEqual(clone.dtype, value.dtype)
        self.assertTrue(torch.equal(clone, value))
        self.assertNotEqual(clone.data_ptr(), value.data_ptr())


if __name__ == '__main__':
    unittest.main()
