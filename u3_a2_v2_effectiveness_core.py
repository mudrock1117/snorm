"""Numerical primitives for the U3-A2-V2-D0 effectiveness audit.

This module is deliberately independent of model construction and dataset access.
It is safe to import in CPU tests and does not mutate checkpoints or model state.
Python 3.6 / PyTorch 1.9 compatible.
"""
import copy
import hashlib
import math
import os
import random
from contextlib import contextmanager

import numpy as np
import torch

EPS = 1e-12
ARMS = ('high', 'low', 'joint', 'spatial')
SCALE_FACTORS = (0, 1, 10, 30, 100, 300, -30, -100)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def finite_number(value, label):
    result = float(value)
    require(math.isfinite(result), 'Non-finite value: ' + label)
    return result


QUANTILE_MAX_SAMPLES = 65536


def _deterministic_quantile_sample(flat, max_samples=QUANTILE_MAX_SAMPLES):
    """Select at most max_samples evenly spaced flattened values, endpoints included."""
    count = int(flat.numel())
    require(count > 0, 'Cannot sample quantiles from an empty tensor')
    require(type(max_samples) is int and max_samples > 1,
            'Quantile sample bound must be an integer greater than one')
    sample_count = min(count, max_samples)
    if sample_count == count:
        return flat
    # Integer arithmetic avoids RNG state and floating-point index rounding.
    positions = torch.arange(sample_count, device=flat.device, dtype=torch.long)
    indices = (positions * (count - 1)) // (sample_count - 1)
    return flat.index_select(0, indices)


def tensor_stats(value, mask=None, label='tensor'):
    """Exact moments/extrema plus exact-or-deterministically-sampled quantiles.

    Mean, RMS and max_abs use every valid element. For more than
    QUANTILE_MAX_SAMPLES valid elements, median and P95 are estimates from
    deterministic, evenly spaced flattened indices (including both endpoints).
    """
    require(torch.is_tensor(value), label + ' must be a tensor')
    selected = value.detach()
    if mask is not None:
        mask = mask.to(device=selected.device, dtype=torch.bool)
        if mask.dim() == selected.dim() - 1:
            mask = mask.unsqueeze(1)
        try:
            mask = mask.expand_as(selected)
        except RuntimeError:
            raise RuntimeError(label + ' mask is not broadcastable')
        selected = selected.masked_select(mask)
    else:
        selected = selected.reshape(-1)
    require(selected.numel() > 0, label + ' has no valid elements')
    selected = selected.float()
    # Check every valid value before computing any statistic; NaN/Inf must fail.
    require(torch.isfinite(selected).all().item(), label + ' contains non-finite values')
    flat = selected.reshape(-1)
    sample = _deterministic_quantile_sample(flat)
    quantiles = torch.quantile(sample, torch.tensor(
        [0.50, 0.95], device=sample.device, dtype=sample.dtype))
    return dict(count=int(flat.numel()),
                mean=finite_number(flat.mean().item(), label + '/mean'),
                rms=finite_number(flat.pow(2).mean().sqrt().item(), label + '/rms'),
                median=finite_number(quantiles[0].item(), label + '/median'),
                p95=finite_number(quantiles[1].item(), label + '/p95'),
                max=finite_number(flat.abs().max().item(), label + '/max_abs'),
                quantile_method=('exact' if sample.numel() == flat.numel()
                                 else 'deterministic_evenly_spaced_sample'),
                quantile_sample_count=int(sample.numel()),
                quantile_population_count=int(flat.numel()))


def clone_metadata(value):
    """Recursively clone batch metadata without sharing mutable state or tensor storage.

    Tensor clones stay on their original device and retain dtype/layout. This
    helper deliberately touches metadata only; images, targets, RNG state and
    detector sampling references are not inputs and cannot be changed here.
    """
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return dict((copy.deepcopy(key), clone_metadata(item))
                    for key, item in value.items())
    if isinstance(value, list):
        return [clone_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_metadata(item) for item in value)
    if isinstance(value, set):
        return set(clone_metadata(item) for item in value)
    return copy.deepcopy(value)


def tensor_moments(value, mask=None, label='tensor'):
    """Finite mean/RMS summary for large propagation activations (no quantile sort)."""
    require(torch.is_tensor(value), label + ' must be a tensor')
    selected = value.detach()
    if mask is not None:
        mask = mask.to(device=selected.device, dtype=torch.bool)
        if mask.dim() == selected.dim() - 1:
            mask = mask.unsqueeze(1)
        try:
            mask = mask.expand_as(selected)
        except RuntimeError:
            raise RuntimeError(label + ' mask is not broadcastable')
        selected = selected.masked_select(mask)
    else:
        selected = selected.reshape(-1)
    require(selected.numel() > 0, label + ' has no valid elements')
    selected = selected.float()
    require(torch.isfinite(selected).all().item(), label + ' contains non-finite values')
    return dict(count=int(selected.numel()),
                mean=finite_number(selected.mean().item(), label + '/mean'),
                rms=finite_number(selected.pow(2).mean().sqrt().item(), label + '/rms'),
                max_abs=finite_number(selected.abs().max().item(), label + '/max_abs'))


def valid_region_mask(feature, img_shape, padded_shape):
    """Build an NCHW spatial mask from metadata ordered as (width, height)."""
    require(torch.is_tensor(feature) and feature.dim() >= 2,
            'Feature must have spatial dimensions')
    width, height = map(int, img_shape[:2])
    padded_h, padded_w = map(int, padded_shape)
    require(0 < height <= padded_h and 0 < width <= padded_w,
            'Invalid resized/padded image geometry')
    h, w = feature.shape[-2:]
    valid_h = int(math.ceil(float(height) * h / padded_h))
    valid_w = int(math.ceil(float(width) * w / padded_w))
    mask = torch.zeros((1, 1, h, w), dtype=torch.bool, device=feature.device)
    mask[:, :, :valid_h, :valid_w] = True
    return mask


def frequency_responses(high, low):
    require(high.shape == low.shape and high.dim() == 4,
            'High/low tensors must be matching NCHW tensors')
    rh = torch.log1p(high.abs().mean(dim=1, keepdim=True))
    rl = torch.log1p(low.abs().mean(dim=1, keepdim=True))
    return rh, rl


def modulation(mode, legacy, high, low, w0, w1, coefficients,
               multiplier=1.0, blur_responses=None):
    """Compute V2 modulation without mutating coefficients.

    multiplier is applied to logits, exactly matching delta=limit*tanh(k*logits).
    Returns diagnostic tensors in the same graph as inputs.
    """
    require(mode in ARMS, 'Unknown frequency mode: ' + str(mode))
    require(high.shape == low.shape and high.shape == legacy.shape,
            'Frequency residual shape mismatch')
    require(w0.shape == w1.shape and w0.shape[0] == high.shape[0],
            'Fusion weight shape mismatch')
    require(torch.isfinite(coefficients).all().item(), 'Non-finite gate coefficients')
    require(torch.isfinite(w0).all().item() and torch.isfinite(w1).all().item(),
            'Non-finite fusion weights')
    limit = 0.25 * torch.minimum(w0, w1)
    if mode == 'spatial':
        require(tuple(coefficients.shape) == (2, 3), 'Spatial gate must be 2x3')
        rh, rl = frequency_responses(high, low)
        logits = (coefficients[:, 0].view(1, 2, 1, 1)
                  + coefficients[:, 1].view(1, 2, 1, 1) * rh
                  + coefficients[:, 2].view(1, 2, 1, 1) * rl)
    elif mode in ('joint',):
        require(coefficients.numel() == 2, 'Joint gate must have two coefficients')
        logits = coefficients.reshape(1, 2, 1, 1)
        rh, rl = frequency_responses(high, low)
    else:
        require(coefficients.numel() == 1, 'Single-band gate must have one coefficient')
        logits = coefficients.reshape(1, 1, 1, 1)
        rh, rl = frequency_responses(high, low)
    scaled_logits = float(multiplier) * logits
    tanh_logits = torch.tanh(scaled_logits)
    delta = limit * tanh_logits
    if mode == 'high':
        high_delta, low_delta = delta * high, torch.zeros_like(high)
    elif mode == 'low':
        high_delta, low_delta = torch.zeros_like(low), delta * low
    else:
        high_delta = delta[:, 0:1] * high
        low_delta = delta[:, 1:2] * low
    combined = high_delta + low_delta
    output = legacy + combined
    require(torch.isfinite(output).all().item(), 'Non-finite modulated fusion output')
    return dict(output=output, limit=limit, rh=rh, rl=rl,
                logits=logits, scaled_logits=scaled_logits,
                tanh_logits=tanh_logits, delta=delta,
                high_residual=high_delta, low_residual=low_delta,
                combined_residual=combined)


def residual_metrics(legacy, high_residual, low_residual, combined, mask=None):
    base = tensor_stats(legacy, mask, 'legacy')
    high_stats = tensor_stats(high_residual, mask, 'high_residual')
    low_stats = tensor_stats(low_residual, mask, 'low_residual')
    combined_stats = tensor_stats(combined, mask, 'combined_residual')
    denom = max(base['rms'], EPS)
    return dict(legacy=base, high=high_stats, low=low_stats,
                combined=combined_stats,
                high_relative_rms=high_stats['rms'] / denom,
                low_relative_rms=low_stats['rms'] / denom,
                combined_relative_rms=combined_stats['rms'] / denom,
                cancellation_ratio=(high_stats['rms'] + low_stats['rms'])
                                   / max(combined_stats['rms'], EPS))


def spatial_contributions(coefficients, high_response, low_response):
    require(tuple(coefficients.shape) == (2, 3), 'Spatial coefficients must be 2x3')
    bias = coefficients[:, 0].view(1, 2, 1, 1)
    high_term = coefficients[:, 1].view(1, 2, 1, 1) * high_response
    low_term = coefficients[:, 2].view(1, 2, 1, 1) * low_response
    logits = bias + high_term + low_term
    return dict(bias=bias, high_response=high_term, low_response=low_term,
                logits=logits, spatial_std=logits.flatten(2).std(
                    dim=2, unbiased=False))


def gradient_status(gradient, label):
    """Classify a requested autograd result without conflating zero and unused."""
    if gradient is None:
        return dict(status='disconnected', shape=None, rms=None, norm=None)
    require(torch.is_tensor(gradient), label + ' is not a tensor')
    shape = list(gradient.shape)
    if not torch.isfinite(gradient).all().item():
        return dict(status='nonfinite', shape=shape, rms=None, norm=None)
    value = gradient.detach().float()
    rms = finite_number(value.pow(2).mean().sqrt().item(), label + '/rms')
    norm = finite_number(value.norm().item(), label + '/norm')
    status = 'connected_zero' if not torch.count_nonzero(value).item() else 'connected_nonzero'
    return dict(status=status, shape=shape, rms=rms, norm=norm)


def gradient_report(g5, g6, shared, atol=1e-7, rtol=1e-5):
    """Return connectivity classifications and decomposition when defined."""
    states = dict(
        step5=gradient_status(g5, 'step5'),
        step6=gradient_status(g6, 'step6'),
        shared=gradient_status(shared, 'shared'))
    if any(item['status'] in ('disconnected', 'nonfinite') for item in states.values()):
        return dict(states=states, decomposition=None,
                    additive=None, reason='gradient connectivity or finiteness unresolved')
    result = gradient_decomposition(g5, g6, shared, atol=atol, rtol=rtol)
    return dict(states=states, decomposition=result,
                additive=result['additive'], reason=None)


def gradient_decomposition(g5, g6, shared, atol=1e-7, rtol=1e-5):
    """Check per-element gradient additivity and report conflict/cancellation."""
    for name, grad in (('g5', g5), ('g6', g6), ('shared', shared)):
        require(grad is not None, name + ' is disconnected')
        require(torch.isfinite(grad).all().item(), name + ' is non-finite')
    require(g5.shape == g6.shape == shared.shape, 'Gradient shapes differ')
    summed = g5 + g6
    error = summed - shared
    exact = torch.allclose(summed, shared, atol=atol, rtol=rtol)
    a, b = g5.reshape(-1).float(), g6.reshape(-1).float()
    na, nb = a.norm(), b.norm()
    cosine = float(torch.dot(a, b).item() / max(float((na * nb).item()), EPS))
    nsum = float(summed.float().norm().item())
    cancellation = float((na + nb).item() / max(nsum, EPS))
    return dict(additive=bool(exact),
                max_abs_error=finite_number(error.abs().max().item(), 'gradient error'),
                g5_rms=finite_number(g5.float().pow(2).mean().sqrt().item(), 'g5 rms'),
                g6_rms=finite_number(g6.float().pow(2).mean().sqrt().item(), 'g6 rms'),
                shared_rms=finite_number(shared.float().pow(2).mean().sqrt().item(), 'shared rms'),
                g5_norm=finite_number(na.item(), 'g5 norm'),
                g6_norm=finite_number(nb.item(), 'g6 norm'),
                shared_norm=finite_number(shared.float().norm().item(), 'shared norm'),
                cosine=finite_number(cosine, 'gradient cosine'),
                cancellation_ratio=finite_number(cancellation, 'gradient cancellation'),
                g5_status='connected_zero' if not torch.count_nonzero(g5).item() else 'connected_nonzero',
                g6_status='connected_zero' if not torch.count_nonzero(g6).item() else 'connected_nonzero')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def d1_anchored_cohort(train_ids, d1_ids, total=32, seed=0):
    """Keep approved D1 IDs first, then add deterministic source-train IDs."""
    train_ids = list(map(str, train_ids))
    d1_ids = list(map(str, d1_ids))
    require(total >= len(d1_ids) and len(d1_ids) > 0,
            'Invalid D1-anchored cohort size')
    require(len(train_ids) == len(set(train_ids)),
            'Source training IDs are not unique')
    require(len(d1_ids) == len(set(d1_ids)),
            'D1 fixed IDs are not unique')
    require(set(d1_ids).issubset(set(train_ids)),
            'D1 fixed IDs are outside the source training split')
    pool = sorted(set(train_ids) - set(d1_ids))
    extra_count = total - len(d1_ids)
    require(len(pool) >= extra_count,
            'Insufficient source IDs for requested D1-anchored cohort')
    extra = random.Random(seed).sample(pool, extra_count)
    selected = d1_ids + extra
    require(len(selected) == total and len(selected) == len(set(selected)),
            'Invalid D1-anchored cohort')
    return selected, extra


def checkpoint_progress(state):
    require(isinstance(state, dict), 'Checkpoint must be a dictionary')
    for key in ('global_step', 'consumed_iterations', 'model', 'protocol'):
        require(key in state, 'Checkpoint missing ' + key)
    step, consumed = state['global_step'], state['consumed_iterations']
    require(type(step) is int and type(consumed) is int and step >= 0 and consumed >= 0,
            'Invalid checkpoint progress fields')
    return dict(global_step=step, consumed_iterations=consumed,
                model_keys=sorted(state['model'].keys()),
                trainable_tensors=int(state['protocol'].get('trainable_tensors', -1)),
                trainable_elements=int(state['protocol'].get('trainable_elements', -1)))


def tree_equal(first, second):
    """Compare nested sampler state without assuming a flat tensor structure."""
    if torch.is_tensor(first) and torch.is_tensor(second):
        return torch.equal(first, second)
    if isinstance(first, (tuple, list)) and isinstance(second, type(first)):
        return len(first) == len(second) and all(
            tree_equal(left, right) for left, right in zip(first, second))
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first) == set(second) and all(
            tree_equal(first[key], second[key]) for key in first)
    return first == second


@contextmanager
def temporary_patch(obj, name, replacement):
    require(name not in obj.__dict__, 'Refusing to replace existing instance patch: ' + name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        delattr(obj, name)


def create_run_directory(root, run_id):
    require(run_id and all(ch.isalnum() or ch in '_-' for ch in run_id),
            'Invalid run ID')
    path = os.path.join(root, run_id)
    os.makedirs(root, exist_ok=True)
    os.mkdir(path)
    return path
