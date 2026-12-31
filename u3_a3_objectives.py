"""Loss-only U3-A3 policies. No parameters, proposal generation or inference switches."""
import math

import torch
from torch.nn import functional as F


# Same relative-area definition as the U1 audit. Training GT has already
# passed through resize; img_shape is (width, height) BEFORE collate padding.
SMALL = 0.01


def small_boxes(boxes, meta):
    width, height = meta['img_shape']
    if min(width, height) <= 0 or boxes.dim() != 2 or boxes.shape[1] != 4:
        raise ValueError('Invalid resized image or xyxy boxes')
    if not torch.isfinite(boxes).all().item():
        raise ValueError('Nonfinite GT')
    limits = boxes.new_tensor([[width, height, width, height]])
    clipped = torch.min(boxes.clamp(min=0), limits)
    wh = clipped[:, 2:] - clipped[:, :2]
    mask = (wh > 0).all(dim=1) & (wh.prod(dim=1) < SMALL * float(width * height))
    return clipped, mask


class Localization(object):
    """Batch-one A0 protocol: independently normalize each head's sampled positives."""

    def __init__(self, factor):
        if not math.isfinite(factor) or factor < 1.:
            raise ValueError('SLO factor must be finite and >= 1')
        self.factor = factor
        self.stats = {}

    def matched(self, boxes, meta, matches):
        _, flags = small_boxes(boxes, meta)
        # Includes the RPN matcher's low-quality forced positives. Negative
        # sentinel indices must never inherit the first GT's small flag.
        if not flags.numel():
            return torch.zeros_like(matches, dtype=torch.bool)
        return flags[matches.clamp(min=0)] & (matches >= 0)

    def regression(self, head, prediction, target, small, denominator, beta):
        count = prediction.shape[0]
        if (prediction.shape != target.shape or prediction.shape != (count, 4)
                or small.shape != (count,) or denominator < count or beta <= 0):
            raise RuntimeError('Invalid sampled SLO regression inputs')
        small_count = int(small.sum().item())
        self.stats[head + '_positive'] = count
        self.stats[head + '_small'] = small_count
        if not count:
            return prediction.sum() * 0.
        # Per-coordinate Smooth L1, identical to detection.layers.losses.
        error = (prediction - target).abs()
        terms = torch.where(error < beta, .5 * error ** 2 / beta, error - .5 * beta)
        if small_count in (0, count) or self.factor == 1.:
            return terms.sum() / denominator
        weights = 1. + (self.factor - 1.) * small.to(dtype=terms.dtype)
        weights = weights * (float(count) / weights.sum())
        return (weights * terms.sum(dim=1)).sum() / denominator


def regions(targets, metas, images):
    if not (len(targets) == len(metas) == images.size(0)):
        raise ValueError('Inconsistent batch metadata')
    areas = []
    for target, meta in zip(targets, metas):
        width, height = meta['img_shape']
        if width > images.size(-1) or height > images.size(-2):
            raise ValueError('Valid image rectangle outside padded input')
        boxes, mask = small_boxes(target['boxes'], meta)
        areas.append((int(width), int(height), boxes[mask].detach().cpu().tolist()))
    return areas


def object_features(feature, regions_by_image, padded_hw):
    # Stem + layer1, stride 4 on the audited ResNet101. Pool each crop before
    # comparing to keep object counts (not region pixel counts) as the divisor.
    ph, pw = padded_hw
    fh, fw = feature.shape[-2:]
    if len(regions_by_image) != feature.size(0):
        raise ValueError('Shallow feature batch mismatch')
    pooled = []
    for i, (width, height, boxes) in enumerate(regions_by_image):
        end_x = int(math.ceil(width * fw / float(pw)))
        end_y = int(math.ceil(height * fh / float(ph)))
        for x0, y0, x1, y1 in boxes:
            left = int(math.floor(x0 * fw / pw))
            top = int(math.floor(y0 * fh / ph))
            right = min(end_x, int(math.ceil(x1 * fw / pw)))
            bottom = min(end_y, int(math.ceil(y1 * fh / ph)))
            if right <= left or bottom <= top:
                raise RuntimeError('Invalid projected small GT')
            crop = feature[i:i + 1, :, top:bottom, left:right]
            pooled.append(F.adaptive_avg_pool2d(crop, (3, 3)))
    if not pooled:
        raise RuntimeError('Empty SDP regions must skip the reference branch')
    return torch.cat(pooled, dim=0)


def features_with_sdp(teacher, images, p6, metas, targets):
    """Clean, normalized detector input as reference; P6 retains the full graph."""
    regions_by_image = regions(targets, metas, images)
    count = sum(len(boxes) for _, _, boxes in regions_by_image)
    if not count:
        return teacher.back_norm_w_snorm(p6), p6.sum() * 0., 0
    if images.shape != p6.shape or teacher.backbone_1.training:
        raise RuntimeError('SDP requires aligned images and a frozen evaluation backbone')
    padded = images.shape[-2:]
    with torch.no_grad():
        reference = object_features(teacher.backbone_1(teacher.backbone_0(images)),
                                    regions_by_image, padded)
    observed = []

    def capture(module, inputs, output):
        observed.append(object_features(output, regions_by_image, padded))

    handle = teacher.backbone_1.register_forward_hook(capture)
    try:
        features = teacher.back_norm_w_snorm(p6)
    finally:
        handle.remove()
    if len(observed) != 1 or not observed[0].requires_grad or reference.requires_grad:
        raise RuntimeError('Disconnected SDP or unexpected layer1 calls')
    # Per-object relative L1. No target-domain statistic enters normalization.
    scale = reference.abs().mean(dim=(1, 2, 3)).clamp_min(1e-6)
    residual = (observed[0] - reference).abs().mean(dim=(1, 2, 3))
    loss = (residual / scale).mean()
    if not torch.isfinite(loss).item():
        raise RuntimeError('Non-finite SDP objective')
    return features, loss, count
