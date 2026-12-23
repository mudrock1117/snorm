"""C1 source-only, geometry-preserving appearance diversification."""
from __future__ import absolute_import, print_function

import math
import random

import torch
import torch.nn.functional as F


def _box_masks(targets, valid_sizes, padded_size, device, dtype,
               expand=1.10, small_ratio=0.02):
    ph, pw = padded_size
    obj = torch.zeros(len(targets), 1, ph, pw, device=device, dtype=dtype)
    small = torch.zeros_like(obj)
    for bi, (target, size) in enumerate(zip(targets, valid_sizes)):
        vw, vh = float(size[0]), float(size[1])
        area = max(vw * vh, 1.0)
        for box in target["boxes"].detach():
            x0, y0, x1, y1 = [float(v) for v in box]
            x0, x1 = max(0.0, x0), min(vw, x1)
            y0, y1 = max(0.0, y0), min(vh, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            cx, cy = (x0 + x1) * .5, (y0 + y1) * .5
            hw, hh = (x1 - x0) * .5 * expand, (y1 - y0) * .5 * expand
            ix0, ix1 = int(max(0, math.floor(cx - hw))), int(min(pw, math.ceil(cx + hw)))
            iy0, iy1 = int(max(0, math.floor(cy - hh))), int(min(ph, math.ceil(cy + hh)))
            ix1, iy1 = max(ix0 + 1, ix1), max(iy0 + 1, iy1)
            obj[bi, 0, iy0:iy1, ix0:ix1] = 1
            if ((x1 - x0) * (y1 - y0)) / area < small_ratio:
                small[bi, 0, iy0:iy1, ix0:ix1] = 1
    obj = F.avg_pool2d(obj, 9, 1, 4).clamp_(0, 1)
    small = F.avg_pool2d(small, 9, 1, 4).clamp_(0, 1)
    return obj, small


def _blur(x, sigma):
    if sigma <= 1e-6:
        return x
    radius = max(1, int(math.ceil(2.0 * sigma)))
    axis = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(axis * axis) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = x.size(1)
    kx = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    x = F.conv2d(x, kx, padding=(0, radius), groups=channels)
    return F.conv2d(x, ky, padding=(radius, 0), groups=channels)


def _gradient_energy(x):
    lum = x.mean(1, keepdim=True)
    dx = (lum[:, :, :, 1:] - lum[:, :, :, :-1]).abs().mean()
    dy = (lum[:, :, 1:, :] - lum[:, :, :-1, :]).abs().mean()
    return dx + dy


_CONTROLLED_SOURCE_STRESS_CONDITIONS = (
    ('CLEAR', 'clear', 0.0),
    ('BLUR_0.40', 'blur', 0.40),
    ('BLUR_0.70', 'blur', 0.70),
    ('BLUR_1.00', 'blur', 1.00),
    ('DETAIL_0.90', 'detail', 0.90),
    ('DETAIL_0.78', 'detail', 0.78),
    ('DETAIL_0.65', 'detail', 0.65),
    ('ATTEN_0.07', 'attenuation', 0.07),
    ('ATTEN_0.14', 'attenuation', 0.14),
    ('ATTEN_0.22', 'attenuation', 0.22),
    ('CONTRAST_0.90', 'contrast', 0.90),
    ('CONTRAST_0.81', 'contrast', 0.81),
    ('CONTRAST_0.72', 'contrast', 0.72),
)


def controlled_source_stress_conditions():
    """Return the immutable U2-D2 condition definitions."""
    return tuple(_CONTROLLED_SOURCE_STRESS_CONDITIONS)


def apply_controlled_source_stress(images, condition_name):
    """Apply one deterministic U2-D2 primitive without reading GT."""
    definitions = dict(
        (name, (operation, strength))
        for name, operation, strength
        in _CONTROLLED_SOURCE_STRESS_CONDITIONS
    )
    if condition_name not in definitions:
        raise ValueError(
            'Unknown controlled source stress: %s' % condition_name
        )
    operation, strength = definitions[condition_name]
    if operation == 'clear':
        if not bool(torch.isfinite(images).all().item()):
            raise FloatingPointError(
                'Controlled source CLEAR input contains NaN/Inf'
            )
        return images
    x = (images * 0.5 + 0.5).clamp(0, 1)
    if operation == 'blur':
        stressed = _blur(x, strength)
    elif operation == 'detail':
        if not 0.0 < strength < 1.0:
            raise ValueError(
                'U2-D2 detail suppression requires 0 < K < 1'
            )
        low = _blur(x, 1.0)
        stressed = low + strength * (x - low)
    elif operation == 'attenuation':
        airlight = x.mean((2, 3), keepdim=True)
        stressed = x + strength * (airlight - x)
    elif operation == 'contrast':
        channel_mean = x.mean((2, 3), keepdim=True)
        stressed = (
            (x - channel_mean) * strength + channel_mean
        ).clamp(0, 1)
    else:
        raise RuntimeError(
            'Unhandled controlled source stress operation: %s'
            % operation
        )
    stressed = stressed.clamp(0, 1)
    if not bool(torch.isfinite(stressed).all().item()):
        raise FloatingPointError(
            'Controlled source stress produced NaN/Inf'
        )
    return (stressed - 0.5) / 0.5


class SourceAdaptiveDiversification(object):
    """Operate in [0,1] image space; input/output use configured normalization."""

    def __init__(self, cfg):
        self.cfg = cfg

    def _select_augmentations(self):
        composition = self.cfg.COMPOSITION
        if not bool(composition.ENABLED):
            selected = []
            if bool(self.cfg.PHOTOMETRIC.ENABLED):
                selected.extend([
                    "brightness", "contrast", "gamma", "saturation"
                ])
            if bool(self.cfg.DEGRADATION.ENABLED):
                selected.extend(["blur", "noise", "attenuation"])
            if bool(self.cfg.DETAIL.ENABLED):
                selected.append("detail")
            if bool(self.cfg.LOCAL.ENABLED):
                selected.append("local")
            return selected

        selected = []
        groups = (
            (
                "photometric",
                ("brightness", "contrast", "gamma", "saturation"),
                bool(self.cfg.PHOTOMETRIC.ENABLED),
                float(composition.PHOTOMETRIC_PROB),
                int(composition.PHOTOMETRIC_MAX_COUNT),
            ),
            (
                "degradation",
                ("blur", "noise", "attenuation"),
                bool(self.cfg.DEGRADATION.ENABLED),
                float(composition.DEGRADATION_PROB),
                int(composition.DEGRADATION_MAX_COUNT),
            ),
            (
                "detail_local",
                ("detail", "local"),
                bool(self.cfg.DETAIL.ENABLED) or bool(self.cfg.LOCAL.ENABLED),
                float(composition.DETAIL_LOCAL_PROB),
                int(composition.DETAIL_LOCAL_MAX_COUNT),
            ),
        )
        for group_name, names, enabled, probability, maximum in groups:
            if not enabled or maximum <= 0 or random.random() >= probability:
                continue
            available = []
            for name in names:
                if name == "detail" and not bool(self.cfg.DETAIL.ENABLED):
                    continue
                if name == "local" and not bool(self.cfg.LOCAL.ENABLED):
                    continue
                available.append(name)
            count = min(maximum, len(available))
            if count > 0:
                selected.extend(random.sample(available, count))
        maximum_total = max(0, int(composition.MAX_AUGS_PER_IMAGE))
        if len(selected) > maximum_total:
            selected = random.sample(selected, maximum_total)
        return selected

    def __call__(self, images, img_metas, targets):
        if not bool(self.cfg.ENABLED):
            return images, {"applied": False}
        if random.random() >= float(self.cfg.APPLY_PROB):
            return images, {"applied": False}
        selected = self._select_augmentations()
        selected_set = set(selected)
        x = (images * 0.5 + 0.5).clamp(0, 1)
        original = x
        b, _, ph, pw = x.shape
        valid_sizes = [meta["img_shape"] for meta in img_metas]
        obj, small = _box_masks(
            targets, valid_sizes, (ph, pw), x.device, x.dtype,
            float(self.cfg.OBJECT_PROTECTION.BOX_EXPAND_RATIO),
            float(self.cfg.OBJECT_PROTECTION.SMALL_AREA_RATIO),
        )
        valid_mask = torch.zeros(b, 1, ph, pw, device=x.device, dtype=x.dtype)
        for bi, size in enumerate(valid_sizes):
            valid_w, valid_h = int(size[0]), int(size[1])
            valid_mask[bi, :, :valid_h, :valid_w] = 1
        lum = x.mean(1, keepdim=True)
        mean = float(lum.mean().item())
        contrast = float(lum.std().item())
        grad = float(_gradient_energy(x).item())
        # Continuous source-content safety factors; no target statistics.
        if bool(self.cfg.SOURCE_ADAPTIVE.ENABLED):
            dark_safety = min(1.0, max(0.25, mean / float(self.cfg.SOURCE_ADAPTIVE.DARK_REFERENCE)))
            contrast_safety = min(1.0, max(0.25, contrast / float(self.cfg.SOURCE_ADAPTIVE.CONTRAST_REFERENCE)))
            detail_safety = min(1.0, max(0.25, grad / float(self.cfg.SOURCE_ADAPTIVE.GRADIENT_REFERENCE)))
        else:
            dark_safety = contrast_safety = detail_safety = 1.0

        brightness = (
            random.uniform(*self.cfg.PHOTOMETRIC.BRIGHTNESS)
            if "brightness" in selected_set else 1.0
        )
        if brightness < 1:
            brightness = 1 - (1 - brightness) * dark_safety
        contrast_factor = (
            random.uniform(*self.cfg.PHOTOMETRIC.CONTRAST)
            if "contrast" in selected_set else 1.0
        )
        if contrast_factor < 1:
            contrast_factor = 1 - (1 - contrast_factor) * contrast_safety
        gamma = (
            random.uniform(*self.cfg.PHOTOMETRIC.GAMMA)
            if "gamma" in selected_set else 1.0
        )
        if gamma > 1:
            gamma = 1 + (gamma - 1) * dark_safety
        saturation = (
            random.uniform(*self.cfg.PHOTOMETRIC.SATURATION)
            if "saturation" in selected_set else 1.0
        )

        if "brightness" in selected_set:
            x = (x * brightness).clamp(0, 1)
        if "contrast" in selected_set:
            channel_mean = x.mean((2, 3), keepdim=True)
            x = ((x - channel_mean) * contrast_factor + channel_mean).clamp(0, 1)
        if "saturation" in selected_set:
            gray = x.mean(1, keepdim=True)
            x = (gray + saturation * (x - gray)).clamp(0, 1)
        if "gamma" in selected_set:
            x = x.clamp_min(1e-6).pow(gamma).clamp(0, 1)

        sigma = (
            random.uniform(*self.cfg.DEGRADATION.BLUR_SIGMA)
            if "blur" in selected_set else 0.0
        )
        sigma = min(sigma, float(self.cfg.DEGRADATION.BLUR_SIGMA_MAX))
        noise_std = (
            random.uniform(*self.cfg.DEGRADATION.NOISE_STD)
            if "noise" in selected_set else 0.0
        )
        attenuation = (
            random.uniform(*self.cfg.DEGRADATION.ATTENUATION)
            if "attenuation" in selected_set else 0.0
        )
        protection = 1.0
        if bool(self.cfg.OBJECT_PROTECTION.ENABLED):
            protection = (1.0 - float(self.cfg.OBJECT_PROTECTION.LAMBDA_OBJECT) * obj
                          - float(self.cfg.OBJECT_PROTECTION.LAMBDA_SMALL) * small).clamp(0.15, 1.0)
        if "blur" in selected_set:
            blurred = _blur(x, sigma)
            x = x + protection * (blurred - x)
        if "noise" in selected_set:
            noise = torch.randn_like(x) * noise_std
            x = x + protection * noise
        if "attenuation" in selected_set:
            airlight = x.mean((2, 3), keepdim=True)
            x = x + protection * attenuation * (airlight - x)

        detail_k = (
            random.uniform(*self.cfg.DETAIL.K)
            if "detail" in selected_set else 1.0
        )
        if detail_k < 1:
            detail_k = 1 - (1 - detail_k) * detail_safety
        if "detail" in selected_set:
            low = _blur(x, float(self.cfg.DETAIL.SIGMA))
            detailed = low + detail_k * (x - low)
            x = x + protection * (detailed - x)

        local_coverage = 0.0
        if "local" in selected_set:
            gh, gw = int(self.cfg.LOCAL.GRID_H), int(self.cfg.LOCAL.GRID_W)
            coarse = torch.rand(b, 1, gh, gw, device=x.device, dtype=x.dtype)
            local = F.interpolate(coarse, size=(ph, pw), mode="bilinear", align_corners=False)
            local = _blur(local, float(self.cfg.LOCAL.SMOOTH_SIGMA)).clamp(0, 1)
            local_strength = random.uniform(*self.cfg.LOCAL.STRENGTH)
            local_coverage = float((local > .5).float().mean().item())
            local_variant = (x * (1.0 + local_strength * (local - .5))).clamp(0, 1)
            local_low = _blur(local_variant, float(self.cfg.DETAIL.SIGMA))
            local_variant = (local_low + (1.0 + local_strength * (local - .5)) *
                             (local_variant - local_low)).clamp(0, 1)
            x = x + protection * (local_variant - x)

        x = (x * valid_mask + original * (1.0 - valid_mask)).clamp(0, 1)
        if not bool(torch.isfinite(x).all().item()):
            raise FloatingPointError("C1 augmentation produced NaN/Inf")
        stats = {
            "applied": True, "brightness": brightness, "contrast": contrast_factor,
            "gamma": gamma, "saturation": saturation, "blur_sigma": sigma,
            "noise_std": noise_std, "attenuation": attenuation, "detail_k": detail_k,
            "local_coverage": local_coverage,
            "object_coverage": float(obj.mean().item()),
            "small_coverage": float(small.mean().item()),
            "input_mean": float(original.mean().item()),
            "input_std": float(original.std().item()),
            "augmented_mean": float(x.mean().item()),
            "augmented_std": float(x.std().item()),
            "gradient_before": grad,
            "gradient_after": float(_gradient_energy(x).item()),
            "selected_augmentations": list(selected),
            "augmentation_count": len(selected),
            "selected_groups": sorted(set(
                "photometric" if name in (
                    "brightness", "contrast", "gamma", "saturation"
                ) else "degradation" if name in (
                    "blur", "noise", "attenuation"
                ) else "detail_local"
                for name in selected
            )),
            "skipped_augmentations": [
                name for name in (
                    "brightness", "contrast", "gamma", "saturation",
                    "blur", "noise", "attenuation", "detail", "local"
                ) if name not in selected_set
            ],
            "object_mask": obj, "small_mask": small,
        }
        return (x - 0.5) / 0.5, stats


