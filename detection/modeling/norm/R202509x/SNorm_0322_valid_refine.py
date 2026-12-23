import os
import errno
import torch
import copy
import random
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from detection.modeling.norm.selective_ahdr import extract_ahdr_render_tensor
from torchvision import ops

import numpy as np
from torchvision.ops import boxes as box_ops
from detection.modeling.unet.gate_moe import GatedMoE
from detection.modeling.unet.gate_score import *  # GatedScore, GatedScore_S8, GatedScore_S16
from detection.modeling.unet.Irender import *
from detection.modeling.unet.MedianPool2d import MedianPool2d
from detection.modeling.conV.tconV import tconV
from detection.modeling.HDR.OURS.OHDR import AHDR
from detection.modeling.norm.lib_pert import *
from diagnostics import DiagnosticRecorder
from diagnostics.detection_analysis import boxes_to_masks

from torchvision import transforms as v2
import matplotlib.pyplot as plt

class _AdvSPRenderRecompute(torch.autograd.Function):
    """Checkpoint frozen AHDR while remaining compatible with autograd.grad.

    Unlike torch.utils.checkpoint in the legacy PyTorch used by this project,
    this Function supports an outer torch.autograd.grad call. AHDR parameters
    are frozen in the AdvSP max-stage, so only gradients for x0/x1/x2 are
    recomputed and returned.
    """
    @staticmethod
    def forward(ctx, x0, x1, x2, render_net):
        ctx.render_net = render_net
        ctx.save_for_backward(x0, x1, x2)
        with torch.no_grad():
            result = render_net(x0, x1, x2)
            return extract_ahdr_render_tensor(result)

    _a3_backward_index = 0

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        with torch.enable_grad():
            inputs = tuple(
                tensor.detach().requires_grad_(need)
                for tensor, need in zip(saved, needs)
            )
            result = ctx.render_net(*inputs)
            output = extract_ahdr_render_tensor(result)
            active = [tensor for tensor, need in zip(inputs, needs) if need]
            if active:
                grads_active = torch.autograd.grad(
                    output, active, grad_output,
                    retain_graph=False, create_graph=False,
                    allow_unused=True,
                )
            else:
                grads_active = ()
        grad_iter = iter(grads_active)
        grads = tuple(
            next(grad_iter) if need else None for need in needs
        )
        return grads + (None,)

class _CDFKDJointRenderRecompute(torch.autograd.Function):
    """Checkpoint trainable AHDR and return gradients for its parameters.

    The legacy checkpoint path recomputes AHDR during backward but keeps all
    recomputed activations on GPU. On 24GB cards that overlaps with the
    detector backward state and OOMs. This custom Function recomputes AHDR
    under saved_tensors_hooks so tensors saved by the recomputation live on
    CPU until autograd needs them. AHDR parameters are explicit Tensor inputs,
    therefore their gradients are returned to the outer backward normally.
    """
    @staticmethod
    def forward(ctx, x0, x1, x2, render_net, *params):
        ctx.render_net = render_net
        ctx.params = params
        ctx.save_for_backward(x0, x1, x2)
        with torch.no_grad():
            result = render_net(x0, x1, x2)
            return extract_ahdr_render_tensor(result)

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        input_needs = ctx.needs_input_grad[:3]
        param_needs = ctx.needs_input_grad[4:]
        graph = getattr(torch.autograd, 'graph', None)
        hooks = getattr(graph, 'saved_tensors_hooks', None) if graph is not None else None

        def pack(tensor):
            if not tensor.is_cuda:
                return (None, tensor)
            return (tensor.device, tensor.detach().cpu())

        def unpack(packed):
            device, tensor = packed
            if device is None:
                return tensor
            return tensor.to(device=device)

        class _NoopHooks(object):
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc_value, traceback):
                return False

        hook_ctx = hooks(pack, unpack) if hooks is not None else _NoopHooks()
        with torch.enable_grad():
            inputs = tuple(
                tensor.detach().requires_grad_(need)
                for tensor, need in zip(saved, input_needs)
            )
            with hook_ctx:
                result = ctx.render_net(*inputs)
                output = extract_ahdr_render_tensor(result)

            active = []
            active_slots = []
            for index, (tensor, need) in enumerate(zip(inputs, input_needs)):
                if need:
                    active.append(tensor)
                    active_slots.append(('input', index))
            for index, (param, need) in enumerate(zip(ctx.params, param_needs)):
                if need:
                    active.append(param)
                    active_slots.append(('param', index))

            if active:
                grads_active = torch.autograd.grad(
                    output, active, grad_output,
                    retain_graph=False, create_graph=False,
                    allow_unused=True,
                )
            else:
                grads_active = ()

        input_grads = [None, None, None]
        param_grads = [None] * len(ctx.params)
        for slot, grad in zip(active_slots, grads_active):
            kind, index = slot
            if kind == 'input':
                input_grads[index] = grad
            else:
                param_grads[index] = grad
        return tuple(input_grads) + (None,) + tuple(param_grads)


class AdaptiveSourceAppearanceNormalizer(nn.Module):
    """Bounded 471-parameter appearance correction in [0, 1]."""

    def __init__(self, epsilon=0.05):
        super().__init__()
        self.epsilon = float(epsilon)
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3, 16, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 10, 1, bias=True),
        )
        self.local_branch = nn.Sequential(
            nn.Conv2d(3, 3, 3, padding=1, bias=True),
            nn.Conv2d(3, 12, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(12, 12, 3, padding=1, bias=True),
            nn.Conv2d(12, 3, 1, bias=True),
        )
        # Tiny final projections preserve the near-identity start while
        # avoiding deterministic zero gradients in the upstream branches and
        # identity gate on the first optimization step.
        nn.init.normal_(self.global_branch[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.global_branch[-1].bias)
        nn.init.constant_(self.global_branch[-1].bias[9], -4.0)
        nn.init.normal_(self.local_branch[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.local_branch[-1].bias)

    def _debug_tensor(self, number, label, tensor):
        if not getattr(self, '_debug_trace_active', False):
            return
        detached = tensor.detach()
        if torch.isnan(detached).any() or torch.isinf(detached).any():
            raise RuntimeError(
                '[ASAN DEBUG] non-finite tensor at {} {}'.format(
                    number, label
                )
            )
        print(
            '[ASAN DEBUG] {} {} shape={} dtype={} device={} '
            'contiguous={} min={:.6f} max={:.6f} mean={:.6f}'.format(
                number, label, tuple(detached.shape), detached.dtype,
                detached.device, detached.is_contiguous(),
                float(detached.min().item()),
                float(detached.max().item()),
                float(detached.float().mean().item()),
            ),
            flush=True,
        )
        if (os.environ.get('SNORM_ASAN_DEBUG_SYNC', '0') == '1'
                and detached.is_cuda):
            torch.cuda.synchronize()

    def forward(self, image):
        debug = getattr(self, '_debug_trace_active', False)
        if debug:
            print('[ASAN DEBUG] 05 ASAN forward begin', flush=True)
        params = self.global_branch(image.contiguous())
        exposure = 0.25 * torch.tanh(params[:, 0:1])
        contrast = 1.0 + 0.25 * torch.tanh(params[:, 1:2])
        gamma = torch.exp(0.25 * torch.tanh(params[:, 2:3]))
        gain = 1.0 + 0.15 * torch.tanh(params[:, 3:6])
        bias = 0.05 * torch.tanh(params[:, 6:9])
        alpha = torch.sigmoid(params[:, 9:10])
        self._last_alpha_mean = alpha.mean()
        tone = torch.clamp(image + exposure, 0.0, 1.0)
        tone = torch.pow(tone.clamp(min=1e-6), gamma)
        mean = tone.mean(dim=(2, 3), keepdim=True)
        tone = (tone - mean) * contrast + mean
        tone = torch.clamp(tone * gain + bias, 0.0, 1.0)
        self._debug_tensor(6, 'global branch complete', tone)
        residual = self.epsilon * torch.tanh(
            self.local_branch(image.contiguous())
        )
        self._debug_tensor(7, 'local branch complete', residual)
        restored = torch.clamp(tone + residual, 0.0, 1.0)
        output = (1.0 - alpha) * image + alpha * restored
        if debug:
            self._debug_tensor(8, 'alpha', alpha)
            self._debug_tensor(8, 'gate/fusion complete', output)
        return output


class SNorm(nn.Module):
    """
    0318-op 版本：
    - 继承 SNorm_0322_valid_refine_top 的整体结构
    - 在 eval 分支中增加更多候选局部变换，用于适配雾霾 / 夜晚等复杂光照
      * user_norm_v2 多尺度局部归一化（原有）
      * local_retinex: Retinex 风格局部照度归一化
      * local_gamma_night: 自适应 gamma 夜景增强
      * local_bright_contrast_v2: 局部亮度/对比度变换（原有，但纳入候选）
    由 weight_gen_unet2 对这些候选进行评分并融合。
    """

    def __init__(self):
        super().__init__()
        self.alpha_a = None
        self.alpha_u = None

        self.memory_len = 100
        self.memory_aplpha_a = np.zeros((self.memory_len, 3))
        self.memory_aplpha_u = np.zeros((self.memory_len, 3))
        self.memory_index = 0
        self.memory_loc = 0
        self.ema_rate = 0.85

        self._sigma_mode = os.environ.get('SNORM_SIGMA_MODE', 'fixed')
        if self._sigma_mode == 'spatial':
            self.sigma_weight_pred = nn.Conv2d(3, 1, 1, bias=True)
            nn.init.constant_(self.sigma_weight_pred.bias, float(np.log(0.85 / 0.15)))
        else:
            self.sigma_weight_pred = None

        self.proj_prev = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Sigmoid()
        )

        self.proj_norm_1x1 = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

        # down dims
        self.final_conv = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

        # alpha_ba: 通道 std 尺度；alpha_bu: 通道 mean 偏置（与 update_norm_parameters / calc_mean_std 一致）。
        # 从源域目录估计并写回本文件: python snorm_source_stats.py --config-file <yaml> --source-dirs <dir...> --patch-snorm
        self.alpha_ba = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.alpha_bu = nn.Parameter(torch.zeros(3, dtype=torch.float32), requires_grad=True)

        self.gllc_rate = 0.1
        self.error_thresh = 0.05
        self.first_run = True

        ###########################################
        # self.weight_gen_unet2 = GatedScore_S16(3, 1)
        # self.weight_gen_unet2 = GatedScore_S8(3, 1)
        self.weight_gen_unet2 = GatedScore_SV8(3, 1)

        self.render_net = AHDR(3, 64)

        self._input_normalizer = os.environ.get(
            'SNORM_INPUT_NORMALIZER', 'legacy'
        ).strip().lower()
        if self._input_normalizer not in ('legacy', 'asan', 'identity'):
            raise ValueError(
                'SNORM_INPUT_NORMALIZER must be legacy, asan, or identity; '
                'got %s' % self._input_normalizer
            )
        if (self._input_normalizer == 'identity'
                and os.environ.get(
                    '_SNORM_INPUT_NORMALIZER_IDENTITY_ALLOWED', '0'
                ) != '1'):
            raise RuntimeError(
                'SNORM_INPUT_NORMALIZER=identity is reserved for the '
                'explicit test-only U1 AHDR-only path'
            )
        self.asan = None
        if self._input_normalizer == 'asan':
            self.asan = AdaptiveSourceAppearanceNormalizer(
                epsilon=float(os.environ.get('SNORM_ASAN_EPSILON', '0.05'))
            )

        # D4: E2-preserving final residual adapter.
        # It is applied only after the complete legacy multi-step AHDR path.
        # The final convolution is zero-initialized, therefore D4 at step 0
        # is exactly identical to the loaded E2 function.
        self.d4_adapter = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(8, 3, kernel_size=1, stride=1, padding=0, bias=True),
        )
        nn.init.zeros_(self.d4_adapter[-1].weight)
        nn.init.zeros_(self.d4_adapter[-1].bias)
        self._d4_enabled = os.environ.get('SNORM_EXPERIMENT', 'E0') == 'D4'
        self._d4_alpha = float(os.environ.get('SNORM_D4_ALPHA', '0.05'))
        self._d4_last_stats = None

        # NOTE: 不再使用可学习的 gamma_conv，夜景增强改为纯算法式（基于亮度/照度自适应）

        ###########################################
        self.output_index = 0
        self.medpool = MedianPool2d(kernel_size=3, stride=1, padding=1)

        self.iter_save = 0
        self.iter_test_save = 0
        self.traing_iter_save = 0
        self.traing_iter_scale_save = 0

        # Diagnostics are strictly opt-in. When disabled, no recorder or output
        # directory is created and the original tensor path is preserved.
        self._diag_enabled = os.environ.get('SNORM_DIAG', '0') == '1'
        self._diag_call_index = 0
        self._inference_audit_call_index = 0
        self._adaptive_steps_log_call_index = 0
        self._c2_enabled = False
        self._c2_cue_type = 'high_frequency_residual'
        self._c2_strength = 0.20
        self._c2_cue_scale = 2.0
        self._c2_blur_kernel = 3
        self._c2_last_stats = None

    def configure_structure_guidance(self, enabled=False,
                                     cue_type='high_frequency_residual',
                                     strength=0.20, cue_scale=2.0,
                                     blur_kernel=3):
        """Configure the parameter-free C2 final-step structure correction."""
        if cue_type != 'high_frequency_residual':
            raise ValueError('unsupported C2 structure cue: %s' % cue_type)
        blur_kernel = int(blur_kernel)
        if blur_kernel < 3 or blur_kernel % 2 == 0:
            raise ValueError('C2 BLUR_KERNEL must be an odd integer >= 3')
        if float(strength) < 0.0 or float(strength) > 1.0:
            raise ValueError('C2 STRENGTH must be in [0, 1]')
        if float(cue_scale) <= 0.0:
            raise ValueError('C2 CUE_SCALE must be positive')
        self._c2_enabled = bool(enabled)
        self._c2_cue_type = cue_type
        self._c2_strength = float(strength)
        self._c2_cue_scale = float(cue_scale)
        self._c2_blur_kernel = blur_kernel

    def _apply_structure_guidance(self, base, legacy):
        """Restore missing base high frequencies only at structured pixels.

        C2 leaves the low-frequency AHDR result intact.  The bounded cue is
        derived from the normalized high-frequency magnitude of the original
        SNorm base, then interpolates legacy high frequencies toward the base.
        """
        if not self._c2_enabled:
            return legacy
        padding = self._c2_blur_kernel // 2
        base_low = F.avg_pool2d(
            base, self._c2_blur_kernel, stride=1, padding=padding
        )
        legacy_low = F.avg_pool2d(
            legacy, self._c2_blur_kernel, stride=1, padding=padding
        )
        base_high = base - base_low
        legacy_high = legacy - legacy_low
        magnitude = base_high.abs().mean(dim=1, keepdim=True)
        normalizer = magnitude.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        cue = (magnitude / (self._c2_cue_scale * normalizer)).clamp(0.0, 1.0)
        correction = self._c2_strength * cue * (base_high - legacy_high)
        output = legacy + correction
        self._c2_last_stats = {
            'cue_mean': cue.detach().mean(),
            'cue_max': cue.detach().max(),
            'base_high_abs_mean': base_high.detach().abs().mean(),
            'legacy_high_abs_mean': legacy_high.detach().abs().mean(),
            'correction_abs_mean': correction.detach().abs().mean(),
            'correction_abs_max': correction.detach().abs().max(),
        }
        return output

    def _new_diagnostic_recorder(self):
        if not self._diag_enabled:
            return None
        call_index = self._diag_call_index
        self._diag_call_index += 1
        configured_ids = [
            item.strip()
            for item in os.environ.get('SNORM_DIAG_SAMPLE_IDS', '').split(',')
            if item.strip()
        ]
        if configured_ids:
            if call_index >= len(configured_ids):
                return None
            sample_id = configured_ids[call_index]
        else:
            sample_id = 'sample_%06d' % call_index
        return DiagnosticRecorder(
            output_dir=os.environ.get('SNORM_DIAG_DIR', './diagnostics_output'),
            enabled=True,
            save_tensors=os.environ.get('SNORM_DIAG_SAVE_TENSORS', '0') == '1',
            save_png=os.environ.get('SNORM_DIAG_SAVE_PNG', '1') == '1',
            run_id=os.environ.get('SNORM_DIAG_RUN_ID', 'snorm_eval'),
            sample_id=sample_id,
            call_id='call_%06d' % call_index,
        )

    def _next_inference_audit_ids(self, batch_size):
        """Allocate domain-agnostic per-sample IDs without touching inputs."""
        start = self._inference_audit_call_index
        self._inference_audit_call_index += int(batch_size)
        rank = os.environ.get('RANK', '0')
        if rank == '0':
            return ['sample_%06d' % (start + index)
                    for index in range(int(batch_size))]
        return ['sample_r%s_%06d' % (rank, start + index)
                for index in range(int(batch_size))]

    def _record_inference_audit(self, sample_ids, step, base, raw_render,
                                previous, output,
                                output_before_structure=None):
        """Append detached scalar-only restoration statistics to one CSV."""
        eps = 1e-6
        with torch.no_grad():
            base_d = base.detach()
            raw_d = raw_render.detach()
            previous_d = previous.detach()
            output_d = output.detach()
            reduce_dims = tuple(range(1, output_d.dim()))
            base_scale = base_d.abs().mean(dim=reduce_dims)
            previous_scale = previous_d.abs().mean(dim=reduce_dims)
            step_change = (
                (output_d - previous_d).abs().mean(dim=reduce_dims)
                / (previous_scale + eps)
            )
            raw_to_base = (
                (raw_d - base_d).abs().mean(dim=reduce_dims)
                / (base_scale + eps)
            )
            raw_to_previous = (
                (raw_d - previous_d).abs().mean(dim=reduce_dims)
                / (previous_scale + eps)
            )
            output_to_base = (
                (output_d - base_d).abs().mean(dim=reduce_dims)
                / (base_scale + eps)
            )
            flat_output = output_d.contiguous().view(output_d.size(0), -1)
            output_mean = flat_output.mean(dim=1)
            output_std = flat_output.std(dim=1, unbiased=False)
            if output_before_structure is None:
                structure_delta = output_mean.new_zeros(output_mean.shape)
            else:
                before_d = output_before_structure.detach()
                before_scale = before_d.abs().mean(dim=reduce_dims)
                structure_delta = (
                    (output_d - before_d).abs().mean(dim=reduce_dims)
                    / (before_scale + eps)
                )
            columns = [
                step_change, raw_to_base, raw_to_previous, output_to_base,
                output_mean, output_std, structure_delta,
            ]
            scalar_columns = [value.detach().cpu().tolist()
                              for value in columns]

        audit_dir = os.environ.get(
            'SNORM_INFERENCE_AUDIT_DIR', './debug/snorm_inference_audit'
        )
        os.makedirs(audit_dir, exist_ok=True)
        csv_path = os.path.join(audit_dir, 'inference_audit.csv')
        header = ('sample_id,step,step_change,raw_to_base,'
                  'raw_to_previous,output_to_base,output_mean,output_std,'
                  'structure_delta\n')
        try:
            header_fd = os.open(
                csv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            )
            try:
                os.write(header_fd, header.encode('utf-8'))
            finally:
                os.close(header_fd)
        except OSError as error:
            if error.errno != errno.EEXIST:
                raise

        rows = []
        for index, sample_id in enumerate(sample_ids):
            values = [column[index] for column in scalar_columns]
            rows.append(
                '%s,%d,%s\n' % (
                    sample_id, int(step),
                    ','.join('%.10g' % float(value) for value in values),
                )
            )
        append_fd = os.open(csv_path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(append_fd, ''.join(rows).encode('utf-8'))
        finally:
            os.close(append_fd)

    def _next_adaptive_steps_log_ids(self, batch_size):
        """Allocate rank-qualified IDs independently from inference audit."""
        start = self._adaptive_steps_log_call_index
        self._adaptive_steps_log_call_index += int(batch_size)
        rank = os.environ.get('RANK', '0')
        if rank == '0':
            return ['sample_%06d' % (start + index)
                    for index in range(int(batch_size))]
        return ['sample_r%s_%06d' % (rank, start + index)
                for index in range(int(batch_size))]

    def _record_adaptive_steps_v1(self, sample_ids, d1, threshold,
                                  continue_mask):
        """Append detached scalar routing decisions to a process-safe CSV."""
        d1_values = d1.detach().cpu().tolist()
        continue_values = continue_mask.detach().cpu().tolist()
        log_dir = os.environ.get(
            'SNORM_ADAPTIVE_STEPS_LOG_DIR',
            './debug/snorm_adaptive_steps_v1',
        )
        os.makedirs(log_dir, exist_ok=True)
        csv_path = os.path.join(log_dir, 'adaptive_steps_v1.csv')
        header = 'sample_id,d1,threshold,selected_step\n'
        try:
            header_fd = os.open(
                csv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            )
            try:
                os.write(header_fd, header.encode('utf-8'))
            finally:
                os.close(header_fd)
        except OSError as error:
            if error.errno != errno.EEXIST:
                raise

        rows = []
        for index, sample_id in enumerate(sample_ids):
            selected_step = 5 if bool(continue_values[index]) else 1
            rows.append('%s,%.10g,%.10g,%d\n' % (
                sample_id, float(d1_values[index]), float(threshold),
                selected_step,
            ))
        append_fd = os.open(csv_path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(append_fd, ''.join(rows).encode('utf-8'))
        finally:
            os.close(append_fd)

    def _record_adaptive_steps_v2(self, sample_ids, d1, threshold,
                                  use_step5_mask):
        """Append detached V2 Step5/Step6 routing decisions."""
        d1_values = d1.detach().cpu().tolist()
        use_step5_values = use_step5_mask.detach().cpu().tolist()
        log_dir = os.environ.get(
            'SNORM_ADAPTIVE_STEPS_LOG_DIR',
            './debug/snorm_adaptive_steps_v2',
        )
        os.makedirs(log_dir, exist_ok=True)
        csv_path = os.path.join(log_dir, 'adaptive_steps_v2.csv')
        header = 'sample_id,d1,threshold,selected_step\n'
        try:
            header_fd = os.open(
                csv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            )
            try:
                os.write(header_fd, header.encode('utf-8'))
            finally:
                os.close(header_fd)
        except OSError as error:
            if error.errno != errno.EEXIST:
                raise

        rows = []
        for index, sample_id in enumerate(sample_ids):
            selected_step = 5 if bool(use_step5_values[index]) else 6
            rows.append('%s,%.10g,%.10g,%d\n' % (
                sample_id, float(d1_values[index]), float(threshold),
                selected_step,
            ))
        append_fd = os.open(csv_path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(append_fd, ''.join(rows).encode('utf-8'))
        finally:
            os.close(append_fd)

    @staticmethod
    def _normalized_l1_per_sample(output, base, eps=1e-6):
        reduce_dims = tuple(range(1, output.dim()))
        return (
            (output - base).abs().mean(dim=reduce_dims)
            / (base.abs().mean(dim=reduce_dims) + eps)
        )

    @classmethod
    def _step6_restoration_signal_stats(
            cls, base, step1, step5, step6, adaptive_threshold):
        with torch.no_grad():
            base_d = base.detach()
            step1_d = step1.detach()
            step5_d = step5.detach()
            step6_d = step6.detach()
            reduce_dims = tuple(range(1, base_d.dim()))
            d1 = cls._normalized_l1_per_sample(step1_d, base_d)
            use_step5 = d1 >= float(adaptive_threshold)
            mask = use_step5.view(
                use_step5.size(0), *([1] * (base_d.dim() - 1))
            )
            adaptive_base = torch.where(mask, step5_d, step1_d)
            d6b = cls._normalized_l1_per_sample(step6_d, adaptive_base)
            r6b = (
                (step6_d - base_d).abs().mean(dim=reduce_dims)
                / ((adaptive_base - base_d).abs().mean(
                    dim=reduce_dims
                ) + 1e-6)
            )
            vb = (adaptive_base - base_d).reshape(base_d.size(0), -1)
            v6 = (step6_d - adaptive_base).reshape(base_d.size(0), -1)
            c6 = (
                (vb * v6).sum(dim=1)
                / (
                    vb.norm(p=2, dim=1) * v6.norm(p=2, dim=1)
                    + 1e-6
                )
            )
            d61 = cls._normalized_l1_per_sample(step6_d, step1_d)
            d65 = cls._normalized_l1_per_sample(step6_d, step5_d)
            d5_from_base = cls._normalized_l1_per_sample(step5_d, base_d)
            d6_from_base = cls._normalized_l1_per_sample(step6_d, base_d)
            stats = {
                'd1': d1,
                'adaptive_threshold': d1.new_full(
                    d1.shape, float(adaptive_threshold)
                ),
                'base_step': torch.where(
                    use_step5,
                    d1.new_full(d1.shape, 5.0),
                    d1.new_full(d1.shape, 1.0),
                ),
                'd6b': d6b,
                'r6b': r6b,
                'c6': c6,
                'd61': d61,
                'd65': d65,
                'd1b': d1,
                'd5b': d5_from_base,
                'd6_from_B': d6_from_base,
            }
            for name, tensor in (
                    ('B', base_d), ('O1', step1_d),
                    ('O5', step5_d), ('O6', step6_d)):
                stats[name + '_mean'] = tensor.mean(dim=reduce_dims)
                stats[name + '_std'] = tensor.std(dim=reduce_dims)
            return {
                key: value.detach().cpu().tolist()
                for key, value in stats.items()
            }

    def _clip_internal_params(self):
        self.alpha_ba.data.clamp_(0.1, 10.0)
        self.alpha_bu.data.clamp_(-2.0, 2.0)
        if getattr(self, 'sigma_weight_pred', None) is not None:
            self.sigma_weight_pred.weight.data.clamp_(-10.0, 10.0)
            self.sigma_weight_pred.bias.data.clamp_(-10.0, 10.0)

    def check_nan(self):
        for n, p in self.named_parameters():
            if torch.isnan(p.data).any() or torch.isinf(p.data).any():
                return True
        return False

    def reset_ema(self):
        self.alpha_ba.data.fill_(1.0)
        self.alpha_bu.data.zero_()

    def _apply_input_normalizer(self, feats, legacy_ema=0.0):
        if self._input_normalizer == 'identity':
            # U1 strict ablation: no clamp, rescale, normalization, clone,
            # detach, or other tensor transformation.
            return feats
        if self._input_normalizer == 'legacy':
            return self.user_norm_v2(
                feats, mode=0, kernel_sz_set=[1, 1],
                w_a=1.0, w_u=1.0, ema=legacy_ema,
            )
        if self.asan is None:
            raise RuntimeError('ASAN input normalizer is not initialized')
        return self.norm_forward(self.asan(self.norm_back(feats)))

    @staticmethod
    def _asan_ssim_loss(prediction, target, eps=1e-6):
        mu_x = F.avg_pool2d(prediction, 3, 1, 1)
        mu_y = F.avg_pool2d(target, 3, 1, 1)
        sigma_x = F.avg_pool2d(prediction * prediction, 3, 1, 1) - mu_x * mu_x
        sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(prediction * target, 3, 1, 1) - mu_x * mu_y
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        numerator = ((2.0 * mu_x * mu_y + c1)
                     * (2.0 * sigma_xy + c2))
        denominator = ((mu_x * mu_x + mu_y * mu_y + c1)
                       * (sigma_x + sigma_y + c2) + eps)
        return 1.0 - (numerator / denominator).mean()

    @staticmethod
    def _asan_edge_loss(prediction, target):
        return (
            F.l1_loss(
                prediction[:, :, :, 1:] - prediction[:, :, :, :-1],
                target[:, :, :, 1:] - target[:, :, :, :-1],
            )
            + F.l1_loss(
                prediction[:, :, 1:, :] - prediction[:, :, :-1, :],
                target[:, :, 1:, :] - target[:, :, :-1, :],
            )
        )

    @staticmethod
    def _asan_smooth_field(image, minimum, maximum):
        noise = torch.rand(
            image.size(0), 1, max(2, image.size(2) // 32),
            max(2, image.size(3) // 32),
            device=image.device, dtype=image.dtype,
        )
        field = F.interpolate(
            noise, size=image.shape[-2:], mode='bilinear',
            align_corners=False,
        )
        return minimum + (maximum - minimum) * field

    def _asan_record_degradation(self, name):
        counts = getattr(self, '_asan_degradation_counts', None)
        if counts is None:
            counts = {
                'haze_count': 0,
                'lowlight_count': 0,
                'color_count': 0,
                'contrast_count': 0,
                'mixed_chain_count': 0,
            }
            self._asan_degradation_counts = counts
        counts[name] += 1

    def asan_degradation_counts(self):
        counts = getattr(self, '_asan_degradation_counts', {})
        return {
            'haze_count': int(counts.get('haze_count', 0)),
            'lowlight_count': int(counts.get('lowlight_count', 0)),
            'color_count': int(counts.get('color_count', 0)),
            'contrast_count': int(counts.get('contrast_count', 0)),
            'mixed_chain_count': int(counts.get('mixed_chain_count', 0)),
        }

    def _asan_degrade_source(self, clean, mode):
        degradation_preset = os.environ.get(
            'SNORM_ASAN_DEGRADATION', 'mixed'
        ).strip().lower()
        no_lowlight_active = degradation_preset == 'no_lowlight'
        no_adverse_prior_active = (
            degradation_preset == 'no_adverse_prior'
        )
        if mode == 'no_adverse_prior':
            names = ('color', 'contrast')
            order = torch.randperm(len(names))
            first_name = names[int(order[0].item())]
            second_name = names[int(order[1].item())]
            self._asan_record_degradation('mixed_chain_count')
            first, _ = self._asan_degrade_source(clean, first_name)
            second, _ = self._asan_degrade_source(first, second_name)
            return second, 'no_adverse_prior_{}_{}'.format(
                first_name, second_name
            )
        if mode == 'no_lowlight':
            names = ('haze', 'color', 'contrast')
            order = torch.randperm(len(names))[:2]
            first_name = names[int(order[0].item())]
            second_name = names[int(order[1].item())]
            self._asan_record_degradation('mixed_chain_count')
            first, _ = self._asan_degrade_source(clean, first_name)
            second, _ = self._asan_degrade_source(first, second_name)
            return second, 'no_lowlight_{}_{}'.format(
                first_name, second_name
            )
        if mode == 'mixed':
            names = ('haze', 'low_light', 'color', 'contrast')
            order = torch.randperm(len(names))[:2]
            first_name = names[int(order[0].item())]
            second_name = names[int(order[1].item())]
            self._asan_record_degradation('mixed_chain_count')
            first, _ = self._asan_degrade_source(clean, first_name)
            second, _ = self._asan_degrade_source(first, second_name)
            return second, 'mixed_{}_{}'.format(first_name, second_name)
        if mode == 'haze' and no_adverse_prior_active:
            raise RuntimeError(
                'NoAdversePrior prohibits the haze degradation branch'
            )
        if mode == 'low_light' and (
                no_lowlight_active or no_adverse_prior_active):
            raise RuntimeError(
                '%s prohibits the low_light degradation branch'
                % (
                    'NoAdversePrior'
                    if no_adverse_prior_active else 'NoLowLight'
                )
            )
        rand = lambda channels=1: torch.rand(
            clean.size(0), channels, 1, 1,
            device=clean.device, dtype=clean.dtype,
        )
        if mode == 'haze':
            self._asan_record_degradation('haze_count')
            transmission = self._asan_smooth_field(clean, 0.35, 0.90)
            atmosphere = 0.70 + 0.30 * rand(3)
            degraded = clean * transmission + atmosphere * (1.0 - transmission)
        elif mode == 'low_light':
            self._asan_record_degradation('lowlight_count')
            exposure = 0.20 + 0.55 * rand()
            gamma = 1.30 + 1.20 * rand()
            illumination = self._asan_smooth_field(clean, 0.55, 1.0)
            color = 0.80 + 0.40 * rand(3)
            degraded = (
                torch.pow(clean.clamp(min=1e-6), gamma)
                * exposure * illumination * color
            )
            degraded = degraded + torch.randn_like(clean) * (0.02 * rand())
        elif mode == 'color':
            self._asan_record_degradation('color_count')
            degraded = (
                clean * (0.70 + 0.60 * rand(3))
                * (0.65 + 0.70 * rand())
                + (-0.10 + 0.20 * rand(3))
            )
        elif mode == 'contrast':
            self._asan_record_degradation('contrast_count')
            factor = 0.45 + 0.50 * rand()
            mean = clean.mean(dim=(2, 3), keepdim=True)
            degraded = mean + factor * (clean - mean)
        else:
            raise ValueError(
                'SNORM_ASAN_DEGRADATION must be haze, low_light, color, '
                'contrast, mixed, no_lowlight, or no_adverse_prior; '
                'got %s' % mode
            )
        return torch.clamp(degraded, 0.0, 1.0), mode

    def asan_training_objective(self, feats):
        if self.asan is None or self._input_normalizer != 'asan':
            raise RuntimeError(
                'ASAN_A0 objective requires SNORM_INPUT_NORMALIZER=asan'
            )
        debug = not getattr(self, '_asan_debug_objective_seen', False)
        sync_debug = os.environ.get('SNORM_ASAN_DEBUG_SYNC', '0') == '1'

        def stage(number, label, tensor=None):
            if not debug:
                return
            print(
                '[ASAN DEBUG] {:02d} {}'.format(number, label),
                flush=True,
            )
            if tensor is not None:
                detached = tensor.detach()
                if (torch.isnan(detached).any()
                        or torch.isinf(detached).any()):
                    raise RuntimeError(
                        '[ASAN DEBUG] non-finite tensor at {:02d} {}'
                        .format(number, label)
                    )
                print(
                    '[ASAN DEBUG] tensor={} shape={} dtype={} device={} '
                    'contiguous={} min={:.6f} max={:.6f} mean={:.6f}'
                    .format(
                        label, tuple(detached.shape), detached.dtype,
                        detached.device, detached.is_contiguous(),
                        float(detached.min().item()),
                        float(detached.max().item()),
                        float(detached.float().mean().item()),
                    ),
                    flush=True,
                )
                if sync_debug and detached.is_cuda:
                    torch.cuda.synchronize()

        stage(2, 'enter asan_training_objective')
        clean = self.norm_back(feats).detach().contiguous()
        stage(3, 'source image ready', clean)
        with torch.no_grad():
            degraded, sampled_mode = self._asan_degrade_source(
                clean,
                os.environ.get(
                    'SNORM_ASAN_DEGRADATION', 'mixed'
                ).strip().lower(),
            )
        degraded = degraded.detach().contiguous()
        stage(4, 'degradation complete', degraded)
        self.asan._debug_trace_active = debug
        restored = self.asan(degraded)
        self.asan._debug_trace_active = False
        alpha_mean = self.asan._last_alpha_mean
        identity = self.asan(clean)
        loss_rec = F.l1_loss(restored, clean)
        stage(9, 'rec loss complete', loss_rec)
        loss_ssim = self._asan_ssim_loss(restored, clean)
        stage(10, 'ssim loss complete', loss_ssim)
        loss_edge = self._asan_edge_loss(restored, clean)
        stage(11, 'edge loss complete', loss_edge)
        loss_identity = F.l1_loss(identity, clean)
        stage(12, 'identity loss complete', loss_identity)
        weighted_ssim = float(os.environ.get(
            'SNORM_ASAN_LAMBDA_SSIM', '0.2'
        )) * loss_ssim
        weighted_edge = float(os.environ.get(
            'SNORM_ASAN_LAMBDA_EDGE', '0.1'
        )) * loss_edge
        weighted_identity = float(os.environ.get(
            'SNORM_ASAN_LAMBDA_ID', '0.5'
        )) * loss_identity
        loss_total = (
            loss_rec + weighted_ssim + weighted_edge + weighted_identity
        )
        stage(13, 'objective assembled', loss_total)
        self._asan_debug_objective_seen = True
        # loss_dict contains only the optimization objective. The output
        # contract keeps graph-bearing components for explicit trainer audit.
        losses = {'asan_total': loss_total}
        stats = {
            'degradation': sampled_mode,
            'loss_total': loss_total,
            'loss_rec': loss_rec,
            'loss_ssim': loss_ssim,
            'loss_edge': loss_edge,
            'loss_identity': loss_identity,
            'alpha_mean': alpha_mean,
            'debug_first': debug,
        }
        if (os.environ.get(
                'SNORM_ASAN_FEATURE_CONSISTENCY', '0') == '1'
                or os.environ.get(
                    'SNORM_ASAN_AHDR_DET_SUPERVISION', '0') == '1'
                or os.environ.get(
                    'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0') == '1'):
            # Detector features consume the same [-1, 1] representation as
            # formal inference.  The clean tensor is a detached reference;
            # the restored tensor retains the ASAN graph.
            stats['_feature_clean_input'] = self.norm_forward(
                clean
            ).detach()
            stats['_feature_restored_input'] = self.norm_forward(restored)
        if os.environ.get(
                'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0') == '1':
            stats['_a4_clean_rgb'] = clean.detach()
            stats['_a4_degraded_rgb'] = degraded.detach()
            stats['_a4_restored_rgb'] = restored
        return losses, stats

    def forward(self, feats, use_moe=False, use_moe_fusion=False, moe_mode=0, moe_mark=None, targets=None, force_eval_render=False, d1_det_checkpoint=False, cdfkd_joint_checkpoint=False, pre_normalized_input=False, a3_grad_checkpoint=False, a4_legacy_teacher=False):
        self._d1_det_checkpoint_active = bool(d1_det_checkpoint)
        self._cdfkd_joint_checkpoint_active = bool(cdfkd_joint_checkpoint)
        self._a3_grad_checkpoint_active = bool(a3_grad_checkpoint)
        ################## segnet ####################
        if self.training and not force_eval_render:
            # global
            if moe_mode == 0:
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=1.0)
                feats_0_w = F.interpolate(feats_0, size=(feats_0.size(-2) // 2, feats_0.size(-1) // 2),
                                          mode='bilinear', align_corners=False)
                scores_w0 = self.weight_gen_unet2(feats_0_w.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats_0.size(-2), feats_0.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_0
                output_dict = {'feature_dict': [output], 'weight_dict': [scores_w0]}
                self.iter_save = (self.iter_save + 1) % 2000
                return output, output_dict

            # per local
            elif moe_mode == 1:
                kernel_sz_set = [
                    [3, 5],
                    [5, 3],
                    [7, 11],
                    [11, 7],
                    [10, 20],
                    [20, 10],
                ]
                sz_index_set = random.sample(range(0, len(kernel_sz_set)), 1)
                kernel_sz_set_u = kernel_sz_set[sz_index_set[0]]
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=kernel_sz_set_u,
                                            w_a=1.0, w_u=1.0, ema=0.85)
                feats_0_w = F.interpolate(feats_0, size=(feats_0.size(-2) // 2, feats_0.size(-1) // 2),
                                          mode='bilinear', align_corners=False)
                scores_w0 = self.weight_gen_unet2(feats_0_w.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats_0.size(-2), feats_0.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_0
                output_dict = {'feature_dict': [output], 'weight_dict': [scores_w0]}
                return output, output_dict

            # local（训练阶段仍维持原结构）
            elif moe_mode == 2:
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=1.0)
                scores_w0 = self.weight_gen_unet2(feats_0.detach()).softmax(dim=1)[:, 1:]
                save_im0 = feats_0.clone()

                kernel_sz_set = [
                    [3, 5],
                    [5, 3],
                    [7, 11],
                    [11, 7],
                ]

                w_au = [
                    [1.0, 1.0, 0.9],
                ]

                error_thresh_0 = 0.0
                error_thresh_1 = 0.0

                scores_up = scores_w0.clone() * 1.0
                final_mask = torch.zeros((1, feats_0.size(1), feats_0.size(-2), feats_0.size(-1))).to(feats_0.device)
                medpool_0 = MedianPool2d(kernel_size=3, stride=1, padding=1)
                medpool_1 = nn.MaxPool2d(kernel_size=11, stride=1, padding=5)
                medpool_2 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
                scores_w0 = medpool_0(scores_w0)
                scores_up = medpool_0(scores_up)

                feats_mem = []
                scores_mem = []
                feats_g = feats_0.clone()

                for idx_k in range(len(w_au)):
                    for idx_ in range(len(kernel_sz_set)):
                        feats_ = self.user_norm_v2(
                            feats_g,
                            kernel_sz_set=kernel_sz_set[idx_],
                            w_a=w_au[idx_k][0],
                            w_u=w_au[idx_k][1],
                            ema=0.85,
                            eps=1e-5,
                        )
                        scores_w = self.weight_gen_unet2(feats_.detach()).softmax(dim=1)[:, 1:]
                        scores_w = medpool_0(scores_w)

                        mask_0 = scores_w - scores_w0 >= error_thresh_0
                        mask_1 = scores_w - scores_up >= error_thresh_1
                        mask = (mask_0.float() * mask_1.float()).float()
                        mask = medpool_1(mask)

                        scores_up = scores_up * (1 - mask) + scores_w * mask
                        mask = F.interpolate(mask, size=(feats_.size(-2), feats_.size(-1)),
                                             mode='bicubic', align_corners=False)
                        feats_0 = feats_0 * (1 - mask) + feats_ * mask

                        feats_mem.append(feats_0.detach().clone())
                        scores_mem.append(scores_up.detach().clone())

                scores_mem_t = torch.cat(scores_mem, dim=1)
                weights = scores_mem_t / (scores_mem_t.sum(dim=1, keepdim=True) + 1e-5)
                weights = F.interpolate(weights, size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
                                         mode='bicubic', align_corners=False)

                final_feats = 0.0
                for f_idx in range(len(feats_mem)):
                    final_feats = final_feats + feats_mem[f_idx] * weights[:, f_idx:f_idx + 1]
                output = 0.1 * feats_g + 0.9 * final_feats
                output_dict = {'feature_dict': [final_feats], 'weight_dict': scores_mem}
                return output, output_dict

            elif moe_mode == 3:
                feats_0 = self.user_norm(feats, mode=0)
                scores_w0 = self.weight_gen_unet2(feats_0.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats_0.size(-2), feats_0.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = self.final_conv(feats_0)

                feats_ss = feats_0 * 1
                scores_ws = (scores_w0 * 1).sigmoid()
                weight_dict = [scores_w0]
                index_list = [1, 2, 3, 4]
                for idx_ in range(len(index_list)):
                    mode_idx = index_list[idx_]
                    feats_ = self.user_norm(feats, mode=mode_idx)
                    scores_w = self.weight_gen_unet2(feats_).sigmoid().detach()

                    scores_w = F.interpolate(scores_w, size=(feats_.size(-2), feats_.size(-1)),
                                             mode='bilinear', align_corners=False)

                    mask = ((scores_w - scores_ws) > self.error_thresh).float()
                    feats_ss = feats_ss * (1 - mask) + feats_ * mask
                    scores_ws = scores_ws * (1 - mask) + scores_w * mask

                output = self.final_conv(feats_0)
                output_0 = self.final_conv(feats_ss)
                feature_dict = [output, output_0]
                output_dict = {'feature_dict': feature_dict, 'weight_dict': weight_dict, 'output_0': output_0}
                return output, output_dict

            elif moe_mode == 4:
                scores_w0 = self.weight_gen_unet2(feats.detach())
                output = feats
                scores_w0 = F.interpolate(scores_w0, size=(feats.size(-2), feats.size(-1)),
                                          mode='bilinear', align_corners=False)
                output_dict = {'feature_dict': [output], 'weight_dict': [scores_w0]}
                self.iter_save = (self.iter_save + 1) % 2000
                return output, output_dict

            ################## render ####################
            elif moe_mode == 5:
                index_list = [1, 2, 3, 4, 5]
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=0.7)
                scores_w0 = self.weight_gen_unet2(feats_0).sigmoid()
                save_im0 = feats_0.clone()

                kernel_sz_set = [
                    [3, 5],
                    [5, 3],
                    [7, 11],
                    [11, 7],
                ]

                w_au = [
                    [1.0, 1.0, 0.5],
                ]

                error_thresh_0 = 0.0
                error_thresh_1 = 0.0

                scores_up = scores_w0.clone() * 1.0
                final_mask = torch.zeros((1, feats_0.size(1), feats_0.size(-2), feats_0.size(-1))).to(feats_0.device)
                medpool_0 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
                medpool_1 = nn.MaxPool2d(kernel_size=11, stride=1, padding=5)

                scores_w0 = medpool_0(scores_w0)
                scores_up = medpool_0(scores_up)

                feats_mem = []
                scores_mem = []
                for idx_k in range(len(w_au)):
                    for idx_ in range(len(kernel_sz_set)):
                        feats_ = self.user_norm_v2(
                            feats,
                            kernel_sz_set=kernel_sz_set[idx_],
                            w_a=w_au[idx_k][0],
                            w_u=w_au[idx_k][1],
                            ema=0.7,
                            eps=1e-5,
                        )
                        scores_w = self.weight_gen_unet2(feats_).sigmoid()
                        scores_w = medpool_0(scores_w)

                        mask_0 = scores_w - scores_w0 > error_thresh_0
                        mask_1 = scores_w - scores_up > error_thresh_1
                        mask_2 = scores_w - scores_w0 > 0
                        mask = (mask_0.float() * mask_1.float() * mask_2.float() > 0.1).float()
                        mask = mask_0.float()
                        mask = medpool_1(mask)

                        scores_lup = scores_up * (1 - mask) + scores_w * mask
                        mask = F.interpolate(mask, size=(feats_.size(-2), feats_.size(-1)),
                                             mode='bilinear', align_corners=False)
                        feats_l0 = feats_0 * (1 - mask) + feats_ * mask

                        feats_mem.append(feats_l0)
                        scores_mem.append(scores_lup)

                scores_mem_t = torch.cat(scores_mem, dim=1)
                scores_mem_t = scores_mem_t - torch.topk(scores_mem_t, 1, dim=1)[0][:, 0:]
                scores_mem_t = torch.clip(scores_mem_t * 1.2, min=0.0, max=0.8)
                scores_mem_t = torch.exp(scores_mem_t)
                weights = scores_mem_t / (scores_mem_t.sum(dim=1, keepdim=True) + 1e-5)
                weights = F.interpolate(weights, size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
                                         mode='bilinear', align_corners=False)

                final_feats = 0.0
                for f_idx in range(len(feats_mem)):
                    final_feats = final_feats + feats_mem[f_idx] * weights[:, f_idx:f_idx + 1]

                output = self.render_net(final_feats)
                output_dict = {'feature_dict': [final_feats], 'weight_dict': scores_mem}
                return output, output_dict

            elif moe_mode == 7:
                _ema_eval = float(os.environ.get('SNORM_EMA', '0.85'))
                feats_n = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=_ema_eval)
                feats_raw = self.norm_back(feats_n)
                # 空间分区域退化策略：雾天退化 + 夜晚退化 + 保留干净区域
                # 单步渲染，不使用多步迭代
                if moe_mark == 0:
                    # 空间分区域退化：雾天偏向
                    feats_deg0, feats_deg1, feats_guide = spatial_fog_night_degrade(feats_raw)
                    attn_masks = torch.ones_like(feats_raw)
                    output, out_dicts = self.render_net(feats_deg0, feats_deg1, feats_guide)

                elif moe_mark == 1:
                    # 空间分区域退化：随机交换两版本位置
                    feats_deg0, feats_deg1, feats_guide = spatial_fog_night_degrade(feats_raw)
                    attn_masks = torch.ones_like(feats_raw)
                    loc_mark = random.randint(0, 1)
                    if loc_mark == 0:
                        output, out_dicts = self.render_net(feats_deg1, feats_deg0, feats_guide)
                    else:
                        output, out_dicts = self.render_net(feats_deg0, feats_deg1, feats_guide)

                elif moe_mark == 2:
                    # 更强退化：增加退化强度
                    feats_deg0, feats_deg1, feats_guide = spatial_fog_night_degrade(feats_raw)
                    # 二次退化增强
                    feats_deg0, _, _ = spatial_fog_night_degrade(feats_deg0)
                    feats_deg1, _, _ = spatial_fog_night_degrade(feats_deg1)
                    attn_masks = torch.ones_like(feats_raw)
                    output, out_dicts = self.render_net(feats_deg0, feats_deg1, feats_guide)

                else:
                    # 轻微退化：仅施加单种退化
                    feats_deg0, feats_deg1, feats_guide = spatial_fog_night_degrade(feats_raw)
                    # 用原始特征作为guide，减少退化干扰
                    output, out_dicts = self.render_net(feats_deg0, feats_deg1, feats_raw)
                    attn_masks = torch.ones_like(feats_raw)

                output_dict = {'feature_dict':[None], 'weight_dict':[None], 'attn':out_dicts['attn'], 'attn_masks':attn_masks}
                return output, output_dict

            ################## wo transformation ####################
            elif moe_mode == 100:
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=1.0)
                feats_0_w = F.interpolate(feats_0, size=(feats_0.size(-2) // 2, feats_0.size(-1) // 2),
                                          mode='bilinear', align_corners=False)
                scores_w0 = self.weight_gen_unet2(feats_0_w.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats_0.size(-2), feats_0.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_0
                output_dict = {'feature_dict': [output], 'weight_dict': [scores_w0], 'targets_s': targets}
                return feats, output_dict

            elif moe_mode == 101:
                feats_0 = self.user_norm_v2(feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, ema=1.0)

                feats_s, targets_s = self.random_scale_center_crop(feats_0, targets)

                self.traing_iter_scale_save = (self.traing_iter_scale_save + 1) % 20
                name = str(self.traing_iter_scale_save).zfill(4)
                file_name = './samples/training/' + name + '.png'
                self.visualize_and_save(feats_s[0], targets_s[0], file_name)

                scores_w0 = self.weight_gen_unet2(feats_s.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats.size(-2), feats.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_s
                # 可视化训练阶段夜间模拟后的输出（周期保存，避免频繁IO）
                self.traing_iter_save = (self.traing_iter_save + 1) % 20
                if self.traing_iter_save == 0 and targets_s is not None and len(targets_s) > 0:
                    file_name = './samples/training/night_sim/moe200_output.png'
                    self.visualize_and_save(output[0], targets_s[0], file_name, title='moe200_output')
                output_dict = {'feature_dict': [output], 'weight_dict': [scores_w0], 'targets_s': targets_s}
                return output, output_dict

            ################## global+local ####################
            elif moe_mode == 200:
                feats_aug = self._snorm_random_full_bc_aug(feats, p=1.0)
                # 训练阶段显式注入夜间退化，避免仅学到雾霾/亮度扰动。
                if random.random() < 0.65:
                    feats_aug = self.local_night_degrade(feats_aug)
                
                feats_g = self.global_norm(feats_aug)
                kernel_sz_set_t = [
                    [1, 1, 1.0],
                    [3, 3, 1.0],
                    [5, 5, 1.0],
                    #[15, 15, 1.0],
                ]
                feats_restore, output_dict, feats_mem = self._snorm_restore_from_aug(
                    feats_g,
                    kernel_sz_set_t=kernel_sz_set_t,
                )
                
                feats_rec = self.render_net(feats_restore)
                #feats_l = feats_restore
                
                
                feats_s, targets_s = self.random_scale_center_crop(feats_g, targets)

                scores_w0 = self.weight_gen_unet2(feats_s.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats.size(-2), feats.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_s
                
                # 在该分支返回前可视化output，按周期保存避免IO过重
                '''
                self.traing_iter_save = (self.traing_iter_save + 1) % 2
                if self.traing_iter_save == 0 and targets_s is not None and len(targets_s) > 0:
                    self.output_index += 1
                    file_name = f'./samples/training/night_sim/moe200_output_{self.output_index:06d}.png'
                    vis_our = output[0] * 0.5 + 0.5
                    self.visualize_and_save(vis_our, targets_s[0], file_name, title='moe200_output')
                '''
                output_dict = {
                    'feature_dict': [output],
                    'weight_dict': [scores_w0],
                    'targets_s': targets_s,
                    'feats_rec': feats_rec,
                    'feats_g': feats_g,
                    'feats_restore': feats_restore,
                }
                return output, output_dict

            elif moe_mode == 300:
                kernel_sz_set = [
                    [1, 1],
                    [3, 3],
                    [5, 5],
                    #[7, 7],
                    #[11, 7],
                    #[10, 20],
                    #[20, 10],
                ]

                #if random.random() < 0.5:
                #    feats_g = self.global_norm(feats)
                #else:
                #    feats_g = feats
                #feats_g = feats
                feats_g = self.global_norm(feats)
                #feats_rec = self.render_net(feats_g)
                sz_index_set = random.sample(range(0, len(kernel_sz_set)), 1)
                kernel_sz_set_u = kernel_sz_set[sz_index_set[0]]
                if random.random() < 0.8:
                    '''
                    feats_l = self.user_norm_bright_contrast(feats_g, mode=0,
                                                            kernel_sz_set=kernel_sz_set_u, ema=1.0,
                                                            #brightness_range=(0.35, 0.95),
                                                            #contrast_range=(0.5, 1.2)
                                                            )
                    '''

                    feats_l = self.user_norm_bright_contrast(
                        feats_g,
                        mode=0,
                        kernel_sz_set=kernel_sz_set_u,
                        ema=1.0,
                        w_a=1.0,
                        w_u=0.75,
                        brightness_range=(-0.45, 0.25),
                        contrast_range=(0.55, 1.15),
                    )
                else:
                    feats_l = feats_g

                #if random.random() < 0.65:
                #    feats_l = self.local_night_degrade(feats_l)

                #feats_s, targets_s = self.random_scale_center_crop(feats_l, targets)
                if random.random() < 0.5:
                    feats_s, targets_s = self.random_scale_center_crop(feats_l, targets)
                else:
                    feats_s = feats_l
                    targets_s = targets

                #feats_s = feats
                #targets_s = targets

                scores_w0 = self.weight_gen_unet2(feats_s.detach())
                scores_w0 = F.interpolate(scores_w0, size=(feats.size(-2), feats.size(-1)),
                                          mode='bilinear', align_corners=False)
                output = feats_s
                output_dict = {
                    'feature_dict': [output],
                    'weight_dict': [scores_w0],
                    'targets_s': targets_s,
                    'feats_rec': feats_rec,
                    'feats_g': feats_g,
                }
                return output, output_dict

        else:
            _ablation = os.environ.get('SNORM_ABLATION', 'full')
            _asan_source_step_audit = (
                os.environ.get('SNORM_ASAN_SOURCE_STEP_AUDIT', '0') == '1'
            )
            _asan_alpha_oracle_audit = (
                os.environ.get('SNORM_ASAN_ALPHA_ORACLE_AUDIT', '0') == '1'
            )
            _u2_d1_rep_diagnostic = (
                os.environ.get(
                    'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC', '0'
                ) == '1'
            )
            if _u2_d1_rep_diagnostic:
                if (self.training
                        or self._input_normalizer != 'identity'
                        or os.environ.get(
                            '_SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC_ALLOWED', '0'
                        ) != '1'):
                    raise RuntimeError(
                        'U2-D1 representation diagnostic requires the '
                        'explicit identity-normalized source-only '
                        '--test-only authorization path'
                    )
            if _asan_source_step_audit or _asan_alpha_oracle_audit:
                if (self.training
                        or self._input_normalizer != 'asan'
                        or (
                            _asan_source_step_audit
                            and os.environ.get(
                                '_SNORM_ASAN_SOURCE_STEP_AUDIT_ALLOWED', '0'
                            ) != '1'
                        )
                        or (
                            _asan_alpha_oracle_audit
                            and os.environ.get(
                                '_SNORM_ASAN_ALPHA_ORACLE_AUDIT_ALLOWED', '0'
                            ) != '1'
                        )):
                    raise RuntimeError(
                        'ASAN source diagnostic requires the explicit '
                        'source-only --test-only authorization path'
                    )
                _degradation_mode = os.environ.get(
                    'SNORM_ASAN_DEGRADATION', 'mixed'
                ).strip().lower()
                with torch.no_grad():
                    _source_clean = self.norm_back(feats)
                    _source_degraded, _ = self._asan_degrade_source(
                        _source_clean, _degradation_mode
                    )
                    _normalizer_input = self.norm_forward(
                        _source_degraded.detach()
                    )
                feats_0 = self._apply_input_normalizer(
                    _normalizer_input, legacy_ema=0.0
                )
            elif a4_legacy_teacher:
                if (os.environ.get(
                        'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0') != '1'
                        or not self.training
                        or not force_eval_render):
                    raise RuntimeError(
                        'a4_legacy_teacher is reserved for read-only A4 '
                        'training guidance'
                    )
                feats_0 = self.user_norm_v2(
                    feats, mode=0, kernel_sz_set=[1, 1],
                    w_a=1.0, w_u=1.0, ema=0.0,
                )
            elif pre_normalized_input:
                if (os.environ.get(
                        'SNORM_ASAN_AHDR_DET_SUPERVISION', '0') != '1'
                        or not self.training
                        or not force_eval_render):
                    raise RuntimeError(
                        'pre_normalized_input is reserved for differentiable '
                        'ASAN A3 training'
                    )
                # feats is exactly norm_forward(ASAN(degraded source)).
                # Skip only the duplicate ASAN application; the original
                # fixed-Step6 SNorm/AHDR path below is unchanged.
                feats_0 = feats
            else:
                feats_0 = self._apply_input_normalizer(
                    feats, legacy_ema=0.0
                )
            _asan_alpha_anchor = (
                feats_0.detach() if _asan_alpha_oracle_audit else None
            )
            save_im0 = feats_0.clone()

            _kernel_mode = os.environ.get('SNORM_KERNEL_MODE', 'default')
            if _kernel_mode == 'default':
                kernel_sz_set = [
                    [3,3],[7,7],[11,11],[15,15],[19,19]
                ]
            elif _kernel_mode == 'dense_small':
                kernel_sz_set = [
                    [3,3],[5,5],[9,9],[13,13],[17,17]
                ]
            elif _kernel_mode == 'no_small':
                kernel_sz_set = [
                    [5,5],[9,9],[13,13],[17,17],[21,21]
                ]
            elif _kernel_mode == 'four':
                kernel_sz_set = [
                    [3,3],[7,7],[11,11],[15,15]
                ]
            elif _kernel_mode == 'three':
                kernel_sz_set = [
                    [3,3],[11,11],[19,19]
                ]
            elif _kernel_mode == 'six':
                kernel_sz_set = [
                    [3,3],[5,5],[7,7],[11,11],[15,15],[19,19]
                ]
            elif _kernel_mode == 'asym':
                kernel_sz_set = [
                    [3,5],[5,3],[7,11],[11,7],[13,13]
                ]
            else:
                kernel_sz_set = [
                    [3,3],[7,7],[11,11],[15,15],[19,19]
                ]

            w_au = [
                    [1.0, 1.0, 0.5],
            ]

            _lambda_stat_raw = os.environ.get(
                'SNORM_LAMBDA_STAT_ABLATION', 'off'
            ).strip()
            _lambda_stat_ablation = None
            if _lambda_stat_raw.lower() != 'off':
                try:
                    _lambda_stat_ablation = float(_lambda_stat_raw)
                except ValueError:
                    raise ValueError(
                        'SNORM_LAMBDA_STAT_ABLATION must be off or a '
                        'finite float in [0, 1]'
                    )
                if (not np.isfinite(_lambda_stat_ablation)
                        or _lambda_stat_ablation < 0.0
                        or _lambda_stat_ablation > 1.0):
                    raise ValueError(
                        'SNORM_LAMBDA_STAT_ABLATION must be a finite float '
                        'in [0, 1], got %s' % _lambda_stat_raw
                    )
                if (self.training
                        or os.environ.get(
                            '_SNORM_LAMBDA_STAT_ABLATION_ALLOWED', '0'
                        ) != '1'):
                    raise RuntimeError(
                        'SNORM_LAMBDA_STAT_ABLATION is allowed only by the '
                        'explicit --test-only Official E2 evaluation path'
                    )

            feats_mem = []
            for idx_k in range(len(w_au)):
                for idx_ in range(len(kernel_sz_set)):
                    if _lambda_stat_ablation is None:
                        _ema_eval = float(os.environ.get(
                            'SNORM_EMA', '0.85'
                        ))
                    else:
                        _ema_eval = _lambda_stat_ablation
                    feats_ = self.user_norm_v2(feats_0, kernel_sz_set=kernel_sz_set[idx_],
                                               w_a=w_au[idx_k][0], w_u=w_au[idx_k][1],
                                               ema=_ema_eval, eps=1e-5)
                    feats_ = self.norm_back(feats_)
                    feats_mem.append(feats_)

            feats_mem.append(self.norm_back(feats))

            save_im0 = self.norm_back(save_im0)

            _res_w = float(os.environ.get('SNORM_RES_W', '0.6'))
            _normal_steps = int(os.environ.get('SNORM_STEPS', '6'))
            _inference_ablation_steps = int(os.environ.get(
                'SNORM_INFERENCE_STEP_ABLATION', '0'
            ))
            _adaptive_steps_v1 = int(os.environ.get(
                'SNORM_ADAPTIVE_STEPS_V1', '0'
            ))
            try:
                _adaptive_steps_v2 = int(os.environ.get(
                    'SNORM_ADAPTIVE_STEPS_V2', '0'
                ))
            except ValueError:
                raise ValueError(
                    'SNORM_ADAPTIVE_STEPS_V2 must be 0 or 1'
                )
            _adaptive_steps_log = int(os.environ.get(
                'SNORM_ADAPTIVE_STEPS_LOG', '0'
            ))
            try:
                _source_d1_calibration_audit = int(os.environ.get(
                    'SNORM_SOURCE_D1_CALIBRATION_AUDIT', '0'
                ))
            except ValueError:
                raise ValueError(
                    'SNORM_SOURCE_D1_CALIBRATION_AUDIT must be 0 or 1'
                )
            if _source_d1_calibration_audit not in (0, 1):
                raise ValueError(
                    'SNORM_SOURCE_D1_CALIBRATION_AUDIT must be 0 or 1, '
                    'got %s' % _source_d1_calibration_audit
                )
            _o1_o5_blend_raw = os.environ.get(
                'SNORM_O1_O5_BLEND_ABLATION', 'off'
            ).strip()
            _o1_o5_blend_alpha = None
            if _o1_o5_blend_raw.lower() != 'off':
                try:
                    _o1_o5_blend_alpha = float(_o1_o5_blend_raw)
                except ValueError:
                    raise ValueError(
                        'SNORM_O1_O5_BLEND_ABLATION must be off or a '
                        'finite float in [0, 1]'
                    )
                if (not np.isfinite(_o1_o5_blend_alpha)
                        or _o1_o5_blend_alpha < 0.0
                        or _o1_o5_blend_alpha > 1.0):
                    raise ValueError(
                        'SNORM_O1_O5_BLEND_ABLATION must be a finite float '
                        'in [0, 1], got %s' % _o1_o5_blend_raw
                    )
            try:
                _step6_candidate_audit = int(os.environ.get(
                    'SNORM_STEP6_UTILITY_AUDIT', '0'
                ))
            except ValueError:
                raise ValueError(
                    'SNORM_STEP6_UTILITY_AUDIT must be 0 or 1'
                )
            if _inference_ablation_steps not in range(7):
                raise ValueError(
                    'SNORM_INFERENCE_STEP_ABLATION must be one of '
                    '{0,1,2,3,4,5,6}, got %s'
                    % _inference_ablation_steps
                )
            if _adaptive_steps_v1 not in (0, 1):
                raise ValueError(
                    'SNORM_ADAPTIVE_STEPS_V1 must be 0 or 1, got %s'
                    % _adaptive_steps_v1
                )
            if _adaptive_steps_v2 not in (0, 1):
                raise ValueError(
                    'SNORM_ADAPTIVE_STEPS_V2 must be 0 or 1, got %s'
                    % _adaptive_steps_v2
                )
            if _adaptive_steps_v1 and _adaptive_steps_v2:
                raise RuntimeError(
                    'SNORM_ADAPTIVE_STEPS_V1 and '
                    'SNORM_ADAPTIVE_STEPS_V2 are mutually exclusive'
                )
            if _adaptive_steps_log not in (0, 1):
                raise ValueError(
                    'SNORM_ADAPTIVE_STEPS_LOG must be 0 or 1, got %s'
                    % _adaptive_steps_log
                )
            if _step6_candidate_audit not in (0, 1):
                raise ValueError(
                    'SNORM_STEP6_UTILITY_AUDIT must be 0 or 1, got %s'
                    % _step6_candidate_audit
                )
            try:
                _step6_oracle_audit = int(os.environ.get(
                    'SNORM_STEP6_ORACLE_AUDIT', '0'
                ))
            except ValueError:
                raise ValueError(
                    'SNORM_STEP6_ORACLE_AUDIT must be 0 or 1'
                )
            if _step6_oracle_audit not in (0, 1):
                raise ValueError(
                    'SNORM_STEP6_ORACLE_AUDIT must be 0 or 1, got %s'
                    % _step6_oracle_audit
                )
            try:
                _step6_signal_audit = int(os.environ.get(
                    'SNORM_STEP6_SIGNAL_AUDIT', '0'
                ))
            except ValueError:
                raise ValueError(
                    'SNORM_STEP6_SIGNAL_AUDIT must be 0 or 1'
                )
            if _step6_signal_audit not in (0, 1):
                raise ValueError(
                    'SNORM_STEP6_SIGNAL_AUDIT must be 0 or 1, got %s'
                    % _step6_signal_audit
                )
            if _step6_signal_audit:
                if (self.training or _ablation != 'full'
                        or os.environ.get(
                            '_SNORM_STEP6_SIGNAL_AUDIT_ALLOWED', '0') != '1'):
                    raise RuntimeError(
                        'Step6 signal audit is allowed only by the '
                        'explicit --test-only full-AHDR evaluation path'
                    )
                if _inference_ablation_steps != 0:
                    raise RuntimeError(
                        'SNORM_STEP6_SIGNAL_AUDIT cannot be combined with '
                        'SNORM_INFERENCE_STEP_ABLATION'
                    )
                if _adaptive_steps_v1 or _adaptive_steps_v2:
                    raise RuntimeError(
                        'SNORM_STEP6_SIGNAL_AUDIT cannot be combined with '
                        'SNORM_ADAPTIVE_STEPS_V1/V2'
                    )
                if _normal_steps != 6:
                    raise RuntimeError(
                        'SNORM_STEP6_SIGNAL_AUDIT requires SNORM_STEPS=6'
                    )
            if _source_d1_calibration_audit:
                if (self.training or _ablation != 'full'
                        or os.environ.get(
                            '_SNORM_SOURCE_D1_CALIBRATION_AUDIT_ALLOWED',
                            '0'
                        ) != '1'):
                    raise RuntimeError(
                        'Source D1 calibration audit is allowed only by '
                        'the explicit source-only test path'
                    )
                if (_inference_ablation_steps != 0
                        or _adaptive_steps_v1
                        or _adaptive_steps_v2
                        or _lambda_stat_ablation is not None
                        or _o1_o5_blend_alpha is not None
                        or _step6_candidate_audit
                        or _step6_oracle_audit
                        or _step6_signal_audit):
                    raise RuntimeError(
                        'Source D1 calibration audit cannot be combined '
                        'with inference ablations or Step6 audits'
                    )
                if _normal_steps != 6:
                    raise RuntimeError(
                        'Source D1 calibration audit requires SNORM_STEPS=6'
                    )
            if _o1_o5_blend_alpha is not None:
                if (self.training or _ablation != 'full'
                        or os.environ.get(
                            '_SNORM_O1_O5_BLEND_ABLATION_ALLOWED', '0'
                        ) != '1'):
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION is allowed only by the '
                        'explicit --test-only full-AHDR evaluation path'
                    )
                if _inference_ablation_steps != 0:
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                        'SNORM_INFERENCE_STEP_ABLATION'
                    )
                if _adaptive_steps_v1 or _adaptive_steps_v2:
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                        'SNORM_ADAPTIVE_STEPS_V1/V2'
                    )
                if _lambda_stat_ablation is not None:
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                        'SNORM_LAMBDA_STAT_ABLATION'
                    )
                if (_step6_candidate_audit or _step6_oracle_audit
                        or _step6_signal_audit):
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION cannot be combined with '
                        'Step6 utility, oracle, or signal audit'
                    )
                if _normal_steps != 6:
                    raise RuntimeError(
                        'SNORM_O1_O5_BLEND_ABLATION requires SNORM_STEPS=6'
                    )
            _step6_candidate_audit = bool(
                _step6_candidate_audit or _step6_oracle_audit
            )
            if _step6_candidate_audit:
                if (self.training or _ablation != 'full'
                        or os.environ.get(
                            '_SNORM_STEP6_CANDIDATE_AUDIT_ALLOWED', '0') != '1'):
                    raise RuntimeError(
                        'Step6 candidate audit is allowed only by the '
                        'explicit --test-only full-AHDR evaluation path'
                    )
                if _inference_ablation_steps != 0:
                    raise RuntimeError(
                        'Step6 candidate audit cannot be combined with '
                        'SNORM_INFERENCE_STEP_ABLATION'
                    )
                if _adaptive_steps_v1 or _adaptive_steps_v2:
                    raise RuntimeError(
                        'Step6 candidate audit currently audits Official '
                        'E2 only; disable SNORM_ADAPTIVE_STEPS_V1/V2'
                    )
                if _normal_steps < 6:
                    raise RuntimeError(
                        'Step6 candidate audit requires SNORM_STEPS >= 6'
                    )
            if _adaptive_steps_v1 and _inference_ablation_steps != 0:
                raise RuntimeError(
                    'SNORM_ADAPTIVE_STEPS_V1 and '
                    'SNORM_INFERENCE_STEP_ABLATION are mutually exclusive'
                )
            if _adaptive_steps_v2 and _inference_ablation_steps != 0:
                raise RuntimeError(
                    'SNORM_ADAPTIVE_STEPS_V2 and '
                    'SNORM_INFERENCE_STEP_ABLATION are mutually exclusive'
                )
            if _adaptive_steps_v1:
                if (self.training or _ablation != 'full' or os.environ.get(
                        '_SNORM_ADAPTIVE_STEPS_V1_ALLOWED', '0') != '1'):
                    raise RuntimeError(
                        'SNORM_ADAPTIVE_STEPS_V1 is allowed only by the '
                        'explicit --test-only full-AHDR evaluation path'
                    )
                _steps = 5
            elif _adaptive_steps_v2:
                if (self.training or _ablation != 'full' or os.environ.get(
                        '_SNORM_ADAPTIVE_STEPS_V2_ALLOWED', '0') != '1'):
                    raise RuntimeError(
                        'SNORM_ADAPTIVE_STEPS_V2 is allowed only by the '
                        'explicit --test-only full-AHDR evaluation path'
                    )
                if _normal_steps < 6:
                    raise RuntimeError(
                        'SNORM_ADAPTIVE_STEPS_V2 requires SNORM_STEPS >= 6'
                    )
                _steps = 6
            elif _o1_o5_blend_alpha is not None:
                _steps = 5
            elif _inference_ablation_steps != 0:
                if self.training or os.environ.get(
                        '_SNORM_INFERENCE_STEP_ABLATION_ALLOWED', '0') != '1':
                    raise RuntimeError(
                        'SNORM_INFERENCE_STEP_ABLATION is allowed only by '
                        'the explicit --test-only evaluation path'
                    )
                _steps = _inference_ablation_steps
            else:
                _steps = _normal_steps

            if _ablation == 'passthrough':
                output = feats
                output_dict = {'feature_dict': feats_mem, 'weight_dict': [None]}
                return output, output_dict

            if _ablation == 'norm_only':
                output = save_im0
                if self._diag_enabled:
                    _diag_norm_only = self._new_diagnostic_recorder()
                    if _diag_norm_only is not None:
                        _diag_norm_only.record_inputs(feats, save_im0)
                        _diag_norm_only.flush()
            elif _ablation == 'no_ahdr':
                output = save_im0
            elif _ablation == 'single_ahdr':
                output = self._legacy_render_tensor(
                    feats_mem[0], save_im0, feats_mem[1]
                )
                output = output * _res_w + save_im0 * (1 - _res_w)
            else:
                _debug_save = os.environ.get('SNORM_DEBUG_SAVE', '0') == '1'
                _saved = getattr(self, '_debug_saved', 0)
                _max_save = int(os.environ.get('SNORM_DEBUG_MAX', '10'))
                _do_debug = _debug_save and _saved < _max_save
                _all_steps = {}
                _all_refs = {}
                _diag = self._new_diagnostic_recorder()
                _inference_audit = (
                    os.environ.get('SNORM_INFERENCE_AUDIT', '0') == '1'
                )
                _audit_sample_ids = (
                    self._next_inference_audit_ids(save_im0.size(0))
                    if _inference_audit else None
                )
                _diag_target_masks = None
                if _diag is not None:
                    _diag.record_inputs(feats, save_im0)
                    if targets is not None and len(targets) > 0 and 'boxes' in targets[0]:
                        _diag_target_masks = boxes_to_masks(
                            targets[0]['boxes'].to(feats.device),
                            (feats.size(-2), feats.size(-1)),
                        )

                _previous = save_im0 if (_diag is not None or _inference_audit) else None
                _raw_render = self._legacy_render_tensor(feats_mem[0], save_im0, feats_mem[1])
                output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                _step6_signal_capture = bool(_step6_signal_audit)
                _step6_reference_capture = bool(
                    _step6_candidate_audit or _step6_signal_capture
                )
                _step6_utility_step1 = (
                    output.detach() if _step6_reference_capture else None
                )
                _capture_u2_steps = bool(_u2_d1_rep_diagnostic)
                _asan_source_step_outputs = (
                    {1: output.detach()}
                    if _asan_source_step_audit else None
                )
                _u2_d1_rep_outputs = (
                    {0: save_im0.detach(), 1: output.detach()}
                    if _capture_u2_steps else None
                )
                _asan_source_step_d1 = None
                _asan_alpha_d1 = None
                if _asan_source_step_audit:
                    with torch.no_grad():
                        _asan_source_step_d1 = (
                            self._normalized_l1_per_sample(
                                output.detach(), save_im0.detach()
                            ).detach().cpu().tolist()
                        )
                if _asan_alpha_oracle_audit:
                    with torch.no_grad():
                        _asan_alpha_d1 = self._normalized_l1_per_sample(
                            output.detach(), save_im0.detach()
                        ).detach().cpu().tolist()
                _step6_utility_step5 = None
                _step6_utility_step6 = None
                _adaptive_step1_output = None
                _adaptive_v2_step5_output = None
                _adaptive_v2_step6_output = None
                _blend_step1_output = (
                    output if _o1_o5_blend_alpha is not None else None
                )
                _adaptive_d1 = None
                _adaptive_continue_mask = None
                _adaptive_threshold = None
                _adaptive_log_sample_ids = None
                if _adaptive_steps_v1 or _adaptive_steps_v2:
                    if _adaptive_steps_v1:
                        _adaptive_step1_output = output
                    _adaptive_threshold = float(os.environ.get(
                        'SNORM_ADAPTIVE_STEPS_THRESHOLD', '0.10'
                    ))
                    with torch.no_grad():
                        _adaptive_output_d = output.detach()
                        _adaptive_base_d = save_im0.detach()
                        _adaptive_d1 = self._normalized_l1_per_sample(
                            _adaptive_output_d, _adaptive_base_d
                        ).detach()
                        _adaptive_continue_mask = (
                            _adaptive_d1 >= _adaptive_threshold
                        ).detach()
                    if _adaptive_steps_log:
                        _adaptive_log_sample_ids = (
                            self._next_adaptive_steps_log_ids(save_im0.size(0))
                        )
                if _source_d1_calibration_audit:
                    with torch.no_grad():
                        _source_d1 = self._normalized_l1_per_sample(
                            output.detach(), save_im0.detach()
                        ).detach().cpu().tolist()
                    output = self.norm_forward(output)
                    return output, {
                        'feature_dict': [],
                        'weight_dict': [None],
                        'source_d1': _source_d1,
                    }
                if _inference_audit:
                    self._record_inference_audit(
                        _audit_sample_ids, 1, save_im0, _raw_render,
                        _previous, output,
                    )
                if _diag is not None:
                    _diag.record_ahdr_step(
                        1, feats_mem[0], feats_mem[1], _previous, _raw_render, output, _diag_target_masks
                    )
                if _do_debug:
                    _all_steps[1] = output.clone()
                    _all_refs[1] = feats_mem[0].clone()

                if _steps >= 2:
                    _previous = output if (_diag is not None or _inference_audit) else None
                    _raw_render = self._legacy_render_tensor(feats_mem[1], output, feats_mem[3])
                    output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                    if _asan_source_step_audit:
                        _asan_source_step_outputs[2] = output.detach()
                    if _capture_u2_steps:
                        _u2_d1_rep_outputs[2] = output.detach()
                    if _inference_audit:
                        self._record_inference_audit(
                            _audit_sample_ids, 2, save_im0, _raw_render,
                            _previous, output,
                        )
                    if _diag is not None:
                        _diag.record_ahdr_step(
                            2, feats_mem[1], feats_mem[3], _previous, _raw_render, output, _diag_target_masks
                        )
                    if _do_debug:
                        _all_steps[2] = output.clone()
                        _all_refs[2] = feats_mem[1].clone()

                if _steps >= 3:
                    _previous = output if (_diag is not None or _inference_audit) else None
                    _raw_render = self._legacy_render_tensor(feats_mem[2], output, feats_mem[3])
                    output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                    if _asan_source_step_audit:
                        _asan_source_step_outputs[3] = output.detach()
                    if _capture_u2_steps:
                        _u2_d1_rep_outputs[3] = output.detach()
                    if _inference_audit:
                        self._record_inference_audit(
                            _audit_sample_ids, 3, save_im0, _raw_render,
                            _previous, output,
                        )
                    if _diag is not None:
                        _diag.record_ahdr_step(
                            3, feats_mem[2], feats_mem[3], _previous, _raw_render, output, _diag_target_masks
                        )
                    if _do_debug:
                        _all_steps[3] = output.clone()
                        _all_refs[3] = feats_mem[2].clone()

                if _steps >= 4:
                    _previous = output if (_diag is not None or _inference_audit) else None
                    _raw_render = self._legacy_render_tensor(feats_mem[3], output, feats_mem[3])
                    output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                    if _asan_source_step_audit:
                        _asan_source_step_outputs[4] = output.detach()
                    if _capture_u2_steps:
                        _u2_d1_rep_outputs[4] = output.detach()
                    if _inference_audit:
                        self._record_inference_audit(
                            _audit_sample_ids, 4, save_im0, _raw_render,
                            _previous, output,
                        )
                    if _diag is not None:
                        _diag.record_ahdr_step(
                            4, feats_mem[3], feats_mem[3], _previous, _raw_render, output, _diag_target_masks
                        )
                    if _do_debug:
                        _all_steps[4] = output.clone()
                        _all_refs[4] = feats_mem[3].clone()

                if _steps >= 5:
                    _previous = output if (_diag is not None or _inference_audit) else None
                    _raw_render = self._legacy_render_tensor(feats_mem[4], output, feats_mem[3])
                    output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                    if _asan_source_step_audit:
                        _asan_source_step_outputs[5] = output.detach()
                    if _capture_u2_steps:
                        _u2_d1_rep_outputs[5] = output.detach()
                    if _adaptive_steps_v2:
                        _adaptive_v2_step5_output = output
                    if _step6_reference_capture:
                        _step6_utility_step5 = output.detach()
                    if _inference_audit:
                        self._record_inference_audit(
                            _audit_sample_ids, 5, save_im0, _raw_render,
                            _previous, output,
                        )
                    if _diag is not None:
                        _diag.record_ahdr_step(
                            5, feats_mem[4], feats_mem[3], _previous, _raw_render, output, _diag_target_masks
                        )
                    if _do_debug:
                        _all_steps[5] = output.clone()
                        _all_refs[5] = feats_mem[4].clone()

                if _o1_o5_blend_alpha is not None:
                    if _o1_o5_blend_alpha == 0.0:
                        output = _blend_step1_output
                    elif _o1_o5_blend_alpha == 1.0:
                        output = output
                    else:
                        output = (
                            _blend_step1_output
                            + _o1_o5_blend_alpha
                            * (output - _blend_step1_output)
                        )

                if _adaptive_steps_v1:
                    _adaptive_mask_view = _adaptive_continue_mask.view(
                        _adaptive_continue_mask.size(0),
                        *([1] * (output.dim() - 1))
                    )
                    output = torch.where(
                        _adaptive_mask_view, output, _adaptive_step1_output
                    )
                    if _adaptive_steps_log:
                        self._record_adaptive_steps_v1(
                            _adaptive_log_sample_ids, _adaptive_d1,
                            _adaptive_threshold, _adaptive_continue_mask,
                        )

                if _steps >= 6:
                    _step6_src = os.environ.get('SNORM_STEP6_SRC', '5')
                    _s6_idx = int(_step6_src)
                    _s6_ref = feats_mem[min(_s6_idx, len(feats_mem) - 1)]
                    if _do_debug:
                        _all_refs[6] = _s6_ref.clone()
                    _previous = output if (_diag is not None or _inference_audit) else None
                    _raw_render = self._legacy_render_tensor(_s6_ref, output, feats_mem[3])
                    output = _raw_render * _res_w + save_im0 * (1 - _res_w)
                    _output_before_structure = output if _inference_audit else None
                    output = self._apply_structure_guidance(save_im0, output)
                    if _asan_source_step_audit:
                        _asan_source_step_outputs[6] = output.detach()
                    if _capture_u2_steps:
                        _u2_d1_rep_outputs[6] = output.detach()
                    if _adaptive_steps_v2:
                        _adaptive_v2_step6_output = output
                    if _step6_reference_capture:
                        _step6_utility_step6 = output.detach()
                    if _inference_audit:
                        self._record_inference_audit(
                            _audit_sample_ids, 6, save_im0, _raw_render,
                            _previous, output,
                            output_before_structure=_output_before_structure,
                        )
                    if _diag is not None:
                        _diag.record_ahdr_step(
                            6, _s6_ref, feats_mem[3], _previous, _raw_render, output, _diag_target_masks
                        )
                    if _do_debug:
                        _all_steps[6] = output.clone()

                if _adaptive_steps_v2:
                    if (_adaptive_v2_step5_output is None
                            or _adaptive_v2_step6_output is None):
                        raise RuntimeError(
                            'SNORM_ADAPTIVE_STEPS_V2 requires pure '
                            'Step5 and Step6 outputs'
                        )
                    _adaptive_v2_mask_view = _adaptive_continue_mask.view(
                        _adaptive_continue_mask.size(0),
                        *([1] * (output.dim() - 1))
                    )
                    output = torch.where(
                        _adaptive_v2_mask_view,
                        _adaptive_v2_step5_output,
                        _adaptive_v2_step6_output,
                    )
                    if _adaptive_steps_log:
                        self._record_adaptive_steps_v2(
                            _adaptive_log_sample_ids, _adaptive_d1,
                            _adaptive_threshold, _adaptive_continue_mask,
                        )

                if _do_debug:
                    import pickle
                    _db_dir = os.environ.get('SNORM_DEBUG_DIR', './debug_step6')
                    os.makedirs(_db_dir, exist_ok=True)
                    def _stats(t):
                        tc = t.detach().cpu()
                        return {
                            'mean': float(tc.mean().item()),
                            'std': float(tc.std().item()),
                            'min': float(tc.min().item()),
                            'max': float(tc.max().item()),
                            'shape': list(tc.shape),
                        }
                    _db = {
                        'save_im0_stats': _stats(save_im0),
                        'kernel_sz_set': kernel_sz_set,
                        'step6_src_idx': int(os.environ.get('SNORM_STEP6_SRC', '5')),
                        'step_imgs': {},
                        'ref_imgs': {},
                    }
                    for _k, _v in _all_steps.items():
                        _db['step_imgs'][_k] = _v.detach().cpu()
                        _db[f'step{_k}_stats'] = _stats(_v)
                    for _k, _v in _all_refs.items():
                        _db['ref_imgs'][_k] = _v.detach().cpu()
                        _db[f'ref{_k}_stats'] = _stats(_v)
                    _all_mem_stats = {}
                    for _ki in range(len(feats_mem)):
                        _all_mem_stats[f'mem_{_ki}'] = _stats(feats_mem[_ki])
                    _db['mem_stats'] = _all_mem_stats
                    with open(os.path.join(_db_dir, f'step6_data_{_saved:04d}.pkl'), 'wb') as _f:
                        pickle.dump(_db, _f)
                    self._debug_saved = _saved + 1

                if _diag is not None:
                    _diag.flush()

            _step6_signal_stats = None
            if _step6_signal_audit:
                if (_step6_utility_step1 is None
                        or _step6_utility_step5 is None
                        or _step6_utility_step6 is None):
                    raise RuntimeError(
                        'Step6 signal audit references were not all produced'
                    )
                _signal_threshold = float(os.environ.get(
                    'SNORM_ADAPTIVE_STEPS_THRESHOLD', '0.10'
                ))
                _step6_signal_stats = self._step6_restoration_signal_stats(
                    save_im0,
                    _step6_utility_step1,
                    _step6_utility_step5,
                    _step6_utility_step6,
                    _signal_threshold,
                )

            # D4 is deliberately outside the recurrent AHDR loop:
            # E2's complete six-step render path stays frozen and unchanged.
            if self._d4_enabled:
                _d4_residual_raw = self.d4_adapter(output)
                _d4_correction = self._d4_alpha * torch.tanh(_d4_residual_raw)
                output = output + _d4_correction
                self._d4_last_stats = {
                    'raw_abs_mean': _d4_residual_raw.detach().abs().mean(),
                    'correction_abs_mean': _d4_correction.detach().abs().mean(),
                    'correction_abs_max': _d4_correction.detach().abs().max(),
                }

            output = self.norm_forward(output)
            output_dict = {'feature_dict': feats_mem, 'weight_dict': [None]}
            if _asan_alpha_oracle_audit:
                if _asan_alpha_anchor is None or _asan_alpha_d1 is None:
                    raise RuntimeError(
                        'ASAN alpha oracle tensors were not produced'
                    )
                output_dict['asan_alpha_anchor'] = _asan_alpha_anchor
                output_dict['asan_alpha_step6'] = output.detach()
                output_dict['asan_alpha_d1'] = _asan_alpha_d1
            if _u2_d1_rep_diagnostic:
                if sorted(_u2_d1_rep_outputs.keys()) != list(range(0, 7)):
                    raise RuntimeError(
                        'U2-D1 diagnostic did not produce P0-P6'
                    )
                output_dict['u2_d1_rep_outputs'] = {
                    step: self.norm_forward(candidate).detach()
                    for step, candidate in _u2_d1_rep_outputs.items()
                }
            if _asan_source_step_audit:
                if sorted(_asan_source_step_outputs.keys()) != list(range(1, 7)):
                    raise RuntimeError(
                        'ASAN source step audit did not produce pure Steps 1-6'
                    )
                output_dict['asan_source_step_outputs'] = {
                    step: self.norm_forward(candidate).detach()
                    for step, candidate
                    in _asan_source_step_outputs.items()
                }
                output_dict['asan_source_step_d1'] = _asan_source_step_d1
            if _step6_signal_audit:
                output_dict['step6_signal_stats'] = _step6_signal_stats
            if _step6_candidate_audit:
                if (_step6_utility_step1 is None
                        or _step6_utility_step5 is None
                        or _step6_utility_step6 is None):
                    raise RuntimeError(
                        'Step6 utility candidates were not all produced'
                    )
                # ModuleSet applies back_norm_w_snorm to this representation.
                # Applying norm_forward here exactly matches fixed-step
                # ablations 1, 5 and 6 at their detector boundary.
                output_dict['step6_utility_step1'] = self.norm_forward(
                    _step6_utility_step1
                ).detach()
                output_dict['step6_utility_step5'] = self.norm_forward(
                    _step6_utility_step5
                ).detach()
                output_dict['step6_utility_step6'] = self.norm_forward(
                    _step6_utility_step6
                ).detach()
            if '_raw_render' in locals():
                output_dict['selective_base'] = self.norm_forward(save_im0)
                output_dict['selective_restored'] = self.norm_forward(_raw_render)
                output_dict['selective_legacy'] = output
                output_dict['legacy_residual_weight'] = _res_w
            return output, output_dict

    ############################
    # 下面是各种归一化 / 变换算子
    ############################
    def _legacy_render_tensor(self, x0, x1, x2):
        """Return the Tensor that legacy AHDR blends with save_im0.

        OHDR returns Tensor in eval mode and (Tensor, auxiliary_dict) in
        training mode. B1 intentionally reuses the legacy render algorithm
        while the model remains in training mode, so the contract is parsed
        explicitly without changing render_net mode or return values.
        """
        if getattr(self, '_cdfkd_joint_checkpoint_active', False):
            trainable_params = tuple(
                param for param in self.render_net.parameters()
                if param.requires_grad
            )
            return _CDFKDJointRenderRecompute.apply(
                x0, x1, x2, self.render_net, *trainable_params
            )

        if getattr(self, '_a3_grad_checkpoint_active', False):
            # OHDR applies legacy-PyTorch fine-grained checkpointing to its
            # encoder, attention/fusion scales, and decoder. Calling the
            # original render_net here preserves the exact forward math while
            # avoiding a whole-OHDR gradient graph during recomputation.
            result = self.render_net(x0, x1, x2)
            return extract_ahdr_render_tensor(result)

        if getattr(self, '_d1_det_checkpoint_active', False):
            # AdvSP max-stage uses outer autograd.grad on spectral factors.
            # Keep the custom recompute path because legacy checkpoint is not
            # compatible with that API in this project's PyTorch version.
            return _AdvSPRenderRecompute.apply(
                x0, x1, x2, self.render_net
            )

        result = self.render_net(x0, x1, x2)
        return extract_ahdr_render_tensor(result)

    def norm_back(self, feats):
        feats = feats * 0.5 + 0.5
        return feats
    
    def norm_forward(self, feats):
        feats = (feats - 0.5) / 0.5
        return feats
    
    def calc_std_em(self, feat, eps=1e-8):
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]

        feat = feat ** 2
        feat = (self.pool(feat) + eps).sqrt()
        feats = F.interpolate(feat, size=(size[-2], size[-1]), mode='bicubic', align_corners=False)
        return feats

    def update_norm_parameters(self, feats_, is_update=False):
        #feats = feats_ * 0.5 + 0.5
        feats = feats_
        if self.memory_index < self.memory_len:
            feats_mean, feats_std = calc_mean_std(feats)
            feats_mean = feats_mean.view(feats_mean.size(0), feats_mean.size(1))
            feats_std = feats_std.view(feats_std.size(0), feats_std.size(1))

            self.memory_aplpha_a[self.memory_index] = feats_std.mean(dim=0).cpu().detach().numpy()
            self.memory_aplpha_u[self.memory_index] = feats_mean.mean(dim=0).cpu().detach().numpy()
            self.memory_index += 1

            alpha_ba = torch.from_numpy(self.memory_aplpha_a[0:self.memory_index].sum(axis=0) / self.memory_index)
            alpha_bu = torch.from_numpy(self.memory_aplpha_u[0:self.memory_index].sum(axis=0) / self.memory_index)
            alpha_ba = alpha_ba.to(feats.device)
            alpha_bu = alpha_bu.to(feats.device)
            self.alpha_ba.data = self.alpha_ba.data.clone().detach() * 0.0 + alpha_ba.clone().detach()
            self.alpha_bu.data = self.alpha_bu.data.clone().detach() * 0.0 + alpha_bu.clone().detach()
        else:
            feats_mean, feats_std = calc_mean_std(feats)
            feats_mean = feats_mean.view(feats_mean.size(0), feats_mean.size(1))
            feats_std = feats_std.view(feats_std.size(0), feats_std.size(1))

            self.alpha_ba.data = self.alpha_ba.data.clone().detach() * self.ema_rate + \
                (1 - self.ema_rate) * feats_std.mean(dim=0).data.clone().detach()
            self.alpha_bu.data = self.alpha_bu.data.clone().detach() * self.ema_rate + \
                (1 - self.ema_rate) * feats_mean.mean(dim=0).data.clone().detach()
            self.memory_index = self.memory_len - 1
            self.memory_index += 1

        return

    def compute_norm_parameters(self, device=None):
        mem_count = max(self.memory_index, 1)
        alpha_ba = torch.from_numpy(self.memory_aplpha_a[0:mem_count].sum(axis=0) / mem_count)
        alpha_bu = torch.from_numpy(self.memory_aplpha_u[0:mem_count].sum(axis=0) / mem_count)
        alpha_ba = alpha_ba.to(device)
        alpha_bu = alpha_bu.to(device)
        self.alpha_ba.data = self.alpha_ba.data.clone().detach() * 0.0 + alpha_ba.clone().detach()
        self.alpha_bu.data = self.alpha_bu.data.clone().detach() * 0.0 + alpha_bu.clone().detach()
        return

    def save_img(self, img_tensor_, labels=None, bboxes=None, idx='0', outputs='./WZ-Evals', use_norm=False):
        import os
        import cv2
        if not os.path.exists(outputs):
            os.makedirs(outputs)

        img_tensor = copy.deepcopy(img_tensor_)
        device = img_tensor.device

        lim = img_tensor[0].permute(1, 2, 0).contiguous()
        lim = lim * 0.5 + 0.5
        cv_im = lim.cpu().detach().numpy()
        cv_im = np.array(cv_im * 255, np.int32)
        if bboxes is not None:
            mbbs = bboxes.cpu().detach().numpy()
            for ii in range(mbbs.shape[0]):
                cv2.rectangle(cv_im, (int(mbbs[ii, 0]), int(mbbs[ii, 1])),
                              (int(mbbs[ii, 2]), int(mbbs[ii, 3])), (0, 0, 255), 2)

        cv2.imwrite(outputs + '/' + idx + '.jpg', cv_im)

    ########################################
    def user_norm_v2(self, feats, mode=0, kernel_sz_set=[1, 1], w_a=1.0, w_u=1.0, eps=1e-8, ema=0.1):
        pool_func = nn.AdaptiveAvgPool2d(kernel_sz_set[0])
        feats_pool = pool_func(feats)

        feats_pool = F.interpolate(feats_pool, size=(feats.size(-2), feats.size(-1)),
                                   mode='bicubic', align_corners=False)

        sfeats_local_sq = (feats - feats_pool) ** 2
        sfeats_local = (pool_func(sfeats_local_sq) + eps).sqrt()
        sfeats_local = F.interpolate(sfeats_local, size=(feats.size(-2), feats.size(-1)),
                                      mode='bicubic', align_corners=False)

        feats_mean_global, feats_std_global = calc_mean_std(feats)

        _stat_mode = os.environ.get('SNORM_STAT_MODE', 'baseline')
        _stat_lambda = float(os.environ.get('SNORM_STAT_LAMBDA', '0.5'))
        _sigma_mode = os.environ.get('SNORM_SIGMA_MODE', 'fixed')

        feats_mean = feats_pool

        if _sigma_mode == 'spatial' and self.sigma_weight_pred is not None:
            alpha = torch.sigmoid(self.sigma_weight_pred(feats))
            sfeats = alpha * sfeats_local + (1 - alpha) * feats_std_global
        elif _stat_mode == 'local_only':
            sfeats = sfeats_local
        elif _stat_mode == 'global_only':
            sfeats = feats_std_global
        elif _stat_mode == 'hybrid':
            lam = _stat_lambda
            sfeats = lam * sfeats_local + (1 - lam) * feats_std_global
        else:
            ba_ema_rate = ema
            sfeats = sfeats_local * ba_ema_rate + (1 - ba_ema_rate) * feats_std_global

        pfeats = feats - feats_mean
        alpha_ba = self.alpha_ba.clone().detach()
        alpha_bu = self.alpha_bu.clone().detach()

        alpha_bu = alpha_bu[None, :, None, None]

        nfeats = w_a * pfeats * alpha_ba[None, :, None, None] / (sfeats + 1e-3) + w_u * alpha_bu
        nfeats = torch.clip(nfeats, min=-1.0, max=1.0)
        return nfeats.float()

    def global_norm(self, feats_):
        #feats = feats_ * 0.5 + 0.5
        feats = feats_
        feats_mean, feats_std = calc_mean_std(feats)
        alpha_ba = self.alpha_ba.clone().detach()
        alpha_bu = self.alpha_bu.clone().detach()

        nfeats = (feats - feats_mean) * alpha_ba[None, :, None, None] / (feats_std + 1e-5) + \
            alpha_bu[None, :, None, None]
        
        #nfeats = (nfeats - 0.5) / 0.5
        nfeats = torch.clip(nfeats, min=-1.0, max=1.0)
        return nfeats.float()

    def _snorm_random_full_bc_aug(self, feats_g, p=0.6):
        """
        基于 user_norm_bright_contrast 的整图随机增强（kernel=[1,1]）。
        """
        kernel_sz_set = [
            [1, 1],
            [3, 3],
            [5, 5],
            [7, 7],
            #[11, 7],
            #[10, 20],
            [20, 10],
        ]
        if random.random() < p:
            sz_index_set = random.sample(range(0, len(kernel_sz_set)), 1)
            kernel_sz_set_u = kernel_sz_set[sz_index_set[0]]

            return self.user_norm_bright_contrast(
                feats_g,
                mode=0,
                kernel_sz_set=kernel_sz_set_u,
                ema=0.8,
                w_a=1.0,
                w_u=1.0,
                brightness_range=(-0.55, 0.35),
                contrast_range=(0.55, 1.45),
            )
        return feats_g

    def _snorm_restore_from_aug(
        self,
        feats,
        beta_0=2.5,
        mask_soft_temp=8.0,
        error_thresh_1=0.14,
        topk_num=2,
        kernel_sz_set_t=None,
        draw_flag=False,
    ):
        """
        参考 481-644 的融合流程，将增强特征与基准特征融合得到复原结果。
        """

        #SNORM_ERROR_THRESH_1=0.14 | full tag b02.5_b10.5_mst8.0_tss5.0_tk8_ema0.92_et0-0.02_et10.14
        # 推理融合超参：默认与下述一致；optimize_snorm_params_032900.py 通过环境变量覆盖（控制变量法扫参）
        beta_0 = float(os.getenv("SNORM_BETA_0", "6"))
        mask_soft_temp = float(os.getenv("SNORM_MASK_SOFT_TEMP", "20.0"))
        #topk_num = int(float(os.getenv("SNORM_TOPK_NUM", "8")))
        topk_num = int(float(os.getenv("SNORM_TOPK_NUM", "4")))
        norm_ema = float(os.getenv("SNORM_NORM_EMA", "0.92"))

        #error_thresh_0 = float(os.getenv("SNORM_ERROR_THRESH_0", "0.02"))
        #error_thresh_1 = float(os.getenv("SNORM_ERROR_THRESH_1", "0.14"))
        error_thresh_1 = float(os.getenv("SNORM_ERROR_THRESH_1", "0.1"))

        medpool_0 = MedianPool2d(kernel_size=3, stride=1, padding=1)
        medpool_1 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)

        feats_mem = []
        scores_mem = []
        feats_all = [feats]
        masks_all = []

        # 1) 原有的多尺度 user_norm_v2 变换
        for idx_ in range(len(kernel_sz_set_t)):
            kernel_sz = [kernel_sz_set_t[idx_][0], kernel_sz_set_t[idx_][1]]
            w_u = kernel_sz_set_t[idx_][2]
            feats_ = self.user_norm_v2(
                feats,
                kernel_sz_set=kernel_sz,
                w_a=1.0,
                w_u=w_u,
                ema=norm_ema,
                eps=1e-5,
            )
            feats_all.append(feats_)

        # 夜景增强：放在 norm 循环外，只对 feats 算一次；原先写在循环内会对同一 feats 重复 append 4 份相同结果
        kernel_sz_set_gm = [91]
        gamma_min = 0.3
        gamma_max = 2.0
        for kernel_sz in kernel_sz_set_gm:
            feats_gamma = self.local_gamma_night(
                feats,
                gamma_min=gamma_min,
                gamma_max=gamma_max,
                kernel_sz=kernel_sz,
            )
            feats_all.append(feats_gamma)

        medpool_1 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)
        feats_mem = []
        scores_mem = []

        B, C, H, W = feats.size()
        feats_all = torch.stack(feats_all, dim=1)
        feats_all = feats_all.view(-1, C, H, W)
        scores_all = self.weight_gen_unet2(feats_all).softmax(dim=1)[:, 0:1]
        Hs, Ws = int(scores_all.size(-2)), int(scores_all.size(-1))

        feats_all = feats_all.view(B, -1, C, H, W)
        scores_all = scores_all.view(B, -1, 1, Hs, Ws)

        scores_w0 = scores_all[:, 0]
        feats_0 = feats_all[:, 0]

        # feats_all / scores_all: [B, V, ...]，循环维度应是视图维 V（不是 batch 维 B）
        n_views_all = int(feats_all.size(1))
        for idx_ in range(n_views_all):
            scores_w = scores_all[:, idx_]
            feats_ = feats_all[:, idx_]

            delta = (scores_w - scores_w0) #* (scores_w - error_thresh_1)
            mask = torch.sigmoid(mask_soft_temp * delta)
            scores_w_l = medpool_1(mask * scores_w)
            mask = medpool_1(mask)
            scores_w = scores_w_l * mask + (1 - mask) * scores_w

            scores_lup = scores_w0 * (1 - mask) + scores_w * mask
            mask_f = F.interpolate(
                mask,
                size=(feats_.size(-2), feats_.size(-1)),
                mode='bicubic',
                align_corners=False,
            )
            feats_l0 = feats_0 * (1 - mask_f) + feats_ * mask_f

            feats_mem.append(feats_l0.clone())
            scores_mem.append(scores_lup.clone())

        scores_mem_t = torch.cat(scores_mem, dim=1)  # [B, V, H, W]
        n_views = int(scores_mem_t.size(1))
        topk_sel = min(topk_num, max(1, n_views))
        top_scores, top_idx = torch.topk(scores_mem_t, k=topk_sel, dim=1)
        top_scores = top_scores - top_scores[:, -1:]
        top_weights = torch.softmax(top_scores * beta_0, dim=1)
        top_weights = F.interpolate(
            top_weights,
            size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
            mode='bicubic',
            align_corners=False,
        )
        top_weights = top_weights / (top_weights.sum(dim=1, keepdim=True) + 1e-6)
        top_idx = F.interpolate(
            top_idx.float(),
            size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
            mode='nearest',
        ).long().clamp(0, n_views - 1)

        feats_mem_t = torch.stack(feats_mem, dim=1)  # [B, V, C, H, W]
        c_dim = int(feats_mem_t.size(2))
        top_idx_feat = top_idx.unsqueeze(2).expand(-1, -1, c_dim, -1, -1)
        top_feats = torch.gather(feats_mem_t, dim=1, index=top_idx_feat)
        feats_restore = (top_feats * top_weights.unsqueeze(2)).sum(dim=1)

        output_dict = {'feature_dict': [feats_restore], 'weight_dict': scores_mem}
        
        return feats_restore, output_dict, feats_mem

    def user_norm_bright_contrast(self, feats_, mode=0, kernel_sz_set=[1, 1],
                                  w_a=1.0, w_u=1.0, eps=1e-8, ema=1.0,
                                  brightness_range=(-1, 1.0), contrast_range=(0.2, 1.5)):
        #feats = feats_ * 0.5 + 0.5
        feats = feats_
        pool_func = nn.AdaptiveAvgPool2d(kernel_sz_set)
        feats_pool = pool_func(feats)

        feats_pool = F.interpolate(feats_pool, size=(feats.size(-2), feats.size(-1)),
                                   mode='bicubic', align_corners=False)
        pfeats = feats - feats_pool

        sfeats = pfeats ** 2
        sfeats = (pool_func(sfeats) + eps).sqrt()

        sfeats = F.interpolate(sfeats, size=(feats.size(-2), feats.size(-1)),
                               mode='bicubic', align_corners=False)
        alpha_ba = self.alpha_ba.clone().detach()
        alpha_bu = self.alpha_bu.clone().detach()

        _, feats_std = calc_mean_std(feats)
        ba_ema_rate = ema
        sfeats = sfeats * ba_ema_rate + (1 - ba_ema_rate) * feats_std
        alpha_bu_bc = alpha_bu[None, :, None, None]
        alpha_ba_bc = alpha_ba[None, :, None, None]

        device = feats.device
        B, C = feats.size(0), feats.size(1)
        brightness = torch.empty(B, 1, kernel_sz_set[0], kernel_sz_set[1], device=device).uniform_(*brightness_range)
        contrast = torch.empty(B, 1, kernel_sz_set[0], kernel_sz_set[1], device=device).uniform_(*contrast_range)
        brightness = brightness.expand(B, C, kernel_sz_set[0], kernel_sz_set[1])
        contrast = contrast.expand(B, C, kernel_sz_set[0], kernel_sz_set[1])
        brightness = F.interpolate(brightness, size=(feats.size(-2), feats.size(-1)),
                                   mode='bicubic', align_corners=False)
        contrast = F.interpolate(contrast, size=(feats.size(-2), feats.size(-1)),
                                 mode='bicubic', align_corners=False)
        contrast = torch.clip(contrast, min=0.1, max=2.0)

        # mode==1: 旧版仅对比度 + 低频，便于对照；默认 mode==0 走完整亮度/对比度/自适应尺度
        if mode == 1:
            nfeats = contrast * pfeats + feats_pool
        else:
            high = w_a * contrast * pfeats * alpha_ba_bc / (sfeats + 1e-3)
            nfeats = high + feats_pool + w_u * brightness * alpha_bu_bc

        nfeats = torch.clip(nfeats, min=-1.0, max=1.0)
        return nfeats.float()

    def random_scale_center_crop(
        self,
        images,
        targets,
        scale_range=(0.6, 1.6),
    ):
        B, C, H, W = images.shape
        device = images.device

        scale = torch.empty(1).uniform_(*scale_range).item()
        new_h = int(H * scale)
        new_w = int(W * scale)

        images_scaled = F.interpolate(
            images, size=(new_h, new_w),
            mode="bilinear", align_corners=False
        )

        pad_h = max(H - new_h, 0)
        pad_w = max(W - new_w, 0)

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        if pad_h > 0 or pad_w > 0:
            images_scaled = F.pad(
                images_scaled,
                (pad_left, pad_right, pad_top, pad_bottom),
                value=0.0
            )

        padded_h, padded_w = images_scaled.shape[-2:]

        y0 = (padded_h - H) // 2
        x0 = (padded_w - W) // 2
        y1 = y0 + H
        x1 = x0 + W

        images_crop = images_scaled[:, :, y0:y1, x0:x1]

        new_targets = []
        images_crops = []
        for tgt_idx in range(len(targets)):
            tgt_o = targets[tgt_idx]
            tgt = copy.deepcopy(tgt_o)

            if "boxes" in tgt:
                boxes = tgt["boxes"].clone()

                boxes[:, [0, 2]] *= scale
                boxes[:, [1, 3]] *= scale

                boxes[:, [0, 2]] += pad_left
                boxes[:, [1, 3]] += pad_top

                boxes[:, [0, 2]] -= x0
                boxes[:, [1, 3]] -= y0

                boxes[:, 0::2].clamp_(0, W)
                boxes[:, 1::2].clamp_(0, H)

                keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                tgt["boxes"] = boxes[keep]
                tgt["labels"] = tgt["labels"][keep]

            if "masks" in tgt:
                masks = tgt["masks"].float()

                masks = F.interpolate(
                    masks.unsqueeze(1),
                    size=(new_h, new_w),
                    mode="nearest"
                ).squeeze(1)

                if pad_h > 0 or pad_w > 0:
                    masks = F.pad(
                        masks,
                        (pad_left, pad_right, pad_top, pad_bottom),
                        value=0.0
                    )

                masks = masks[:, y0:y1, x0:x1]
                tgt["masks"] = masks

            if tgt["boxes"].size(0) > 0:
                images_crops.append(images_crop[tgt_idx])
                new_targets.append(tgt)
            else:
                images_crops.append(images[tgt_idx])
                new_targets.append(tgt_o)

        images_crops = torch.stack(images_crops, dim=0)
        return images_crops, new_targets


    def local_night_degrade(
        self,
        feats,
        gamma_range=(1.3, 2.4),
        brightness_range=(0.4, 0.85),
        noise_std_range=(0.0, 0.03),
        color_shift_range=(-0.06, 0.03),
    ):
        """
        夜间退化模拟（训练增强）：
        - gamma 压暗中高亮区域；
        - brightness 进一步下压整体亮度；
        - 轻量颜色偏移 + 传感器噪声，贴近夜间成像分布。
        """
        x = feats * 0.5 + 0.5
        x = torch.clamp(x, 0.0, 1.0)

        b = x.size(0)
        device = x.device

        gamma = torch.empty(b, 1, 1, 1, device=device).uniform_(*gamma_range)
        brightness = torch.empty(b, 1, 1, 1, device=device).uniform_(*brightness_range)
        x = torch.clamp((x ** gamma) * brightness, 0.0, 1.0)

        color_shift = torch.empty(b, 3, 1, 1, device=device).uniform_(*color_shift_range)
        blue_boost = torch.empty(b, 1, 1, 1, device=device).uniform_(0.0, 0.05)
        color_shift[:, 2:3] = color_shift[:, 2:3] + blue_boost
        x = torch.clamp(x + color_shift, 0.0, 1.0)

        noise_std = torch.empty(b, 1, 1, 1, device=device).uniform_(*noise_std_range)
        x = torch.clamp(x + torch.randn_like(x) * noise_std, 0.0, 1.0)

        y = x * 2.0 - 1.0
        return torch.clamp(y, -1.0, 1.0).float()

    ############################
    # 新增：Retinex 风格局部变换 + 自适应 gamma 夜景增强
    ############################

    def local_retinex(self, feats, kernel_sz=31, eps=1e-3):
        """
        简化 Retinex：
        - 输入 feats ~ [-1,1]，先映射到 [0,1]
        - 估计局部照度 I（avg pool）
        - 在 log 域做 R = log(1+x) - log(1+I)
        - 再做一次 mean/std 归一化，映射回 [-1,1]
        """
        B, C, H, W = feats.size()
        x = feats * 0.5 + 0.5
        x = torch.clamp(x, 0.0, 1.0)

        pool = nn.AvgPool2d(kernel_size=kernel_sz, stride=1, padding=kernel_sz // 2)
        illum = pool(x)
        illum = torch.clamp(illum, eps, 1.0)

        r = torch.log1p(x) - torch.log1p(illum)

        mean, std = calc_mean_std(r)
        r_norm = (r - mean) / (std + 1e-3)
        r_norm = torch.tanh(r_norm)
        return r_norm.float()

    def local_gamma_night(self, feats, gamma_min=0.4, gamma_max=1.4, eps=1e-3, kernel_sz = 15):
        """
        夜景增强（替代纯 gamma）：
        - 先用局部平均估计照度 illum
        - 计算“重照明”增益 gain = (target / illum) ** alpha，并做上限约束，避免过曝
        - 仅对暗部更强地应用增益（由 illum 生成的暗部权重）
        其中 alpha 由照度推导出的强度图控制（纯算法式，不使用可学习参数）。

        备注：为保持接口兼容，沿用 gamma_min/gamma_max 作为 alpha 的取值范围（并不再直接做幂次 gamma）。
        """
        x = feats * 0.5 + 0.5
        x = torch.clamp(x, 0.0, 1.0)

        # 局部照度估计（更稳：对噪声不敏感、不会像幂次那样拉爆高光）
        pool = nn.AvgPool2d(kernel_size=kernel_sz, stride=1, padding=kernel_sz // 2)
        illum = torch.clamp(pool(x), eps, 1.0)

        # 由照度生成“增强强度图”：越暗越强（不使用可学习参数）
        # strength in [0,1]
        strength = torch.clamp((0.65 - illum) / 0.65, 0.0, 1.0)
        alpha = gamma_min + (gamma_max - gamma_min) * strength  # [B,1,H,W]

        # 暗部权重：illum 越暗，权重越大
        dark_w = torch.clamp(1.0 - illum, 0.0, 1.0) ** 1.5

        target = 0.60
        gain = (target / illum) ** alpha
        gain = torch.clamp(gain, 1.0, 4.0)

        x_relit = x * (1.0 + dark_w * (gain - 1.0))
        x_relit = torch.clamp(x_relit, 0.0, 1.0)

        # 轻量对比度提升（增强后压一压灰雾感）
        contrast = 1.0 + 0.25 * strength
        x_relit = torch.clamp((x_relit - 0.5) * contrast + 0.5, 0.0, 1.0)

        y = x_relit * 2.0 - 1.0
        return torch.clamp(y, -1.0, 1.0).float()

    def _snorm_restore_from_aug(
        self,
        feats,
        beta_0=2.5,
        mask_soft_temp=8.0,
        error_thresh_1=0.14,
        topk_num=2,
        kernel_sz_set_t=None,
        draw_flag=False,
    ):
        """
        多尺度特征融合函数：
        1) 多尺度 user_norm_v2 变换
        2) local_gamma_night 夜景增强
        所有候选通过 weight_gen_unet2 打分，Top-K Softmax 加权融合。
        """

        beta_0 = float(os.getenv("SNORM_BETA_0", "6"))
        mask_soft_temp = float(os.getenv("SNORM_MASK_SOFT_TEMP", "20.0"))
        topk_num = int(float(os.getenv("SNORM_TOPK_NUM", "4")))
        norm_ema = float(os.getenv("SNORM_NORM_EMA", "0.92"))
        error_thresh_1 = float(os.getenv("SNORM_ERROR_THRESH_1", "0.1"))

        medpool_0 = MedianPool2d(kernel_size=3, stride=1, padding=1)
        medpool_1 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)

        feats_mem = []
        scores_mem = []
        feats_all = [feats]
        masks_all = []

        # 1) 多尺度 user_norm_v2 变换
        for idx_ in range(len(kernel_sz_set_t)):
            kernel_sz = [kernel_sz_set_t[idx_][0], kernel_sz_set_t[idx_][1]]
            w_u = kernel_sz_set_t[idx_][2]
            feats_ = self.user_norm_v2(
                feats,
                kernel_sz_set=kernel_sz,
                w_a=1.0,
                w_u=w_u,
                ema=norm_ema,
                eps=1e-5,
            )
            feats_all.append(feats_)

        # 2) local_gamma_night 夜景增强
        kernel_sz_set_gm = [91]
        gamma_min = 0.3
        gamma_max = 2.0
        for kernel_sz in kernel_sz_set_gm:
            feats_gamma = self.local_gamma_night(
                feats,
                gamma_min=gamma_min,
                gamma_max=gamma_max,
                kernel_sz=kernel_sz,
            )
            feats_all.append(feats_gamma)

        medpool_1 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)
        feats_mem = []
        scores_mem = []

        B, C, H, W = feats.size()
        feats_all = torch.stack(feats_all, dim=1)
        feats_all = feats_all.view(-1, C, H, W)
        scores_all = self.weight_gen_unet2(feats_all).softmax(dim=1)[:, 0:1]
        Hs, Ws = int(scores_all.size(-2)), int(scores_all.size(-1))

        feats_all = feats_all.view(B, -1, C, H, W)
        scores_all = scores_all.view(B, -1, 1, Hs, Ws)

        scores_w0 = scores_all[:, 0]
        feats_0 = feats_all[:, 0]

        n_views_all = int(feats_all.size(1))
        for idx_ in range(n_views_all):
            scores_w = scores_all[:, idx_]
            feats_ = feats_all[:, idx_]

            delta = (scores_w - scores_w0)
            mask = torch.sigmoid(mask_soft_temp * delta)
            scores_w_l = medpool_1(mask * scores_w)
            mask = medpool_1(mask)
            scores_w = scores_w_l * mask + (1 - mask) * scores_w

            scores_lup = scores_w0 * (1 - mask) + scores_w * mask
            mask_f = F.interpolate(
                mask,
                size=(feats_.size(-2), feats_.size(-1)),
                mode='bicubic',
                align_corners=False,
            )
            feats_l0 = feats_0 * (1 - mask_f) + feats_ * mask_f

            feats_mem.append(feats_l0.clone())
            scores_mem.append(scores_lup.clone())

        scores_mem_t = torch.cat(scores_mem, dim=1)
        n_views = int(scores_mem_t.size(1))
        topk_sel = min(topk_num, max(1, n_views))
        top_scores, top_idx = torch.topk(scores_mem_t, k=topk_sel, dim=1)
        top_scores = top_scores - top_scores[:, -1:]
        top_weights = torch.softmax(top_scores * beta_0, dim=1)
        top_weights = F.interpolate(
            top_weights,
            size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
            mode='bicubic',
            align_corners=False,
        )
        top_weights = top_weights / (top_weights.sum(dim=1, keepdim=True) + 1e-6)
        top_idx = F.interpolate(
            top_idx.float(),
            size=(feats_mem[0].size(-2), feats_mem[0].size(-1)),
            mode='nearest',
        ).long().clamp(0, n_views - 1)

        feats_mem_t = torch.stack(feats_mem, dim=1)
        c_dim = int(feats_mem_t.size(2))
        top_idx_feat = top_idx.unsqueeze(2).expand(-1, -1, c_dim, -1, -1)
        top_feats = torch.gather(feats_mem_t, dim=1, index=top_idx_feat)
        feats_restore = (top_feats * top_weights.unsqueeze(2)).sum(dim=1)

        output_dict = {'feature_dict': [feats_restore], 'weight_dict': scores_mem}

        return feats_restore, output_dict, feats_mem

    def visualize_and_save(
        self,
        image_x,
        target,
        save_path,
        title=None,
        dpi=150
    ):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        image = image_x * 0.5 + 0.5
        img = image.permute(1, 2, 0).cpu().numpy()
        ax.imshow(img)
        ax.axis("off")

        if title is not None:
            ax.set_title(title)

        for box, label in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box.tolist()
            ax.add_patch(
                plt.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    linewidth=2
                )
            )
            ax.text(
                x1, y1 - 2,
                str(int(label)),
                color="white",
                fontsize=8,
                bbox=dict(facecolor="black", alpha=0.5, pad=1)
            )

        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02, dpi=dpi)
        plt.close(fig)


def calc_mean_std(feat, eps=1e-8):
    size = feat.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def calc_mean_std_batch(feat, eps=1e-8):
    size = feat.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.permute(1, 0, 2, 3).view(C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std
