import numpy as np
import random
import os
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
#import torchvision.transforms as T
import detection.utils.transforms.transforms as T
from detection.utils.layer import GradientReversal
from terminaltables import AsciiTable

from detection.layers import grad_reverse, softmax_focal_loss, sigmoid_focal_loss, style_pool2d, l2_loss
from .backbone import build_backbone
from .roi_heads import BoxHead
from .rpn import RPN

import cv2
import math
import copy
import csv
from contextlib import contextmanager

class _A3FrozenStageRecompute(torch.autograd.Function):
    """Checkpoint a frozen Tensor-to-Tensor stage for legacy PyTorch."""

    @staticmethod
    def forward(ctx, tensor, module):
        ctx.module = module
        ctx.save_for_backward(tensor)
        with torch.no_grad():
            return module(tensor)

    @staticmethod
    def backward(ctx, grad_output):
        saved, = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        with torch.enable_grad():
            recompute_input = saved.detach().requires_grad_(True)
            recompute_output = ctx.module(recompute_input)
            grad_input, = torch.autograd.grad(
                recompute_output, (recompute_input,), grad_output,
                retain_graph=False, create_graph=False,
                allow_unused=True,
            )
        del recompute_output, recompute_input
        return grad_input, None



#from detection.modeling.contrastive.GraphContrast import GraphContrastive
from detection.modeling.discriminator.InDiscriminator import InstanceDiscriminator
#from gan.I2IPool_1115 import I2ITienhance
#from detection.modeling.norm.SNorm import SNorm
#from detection.modeling.norm.R202503X.SNorm_0322_god import SNorm
#from detection.modeling.norm.R202503X.SNorm_0322_valid import SNorm
#from detection.modeling.norm.R202503X.SNorm_0322_valid_refine import SNorm
from detection.modeling.norm.R202509x.SNorm_0322_valid_refine import SNorm
from detection.modeling.norm.selective_ahdr import SelectiveAHDRGate
from detection.modeling.norm.detection_benefit import (
    DetectionBenefitPredictor,
    DetectionSemanticBenefitPredictor,
)
from detection.modeling.cdfkd import (
    ConservativeSourceDiversification,
    FeatureResidualAdapter,
    MultiScaleSpatialEnhancementAdapter,
    SpatialEnhancementAdapter,
    global_feature_distillation,
    hard_positive_detection_loss,
    instance_feature_distillation,
    resolve_cdfkd_config,
)
from detection.modeling.advsp import (
    SpectralPerturbationModule, make_spectral_factors,
    update_spectral_factors, fft_backend_name, _tensor_abs_stats,
)
#from detection.modeling.norm.R202509x.SNorm_0322_valid_refine_expmamba import SNorm



@contextmanager
def _advsp_saved_tensor_offload(enabled):
    """Offload max-stage saved activations to CPU without breaking input grads."""
    graph = getattr(torch.autograd, 'graph', None)
    hooks = getattr(graph, 'saved_tensors_hooks', None) if graph is not None else None
    if not enabled or hooks is None:
        yield
        return

    def pack(tensor):
        if not tensor.is_cuda:
            return (None, tensor)
        return (tensor.device, tensor.detach().cpu())

    def unpack(packed):
        device, tensor = packed
        if device is None:
            return tensor
        return tensor.to(device=device)

    with hooks(pack, unpack):
        yield

#
from torch.utils.tensorboard import SummaryWriter
from detection.modeling.norm.script import generate_rect_boxes, select_rect_proposals, select_best_feature, \
generate_rect_boxes_v2, select_rect_proposals_v2, select_rect_weight_v2, select_best_weight, \
select_rect_weight_v3, select_rect_weight_v4, scoring_loss, select_rect_weight_v5, class_loss, \
select_rect_weight_v6, select_rect_weight_v7, select_rect_labels_v7

from detection.modeling.norm.dice_loss import DiceLoss


class ModuleSet(nn.Module):
    def __init__(self, cfg, positive_fraction=0.25, use_eval_head = False, eval_head_num=5, use_memory_conv=False):
        super(ModuleSet, self).__init__()
        self.cfg = cfg
        backbone = build_backbone(cfg)
        in_channels = backbone.out_channels

        #self.backbone = backbone
        
        # 处理 VGG16 backbone
        if cfg.MODEL.BACKBONE.NAME == 'vgg16':
            # VGG16 features 结构: [0-3] 第一个卷积块, [4-7] 第二个卷积块, [8-11] 第三个卷积块, [12-15] 第四个卷积块, [16-19] 第五个卷积块
            self.backbone_0 = backbone[:4]  # 第一个卷积块
            self.backbone_1 = backbone[4:8]  # 第二个卷积块
            self.backbone_2 = backbone[8:12]  # 第三个卷积块
            self.backbone_3 = backbone[12:16]  # 第四个卷积块
            self.backbone_3n = copy.deepcopy(backbone[12:16])
        else:
            # 处理 ResNet backbone
            self.backbone_0 = backbone.stem
            self.backbone_1 = backbone.layer1
            self.backbone_2 = backbone.layer2
            self.backbone_3 = backbone.layer3
            self.backbone_3n = copy.deepcopy(backbone.layer3)
        
        
        #self.rpn = RPN(cfg, in_channels)
        #self.box_head = BoxHead(cfg, in_channels)

        self.rpn_eval = RPN(cfg, in_channels)
        self.box_head_eval = BoxHead(cfg, in_channels)

        self.rpn_norm = RPN(cfg, in_channels)
        self.box_head_norm = BoxHead(cfg, in_channels)

        if cfg.MODEL.MODE.PJOTYPE == 'BN':
            pass
        elif cfg.MODEL.MODE.PJOTYPE == 'NBIAS':
            #base: 0000_1116.log
            #self.proj_norm = nn.BatchNorm2d(512)
            #base: 0000_111x.log
            #self.proj_norm = nn.InstanceNorm2d(512)

            #
            '''
            self.proj_norm = nn.Sequential(
                nn.BatchNorm2d(512),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
                #nn.ReLU()
            )
            '''
            '''
            self.proj_norm = nn.Sequential(
                nn.InstanceNorm2d(512),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
                nn.ReLU()
            )
            '''
            
            #self.proj_norm = nn.Sequential(
            #    SNorm(),
            #    #nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            #    #nn.ReLU()
            #)
            self.proj_norm = SNorm()
            self.structure_guided_ahdr_enabled = bool(
                cfg.C2_STRUCTURE_GUIDANCE.ENABLED
            )
            self.proj_norm.configure_structure_guidance(
                enabled=self.structure_guided_ahdr_enabled,
                cue_type=cfg.C2_STRUCTURE_GUIDANCE.CUE_TYPE,
                strength=cfg.C2_STRUCTURE_GUIDANCE.STRENGTH,
                cue_scale=cfg.C2_STRUCTURE_GUIDANCE.CUE_SCALE,
                blur_kernel=cfg.C2_STRUCTURE_GUIDANCE.BLUR_KERNEL,
            )
            if self.structure_guided_ahdr_enabled:
                print(
                    '[C2 STRUCTURE-GUIDED AHDR] enabled=True '
                    'cue={} strength={} parameters=0'.format(
                        cfg.C2_STRUCTURE_GUIDANCE.CUE_TYPE,
                        cfg.C2_STRUCTURE_GUIDANCE.STRENGTH,
                    )
                )
            self.detection_benefit_enabled = bool(
                cfg.C3_DETECTION_BENEFIT.ENABLED
            )
            if self.detection_benefit_enabled:
                self.detection_benefit_predictor = DetectionBenefitPredictor(
                    channels=3,
                    hidden_channels=cfg.C3_DETECTION_BENEFIT.HIDDEN_CHANNELS,
                    initial_alpha=cfg.C3_DETECTION_BENEFIT.INITIAL_ALPHA,
                )
                print(
                    '[C3 DETECTION-BENEFIT] predictor parameters =',
                    self.detection_benefit_predictor.parameter_count(),
                )
            else:
                self.detection_benefit_predictor = None
            self.detection_semantic_benefit_enabled = bool(
                cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED
            )
            if self.detection_semantic_benefit_enabled:
                if int(cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.FEATURE_CHANNELS) != int(in_channels):
                    raise ValueError(
                        'C3-V2 semantic channels mismatch: config=%s backbone=%s'
                        % (
                            cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.FEATURE_CHANNELS,
                            in_channels,
                        )
                    )
                self.detection_semantic_benefit_predictor = (
                    DetectionSemanticBenefitPredictor(
                        in_channels=in_channels,
                        projection_channels=(
                            cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.PROJECTION_CHANNELS
                        ),
                        hidden_channels=(
                            cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.HIDDEN_CHANNELS
                        ),
                        initial_alpha=(
                            cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.INITIAL_ALPHA
                        ),
                    )
                )
                print(
                    '[C3-V2 DETECTION-SEMANTIC BENEFIT] predictor parameters =',
                    self.detection_semantic_benefit_predictor.parameter_count(),
                )
            else:
                self.detection_semantic_benefit_predictor = None
            self.selective_ahdr_enabled = bool(cfg.SELECTIVE_AHDR.ENABLED)
            if self.selective_ahdr_enabled:
                self.selective_ahdr_gate = SelectiveAHDRGate(
                    channels=3,
                    hidden_channels=cfg.SELECTIVE_AHDR.HIDDEN_CHANNELS,
                    alpha_max=cfg.SELECTIVE_AHDR.ALPHA_MAX,
                    gate_init=cfg.SELECTIVE_AHDR.GATE_INIT,
                )
                print(
                    "[B1 SELECTIVE-AHDR] gate parameters =",
                    self.selective_ahdr_gate.parameter_count(),
                )
            else:
                self.selective_ahdr_gate = None

            #self.proj_dbias = I2ITienhance(cfg)
        
        self.ada_layers = [False, True, True]
        self.ada_layers_stride = []
        
        self.llayers_rois = [[0,0.5], [0.2, 0.5], [0.2, 0.5]]
        self.ada_layers_rois = []

        self.positive_fraction = positive_fraction
        self.cdfkd_adapter = None
        self.cdfkd_feature_adapter = None
        self.cdfkd_diversification = None
        self.cdfkd_spectral = None
        self.cdfkd_config = None
        self._cdfkd_identity_checked = False
        self._cdfkd_e2_anchor_params = None
        if os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD':
            self.cdfkd_config = resolve_cdfkd_config()
            if self.cdfkd_config['rgb_adapter']:
                cls = (MultiScaleSpatialEnhancementAdapter if
                       self.cdfkd_config['adapter_type'] == 'multiscale'
                       else SpatialEnhancementAdapter)
                self.cdfkd_adapter = cls(self.cdfkd_config['rgb_channels'],
                    self.cdfkd_config['rgb_residual_scale'])
            if self.cdfkd_config['feature_adapter']:
                self.cdfkd_feature_adapter = FeatureResidualAdapter(
                    1024, self.cdfkd_config['feature_channels'],
                    self.cdfkd_config['feature_residual_scale'])
            if self.cdfkd_config.get('source_diversification', True):
                self.cdfkd_diversification = ConservativeSourceDiversification(
                    self.cdfkd_config['div_strength'])
            else:
                print('[CDFKD SOURCE] source_diversification=False mode=original_source_only')
            if self.cdfkd_config.get('advsp', False):
                self.cdfkd_spectral = SpectralPerturbationModule(
                    csg=self.cdfkd_config['advsp_csg'],
                    tsg=self.cdfkd_config['advsp_tsg'],
                    scg=self.cdfkd_config['advsp_scg'],
                    delta_min=self.cdfkd_config['advsp_delta_min'],
                    delta_max=self.cdfkd_config['advsp_delta_max'],
                    object_protect=self.cdfkd_config['advsp_object_protect'],
                    object_rho=self.cdfkd_config['advsp_object_rho'],
                )
                print(
                    '[ADVSP CONFIG] preset={} CSG={} TSG={} SCG={} '
                    'random_only={} r={} steps={} update_tau={} '
                    'delta_min={} delta_max={} mu={} lambda={} '
                    'object_protect={} object_rho={} FFT={}'.format(
                        self.cdfkd_config['preset'],
                        self.cdfkd_config['advsp_csg'],
                        self.cdfkd_config['advsp_tsg'],
                        self.cdfkd_config['advsp_scg'],
                        self.cdfkd_config['advsp_random_only'],
                        self.cdfkd_config['advsp_radius'],
                        self.cdfkd_config['advsp_steps'],
                        self.cdfkd_config['advsp_tau'],
                        self.cdfkd_config['advsp_delta_min'],
                        self.cdfkd_config['advsp_delta_max'],
                        self.cdfkd_config['advsp_mu'],
                        self.cdfkd_config['advsp_lambda'],
                        self.cdfkd_config['advsp_object_protect'],
                        self.cdfkd_config['advsp_object_rho'],
                        fft_backend_name(),
                    )
                )
    
    def snapshot_cdfkd_e2_anchor(self):
        """Snapshot the checkpoint-initialized AHDR parameters for anchoring."""
        if self.cdfkd_config is None or not (
                self.cdfkd_config.get('e2_anchor', False) or
                self.cdfkd_config.get('e2_consistency', False) or
                self.cdfkd_config.get('object_feature_consistency', False)):
            return
        params = tuple(self.proj_norm.render_net.parameters())
        self._cdfkd_e2_anchor_params = tuple(
            param.detach().clone() for param in params
        )
        if self.cdfkd_config.get('e2_anchor', False):
            print('[E2 ANCHOR] snapshotted {} render parameters weight={}'.format(
                sum(param.numel() for param in params),
                self.cdfkd_config['e2_anchor_weight'],
            ))
        if self.cdfkd_config.get('e2_consistency', False):
            print('[E2 CONSISTENCY] snapshotted {} official render parameters weight={}'.format(
                sum(param.numel() for param in params),
                self.cdfkd_config['e2_consistency_weight'],
            ))
        if self.cdfkd_config.get('object_feature_consistency', False):
            print('[OBJECT FEATURE] snapshotted {} official render parameters weight={}'.format(
                sum(param.numel() for param in params),
                self.cdfkd_config['object_feature_consistency_weight'],
            ))

    def _cdfkd_e2_anchor_loss(self):
        if not self.cdfkd_config.get('e2_anchor', False):
            return None
        if self._cdfkd_e2_anchor_params is None:
            raise RuntimeError('[E2 ANCHOR] checkpoint snapshot is missing')
        current = tuple(self.proj_norm.render_net.parameters())
        if len(current) != len(self._cdfkd_e2_anchor_params):
            raise RuntimeError('[E2 ANCHOR] parameter snapshot mismatch')
        # Relative RMS displacement is scale-aware. Plain parameter MSE is
        # ~1e-8 at the learning rates used here and is numerically irrelevant
        # beside a ~1e-1 detection loss even with lambda=0.1.
        diff_sq = current[0].sum() * 0.0
        ref_sq = current[0].sum().detach() * 0.0
        count = 0
        for param, reference in zip(current, self._cdfkd_e2_anchor_params):
            diff_sq = diff_sq + (param - reference).pow(2).sum()
            ref_sq = ref_sq + reference.pow(2).sum()
            count += param.numel()
        denom = (ref_sq / float(max(1, count))).sqrt().clamp(min=1e-6)
        rms = (diff_sq / float(max(1, count)) + 1e-16).sqrt()
        return rms / denom

    def _cdfkd_official_e2_render(self, images, targets, microbatch=1):
        """Render clean source with the checkpoint E2 without a persistent copy.

        This is called before the trainable min-stage render graph is built.
        Parameter values are swapped under no_grad, reference outputs are
        detached, and the current trainable values are restored immediately.
        """
        if self._cdfkd_e2_anchor_params is None:
            raise RuntimeError('[E2 CONSISTENCY] official checkpoint snapshot is missing')
        params = tuple(self.proj_norm.render_net.parameters())
        if len(params) != len(self._cdfkd_e2_anchor_params):
            raise RuntimeError('[E2 CONSISTENCY] parameter snapshot mismatch')
        current_values = tuple(param.detach().clone() for param in params)
        rendered_parts = []
        try:
            with torch.no_grad():
                for param, reference in zip(params, self._cdfkd_e2_anchor_params):
                    param.copy_(reference)
                for start in range(0, images.size(0), microbatch):
                    end = min(images.size(0), start + microbatch)
                    rendered_part, _ = self.dist_prog(
                        images[start:end].detach(), targets[start:end],
                        stride=8, force_eval_render=True,
                    )
                    rendered_parts.append(rendered_part.detach())
        finally:
            with torch.no_grad():
                for param, value in zip(params, current_values):
                    param.copy_(value)
        return torch.cat(rendered_parts, dim=0)

    @staticmethod
    def _cdfkd_render_consistency_loss(current, reference):
        current_flat = current.float().view(current.size(0), -1)
        reference_flat = reference.float().view(reference.size(0), -1)
        return (1.0 - F.cosine_similarity(
            current_flat, reference_flat, dim=1, eps=1e-8
        )).mean()

    @staticmethod
    def _cdfkd_object_feature_consistency_loss(current, reference, targets,
                                               img_metas):
        """Cosine consistency on GT-aligned C4 regions only.

        The reference is the frozen official-E2 clean-source C4 tensor. The
        current tensor is the trainable-E2 adversarial C4 tensor before the
        feature adapter. GT boxes are projected to C4 by the actual valid image
        extent, then each object crop is pooled to one channel descriptor.
        """
        losses = []
        _, _, feat_h, feat_w = current.size()
        for index, target in enumerate(targets):
            boxes = target['boxes']
            if boxes.numel() == 0:
                continue
            img_w = max(float(img_metas[index]['img_shape'][0]), 1.0)
            img_h = max(float(img_metas[index]['img_shape'][1]), 1.0)
            for box in boxes:
                x1 = int(torch.floor(box[0].detach() * feat_w / img_w).item())
                y1 = int(torch.floor(box[1].detach() * feat_h / img_h).item())
                x2 = int(torch.ceil(box[2].detach() * feat_w / img_w).item())
                y2 = int(torch.ceil(box[3].detach() * feat_h / img_h).item())
                x1 = max(0, min(feat_w - 1, x1))
                y1 = max(0, min(feat_h - 1, y1))
                x2 = max(x1 + 1, min(feat_w, x2))
                y2 = max(y1 + 1, min(feat_h, y2))
                current_obj = current[index:index + 1, :, y1:y2, x1:x2]
                reference_obj = reference[index:index + 1, :, y1:y2, x1:x2]
                current_vec = F.adaptive_avg_pool2d(
                    current_obj.float(), 1
                ).view(1, -1)
                reference_vec = F.adaptive_avg_pool2d(
                    reference_obj.float(), 1
                ).view(1, -1)
                losses.append(1.0 - F.cosine_similarity(
                    current_vec, reference_vec, dim=1, eps=1e-8
                ).mean())
        if not losses:
            return current.sum() * 0.0
        return torch.stack(losses).mean()

    @staticmethod
    def _cdfkd_adapter_anchor_loss(feature, feature_base):
        residual = feature - feature_base
        denom = feature_base.detach().abs().mean().clamp(min=1e-6)
        return residual.abs().mean() / denom

    def prev_norm(self, x):
        
        return x
    
    def back_norm_wo_snorm(self, x):
        #x = self.backbone_2(x)

        x = self.backbone_0(x)
        x = self.backbone_1(x)
        x = self.backbone_2(x)
        x = self.backbone_3(x)
        return x
    
    def back_norm_w_snorm(self, x):
        _a3_checkpoint = (
            os.environ.get(
                'SNORM_ASAN_AHDR_DET_SUPERVISION', '0') == '1'
            and os.environ.get(
                'SNORM_ASAN_A3_GRAD_CHECKPOINT', '0') == '1'
            and self.training
        )
        if _a3_checkpoint:
            x = _A3FrozenStageRecompute.apply(x, self.backbone_0)
            x = _A3FrozenStageRecompute.apply(x, self.backbone_1)
            x = _A3FrozenStageRecompute.apply(x, self.backbone_2)
            x = _A3FrozenStageRecompute.apply(x, self.backbone_3)
        else:
            x = self.backbone_0(x)
            x = self.backbone_1(x)
            x = self.backbone_2(x)
            x = self.backbone_3(x)

        #x = self.backbone_2n(x)
        return x

    def forward_a5_detector_refinement(
            self, images, img_metas, targets,
            results_parameters=None, test_exm=0):
        a5_experiment = os.environ.get('SNORM_EXPERIMENT', 'E0')
        if (a5_experiment not in (
                'ASAN_A5_DET_REFINE',
                'ASAN_A5_SMALL_OBJECT_REFINE') or not self.training):
            raise RuntimeError(
                'A5 detector refinement is training-only and requires '
                'an A5 experiment'
            )
        if self.proj_norm._input_normalizer != 'asan':
            raise RuntimeError('A5 requires the ASAN input normalizer')
        if self.proj_norm.asan is None:
            raise RuntimeError('A5 requires a loaded ASAN module')

        # Frozen representation path: formal inference ASAN followed by the
        # existing fixed-Step6 SNorm/AHDR implementation.  Detector heads are
        # intentionally outside this no_grad boundary.
        with torch.no_grad():
            transformed, _ = self.dist_prog(
                images.detach(), targets, stride=8, domain='source',
                moe_mode=7, force_eval_render=True,
            )
            transformed = transformed.detach()
            clean_features = self.back_norm_wo_snorm(images.detach()).detach()
            transformed_features = self.back_norm_wo_snorm(
                transformed
            ).detach()

        clean_proposals, clean_rpn_losses, _, _ = self.rpn_norm(
            images, clean_features, img_metas, targets
        )
        clean_rpn_audit = (
            dict(self.rpn_norm._a5_small_audit)
            if a5_experiment == 'ASAN_A5_SMALL_OBJECT_REFINE'
            and hasattr(self.rpn_norm, '_a5_small_audit') else None
        )
        _, clean_box_losses, _, _, _, _, _, _, _ = self.box_head_norm(
            clean_features, clean_proposals, img_metas, targets,
            results_parameters=results_parameters, test_exm=test_exm,
        )
        clean_roi_audit = (
            dict(self.box_head_norm._a5_small_audit)
            if a5_experiment == 'ASAN_A5_SMALL_OBJECT_REFINE'
            and hasattr(self.box_head_norm, '_a5_small_audit') else None
        )
        transformed_proposals, transformed_rpn_losses, _, _ = self.rpn_norm(
            images, transformed_features, img_metas, targets
        )
        transformed_rpn_audit = (
            dict(self.rpn_norm._a5_small_audit)
            if a5_experiment == 'ASAN_A5_SMALL_OBJECT_REFINE'
            and hasattr(self.rpn_norm, '_a5_small_audit') else None
        )
        _, transformed_box_losses, _, _, _, _, _, _, _ = (
            self.box_head_norm(
                transformed_features, transformed_proposals,
                img_metas, targets,
                results_parameters=results_parameters, test_exm=test_exm,
            )
        )
        transformed_roi_audit = (
            dict(self.box_head_norm._a5_small_audit)
            if a5_experiment == 'ASAN_A5_SMALL_OBJECT_REFINE'
            and hasattr(self.box_head_norm, '_a5_small_audit') else None
        )
        if a5_experiment == 'ASAN_A5_SMALL_OBJECT_REFINE':
            audits = (
                clean_rpn_audit, clean_roi_audit,
                transformed_rpn_audit, transformed_roi_audit,
            )
            if any(audit is None for audit in audits):
                raise RuntimeError(
                    'A5-1 required matched-GT audit is unavailable'
                )
        else:
            audits = None
        return {
            'clean_rpn_losses': clean_rpn_losses,
            'clean_box_losses': clean_box_losses,
            'transformed_rpn_losses': transformed_rpn_losses,
            'transformed_box_losses': transformed_box_losses,
            'transformed_requires_grad': transformed.requires_grad,
            'clean_features_requires_grad': clean_features.requires_grad,
            'transformed_features_requires_grad': (
                transformed_features.requires_grad
            ),
            'small_object_audit': (
                {
                    'clean_rpn': clean_rpn_audit,
                    'clean_roi': clean_roi_audit,
                    'transformed_rpn': transformed_rpn_audit,
                    'transformed_roi': transformed_roi_audit,
                } if audits is not None else None
            ),
        }

    def _forward_trained_norm_detector(
            self, images, detector_input, img_metas, targets,
            results_parameters=None, test_exm=0):
        required_modules = (
            'backbone_0', 'backbone_1', 'backbone_2', 'backbone_3',
            'rpn_norm', 'box_head_norm',
        )
        missing_modules = [
            name for name in required_modules if not hasattr(self, name)
        ]
        if missing_modules:
            raise RuntimeError(
                'Trained norm detector modules are unavailable: %s'
                % missing_modules
            )
        features_detector = self.back_norm_wo_snorm(detector_input)
        proposals_detector, rpn_losses_detector, _, _ = self.rpn_norm(
            images, features_detector, img_metas, targets
        )
        dets_detector, box_losses_detector, _, _, _, _, _, _, _ = (
            self.box_head_norm(
                features_detector,
                proposals_detector,
                img_metas,
                targets,
                results_parameters=results_parameters,
                test_exm=test_exm,
            )
        )
        return {
            'dets_wo': None,
            'dets_w': dets_detector,
            'features_wo': None,
            'features_w': features_detector,
            'rpn_losses_wo': None,
            'box_losses_wo': None,
            'rpn_losses_w': rpn_losses_detector,
            'box_losses_w': box_losses_detector,
            'features_prev': detector_input,
            'feat_dict': None,
        }

    @staticmethod
    def _step6_utility_image_id(img_meta):
        img_info = img_meta.get('img_info', {})
        image_id = img_info.get('id')
        if image_id is None:
            image_id = img_info.get('file_name')
        if image_id is None:
            raise RuntimeError(
                'Step6 utility audit requires img_info.id or file_name; '
                'a SNorm forward counter is not a valid image identifier'
            )
        return str(image_id)

    def _next_step6_audit_identity(self, img_metas):
        image_ids = [self._step6_utility_image_id(meta) for meta in img_metas]
        start_index = getattr(self, '_step6_oracle_evaluation_index', 0)
        evaluation_indices = [
            start_index + index for index in range(len(image_ids))
        ]
        self._step6_oracle_evaluation_index = (
            start_index + len(image_ids)
        )
        return image_ids, evaluation_indices

    @staticmethod
    def _step6_utility_detection_stats(detection):
        scores = detection.get('scores')
        if scores is None:
            raise RuntimeError(
                'Step6 utility audit requires detector scores'
            )
        scores = scores.detach().float().reshape(-1)
        count = int(scores.numel())
        if count == 0:
            return {
                'num_detections': 0,
                'mean_score': 0.0,
                'max_score': 0.0,
                'topk_mean_score': 0.0,
                'score_entropy': 0.0,
            }
        topk = min(5, count)
        score_sum = scores.sum()
        if float(score_sum.item()) > 0.0:
            probabilities = scores / score_sum
            entropy = -(
                probabilities * probabilities.clamp(min=1e-12).log()
            ).sum()
            entropy_value = float(entropy.item())
        else:
            entropy_value = 0.0
        return {
            'num_detections': count,
            'mean_score': float(scores.mean().item()),
            'max_score': float(scores.max().item()),
            'topk_mean_score': float(
                torch.topk(scores, topk)[0].mean().item()
            ),
            'score_entropy': entropy_value,
        }

    @staticmethod
    def _step6_oracle_match(detection, target, iou_threshold,
                            score_threshold):
        """Class-aware score-ordered one-to-one matching in resized space."""
        boxes = detection['boxes'].detach().float()
        labels = detection['labels'].detach().long()
        scores = detection['scores'].detach().float()
        keep = scores >= float(score_threshold)
        boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
        gt_boxes = target['boxes'].detach().to(boxes.device).float()
        gt_labels = target['labels'].detach().to(labels.device).long()
        num_predictions = int(scores.numel())
        num_gt = int(gt_labels.numel())
        if num_gt == 0:
            empty_predictions = num_predictions == 0
            return {
                'tp': 0, 'fp': num_predictions, 'fn': 0,
                'precision': 1.0 if empty_predictions else 0.0,
                'recall': 1.0, 'f1': 1.0 if empty_predictions else 0.0,
                'matched_iou_mean': 0.0, 'matched_score_mean': 0.0,
                'num_gt': 0, 'num_predictions_used': num_predictions,
                'oracle_f1': 1.0 if empty_predictions else 0.0,
                'oracle_jaccard': 1.0 if empty_predictions else 0.0,
            }
        matched_gt, matched_ious, matched_scores = set(), [], []
        for pred_index_tensor in torch.argsort(scores, descending=True):
            pred_index = int(pred_index_tensor.item())
            eligible = [
                index for index in range(num_gt)
                if index not in matched_gt
                and int(gt_labels[index].item()) == int(labels[pred_index].item())
            ]
            if not eligible:
                continue
            candidate_gt = gt_boxes[eligible]
            pred_box = boxes[pred_index].view(1, 4)
            lt = torch.max(pred_box[:, :2], candidate_gt[:, :2])
            rb = torch.min(pred_box[:, 2:], candidate_gt[:, 2:])
            wh = (rb - lt).clamp(min=0)
            intersection = wh[:, 0] * wh[:, 1]
            pred_area = ((pred_box[:, 2] - pred_box[:, 0]).clamp(min=0)
                         * (pred_box[:, 3] - pred_box[:, 1]).clamp(min=0))
            gt_area = ((candidate_gt[:, 2] - candidate_gt[:, 0]).clamp(min=0)
                       * (candidate_gt[:, 3] - candidate_gt[:, 1]).clamp(min=0))
            ious = intersection / (
                pred_area + gt_area - intersection
            ).clamp(min=1e-12)
            best_iou, best_offset = ious.max(dim=0)
            if float(best_iou.item()) >= float(iou_threshold):
                matched_gt.add(eligible[int(best_offset.item())])
                matched_ious.append(float(best_iou.item()))
                matched_scores.append(float(scores[pred_index].item()))
        tp = len(matched_gt)
        fp, fn = num_predictions - tp, num_gt - tp
        eps = 1e-12
        precision = float(tp) / (float(tp + fp) + eps)
        recall = float(tp) / (float(tp + fn) + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        jaccard = float(tp) / (float(tp + fp + fn) + eps)
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
            'recall': recall, 'f1': f1,
            'matched_iou_mean': (sum(matched_ious) / float(tp)
                                 if tp else 0.0),
            'matched_score_mean': (sum(matched_scores) / float(tp)
                                   if tp else 0.0),
            'num_gt': num_gt, 'num_predictions_used': num_predictions,
            'oracle_f1': f1, 'oracle_jaccard': jaccard,
        }

    @staticmethod
    def _write_step6_oracle_csv(path, fieldnames, rows):
        if not rows:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _write_step6_oracle_rows(self, candidate_rows, winner_rows):
        audit_dir = os.environ.get(
            'SNORM_STEP6_ORACLE_AUDIT_DIR',
            './debug/snorm_step6_oracle_audit'
        )
        self._write_step6_oracle_csv(
            os.path.join(audit_dir, 'step6_oracle.csv'),
            ['evaluation_index', 'image_id', 'candidate_step', 'tp', 'fp',
             'fn', 'precision', 'recall', 'f1', 'matched_iou_mean',
             'matched_score_mean', 'num_gt', 'num_predictions_used',
             'iou_threshold', 'score_threshold', 'oracle_f1',
             'oracle_jaccard'],
            candidate_rows,
        )
        self._write_step6_oracle_csv(
            os.path.join(audit_dir, 'step6_oracle_winner.csv'),
            ['evaluation_index', 'image_id', 'step1_f1', 'step5_f1',
             'step6_f1', 'step1_jaccard', 'step5_jaccard',
             'step6_jaccard', 'best_step_f1', 'best_step_jaccard',
             'step6_minus_step1_f1', 'step6_minus_step5_f1',
             'step5_minus_step1_f1', 'step6_minus_step1_jaccard',
             'step6_minus_step5_jaccard', 'step5_minus_step1_jaccard',
             'step1_mean_score', 'step5_mean_score', 'step6_mean_score',
             'step1_topk_mean_score', 'step5_topk_mean_score',
             'step6_topk_mean_score', 'step1_max_score', 'step5_max_score',
             'step6_max_score', 'step1_score_entropy',
             'step5_score_entropy', 'step6_score_entropy',
             'delta_topk_6_5', 'delta_topk_6_1', 'delta_mean_6_5',
             'delta_mean_6_1'],
            winner_rows,
        )

    def _write_step6_utility_rows(self, rows):
        audit_dir = os.environ.get(
            'SNORM_STEP6_UTILITY_AUDIT_DIR',
            './debug/snorm_step6_utility_audit'
        )
        os.makedirs(audit_dir, exist_ok=True)
        path = os.path.join(audit_dir, 'step6_utility.csv')
        fieldnames = [
            'image_id', 'candidate_step', 'num_detections',
            'mean_score', 'max_score', 'topk_mean_score',
            'score_entropy',
        ]
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _write_step6_signal_rows(
            self, stats, image_ids, evaluation_indices):
        fieldnames = [
            'evaluation_index', 'image_id', 'd1',
            'adaptive_threshold', 'base_step', 'd6b', 'r6b', 'c6',
            'd61', 'd65', 'd1b', 'd5b', 'd6_from_B',
            'B_mean', 'B_std', 'O1_mean', 'O1_std',
            'O5_mean', 'O5_std', 'O6_mean', 'O6_std',
        ]
        missing = [name for name in fieldnames[2:] if name not in stats]
        if missing:
            raise RuntimeError(
                'Step6 signal audit fields missing: %s' % missing
            )
        if any(len(stats[name]) != len(image_ids)
               for name in fieldnames[2:]):
            raise RuntimeError('Step6 signal audit batch size mismatch')
        rows = []
        for index, image_id in enumerate(image_ids):
            row = {
                'evaluation_index': evaluation_indices[index],
                'image_id': image_id,
            }
            for name in fieldnames[2:]:
                value = stats[name][index]
                row[name] = (
                    int(value) if name == 'base_step' else float(value)
                )
            rows.append(row)
        audit_dir = os.environ.get(
            'SNORM_STEP6_SIGNAL_AUDIT_DIR',
            './debug/snorm_step6_signal_audit'
        )
        self._write_step6_oracle_csv(
            os.path.join(audit_dir, 'step6_signal.csv'),
            fieldnames,
            rows,
        )

    def _run_step6_utility_audit(
            self, images, img_metas, targets, candidate_dict,
            image_ids, evaluation_indices,
            utility_enabled=True, oracle_enabled=False):
        if self.training:
            raise RuntimeError('Step6 audit cannot run while training')
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            raise RuntimeError('Step6 audit requires single-process evaluation')
        candidate_keys = (
            (1, 'step6_utility_step1'),
            (5, 'step6_utility_step5'),
            (6, 'step6_utility_step6'),
        )
        missing = [key for _, key in candidate_keys
                   if key not in candidate_dict]
        if missing:
            raise RuntimeError('Step6 audit candidates missing: %s' % missing)
        if len(targets) != len(img_metas):
            raise RuntimeError('Step6 oracle targets do not match img_metas')
        iou_threshold = float(os.environ.get(
            'SNORM_STEP6_ORACLE_IOU', '0.5'))
        score_threshold = float(os.environ.get(
            'SNORM_STEP6_ORACLE_SCORE_THRESHOLD', '0.05'))
        utility_rows, oracle_rows = [], []
        per_image = [{} for _ in image_ids]
        with torch.no_grad():
            for candidate_step, key in candidate_keys:
                candidate = candidate_dict.pop(key).detach()
                if self.cdfkd_adapter is not None:
                    candidate = self.cdfkd_adapter(candidate).detach()
                candidate_feature = self.back_norm_w_snorm(candidate)
                if self.cdfkd_feature_adapter is not None:
                    candidate_feature = self.cdfkd_feature_adapter(
                        candidate_feature)
                candidate_feature = candidate_feature.detach()
                candidate_proposals, _, _, _ = self.rpn_norm(
                    images, candidate_feature, img_metas, targets)
                candidate_dets, _, _, _, _, _, _, _, _ = self.box_head_norm(
                    candidate_feature, candidate_proposals, img_metas, targets)
                if len(candidate_dets) != len(image_ids):
                    raise RuntimeError('Step6 detector batch mismatch')
                for index, detection in enumerate(candidate_dets):
                    confidence = self._step6_utility_detection_stats(detection)
                    per_image[index][candidate_step] = {
                        'confidence': confidence}
                    if utility_enabled:
                        row = {'image_id': image_ids[index],
                               'candidate_step': candidate_step}
                        row.update(confidence)
                        utility_rows.append(row)
                    if oracle_enabled:
                        oracle = self._step6_oracle_match(
                            detection, targets[index], iou_threshold,
                            score_threshold)
                        per_image[index][candidate_step]['oracle'] = oracle
                        row = {
                            'evaluation_index': evaluation_indices[index],
                            'image_id': image_ids[index],
                            'candidate_step': candidate_step,
                            'iou_threshold': iou_threshold,
                            'score_threshold': score_threshold,
                        }
                        row.update(oracle)
                        oracle_rows.append(row)
                del candidate, candidate_feature, candidate_proposals
                del candidate_dets
        if utility_enabled:
            self._write_step6_utility_rows(utility_rows)
        if oracle_enabled:
            winner_rows = []
            for index, candidates in enumerate(per_image):
                def best_step(metric):
                    return max((1, 5, 6), key=lambda step: (
                        candidates[step]['oracle'][metric], -step))
                o1, o5, o6 = (candidates[step]['oracle']
                               for step in (1, 5, 6))
                c1, c5, c6 = (candidates[step]['confidence']
                               for step in (1, 5, 6))
                row = {
                    'evaluation_index': evaluation_indices[index],
                    'image_id': image_ids[index],
                    'step1_f1': o1['oracle_f1'],
                    'step5_f1': o5['oracle_f1'],
                    'step6_f1': o6['oracle_f1'],
                    'step1_jaccard': o1['oracle_jaccard'],
                    'step5_jaccard': o5['oracle_jaccard'],
                    'step6_jaccard': o6['oracle_jaccard'],
                    'best_step_f1': best_step('oracle_f1'),
                    'best_step_jaccard': best_step('oracle_jaccard'),
                    'step6_minus_step1_f1': o6['oracle_f1'] - o1['oracle_f1'],
                    'step6_minus_step5_f1': o6['oracle_f1'] - o5['oracle_f1'],
                    'step5_minus_step1_f1': o5['oracle_f1'] - o1['oracle_f1'],
                    'step6_minus_step1_jaccard': o6['oracle_jaccard'] - o1['oracle_jaccard'],
                    'step6_minus_step5_jaccard': o6['oracle_jaccard'] - o5['oracle_jaccard'],
                    'step5_minus_step1_jaccard': o5['oracle_jaccard'] - o1['oracle_jaccard'],
                }
                for step, confidence in ((1, c1), (5, c5), (6, c6)):
                    for name in ('mean_score', 'topk_mean_score',
                                 'max_score', 'score_entropy'):
                        row['step%d_%s' % (step, name)] = confidence[name]
                row['delta_topk_6_5'] = c6['topk_mean_score'] - c5['topk_mean_score']
                row['delta_topk_6_1'] = c6['topk_mean_score'] - c1['topk_mean_score']
                row['delta_mean_6_5'] = c6['mean_score'] - c5['mean_score']
                row['delta_mean_6_1'] = c6['mean_score'] - c1['mean_score']
                winner_rows.append(row)
            self._write_step6_oracle_rows(oracle_rows, winner_rows)

    def _cdfkd_advsp_detect(self, rendered, img_metas, targets):
        image = (self.cdfkd_adapter(rendered)
                 if self.cdfkd_adapter is not None else rendered)
        feature_base = self.back_norm_w_snorm(image)
        feature = (self.cdfkd_feature_adapter(feature_base)
                   if self.cdfkd_feature_adapter is not None else feature_base)
        proposals, rpn_losses, _, _ = self.rpn_norm(
            image, feature, img_metas, targets
        )
        _, box_losses, _, _, _, class_logits, labels, _, _ = self.box_head_norm(
            feature, proposals, img_metas, targets
        )
        return (image, feature, rpn_losses, box_losses, feature_base,
                class_logits, labels)

    @staticmethod
    def _cdfkd_advsp_det_loss(result):
        return sum(result[2].values()) + sum(result[3].values())

    @staticmethod
    def _cdfkd_positive_gt_confidence(result):
        """Detached GT confidence and sampled-positive count for gate auditing."""
        class_logits, labels = result[5], result[6]
        if isinstance(labels, (list, tuple)):
            labels = torch.cat(labels, dim=0)
        positive = labels > 0
        positive_count = int(positive.sum().item())
        if positive_count == 0:
            # No positive ROI is not evidence of perfect semantic preservation.
            # Return a neutral confidence and let the gate fall back to its
            # conservative floor below.
            return class_logits.new_tensor(0.0), positive_count
        logits = class_logits[positive]
        positive_labels = labels[positive]
        probs = F.softmax(logits, dim=1)
        confidence = probs.gather(
            1, positive_labels.unsqueeze(1)
        ).squeeze(1).mean().detach()
        return confidence, positive_count

    def _cdfkd_detection_benefit_gate(self, clean, adversarial):
        """Reliability gate from source GT classification semantics.

        AdvSP is allowed at full strength when positive-ROI correct-class
        confidence stays within an absolute margin of the clean branch.
        Larger semantic drops smoothly reduce the detached adversarial weight,
        but a configurable floor keeps hard examples active and prevents the
        gate from degenerating into disabling AdvSP.
        """
        clean_conf, clean_positive = self._cdfkd_positive_gt_confidence(clean)
        adv_conf, adv_positive = self._cdfkd_positive_gt_confidence(adversarial)
        margin = float(self.cdfkd_config.get('detection_gate_margin', 0.05))
        floor = float(self.cdfkd_config.get('detection_gate_floor', 0.25))
        sensitivity = float(self.cdfkd_config.get(
            'detection_gate_sensitivity', 1.0
        ))
        raw_drop = clean_conf - adv_conf
        if clean_positive == 0 or adv_positive == 0:
            excess_drop = clean_conf.new_zeros(())
            relative_drop = clean_conf.new_zeros(())
            gate = clean_conf.new_tensor(floor)
        else:
            excess_drop = torch.relu(raw_drop - margin)
            relative_drop = excess_drop / clean_conf.clamp(min=1e-6)
            scaled_drop = sensitivity * relative_drop
            gate = (1.0 - scaled_drop).clamp(min=floor, max=1.0)
        return (gate.detach(), clean_conf, adv_conf, clean_positive,
                adv_positive, raw_drop.detach(), excess_drop.detach(),
                relative_drop.detach())

    def _forward_cdfkd_advsp(self, images, img_metas, targets):
        config = self.cdfkd_config
        if self.cdfkd_spectral is None:
            raise RuntimeError('AdvSP spectral module is not initialized')
        e2_joint = bool(config.get('e2_joint', False))
        # Stage A keeps the E2 render frozen. In the joint preset, defer both
        # persistent min-stage renders until after the adversarial max-stage;
        # otherwise their graphs would overlap the already expensive inner max.
        clean_rendered = None
        if not e2_joint:
            with torch.no_grad():
                clean_rendered, _ = self.dist_prog(
                    images.detach(), targets, stride=8, force_eval_render=True,
                )
        # Do not build the trainable clean detector graph before the adversarial
        # max-stage. Keeping that BS=2 graph alive while differentiating through
        # render+detector causes the >24 GiB peak on RTX 3090. The clean detector
        # pass is mathematically independent of factor optimization, so defer it
        # until the ephemeral max-stage graph has been consumed.
        batch = images.size(0)
        factors = make_spectral_factors(
            batch, images.device, images.dtype, config['advsp_radius'],
            config['advsp_csg'], config['advsp_tsg'], config['advsp_scg'],
        )
        # Project metadata stores img_shape as (width, height), while AdvSP
        # consumes valid extents as (height, width). Keep box coordinates unchanged.
        sizes = [
            (int(meta['img_shape'][1]), int(meta['img_shape'][0]))
            for meta in img_metas
        ]
        boxes = [target.get('boxes', target.get('bbox'))
                 if isinstance(target, dict) else target for target in targets]
        sampled_deltas = torch.empty(
            batch, device=images.device, dtype=images.dtype
        ).uniform_(config['advsp_delta_min'], config['advsp_delta_max'])
        factor_names = ('alpha', 'beta', 'gamma')
        factor_diagnostics = {}
        for name, factor in zip(factor_names, factors):
            if factor is not None:
                factor_diagnostics[name] = {
                    'before': _tensor_abs_stats(factor),
                    'grad': _tensor_abs_stats(None),
                    'update': _tensor_abs_stats(None),
                    'after': _tensor_abs_stats(factor),
                    'clamp_fraction': factor.new_zeros(()),
                }
        delta_values = sampled_deltas

        def transform(source):
            return self.cdfkd_spectral(
                source, factors[0], factors[1], factors[2],
                image_sizes=sizes, boxes=boxes, deltas=sampled_deltas,
                return_deltas=True,
            )

        if config.get('advsp_random_only', False):
            adv_image, delta_values = transform(images.detach())
        else:
            # The AdvSP max-stage is independent per image: spectral factors are
            # per-sample and the detector loss is a sum over the batch. Evaluate
            # one sample at a time to keep the temporary render+detector graph
            # within 24 GiB, while preserving the BS=2 min-stage below.
            max_microbatch = max(
                1, int(os.environ.get('SNORM_ADVSP_MAX_MICROBATCH', '1'))
            )
            for _ in range(config['advsp_steps']):
                expanded_parts = [
                    [] if factor is not None else None for factor in factors
                ]
                delta_parts = []
                for mb_start in range(0, batch, max_microbatch):
                    mb_end = min(batch, mb_start + max_microbatch)
                    mb_factors = tuple(
                        None if factor is None else
                        factor[mb_start:mb_end].detach().requires_grad_(True)
                        for factor in factors
                    )
                    mb_sizes = sizes[mb_start:mb_end]
                    mb_boxes = boxes[mb_start:mb_end]
                    mb_deltas = sampled_deltas[mb_start:mb_end]
                    spectral, mb_delta_values = self.cdfkd_spectral(
                        images[mb_start:mb_end].detach(),
                        mb_factors[0], mb_factors[1], mb_factors[2],
                        image_sizes=mb_sizes, boxes=mb_boxes,
                        deltas=mb_deltas, return_deltas=True,
                    )
                    delta_parts.append(mb_delta_values.detach())
                    mb_targets = targets[mb_start:mb_end]
                    mb_metas = img_metas[mb_start:mb_end]
                    offload_max_graph = os.environ.get(
                        'SNORM_ADVSP_CPU_OFFLOAD', '1'
                    ) != '0'
                    with _advsp_saved_tensor_offload(offload_max_graph):
                        adversarial_rendered, _ = self.dist_prog(
                            spectral, mb_targets, stride=8,
                            force_eval_render=True,
                            d1_det_checkpoint=True,
                        )
                        adv_result = self._cdfkd_advsp_detect(
                            adversarial_rendered, mb_metas, mb_targets
                        )
                        active_factors = [
                            factor for factor in mb_factors if factor is not None
                        ]
                        if active_factors:
                            mb_gradients = torch.autograd.grad(
                                self._cdfkd_advsp_det_loss(adv_result),
                                active_factors, allow_unused=True,
                            )
                        else:
                            mb_gradients = ()
                    grad_iter = iter(mb_gradients)
                    for index, factor in enumerate(mb_factors):
                        if factor is None:
                            continue
                        gradient = next(grad_iter)
                        if gradient is None:
                            gradient = torch.zeros_like(factor)
                        expanded_parts[index].append(gradient.detach())

                delta_values = torch.cat(delta_parts, dim=0)
                expanded = tuple(
                    None if parts is None else torch.cat(parts, dim=0)
                    for parts in expanded_parts
                )
                updated = update_spectral_factors(
                    factors, expanded, config['advsp_radius'],
                    config['advsp_tau'],
                )
                for name, factor, gradient, updated_factor in zip(
                        factor_names, factors, expanded, updated):
                    if factor is None:
                        continue
                    record = factor_diagnostics[name]
                    record['grad'] = _tensor_abs_stats(gradient)
                    raw_update = (
                        factor.detach() + config['advsp_tau'] * gradient
                        if gradient is not None else factor.detach()
                    )
                    record['clamp_fraction'] = (
                        ((raw_update > config['advsp_radius']) |
                         (raw_update < -config['advsp_radius']))
                        .to(dtype=factor.dtype).mean().detach()
                    )
                    record['update'] = _tensor_abs_stats(
                        updated_factor - factor.detach()
                    )
                    record['after'] = _tensor_abs_stats(updated_factor)
                factors = tuple(
                    None if factor is None else value.detach().requires_grad_(True)
                    for factor, value in zip(factors, updated)
                )
            adv_image, delta_values = transform(images.detach())

        # Build persistent min-stage graphs only after max-stage autograd.grad
        # has released its temporary graph. Legacy torch checkpoint is safe here
        # because the outer training step uses loss.backward(), not autograd.grad.
        reference_rendered = None
        if e2_joint:
            # AHDR backward recomputation at full local BS=2 exceeds 24GB even
            # with activation offload because the window-attention forward
            # working set itself peaks too high. Render the trainable E2 branch
            # per sample, then restore the original BS before detection. This
            # preserves the detector's BS=2 sampling/loss semantics and the
            # single clean + mu * adversarial optimizer step.
            joint_microbatch = max(
                1, int(os.environ.get('SNORM_CDFKD_E2_MICROBATCH', '1'))
            )

            def _joint_render_microbatched(source):
                rendered_parts = []
                for start in range(0, source.size(0), joint_microbatch):
                    end = min(source.size(0), start + joint_microbatch)
                    rendered_part, _ = self.dist_prog(
                        source[start:end].detach(),
                        targets[start:end],
                        stride=8,
                        force_eval_render=True,
                        cdfkd_joint_checkpoint=True,
                    )
                    rendered_parts.append(rendered_part)
                return torch.cat(rendered_parts, dim=0)

            reference_rendered = None
            reference_object_feature = None
            if (config.get('e2_consistency', False) or
                    config.get('object_feature_consistency', False)):
                reference_rendered = self._cdfkd_official_e2_render(
                    images, targets, microbatch=joint_microbatch
                )
            if config.get('object_feature_consistency', False):
                with torch.no_grad():
                    reference_object_feature = self.back_norm_w_snorm(
                        reference_rendered.detach()
                    ).detach()
            clean_rendered = _joint_render_microbatched(images)
            clean = self._cdfkd_advsp_detect(
                clean_rendered, img_metas, targets
            )
            adv_rendered = _joint_render_microbatched(adv_image)
            adversarial = self._cdfkd_advsp_detect(
                adv_rendered, img_metas, targets
            )
        else:
            clean = self._cdfkd_advsp_detect(
                clean_rendered.detach(), img_metas, targets
            )
            with torch.no_grad():
                adv_rendered, _ = self.dist_prog(
                    adv_image.detach(), targets, stride=8, force_eval_render=True,
                )
            adversarial = self._cdfkd_advsp_detect(
                adv_rendered.detach(), img_metas, targets
            )
        mu = config['advsp_mu']
        detection_gate = clean[1].new_tensor(1.0)
        clean_gt_conf = clean[1].new_tensor(0.0)
        adv_gt_conf = clean[1].new_tensor(0.0)
        clean_positive_rois = 0
        adv_positive_rois = 0
        if config.get('detection_benefit_gate', False):
            (detection_gate, clean_gt_conf, adv_gt_conf,
             clean_positive_rois, adv_positive_rois, raw_detection_drop,
             excess_detection_drop, relative_detection_drop) = (
                self._cdfkd_detection_benefit_gate(clean, adversarial)
            )
        else:
            raw_detection_drop = clean[1].new_zeros(())
            excess_detection_drop = clean[1].new_zeros(())
            relative_detection_drop = clean[1].new_zeros(())
        effective_mu = mu * detection_gate
        advsp_diagnostics = {
            'factors': factor_diagnostics,
            'delta_mean': delta_values.detach().mean(),
            'delta_min': delta_values.detach().min(),
            'delta_max': delta_values.detach().max(),
            'image_diff_mean': (adv_rendered.detach() - clean_rendered.detach()).abs().mean(),
            'image_diff_max': (adv_rendered.detach() - clean_rendered.detach()).abs().max(),
            'detection_gate': detection_gate.detach(),
            'clean_gt_conf': clean_gt_conf.detach(),
            'adv_gt_conf': adv_gt_conf.detach(),
            'clean_positive_rois': clean_positive_rois,
            'adv_positive_rois': adv_positive_rois,
            'effective_mu': effective_mu.detach(),
            'raw_detection_drop': raw_detection_drop,
            'excess_detection_drop': excess_detection_drop,
            'relative_detection_drop': relative_detection_drop,
        }
        rpn_losses = {
            key: clean[2][key] + effective_mu * adversarial[2][key]
            for key in clean[2]
        }
        box_losses = {
            key: clean[3][key] + effective_mu * adversarial[3][key]
            for key in clean[3]
        }
        zero = clean[1].sum() * 0.0
        consistency_raw = zero
        if config.get('e2_consistency', False):
            if reference_rendered is None:
                raise RuntimeError('[E2 CONSISTENCY] reference render is missing')
            consistency_raw = self._cdfkd_render_consistency_loss(
                clean_rendered, reference_rendered
            )
        object_feature_raw = zero
        if config.get('object_feature_consistency', False):
            if reference_object_feature is None:
                raise RuntimeError('[OBJECT FEATURE] reference C4 is missing')
            object_feature_raw = self._cdfkd_object_feature_consistency_loss(
                adversarial[4], reference_object_feature, targets, img_metas
            )
        adapter_anchor_raw = zero
        if config.get('adapter_anchor', False):
            adapter_anchor_raw = self._cdfkd_adapter_anchor_loss(
                clean[1], clean[4]
            )
        anchor_raw = self._cdfkd_e2_anchor_loss()
        if anchor_raw is None:
            anchor_raw = zero
        anchor_weight = config.get('e2_anchor_weight', 0.0)
        anchor_loss = anchor_weight * anchor_raw
        return {
            'rpn_losses': rpn_losses,
            'box_losses': box_losses,
            'reference_feature': clean[1].detach(),
            'student_feature': clean[1],
            'student_image': clean[0],
            'student_base': clean_rendered.detach(),
            'e2_joint': e2_joint,
            'student_feature_base': clean[1],
            'loss_global': zero,
            'loss_instance': zero,
            'e2_anchor_raw': anchor_raw.detach(),
            'e2_anchor_weight': anchor_weight,
            'e2_consistency_raw': consistency_raw,
            'e2_consistency_weight': config.get('e2_consistency_weight', 0.0),
            'object_feature_raw': object_feature_raw,
            'object_feature_weight': config.get('object_feature_consistency_weight', 0.0),
            'adapter_anchor_raw': adapter_anchor_raw,
            'adapter_anchor_weight': config.get('adapter_anchor_weight', 0.0),
            'loss_hard_object': zero,
            'hard_object_stats': None,
            'diversification': {'operation': 'advsp', 'downscale_ratio': 1.0},
            'advsp_clean_loss': self._cdfkd_advsp_det_loss(clean).detach(),
            'advsp_adv_loss': self._cdfkd_advsp_det_loss(adversarial).detach(),
            'advsp_diagnostics': advsp_diagnostics,
        }

    def forward_cdfkd(self, images, img_metas, targets):
        """Frozen-E2/frozen-detector Stage-A path; only adapter is trainable."""
        if self.cdfkd_config is None:
            raise RuntimeError('CDFKD modules require SNORM_EXPERIMENT=CDFKD')
        if self.cdfkd_config.get('advsp', False):
            return self._forward_cdfkd_advsp(images, img_metas, targets)
        if self.cdfkd_config.get('source_diversification', True):
            if self.cdfkd_diversification is None:
                raise RuntimeError('CDFKD source diversification is not initialized')
            diversified, diversification_stats = self.cdfkd_diversification(images)
        else:
            diversified = images
            diversification_stats = {
                'operation': 'none',
                'downscale_ratio': 1.0,
                'strength': 'original_source_only',
            }
        with torch.no_grad():
            reference_image, _ = self.dist_prog(
                images.detach(), targets, stride=8, force_eval_render=True,
            )
            student_base, _ = self.dist_prog(
                diversified.detach(), targets, stride=8, force_eval_render=True,
            )
            reference_feature = self.back_norm_w_snorm(reference_image).detach()

        student_image = (self.cdfkd_adapter(student_base.detach())
                         if self.cdfkd_adapter is not None else student_base.detach())
        student_feature_base = self.back_norm_w_snorm(student_image)
        student_feature = (self.cdfkd_feature_adapter(student_feature_base)
                           if self.cdfkd_feature_adapter is not None
                           else student_feature_base)
        if not self._cdfkd_identity_checked:
            difference = (student_image.detach() - student_base.detach()).abs()
            mean_difference = float(difference.mean().item())
            max_difference = float(difference.max().item())
            print('[CDFKD IDENTITY CHECK] mean_abs_diff={:.10f} max_abs_diff={:.10f}'.format(
                mean_difference, max_difference
            ))
            if max_difference > 1e-7:
                raise RuntimeError('CDFKD adapter is not identity-initialized')
            if (self.cdfkd_feature_adapter is not None and
                    (student_feature.detach() - student_feature_base.detach()).abs().max().item() > 1e-7):
                raise RuntimeError('CDFKD feature adapter is not identity-initialized')
            self._cdfkd_identity_checked = True

        # Parameters are frozen, but this forward intentionally keeps autograd
        # so detector and FKD losses reach the spatial adapter input.
        proposals, rpn_losses, _, _ = self.rpn_norm(
            student_image, student_feature, img_metas, targets
        )
        _, box_losses, _, _, _, class_logits, labels, _, _ = self.box_head_norm(
            student_feature, proposals, img_metas, targets
        )
        if self.cdfkd_config['hard_object']:
            hard_object_loss, hard_object_stats = hard_positive_detection_loss(
                class_logits, labels,
                min_weight=self.cdfkd_config['hard_min_weight'],
                max_weight=self.cdfkd_config['hard_max_weight'],
            )
        else:
            hard_object_loss = student_feature.sum() * 0.0
            hard_object_stats = None
        loss_global = global_feature_distillation(
            reference_feature, student_feature
        )
        loss_instance = instance_feature_distillation(
            reference_feature, student_feature, self.box_head_norm.pooler,
            targets, img_metas, mode=self.cdfkd_config['instance_mode'],
        )
        return {
            'rpn_losses': rpn_losses,
            'box_losses': box_losses,
            'reference_feature': reference_feature,
            'student_feature': student_feature,
            'student_image': student_image,
            'student_base': student_base.detach(),
            'student_feature_base': student_feature_base,
            'loss_global': loss_global,
            'loss_instance': loss_instance,
            'loss_hard_object': hard_object_loss,
            'hard_object_stats': hard_object_stats,
            'diversification': diversification_stats,
        }
    

    def forward_resnet101(self, x):
        b,c, h, w = x.size()
        adaptation_feats = []
        adaptation_strides = []
        idx = 0
        x = self.backbone.stem(x)
        x = self.backbone.layer1(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
            

        idx += 1
        x = self.backbone.layer2(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
        

        idx += 1
        x = self.backbone.layer3(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
        
        self.ada_layers_stride = adaptation_strides

        return x, adaptation_feats
    
    def forward_resnet50(self, x):
        b,c, h, w = x.size()
        adaptation_feats = []
        adaptation_strides = []
        idx = 0
        x = self.backbone.stem(x)
        x = self.backbone.layer1(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
            

        idx += 1
        x = self.backbone.layer2(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
        

        idx += 1
        x = self.backbone.layer3(x)
        if self.ada_layers[idx]:
            adaptation_feats.append(x)
            adaptation_strides.append(w / x.size(-1))
        
        self.ada_layers_stride = adaptation_strides

        return x, adaptation_feats
    
    def forward(self, images, img_metas, targets=None, proposals_=None, \
               is_use_no_grad=False, output_tcs=None, domain='source', use_dbiase=False, \
               results_parameters=None, mode=0, features_ff=None, use_moe=False, use_moe_fusion=False, \
               test_exm=0, moe_mode=0, update_norm_p=False, is_update=False, moe_mark=0):
        outputs = dict()
        #function define        
        
        ##rpn and rcnn
        if mode== 0: #score training/evaluation
            # 对于默认模式，使用正常的前向传播流程
            features_prev = self.prev_norm(images)
            # 通过 dist_prog 处理特征，传递 is_night 参数
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode, moe_mark=moe_mark)
            features_ff = self.back_norm_w_snorm(features_norm)
            features_ff = features_ff.detach()
            proposals, rpn_losses, rpn_logits, rpn_boxes = self.rpn_eval(images, features_ff, img_metas, targets)
            
            ##
            dets, box_losses, _, _, _, _, _, obj_dets, _ = \
            self.box_head_eval(features_ff, proposals, img_metas, targets, results_parameters=results_parameters, test_exm=test_exm)
            dets_bb = None
            features = None
            outputs['proposals'] = proposals
            outputs['rpn_losses_eval'] = rpn_losses
            outputs['box_losses_eval'] = box_losses
            outputs['dets_eval'] = dets
            outputs['dets_w'] = dets

        elif mode== 1: #detection training/evaluation
            features_prev = self.prev_norm(images)

            if os.environ.get(
                    'SNORM_DETECTOR_ONLY_ABLATION', '0') == '1':
                if self.training:
                    raise RuntimeError(
                        'SNORM_DETECTOR_ONLY_ABLATION is test/eval-only'
                    )
                if os.environ.get(
                        '_SNORM_DETECTOR_ONLY_ABLATION_ALLOWED', '0'
                ) != '1':
                    raise RuntimeError(
                        'SNORM_DETECTOR_ONLY_ABLATION requires the explicit '
                        '--test-only authorization path'
                    )
                return self._forward_trained_norm_detector(
                    images, features_prev, img_metas, targets,
                    results_parameters=results_parameters,
                    test_exm=test_exm,
                )

            if os.environ.get(
                    'SNORM_ASAN_ONLY_ABLATION', '0') == '1':
                if self.training:
                    raise RuntimeError(
                        'SNORM_ASAN_ONLY_ABLATION is test/eval-only'
                    )
                if os.environ.get(
                        '_SNORM_ASAN_ONLY_ABLATION_ALLOWED', '0'
                ) != '1':
                    raise RuntimeError(
                        'SNORM_ASAN_ONLY_ABLATION requires the explicit '
                        '--test-only authorization path'
                    )
                if (self.proj_norm._input_normalizer != 'asan'
                        or self.proj_norm.asan is None):
                    raise RuntimeError(
                        'ASAN-only ablation requires the initialized '
                        'formal ASAN input normalizer'
                    )
                # This is exactly the formal pre-multi-scale feats_0:
                # [-1,1] -> norm_back -> ASAN -> norm_forward -> [-1,1].
                asan_output = self.proj_norm._apply_input_normalizer(
                    features_prev, legacy_ema=0.0
                )
                return self._forward_trained_norm_detector(
                    images, asan_output, img_metas, targets,
                    results_parameters=results_parameters,
                    test_exm=test_exm,
                )

            if os.environ.get('SNORM_RAW_FRCNN_EVAL', '0') == '1':
                if self.training:
                    raise RuntimeError(
                        'SNORM_RAW_FRCNN_EVAL is test/eval-only'
                    )
                if os.environ.get(
                        '_SNORM_RAW_FRCNN_EVAL_ALLOWED', '0') != '1':
                    raise RuntimeError(
                        'SNORM_RAW_FRCNN_EVAL requires the explicit '
                        '--test-only authorization path'
                    )
                required_modules = (
                    'backbone_0', 'backbone_1', 'backbone_2', 'backbone_3',
                    'rpn_eval', 'box_head_eval',
                )
                missing_modules = [
                    name for name in required_modules
                    if not hasattr(self, name)
                ]
                if missing_modules:
                    raise RuntimeError(
                        'Raw Faster R-CNN modules are unavailable: %s'
                        % missing_modules
                    )

                features_raw = self.back_norm_wo_snorm(features_prev)
                proposals_raw, rpn_losses_raw, _, _ = self.rpn_eval(
                    images, features_raw, img_metas, targets
                )
                dets_raw, box_losses_raw, _, _, _, _, _, obj_dets, _ = (
                    self.box_head_eval(
                        features_raw,
                        proposals_raw,
                        img_metas,
                        targets,
                        results_parameters=results_parameters,
                        test_exm=test_exm,
                    )
                )
                outputs['dets_wo'] = dets_raw
                outputs['dets_w'] = dets_raw
                outputs['features_wo'] = features_raw
                outputs['features_w'] = features_raw
                outputs['rpn_losses_wo'] = rpn_losses_raw
                outputs['box_losses_wo'] = box_losses_raw
                outputs['rpn_losses_w'] = rpn_losses_raw
                outputs['box_losses_w'] = box_losses_raw
                outputs['features_prev'] = features_prev
                outputs['feat_dict'] = None
                return outputs

            #without norm
            '''
            features_wo = self.back_norm_wo_snorm(features_prev)
            proposals_wo, rpn_losses_wo, _, _ = self.rpn(images, features_wo, img_metas, targets)
            dets, box_losses_wo, _, _, _, _, _, obj_dets, _ = self.box_head(features_wo, proposals_wo, img_metas, targets)
            '''

            dets = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #with norm
            #if update_norm_p:
            #    self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
                
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode, moe_mark=moe_mark)
            if os.environ.get(
                    'SNORM_ASAN_ALPHA_ORACLE_AUDIT', '0') == '1':
                if (self.training or os.environ.get(
                        '_SNORM_ASAN_ALPHA_ORACLE_AUDIT_ALLOWED', '0'
                ) != '1'):
                    raise RuntimeError(
                        'ASAN alpha oracle audit is source-only test/eval'
                    )
                anchor = feat_dict.pop('asan_alpha_anchor', None)
                step6 = feat_dict.pop('asan_alpha_step6', None)
                alpha_d1 = feat_dict.pop('asan_alpha_d1', None)
                if anchor is None or step6 is None or alpha_d1 is None:
                    raise RuntimeError(
                        'ASAN alpha oracle tensors are incomplete'
                    )
                alpha_grid = (
                    ('000', 0.00), ('025', 0.25), ('050', 0.50),
                    ('075', 0.75), ('100', 1.00),
                )
                alpha_detections = {}
                endpoint_errors = {}
                final_outputs = None
                with torch.no_grad():
                    residual = step6 - anchor
                    for alpha_tag, alpha in alpha_grid:
                        if alpha == 0.0:
                            candidate = anchor
                        elif alpha == 1.0:
                            candidate = step6
                        else:
                            candidate = anchor + alpha * residual
                        if alpha == 0.0:
                            endpoint_errors['alpha0'] = float(
                                (candidate - anchor).abs().max().item()
                            )
                        elif alpha == 1.0:
                            endpoint_errors['alpha1'] = float(
                                (candidate - step6).abs().max().item()
                            )
                        candidate_outputs = (
                            self._forward_trained_norm_detector(
                                images, candidate, img_metas, targets,
                                results_parameters=results_parameters,
                                test_exm=test_exm,
                            )
                        )
                        alpha_detections[alpha_tag] = [
                            {
                                key: (
                                    value.detach().cpu()
                                    if isinstance(value, torch.Tensor)
                                    else value
                                )
                                for key, value in detection.items()
                            }
                            for detection
                            in candidate_outputs['dets_w']
                        ]
                        if alpha == 1.0:
                            final_outputs = candidate_outputs
                        else:
                            del candidate_outputs
                    del residual
                if (endpoint_errors.get('alpha0', 1.0) > 1e-12
                        or endpoint_errors.get('alpha1', 1.0) > 1e-12):
                    raise RuntimeError(
                        'ASAN alpha oracle endpoint equivalence failed: %s'
                        % endpoint_errors
                    )
                self._asan_alpha_oracle_audit_batch = {
                    'detections': alpha_detections,
                    'd1': list(alpha_d1),
                    'endpoint_errors': endpoint_errors,
                }
                return final_outputs
            if os.environ.get(
                    'SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC', '0') == '1':
                if (self.training or os.environ.get(
                        '_SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC_ALLOWED', '0'
                ) != '1'):
                    raise RuntimeError(
                        'U2-D1 representation diagnostic is source-only '
                        'test/eval'
                    )
                rep_outputs = feat_dict.pop(
                    'u2_d1_rep_outputs', None
                )
                if (rep_outputs is None
                        or sorted(rep_outputs.keys()) != list(range(0, 7))):
                    raise RuntimeError(
                        'U2-D1 representation candidates P0-P6 are '
                        'incomplete'
                    )
                if targets is None or len(targets) != 1:
                    raise RuntimeError(
                        'U2-D1 diagnostic requires batch size 1 with GT'
                    )
                img_width = float(img_metas[0]['img_shape'][0])
                img_height = float(img_metas[0]['img_shape'][1])
                gt_boxes = targets[0]['boxes'].detach().cpu().tolist()
                proposal_sets = {}
                feature_records = {}
                reference_features = None
                dets_w = None
                rpn_losses_w = None
                box_losses_w = None
                features_w = None

                def _u2_region_records(rep_index, layers):
                    records = []
                    for layer_index, current_feature in enumerate(layers, 1):
                        reference_feature = reference_features[layer_index - 1]
                        feature_h = int(current_feature.shape[-2])
                        feature_w = int(current_feature.shape[-1])
                        for gt_index, box in enumerate(gt_boxes):
                            x1 = max(0, min(
                                feature_w - 1,
                                int(math.floor(
                                    float(box[0]) * feature_w / img_width
                                )),
                            ))
                            y1 = max(0, min(
                                feature_h - 1,
                                int(math.floor(
                                    float(box[1]) * feature_h / img_height
                                )),
                            ))
                            x2 = max(
                                x1 + 1,
                                min(
                                    feature_w,
                                    int(math.ceil(
                                        float(box[2]) * feature_w / img_width
                                    )),
                                ),
                            )
                            y2 = max(
                                y1 + 1,
                                min(
                                    feature_h,
                                    int(math.ceil(
                                        float(box[3]) * feature_h / img_height
                                    )),
                                ),
                            )
                            current_region = current_feature[
                                0, :, y1:y2, x1:x2
                            ].reshape(1, -1)
                            reference_region = reference_feature[
                                0, :, y1:y2, x1:x2
                            ].reshape(1, -1)
                            if rep_index == 0:
                                cosine = 1.0
                                normalized_l1 = 0.0
                                norm_ratio = 1.0
                            else:
                                cosine = float(F.cosine_similarity(
                                    current_region, reference_region,
                                    dim=1, eps=1e-8,
                                ).item())
                                normalized_l1 = float(
                                    (current_region - reference_region)
                                    .abs().mean().item()
                                    / (
                                        reference_region.abs().mean().item()
                                        + 1e-8
                                    )
                                )
                                norm_ratio = float(
                                    current_region.norm().item()
                                    / (
                                        reference_region.norm().item()
                                        + 1e-8
                                    )
                                )
                            records.append({
                                'gt_index': int(gt_index),
                                'layer': int(layer_index),
                                'cosine': cosine,
                                'normalized_l1': normalized_l1,
                                'norm_ratio': norm_ratio,
                                'cells': int(
                                    (x2 - x1) * (y2 - y1)
                                ),
                            })
                    return records

                with torch.no_grad():
                    for rep_index in range(0, 7):
                        candidate = rep_outputs.pop(rep_index)
                        stem = self.backbone_0(candidate)
                        layer1 = self.backbone_1(stem)
                        layer2 = self.backbone_2(layer1)
                        layer3 = self.backbone_3(layer2)
                        layers = (layer1, layer2, layer3)
                        if rep_index == 0:
                            reference_features = tuple(
                                feature.detach() for feature in layers
                            )
                        feature_records[rep_index] = (
                            _u2_region_records(rep_index, layers)
                        )
                        proposals, candidate_rpn_losses, _, _ = (
                            self.rpn_norm(
                                images, layer3, img_metas, targets
                            )
                        )
                        proposal_sets[rep_index] = [
                            proposal.detach().cpu()
                            for proposal in proposals
                        ]
                        if rep_index == 6:
                            candidate_dets, candidate_box_losses, _, _, _, _, _, _, _ = (
                                self.box_head_norm(
                                    layer3, proposals, img_metas, targets,
                                    results_parameters=results_parameters,
                                    test_exm=test_exm,
                                )
                            )
                            dets_w = candidate_dets
                            rpn_losses_w = candidate_rpn_losses
                            box_losses_w = candidate_box_losses
                            features_w = layer3
                        else:
                            del stem, layer1, layer2, layer3, layers
                            del proposals
                    del reference_features
                self._u2_d1_source_representation_batch = {
                    'proposals': proposal_sets,
                    'feature_records': feature_records,
                    'objectness': {
                        'status': (
                            'NOT_AVAILABLE_WITHOUT_INTRUSIVE_CHANGE'
                        ),
                        'reason': (
                            'post-NMS proposals are not returned with '
                            'their source dense-anchor logits'
                        ),
                    },
                }
                outputs['dets_wo'] = None
                outputs['dets_w'] = dets_w
                outputs['features_wo'] = None
                outputs['features_w'] = features_w
                outputs['features_norm'] = features_norm
                outputs['rpn_losses_wo'] = None
                outputs['box_losses_wo'] = None
                outputs['rpn_losses_w'] = rpn_losses_w
                outputs['box_losses_w'] = box_losses_w
                outputs['features_prev'] = features_prev
                outputs['feat_dict'] = feat_dict
                return outputs

            if os.environ.get('SNORM_ASAN_SOURCE_STEP_AUDIT', '0') == '1':
                if (self.training or os.environ.get(
                        '_SNORM_ASAN_SOURCE_STEP_AUDIT_ALLOWED', '0') != '1'):
                    raise RuntimeError(
                        'ASAN source step audit is source-only test/eval'
                    )
                step_outputs = feat_dict.pop(
                    'asan_source_step_outputs', None
                )
                step_d1 = feat_dict.pop('asan_source_step_d1', None)
                if (step_outputs is None or step_d1 is None
                        or sorted(step_outputs.keys()) != list(range(1, 7))):
                    raise RuntimeError(
                        'ASAN source step audit candidates are incomplete'
                    )
                step_detections = {}
                dets_w = None
                rpn_losses_w = None
                box_losses_w = None
                features_w = None
                with torch.no_grad():
                    for candidate_step in range(1, 7):
                        candidate = step_outputs.pop(candidate_step)
                        candidate_feature = self.back_norm_w_snorm(candidate)
                        candidate_proposals, candidate_rpn_losses, _, _ = (
                            self.rpn_norm(
                                images, candidate_feature, img_metas, targets
                            )
                        )
                        candidate_dets, candidate_box_losses, _, _, _, _, _, _, _ = (
                            self.box_head_norm(
                                candidate_feature, candidate_proposals,
                                img_metas, targets
                            )
                        )
                        step_detections[candidate_step] = [
                            {
                                key: (
                                    value.detach().cpu()
                                    if isinstance(value, torch.Tensor)
                                    else value
                                )
                                for key, value in detection.items()
                            }
                            for detection in candidate_dets
                        ]
                        if candidate_step == 6:
                            dets_w = candidate_dets
                            rpn_losses_w = candidate_rpn_losses
                            box_losses_w = candidate_box_losses
                            features_w = candidate_feature
                        else:
                            del candidate_feature, candidate_proposals
                            del candidate_dets
                self._asan_source_step_audit_batch = {
                    'detections': step_detections,
                    'd1': list(step_d1),
                }
                outputs['dets_wo'] = None
                outputs['dets_w'] = dets_w
                outputs['features_wo'] = None
                outputs['features_w'] = features_w
                outputs['features_norm'] = features_norm
                outputs['rpn_losses_wo'] = None
                outputs['box_losses_wo'] = None
                outputs['rpn_losses_w'] = rpn_losses_w
                outputs['box_losses_w'] = box_losses_w
                outputs['features_prev'] = features_prev
                outputs['feat_dict'] = feat_dict
                return outputs
            if (os.environ.get('SNORM_EXPERIMENT', 'E0') == 'CDFKD'
                    and self.cdfkd_config is not None):
                if self.cdfkd_adapter is not None:
                    features_norm = self.cdfkd_adapter(features_norm)
            # 保存渲染结果用于评估可视化
            self._last_render_features = features_norm.detach()
            #features_norm = features_prev
            #feat_dict = None
            features_w = self.back_norm_w_snorm(features_norm)
            if self.cdfkd_feature_adapter is not None:
                features_w = self.cdfkd_feature_adapter(features_w)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets)
            if os.environ.get(
                    'SNORM_A5_STAGE_RECALL_DIAGNOSTIC', '0') == '1':
                if (self.training or os.environ.get(
                        '_SNORM_A5_STAGE_RECALL_DIAGNOSTIC_ALLOWED',
                        '0') != '1'):
                    raise RuntimeError(
                        'A5 stage recall diagnostic requires authorized '
                        'test-only evaluation'
                    )
                # rpn_norm returns the post-NMS/top-k list.  The exact same
                # list is passed to box_head_norm above; there is no separate
                # ROI proposal filtering stage in this detector.
                self._a5_stage_recall_batch = {
                    'rpn_post_nms_proposals': [
                        proposal.detach().cpu()
                        for proposal in proposals_w
                    ],
                    'roi_input_is_rpn_post_nms': True,
                }
            dets_bb = None
            _utility_audit = (
                os.environ.get('SNORM_STEP6_UTILITY_AUDIT', '0') == '1'
            )
            _oracle_audit = (
                os.environ.get('SNORM_STEP6_ORACLE_AUDIT', '0') == '1'
            )
            _signal_audit = (
                os.environ.get('SNORM_STEP6_SIGNAL_AUDIT', '0') == '1'
            )
            if _utility_audit or _oracle_audit or _signal_audit:
                _audit_image_ids, _audit_evaluation_indices = (
                    self._next_step6_audit_identity(img_metas)
                )
            if _signal_audit:
                _signal_stats = feat_dict.pop('step6_signal_stats', None)
                if _signal_stats is None:
                    raise RuntimeError(
                        'Step6 signal audit statistics were not produced'
                    )
                self._write_step6_signal_rows(
                    _signal_stats,
                    _audit_image_ids,
                    _audit_evaluation_indices,
                )
            if _utility_audit or _oracle_audit:
                # One shared side pass; dets_w remains the sole evaluator input.
                self._run_step6_utility_audit(
                    images, img_metas, targets, feat_dict,
                    _audit_image_ids, _audit_evaluation_indices,
                    utility_enabled=_utility_audit,
                    oracle_enabled=_oracle_audit,
                )

            '''
            if update_norm_p:
                loss_weights_0 = sum(list(rpn_losses_w.values()))
                loss_weights_1 = sum(list(box_losses_w.values()))
                loss_weights = loss_weights_0 + loss_weights_1
                self.proj_norm.update_norm_parameters(features_prev, is_update=is_update, loss_weights=loss_weights)
            '''

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_wo'] = rpn_losses_wo
            outputs['box_losses_wo'] = box_losses_wo
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev
        
            
        
        elif mode== 2: #fusion training
            #with norm
            features_norm, feat_dict = self.dist_prog(features_ff.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode)

            '''
            features_w = self.back_norm_w_snorm(features_norm)

            mproposals, rpn_losses_m, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            _, box_losses_m, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, mproposals, img_metas, targets)
            outputs['rpn_losses_m'] = rpn_losses_m
            outputs['box_losses_m'] = box_losses_m
            dets_bb = None
            outputs['features_norm'] = features_norm
            outputs['features_w'] = features_w
            '''
            
            
            rpn_losses_m = 0.0
            box_losses_m = 0.0
            
            for idx_ii in range(len(feat_dict['feature_dict_per'])):
                win_sz = feat_dict['win_sz_set'][idx_ii]
                features_norm_l = feat_dict['feature_dict_per'][idx_ii]

                nimages, ntargets, nimg_metas, nfeatures_norm_l = select_rect_labels_v7(images, targets, img_metas, \
                features_norm_l, win_sz_set=win_sz)

                if len(ntargets) == 0:
                    continue
                
                features_w_l = self.back_norm_w_snorm(nfeatures_norm_l)
                mproposals_l, rpn_losses_ml, _, _ = self.rpn_norm(nimages, features_w_l, nimg_metas, ntargets)
                _, box_losses_ml, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w_l, mproposals_l, \
                                                                nimg_metas, ntargets)
                rpn_losses_m += sum(rpn_losses_ml.values())
                box_losses_m += sum(box_losses_ml.values())
                #print(rpn_losses_ml)
            
            '''
            for idx_ii in range(len(feat_dict['feature_dict_fused'])):
                features_norm_l = feat_dict['feature_dict_fused'][idx_ii]
                features_w_l = self.back_norm_w_snorm(features_norm_l)
                mproposals_l, rpn_losses_ml, _, _ = self.rpn_norm(images, features_w_l, img_metas, targets)
                _, box_losses_ml, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w_l, mproposals_l, img_metas, targets)
                rpn_losses_m += sum(rpn_losses_ml.values())
                box_losses_m += sum(box_losses_ml.values())
            '''
            
                
            
            outputs['rpn_losses_m'] = rpn_losses_m
            outputs['box_losses_m'] = box_losses_m
            outputs['features_norm'] = features_norm
            outputs['dets_w'] = dets_w
        
        elif mode== 3: #eval_Net training
            with torch.no_grad():
                features_prev = self.prev_norm(images)
                #with norm
                if update_norm_p:
                    self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
                
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode)

            with torch.no_grad():
                #features_w = self.back_norm_w_snorm(features_norm)
                
                dets_w_set = []
                len_num = len(feat_dict['feature_dict'])
                results_parameters = {'score_thresh':0.3, 'nms_thresh':0.6}
                for idx_num in range(len_num):
                    features_w = self.back_norm_w_snorm(feat_dict['feature_dict'][idx_num])
                    proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
                    dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets, results_parameters=results_parameters)
                    dets_w_set.append(dets_w)
            
            outputs['dets_w'] = dets_w_set
        
        ####detection training####
        elif mode== 4: 
            features_prev = self.prev_norm(images)

            dets = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #with norm
            if update_norm_p:
                self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
            
            #print('----1')
            #features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            #use_dbiase=use_dbiase, moe_mode=moe_mode)
            features_norm, feat_dict = features_prev, None
            #features_norm = features_prev
            #feat_dict = None
            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets)
            dets_bb = None

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_wo'] = rpn_losses_wo
            outputs['box_losses_wo'] = box_losses_wo
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev
        
        elif mode== 5: #detection training
            features_prev = self.prev_norm(images)

            dets = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #with norm
            if update_norm_p:
                self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
            
            features_norm, feat_dict = self.dist_prog(
                features_prev.detach(), targets, stride=8, domain=domain,
                use_dbiase=use_dbiase, moe_mode=moe_mode,
                # D4 also needs the deterministic/eval-style legacy E2
                # render path for frozen-detector task guidance.  Unlike
                # D1/D2/D3, D4 does not backpropagate through render_net,
                # so reentrant AHDR checkpointing remains disabled for D4.
                force_eval_render=(os.environ.get('SNORM_EXPERIMENT', 'E0') in ('D1', 'D2', 'D3', 'D4')),
                d1_det_checkpoint=(os.environ.get('SNORM_EXPERIMENT', 'E0') in ('D1', 'D2', 'D3')),
            )
            #features_norm, feat_dict = features_prev, None
            #features_norm = features_prev
            #feat_dict = None
            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets)
            dets_bb = None

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_wo'] = rpn_losses_wo
            outputs['box_losses_wo'] = box_losses_wo
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev
        
        #####e-net####
        elif mode== 6: 
            features_prev = self.prev_norm(images)

            dets = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #with norm
            if update_norm_p:
                self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
            
            #print('----1')
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode)
            #features_norm, feat_dict = features_prev, None
            #features_norm = features_prev
            #feat_dict = None
            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets)
            dets_bb = None

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_wo'] = rpn_losses_wo
            outputs['box_losses_wo'] = box_losses_wo
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev

        elif mode== 7: 
            features_prev = self.prev_norm(images)
            dets = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #print('----1')
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode)
            #features_norm, feat_dict = features_prev, None
            #features_norm = features_prev
            #feat_dict = None
            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(images, features_w, img_metas, targets)
            dets_w, box_losses_w, _, _, _, _, _, obj_dets, _ = self.box_head_norm(features_w, proposals_w, img_metas, targets)
            dets_bb = None

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_wo'] = rpn_losses_wo
            outputs['box_losses_wo'] = box_losses_wo
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev

        elif mode== 8: 
            features_prev = self.prev_norm(images)

            dets = None
            dets_w = None
            features_wo = None
            rpn_losses_wo = None
            box_losses_wo = None

            #with norm
            if update_norm_p:
                self.proj_norm.update_norm_parameters(features_prev, is_update=is_update)
            
            #print('----1')
            features_norm, feat_dict = self.dist_prog(features_prev.detach(), targets, stride=8, domain=domain, \
            use_dbiase=use_dbiase, moe_mode=moe_mode, moe_mark=moe_mark)

            outputs['dets_wo'] = dets
            outputs['dets_w'] = dets_w
            outputs['features_wo'] = features_wo
            outputs['features_norm'] = features_norm
            if feat_dict is not None:
                if 'attn' in feat_dict.keys():
                    outputs['attn'] = feat_dict['attn']
                if 'attn_masks' in feat_dict.keys():
                    outputs['attn_masks'] = feat_dict['attn_masks']

        elif mode == 9:  # C3 detection-benefit-aware training
            if not self.detection_benefit_enabled:
                raise RuntimeError('ModuleSet mode=9 requires C3 predictor')
            features_prev = self.prev_norm(images)
            features_norm, feat_dict = self.dist_prog(
                features_prev.detach(), targets, stride=8, domain=domain,
                use_dbiase=use_dbiase, moe_mode=moe_mode,
                moe_mark=moe_mark,
            )
            base = feat_dict['c3']['base']
            ahdr = feat_dict['c3']['ahdr']
            base_losses, ahdr_losses = self._paired_detection_losses(
                images, base, ahdr, img_metas, targets
            )

            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(
                images, features_w, img_metas, targets
            )
            dets_w, box_losses_w, _, _, _, _, _, _, _ = self.box_head_norm(
                features_w, proposals_w, img_metas, targets
            )
            outputs['dets_w'] = dets_w
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev
            outputs['c3'] = feat_dict['c3']
            outputs['c3']['base_detection_loss'] = base_losses
            outputs['c3']['ahdr_detection_loss'] = ahdr_losses
            outputs['c3']['benefit'] = (base_losses - ahdr_losses).detach()

        elif mode == 10:  # C3-V2 semantic benefit training
            if not self.detection_semantic_benefit_enabled:
                raise RuntimeError('ModuleSet mode=10 requires C3-V2 predictor')
            features_prev = self.prev_norm(images)
            features_norm, feat_dict = self.dist_prog(
                features_prev.detach(), targets, stride=8, domain=domain,
                use_dbiase=use_dbiase, moe_mode=moe_mode,
                moe_mark=moe_mark,
            )
            c3v2 = feat_dict['c3v2']
            base_losses, ahdr_losses = (
                self._paired_detection_losses_from_features(
                    images,
                    c3v2['base_semantic_feature'],
                    c3v2['ahdr_semantic_feature'],
                    img_metas,
                    targets,
                )
            )

            features_w = self.back_norm_w_snorm(features_norm)
            proposals_w, rpn_losses_w, _, _ = self.rpn_norm(
                images, features_w, img_metas, targets
            )
            dets_w, box_losses_w, _, _, _, _, _, _, _ = self.box_head_norm(
                features_w, proposals_w, img_metas, targets
            )
            outputs['dets_w'] = dets_w
            outputs['features_w'] = features_w
            outputs['features_norm'] = features_norm
            outputs['rpn_losses_w'] = rpn_losses_w
            outputs['box_losses_w'] = box_losses_w
            outputs['features_prev'] = features_prev
            outputs['c3v2'] = c3v2
            outputs['c3v2']['base_detection_loss'] = base_losses
            outputs['c3v2']['ahdr_detection_loss'] = ahdr_losses
            outputs['c3v2']['benefit'] = (
                base_losses - ahdr_losses
            ).detach()

        outputs['feat_dict'] = feat_dict
            
        return outputs
    
    def dist_prog(self, x, targets, stride=8, use_dbiase=False, domain='source', use_moe=False, use_moe_fusion=False, moe_mode=0, moe_mark=0, force_eval_render=False, d1_det_checkpoint=False, cdfkd_joint_checkpoint=False, pre_normalized_input=False, a3_grad_checkpoint=False, a4_legacy_teacher=False):
        if self.cfg.MODEL.MODE.PJOTYPE == 'BN':
            _empty = {
                'feature_dict': [],
                'feature_dict_per': [],
                'feature_dict_fused': [],
                'weight_dict': [],
                'win_sz_set': [],
                'attn': [],
                'attn_masks': None,
            }
            return x, _empty
        elif self.cfg.MODEL.MODE.PJOTYPE == 'NBIAS':
            nx, feat_dict = self.proj_norm(
                x,
                use_moe=use_moe,
                use_moe_fusion=use_moe_fusion,
                moe_mode=moe_mode,
                moe_mark=moe_mark,
                targets=targets,
                force_eval_render=(
                    force_eval_render or (
                        (self.selective_ahdr_enabled
                         or self.structure_guided_ahdr_enabled
                         or self.detection_benefit_enabled
                         or self.detection_semantic_benefit_enabled)
                        and self.training
                    )
                ),
                d1_det_checkpoint=d1_det_checkpoint,
                cdfkd_joint_checkpoint=cdfkd_joint_checkpoint,
                pre_normalized_input=pre_normalized_input,
                a3_grad_checkpoint=a3_grad_checkpoint,
                a4_legacy_teacher=a4_legacy_teacher,
            )
            if self.detection_benefit_enabled:
                required = ('selective_base', 'selective_legacy')
                missing = [key for key in required if key not in feat_dict]
                if missing:
                    raise RuntimeError(
                        'C3 AHDR endpoints missing: %s' % (missing,)
                    )
                base = feat_dict['selective_base']
                ahdr = feat_dict['selective_legacy']
                alpha, logits, descriptor = self.detection_benefit_predictor(
                    base, ahdr
                )
                # Final detection does not train the selector.  Only the
                # detached, paired detection-benefit target trains it.
                nx = base + alpha.detach() * (ahdr - base)
                feat_dict['c3'] = {
                    'base': base,
                    'ahdr': ahdr,
                    'selected': nx,
                    'alpha': alpha,
                    'logits': logits,
                    'descriptor': descriptor,
                }
            if self.detection_semantic_benefit_enabled:
                required = ('selective_base', 'selective_legacy')
                missing = [key for key in required if key not in feat_dict]
                if missing:
                    raise RuntimeError(
                        'C3-V2 AHDR endpoints missing: %s' % (missing,)
                    )
                base = feat_dict['selective_base']
                ahdr = feat_dict['selective_legacy']
                # Reused by the benefit RPN/ROI branches below.  No additional
                # base/AHDR backbone pass is performed in mode=10.
                with torch.no_grad():
                    base_semantic = self.back_norm_w_snorm(base.detach())
                    ahdr_semantic = self.back_norm_w_snorm(ahdr.detach())
                alpha, logits, descriptor = (
                    self.detection_semantic_benefit_predictor(
                        base_semantic, ahdr_semantic
                    )
                )
                nx = base + alpha.detach() * (ahdr - base)
                c3v2_payload = {
                    'base': base,
                    'ahdr': ahdr,
                    'selected': nx,
                    'alpha': alpha,
                    'logits': logits,
                    'descriptor': descriptor,
                }
                if self.training:
                    c3v2_payload['base_semantic_feature'] = (
                        base_semantic.detach()
                    )
                    c3v2_payload['ahdr_semantic_feature'] = (
                        ahdr_semantic.detach()
                    )
                feat_dict['c3v2'] = c3v2_payload
            if self.selective_ahdr_enabled:
                required = ("selective_base", "selective_restored", "selective_legacy")
                missing = [key for key in required if key not in feat_dict]
                if missing:
                    raise RuntimeError(
                        "B1 Selective-AHDR endpoints missing: %s" % missing
                    )
                nx, selective = self.selective_ahdr_gate(
                    feat_dict["selective_base"],
                    feat_dict["selective_restored"],
                )
                feat_dict["selective"] = selective
                feat_dict["initialization_diff"] = (
                    nx - feat_dict["selective_legacy"]
                )
            if  use_dbiase:
                domain_num = 0 if domain == 'source' else 1
                nx = self.proj_dbias.read_memory(nx, targets, stride=stride, domain=1)
                self.pjo_ops.update_memory(x, targets, stride=stride, domain=1)
            return nx, feat_dict

    @staticmethod
    def _capture_rng_state(images):
        state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': None,
        }
        if images.is_cuda:
            state['cuda'] = torch.cuda.get_rng_state(images.device)
        return state

    @staticmethod
    def _restore_rng_state(state, images):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if images.is_cuda and state['cuda'] is not None:
            torch.cuda.set_rng_state(state['cuda'], images.device)

    def _single_detection_loss(self, images, representation,
                               img_metas, targets):
        features = self.back_norm_w_snorm(representation)
        proposals, rpn_losses, _, _ = self.rpn_norm(
            images, features, img_metas, targets
        )
        _, box_losses, _, _, _, _, _, _, _ = self.box_head_norm(
            features, proposals, img_metas, targets
        )
        return sum(rpn_losses.values()) + sum(box_losses.values())

    def _paired_detection_losses(self, images, base, ahdr,
                                 img_metas, targets):
        """Per-sample base/AHDR loss with identical proposal sampling RNG."""
        base_values = []
        ahdr_values = []
        with torch.no_grad():
            for index in range(images.size(0)):
                sample_images = images[index:index + 1]
                sample_meta = img_metas[index:index + 1]
                sample_targets = targets[index:index + 1]
                rng_state = self._capture_rng_state(sample_images)
                base_loss = self._single_detection_loss(
                    sample_images, base[index:index + 1].detach(),
                    sample_meta, sample_targets,
                )
                self._restore_rng_state(rng_state, sample_images)
                ahdr_loss = self._single_detection_loss(
                    sample_images, ahdr[index:index + 1].detach(),
                    sample_meta, sample_targets,
                )
                base_values.append(base_loss.detach())
                ahdr_values.append(ahdr_loss.detach())
        return torch.stack(base_values), torch.stack(ahdr_values)

    def _single_detection_loss_from_feature(self, images, feature,
                                            img_metas, targets):
        proposals, rpn_losses, _, _ = self.rpn_norm(
            images, feature, img_metas, targets
        )
        _, box_losses, _, _, _, _, _, _, _ = self.box_head_norm(
            feature, proposals, img_metas, targets
        )
        missing_rpn = {
            'rpn_cls_loss', 'rpn_reg_loss'
        } - set(rpn_losses.keys())
        missing_roi = {
            'rcnn_cls_loss', 'rcnn_reg_loss'
        } - set(box_losses.keys())
        if missing_rpn or missing_roi:
            raise RuntimeError(
                'C3-V2 detection benefit losses missing: rpn=%s roi=%s'
                % (sorted(missing_rpn), sorted(missing_roi))
            )
        return sum(rpn_losses.values()) + sum(box_losses.values())

    def _paired_detection_losses_from_features(
            self, images, base_feature, ahdr_feature, img_metas, targets):
        """C3-V2 loss labels reusing already-computed semantic features."""
        base_values = []
        ahdr_values = []
        with torch.no_grad():
            for index in range(images.size(0)):
                sample_images = images[index:index + 1]
                sample_meta = img_metas[index:index + 1]
                sample_targets = targets[index:index + 1]
                rng_state = self._capture_rng_state(sample_images)
                base_loss = self._single_detection_loss_from_feature(
                    sample_images, base_feature[index:index + 1],
                    sample_meta, sample_targets,
                )
                self._restore_rng_state(rng_state, sample_images)
                ahdr_loss = self._single_detection_loss_from_feature(
                    sample_images, ahdr_feature[index:index + 1],
                    sample_meta, sample_targets,
                )
                base_values.append(base_loss.detach())
                ahdr_values.append(ahdr_loss.detach())
        return torch.stack(base_values), torch.stack(ahdr_values)
    
    def compute_targets_for_locations(self, locations, targets, feats):
        bn, lc, lh, lw = feats.size()
        labels = []
        reg_targets = []
        xs, ys = locations[:, 0], locations[:, 1]
        #print(locations.size(), len(targets))
        for im_i in range(len(targets)):
            targets_per_im = targets[im_i]
            bboxes = targets_per_im['boxes']
            labels_per_im = targets_per_im['labels']
            
            if bboxes.size(0) == 0:
                labels_per_im = torch.zeros_like(locations[:,0])
                
                reg_targets_per_im = torch.zeros_like(torch.cat([locations, locations], dim=1))
                
            else:
                l = xs[:, None] - bboxes[:, 0][None]
                t = ys[:, None] - bboxes[:, 1][None]
                r = bboxes[:, 2][None] - xs[:, None]
                b = bboxes[:, 3][None] - ys[:, None]
                reg_targets_per_im = torch.stack([l, t, r, b], dim=2)

                is_in_boxes = reg_targets_per_im.min(dim=2)[0] > 0

                max_reg_targets_per_im = reg_targets_per_im.max(dim=2)[0]

                locations_to_gt_area = torch.ones_like(max_reg_targets_per_im)#area[None].repeat(len(locations), 1)
                locations_to_gt_area[is_in_boxes == 0] = 0

                # if there are still more than one objects for a location,
                # we choose the one with minimal area
                locations_to_min_area, locations_to_gt_inds = locations_to_gt_area.max(dim=1)

                reg_targets_per_im = reg_targets_per_im[range(len(locations)), locations_to_gt_inds]
                labels_per_im = labels_per_im[locations_to_gt_inds]
                labels_per_im[locations_to_min_area == 0] = 0
                
                #print('--0:', labels_per_im.size())
            labels.append(labels_per_im)
            reg_targets.append(reg_targets_per_im)
        
        #print(locations.size(), len(targets),feats.size())
        labels = torch.stack(labels, dim=0)
        labels = labels.view(bn, lh, lw)
        
        reg_targets = torch.stack(reg_targets, dim=0)
        reg_targets = reg_targets.view(bn, lh, lw, 4)
        
        return labels, reg_targets
    
    def compute_locations(self, features, fpn_strides=[8]):
        locations = []
        for level, feature in enumerate(features):
            h, w = feature.size()[-2:]
            locations_per_level = self.compute_locations_per_level(
                h, w, fpn_strides[level],
                feature.device
            )
            locations.append(locations_per_level)
        return locations

    def compute_locations_per_level(self, h, w, stride, device):
        shifts_x = torch.arange(
            0, w * stride, step=stride,
            dtype=torch.float32, device=device
        )
        shifts_y = torch.arange(
            0, h * stride, step=stride,
            dtype=torch.float32, device=device
        )
        shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
        shift_x = shift_x.reshape(-1)
        shift_y = shift_y.reshape(-1)
        locations = torch.stack((shift_x, shift_y), dim=1) + stride // 2
        return locations
    
    def tranformer_target3(self, features, img_metas, targets_, vis=False):
        targetn_ = []
        nfeatures = []
        nimg_metas = []
        
        for idx in range(len(targets_)):
            target_ = targets_[idx]

            if target_['labels'].size(0) == 0:
                continue
            
            bbs = target_['boxes'].clone().detach()
            lls = target_['labels'].clone().detach()
            
            if len(bbs.size()) == 2 and bbs.size(0) > 0:
                #nimages.append(images[idx])
                nfeatures.append(features[idx])
                nimg_metas.append(img_metas[idx])
                targetn_.append({'boxes':bbs, 'labels': lls})
        
        if len(nfeatures) > 0:
            #nimages = torch.stack(nimages, dim=0)
            nfeatures = torch.stack(nfeatures, dim=0)
            return nfeatures, nimg_metas, targetn_
        else:
            return features, img_metas, None
