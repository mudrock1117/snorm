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

#from detection.modeling.contrastive.GraphContrast import GraphContrastive
from detection.modeling.discriminator.InDiscriminator import InstanceDiscriminator
#from gan.I2IPool_1115 import I2ITienhance
from detection.modeling.norm.SNorm import SNorm

#
from torch.utils.tensorboard import SummaryWriter
#from detection.modeling.norm.script import generate_rect_boxes, select_rect_proposals, select_best_feature, \
#generate_rect_boxes_v2, select_rect_proposals_v2, select_rect_weight_v2, select_best_weight, \
#select_rect_weight_v3, select_rect_weight_v4, scoring_loss, select_rect_weight_v5, class_loss, \
#select_rect_weight_v6, select_rect_weight_v7, select_rect_labels_v7


from detection.modeling.norm.script_bp import select_rect_weight_w_prob, class_loss_l2, class_loss, \
select_rect_weight_w_prob_1030, generate_moe_mask_v4, class_hl_loss, class_loss_v2

from detection.modeling.norm.dice_loss import DiceLoss
from detection.modeling.norm.selective_ahdr import selective_consistency_losses
from detection.modeling.norm.object_aware_ahdr import (
    build_object_aware_masks,
    object_aware_gate_losses,
)
from detection.modeling.norm.detection_benefit import detection_benefit_loss
from detection.modeling.ModuleSet import ModuleSet
#from detection.modeling.unet.lib_render import SSIMLoss
from detection.modeling.unet.ssim import SSIM, mse_loss, edge_loss, tv_loss, patch_consistency_loss
from detection.modeling.unet.gen_loss import ImageGenerationLoss, Discriminator, nll_loss_manual
from torch.autograd import Variable


def _asan_build_object_feature_masks(
        feature, input_images, img_metas, targets):
    batch_size = int(feature.size(0))
    feature_h = int(feature.size(-2))
    feature_w = int(feature.size(-1))
    input_h = int(input_images.size(-2))
    input_w = int(input_images.size(-1))
    if (len(img_metas) != batch_size
            or len(targets) != batch_size):
        raise RuntimeError(
            'ASAN A2 batch metadata/target size mismatch'
        )
    if input_h <= 0 or input_w <= 0:
        raise RuntimeError('ASAN A2 received an empty input tensor')

    object_mask = feature.new_zeros(
        (batch_size, feature_h, feature_w)
    )
    valid_mask = feature.new_zeros(
        (batch_size, feature_h, feature_w)
    )
    scale_x = float(feature_w) / float(input_w)
    scale_y = float(feature_h) / float(input_h)
    valid_object_images = 0
    total_gt_boxes = 0

    with torch.no_grad():
        for batch_index in range(batch_size):
            img_shape = img_metas[batch_index].get('img_shape')
            if img_shape is None or len(img_shape) < 2:
                raise RuntimeError(
                    'ASAN A2 requires img_meta["img_shape"]'
                )
            # The transform stores img_shape as (resized_width,
            # resized_height); the collator pads only the batch tensor.
            valid_w = int(img_shape[0])
            valid_h = int(img_shape[1])
            if (valid_w <= 0 or valid_h <= 0
                    or valid_w > input_w or valid_h > input_h):
                raise RuntimeError(
                    'ASAN A2 invalid resized image shape %s for '
                    'padded input (%d, %d)'
                    % (img_shape, input_w, input_h)
                )
            valid_feature_w = min(
                feature_w,
                max(1, int(math.ceil(valid_w * scale_x))),
            )
            valid_feature_h = min(
                feature_h,
                max(1, int(math.ceil(valid_h * scale_y))),
            )
            valid_mask[
                batch_index, :valid_feature_h, :valid_feature_w
            ] = 1.0

            boxes = targets[batch_index].get('boxes')
            if boxes is None or int(boxes.numel()) == 0:
                continue
            boxes = boxes.detach()
            if boxes.dim() != 2 or int(boxes.size(1)) != 4:
                raise RuntimeError(
                    'ASAN A2 GT boxes must have shape [N, 4]'
                )
            image_has_object = False
            for box in boxes:
                values = [
                    float(value.item()) for value in box
                ]
                if not all(math.isfinite(value) for value in values):
                    continue
                x1, y1, x2, y2 = values
                x1 = min(max(x1, 0.0), float(valid_w))
                x2 = min(max(x2, 0.0), float(valid_w))
                y1 = min(max(y1, 0.0), float(valid_h))
                y2 = min(max(y2, 0.0), float(valid_h))
                if x2 <= x1 or y2 <= y1:
                    continue

                feature_x1 = min(
                    valid_feature_w - 1,
                    max(0, int(math.floor(x1 * scale_x))),
                )
                feature_y1 = min(
                    valid_feature_h - 1,
                    max(0, int(math.floor(y1 * scale_y))),
                )
                feature_x2 = min(
                    valid_feature_w,
                    max(
                        feature_x1 + 1,
                        int(math.ceil(x2 * scale_x)),
                    ),
                )
                feature_y2 = min(
                    valid_feature_h,
                    max(
                        feature_y1 + 1,
                        int(math.ceil(y2 * scale_y)),
                    ),
                )
                object_mask[
                    batch_index,
                    feature_y1:feature_y2,
                    feature_x1:feature_x2,
                ] = 1.0
                total_gt_boxes += 1
                image_has_object = True
            if image_has_object:
                valid_object_images += 1

    object_mask.mul_(valid_mask)
    background_mask = valid_mask * (1.0 - object_mask)
    return {
        'object_mask': object_mask,
        'valid_mask': valid_mask,
        'background_mask': background_mask,
        'valid_object_images': valid_object_images,
        'total_gt_boxes': total_gt_boxes,
    }


class FasterRCNN(nn.Module):
    def __init__(self, cfg):
        super(FasterRCNN, self).__init__()
        self.cfg = cfg
        self.class_num = cfg.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.anchor_num = len(cfg.MODEL.RPN.ANCHOR_SIZES) * len(cfg.MODEL.RPN.ASPECT_RATIOS)

        ##
        self.copy_eval_head = None
        self.use_eval_head = True
        self.eval_head_per_cls_num = 10

        self.eval_param_num = 1
        self.eval_param_head_num = 10
        self.eval_head_num = self.eval_param_head_num * self.eval_param_num

        
        self.teacher = ModuleSet(cfg)
        #self.student = ModuleSet(cfg)
        #if cfg.MODEL.MODE.USE_STUDENT:
        #     self.student = ModuleSet(cfg)
        #     #self.eval_net = ModuleSet(cfg, use_eval_head=self.use_eval_head, eval_head_num=self.eval_head_num, use_memory_conv=True)
             
        self.update_teacher_interum = cfg.MODEL.MODE.UPDATE_TEACHER_ITERUM
        self.NET_MOMENTUM = cfg.MODEL.MODE.NET_MOMENTUM
        
        self.out_fpn_strides=[]
        
        self.loss_wegihts = [0.1, 1.0, 0.0, 1.0, 1.0, 0.0]
        
        
        #self.grad_weight = GradientReversal(-0.01)
        self.grad_weight = GradientReversal(-0.001)
        self.global_weight = 0
        
        self.images_tc = None
        self.images_pd = None
        self.images_src = None
        self.loss_hs = 100000
        
        self.index_iter = 0
        
        self.neg_weight = 0.0
        
        self.l1_loss = nn.L1Loss()
        self.cross_loss = nn.CrossEntropyLoss()

        self.iter_mark = 0
        #self.iter_internal = 5 * 371
        self.use_moe_interval = 5 * 371
        self.use_moe_fusion_interval = 10 * 371
        self.use_moe_test = cfg.MODEL.MODE.USE_MOE_TEST
        self.use_moe_fusion_test = cfg.MODEL.MODE.USE_MOE_FUSION_TEST

        #memory
        self.memory_loss = []
        self.memory_loc = 0
        self.memory_num = 10

        #summarywriter
        writer_0 = SummaryWriter("runs/experiment_0")
        writer_1 = SummaryWriter("runs/experiment_1")
        writer_2 = SummaryWriter("runs/experiment_2")
        writer_3 = SummaryWriter("runs/experiment_3")
        writer_4 = SummaryWriter("runs/experiment_4")
        self.writer = [writer_0, writer_1, writer_2, writer_3, writer_4]

        #self.criterion = nn.CrossEntropyLoss(ignore_index=-1)
        self.criterion = DiceLoss()
        self.draw_index = 0
        self.render_loss_61 = SSIM(data_range=1.0, win_size=61)
        self.render_loss_31 = SSIM(data_range=1.0, win_size=31)
        self.render_loss_15 = SSIM(data_range=1.0, win_size=15)
        self.render_loss_7 = SSIM(data_range=1.0, win_size=7)
        self.iter_training_save = 0
        
        ##################################
        self.image_gen_loss = ImageGenerationLoss()
        self.dis = Discriminator()
        

    def forward(self, tc_images, img_metas, targets_=None, domain='s', step_iter=0, stsc_images=None, stsc_trans=None, \
        stpd_images=None, stpd_trans=None, outputs_teacher=None, epoch=0, vis=False, \
        network_gated_mark_psudo=1, head_gated_mark_psudo=0, network_gated_mark_psudo_el=1, head_gated_mark_psudo_el=0, \
        network_gated_mark_train=2, head_gated_mark_train=0, network_gated_mark_train_el=0, head_gated_mark_train_el=1, \
        network_gated_mark_test=1, head_gated_mark_test=0, network_gated_mark_test_el=0, head_gated_mark_test_el=1, \
        is_eval_update=False, results_parameters=None, only_psudo_el=False, mode_training=0, is_update=False, \
        update_norm_p=False, moe_mode=0, moe_mark=0):
        '''
        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")
        '''
        #output dict
        outputs = dict()
        loss_dict = dict()
        if self.training:
            #wheter to use use_moe and use_moe_fusion
            use_moe = False
            use_moe_fusion = False
            if self.iter_mark  > self.use_moe_fusion_interval:
                use_moe = True
                use_moe_fusion = True
            elif self.iter_mark > self.use_moe_interval:
                use_moe = True
            
            self.use_moe_test = use_moe
            self.use_moe_fusion_test = use_moe_fusion

            ########A5 source-only final-representation detector refinement########
            if mode_training == 19:
                if os.environ.get('SNORM_EXPERIMENT', 'E0') not in (
                        'ASAN_A5_DET_REFINE',
                        'ASAN_A5_SMALL_OBJECT_REFINE'):
                    raise RuntimeError(
                        'mode_training=19 requires an A5 experiment'
                    )
                a5 = self.teacher.forward_a5_detector_refinement(
                    tc_images, img_metas, targets_,
                    results_parameters=results_parameters,
                )
                clean_rpn = sum(a5['clean_rpn_losses'].values())
                clean_roi = sum(a5['clean_box_losses'].values())
                transformed_rpn = sum(
                    a5['transformed_rpn_losses'].values()
                )
                transformed_roi = sum(
                    a5['transformed_box_losses'].values()
                )
                loss_clean = clean_rpn + clean_roi
                loss_transformed = transformed_rpn + transformed_roi
                loss_total = loss_clean + loss_transformed
                loss_dict['a5_total'] = loss_total
                outputs['a5'] = {
                    'loss_clean': loss_clean.detach(),
                    'loss_transformed': loss_transformed.detach(),
                    'loss_total': loss_total.detach(),
                    'clean_rpn': clean_rpn.detach(),
                    'clean_roi': clean_roi.detach(),
                    'transformed_rpn': transformed_rpn.detach(),
                    'transformed_roi': transformed_roi.detach(),
                    'clean_rpn_components': {
                        key: value.detach()
                        for key, value in a5[
                            'clean_rpn_losses'].items()
                    },
                    'clean_roi_components': {
                        key: value.detach()
                        for key, value in a5[
                            'clean_box_losses'].items()
                    },
                    'transformed_rpn_components': {
                        key: value.detach()
                        for key, value in a5[
                            'transformed_rpn_losses'].items()
                    },
                    'transformed_roi_components': {
                        key: value.detach()
                        for key, value in a5[
                            'transformed_box_losses'].items()
                    },
                    'transformed_requires_grad': a5[
                        'transformed_requires_grad'],
                    'clean_features_requires_grad': a5[
                        'clean_features_requires_grad'],
                    'transformed_features_requires_grad': a5[
                        'transformed_features_requires_grad'],
                    'small_object_audit': a5[
                        'small_object_audit'],
                }
                return loss_dict, outputs

            ########ASAN A0 source-only restoration training########
            if mode_training == 18:
                if os.environ.get('SNORM_EXPERIMENT', 'E0') != 'ASAN_A0':
                    raise RuntimeError('mode_training=18 requires ASAN_A0')
                _asan_first = not getattr(
                    self.teacher.proj_norm,
                    '_asan_debug_objective_seen', False
                )
                if _asan_first:
                    print(
                        '[ASAN DEBUG] 01 enter FasterRCNN ASAN_A0',
                        flush=True,
                    )
                asan_losses, asan_stats = (
                    self.teacher.proj_norm.asan_training_objective(tc_images)
                )
                _asan_feature_consistency = (
                    os.environ.get(
                        'SNORM_ASAN_FEATURE_CONSISTENCY', '0'
                    ) == '1'
                )
                _asan_ahdr_det = (
                    os.environ.get(
                        'SNORM_ASAN_AHDR_DET_SUPERVISION', '0'
                    ) == '1'
                )
                _asan_ahdr_guide = (
                    os.environ.get(
                        'SNORM_ASAN_AHDR_RESIDUAL_GUIDANCE', '0'
                    ) == '1'
                )
                if _asan_ahdr_guide:
                    _clean_rgb = asan_stats.pop('_a4_clean_rgb', None)
                    _degraded_rgb = asan_stats.pop('_a4_degraded_rgb', None)
                    _restored_rgb = asan_stats.pop('_a4_restored_rgb', None)
                    asan_stats.pop('_feature_clean_input', None)
                    asan_stats.pop('_feature_restored_input', None)
                    if (_clean_rgb is None or _degraded_rgb is None
                            or _restored_rgb is None):
                        raise RuntimeError('ASAN A4 RGB tensors are missing')
                    if (tuple(_clean_rgb.shape) != tuple(_degraded_rgb.shape)
                            or tuple(_clean_rgb.shape)
                            != tuple(_restored_rgb.shape)):
                        raise RuntimeError('ASAN A4 RGB shape mismatch')
                    _teacher_module = self.teacher.proj_norm
                    _buffers_before = {
                        name: value.detach().clone()
                        for name, value in _teacher_module.named_buffers()
                        if not name.startswith('asan.')
                    }
                    _memory_index_before = getattr(
                        _teacher_module, 'memory_index', None
                    )
                    for _submodule in _teacher_module.modules():
                        if isinstance(
                                _submodule,
                                torch.nn.modules.batchnorm._BatchNorm):
                            _submodule.eval()
                    _teacher_input = _teacher_module.norm_forward(_clean_rgb)
                    with torch.no_grad():
                        _teacher_output, _ = self.teacher.dist_prog(
                            _teacher_input, targets_, stride=8,
                            domain='source', moe_mode=7,
                            force_eval_render=True,
                            a4_legacy_teacher=True,
                        )
                        _teacher_rgb = _teacher_module.norm_back(
                            _teacher_output
                        )
                        _teacher_residual = (
                            _teacher_rgb - _clean_rgb
                        ).detach()
                    if tuple(_teacher_rgb.shape) != tuple(_clean_rgb.shape):
                        raise RuntimeError(
                            'ASAN A4 teacher/source shape mismatch'
                        )
                    _a4_tensors = (
                        _clean_rgb, _degraded_rgb, _restored_rgb,
                        _teacher_rgb, _teacher_residual,
                    )
                    if any(t.numel() == 0 for t in _a4_tensors):
                        raise RuntimeError(
                            'ASAN A4 produced an empty RGB tensor'
                        )
                    if any(not bool(torch.isfinite(t).all().item())
                           for t in _a4_tensors):
                        raise RuntimeError(
                            'ASAN A4 produced non-finite RGB tensors'
                        )
                    _source_min = float(_clean_rgb.min().item())
                    _source_max = float(_clean_rgb.max().item())
                    _teacher_min = float(_teacher_rgb.min().item())
                    _teacher_max = float(_teacher_rgb.max().item())
                    if _source_min < -1e-4 or _source_max > 1.0001:
                        raise RuntimeError(
                            'ASAN A4 clean source is outside [0, 1] domain'
                        )
                    _teacher_residual_mean = float(
                        _teacher_residual.abs().mean().item()
                    )
                    _teacher_range_warning = (
                        _teacher_min < 0.0 or _teacher_max > 1.0
                        or _teacher_residual_mean > 0.5
                    )
                    if (_teacher_range_warning
                            and int(os.environ.get(
                                'LOCAL_RANK', '0')) == 0
                            and not getattr(
                                self,
                                '_asan_a4_range_warning_logged',
                                False)):
                        print(
                            '[ASAN A4 RANGE WARNING] '
                            'source_range=({:.6g},{:.6g}) '
                            'teacher_range=({:.6g},{:.6g}) '
                            'teacher_residual_abs_mean={:.6g}'.format(
                                _source_min, _source_max,
                                _teacher_min, _teacher_max,
                                _teacher_residual_mean,
                            ),
                            flush=True,
                        )
                        self._asan_a4_range_warning_logged = True
                    _buffers_after = dict(_teacher_module.named_buffers())
                    _state_unchanged = all(
                        torch.equal(value, _buffers_after[name].detach())
                        for name, value in _buffers_before.items()
                    ) and getattr(
                        _teacher_module, 'memory_index', None
                    ) == _memory_index_before
                    if not _state_unchanged:
                        raise RuntimeError(
                            'ASAN A4 teacher persistent state changed'
                        )
                    _asan_residual = _restored_rgb - _degraded_rgb
                    _eta = float(os.environ.get(
                        'SNORM_ASAN_AHDR_GUIDE_ETA', '0.10'
                    ))
                    _lambda_guide = float(os.environ.get(
                        'SNORM_ASAN_LAMBDA_AHDR_GUIDE', '0.05'
                    ))
                    _loss_guide = F.l1_loss(
                        _asan_residual, _eta * _teacher_residual
                    )
                    _weighted_guide = _lambda_guide * _loss_guide
                    _loss_a0 = asan_losses['asan_total']
                    _loss_total = _loss_a0 + _weighted_guide
                    asan_losses['asan_total'] = _loss_total
                    asan_stats['loss_a0'] = _loss_a0
                    asan_stats['loss_total'] = _loss_total
                    asan_stats['loss_ahdr_guide'] = _loss_guide
                    asan_stats['weighted_ahdr_guide'] = _weighted_guide
                    asan_stats['teacher_residual_abs_mean'] = (
                        _teacher_residual.abs().mean()
                    )
                    asan_stats['asan_residual_abs_mean'] = (
                        _asan_residual.abs().mean()
                    )
                    asan_stats['teacher_requires_grad'] = bool(
                        _teacher_output.requires_grad
                        or _teacher_residual.requires_grad
                    )
                    asan_stats['teacher_state_unchanged'] = _state_unchanged
                    asan_stats['a4_source_shape'] = tuple(_clean_rgb.shape)
                    asan_stats['a4_teacher_shape'] = tuple(_teacher_rgb.shape)
                    asan_stats['a4_source_range'] = (_source_min, _source_max)
                    asan_stats['a4_teacher_range'] = (
                        _teacher_min, _teacher_max
                    )
                    if float(
                            asan_stats[
                                'teacher_residual_abs_mean'
                            ].item()) <= 1e-8:
                        raise RuntimeError(
                            'ASAN A4 teacher residual is unexpectedly zero'
                        )
                    del _teacher_output
                if _asan_ahdr_det:
                    _a3_grad_checkpoint = (
                        os.environ.get(
                            'SNORM_ASAN_A3_GRAD_CHECKPOINT', '0'
                        ) == '1'
                    )
                    if _asan_feature_consistency or os.environ.get(
                            'SNORM_ASAN_OBJECT_AWARE_FEAT', '0') == '1':
                        raise RuntimeError(
                            'ASAN A3 is mutually exclusive with A1/A2 '
                            'feature consistency'
                        )
                    _restored_input = asan_stats.pop(
                        '_feature_restored_input', None
                    )
                    asan_stats.pop('_feature_clean_input', None)
                    if _restored_input is None:
                        raise RuntimeError(
                            'ASAN A3 restored input is missing'
                        )

                    _frozen_modules = (
                        self.teacher.backbone_0,
                        self.teacher.backbone_1,
                        self.teacher.backbone_2,
                        self.teacher.backbone_3,
                        self.teacher.rpn_norm,
                        self.teacher.box_head_norm,
                        self.teacher.proj_norm.render_net,
                    )
                    _bn_snapshots = []
                    for _frozen_module in _frozen_modules:
                        for _submodule in _frozen_module.modules():
                            if isinstance(
                                    _submodule,
                                    torch.nn.modules.batchnorm._BatchNorm):
                                _submodule.eval()
                                _bn_snapshots.append((
                                    _submodule,
                                    (
                                        _submodule.running_mean.detach().clone()
                                        if _submodule.running_mean is not None
                                        else None
                                    ),
                                    (
                                        _submodule.running_var.detach().clone()
                                        if _submodule.running_var is not None
                                        else None
                                    ),
                                ))

                    _a3_memory_first = (
                        _a3_grad_checkpoint
                        and not getattr(
                            self, '_asan_a3_memory_forward_logged', False
                        )
                        and int(os.environ.get('LOCAL_RANK', '0')) == 0
                    )

                    def _a3_memory(stage):
                        if _a3_memory_first and torch.cuda.is_available():
                            print(
                                '[ASAN A3 MEMORY] {} allocated={} '
                                'reserved={} max_allocated={}'.format(
                                    stage,
                                    int(torch.cuda.memory_allocated()),
                                    int(torch.cuda.memory_reserved()),
                                    int(torch.cuda.max_memory_allocated()),
                                ),
                                flush=True,
                            )

                    _a3_memory('after_asan')
                    # The restored tensor retains the ASAN graph. Reuse the
                    # exact fixed-Step6 SNorm/AHDR implementation, skipping
                    # only a second ASAN normalization of this tensor.
                    _ahdr_output, _ = self.teacher.dist_prog(
                        _restored_input, targets_, stride=8,
                        domain='source', moe_mode=7,
                        force_eval_render=True,
                        pre_normalized_input=True,
                        a3_grad_checkpoint=_a3_grad_checkpoint,
                    )
                    _a3_memory('after_ahdr')
                    _detector_feature = self.teacher.back_norm_w_snorm(
                        _ahdr_output
                    )
                    _a3_memory('after_detector_backbone')
                    (_proposals, _rpn_losses, _, _) = self.teacher.rpn_norm(
                        tc_images, _detector_feature, img_metas, targets_
                    )
                    (_, _box_losses, _, _, _, _, _, _, _) = (
                        self.teacher.box_head_norm(
                            _detector_feature, _proposals,
                            img_metas, targets_,
                        )
                    )
                    _required_rpn = ('rpn_cls_loss', 'rpn_reg_loss')
                    _required_box = ('rcnn_cls_loss', 'rcnn_reg_loss')
                    _missing_det = [
                        key for key in _required_rpn
                        if key not in _rpn_losses
                    ] + [
                        key for key in _required_box
                        if key not in _box_losses
                    ]
                    if _missing_det:
                        raise RuntimeError(
                            'ASAN A3 native detector losses missing: %s'
                            % _missing_det
                        )
                    _det_components = {
                        'det_loss_rpn_cls': _rpn_losses['rpn_cls_loss'],
                        'det_loss_rpn_box': _rpn_losses['rpn_reg_loss'],
                        'det_loss_roi_cls': _box_losses['rcnn_cls_loss'],
                        'det_loss_roi_box': _box_losses['rcnn_reg_loss'],
                    }
                    _det_loss_raw = sum(_det_components.values())
                    _lambda_det = float(os.environ.get(
                        'SNORM_ASAN_LAMBDA_DET', '0.05'
                    ))
                    _weighted_det = _lambda_det * _det_loss_raw
                    _a3_memory('after_detection_loss')
                    if _a3_memory_first:
                        self._asan_a3_memory_forward_logged = True
                    if (not bool(torch.isfinite(_det_loss_raw).item())
                            or not bool(
                                torch.isfinite(_weighted_det).item())):
                        raise RuntimeError(
                            'ASAN A3 produced non-finite detection loss'
                        )
                    _bn_unchanged = True
                    for _bn, _mean_before, _var_before in _bn_snapshots:
                        if (_mean_before is not None and not torch.equal(
                                _mean_before, _bn.running_mean.detach())):
                            _bn_unchanged = False
                        if (_var_before is not None and not torch.equal(
                                _var_before, _bn.running_var.detach())):
                            _bn_unchanged = False
                    if not _bn_unchanged:
                        raise RuntimeError(
                            'ASAN A3 frozen BN running statistics changed'
                        )
                    _loss_total = (
                        asan_losses['asan_total'] + _weighted_det
                    )
                    asan_losses['asan_total'] = _loss_total
                    asan_stats['loss_total'] = _loss_total
                    asan_stats['det_loss_raw'] = _det_loss_raw
                    asan_stats['weighted_det'] = _weighted_det
                    asan_stats['detector_bn_unchanged'] = _bn_unchanged
                    asan_stats['a3_memory_log_first'] = _a3_memory_first
                    asan_stats['a3_grad_checkpoint'] = _a3_grad_checkpoint
                    for _name, _value in _det_components.items():
                        asan_stats[_name] = _value
                if _asan_feature_consistency:
                    if os.environ.get(
                            'SNORM_ASAN_DEGRADATION', ''
                    ).strip().lower() != 'no_adverse_prior':
                        raise RuntimeError(
                            'ASAN feature consistency requires '
                            'SNORM_ASAN_DEGRADATION=no_adverse_prior'
                        )
                    _clean_input = asan_stats.pop(
                        '_feature_clean_input', None
                    )
                    _restored_input = asan_stats.pop(
                        '_feature_restored_input', None
                    )
                    if _clean_input is None or _restored_input is None:
                        raise RuntimeError(
                            'ASAN feature consistency inputs are missing'
                        )
                    # Both paths share the same frozen ResNet101 backbone.
                    # Only the clean reference is no-grad; the restored path
                    # must propagate through the frozen backbone into ASAN.
                    with torch.no_grad():
                        _clean_feature = (
                            self.teacher.back_norm_wo_snorm(_clean_input)
                        ).detach()
                    _restored_feature = self.teacher.back_norm_wo_snorm(
                        _restored_input
                    )

                    def _channel_rms_normalize(feature, eps=1e-6):
                        feature_float = feature.float()
                        rms = torch.sqrt(
                            feature_float.pow(2).mean(
                                dim=1, keepdim=True
                            ) + eps
                        )
                        return feature_float / rms

                    _clean_feature = _channel_rms_normalize(
                        _clean_feature
                    )
                    _restored_feature = _channel_rms_normalize(
                        _restored_feature
                    )
                    _object_aware_feature = (
                        os.environ.get(
                            'SNORM_ASAN_OBJECT_AWARE_FEAT', '0'
                        ) == '1'
                    )
                    if _object_aware_feature:
                        _masks = _asan_build_object_feature_masks(
                            _restored_feature, _restored_input,
                            img_metas, targets_,
                        )
                        _object_mask = _masks['object_mask']
                        _valid_mask = _masks['valid_mask']
                        _background_mask = _masks['background_mask']
                        if (not bool(
                                torch.isfinite(_object_mask).all().item())
                                or not bool(
                                    torch.isfinite(_valid_mask).all().item())):
                            raise RuntimeError(
                                'ASAN A2 produced non-finite masks'
                            )
                        if bool((_object_mask > _valid_mask).any().item()):
                            raise RuntimeError(
                                'ASAN A2 object mask exceeds valid image mask'
                            )
                        _object_sum = _object_mask.sum()
                        _valid_sum = _valid_mask.sum()
                        _background_sum = _background_mask.sum()
                        if float(_valid_sum.item()) <= 0.0:
                            raise RuntimeError(
                                'ASAN A2 valid mask is empty'
                            )
                        if (_masks['total_gt_boxes'] > 0
                                and float(_object_sum.item()) <= 0.0):
                            raise RuntimeError(
                                'ASAN A2 GT boxes mapped to an empty '
                                'object mask'
                            )
                        _feature_difference = (
                            _restored_feature - _clean_feature
                        ).abs().mean(dim=1)
                        _mask_eps = 1e-6
                        _loss_feat_obj = (
                            (_feature_difference * _object_mask).sum()
                            / (_object_sum + _mask_eps)
                        )
                        _loss_feat_bg = (
                            (_feature_difference * _background_mask).sum()
                            / (_background_sum + _mask_eps)
                        )
                        _object_weight = float(os.environ.get(
                            'SNORM_ASAN_OBJECT_WEIGHT', '1.0'
                        ))
                        _background_weight = float(os.environ.get(
                            'SNORM_ASAN_BACKGROUND_WEIGHT', '0.1'
                        ))
                        _loss_feat = (
                            _object_weight * _loss_feat_obj
                            + _background_weight * _loss_feat_bg
                        )
                        _object_fraction = _object_sum / (
                            _valid_sum + _mask_eps
                        )
                        if (not bool(
                                torch.isfinite(_loss_feat_obj).item())
                                or not bool(
                                    torch.isfinite(_loss_feat_bg).item())
                                or not bool(
                                    torch.isfinite(_loss_feat).item())
                                or not bool(
                                    torch.isfinite(_object_fraction).item())):
                            raise RuntimeError(
                                'ASAN A2 produced non-finite feature '
                                'statistics'
                            )
                        asan_stats['loss_feat_obj'] = _loss_feat_obj
                        asan_stats['loss_feat_bg'] = _loss_feat_bg
                        asan_stats['object_fraction'] = _object_fraction
                        asan_stats['valid_object_images'] = int(
                            _masks['valid_object_images']
                        )
                        asan_stats['total_gt_boxes'] = int(
                            _masks['total_gt_boxes']
                        )
                        asan_stats['object_mask_sum'] = (
                            _object_sum.detach()
                        )
                        asan_stats['valid_mask_sum'] = _valid_sum.detach()
                        asan_stats['mask_audit_passed'] = True
                    else:
                        # Preserve the A1 global feature loss exactly.
                        _loss_feat = F.l1_loss(
                            _restored_feature, _clean_feature
                        )
                    _lambda_feat = float(os.environ.get(
                        'SNORM_ASAN_LAMBDA_FEAT', '0.05'
                    ))
                    _weighted_feat = _lambda_feat * _loss_feat
                    _loss_total = (
                        asan_losses['asan_total'] + _weighted_feat
                    )
                    asan_losses['asan_total'] = _loss_total
                    asan_stats['loss_total'] = _loss_total
                    asan_stats['loss_feat'] = _loss_feat
                    asan_stats['weighted_feat'] = _weighted_feat
                loss_dict.update(asan_losses)
                outputs['asan_a0'] = asan_stats
                if asan_stats.get('debug_first', False):
                    print(
                        '[ASAN DEBUG] 14 FasterRCNN return complete',
                        flush=True,
                    )
                # The training return contract below returns outputs_teacher.
                # Explicitly propagate the ASAN dictionary through that slot.
                outputs_teacher = outputs

            ########only detection########
            elif mode_training == 0:
                if stsc_trans is not None:
                    tc_images, img_metas, targets_, _ = self.tranformer_target(tc_images, stsc_images, img_metas, targets_, stsc_trans, None, vis=False)

                output_teacher = self.teacher(tc_images, img_metas, targets_, mode=5, moe_mode=moe_mode, 
                                              update_norm_p=update_norm_p, is_update=is_update)
                
                for key, value in output_teacher['rpn_losses_w'].items():
                    loss_dict.update({key+'_w':value})
                for key, value in output_teacher['box_losses_w'].items():
                    loss_dict.update({key+'_w':value})

            ########B1 protected detector + Selective-AHDR########
            elif mode_training == 13:
                if not bool(self.cfg.SELECTIVE_AHDR.ENABLED):
                    raise RuntimeError("mode_training=13 requires SELECTIVE_AHDR.ENABLED")
                if stpd_images is None:
                    raise RuntimeError(
                        "B1 requires clean tc_images and synthetic degraded stpd_images"
                    )
                with torch.no_grad():
                    clean_output = self.teacher(
                        tc_images, img_metas, targets_, mode=8, moe_mode=moe_mode,
                        update_norm_p=False, is_update=False,
                    )
                    clean_reference = clean_output["features_norm"].detach()

                degraded_output = self.teacher(
                    stpd_images, img_metas, targets_, mode=5, moe_mode=moe_mode,
                    update_norm_p=False, is_update=False,
                )
                for key, value in degraded_output["rpn_losses_w"].items():
                    loss_dict.update({key + "_w": value})
                for key, value in degraded_output["box_losses_w"].items():
                    loss_dict.update({key + "_w": value})

                selective = degraded_output["feat_dict"]["selective"]
                selected = degraded_output["features_norm"]
                image_sizes = [meta["img_shape"] for meta in img_metas]
                loss_cons, loss_obj, loss_gate, object_mask = (
                    selective_consistency_losses(
                        selected,
                        clean_reference,
                        selective["gate"],
                        targets_,
                        image_sizes=image_sizes,
                    )
                )
                cons_weight = float(self.cfg.SELECTIVE_AHDR.CONS_WEIGHT)
                obj_weight = float(self.cfg.SELECTIVE_AHDR.OBJ_CONS_WEIGHT)
                gate_weight = float(self.cfg.SELECTIVE_AHDR.GATE_REG_WEIGHT)
                loss_dict["b1_consistency"] = cons_weight * loss_cons
                loss_dict["b1_object_consistency"] = obj_weight * loss_obj
                loss_dict["b1_gate_regularization"] = gate_weight * loss_gate
                outputs["b1"] = {
                    "raw_consistency": loss_cons.detach(),
                    "raw_object_consistency": loss_obj.detach(),
                    "raw_gate_regularization": loss_gate.detach(),
                    "weighted_consistency": (
                        cons_weight * loss_cons
                    ).detach(),
                    "weighted_object_consistency": (
                        obj_weight * loss_obj
                    ).detach(),
                    "weighted_gate_regularization": (
                        gate_weight * loss_gate
                    ).detach(),
                    "gate": selective["gate"],
                    "coefficient": selective["coefficient"],
                    "object_mask": object_mask,
                    "initialization_diff": degraded_output["feat_dict"][
                        "initialization_diff"
                    ],
                    "legacy_feature": degraded_output["feat_dict"][
                        "selective_legacy"
                    ].detach(),
                }
                # The legacy function returns outputs_teacher for all training
                # modes. B1 builds diagnostics in outputs, so explicitly route
                # that metadata without changing losses or model computation.
                outputs_teacher = outputs

            ########B2 protected detector + object-aware Gate########
            elif mode_training == 14:
                if not bool(self.cfg.SELECTIVE_AHDR.ENABLED):
                    raise RuntimeError("mode_training=14 requires Selective-AHDR")
                if not bool(self.cfg.B2_OBJECT_AWARE.ENABLED):
                    raise RuntimeError("mode_training=14 requires B2_OBJECT_AWARE")
                if stpd_images is None:
                    raise RuntimeError(
                        "B2 requires synthetic degraded source images"
                    )
                degraded_output = self.teacher(
                    stpd_images, img_metas, targets_, mode=5,
                    moe_mode=moe_mode, update_norm_p=False,
                    is_update=False,
                )
                for key, value in degraded_output["rpn_losses_w"].items():
                    loss_dict.update({key + "_w": value})
                for key, value in degraded_output["box_losses_w"].items():
                    loss_dict.update({key + "_w": value})

                selective = degraded_output["feat_dict"]["selective"]
                gate = selective["gate"]
                valid_sizes = [meta["img_shape"] for meta in img_metas]
                masks = build_object_aware_masks(
                    targets_,
                    valid_sizes,
                    (stpd_images.size(-2), stpd_images.size(-1)),
                    (gate.size(-2), gate.size(-1)),
                    box_expand_ratio=float(
                        self.cfg.B2_OBJECT_AWARE.BOX_EXPAND_RATIO
                    ),
                    small_area_ratio=float(
                        self.cfg.B2_OBJECT_AWARE.SMALL_AREA_RATIO
                    ),
                    small_weight_beta=float(
                        self.cfg.B2_OBJECT_AWARE.SMALL_WEIGHT_BETA
                    ),
                    device=gate.device,
                    dtype=gate.dtype,
                )
                raw_losses = object_aware_gate_losses(
                    gate,
                    masks,
                    object_floor=float(
                        self.cfg.B2_OBJECT_AWARE.OBJECT_FLOOR
                    ),
                    small_object_floor=float(
                        self.cfg.B2_OBJECT_AWARE.SMALL_OBJECT_FLOOR
                    ),
                )
                weights = {
                    "object_floor": float(
                        self.cfg.B2_OBJECT_AWARE.OBJ_WEIGHT
                    ),
                    "small_floor": float(
                        self.cfg.B2_OBJECT_AWARE.SMALL_WEIGHT
                    ),
                    "background": float(
                        self.cfg.B2_OBJECT_AWARE.BG_WEIGHT
                    ),
                    "tv": float(self.cfg.B2_OBJECT_AWARE.TV_WEIGHT),
                    "global_anchor": float(
                        self.cfg.B2_OBJECT_AWARE.ANCHOR_WEIGHT
                    ),
                }
                for name, value in raw_losses.items():
                    loss_dict["b2_" + name] = weights[name] * value
                outputs["b2"] = {
                    "gate": gate,
                    "coefficient": selective["coefficient"],
                    "masks": masks,
                    "raw_losses": {
                        name: value.detach()
                        for name, value in raw_losses.items()
                    },
                    "initialization_diff": degraded_output["feat_dict"][
                        "initialization_diff"
                    ],
                    "legacy_feature": degraded_output["feat_dict"][
                        "selective_legacy"
                    ].detach(),
                    "valid_image_sizes": valid_sizes,
                    "padded_image_size": (
                        int(stpd_images.size(-2)),
                        int(stpd_images.size(-1)),
                    ),
                }
                outputs_teacher = outputs

            ########C3 detection-benefit-aware Selective-AHDR########
            elif mode_training == 15:
                if not bool(self.cfg.C3_DETECTION_BENEFIT.ENABLED):
                    raise RuntimeError(
                        'mode_training=15 requires C3_DETECTION_BENEFIT'
                    )
                c3_output = self.teacher(
                    tc_images, img_metas, targets_, mode=9,
                    moe_mode=moe_mode, update_norm_p=False,
                    is_update=False,
                )
                for key, value in c3_output['rpn_losses_w'].items():
                    loss_dict.update({key + '_w': value})
                for key, value in c3_output['box_losses_w'].items():
                    loss_dict.update({key + '_w': value})

                c3 = c3_output['c3']
                predictor_loss, benefit_target, accuracy = (
                    detection_benefit_loss(
                        c3['logits'], c3['benefit'].detach(),
                        margin=float(
                            self.cfg.C3_DETECTION_BENEFIT.BENEFIT_MARGIN
                        ),
                    )
                )
                loss_weight = float(
                    self.cfg.C3_DETECTION_BENEFIT.LOSS_WEIGHT
                )
                loss_dict['c3_benefit_predictor'] = (
                    loss_weight * predictor_loss
                )
                outputs['c3'] = {
                    'alpha': c3['alpha'],
                    'benefit': c3['benefit'],
                    'benefit_target': benefit_target.detach(),
                    'predictor_loss': predictor_loss.detach(),
                    'predictor_accuracy': accuracy.detach(),
                    'base_detection_loss': c3[
                        'base_detection_loss'
                    ].detach(),
                    'ahdr_detection_loss': c3[
                        'ahdr_detection_loss'
                    ].detach(),
                }
                outputs_teacher = outputs

            ########C3-V2 detection-semantic benefit selector########
            elif mode_training == 16:
                if not bool(
                        self.cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.ENABLED):
                    raise RuntimeError(
                        'mode_training=16 requires C3V2 semantic benefit'
                    )
                c3v2_output = self.teacher(
                    tc_images, img_metas, targets_, mode=10,
                    moe_mode=moe_mode, update_norm_p=False,
                    is_update=False,
                )
                for key, value in c3v2_output['rpn_losses_w'].items():
                    loss_dict.update({key + '_w': value})
                for key, value in c3v2_output['box_losses_w'].items():
                    loss_dict.update({key + '_w': value})

                c3v2 = c3v2_output['c3v2']
                predictor_loss, benefit_target, accuracy = (
                    detection_benefit_loss(
                        c3v2['logits'], c3v2['benefit'].detach(),
                        margin=float(
                            self.cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.BENEFIT_MARGIN
                        ),
                    )
                )
                loss_weight = float(
                    self.cfg.C3V2_DETECTION_SEMANTIC_BENEFIT.LOSS_WEIGHT
                )
                loss_dict['c3v2_benefit_predictor'] = (
                    loss_weight * predictor_loss
                )
                outputs['c3v2'] = {
                    'alpha': c3v2['alpha'],
                    'logits': c3v2['logits'],
                    'benefit': c3v2['benefit'],
                    'benefit_target': benefit_target.detach(),
                    'predictor_loss': predictor_loss.detach(),
                    'predictor_accuracy': accuracy.detach(),
                    'base_detection_loss': c3v2[
                        'base_detection_loss'
                    ].detach(),
                    'ahdr_detection_loss': c3v2[
                        'ahdr_detection_loss'
                    ].detach(),
                }
                outputs_teacher = outputs

            ########CDFKD frozen detector + spatial enhancement adapter########
            elif mode_training == 17:
                if os.environ.get('SNORM_EXPERIMENT', 'E0') != 'CDFKD':
                    raise RuntimeError('mode_training=17 is reserved for CDFKD')
                cdfkd = self.teacher.forward_cdfkd(
                    tc_images, img_metas, targets_
                )
                for key, value in cdfkd['rpn_losses'].items():
                    loss_dict.update({key + '_w': self.teacher.cdfkd_config['det_weight'] * value})
                for key, value in cdfkd['box_losses'].items():
                    loss_dict.update({key + '_w': self.teacher.cdfkd_config['det_weight'] * value})
                alpha = self.teacher.cdfkd_config['global_weight']
                beta = self.teacher.cdfkd_config['instance_weight']
                if alpha < 0.0 or beta < 0.0:
                    raise ValueError('CDFKD loss weights must be non-negative')
                loss_dict['cdfkd_global'] = alpha * cdfkd['loss_global']
                loss_dict['cdfkd_instance'] = beta * cdfkd['loss_instance']
                loss_dict['cdfkd_hard_object'] = (
                    self.teacher.cdfkd_config['hard_object_weight']
                    * cdfkd['loss_hard_object']
                )
                outputs['cdfkd'] = cdfkd
                outputs['cdfkd']['alpha'] = alpha
                outputs['cdfkd']['beta'] = beta
                outputs_teacher = outputs

            ########detection + e-net########
            elif mode_training == 1:
                if stsc_trans is not None:
                    tc_images, img_metas, targets_, _ = self.tranformer_target(tc_images, stsc_images, img_metas, targets_, stsc_trans, None, vis=False)

                output_teacher = self.teacher(tc_images, img_metas, targets_, mode=5, moe_mode=moe_mode, 
                                              update_norm_p=update_norm_p, is_update=is_update)
                for key, value in output_teacher['rpn_losses_w'].items():
                    loss_dict.update({key+'_w':value})
                for key, value in output_teacher['box_losses_w'].items():
                    loss_dict.update({key+'_w':value})


                ###e-net##
                tc_wei_dict = output_teacher['feat_dict']['weight_dict']
                # D1/D2 use the E2 six-step restoration path, which intentionally
                # returns weight_dict=[None]. They do not use the legacy e-net loss.
                if os.environ.get('SNORM_EXPERIMENT', 'E0') in ('D1', 'D2', 'D3', 'D4'):
                    tc_wei_dict = []
                wei_len_num = len(tc_wei_dict)
                tc_feat_dict = output_teacher['feat_dict']['feature_dict'][0:wei_len_num]  
                g_stride = 1 #tc_images.size(-2) / tc_wei_dict[0].size(-2)
                
                for idx_wi in range(wei_len_num):
                    pseudo_targets = output_teacher['dets_w']#[idx_wi]
                    gate_mask = select_rect_weight_w_prob_1030(tc_images, targets_, pseudo_targets, iter_index=self.iter_mark, \
                                                        features=tc_images, stride=g_stride)
                    
                    gate_mask_final = gate_mask.unsqueeze(1)
                    
                    ###to scale
                    stride = int(tc_images.size(-2) / tc_wei_dict[idx_wi].size(-2))
                    kernel_size = 2 * stride + 1
                    padding = stride
                    
                    el_mask = (gate_mask > 0.6).float()
                    el_mask_sum = F.avg_pool2d(el_mask[:,None], kernel_size=kernel_size, stride=stride) * (kernel_size ** 2)
                    gate_mask_sum = F.avg_pool2d(gate_mask[:,None], kernel_size=kernel_size, stride=stride) * (kernel_size ** 2)
                    gate_mask_final = el_mask_sum #gate_mask_sum / (el_mask_sum + 1e-6)

                    gate_mask_final = (gate_mask_final > 2).float()
                    gate_mask_final = F.interpolate(gate_mask_final, size=(tc_wei_dict[idx_wi].size(-2), tc_wei_dict[idx_wi].size(-1)), mode='nearest')
                    l1_loss_c = class_loss_v2(tc_wei_dict[idx_wi], gate_mask_final)
                    

                    ##loss m2##
                    '''
                    gate_mask_final = F.interpolate(gate_mask_final, size=(tc_wei_dict[idx_wi].size(-2), tc_wei_dict[idx_wi].size(-1)), mode='bilinear')
                    l1_loss_c = class_hl_loss(tc_wei_dict[idx_wi], gate_mask_final)
                    '''
                    loss_dict.update({'l1_loss_c'+str(idx_wi): 1.0 * l1_loss_c})
                    #print(l1_loss_c)


                    ################e-net loss#####################
            elif mode_training == 8:
                if stsc_trans is not None:
                    tc_images, img_metas, targets_, _ = self.tranformer_target(tc_images, stsc_images, img_metas, targets_, stsc_trans, None, vis=False)

                output_teacher = self.teacher(tc_images, img_metas, targets_, mode=7, moe_mode=0, update_norm_p=False, is_update=is_update)

                ###
                tc_wei_dict = output_teacher['feat_dict']['weight_dict']
                wei_len_num = len(tc_wei_dict)
                tc_feat_dict = output_teacher['feat_dict']['feature_dict'][0:wei_len_num]  
                g_stride = 1 #tc_images.size(-2) / tc_wei_dict[0].size(-2)
                
                for idx_wi in range(wei_len_num):
                    ###
                    pseudo_targets = output_teacher['dets_w']#[idx_wi]
                    gate_mask = select_rect_weight_w_prob_1030(tc_images, targets_, pseudo_targets, iter_index=self.iter_mark, \
                                                        features=tc_images, stride=g_stride)
                    gate_mask_final = gate_mask.unsqueeze(1)
                    '''
                    ###to scale
                    stride = int(tc_images.size(-2) / tc_wei_dict[idx_wi].size(-2))
                    kernel_size = 2 * stride + 1
                    padding = stride
                    #print(stride, gate_mask.max())
                    
                    el_mask = (gate_mask > 0.6).float()
                    el_mask_sum = F.avg_pool2d(el_mask[:,None], kernel_size=kernel_size, stride=stride) * (kernel_size ** 2)
                    gate_mask_sum = F.avg_pool2d(gate_mask[:,None], kernel_size=kernel_size, stride=stride) * (kernel_size ** 2)
                    gate_mask_final = el_mask_sum #gate_mask_sum / (el_mask_sum + 1e-6)
                    
                    gate_mask_final = (gate_mask_final > 2).float()
                    gate_mask_final = F.interpolate(gate_mask_final, size=(tc_wei_dict[idx_wi].size(-2), tc_wei_dict[idx_wi].size(-1)), mode='nearest')
                    l1_loss_c = class_loss(tc_wei_dict[idx_wi], gate_mask_final)
                    '''
                    gate_mask_final = F.interpolate(gate_mask_final, size=(tc_wei_dict[idx_wi].size(-2), tc_wei_dict[idx_wi].size(-1)), mode='bilinear')
                    
                    l1_loss_c = class_hl_loss(tc_wei_dict[idx_wi], gate_mask_final)
                    loss_dict.update({'l1_loss_c'+str(idx_wi): 100 * l1_loss_c})

                    self.draw_index = (self.draw_index + 1) % 10
            
            #################render###################
            elif mode_training == 9:
                if step_iter < 1000:
                    with torch.no_grad():
                        self.teacher(tc_images, img_metas, targets_, mode=8, moe_mode=4, update_norm_p=True, is_update=is_update)
                #stpd_images
                output_teacher = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=4, update_norm_p=False, is_update=is_update)
                fg_mask = generate_moe_mask_v4([tc_images], targets_, stride=1.0)[0]
                #loss_rec = nn.MSELoss()(tc_images, output_teacher['features_norm'])
                fg_weights = (fg_mask > 0.5).float().unsqueeze(1)
                bg_weights = 1 - fg_weights
                #print(output_teacher['features_norm'])
                
                loss_v = mse_loss(tc_images, output_teacher['features_norm'], fg_weights=fg_weights)

                loss_edge = edge_loss(tc_images, output_teacher['features_norm'], fg_weights=fg_weights)
                #print('---1:', tc_images.size(), stpd_images.size(), output_teacher['features_norm'].size())
                
                loss_ssim = self.render_loss(tc_images, output_teacher['features_norm'], fg_weights)
                loss_rec = 10 * loss_v + 0.1 * loss_ssim +  0.1 * loss_edge
                #print(loss_v, loss_ssim, loss_edge)
                loss_dict.update({'loss_rec': 1.0 * loss_rec})
            
            
            #################ahdr render###################
            elif mode_training == 10:
                
                with torch.no_grad():
                       #output_teacher = self.teacher(tc_images, img_metas, targets_, mode=8, moe_mode=0, update_norm_p=False, is_update=is_update)
                       fg_mask = generate_moe_mask_v4([tc_images], targets_, stride=1.0)[0]
                       fg_weights = (fg_mask > 0.5).float().unsqueeze(1)
                       bg_weights = 1 - fg_weights
                        
                #stpd_images
                #output_teacher_aug = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=7, update_norm_p=False, is_update=is_update)
                output_teacher_aug = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=7, \
                                                  moe_mark=moe_mark, update_norm_p=is_update, is_update=is_update)
                
                target = tc_images #output_teacher['features_norm']
                output = output_teacher_aug['features_norm']
                target = target * 0.5 + 0.5
                #output = output * 0.5 + 0.5
                #print(target.max(), target.min())
                
                #output = torch.log(1 + 5000 * output.cpu()) / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))
                #target = torch.log(1 + 5000 * target).cpu() / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))

                #loss_v = F.l1_loss(output, target)
                #print(loss_rec)
                #loss_rec = F.l1_loss(output, target)
                
                #rgb
                loss_v = (target - output) ** 2 / (output ** 2 + target ** 2 + 1e-5)
                loss_v_fg = (loss_v * fg_weights).sum() / (fg_weights.sum() + 1e-5)
                loss_v_bg = (loss_v * bg_weights).sum() / (bg_weights.sum() + 1e-5)
                loss_v = loss_v_fg + 0.0 * loss_v_bg
                
                #ssim
                loss_ssim_7 = self.render_loss_7(output, target, weights=fg_weights)
                loss_ssim_15 = self.render_loss_15(output, target, weights=fg_weights)
                loss_ssim_31 = self.render_loss_31(output, target, weights=fg_weights)
                loss_ssim_61 = self.render_loss_61(output, target, weights=fg_weights)
                #loss_ssim = (loss_ssim_7 + loss_ssim_15 + loss_ssim_31) / 3.0
                #output nan
                loss_ssim = (loss_ssim_7 + loss_ssim_15 + loss_ssim_31 + loss_ssim_61) / 4.0
                #loss_ssim = (loss_ssim_15 + loss_ssim_31 + loss_ssim_61) / 3.0
                #print(loss_ssim)
                
                #edge
                loss_e = edge_loss(output, target)
                #print(loss_v, loss_e)
                
                #smooth
                loss_m = tv_loss(output)
                
                ###
                loss_con = patch_consistency_loss(output)
                
                #402
                #loss_rec = loss_v + 0.1 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                
                #loss_rec = 1.0 * loss_v + 0.1 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                #print(loss_v, loss_ssim, loss_e, loss_m)
                
                #loss_rec = 0.1 * loss_v + 1.0 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m + 0.1 * loss_con
                
                #alb, x, 38.x
                #loss_rec = 1.0 * loss_v + 0.0 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m + 0.0 * loss_con
                
                loss_rec = 0.0 * loss_v + 1.0 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m + 0.01 * loss_con
                
                loss_dict.update({'loss_rec': 0.01 * loss_rec})
                
                
                ##################################
                '''
                loss_adv_true = self.image_gen_loss.gan(self.dis(target.detach()), 1.0, fg_weights)
                loss_adv_false = self.image_gen_loss.gan(self.dis(output.detach()), 0.0, fg_weights) 
                loss_gen = self.image_gen_loss(output, target, fg_weights)
                loss_rec = loss_gen + loss_adv_true + loss_adv_false
                #print(loss_rec)
                loss_dict.update({'loss_rec': 0.1 * loss_rec})
                '''
                ##################################
               
                loss_attn = 0.0
                
                for idx_attn in range(len(output_teacher_aug['attn'])):
                    x = output_teacher_aug['attn'][idx_attn]
                    y = F.interpolate(output_teacher_aug['attn_masks'], size=(x.size(-2), x.size(-1)), mode='bilinear')  
                    if y.size(1) > 1:
                        y = y[:, 0:1, :, :]
                    loss_attn_ = nll_loss_manual(x, y)
                    loss_attn += loss_attn_
                loss_dict.update({'loss_attn': 0.1 * loss_attn})
               
            elif mode_training == 11:
                
                with torch.no_grad():
                       output_teacher = self.teacher(tc_images, img_metas, targets_, mode=8, moe_mode=0, update_norm_p=False, is_update=is_update)
                       fg_mask = generate_moe_mask_v4([tc_images], targets_, stride=1.0)[0]
                       fg_weights = (fg_mask > 0.5).float().unsqueeze(1)
                       bg_weights = 1 - fg_weights
                        
                #stpd_images
                #output_teacher_aug = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=7, update_norm_p=False, is_update=is_update)
                output_teacher_aug = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=7, \
                                                  moe_mark=moe_mark, update_norm_p=False, is_update=is_update)
                
                target = output_teacher['features_norm']
                output = output_teacher_aug['features_norm']
                target = target * 0.5 + 0.5
                #output = output * 0.5 + 0.5
                #print(target.max(), target.min())
                
                #output = torch.log(1 + 5000 * output.cpu()) / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))
                #target = torch.log(1 + 5000 * target).cpu() / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))

                #loss_v = F.l1_loss(output, target)
                #print(loss_rec)
                #loss_rec = F.l1_loss(output, target)
                
                #rgb
                loss_v = (target - output) ** 2 / (output ** 2 + target ** 2 + 1e-5)
                loss_v_fg = (loss_v * fg_weights).sum() / (fg_weights.sum() + 1e-5)
                loss_v_bg = (loss_v * bg_weights).sum() / (bg_weights.sum() + 1e-5)
                loss_v = loss_v_fg + 0.0 * loss_v_bg
                
                #ssim
                loss_ssim_7 = self.render_loss_7(output, target, weights=fg_weights)
                loss_ssim_15 = self.render_loss_15(output, target, weights=fg_weights)
                loss_ssim_31 = self.render_loss_31(output, target, weights=fg_weights)
                loss_ssim_61 = self.render_loss_61(output, target, weights=fg_weights)
                #loss_ssim = (loss_ssim_7 + loss_ssim_15 + loss_ssim_31) / 3.0
                #output nan
                loss_ssim = (loss_ssim_7 + loss_ssim_15 + loss_ssim_31 + loss_ssim_61) / 4.0
                #loss_ssim = (loss_ssim_15 + loss_ssim_31 + loss_ssim_61) / 3.0
                #print(loss_ssim)
                
                #edge
                loss_e = edge_loss(output, target)
                #print(loss_v, loss_e)
                
                #smooth
                loss_m = tv_loss(output)
                
                #402
                #loss_rec = loss_v + 0.1 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                
                #loss_rec = 1.0 * loss_v + 0.1 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                #print(loss_v, loss_ssim, loss_e, loss_m)
                
                loss_rec = 1.0 * loss_v + 1.0 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                
                loss_dict.update({'loss_rec': 0.01 * loss_rec})
                

            elif mode_training == 12:
                
                with torch.no_grad():
                       output_teacher = self.teacher(tc_images, img_metas, targets_, mode=8, moe_mode=0, update_norm_p=False, is_update=is_update)
                       fg_mask = generate_moe_mask_v4([tc_images], targets_, stride=1.0)[0]
                       fg_weights = (fg_mask > 0.5).float().unsqueeze(1)
                       bg_weights = 1 - fg_weights
                        
                #stpd_images
                output_teacher_aug = self.teacher(stpd_images, img_metas, targets_, mode=8, moe_mode=7, \
                                                  moe_mark=moe_mark, update_norm_p=False, is_update=is_update)
                
                target = output_teacher['features_norm']
                output = output_teacher_aug['features_norm']
                target = target * 0.5 + 0.5
                #output = output * 0.5 + 0.5
                #print(target.max(), target.min())
                
                #output = torch.log(1 + 5000 * output.cpu()) / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))
                #target = torch.log(1 + 5000 * target).cpu() / torch.log(Variable(torch.from_numpy(np.array([1+5000])).float()))

                #loss_v = F.l1_loss(output, target)
                #print(loss_rec)
                #loss_rec = F.l1_loss(output, target)
                '''
                
                #rgb
                loss_v = (target - output) ** 2 / (output ** 2 + target ** 2 + 1e-5)
                #loss_v = loss_v.mean()
                loss_v_fg = (loss_v * fg_weights).sum() / (fg_weights.sum() + 1e-5)
                loss_v_bg = (loss_v * bg_weights).sum() / (bg_weights.sum() + 1e-5)
                loss_v = loss_v_fg + loss_v_bg
                
                
                loss_ssim = self.render_loss(output, target, weights=fg_weights)
                
                #edge
                loss_e = edge_loss(output, target)
                #print(loss_v, loss_e)
                
                #smooth
                loss_m = tv_loss(output)
                
                loss_rec = loss_v + 0.1 * loss_ssim + 0.0 * loss_e + 0.0 * loss_m
                #print(loss_v, loss_ssim, loss_e, loss_m)
                
                loss_dict.update({'loss_rec': 0.1 * loss_rec})
                '''
                
                #self.dis(target)
                
            return loss_dict, outputs_teacher
            

        else:
            self.use_moe_test = True
            self.use_moe_fusion_test = True

            if network_gated_mark_test == 0:
                outputs = self.eval_net(tc_images, img_metas, targets_, mode=1)
            elif network_gated_mark_test == 1:
                outputs = self.teacher(tc_images, img_metas, targets_, mode=1, moe_mode=moe_mode, moe_mark=moe_mark)
            else:
                outputs = self.student(tc_images, img_metas, targets_, mode=1)

            return outputs['dets_w']
    
    def generate_target(self, dets, results_parameters=None):
        #dets['masks'] = None
        ndets = []
        if results_parameters is None:
            for idx in range(len(dets)):
                #dets[idx]['masks'] = None
                ndets.append({'labels':dets[idx]['labels'].clone().detach(), 'boxes':dets[idx]['boxes'].clone().detach()})
        else:
            for idx_eval_head_num in range(len(results_parameters)):
                lndets = []
                #print('---s:', len(results_parameters), len(dets))
                for idx in range(len(dets[idx_eval_head_num])):
                    #dets[idx]['masks'] = None
                    lndets.append({'labels':dets[idx_eval_head_num][idx]['labels'].clone().detach(), 'boxes':dets[idx_eval_head_num][idx]['boxes'].clone().detach()})
                
                ndets.append(lndets)
        return ndets
    
    def tranformer_feats(self, feats_tc, feats_st, st_trans, cls_weights=None, txt_weights=None, type='ft', class_c=8, loss_txt_weight = [1.0],  region_roi_masks=None, scopes_sz=16, layer_id=0):
        nfeats = []
        
        B, C, H, W = feats_st.size()
        mseloss = torch.nn.MSELoss(reduction='none')
        '''
        avg_1_8 = nn.AvgPool2d((1,1), stride=7, padding=0)
        avg_5_8 = nn.AvgPool2d((5,5), stride=7, padding=2)
        avg_7_8 = nn.AvgPool2d((7,7), stride=7, padding=3)
        avg_9_8 = nn.AvgPool2d((9,9), stride=7, padding=4)
        avg_3_8 = nn.AvgPool2d((3,3), stride=7, padding=1)
        '''
        
        avg_1_8 = nn.AvgPool2d((1,1), stride=7, padding=0)
        avg_5_8 = nn.AvgPool2d((5,5), stride=7, padding=2)
        avg_7_8 = nn.AvgPool2d((5,5), stride=7, padding=2)
        avg_9_8 = nn.AvgPool2d((7,7), stride=7, padding=3)
        avg_3_8 = nn.AvgPool2d((3,3), stride=7, padding=1)
        
        loss_pixel_ldi = 0.0
        pixel_tc_feats = []
        pixel_st_feats = []
        pixel_clses = []
        for idx in range(len(st_trans)):
            st_tran = st_trans[idx]
            lfeats_tc = feats_tc[idx:idx+1]
            lfeats_st = feats_st[idx:idx+1]
            
            if cls_weights is not None:
                 lcls_weights = (cls_weights[idx:(idx+1)]+0.05).long()
            else:
                 lcls_weights = torch.ones_like(lfeats_tc[:,0,:,:]).float()
            
            if txt_weights is not None:
                 ltxt_weights = txt_weights[idx:(idx+1)].long()
            else:
                 ltxt_weights = torch.zeros_like(lfeats_tc[:,0,:,:]).long()
            
            if 'RVF' in st_tran.keys():
                lfeats_st = lfeats_st.flip([2])
                
            if 'RHF' in st_tran.keys():
                lfeats_st = lfeats_st.flip([3])
                
            #scale
            if 'RandomSized' in st_tran.keys():
                lh, lw = int(H / st_tran['RandomSized'][1]), int(W / st_tran['RandomSized'][0])
                lfeats_st = F.interpolate(lfeats_st, size=(lh, lw), mode='bilinear')
                
                ow, oh = self.images_pd.size(3), self.images_pd.size(2)
                ih, iw = int(oh / st_tran['RandomSized'][1]), int(ow / st_tran['RandomSized'][0])
                limages_pd = F.interpolate(self.images_pd[idx:idx+1], size=(ih, iw), mode='bilinear')
                
                
                if lh > H or lw > W:
                     pad_h = int((lh - H)/2.0)
                     pad_w = int((lw - W)/2.0)
                     if pad_h < 0:
                         pad_h = 0
                     if pad_w < 0:
                         pad_w = 0
                    
                     nlfeats_st = lfeats_st[:, :, pad_h:(pad_h+H), pad_w:(pad_w+W)]
                     nlfeats_tc = lfeats_tc
                     nlcls_weights = lcls_weights
                     nltxt_weights = ltxt_weights
                     
                     
                     pad_ih = int((ih - oh)/2.0)
                     pad_iw = int((iw - ow)/2.0)
                     if pad_ih < 0:
                         pad_ih = 0
                     if pad_iw < 0:
                         pad_iw = 0
                     limages_pd = limages_pd[:, :, pad_ih:(pad_ih+oh), pad_iw:(pad_iw+ow)]
                     
                      
                else:
                     pad_h =  int((H - lh)/2.0)
                     pad_w = int((W - lw)/2.0)
                     if pad_h < 0:
                          pad_h = 0
                     if pad_w < 0:
                          pad_w = 0
                     
                     nlfeats_tc = lfeats_tc[:, :, pad_h:(pad_h+lh), pad_w:(pad_w+lw)]
                     nlcls_weights = lcls_weights[:, pad_h:(pad_h+lh), pad_w:(pad_w+lw)]
                     nltxt_weights = ltxt_weights[:, pad_h:(pad_h+lh), pad_w:(pad_w+lw)]
                     nlfeats_st = lfeats_st
                     limages_pd = limages_pd

            else:
                nlfeats_tc = lfeats_tc
                nlfeats_st = lfeats_st
                nlcls_weights = lcls_weights
                nltxt_weights = ltxt_weights
                limages_pd = self.images_pd[idx:idx+1]
            
            if 'Translate' in st_tran.keys():
                if st_tran['Translate'][0] > st_tran['Translate'][1]:
                     Translate_mx = st_tran['Translate'][0]
                else:
                     Translate_mx = st_tran['Translate'][1]
                lscope = Translate_mx * 1.0 / scopes_sz
                #03_14: 1.0-52.5
                #03_15: 1.5-
                if lscope > 1.0:
                    im_weights = 0.0
                else:
                    im_weights = 1.0
            else:
                im_weights = 1.0
            
            #draw
            
            #print(nlcls_weights.min(), nlcls_weights.max())
            '''
            npos_weights1 = (nlcls_weights > 0.5).float()
            npos_weights2 = (nltxt_weights > 1.5).float()
            npos_weights3 = (nlcls_weights > 0.5).float() * (nltxt_weights > 1.5).float()
            lnpos_weights1 = F.interpolate(npos_weights1.unsqueeze(1), size=(limages_pd.size(2), limages_pd.size(3)), mode='bilinear',align_corners=False)
            lnpos_weights2 = F.interpolate(npos_weights2.unsqueeze(1), size=(limages_pd.size(2), limages_pd.size(3)), mode='bilinear',align_corners=False)
            lnpos_weights3 = F.interpolate(npos_weights3.unsqueeze(1), size=(limages_pd.size(2), limages_pd.size(3)), mode='bilinear',align_corners=False)
            #lim = self.images_pd[idx:idx+1]
            lim = limages_pd
            lim -= lim.min()
            lim0 = lim.mul(lnpos_weights1)
            lim1 = lim.mul(lnpos_weights2)
            lim2 = lim.mul(lnpos_weights3)
            
            lim0 = lim0[0].permute(1,2,0).contiguous()
            lim1 = lim1[0].permute(1,2,0).contiguous()
            lim2 = lim2[0].permute(1,2,0).contiguous()
            
            cv_im0 = lim0.cpu().detach().numpy()
            cv_im1 = lim1.cpu().detach().numpy()
            cv_im2 = lim2.cpu().detach().numpy()
            
            cv_im0 = np.array(cv_im0*255/2, np.int32)
            cv_im1 = np.array(cv_im1*255/2, np.int32)
            cv_im2 = np.array(cv_im2*255/2, np.int32)
            #print(cv_im.min(), cv_im.max())
            cv2.imwrite('./attn/attn_pd_'+str(self.index_iter) +'_0.jpg', cv_im0)
            cv2.imwrite('./attn/attn_pd_'+str(self.index_iter) +'_1.jpg', cv_im1)
            cv2.imwrite('./attn/attn_pd_'+str(self.index_iter) +'_2.jpg', cv_im2)
            #cv2.imwrite('./attention_test_tc.jpg', cv_im)
            self.index_iter +=1
            '''
            
            ###ld
            el_pixels_st = nlfeats_st# - avg_7_8(nlfeats_st)
            el_pixels_tc = nlfeats_tc# - avg_7_8(nlfeats_tc)
            
            #l2
            #print(el_pixels_st.size(), el_pixels_tc.size(), el_pixels_st[:,:, 1:-1, 1:-1].size())
            lloss = mseloss(el_pixels_st, el_pixels_tc).mean(dim=1)
            #dc
            klcls_weights = (nlcls_weights > 0.5).float()
            for idx_c in range(len(loss_txt_weight)):
                lmask = (nltxt_weights == idx_c).float()
                
                lmask_pos = lmask.mul(klcls_weights)
                lmask_neg = lmask.mul(1 - klcls_weights)
                llloss = lloss[:, 3:-3, 3:-3]
                lmask_pos = lmask_pos[:, 3:-3, 3:-3]
                lmask_neg = lmask_neg[:, 3:-3, 3:-3]

                lloss_l0 = (llloss.mul(lmask_pos).sum()).div(lmask_pos.sum()+1)
                lloss_l1 = (llloss.mul(lmask_neg).sum()).div(lmask_neg.sum()+1)
                
                lloss_lf = lloss_l0 + self.neg_weight * lloss_l1
                #lloss_lf = lloss_l0 + 0.02 * lloss_l1
                
                loss_pixel_ldi += im_weights * loss_txt_weight[idx_c] * lloss_lf
            
            ##hd
            if 'Translate' in st_tran.keys():
                mb, mc, mh, mw = nlfeats_tc.size()
                x0 = 0
                y0 = 0
                x1 = mw
                y1 = mh
                x10 = 0
                y10 = 0
                if st_tran['Translate'][2] < 0:
                     lx = int(st_tran['Translate'][2] / scopes_sz)
                     x1 = x1 + lx
                     x10 = -lx
                else:
                     lx = int(st_tran['Translate'][2] / scopes_sz)
                     x0 = x0 + lx
                     
                if st_tran['Translate'][3] < 0:
                     ly = int(st_tran['Translate'][3] / scopes_sz)
                     y1 = y1 + ly
                     y10 = -ly
                else:
                     ly = int(st_tran['Translate'][3] / scopes_sz)
                     y0 = y0 + ly
                
                mlfeats_tc = nlfeats_tc[:,:, y0:y1, x0:x1]
                mlfeats_st = nlfeats_st[:,:, y10:y10+(y1-y0), x10:x10+(x1-x0)]
                mlcls_weights = nlcls_weights[:, y0:y1, x0:x1]
                mltxt_weights = nltxt_weights[:, y0:y1, x0:x1]
            else:
                mlfeats_tc = nlfeats_tc
                mlfeats_st = nlfeats_st
                mlcls_weights = nlcls_weights
                mltxt_weights = nltxt_weights
            
            label_cls_maps = torch.zeros((mlcls_weights.size(0), class_c, mlcls_weights.size(1), mlcls_weights.size(2))).to(mlcls_weights.device).scatter_(1, mlcls_weights.unsqueeze(1), 1)
            
            label_txt_maps = torch.zeros((mlcls_weights.size(0), len(loss_txt_weight), mltxt_weights.size(1), mltxt_weights.size(2))).to(mltxt_weights.device).scatter_(1, mltxt_weights.unsqueeze(1), 1)
            
            #print(label_cls_maps.size(), label_txt_maps.size())
            #obtain vital pixel
            glcls_weights = avg_5_8(label_cls_maps)
            glcls_weights_v, glcls_weights_i = torch.topk(glcls_weights, 2, dim=1)
            glcls_weights_m0 = (glcls_weights_i[:,0] == 0).float()
            glcls_weights_m1 = (glcls_weights_v[:,1] > 0.05).float()
            glcls_weights_m2 = glcls_weights_m0.mul(glcls_weights_m1)
            
            glcls_weights_i = glcls_weights_i.float()
            glcls_weights_id = glcls_weights_i[:,0].mul(1 - glcls_weights_m2) + glcls_weights_i[:,1].mul(glcls_weights_m2)
            glcls_weights_id = (glcls_weights_id + 0.1).long()
            
            glcls_weights7 = avg_7_8(label_cls_maps) * 25
            glcls_weights9 = avg_9_8(label_cls_maps) * 49
            glcls_weights3 = avg_3_8(label_cls_maps) * 9
            
            glcls_weights_roi0 = (glcls_weights9 - glcls_weights7) < 0.5
            #glcls_weights_roi1 = (glcls_weights7 - glcls_weights3) > 1.0
            glcls_weights_roi1 = glcls_weights3 > 5
            glcls_weights_roi = glcls_weights_roi0 & glcls_weights_roi1
            glcls_weights_sroi = torch.gather(glcls_weights_roi, 1, glcls_weights_id.unsqueeze(1)).view(-1)
            
            
            gltxt_weights = avg_3_8(label_txt_maps)
            gltxt_weights_i = gltxt_weights[:,len(loss_txt_weight) -1].view(-1)
            glcls_weights_id = glcls_weights_id.view(-1)
            
            gel_pixels_tc = avg_1_8(mlfeats_tc).permute(0,2,3,1).contiguous().view(-1, C)
            gel_pixels_st = avg_1_8(mlfeats_st).permute(0,2,3,1).contiguous().view(-1, C)
            
            gltxt_weights_mask = gltxt_weights_i > 0.1
            fltxt_weights_mask = glcls_weights_sroi | ((glcls_weights_id == 0) & gltxt_weights_mask)
            
            flcls_weights = glcls_weights_id[fltxt_weights_mask]
            fel_pixels_st = gel_pixels_st[fltxt_weights_mask,:]
            fel_pixels_tc = gel_pixels_tc[fltxt_weights_mask,:]
            
            pixel_tc_feats.append(fel_pixels_tc)
            pixel_st_feats.append(fel_pixels_st)
            pixel_clses.append(flcls_weights)
            
        pixel_tc_feats = torch.cat(pixel_tc_feats,dim=0)
        pixel_st_feats = torch.cat(pixel_st_feats,dim=0)
        pixel_clses = torch.cat(pixel_clses,dim=0)
        
        loss_pixel_id = self.matrix_pixel_loss_v2(pixel_tc_feats, pixel_st_feats, pixel_clses, class_c=class_c, layer_id=layer_id)
        if loss_pixel_id is None:
              loss_pixel_id = 0.0 * feats_st.mean()
        
        return loss_pixel_ldi / B, loss_pixel_id
    
    def draw_proposals(self, sttc_images, sttc_proposals, stpd_images, stpd_proposals):
        self.global_weight += 1
        if self.global_weight < 10:
            for idx in range(len(stpd_proposals)):
                  proposal_pd = stpd_proposals[idx].clone().detach()
                  proposal_tc = sttc_proposals[idx].clone().detach()
                  
                  lim = sttc_images[idx].permute(1,2,0).contiguous()
                  lim -= lim.min()
                  cv_im = lim.cpu().detach().numpy()
                  cv_im = np.array(cv_im*255, np.int32)
                  
                  mbbs = proposal_tc.cpu().detach().numpy()
                  #print(mbbs.shape)
                  for ii in range(mbbs.shape[0]):
                      cv2.rectangle(cv_im, (int(mbbs[ii,0]), int(mbbs[ii,1])), (int(mbbs[ii,2]), int(mbbs[ii,3])), (0,0,255), 2)
                  
                  cv2.imwrite('./proposals_tc_'+str(self.global_weight)+'.jpg', cv_im)
                      
                      
                  lim = stpd_images[idx].permute(1,2,0).contiguous()
                  lim -= lim.min()
                  cv_im = lim.cpu().detach().numpy()
                  cv_im = np.array(cv_im*255, np.int32)
                  
                  mbbs = proposal_pd.cpu().detach().numpy()
                  for ii in range(mbbs.shape[0]):
                      cv2.rectangle(cv_im, (int(mbbs[ii,0]), int(mbbs[ii,1])), (int(mbbs[ii,2]), int(mbbs[ii,3])), (0,0,255), 2)
                  
                  #print('-----00:',lim.size())
                  cv2.imwrite('./proposals_pd'+str(self.global_weight)+'.jpg', cv_im)
    

    def tranformer_proposals(self, stpd_images, proposals, st_trans):
        proposaln = []
        for idx in range(len(proposals)):
            proposal = proposals[idx].clone().detach()
            st_tran = st_trans[idx]
            
            bbs = proposal
            #print(bbs)
            min_value = 10
            if 'Translate' in st_tran.keys():
                base_ = 0.5
                #ld_translate_x = random.random() * (1 - base_) + base_
                #ld_translate_y = random.random() * (1 - base_) + base_
                #ld_translate_x *= st_tran['Translate'][2]
                #ld_translate_y *= st_tran['Translate'][3]
                
                bbs[:, 0] -= st_tran['Translate'][2]
                bbs[:, 1] -= st_tran['Translate'][3]
                bbs[:, 2] -= st_tran['Translate'][2]
                bbs[:, 3] -= st_tran['Translate'][3]
                
                ww = bbs[:, 2] - bbs[:, 0]
                hh = bbs[:, 3] - bbs[:, 1]
                
                ldist_w = random.random() * 0.4 * ww
                if random.random() > 0.5:
                    ldist_w *= -1
                   
                ldist_h = random.random() * 0.4 * hh
                if random.random() > 0.5:
                    ldist_h *= -1
                    
                bbs[:, 0] += ldist_w
                bbs[:, 1] += ldist_h
                bbs[:, 2] += ldist_w
                bbs[:, 3] += ldist_h
                 
            if 'RandomSized' in st_tran.keys():
                 bbs[:, 0] *= st_tran['RandomSized'][0]
                 bbs[:, 1] *= st_tran['RandomSized'][1]
                 bbs[:, 2] *= st_tran['RandomSized'][0]
                 bbs[:, 3] *= st_tran['RandomSized'][1]
            
            if 'CenterCrop' in st_tran.keys():
                 x00 = bbs[:, 0] - st_tran['CenterCrop'][0]
                 y00 = bbs[:, 1] - st_tran['CenterCrop'][1]
                 x01 = bbs[:, 2] - st_tran['CenterCrop'][0]
                 y01 = bbs[:, 3] - st_tran['CenterCrop'][1]
                 
                 x0_mask = x00<0.0
                 y0_mask = y00<0.0
                 x00[x0_mask] = 0.0
                 y00[y0_mask] = 0.0
                 
                 
                 #x1_mask = (x01<0.0).float()
                 #y1_mask = (y01<0.0).float()
                 x01[x01<min_value] = min_value
                 y01[y01<min_value] = min_value
                 
                 #x00 = x00.mul(1-x1_mask) - x1_mask * 17
                 #y00 = y00.mul(1-y1_mask) - y1_mask * 17
                 
                 x00[x00>=st_tran['CenterCrop'][4]-min_value] = st_tran['CenterCrop'][4] - min_value
                 y00[y00>=st_tran['CenterCrop'][5]-min_value] = st_tran['CenterCrop'][5] - min_value
                 
                 x01[x01>=st_tran['CenterCrop'][4]] = st_tran['CenterCrop'][4]-1
                 y01[y01>=st_tran['CenterCrop'][5]] = st_tran['CenterCrop'][5] - 1
                 
                 bbs = torch.stack((x00, y00, x01, y01), dim=1)
            
            if 'RandomCrop' in st_tran.keys():
                x00 = bbs[:, 0] - st_tran['RandomCrop'][0]
                y00 = bbs[:, 1] - st_tran['RandomCrop'][1]
                x01 = bbs[:, 2] - st_tran['RandomCrop'][0]
                y01 = bbs[:, 3] - st_tran['RandomCrop'][1]
                
                mask0 = (x01 > 10) & (y01 > 10)
                
                x10 = st_tran['RandomCrop'][4] - x00
                y10 = st_tran['RandomCrop'][5] - y00
                x11 = st_tran['RandomCrop'][4] - x01
                y11 = st_tran['RandomCrop'][5] - y01
                
                mask1 = (x10 > 10) & (y10 > 10)
                
                final_mask = mask0 & mask1
                nbbs = torch.stack((x00, y00, x01, y01), dim=1)
                bbs = nbbs[final_mask, :]
                
                im_bbs = torch.zeros_like(bbs)
                im_bbs[:,0] = 0
                im_bbs[:,1] = 0
                im_bbs[:,2] = st_tran['RandomCrop'][4]
                im_bbs[:,3] = st_tran['RandomCrop'][5]
                
                ##gt iou
                gt_iou_ww = bbs[:,2] - bbs[:,0]
                gt_iou_hh = bbs[:,3] - bbs[:,1]
                gt_iou_ww[gt_iou_ww<0] = 0
                gt_iou_hh[gt_iou_hh<0] = 0
                gt_gl_areas = gt_iou_ww.mul(gt_iou_hh)
                
                gt_com_x0= torch.where((bbs[:, 0] - im_bbs[:, 0])>0, bbs[:, 0], im_bbs[:, 0])
                gt_com_x1 = torch.where((bbs[:, 2] - im_bbs[:, 2])<0, bbs[:, 2], im_bbs[:, 2])
                
                gt_com_y0= torch.where((bbs[:, 1] - im_bbs[:, 1])>0, bbs[:, 1], im_bbs[:, 1])
                gt_com_y1 = torch.where((bbs[:, 3] - im_bbs[:, 3])<0, bbs[:, 3], im_bbs[:, 3])
                
                
                gt_com_ww = gt_com_x1 - gt_com_x0
                gt_com_hh = gt_com_y1 - gt_com_y0
                gt_com_areas = gt_com_ww.mul(gt_com_hh)
                gt_iou = gt_com_areas.div(gt_gl_areas + 1e-5)
                iou_mask = gt_iou > 0.6
                
                bbs = bbs[iou_mask,:]
                
                
                bb2 = bbs[:, 2]
                bb3 = bbs[:, 3]
                bb2[bb2>=st_tran['RandomCrop'][4]] = st_tran['RandomCrop'][4] - 1
                bb3[bb3>=st_tran['RandomCrop'][5]] = st_tran['RandomCrop'][5] - 1
                bbs[:, 2] = bb2
                bbs[:, 3] = bb3
                bbs[bbs<0] = 0.0
                
                sww = bbs[:, 2] - bbs[:, 0]
                shh = bbs[:, 3] - bbs[:, 1]
                
                mask2 = (sww > 10) & (sww < 0.75 * st_tran['RandomCrop'][4])
                mask3 = (shh > 10) & (shh < 0.75 * st_tran['RandomCrop'][5])
                sz_mask = mask2 & mask3
                bbs = bbs[sz_mask,:]
            
            if 'RHF' in st_tran.keys():
                x0 = st_tran['RHF'][0] - bbs[:, 2]
                x1 = st_tran['RHF'][0] - bbs[:, 0]
                bbs[:, 0] = x0
                bbs[:, 2] = x1
            
            if 'RVF' in st_tran.keys():
                y0 = st_tran['RVF'][1] - bbs[:, 3]
                y1 = st_tran['RVF'][1] - bbs[:, 1]
                bbs[:, 1] = y0
                bbs[:, 3] = y1
            
            if len(bbs.size()) == 2 and bbs.size(0)>0:
                proposaln.append(bbs.clone().detach())
            
            
        return proposaln
    
    
    def tranformer_target(self, tc_images, st_images, img_metas, targets_, st_trans, targets_bb=None, vis=False):
        targetn_ = []
        stn_images = []
        nimg_metas = []
        sc_masks = []
        for idx in range(len(targets_)):
            target_ = targets_[idx]
            st_tran = st_trans[idx]
            #print(target_['labels'].size(0))

            if target_['labels'].size(0) == 0:
                continue
            
            bbs = target_['boxes'].clone().detach()
            lls = target_['labels'].clone().detach()
            image_box = torch.ones_like(bbs[0])
            image_box[0] = 0
            image_box[1] = 0
            image_box[2] = tc_images.size(-1)
            image_box[3] = tc_images.size(-2)
            
            min_wh = 5
            if 'RandomSized' in st_tran.keys():
                 bbs[:, 0] *= st_tran['RandomSized'][0]
                 bbs[:, 1] *= st_tran['RandomSized'][1]
                 bbs[:, 2] *= st_tran['RandomSized'][0]
                 bbs[:, 3] *= st_tran['RandomSized'][1]
                
                 image_box[0] *= st_tran['RandomSized'][0]
                 image_box[1] *= st_tran['RandomSized'][1]
                 image_box[2] *= st_tran['RandomSized'][0]
                 image_box[3] *= st_tran['RandomSized'][1]
            
            if 'CenterCrop' in st_tran.keys():
                 #
                 image_box[0] = image_box[0] - st_tran['CenterCrop'][0]
                 image_box[1] = image_box[1] - st_tran['CenterCrop'][1]
                 image_box[2] = image_box[2] - st_tran['CenterCrop'][0]
                 image_box[3] = image_box[3] - st_tran['CenterCrop'][1]
                 if image_box[0] < 0:
                    image_box[0] = 0
                
                 if image_box[1] < 0:
                    image_box[1] = 0
                    
                 if image_box[2] >= st_tran['CenterCrop'][4]:
                    image_box[2] = st_tran['CenterCrop'][4]
                 
                 if image_box[3] >= st_tran['CenterCrop'][5]:
                    image_box[3] = st_tran['CenterCrop'][5]
                           
                 #
                 x00 = bbs[:, 0] - st_tran['CenterCrop'][0]
                 y00 = bbs[:, 1] - st_tran['CenterCrop'][1]
                 x01 = bbs[:, 2] - st_tran['CenterCrop'][0]
                 y01 = bbs[:, 3] - st_tran['CenterCrop'][1]
                 
                 mask0 = (x01 > min_wh) & (y01 > min_wh)
                 
                 x10 = st_tran['CenterCrop'][4] - x00
                 y10 = st_tran['CenterCrop'][5] - y00
                 x11 = st_tran['CenterCrop'][4] - x01
                 y11 = st_tran['CenterCrop'][5] - y01
                 
                 mask1 = (x10 > min_wh) & (y10 > min_wh)
                 
                 final_mask = mask0 & mask1
                 nbbs = torch.stack((x00, y00, x01, y01), dim=1)
                 bbs = nbbs[final_mask, :]
                 lls = lls[final_mask]
                 
                 im_bbs = torch.zeros_like(bbs)
                 im_bbs[:,0] = 0
                 im_bbs[:,1] = 0
                 im_bbs[:,2] = st_tran['CenterCrop'][4]
                 im_bbs[:,3] = st_tran['CenterCrop'][5]
                 
                 ##gt iou
                 gt_iou_ww = bbs[:,2] - bbs[:,0]
                 gt_iou_hh = bbs[:,3] - bbs[:,1]
                 gt_iou_ww[gt_iou_ww<0] = 0
                 gt_iou_hh[gt_iou_hh<0] = 0
                 gt_gl_areas = gt_iou_ww.mul(gt_iou_hh)
                 
                 gt_com_x0= torch.where((bbs[:, 0] - im_bbs[:, 0])>0, bbs[:, 0], im_bbs[:, 0])
                 gt_com_x1 = torch.where((bbs[:, 2] - im_bbs[:, 2])<0, bbs[:, 2], im_bbs[:, 2])
                 
                 gt_com_y0= torch.where((bbs[:, 1] - im_bbs[:, 1])>0, bbs[:, 1], im_bbs[:, 1])
                 gt_com_y1 = torch.where((bbs[:, 3] - im_bbs[:, 3])<0, bbs[:, 3], im_bbs[:, 3])
                 
                 
                 gt_com_ww = gt_com_x1 - gt_com_x0
                 gt_com_hh = gt_com_y1 - gt_com_y0
                 gt_com_areas = gt_com_ww.mul(gt_com_hh)
                 gt_iou = gt_com_areas.div(gt_gl_areas + 1e-5)
                 iou_mask = gt_iou > 0.6
                 
                 bbs = bbs[iou_mask,:]
                 lls = lls[iou_mask]
                 
                 
                 bb2 = bbs[:, 2]
                 bb3 = bbs[:, 3]
                 bb2[bb2>=st_tran['CenterCrop'][4]] = st_tran['CenterCrop'][4] - 1
                 bb3[bb3>=st_tran['CenterCrop'][5]] = st_tran['CenterCrop'][5] - 1
                 bbs[:, 2] = bb2
                 bbs[:, 3] = bb3
                 bbs[bbs<0] = 0.0
                 
                 sww = bbs[:, 2] - bbs[:, 0]
                 shh = bbs[:, 3] - bbs[:, 1]
                 
                 mask2 = (sww > min_wh) & (sww < 0.8 * st_tran['CenterCrop'][4])
                 mask3 = (shh > min_wh) & (shh < 0.8 * st_tran['CenterCrop'][5])
                 sz_mask = mask2 & mask3
                 bbs = bbs[sz_mask,:]
                 lls = lls[sz_mask]
            
            if 'RandomCrop' in st_tran.keys():
                x00 = bbs[:, 0] - st_tran['RandomCrop'][0]
                y00 = bbs[:, 1] - st_tran['RandomCrop'][1]
                x01 = bbs[:, 2] - st_tran['RandomCrop'][0]
                y01 = bbs[:, 3] - st_tran['RandomCrop'][1]
                
                mask0 = (x01 > 10) & (y01 > 10)
                
                x10 = st_tran['RandomCrop'][4] - x00
                y10 = st_tran['RandomCrop'][5] - y00
                x11 = st_tran['RandomCrop'][4] - x01
                y11 = st_tran['RandomCrop'][5] - y01
                
                mask1 = (x10 > 10) & (y10 > 10)
                
                final_mask = mask0 & mask1
                nbbs = torch.stack((x00, y00, x01, y01), dim=1)
                bbs = nbbs[final_mask, :]
                lls = lls[final_mask]
                
                im_bbs = torch.zeros_like(bbs)
                im_bbs[:,0] = 0
                im_bbs[:,1] = 0
                im_bbs[:,2] = st_tran['RandomCrop'][4]
                im_bbs[:,3] = st_tran['RandomCrop'][5]
                
                ##gt iou
                gt_iou_ww = bbs[:,2] - bbs[:,0]
                gt_iou_hh = bbs[:,3] - bbs[:,1]
                gt_iou_ww[gt_iou_ww<0] = 0
                gt_iou_hh[gt_iou_hh<0] = 0
                gt_gl_areas = gt_iou_ww.mul(gt_iou_hh)
                
                gt_com_x0= torch.where((bbs[:, 0] - im_bbs[:, 0])>0, bbs[:, 0], im_bbs[:, 0])
                gt_com_x1 = torch.where((bbs[:, 2] - im_bbs[:, 2])<0, bbs[:, 2], im_bbs[:, 2])
                
                gt_com_y0= torch.where((bbs[:, 1] - im_bbs[:, 1])>0, bbs[:, 1], im_bbs[:, 1])
                gt_com_y1 = torch.where((bbs[:, 3] - im_bbs[:, 3])<0, bbs[:, 3], im_bbs[:, 3])
                
                
                gt_com_ww = gt_com_x1 - gt_com_x0
                gt_com_hh = gt_com_y1 - gt_com_y0
                gt_com_areas = gt_com_ww.mul(gt_com_hh)
                gt_iou = gt_com_areas.div(gt_gl_areas + 1e-5)
                iou_mask = gt_iou > 0.6
                
                bbs = bbs[iou_mask,:]
                lls = lls[iou_mask]
                
                
                bb2 = bbs[:, 2]
                bb3 = bbs[:, 3]
                bb2[bb2>=st_tran['RandomCrop'][4]] = st_tran['RandomCrop'][4] - 1
                bb3[bb3>=st_tran['RandomCrop'][5]] = st_tran['RandomCrop'][5] - 1
                bbs[:, 2] = bb2
                bbs[:, 3] = bb3
                bbs[bbs<0] = 0.0
                
                sww = bbs[:, 2] - bbs[:, 0]
                shh = bbs[:, 3] - bbs[:, 1]
                
                mask2 = (sww > 10) & (sww < 0.75 * st_tran['RandomCrop'][4])
                mask3 = (shh > 10) & (shh < 0.75 * st_tran['RandomCrop'][5])
                sz_mask = mask2 & mask3
                bbs = bbs[sz_mask,:]
                lls = lls[sz_mask]
            
            if 'RHF' in st_tran.keys():
                x0 = st_tran['RHF'][0] - bbs[:, 2]
                x1 = st_tran['RHF'][0] - bbs[:, 0]
                bbs[:, 0] = x0
                bbs[:, 2] = x1
                
            
            if 'RVF' in st_tran.keys():
                y0 = st_tran['RVF'][1] - bbs[:, 3]
                y1 = st_tran['RVF'][1] - bbs[:, 1]
                bbs[:, 1] = y0
                bbs[:, 3] = y1
            
            im_mask = torch.zeros_like(tc_images[idx,0])
            im_mask[int(image_box[1]):int(image_box[3]), int(image_box[0]):int(image_box[2])] = 255
            sc_masks.append(im_mask)
            
            if len(bbs.size()) == 2 and bbs.size(0) > 0:
               targetn_.append({'boxes':bbs, 'labels': lls})
               stn_images.append(st_images[idx])
               nimg_metas.append(img_metas[idx])
               if vis:#'RHF' in st_tran.keys():
                   #st_images[idx](
                   lim = st_images[idx].permute(1,2,0).contiguous()
                   lim -= lim.min()
                   cv_im = lim.cpu().detach().numpy()
                   cv_im = np.array(cv_im*255, np.int32)
                   
                   mbbs = bbs.cpu().detach().numpy()
                   for ii in range(bbs.size(0)):
                       cv2.rectangle(cv_im, (int(mbbs[ii,0]), int(mbbs[ii,1])), (int(mbbs[ii,2]), int(mbbs[ii,3])), (0,0,255), 2)
                   
                   #print('-----00:',lim.size())
                   cv2.imwrite('./test/'+str(idx)+'.jpg', cv_im)
                   cv2.imwrite('./test/'+str(idx)+'_mask.jpg', im_mask.cpu().detach().numpy())
            elif target_['labels'].size(0) > 0:
                #print(target_['labels'].size(0), target_['labels'])
                #print({'boxes':bbs, 'labels': lls})
                targetn_.append({'boxes':target_['boxes'], 'labels': target_['labels']})
                stn_images.append(tc_images[idx])
                nimg_metas.append(img_metas[idx])
            
               
        
        if len(stn_images) > 0:
            stn_images = torch.stack(stn_images, dim=0)
            sc_masks = torch.stack(sc_masks, dim=0)
            return stn_images, nimg_metas, targetn_, sc_masks
        else:
            return None, None, None
    
    def select_stands(self, x_naug, x_aug):
        bn, bd, bh, bw = x_naug[0].size()
        x_naug_os = torch.stack(x_naug, dim=1)
        x_aug_os = torch.stack(x_aug, dim=1)
        pool = nn.AdaptiveAvgPool2d((7, 7))
        x_naug = pool(x_naug_os.view(-1, bd, bh, bw))
        x_aug = pool(x_aug_os.view(-1, bd, bh, bw))
        x_naug = x_naug.view(bn, -1, bd, 7, 7)
        x_aug = x_aug.view(bn, -1, bd, 7, 7)

        error_x = (x_naug[:, :, None] - x_aug[:, None]) ** 2
        error_x = error_x.mean(dim=(3,4,5))

        #no aug
        error_x0 = error_x.min(dim=2)[0]
        x_naug_mask = (error_x0 - error_x0.min(dim=1,keepdim=True)[0] <= 0).float()
        x_naug_mask = x_naug_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x_naugf = (x_naug_os * x_naug_mask).sum(dim=1)  / x_naug_mask.sum(dim=1)

        #aug
        error_x1 = error_x.permute(0,2,1).min(dim=2)[0]
        x_aug_mask = (error_x1 - error_x1.min(dim=1,keepdim=True)[0] <= 0).float()
        x_aug_mask = x_aug_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x_augf = (x_aug_os * x_aug_mask).sum(dim=1)  / x_aug_mask.sum(dim=1)

        return x_naugf, x_augf
    
    def select_stands_v2(self, x_naug, x_aug, eps=1e-20):
        bn, bd, bh, bw = x_naug[0].size()
        bm = len(x_naug)
        x_naug_os = torch.stack(x_naug, dim=1) #N, M, C, H, W
        x_aug_os = torch.stack(x_aug, dim=1) #N, M, C, H, W
        
        '''
        dist_v = torch.pow(x_naug_os - x_aug_os, 2).mean(dim=2) #N, M, H, W
        pool = nn.AdaptiveAvgPool2d((2, 5))
        dist_v = pool(dist_v) #N, M, H, W
        dist_v_loss = dist_v.view(bn, bm, -1) #N, M, HxW
        dist_v_mat = dist_v_loss[:, :, :, None] - dist_v_loss[:, :, None, :]
        '''
        
        pool = nn.AdaptiveAvgPool2d((2, 5))
        x_naug_p = pool(x_naug_os.view(-1, bd, bh, bw))
        x_aug_p = pool(x_aug_os.view(-1, bd, bh, bw))
        x_naug_p = x_naug_p.view(bn, bm, bd, -1).permute(0,1,3,2)
        x_aug_p = x_aug_p.view(bn, bm, bd, -1).permute(0,1,3,2)

        dist_v_mat = torch.pow(x_naug_p[:, :, :, None] - x_aug_p[:, :, None], 2).mean(dim=4) #N, M, HxW, HxW


        #compute loss
        PATCH_N = dist_v_mat.size(-1)
        dist_v_mat_z_mask = torch.eye(PATCH_N, PATCH_N).to(x_naug_os.device)
        dist_v_mat_z_mask = dist_v_mat_z_mask.view(1, 1, PATCH_N, PATCH_N)
        dist_v_mat_z_mask = dist_v_mat_z_mask.expand(bn, bm, PATCH_N, PATCH_N)

        dist_v_mat_z = (dist_v_mat * dist_v_mat_z_mask).sum(dim=3)
        dist_v_mat_m = dist_v_mat.sum(dim=3)
        contrast_loss = -torch.log(1 - dist_v_mat_z / (dist_v_mat_m + eps))
        contrast_loss = contrast_loss.mean()

        #select
        con_mat = dist_v_mat_z / (dist_v_mat_m + eps) #N, M, HxW
        con_mat = con_mat.sum(dim=2)
        con_mat_v, con_mat_i = con_mat.min(dim=1) #N
        
        con_mat_i = con_mat_i.view(bn, 1, 1, 1, 1).expand(bn, 1, bd, bh, bw)
        x_naugf = torch.gather(x_naug_os, 1, con_mat_i)
        x_augf = torch.gather(x_aug_os, 1, con_mat_i)
   

        return  x_naugf, x_augf, contrast_loss


        
    
    def write_img(self, tc_images, img_metas, targets_):
        for idx in range(len(targets_)):
            target_ = targets_[idx]
            
            bbs = target_['boxes'].clone().detach()
            lls = target_['labels'].clone().detach()
            
            #if len(bbs.size()) == 2 and bbs.size(0) > 0:
            if 1:
               lim = tc_images[idx].permute(1,2,0).contiguous()
               lim -= lim.min()
               cv_im = lim.cpu().detach().numpy()
               cv_im = np.array(cv_im*255, np.int32)

               mbbs = bbs.cpu().detach().numpy()
               for ii in range(bbs.size(0)):
                   cv2.rectangle(cv_im, (int(mbbs[ii,0]), int(mbbs[ii,1])), (int(mbbs[ii,2]), int(mbbs[ii,3])), (0,0,255), 2)

               cv2.imwrite('./test_img/'+str(idx)+'.jpg', cv_im)
    
    def tranformer_target2(self, st_images, img_metas, targets_, vis=False, results_parameters=None):
        targetn_ = []
        if results_parameters is None:
            for idx in range(len(targets_)):
                target_ = targets_[idx]

                if target_['labels'].size(0) == 0:
                    targetn_.append(None)
                    continue
                
                bbs = target_['boxes'].clone().detach()
                lls = target_['labels'].clone().detach()
                
                if len(bbs.size()) == 2 and bbs.size(0) > 0:
                    targetn_.append({'boxes':bbs, 'labels': lls})
                
                if vis:#'RHF' in st_tran.keys():
                    lim = st_images[idx].permute(1,2,0).contiguous()
                    lim -= lim.min()
                    cv_im = lim.cpu().detach().numpy()
                    cv_im = np.array(cv_im*255, np.int32)
                    
                    mbbs = bbs.cpu().detach().numpy()
                    for ii in range(bbs.size(0)):
                        cv2.rectangle(cv_im, (int(mbbs[ii,0]), int(mbbs[ii,1])), (int(mbbs[ii,2]), int(mbbs[ii,3])), (0,0,255), 2)
                    
                    #print('-----00:',lim.size())
                    cv2.imwrite('./test1/'+str(idx)+'.jpg', cv_im)
        else:
            for idx_num_iter in range(len(results_parameters)):
                ltargetn_ = []
                for idx in range(len(targets_[idx_num_iter])):
                    target_ = targets_[idx_num_iter][idx]
                    
                    if target_['labels'].size(0) == 0:
                        ltargetn_.append(None)
                        continue
                    
                    bbs = target_['boxes'].clone().detach()
                    lls = target_['labels'].clone().detach()
                    
                    if len(bbs.size()) == 2 and bbs.size(0) > 0:
                        ltargetn_.append({'boxes':bbs, 'labels': lls})
                    
                
                targetn_.append(ltargetn_)
               
        
        return st_images, img_metas, targetn_

        
    def update_teacher(self, NET_MOMENTUM=None):
        if NET_MOMENTUM is None:
            NET_MOMENTUM = self.NET_MOMENTUM
            
        #for param_diff, param_mn in zip(self.student.parameters(), self.teacher.parameters()):
        #    param_mn.data = param_mn.data.clone().detach() * NET_MOMENTUM + param_diff.data.clone().detach() * (1. - NET_MOMENTUM)
        
        for param_diff, param_mn in zip(self.student.backbone.parameters(), self.teacher.backbone.parameters()):
            param_mn.data = param_mn.data.clone().detach() * NET_MOMENTUM + param_diff.data.clone().detach() * (1. - NET_MOMENTUM)
        
        for param_diff, param_mn in zip(self.student.rpn.parameters(), self.teacher.rpn.parameters()):
            param_mn.data = param_mn.data.clone().detach() * NET_MOMENTUM + param_diff.data.clone().detach() * (1. - NET_MOMENTUM)
        
        for param_diff, param_mn in zip(self.student.box_head.parameters(), self.teacher.box_head.parameters()):
            param_mn.data = param_mn.data.clone().detach() * NET_MOMENTUM + param_diff.data.clone().detach() * (1. - NET_MOMENTUM)
        
        return
    
    
    def update_student(self, NET_MOMENTUM=None):
        if NET_MOMENTUM is None:
            NET_MOMENTUM = self.NET_MOMENTUM
            
        for param_diff, param_mn in zip(self.teacher.parameters(), self.student.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        '''

        for param_diff, param_mn in zip(self.teacher.backbone.parameters(), self.eval_net.backbone.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.rpn.parameters(), self.eval_net.rpn.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.box_head.parameters(), self.eval_net.box_head.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.box_head.parameters(), self.eval_net.eval_head.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        
        if self.use_eval_head:
            print('----init conv memory')
            self.eval_net.eval_head.box_predictor.init_memory_conv()
        '''

        return
    
    def update_eval(self, NET_MOMENTUM=None):
        if NET_MOMENTUM is None:
            NET_MOMENTUM = self.NET_MOMENTUM
            
        for param_diff, param_mn in zip(self.teacher.backbone.parameters(), self.eval_net.backbone.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.rpn.parameters(), self.eval_net.rpn.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.box_head.parameters(), self.eval_net.box_head.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
            
        for param_diff, param_mn in zip(self.teacher.box_head.parameters(), self.eval_net.eval_train_head.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
            
        
        if self.use_eval_head:
            print('----init conv memory')
            self.eval_net.eval_train_head.box_predictor.init_memory_conv()
            #self.teacher.eval_eval_head.box_predictor.init_memory_conv()
        

        return
    
    def update_eval_head(self, NET_MOMENTUM=None):
        if NET_MOMENTUM is None:
            NET_MOMENTUM = self.NET_MOMENTUM
        
        for param_diff, param_mn in zip(self.teacher.eval_train_head.box_predictor.parameters(), self.teacher.eval_eval_head.box_predictor.parameters()):
            param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM

        return
    
    def init_eval_head(self):
        #self.teacher.eval_train_head.box_predictor.init_memory_conv()
        #self.student.eval_train_head.box_predictor.init_memory_conv()
        self.eval_net.eval_train_head.box_predictor.init_memory_conv()
        return 
    
    
    #m001/vgg_8_9
    def update_teacher_eval(self, NET_MOMENTUM=None):
        self.student.eval_head._initialize_weights()
        return
    
        
    def update_instNet(self):
        NET_MOMENTUM = 0.9
        for idx in range(1):
            tc_instance_net = getattr(self, 'tc_instance_net'+str(idx+2))
            st_instance_net = getattr(self, 'instance_net'+str(idx+2))
            for param_diff, param_mn in zip(st_instance_net.parameters(), tc_instance_net.parameters()):
                param_mn.data = param_mn.data.clone() * (1. - NET_MOMENTUM) + param_diff.data.clone() * NET_MOMENTUM
    
        return
    
    def frozen_net(self):
        print('---------: teacher frozen')
        for name, param in self.teacher.backbone.named_parameters():
            param.requires_grad = False
        
        for name, param in self.teacher.rpn.named_parameters():
            param.requires_grad = False
        
        return 
    
    #############################multiple experts###############################
    def perEvaluation(self, tc_images, img_metas, targets, tc_feat_dict, tcaug_feat_dict, results_parameters={}):
        tc_targets = []
        tc_aug_targets = []
        
        self.update_student(NET_MOMENTUM=1.0)
        self.student.eval()
        targets = None
        if tc_feat_dict is not None:
            num_list = len(tc_feat_dict)
        else:
            num_list = len(tcaug_feat_dict)
        with torch.no_grad():
            for idx_t in range(num_list):
                if tc_feat_dict is not None:
                    outputs = self.student(tc_images, img_metas, targets, mode=0, results_parameters=results_parameters,\
                                    features_ff=tc_feat_dict[idx_t], test_exm=1)
                    tc_targets.append(outputs['dets_eval'])
                    #print(idx_t, outputs['dets'][0]['boxes'], len(outputs['dets'][0]['boxes']))
                
                if tcaug_feat_dict is not None:
                    outputs_aug = self.student(tc_images, img_metas, targets, mode=0, results_parameters=results_parameters, \
                                    features_ff=tcaug_feat_dict[idx_t], test_exm=1)
                
                    tc_aug_targets.append(outputs_aug['dets_eval'])
                    #print(outputs['dets'][0]['scores'])
        
        #print('---0:', tc_targets[0][0]['boxes'])
        #print('---1:', tc_targets[1][0]['boxes'])
        self.student.train()
        return tc_targets, tc_aug_targets
    
    ##########################method 3#################################
    def save_img(self,img_tensor_, mask_tensor_i, idx='0', outputs='./WZ-Evals'):

        if not os.path.exists(outputs):
            os.makedirs(outputs)

        mask_tensor_ = copy.deepcopy(mask_tensor_i)
        mask_tensor_ = F.interpolate(mask_tensor_.unsqueeze(1).float(), size=(img_tensor_.size(-2), img_tensor_.size(-1)), mode='bilinear') 
        mask_tensor_ = mask_tensor_[:,0]

        img_tensor = copy.deepcopy(img_tensor_[0])
        mask_tensor = copy.deepcopy(mask_tensor_[0])
        device = img_tensor.device

        #color_mean_tensor = torch.from_numpy(color_mean).to(device)
        #color_std_tensor = torch.from_numpy(color_std).to(device)
        img_tensor = img_tensor * 0.5
        img_tensor = img_tensor + 0.5
        img_tensor = img_tensor * 255
        
        #print('---1:', mask_tensor.max(), mask_tensor_.size())
        #mark_ = (mask_tensor == 1).float()
        #mark_ = ((mask_tensor <= 1) & (mask_tensor >= 0)).float()

        mark_0 = (mask_tensor == 0).float()
        mark_1 = (mask_tensor == 1).float()
        mark_2 = (mask_tensor == 2).float()
        mark_3 = (mask_tensor == 3).float()
        mark_4 = (mask_tensor == 4).float()

        img_tensor_0 = img_tensor * 0.3 * (1- mark_0[None] )+ img_tensor * mark_0[None] 
        img_tensor_1 = img_tensor * 0.3 * (1- mark_1[None] )+ img_tensor * mark_1[None] 
        img_tensor_2 = img_tensor * 0.3 * (1- mark_2[None] )+ img_tensor * mark_2[None] 
        img_tensor_3 = img_tensor * 0.3 * (1- mark_3[None] )+ img_tensor * mark_3[None] 
        img_tensor_4 = img_tensor * 0.3 * (1- mark_4[None] )+ img_tensor * mark_4[None] 


        cv_im_0 = img_tensor_0.permute(1,2,0).cpu().detach().numpy()
        cv_im_0 = np.array(cv_im_0, np.int32)

        cv_im_1 = img_tensor_1.permute(1,2,0).cpu().detach().numpy()
        cv_im_1 = np.array(cv_im_1, np.int32)

        cv_im_2 = img_tensor_2.permute(1,2,0).cpu().detach().numpy()
        cv_im_2 = np.array(cv_im_2, np.int32)


        cv_im_3 = img_tensor_3.permute(1,2,0).cpu().detach().numpy()
        cv_im_3 = np.array(cv_im_3, np.int32)

        cv_im_4 = img_tensor_4.permute(1,2,0).cpu().detach().numpy()
        cv_im_4 = np.array(cv_im_4, np.int32)

        cv2.imwrite(outputs+'/'+idx+'_0.jpg', cv_im_0)
        cv2.imwrite(outputs+'/'+idx+'_1.jpg', cv_im_1)
        cv2.imwrite(outputs+'/'+idx+'_2.jpg', cv_im_2)
        cv2.imwrite(outputs+'/'+idx+'_3.jpg', cv_im_3)
        cv2.imwrite(outputs+'/'+idx+'_4.jpg', cv_im_4)
        #cv2.imwrite(outputs+'/0.jpg', cv_im)
    

    def save_img_v2(self,img_tensor_, mask_tensor_i, idx='0', outputs='./WZ-Evals/probs'):
        if not os.path.exists(outputs):
            os.makedirs(outputs)

        mask_tensor_ = mask_tensor_i.clone().detach() #copy.deepcopy(mask_tensor_i)
        mask_tensor_ = F.interpolate(mask_tensor_, size=(img_tensor_.size(-2), img_tensor_.size(-1)), mode='bilinear') 
        #mask_tensor_ = mask_tensor_[:,0]

        img_tensor = copy.deepcopy(img_tensor_[0])
        mask_tensor = copy.deepcopy(mask_tensor_[0])
        device = img_tensor.device

        #color_mean_tensor = torch.from_numpy(color_mean).to(device)
        #color_std_tensor = torch.from_numpy(color_std).to(device)
        img_tensor = img_tensor * 0.5
        img_tensor = img_tensor + 0.5
        img_tensor = img_tensor * 255
        
        #print('---1:', mask_tensor.max(), mask_tensor_.size())
        #mark_ = (mask_tensor == 1).float()
        #mark_ = ((mask_tensor <= 1) & (mask_tensor >= 0)).float()

        mask_tensor_v, mask_tensor_ii = torch.topk(mask_tensor, 2, dim=0)
        mask_tensor = mask_tensor - mask_tensor_v[0:1]

        mark_0 = (mask_tensor[0] - 0.0>=0).float() #(mask_tensor == 0).float()
        mark_1 = (mask_tensor[1] - 0.0>=0).float() #(mask_tensor == 1).float()
        mark_2 = (mask_tensor[2] - 0.0>=0).float() #(mask_tensor == 2).float()
        mark_3 = (mask_tensor[3] - 0.0>=0).float() #(mask_tensor == 3).float()
        mark_4 = (mask_tensor[4] - 0.0>=0).float() #(mask_tensor == 4).float()

        img_tensor_0 = img_tensor * 0.0 + img_tensor * mark_0[None] 
        img_tensor_1 = img_tensor * 0.0 + img_tensor * mark_1[None] 
        img_tensor_2 = img_tensor * 0.0 + img_tensor * mark_2[None] 
        img_tensor_3 = img_tensor * 0.0 + img_tensor * mark_3[None] 
        img_tensor_4 = img_tensor * 0.0 + img_tensor * mark_4[None] 


        cv_im_0 = img_tensor_0.permute(1,2,0).cpu().detach().numpy()
        cv_im_0 = np.array(cv_im_0, np.int32)

        cv_im_1 = img_tensor_1.permute(1,2,0).cpu().detach().numpy()
        cv_im_1 = np.array(cv_im_1, np.int32)

        cv_im_2 = img_tensor_2.permute(1,2,0).cpu().detach().numpy()
        cv_im_2 = np.array(cv_im_2, np.int32)


        cv_im_3 = img_tensor_3.permute(1,2,0).cpu().detach().numpy()
        cv_im_3 = np.array(cv_im_3, np.int32)

        cv_im_4 = img_tensor_4.permute(1,2,0).cpu().detach().numpy()
        cv_im_4 = np.array(cv_im_4, np.int32)

        cv2.imwrite(outputs+'/'+idx+'_0.jpg', cv_im_0)
        cv2.imwrite(outputs+'/'+idx+'_1.jpg', cv_im_1)
        cv2.imwrite(outputs+'/'+idx+'_2.jpg', cv_im_2)
        cv2.imwrite(outputs+'/'+idx+'_3.jpg', cv_im_3)
        cv2.imwrite(outputs+'/'+idx+'_4.jpg', cv_im_4)
        #cv2.imwrite(outputs+'/0.jpg', cv_im)


    #############################method 4############################
    def save_img_v40(self,img_tensor_, mask_tensor_i, idx='0', outputs='./WZ-Evals/probs'):
        if not os.path.exists(outputs):
            os.makedirs(outputs)
        
        for idx_ in range(len(mask_tensor_i)):
            
            mask_tensor_ = mask_tensor_i[idx_].clone().detach() #copy.deepcopy(mask_tensor_i)
            if len(mask_tensor_.size()) < 4:
                mask_tensor_ = mask_tensor_.unsqueeze(1)
            mask_tensor_ = F.interpolate(mask_tensor_, size=(img_tensor_.size(-2), img_tensor_.size(-1)), mode='bilinear') 
            #mask_tensor_ = mask_tensor_[:,0]

            img_tensor = copy.deepcopy(img_tensor_[0])
            mask_tensor = copy.deepcopy(mask_tensor_[0])
            device = img_tensor.device

            #color_mean_tensor = torch.from_numpy(color_mean).to(device)
            #color_std_tensor = torch.from_numpy(color_std).to(device)
            img_tensor = img_tensor * 0.5
            img_tensor = img_tensor + 0.5
            img_tensor = img_tensor * 255
        
            #print('---1:', mask_tensor.max(), mask_tensor_.size())
            #mark_ = (mask_tensor == 1).float()
            #mark_ = ((mask_tensor <= 1) & (mask_tensor >= 0)).float()

            #mask_tensor_v, mask_tensor_ii = torch.topk(mask_tensor, 2, dim=0)
            #mask_tensor = mask_tensor - mask_tensor_v[0:1]

            mark_0 = (mask_tensor - 0.5 >= 0).float() #(mask_tensor == 0).float()
        

            img_tensor_0 = img_tensor * 0.0 + img_tensor * mark_0
        


            cv_im_0 = img_tensor_0.permute(1,2,0).cpu().detach().numpy()
            cv_im_0 = np.array(cv_im_0, np.int32)

            cv2.imwrite(outputs+'/'+str(idx_).zfill(3)+ "_" + idx + '.jpg', cv_im_0)
    

    def save_img_v41(self,img_tensor_, mask_tensor_i, idx='0', outputs='./WZ-Evals/probs'):
        if not os.path.exists(outputs):
            os.makedirs(outputs)
        
        for idx_ in range(len(mask_tensor_i)):
            
            mask_tensor_ = mask_tensor_i[idx_].clone().detach() #copy.deepcopy(mask_tensor_i)
            if len(mask_tensor_.size()) < 4:
                mask_tensor_ = mask_tensor_.unsqueeze(1)
            mask_tensor_ = F.interpolate(mask_tensor_, size=(img_tensor_.size(-2), img_tensor_.size(-1)), mode='bilinear') 
            #mask_tensor_ = mask_tensor_[:,0]

            img_tensor = copy.deepcopy(img_tensor_[0])
            mask_tensor = copy.deepcopy(mask_tensor_[0])
            device = img_tensor.device

            #color_mean_tensor = torch.from_numpy(color_mean).to(device)
            #color_std_tensor = torch.from_numpy(color_std).to(device)
            img_tensor = img_tensor * 0.5
            img_tensor = img_tensor + 0.5
            img_tensor = img_tensor * 255
        
            #print('---1:', mask_tensor.max(), mask_tensor_.size())
            #mark_ = (mask_tensor == 1).float()
            #mark_ = ((mask_tensor <= 1) & (mask_tensor >= 0)).float()

            #mask_tensor_v, mask_tensor_ii = torch.topk(mask_tensor, 2, dim=0)
            #mask_tensor = mask_tensor - mask_tensor_v[0:1]

            mark_0 = (mask_tensor - 0.5 >= 0).float() #(mask_tensor == 0).float()
        

            img_tensor_0 = img_tensor * 0.0 + img_tensor * mark_0
        


            cv_im_0 = img_tensor_0.permute(1,2,0).cpu().detach().numpy()
            cv_im_0 = np.array(cv_im_0, np.int32)

            cv2.imwrite(outputs+'/'+str(idx_).zfill(3)+ "_" + idx + '.jpg', cv_im_0)
