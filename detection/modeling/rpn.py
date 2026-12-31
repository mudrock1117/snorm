import os
import torch

import torch.nn as nn
import torch.nn.functional as F
from torchvision import ops

from torchvision.ops import boxes as box_ops

from detection.layers import smooth_l1_loss, cat
from .utils import BalancedPositiveNegativeSampler, Matcher, BoxCoder
from .anchor_generator import AnchorGenerator


class RPN(nn.Module):
    def __init__(self, cfg, in_channels):
        super().__init__()
        self.cfg = cfg
        # fmt:off
        batch_size          = cfg.MODEL.RPN.BATCH_SIZE_PER_IMAGE
        anchor_stride       = cfg.MODEL.RPN.ANCHOR_STRIDE
        anchor_scales       = cfg.MODEL.RPN.ANCHOR_SIZES
        anchor_ratios       = cfg.MODEL.RPN.ASPECT_RATIOS
        num_channels        = cfg.MODEL.RPN.NUM_CHANNELS
        nms_thresh          = cfg.MODEL.RPN.NMS_THRESH
        min_size            = cfg.MODEL.RPN.MIN_SIZE
        num_anchors         = len(anchor_scales) * len(anchor_ratios)
        #iou_th              = cfg.MODEL.RPN.IOU_TH
        # fmt:on
        #self.iou_th = iou_th

        self.pre_nms_top_n = {
            True: cfg.MODEL.RPN.PRE_NMS_TOP_N_TRAIN,
            False: cfg.MODEL.RPN.PRE_NMS_TOP_N_TEST,
        }
        self.post_nms_top_n = {
            True: cfg.MODEL.RPN.POST_NMS_TOP_N_TRAIN,
            False: cfg.MODEL.RPN.POST_NMS_TOP_N_TEST,
        }
        self.nms_thresh = nms_thresh
        self.min_size = min_size

        num_channels = in_channels if num_channels is None else num_channels
        self.conv = nn.Conv2d(
            in_channels, num_channels, kernel_size=3, stride=1, padding=1
        )
        self.cls_logits = nn.Conv2d(num_channels, num_anchors, kernel_size=1, stride=1)
        self.bbox_pred = nn.Conv2d(num_channels, num_anchors * 4, kernel_size=1, stride=1)
        self.anchor_generator = AnchorGenerator(anchor_stride, (anchor_scales,), (anchor_ratios,))
        self.box_coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
        self.matcher = Matcher(high_threshold=0.7, low_threshold=0.3, allow_low_quality_matches=True)
        self.sampler = BalancedPositiveNegativeSampler(batch_size, 0.5)

        for l in [self.conv, self.cls_logits, self.bbox_pred]:
            torch.nn.init.normal_(l.weight, std=0.01)
            torch.nn.init.constant_(l.bias, 0)

    def forward(self, images, features, img_metas, targets=None):
        anchors = self.anchor_generator([features])
        t = F.relu(self.conv(features))
        logits = self.cls_logits(t)
        bbox_reg = self.bbox_pred(t)

        is_target_domain = self.training and targets is None
        with torch.no_grad():
            proposals, bbox_pd = self.generate_proposals(anchors, logits, bbox_reg, img_metas, is_target_domain)

        if self.training and targets is not None:
            objectness_loss, box_loss = self.losses(anchors, logits, bbox_reg, img_metas, targets)
            loss = {
                'rpn_cls_loss': objectness_loss,
                'rpn_reg_loss': box_loss,
            }
        else:
            loss = {}

        return proposals, loss, logits, bbox_pd

    def generate_proposals(self, anchors, objectness, box_regression, img_metas, is_target_domain=False):
        """
        Args:
            anchors:
            objectness: (N, A, H, W)
            box_regression: (N, A * 4, H, W)
            img_metas:
            is_target_domain:
        Returns:
        """
        pre_nms_top_n = self.pre_nms_top_n[self.training]
        post_nms_top_n = self.post_nms_top_n[self.training]
        if is_target_domain:
            post_nms_top_n = self.cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE
        nms_thresh = self.nms_thresh

        device = objectness.device
        N, A, H, W = objectness.shape

        objectness = objectness.permute(0, 2, 3, 1).reshape(N, H * W * A)
        objectness = objectness.sigmoid()
        box_regression = box_regression.permute(0, 2, 3, 1).reshape(N, H * W * A, 4)
        concat_anchors = cat(anchors, dim=0)
        concat_anchors = concat_anchors.reshape(N, A * H * W, 4)
        
        #
        box_pds = self.box_coder.decode(
            box_regression.view(-1, 4), concat_anchors.view(-1, 4)
        )

        num_anchors = A * H * W
        pre_nms_top_n = min(pre_nms_top_n, num_anchors)
        objectness, topk_idx = objectness.topk(pre_nms_top_n, dim=1, sorted=True)
        batch_idx = torch.arange(N, device=device)[:, None]
        box_regression = box_regression[batch_idx, topk_idx]
        concat_anchors = concat_anchors[batch_idx, topk_idx]
        proposals = self.box_coder.decode(
            box_regression.view(-1, 4), concat_anchors.view(-1, 4)
        )
        proposals = proposals.view(N, -1, 4)

        results = []
        for proposal, score, img_meta in zip(proposals, objectness, img_metas):
            img_width, img_height = img_meta['img_shape']
            proposal = box_ops.clip_boxes_to_image(proposal, (img_height, img_width))
            keep = box_ops.remove_small_boxes(proposal, self.min_size)

            proposal = proposal[keep]
            score = score[keep]

            keep = ops.nms(proposal, score, nms_thresh)
            keep = keep[:post_nms_top_n]
            proposal = proposal[keep]
            score = score[keep]

            results.append(proposal)  # (N, 4)
        
        box_pds = box_pds.view(N, H, W, A*4)
        box_pds = box_pds.permute(0, 3, 1, 2)
        return results, box_pds

    def losses(self, anchors, objectness, box_regression, img_metas, targets):
        N, A, H, W = objectness.shape
        labels = []
        regression_targets = []
        real_boxes = []
        a5_small_enabled = (
            os.environ.get('SNORM_EXPERIMENT', 'E0')
            == 'ASAN_A5_SMALL_OBJECT_REFINE'
        )
        slo = getattr(self, '_u3_a3_slo', None)
        small_matched_flags = []
        gt_count = 0
        small_gt_count = 0
        small_weight = 1.0
        if a5_small_enabled:
            small_threshold = float(os.environ.get(
                'SNORM_A5_SMALL_AREA_THRESHOLD', '0.01'
            ))
            small_weight = float(os.environ.get(
                'SNORM_A5_SMALL_POS_WEIGHT', '1.25'
            ))
        for batch_id in range(len(targets)):
            target = targets[batch_id]
            anchors_per_image = anchors[batch_id]
            img_width, img_height = img_metas[batch_id]['img_shape']

            if getattr(self, '_u3_a3', False) and not len(target['boxes']):
                # All background. Encode each box against itself to avoid log(0).
                matched_idxs = anchors_per_image.new_full(
                    (len(anchors_per_image),), Matcher.BELOW_LOW_THRESHOLD, dtype=torch.long)
                target_boxes = anchors_per_image
            else:
                match_quality_matrix = box_ops.box_iou(target['boxes'], anchors_per_image)
                matched_idxs = self.matcher(match_quality_matrix)
                matched_idxs_for_target = matched_idxs.clamp(0)
                target_boxes = target['boxes'][matched_idxs_for_target]
            real_boxes.append(target_boxes)
            if slo is not None:
                small_matched_flags.append(slo.matched(
                    target['boxes'], img_metas[batch_id], matched_idxs))
            if a5_small_enabled:
                image_area = float(img_width) * float(img_height)
                if image_area <= 0.0:
                    raise RuntimeError(
                        'A5-1 RPN received invalid image area'
                    )
                gt_areas = (
                    (target['boxes'][:, 2] - target['boxes'][:, 0])
                    * (target['boxes'][:, 3] - target['boxes'][:, 1])
                )
                small_gt = (
                    gt_areas / image_area <= small_threshold
                )
                matched_small = small_gt[
                    matched_idxs_for_target
                ] & (matched_idxs >= 0)
                small_matched_flags.append(matched_small)
                gt_count += int(target['boxes'].size(0))
                small_gt_count += int(small_gt.long().sum().item())
            #print('--01:', target_boxes.size())
            labels_per_image = (matched_idxs >= 0).to(dtype=torch.float32)

            # Background (negative examples)
            bg_indices = matched_idxs == Matcher.BELOW_LOW_THRESHOLD
            labels_per_image[bg_indices] = 0

            # discard indices that are between thresholds
            inds_to_discard = matched_idxs == Matcher.BETWEEN_THRESHOLDS
            labels_per_image[inds_to_discard] = -1

            straddle_thresh = 0
            visibility = ((anchors_per_image[..., 0] >= -straddle_thresh)
                          & (anchors_per_image[..., 1] >= -straddle_thresh)
                          & (anchors_per_image[..., 2] < img_width + straddle_thresh)
                          & (anchors_per_image[..., 3] < img_height + straddle_thresh))
            labels_per_image[~visibility] = -1

            #print(target_boxes.size(),anchors_per_image.size())
            regression_targets_per_image = self.box_coder.encode(
                target_boxes, anchors_per_image
            )
            #print(target_boxes)

            labels.append(labels_per_image)
            regression_targets.append(regression_targets_per_image)

        #print('--00:',regression_targets[0].size(), box_regression.size())
        #print('--01:',labels[0].size(), objectness.size())
        sampled_pos_inds, sampled_neg_inds = self.sampler(labels)
        #sampled_pos_inds = cat(sampled_pos_inds, dim=0)
        #sampled_neg_inds = cat(sampled_neg_inds, dim=0)
        #print(cat(sampled_pos_inds, dim=0).size(), cat(sampled_neg_inds, dim=0).size())
        #print(sampled_pos_inds)
        #print(torch.nonzero(cat(sampled_pos_inds, dim=0)).size(), cat(sampled_pos_inds, dim=0).size())

        sampled_pos_inds = torch.nonzero(cat(sampled_pos_inds, dim=0)).squeeze(1)
        sampled_neg_inds = torch.nonzero(cat(sampled_neg_inds, dim=0)).squeeze(1)
        sampled_inds = torch.cat([sampled_pos_inds, sampled_neg_inds], dim=0)

        objectness = objectness.permute(0, 2, 3, 1).reshape(-1)
        box_regression = box_regression.permute(0, 2, 3, 1).reshape(-1, 4)

        labels = cat(labels)
        regression_targets = cat(regression_targets)
        real_boxes = cat(real_boxes)
        if a5_small_enabled:
            if len(small_matched_flags) != len(targets):
                raise RuntimeError(
                    'A5-1 RPN matched-GT information is unavailable'
                )
            small_matched_flags = cat(small_matched_flags)
        
        '''
        concat_anchors = cat(anchors, dim=0)
        concat_anchors = concat_anchors.reshape(N, A * H * W, 4)
        
        pred_bbs = self.box_coder.decode(
            box_regression, concat_anchors.view(-1, 4))
        boxes_iou = self.IOU(pred_bbs, real_boxes)
        label_mask = (boxes_iou > self.iou_th).long()
        
        sampled_pos_inds = sampled_pos_inds.mul(label_mask)
        sampled_neg_inds = sampled_neg_inds.mul(label_mask)
        sampled_pos_inds = torch.nonzero(sampled_pos_inds).squeeze(1)
        sampled_neg_inds = torch.nonzero(sampled_neg_inds).squeeze(1)
        sampled_inds = torch.cat([sampled_pos_inds, sampled_neg_inds], dim=0)
        '''

        if a5_small_enabled:
            positive_small = small_matched_flags[sampled_pos_inds]
            positive_weights = objectness.new_ones(
                sampled_pos_inds.numel()
            )
            positive_weights[positive_small] = small_weight
            positive_count = sampled_pos_inds.numel()
            sampled_count = sampled_inds.numel()
            weight_sum = positive_weights.sum().clamp(min=1.0)

            positive_objectness = F.binary_cross_entropy_with_logits(
                objectness[sampled_pos_inds],
                labels[sampled_pos_inds],
                reduction='none',
            )
            negative_objectness = F.binary_cross_entropy_with_logits(
                objectness[sampled_neg_inds],
                labels[sampled_neg_inds],
                reduction='sum',
            )
            weighted_positive_objectness = (
                (positive_weights * positive_objectness).sum()
                * float(positive_count) / weight_sum
            )
            objectness_loss = (
                weighted_positive_objectness + negative_objectness
            ) / float(max(1, sampled_count))

            difference = torch.abs(
                box_regression[sampled_pos_inds]
                - regression_targets[sampled_pos_inds]
            )
            regression_terms = torch.where(
                difference < (1.0 / 9),
                0.5 * difference ** 2 / (1.0 / 9),
                difference - 0.5 * (1.0 / 9),
            ).sum(dim=1)
            weighted_regression_sum = (
                (positive_weights * regression_terms).sum()
                * float(positive_count) / weight_sum
            )
            box_loss = (
                weighted_regression_sum
                / float(max(1, sampled_count))
            )

            unweighted_objectness = F.binary_cross_entropy_with_logits(
                objectness[sampled_inds], labels[sampled_inds]
            )
            unweighted_box = regression_terms.sum() / float(
                max(1, sampled_count)
            )
            self._a5_small_audit = {
                'gt_count': gt_count,
                'small_gt_count': small_gt_count,
                'positive_count': int(positive_count),
                'small_positive_count': int(
                    positive_small.long().sum().item()
                ),
                'mean_positive_weight': float(
                    positive_weights.mean().item()
                ) if positive_count > 0 else 0.0,
                'unweighted_cls_loss': unweighted_objectness.detach(),
                'weighted_cls_loss': objectness_loss.detach(),
                'unweighted_reg_loss': unweighted_box.detach(),
                'weighted_reg_loss': box_loss.detach(),
            }
        else:
            if slo is not None:
                box_loss = slo.regression(
                    'rpn', box_regression[sampled_pos_inds],
                    regression_targets[sampled_pos_inds],
                    cat(small_matched_flags)[sampled_pos_inds],
                    sampled_inds.numel(), beta=1.0 / 9)
            else:
                box_loss = smooth_l1_loss(
                    box_regression[sampled_pos_inds],
                    regression_targets[sampled_pos_inds],
                    beta=1.0 / 9,
                    size_average=False,
                ) / (sampled_inds.numel())

            objectness_loss = F.binary_cross_entropy_with_logits(
                objectness[sampled_inds], labels[sampled_inds]
            )
        return objectness_loss, box_loss
    
    def IoU(self, pred, target, weight=None):
        pred_left = pred[:, 0]
        pred_top = pred[:, 1]
        pred_right = pred[:, 2]
        pred_bottom = pred[:, 3]

        target_left = target[:, 0]
        target_top = target[:, 1]
        target_right = target[:, 2]
        target_bottom = target[:, 3]

        target_aera = (target_left + target_right) * \
                      (target_top + target_bottom)
        pred_aera = (pred_left + pred_right) * \
                    (pred_top + pred_bottom)

        w_intersect = torch.min(pred_left, target_left) + \
                      torch.min(pred_right, target_right)
        h_intersect = torch.min(pred_bottom, target_bottom) + \
                      torch.min(pred_top, target_top)

        g_w_intersect = torch.max(pred_left, target_left) + \
                        torch.max(pred_right, target_right)
        g_h_intersect = torch.max(pred_bottom, target_bottom) + \
                        torch.max(pred_top, target_top)
        ac_uion = g_w_intersect * g_h_intersect

        area_intersect = w_intersect * h_intersect
        area_union = target_aera + pred_aera - area_intersect

        ious = (area_intersect + 1.0) / (area_union + 1.0)
        gious = ious - (ac_uion - area_union) / ac_uion
        return gious
