"""Process-local, batch-one detector sampling replay for the D1 probe."""
from contextlib import ExitStack, contextmanager

import torch

from u3_a1_frequency_diagnostics import detection, finite, require


def snapshot(obj):
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, (tuple, list)):
        return type(obj)(snapshot(value) for value in obj)
    return obj


@contextmanager
def override(module, key, callback):
    # Instance-scoped, single-process only. Restore callables even on failure.
    existing = key in module.__dict__
    previous = getattr(module, key)
    setattr(module, key, callback)
    try:
        yield
    finally:
        if existing:
            setattr(module, key, previous)
        else:
            delattr(module, key)


def capture(teacher, reference=None):
    """Return the scoped interceptors and the discrete information used by D0."""
    state = {}
    rpn, roi = teacher.rpn_norm, teacher.box_head_norm

    def remember(key, value):
        require(key not in state, 'Unexpected repeated call ' + key)
        state[key] = snapshot(value)

    def bind(stack, head, key, convert):
        original = getattr(head, key)

        def call(*args, **kwargs):
            return convert(original, *args, **kwargs)

        stack.enter_context(override(head, key, call))

    def match(kind):
        def match_call(original, quality):
            if reference is None:
                value = original(quality)
            else:
                value = reference[kind + '_match']
                require(value.numel() == quality.shape[1], 'Anchor count changed')
            remember(kind + '_match', value)
            return value
        return match_call

    def sample(kind):
        def sample_call(original, labels):
            require(len(labels) == 1, 'D1 requires one image')
            remember(kind + '_labels', labels[0])
            if reference is None:
                pos, neg = original(labels)
            else:
                require(torch.equal(labels[0], reference[kind + '_labels']),
                        'Fixed labels differ')
                pos, neg = reference[kind + '_samples']
            remember(kind + '_samples', (pos, neg))
            return pos, neg
        return sample_call

    def encode(original, boxes, anchors):
        if reference is None:
            result = original(boxes, anchors)
        else:
            require(torch.equal(anchors, reference['anchors'])
                    and torch.equal(boxes, reference['matched_boxes']),
                    'Fixed anchor geometry changed')
            result = reference['rpn_targets']
        remember('anchors', anchors)
        remember('matched_boxes', boxes)
        remember('rpn_targets', result)
        return result

    def select(original, boxes, targets, metas):
        require(len(boxes) == len(targets) == 1, 'Expected a single proposal set')
        remember('proposals', boxes[0])
        if reference is None:
            selected = original(boxes, targets, metas)
            require(len(selected) == 4, 'Unexpected ROI experiment')
        else:
            # No baseline logits, box predictions, ROI features or losses.
            for key in ('roi_match', 'roi_labels', 'roi_samples'):
                remember(key, reference[key])
            selected = snapshot(reference['roi_inputs'])
        remember('roi_inputs', selected)
        return selected

    @contextmanager
    def scope():
        with ExitStack() as stack:
            bind(stack, rpn, 'matcher', match('rpn'))
            bind(stack, rpn, 'sampler', sample('rpn'))
            bind(stack, rpn.box_coder, 'encode', encode)
            if reference is None:
                bind(stack, roi, 'matcher', match('roi'))
                bind(stack, roi, 'fg_bg_sampler', sample('roi'))
            bind(stack, roi, 'select_training_samples', select)
            yield state
        for key in ('rpn_match', 'rpn_samples', 'rpn_labels', 'rpn_targets',
                    'anchors', 'matched_boxes', 'roi_match', 'roi_labels',
                    'roi_samples', 'roi_inputs', 'proposals'):
            require(key in state, 'Missing sampling event ' + key)
        if reference is not None:
            for actual, expected in zip(state['roi_inputs'][:3], reference['roi_inputs'][:3]):
                require(torch.equal(actual[0], expected[0]), 'Fixed ROI targets changed')
        masks = state['roi_samples']
        ids = (masks[0][0] | masks[1][0]).nonzero().view(-1)
        coordinates = reference['proposals'] if reference is not None else state['proposals']
        require(torch.equal(coordinates[ids], state['roi_inputs'][0][0])
                and torch.equal(state['roi_labels'][ids], state['roi_inputs'][1][0]),
                'Unexpected sampled ROI coordinates or labels')
    return scope()


def detector_pass(teacher, images, metas, targets, p6, reference=None):
    with capture(teacher, reference) as state:
        terms = detection(teacher, images, metas, targets, p6)
    return terms, state


def best_overlap(first, second):
    if not len(first) or not len(second):
        return None
    lo = torch.max(first[:, None, :2], second[None, :, :2])
    hi = torch.min(first[:, None, 2:], second[None, :, 2:])
    inter = (hi - lo).clamp_min(0).prod(2)
    areas = lambda boxes: (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1)
    iou = inter / (areas(first)[:, None] + areas(second)[None, :] - inter).clamp_min(1e-8)
    return finite(iou.max(1)[0].mean().item())


def changes(base, current):
    a, b = base['proposals'], current['proposals']
    overlap = best_overlap(a, b)
    result = dict(baseline_count=len(a), current_count=len(b),
                  baseline_to_current_best_iou=overlap,
                  current_to_baseline_best_iou=best_overlap(b, a),
                  exact_proposals=torch.equal(a, b))
    for kind in ('rpn', 'roi'):
        left, right = base[kind + '_match'], current[kind + '_match']
        n = min(len(left), len(right))
        item = dict(match_changed=int((left[:n] != right[:n]).sum().item()),
                    unpaired=abs(len(left) - len(right)))
        for i, name in enumerate(('positive', 'negative')):
            x = base[kind + '_samples'][i][0]
            y = current[kind + '_samples'][i][0]
            common = int((x[:n] & y[:n]).sum().item())
            item[name + '_index_symmetric_difference'] = int(
                x.sum().item() + y.sum().item() - 2 * common)
            item[name + '_sample_count'] = int(y.sum().item())
        if kind == 'roi':
            item['sampled_boxes_best_iou'] = best_overlap(
                base['roi_inputs'][0][0], current['roi_inputs'][0][0])
            item['same_slot_label_changes'] = int((
                base['roi_labels'][:n] != current['roi_labels'][:n]).sum().item())
        result[kind] = item
    return result
