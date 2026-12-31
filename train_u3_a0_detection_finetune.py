"""Single-process U3-A0 source-only detection finetuning."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import random
import subprocess
import time

SOURCE = 'bdd_daytime_clear_train'
BASE = './debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth'
OUTPUT = './debug/city_2_foggy/U3_A0_DetectionFinetune'
KEYS = ('rpn_cls_loss', 'rpn_reg_loss', 'rcnn_cls_loss', 'rcnn_reg_loss')
SETTINGS = {'SNORM_EXPERIMENT': 'ASAN_A0', 'SNORM_INPUT_NORMALIZER': 'identity',
            'SNORM_STEPS': '6', 'SNORM_RES_W': '0.6', 'SNORM_STEP6_SRC': '5',
            'SNORM_EMA': '0.85', 'SNORM_ABLATION': 'full',
            'SNORM_KERNEL_MODE': 'default'}
SWITCH = 'SNORM_U3_A0_DETECTION_FINETUNE'
AUDIT = 'SNORM_U3_A0_GRAD_AUDIT'
ATTENTION_CHECKPOINT = 'SNORM_U3_A0_ATTENTION_CHECKPOINT'
STRICT_FP32 = 'SNORM_U3_A0_STRICT_FP32'
CHECKPOINT = 'SNORM_U3_A0_RENDER_CHECKPOINT'
MP = 'SNORM_U3_A0_MODEL_PARALLEL'
MP_DEVICES = 'SNORM_U3_A0_MP_DEVICES'


def authorize():
    if os.environ.get(SWITCH) != '1':
        raise RuntimeError('Enable the dedicated U3-A0 switch explicitly')
    if os.environ.get(AUDIT, '0') not in ('0', '1'):
        raise ValueError('Invalid G0 switch')
    if os.environ.get(ATTENTION_CHECKPOINT, '0') not in ('0', '1'):
        raise ValueError('Invalid attention checkpoint switch')
    if os.environ.get(STRICT_FP32, '0') not in ('0', '1'):
        raise ValueError('SNORM_U3_A0_STRICT_FP32 must be 0 or 1')
    if os.environ.get(CHECKPOINT, '0') not in ('0', '1'):
        raise ValueError('Invalid render checkpoint switch')
    if os.environ.get(MP, '0') not in ('0', '1'):
        raise ValueError('Invalid model parallel switch')
    if any(int(os.environ.get(k, default)) != expected
           for k, default, expected in (('WORLD_SIZE', '1', 1),
                                         ('RANK', '0', 0), ('LOCAL_RANK', '0', 0))):
        raise RuntimeError('U3-A0 requires one process')
    for key, value in os.environ.items():
        if (key.startswith(('SNORM_', '_SNORM_')) and key not in SETTINGS
                and key not in (SWITCH, AUDIT, MP, MP_DEVICES, CHECKPOINT, STRICT_FP32, ATTENTION_CHECKPOINT) and value not in ('', '0')):
            raise RuntimeError('Conflicting environment variable: ' + key)
    for key, value in SETTINGS.items():
        if os.environ.get(key, value) != value:
            raise RuntimeError('U3-A0 requires {}={}'.format(key, value))
        os.environ[key] = value
    os.environ['_SNORM_INPUT_NORMALIZER_IDENTITY_ALLOWED'] = '1'


def configure_numeric_backend(torch, strict):
    controls = (
        (getattr(torch.backends.cuda, 'matmul', None), 'allow_tf32',
         False, 'cuda.matmul.allow_tf32'),
        (torch.backends.cudnn, 'allow_tf32', False, 'cudnn.allow_tf32'),
        (torch.backends.cudnn, 'benchmark', False, 'cudnn.benchmark'),
        (torch.backends.cudnn, 'deterministic', True, 'cudnn.deterministic'),
    )
    if strict:
        missing = [label for obj, key, _, label in controls
                   if obj is None or not hasattr(obj, key)]
        if missing:
            raise RuntimeError('Strict FP32 backend controls unsupported: ' + ', '.join(missing))
        for obj, key, desired, label in controls:
            try:
                setattr(obj, key, desired)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                raise RuntimeError('Cannot set Strict FP32 control ' + label) from exc

    protocol = dict(strict_fp32=strict, pytorch=str(torch.__version__),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    for obj, key, desired, label in controls:
        actual = getattr(obj, key, None)
        if strict and actual is not desired:
            raise RuntimeError('Strict FP32 readback failed for {}: {}'
                               .format(label, actual))
        protocol[label] = actual
    return protocol


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, writer):
    temp = path + '.tmp'
    writer(temp)
    os.replace(temp, path)


def write_json(path, value):
    def write(temp):
        with open(temp, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
    atomic(path, write)


def manifest(root, split_name, dataset_ids):
    import xml.etree.ElementTree as ET
    split_path = os.path.join(root, 'ImageSets', 'Main', split_name + '.txt')
    with open(split_path) as stream:
        listed = [line.split()[0] for line in stream if line.strip()]
    if len(set(listed)) != len(listed) or len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError('Duplicate source image IDs')
    if len(dataset_ids) < 2 or not set(dataset_ids).issubset(listed):
        raise ValueError('Invalid source dataset image IDs')
    digest = hashlib.sha256()
    digest.update(sha_file(split_path).encode('ascii'))
    groups = {}
    annotation_count = 0
    for image_id in sorted(dataset_ids):
        if os.path.basename(image_id) != image_id or image_id in ('.', '..'):
            raise ValueError('Invalid VOC image ID')
        path = os.path.join(root, 'Annotations', image_id + '.xml')
        digest.update(image_id.encode('utf-8'))
        digest.update(sha_file(path).encode('ascii'))
        annotation = ET.parse(path).getroot()
        objects = annotation.findall('object')
        explicit_ids = [obj.findtext('id') for obj in objects
                        if obj.findtext('id') is not None]
        if len(explicit_ids) != len(set(explicit_ids)):
            raise ValueError('Duplicate object annotation ID in ' + image_id)
        annotation_count += len(objects)
        video_id = annotation.findtext('video_id')
        if video_id and video_id.strip():
            groups[image_id] = video_id.strip()
    if len(groups) != len(dataset_ids):
        groups = {}
    buckets = {}
    for image_id in sorted(dataset_ids):
        buckets.setdefault(groups.get(image_id, image_id), []).append(image_id)
    order = sorted(buckets)
    if len(order) < 2:
        raise ValueError('Cannot hold out an independent source group')
    random.Random(0).shuffle(order)
    holdout = []
    for group in order[:-1]:
        holdout.extend(buckets[group])
        if len(holdout) >= max(1, round(len(dataset_ids) * 0.1)):
            break
    return dict(seed=0, holdout_fraction=0.1,
                train_ids=sorted(set(dataset_ids) - set(holdout)),
                holdout_ids=sorted(holdout), video_group_ids=groups,
                annotation_sha256=digest.hexdigest(),
                annotation_count=annotation_count,
                near_duplicate_risk=not bool(groups))


def checked_state(module, incoming):
    current = module.state_dict()
    absent = set(current) - set(incoming)
    extra = set(incoming) - set(current)
    bad = [key for key in set(current) & set(incoming)
           if (current[key].shape != incoming[key].shape
               or current[key].dtype != incoming[key].dtype)]
    if absent or extra or bad:
        raise RuntimeError('Teacher mismatch missing={} extra={} shape/dtype={}'
                           .format(sorted(absent), sorted(extra), sorted(bad)))
    module.load_state_dict(incoming, strict=True)


def checksum(module, exclude=''):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        if exclude and name.startswith(exclude):
            continue
        digest.update(name.encode('utf-8'))
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode('ascii'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def recompute_tensor(torch, operation, inputs, parameters, rebuild):
    count = len(inputs)

    class Recompute(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *tensors):
            ctx.save_for_backward(*tensors)
            return operation(*tensors[:count])

        @staticmethod
        def backward(ctx, output_grad):
            tensors = ctx.saved_tensors
            # Local leaves avoid traversing the outer graph during recomputation.
            # Returned gradients reconnect to its original inputs and replicas.
            local = tuple(tensor.detach().requires_grad_(needed)
                          for tensor, needed in zip(tensors[:count], ctx.needs_input_grad))
            candidates = local + tensors[count:]
            indices = [i for i, needed in enumerate(ctx.needs_input_grad) if needed]
            with torch.enable_grad(), rebuild() as phase:
                output = operation(*local)
                phase('local autograd.grad begin')
                grads = torch.autograd.grad(
                    output, tuple(candidates[i] for i in indices),
                    output_grad, allow_unused=True)
                phase('local autograd.grad complete')
            result = [None] * len(tensors)
            for index, grad in zip(indices, grads):
                result[index] = grad
            return tuple(result)

    return Recompute.apply(*(tuple(inputs) + tuple(parameters)))


@contextmanager
def recompute_scope(report, label):
    stage = ['begin']

    def phase(name):
        stage[0] = name
        report(label + ' ' + name)

    phase('begin')
    try:
        yield phase
    except RuntimeError:
        report(label + ' failed at ' + stage[0])
        raise


def attention_recompute(torch, attention, original, x, report, label):
    # Replicated modules do not necessarily expose these tensors as Parameters.
    parameters = (attention.qkv.weight, attention.proj.weight, attention.proj.bias)
    return recompute_tensor(torch, original, (x,), parameters,
                            lambda: recompute_scope(report, label))


@contextmanager
def renderer_rebuild(torch, renderer, checkpoint_attention, report, label):
    with recompute_scope(report, label) as phase:
        hooks = []
        patched = []

        def watch(module, name):
            hooks.append(module.register_forward_pre_hook(
                lambda _module, _inputs: phase(name + ' begin')))
            hooks.append(module.register_forward_hook(
                lambda _module, _inputs, _output: phase(name + ' complete')))

        def wrap(attention, name):
            original = attention.forward

            def forward(x):
                return attention_recompute(torch, attention, original, x,
                                           report, label + ' ' + name + ' backward')
            return forward

        try:
            if checkpoint_attention:
                for index, attention in enumerate(renderer.local_attn):
                    if 'forward' in attention.__dict__:
                        raise RuntimeError('Unexpected attention forward override')
                    name = 'LocalWindowAttention scale {}'.format(index + 1)
                    watch(attention, name)
                    attention.forward = wrap(attention, name)
                    patched.append(attention)
                watch(renderer.encoder, 'Encoder')
                for index, fusion in enumerate(renderer.cross_attn):
                    watch(fusion, 'CrossAttentionFusion scale {}'.format(index + 1))
                watch(renderer.decoder, 'Decoder')
            yield phase
        finally:
            for attention in patched:
                del attention.forward
            for hook in hooks:
                hook.remove()


def render_recompute(torch, renderer, inputs, parameters, report,
                     checkpoint_attention=False, label='renderer backward'):
    return recompute_tensor(
        torch, renderer, inputs, parameters,
        lambda: renderer_rebuild(torch, renderer, checkpoint_attention, report,
                                 '{} [{}]'.format(label, inputs[0].device)))


class RenderPipeline(object):
    """Distribute only render calls. SNorm owns candidates and all blends."""

    def __init__(self, torch, norm, devices, checkpoint, report, checkpoint_attention=False):
        self.torch = torch
        self.norm = norm
        self.renderer = norm.render_net
        self.devices = devices
        self.checkpoint = checkpoint
        self.checkpoint_attention = checkpoint_attention
        self.report = report
        self.last_steps = []
        self.replicas = []

    def forward(self, callback, single_device=False):
        indices = self.devices
        replicas = self.torch.nn.parallel.replicate(
            self.renderer, indices, detach=not self.torch.is_grad_enabled())
        self.report('renderer replication')
        outputs = []

        def render_step(x0, x1, x2):
            step = len(outputs)
            if step >= 6 or x2 is None:
                raise RuntimeError('Unexpected formal AHDR renderer call')
            stage = len(indices) - 1 if single_device else step // 2
            device = self.torch.device('cuda', indices[stage])
            replica = replicas[stage]
            inputs = (x0.to(device), x1.to(device), x2.to(device))
            label = 'AHDR Step {}'.format(step + 1)
            self.report(label + ' begin')
            try:
                if self.checkpoint and self.torch.is_grad_enabled():
                    parameters = []
                    for name, parameter in self.renderer.named_parameters():
                        if parameter.requires_grad:
                            value = replica
                            for part in name.split('.'):
                                value = getattr(value, part)
                            parameters.append(value)
                    output = render_recompute(
                        self.torch, replica, inputs, parameters, self.report,
                        self.checkpoint_attention, label + ' backward recompute')
                else:
                    output = replica(*inputs)
            except RuntimeError:
                self.report(label + ' failed')
                raise
            self.report(label + ' complete')
            outputs.append(output)
            return output.to(x1.device)

        if '_legacy_render_tensor' in self.norm.__dict__:
            raise RuntimeError('Existing renderer override')
        self.norm._legacy_render_tensor = render_step
        try:
            result = callback()
        finally:
            del self.norm._legacy_render_tensor
        if len(outputs) != 6:
            raise RuntimeError('Formal path did not execute six renders')
        if not single_device:
            self.last_steps = outputs
            self.replicas = replicas
        return result

    def clear(self):
        self.last_steps = []
        self.replicas = []


def main(experiment=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--base-only', action='store_true')
    if experiment is not None:
        experiment.add_arguments(parser)
    args = parser.parse_args()
    # Existing A0 entry and checkpoint schema remain the default.
    output = OUTPUT
    if experiment is not None:
        output = experiment.prepare(args, BASE, sha_file)
    authorize()
    audit = os.environ.get(AUDIT) == '1'
    if (audit or args.base_only) and args.resume:
        raise RuntimeError('Resume is restricted to finetuning')
    if audit and args.base_only:
        raise RuntimeError('Choose G0 or A0-BASE')

    import numpy as np
    import torch

    protocol = configure_numeric_backend(torch, os.environ.get(STRICT_FP32) == '1')
    from torch.utils.data import DataLoader
    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.data.evaluations.voc_eval import eval_detection_voc
    from detection.modeling.build import build_detectors

    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    if experiment is not None:
        experiment.check_config(cfg)
    for name in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                 'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                 'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        if getattr(cfg, name).ENABLED:
            raise RuntimeError('Conflicting config: ' + name)
    rpn_cfg = cfg.MODEL.RPN
    if (list(cfg.DATASETS.TRAINS) != [SOURCE] or cfg.MODEL.MASK_ON
            or cfg.MODEL.MODE.PJOTYPE != 'NBIAS'
            or tuple(rpn_cfg.ANCHOR_SIZES) != (64, 128, 256, 512)
            or tuple(rpn_cfg.ASPECT_RATIOS) != (0.5, 1, 2)
            or rpn_cfg.ANCHOR_STRIDE != 16 or rpn_cfg.PRE_NMS_TOP_N_TEST != 6000
            or rpn_cfg.POST_NMS_TOP_N_TEST != 300 or rpn_cfg.NMS_THRESH != 0.7
            or any('flip' in str(transform).lower()
                   for transform in cfg.INPUT.TRANSFORMS_TEST)):
        raise RuntimeError('Unexpected U1 detector/source configuration')

    def seed(value):
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
        torch.cuda.manual_seed_all(value)

    seed(0)
    loader = build_data_loaders([SOURCE], cfg.INPUT.TRANSFORMS_TEST,
                                is_train=False, distributed=False, num_workers=0)[0]
    dataset = loader.dataset
    ids = [str(value) for value in dataset.ids]
    if dataset.dataset_name != SOURCE or len(ids) != len(dataset):
        raise RuntimeError('Unverified source dataset index')
    source_cfg = DATASETS[SOURCE]
    split = manifest(source_cfg['root'], source_cfg['split'], ids)
    indices = dict((value, index) for index, value in enumerate(ids))

    def batches(image_ids):
        # An iterator construction draws a base seed. Keep that draw out of
        # the global sampler RNG when rebuilding a partially consumed epoch.
        extra = {} if experiment is None else dict(generator=torch.Generator().manual_seed(0))
        return DataLoader(dataset, batch_size=1,
                          sampler=[indices[value] for value in image_ids],
                          num_workers=0, collate_fn=loader.collate_fn, **extra)

    os.makedirs(output, exist_ok=True)
    split_path = os.path.join(output, 'source_manifest.json')
    if os.path.exists(split_path):
        with open(split_path) as stream:
            if json.load(stream) != split:
                raise RuntimeError('Existing source manifest differs')
    else:
        write_json(split_path, split)

    model = build_detectors(cfg).eval()
    if experiment is not None:
        experiment.check_transform(dataset)
    teacher = model.teacher
    renderer = teacher.proj_norm.render_net
    if teacher.proj_norm.asan is not None:
        raise RuntimeError('ASAN was instantiated')
    base_hash = sha_file(BASE)
    checkpoint = torch.load(BASE, map_location='cpu')
    if not checkpoint.get('a5_detector_refinement') or checkpoint.get(
            'a5_experiment', 'ASAN_A5_DET_REFINE') != 'ASAN_A5_DET_REFINE':
        raise RuntimeError('Expected original A5-0 checkpoint')
    incoming = checkpoint.get('model', checkpoint)
    teacher_state = {}
    for key, value in incoming.items():
        clean = key[7:] if key.startswith('module.') else key
        if clean.startswith('teacher.'):
            name = clean[len('teacher.'):]
            if name in teacher_state:
                raise RuntimeError('Checkpoint prefix collision: ' + name)
            if name.startswith('proj_norm.asan.'):
                # Historical ASAN weights are outside the identity graph.
                print('[U3-A0] explicitly excluded historical key', name)
            else:
                teacher_state[name] = value
    checked_state(teacher, teacher_state)
    del checkpoint, incoming, teacher_state
    if experiment is not None:
        experiment.bind(teacher)
    initial_hash = checksum(teacher)
    frozen_hash = checksum(teacher, 'proj_norm.render_net.')
    mp_enabled = os.environ.get(MP) == '1'
    mp_devices = []
    if mp_enabled:
        mp_devices = [int(item) for item in os.environ.get(
            MP_DEVICES, '0,1,2').split(',')]
        if (len(set(mp_devices)) != 3 or len(mp_devices) != 3
                or min(mp_devices) < 0 or max(mp_devices) >= torch.cuda.device_count()):
            raise RuntimeError('Model parallelism requires three distinct visible CUDA devices')
    device = torch.device('cuda', mp_devices[-1] if mp_enabled else 0)
    torch.cuda.set_device(device)
    model.to(device)
    checkpoint_render = os.environ.get(CHECKPOINT) == '1'
    if checkpoint_render and not mp_enabled:
        raise RuntimeError('Render checkpointing requires three-GPU model parallelism')

    checkpoint_attention = os.environ.get(ATTENTION_CHECKPOINT) == '1'
    if checkpoint_attention and not checkpoint_render:
        raise RuntimeError('Attention checkpointing requires renderer checkpointing')

    def memory_report(stage):
        if not checkpoint_render:
            return
        reserved = getattr(torch.cuda, 'memory_reserved', None)
        peak_reserved = getattr(torch.cuda, 'max_memory_reserved', None)
        if reserved is None:
            reserved = torch.cuda.memory_cached
            peak_reserved = torch.cuda.max_memory_cached
        for index in mp_devices:
            print('[U3-A0 memory]', stage, 'cuda:{}'.format(index),
                  'allocated', torch.cuda.memory_allocated(index),
                  'reserved', reserved(index),
                  'peak_allocated', torch.cuda.max_memory_allocated(index),
                  'peak_reserved', peak_reserved(index), flush=True)

    pipeline = None
    if mp_enabled:
        renderer.to(torch.device('cuda', mp_devices[0]))
        pipeline = RenderPipeline(torch, teacher.proj_norm, mp_devices,
                                  checkpoint_render, memory_report, checkpoint_attention)
        memory_report('model initialization')
        print('[U3-A0 MP] render stages', mp_devices, 'detector', device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in renderer.named_parameters():
        if not name.startswith(('scale_interact.', 'input_branch.')):
            parameter.requires_grad_(True)
    parameters = [parameter for parameter in renderer.parameters()
                  if parameter.requires_grad]

    provenance = dict(base_sha256=base_hash, initial_teacher_sha256=initial_hash,
                      manifest_sha256=sha_file(split_path), config_sha256=sha_file(args.config_file),
                      git_sha=subprocess.check_output(
                          ['git', 'rev-parse', 'HEAD']).decode('ascii').strip(),
                      seed=0, global_batch_size=1, lr=1e-6, max_steps=200,
                      warmup_steps=20, source=SOURCE, numeric_backend=protocol,
                      render_checkpoint=checkpoint_render,
                      attention_checkpoint=checkpoint_attention,
                      gpu_devices=[dict(index=index, model=torch.cuda.get_device_name(index))
                                   for index in (mp_devices if pipeline else [0])])
    if pipeline:
        provenance['attention_window_chunk'] = 0
        provenance['model_parallel'] = dict(devices=mp_devices,
                                            steps=[[1, 2], [3, 4], [5, 6]],
                                            detector_device=mp_devices[-1],
                                            implementation='differentiable_replicate',
                                            visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if experiment is not None:
        experiment.register(provenance, parameters, initial_hash, output, split, args.resume)
    print('[U3-A0]', json.dumps(provenance, sort_keys=True))

    def assert_frozen():
        if (any(parameter.requires_grad for parameter in model.parameters()
                if id(parameter) not in trainable_ids)
                or checksum(teacher, 'proj_norm.render_net.') != frozen_hash):
            raise RuntimeError('Frozen teacher parameter/buffer changed')

    trainable_ids = {id(parameter) for parameter in parameters}

    def unpack(batch, expected):
        images, metas, targets = batch[:3]
        if len(targets) != 1 or str(metas[0]['img_info']['id']) != expected:
            raise RuntimeError('Source loader ID mismatch')
        norm = metas[0]['img_norm']
        if (not norm['to_01'] or list(norm['mean']) != [0.5] * 3
                or list(norm['std']) != [0.5] * 3
                or metas[0].get('flip', False)):
            raise RuntimeError('Unexpected U1 image normalization or flip')
        return images.to(device), metas, [target.to(device) for target in targets]

    def render(images, targets):
        def formal():
            return teacher.dist_prog(teacher.prev_norm(images), targets,
                                     stride=8, moe_mode=7)[0]
        return pipeline.forward(formal) if pipeline else formal()

    def predict(images, metas, targets, single_device=False):
        def formal():
            return model(images, metas, targets, moe_mode=7)[0]
        if not pipeline:
            return formal()
        if single_device:
            if torch.is_grad_enabled():
                raise RuntimeError('Single-device parity requires no_grad')
            norm = teacher.proj_norm
            if '_legacy_render_tensor' in norm.__dict__:
                raise RuntimeError('Single-device parity requires the original SNorm renderer call')
            # Install the last-device eval replica as the registered renderer
            # for this reference call only. SNorm dispatches its original method.
            replicas = torch.nn.parallel.replicate(renderer, mp_devices, detach=True)
            norm.render_net = replicas[-1]
            try:
                return formal()
            finally:
                norm.render_net = renderer
        try:
            return pipeline.forward(formal)
        finally:
            pipeline.clear()

    def losses(images, metas, targets):
        p6 = render(images, targets)
        memory_report('backbone begin')
        if experiment is None:
            features = teacher.back_norm_w_snorm(p6)
        else:
            features = experiment.features(teacher, images, p6, metas, targets)
        memory_report('backbone complete')
        # Only root flags select loss branches. Children keep eval behavior.
        teacher.rpn_norm.training = True
        teacher.box_head_norm.training = True
        try:
            memory_report('RPN loss begin')
            proposals, rpn, _, _ = teacher.rpn_norm(images, features, metas, targets)
            memory_report('ROI loss begin')
            roi = teacher.box_head_norm(features, proposals, metas, targets)[1]
            memory_report('ROI loss complete')
        finally:
            teacher.rpn_norm.training = False
            teacher.box_head_norm.training = False
        terms = dict(rpn)
        terms.update(roi)
        if set(terms) != set(KEYS) or any(
                not math.isfinite(float(value.detach().item())) for value in terms.values()):
            raise RuntimeError('Missing, extra or non-finite detection losses')
        if experiment is not None:
            experiment.augment(terms)
        return p6, terms

    def validate(step):
        boxes, labels, scores, gt_boxes, gt_labels, difficult = ([] for _ in range(6))
        with torch.no_grad():
            for image_id, batch in zip(split['holdout_ids'], batches(split['holdout_ids'])):
                images, metas, targets = unpack(batch, image_id)
                pred = predict(images, metas, targets)
                boxes.append(pred['boxes'].cpu().numpy() / metas[0]['scale_factor'])
                labels.append(pred['labels'].cpu().numpy())
                scores.append(pred['scores'].cpu().numpy())
                gt = dataset.get_annotations_by_image_id(image_id)
                gt_boxes.append(gt['boxes'])
                gt_labels.append(gt['labels'])
                difficult.append(gt.get('difficult'))
        result = eval_detection_voc(boxes, labels, scores, gt_boxes, gt_labels,
                                    gt_difficults=(difficult if all(
                                        value is not None for value in difficult) else None),
                                    iou_thresh=0.5, use_07_metric=False)
        ap = dict((str(dataset.CLASSES[i]), float(value) if np.isfinite(value) else None)
                  for i, value in enumerate(result['ap'])
                  if (i or experiment is not None) and i < len(dataset.CLASSES)
                  and dataset.IS_USE[i])
        score = float(result['map'])
        if not math.isfinite(score):
            raise RuntimeError('Non-finite source validation AP')
        print('[U3-A0 source AP]', step, score, ap)
        write_json(os.path.join(output, 'source_ap_{:03d}.json'.format(step)),
                   dict(provenance=provenance, step=step, mAP=score, per_class_ap=ap))
        return score

    if args.base_only:
        validate(0)
        assert_frozen()
        return

    def grad_norm(values):
        norms = [float(value.detach().norm().item()) for value in values
                 if value is not None]
        norm = math.sqrt(sum(value * value for value in norms))
        if not math.isfinite(norm):
            raise RuntimeError('Non-finite gradient')
        return norm

    def run_g0():
        step_outputs = []
        order = split['train_ids'][:20]
        seen = set()
        for image_id, batch in zip(order, batches(order)):
            images, metas, targets = unpack(batch, image_id)
            if pipeline:
                p6, terms = losses(images, metas, targets)
                step_outputs = pipeline.last_steps
                expected = [index for index in mp_devices for _ in range(2)]
                if [output.device.index for output in step_outputs] != expected:
                    raise RuntimeError('Unexpected CUDA placement in render stages')
            else:
                hook = renderer.register_forward_hook(
                    lambda module, inputs, output: step_outputs.append(output))
                try:
                    p6, terms = losses(images, metas, targets)
                finally:
                    hook.remove()
            stats = {}
            for key, term in terms.items():
                memory_report('G0 ' + key + ' gradient')
                grad, = torch.autograd.grad(term, p6, retain_graph=True, allow_unused=True)
                if grad is None:
                    raise RuntimeError('Disconnected loss ' + key)
                norm = grad_norm([grad])
                stats[key] = dict(loss=float(term.item()), grad_norm=norm)
                if norm > 0:
                    seen.add(key)
                del grad
            del term
            total = sum(terms.values())
            replica_params = []
            if pipeline:
                for replica in pipeline.replicas:
                    local = []
                    for name, parameter in renderer.named_parameters():
                        if parameter.requires_grad:
                            value = replica
                            for part in name.split('.'):
                                value = getattr(value, part)
                            if value is parameter or not value.requires_grad:
                                raise RuntimeError('Renderer replica disconnected from master')
                            local.append(value)
                    replica_params.extend(local)
            memory_report('G0 combined gradient begin')
            grads = torch.autograd.grad(
                total, tuple(step_outputs) + tuple(parameters) + tuple(replica_params),
                allow_unused=True)
            memory_report('G0 combined gradient complete')
            if pipeline:
                width = len(parameters)
                master_grads = grads[6:6 + width]
                local_grads = grads[6 + width:]
                for index, master in enumerate(master_grads):
                    contributions = [local_grads[stage * width + index]
                                     for stage in range(3)]
                    if master is None:
                        if any(value is not None for value in contributions):
                            raise RuntimeError('Missing master renderer gradient')
                        continue
                    if any(value is None for value in contributions):
                        raise RuntimeError('Missing renderer gradient on a stage')
                    combined = sum(value.to(master.device) for value in contributions)
                    if not torch.allclose(master, combined, rtol=1e-5, atol=1e-7):
                        raise RuntimeError('Renderer gradient reduction mismatch')
                print('[G0 MP] stage gradient norms',
                      [grad_norm(local_grads[i * width:(i + 1) * width])
                       for i in range(3)])
                del master_grads, local_grads, master, contributions
                if 'combined' in locals():
                    del combined
                del local, replica, value
                pipeline.clear()
            del replica_params
            if len(step_outputs) != 6 or any(value is None for value in grads[:6]):
                raise RuntimeError('Disconnected AHDR render step')
            step_norms = [grad_norm([value]) for value in grads[:6]]
            norm = grad_norm(grads[6:6 + len(parameters)])
            expected_p6 = p6.detach()
            del grads, total, terms, p6
            step_outputs[:] = []
            captured = []
            hook = teacher.proj_norm.register_forward_hook(
                lambda module, inputs, output: captured.append(output[0]))
            try:
                with torch.no_grad():
                    predict(images, metas, targets, single_device=True)
            finally:
                hook.remove()
            if len(captured) != 1 or renderer.training:
                raise RuntimeError('G0 did not capture formal eval rendering')
            exact = torch.equal(captured[0], expected_p6)
            error = (captured[0] - expected_p6).abs()
            print('[G0 parity] exact', exact, 'max_abs', float(error.max().item()),
                  'mean_abs', float(error.mean().item()))
            if not exact and not (pipeline and torch.allclose(
                    captured[0], expected_p6, atol=1e-5, rtol=1e-5)):
                raise RuntimeError('G0 formal rendering parity failed')
            if pipeline:
                for index in mp_devices:
                    allocated = torch.cuda.max_memory_allocated(index)
                    reserved = getattr(torch.cuda, 'max_memory_reserved', None)
                    if reserved is None:
                        reserved = torch.cuda.max_memory_cached
                    print('[G0 MP] cuda:{} peak allocated={} reserved={}'.format(
                        index, allocated, reserved(index)))
            print('[G0]', image_id, stats, 'step_grad_norms', step_norms,
                  'AHDR_grad_norm', norm, 'P6_exact_equal', exact)
            step_outputs[:] = []
            accepted = (experiment is None or experiment.gradient_seen(stats))
            if accepted and seen.issuperset(KEYS) and norm > 0 and min(step_norms) > 0:
                assert_frozen()
                if checksum(teacher) != initial_hash:
                    raise RuntimeError('G0 changed the initial model')
                return
        raise RuntimeError('G0 did not observe nonzero gradients for all required paths')

    if audit:
        run_g0()
        write_json(os.path.join(output, 'g0_pass.json'), provenance)
        return

    with open(os.path.join(output, 'g0_pass.json')) as stream:
        if json.load(stream) != provenance:
            raise RuntimeError('G0 acceptance is stale')
    optimizer = torch.optim.AdamW(parameters, lr=1e-6, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda completed: min(1.0, (completed + 1) / 20.0))
    initial = [value.detach().cpu().clone() for value in parameters]
    if experiment is not None:
        experiment.verify_optimizer(model, optimizer)
    latest = os.path.join(output, 'a0_latest.pth')
    best = -1.0
    start = 0

    def save(name, step):
        state = dict(model=teacher.state_dict(), ahdr=renderer.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     step=step, best=best, provenance=provenance,
                     rng=(random.getstate(), np.random.get_state(),
                          torch.get_rng_state(), (torch.cuda.get_rng_state_all() if pipeline
                                                  else torch.cuda.get_rng_state())))
        if experiment is not None:
            experiment.audit_checkpoint(state, optimizer, parameters)
        atomic(os.path.join(output, name), lambda temp: torch.save(state, temp))

    smoke = experiment is not None and experiment.smoke
    if smoke:
        # Rebuild from A5-0 in a fresh process for the real run.
        best = 0.
    elif args.resume:
        state = torch.load(latest, map_location='cpu')
        valid_steps = (0, 100, 200) if experiment is None else (0, 50, 100, 150, 200)
        if state['provenance'] != provenance or state['step'] not in valid_steps:
            raise RuntimeError('U3-A0 resume provenance or step mismatch')
        if experiment is not None:
            experiment.audit_checkpoint(state, optimizer, parameters)
        checked_state(teacher, state['model'])
        assert_frozen()
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if experiment is not None:
            experiment.verify_optimizer(model, optimizer)
        start, best = state['step'], state['best']
        py_rng, np_rng, cpu_rng, cuda_rng = state['rng']
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(cpu_rng)
        if pipeline:
            torch.cuda.set_rng_state_all(cuda_rng)
        else:
            torch.cuda.set_rng_state(cuda_rng)
        del state
    else:
        if os.path.exists(latest) or os.path.exists(os.path.join(output, 'a0_initial.pth')):
            raise RuntimeError('Existing run detected. Use --resume or archive the run.')
        best = validate(0)
        assert_frozen()
        save('a0_initial.pth', 0)
        save('a0_source_best.pth', 0)
        save('a0_latest.pth', 0)

    order = []
    rng = random.Random(0)
    while len(order) < 200:
        chunk = list(split['train_ids'])
        rng.shuffle(chunk)
        order.extend(chunk)
    tick = time.time()
    for step, (image_id, batch) in enumerate(zip(order[start:200],
                                                 batches(order[start:200])), start + 1):
        images, metas, targets = unpack(batch, image_id)
        optimizer.zero_grad()
        _, terms = losses(images, metas, targets)
        total = sum(terms.values())
        memory_report('G1 backward begin')
        total.backward()
        memory_report('G1 backward complete')
        if pipeline:
            pipeline.clear()
        norm = grad_norm([parameter.grad for parameter in parameters])
        if norm <= 0:
            raise RuntimeError('No AHDR gradient')
        if experiment is not None:
            experiment.before_update(model, parameters)
        optimizer.step()
        if experiment is not None:
            experiment.after_update(step, image_id, parameters, terms, norm, optimizer)
        memory_report('G1 optimizer step')
        scheduler.step()
        if smoke:
            assert_frozen()
            write_json(experiment.passed, provenance)
            print('[A3 smoke] one update verified, discarding in-memory state')
            return
        delta = grad_norm([value.detach().cpu() - base
                           for value, base in zip(parameters, initial)])
        print('[U3-A0 step]', step, 'total', float(total.item()),
              {key: float(value.item()) for key, value in terms.items()},
              'grad_norm', norm, 'delta_l2', delta,
              'steps/s', (step - start) / max(time.time() - tick, 1e-6),
              'peak_allocated_bytes', torch.cuda.max_memory_allocated())
        if step in (100, 200):
            assert_frozen()
            score = validate(step)
            assert_frozen()
            print('[U3-A0] frozen teacher parameters/buffers unchanged')
            if score > best:
                best = score
                save('a0_source_best.pth', step)
            save('a0_latest.pth', step)
        elif experiment is not None and step % 50 == 0:
            assert_frozen()
            save('a0_latest.pth', step)


if __name__ == '__main__':
    main()
