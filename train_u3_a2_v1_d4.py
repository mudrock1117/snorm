"""Source-only U3-A2-V1. Explicit entry point for the existing D4 adapter."""
import argparse
import json
import math
import os
import random
import subprocess

import numpy as np
import torch

import train_u3_a0_detection_finetune as a0
from u3_a1_frequency_diagnostics import detection, finite, require

EXPERIMENT = 'U3_A2_V1_D4_ResidualAdapter'
VERSION = 1
OUTPUT = './debug/city_2_foggy/' + EXPERIMENT
INITIAL = os.path.join(a0.OUTPUT, 'a0_initial.pth')
DIGEST = '36b5c726b3062a0dd787015a60cf25c99f359e7b921cb2a9a735837a996a580f'
PREFIX = 'proj_norm.d4_adapter.'


def audit(model, optimizer, lr, strategy=None):
    adapter = (model.teacher.proj_norm.d4_adapter if strategy is None
               else model.teacher.proj_norm.frequency_gate)
    params = list(adapter.parameters())
    expected = {id(p) for p in params}
    actual = [id(p) for group in optimizer.param_groups for p in group['params']]
    count, elements = (4, 59) if strategy is None else strategy.counts
    require(len(params) == len(actual) == len(expected) == count
            and set(actual) == expected and sum(p.numel() for p in params) == elements,
            'D4 optimizer parameter identity/count mismatch')
    require({id(p) for p in model.parameters() if p.requires_grad} == expected,
            'Unexpected parameter freeze state')
    require(len(optimizer.param_groups) == 1 and optimizer.param_groups[0]['lr'] == lr,
            'D4 optimizer LR mismatch')
    return params


def update(model, optimizer, loss, lr, strategy=None):
    params = audit(model, optimizer, lr, strategy)
    before = [p.detach().clone() for p in params]
    optimizer.zero_grad()
    finite(loss.item())
    loss.backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params)
            and any(p.grad.ne(0).any().item() for p in params), 'Invalid D4 gradient')
    require(all(p.grad is None for p in model.parameters() if not p.requires_grad),
            'Frozen parameter received gradient')
    optimizer.step()
    require(all(torch.isfinite(p).all().item() for p in params)
            and any(not torch.equal(p, old) for p, old in zip(params, before)),
            'Adam did not update D4 or produced nonfinite parameters')


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore(state):
    require(set(state) == {'python', 'numpy', 'cpu', 'cuda'}, 'Invalid RNG schema')
    require(len(state['cuda']) == (torch.cuda.device_count()
                                   if torch.cuda.is_initialized() else 0), 'RNG device mismatch')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def save(path, model, optimizer, scheduler, protocol, epoch, step, consumed, metrics, strategy=None):
    payload = dict(version=VERSION, experiment=EXPERIMENT if strategy is None else strategy.experiment, world_size=1,
                   model=model.teacher.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), protocol=protocol, epoch=epoch,
                   global_step=step, consumed_iterations=consumed, rng=rng(), metrics=metrics)
    a0.atomic(path, lambda temp: torch.save(payload, temp))


def resume(path, model, optimizer, scheduler, protocol, size, frozen, lr, strategy=None):
    state = torch.load(path, map_location='cpu')
    require(state['version'] == VERSION and state['experiment'] == (EXPERIMENT if strategy is None else strategy.experiment)
            and state['world_size'] == 1 and state['protocol'] == protocol,
            'Checkpoint protocol mismatch')
    epoch, step, consumed = (state[k] for k in ('epoch', 'global_step', 'consumed_iterations'))
    require(all(type(v) is int for v in (epoch, step, consumed))
            and epoch >= 0 and 0 <= consumed < size and step == epoch * size + consumed
            and len(state['metrics']) == step and state['scheduler']['last_epoch'] == step,
            'Invalid resume progress')
    a0.checked_state(model.teacher, state['model'])
    require(a0.checksum(model.teacher, PREFIX if strategy is None else 'proj_norm.frequency_gate.') == frozen, 'Frozen checkpoint state changed')
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    params = audit(model, optimizer, lr, strategy)
    require(set(optimizer.state) == set(params), 'Adam state membership mismatch')
    for param in params:
        values = optimizer.state[param]
        require(set(values) == {'step', 'exp_avg', 'exp_avg_sq'}
                and float(values['step']) == step
                and all(values[k].shape == param.shape and values[k].dtype == param.dtype
                        and torch.isfinite(values[k]).all().item()
                        for k in ('exp_avg', 'exp_avg_sq')), 'Invalid Adam moments')
    restore(state['rng'])
    return epoch, step, consumed, state['metrics']


def main(strategy=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-u3-a2-v1' if strategy is None else '--enable-u3-a2-v2',
                        action='store_true', required=True)
    if strategy is not None:
        strategy.add_arguments(parser)
    parser.add_argument('--config-file', required=True, help='Exact A0 detector YAML')
    parser.add_argument('--experiment-config', default=('configs/u3_a2_v1_d4.json' if strategy is None else strategy.config))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = OUTPUT if strategy is None else strategy.output(args)
    prefix = PREFIX if strategy is None else 'proj_norm.frequency_gate.'
    preflight = getattr(args, 'gpu_preflight', False)
    if preflight:
        from u3_a2_v2_preflight import validate_gpu
        require(not args.resume, 'GPU preflight does its own isolated resume')
        validate_gpu(os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('CUDA_DEVICE_ORDER'))
    for key in (a0.MP, a0.CHECKPOINT, a0.ATTENTION_CHECKPOINT, a0.AUDIT):
        require(os.environ.get(key, '0') == '0', 'Conflicting switch ' + key)
    os.environ[a0.SWITCH] = '1'
    a0.authorize()
    backend = a0.configure_numeric_backend(torch, True)
    with open(args.experiment_config) as stream:
        options = json.load(stream)
    lr = options['learning_rate']
    require(lr == 1e-4 and options['seed'] == 0 and options['batch_size'] == 1
            and options['world_size'] == 1
            and all(type(options[k]) is int and options[k] > 0
                    for k in ('max_steps', 'checkpoint_interval')), 'Invalid experiment config')
    require(torch.cuda.device_count() == 1, 'Expose exactly one CUDA device')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    from detection.config import cfg
    from detection.data.build import DATASETS, build_data_loaders
    from detection.modeling.build import build_detectors
    from torch.utils.data import DataLoader

    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    if preflight:
        from u3_a2_v2_preflight import validate_resize
        validate_resize(cfg.INPUT.TRANSFORMS_TEST)
    require(list(cfg.DATASETS.TRAINS) == [a0.SOURCE] and not cfg.MODEL.MASK_ON
            and cfg.MODEL.MODE.PJOTYPE == 'NBIAS', 'Unexpected source/model config')
    for key in ('C1_SOURCE_DIVERSIFICATION', 'SELECTIVE_AHDR', 'B2_OBJECT_AWARE',
                'C2_STRUCTURE_GUIDANCE', 'C3_DETECTION_BENEFIT',
                'C3V2_DETECTION_SEMANTIC_BENEFIT'):
        require(not getattr(cfg, key).ENABLED, 'Conflicting config ' + key)

    config_hash = a0.sha_file(args.config_file)
    manifest_path = os.path.join(a0.OUTPUT, 'source_manifest.json')
    require(a0.sha_file(INITIAL) == DIGEST, 'Incorrect initial checkpoint SHA256')
    initial = torch.load(INITIAL, map_location='cpu')
    lineage = initial['provenance']
    require(initial['step'] == 0 and lineage['source'] == a0.SOURCE
            and lineage['config_sha256'] == config_hash
            and lineage['manifest_sha256'] == a0.sha_file(manifest_path), 'Initial provenance mismatch')
    model = build_detectors(cfg).eval()
    teacher, device = model.teacher, torch.device('cuda:0')
    a0.checked_state(teacher, initial['model'])
    require(a0.checksum(teacher) == lineage['initial_teacher_sha256'], 'Initial model mismatch')
    del initial
    norm = teacher.proj_norm
    adapter = norm.d4_adapter
    require(norm.asan is None and not norm._d4_enabled
            and norm._d4_alpha == .05 and all(not p.ne(0).any().item()
                                               for p in adapter[-1].parameters()),
            'Unexpected initial adapter or normalizer')
    if strategy is not None:
        adapter = strategy.install(norm, args.mode)
    frozen = a0.checksum(teacher, prefix)
    model.to(device)
    model.requires_grad_(False)
    adapter.requires_grad_(True)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, betas=(.9, .999),
                                 weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    params = audit(model, optimizer, lr, strategy)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    reference = build_data_loaders([a0.SOURCE], cfg.INPUT.TRANSFORMS_TEST, is_train=False,
                                   distributed=False, num_workers=0)[0]
    dataset = reference.dataset
    ids = list(map(str, dataset.ids))
    source = DATASETS[a0.SOURCE]
    with open(manifest_path) as stream:
        manifest = json.load(stream)
    require(dataset.dataset_name == a0.SOURCE
            and a0.manifest(source['root'], source['split'], ids) == manifest,
            'Clear-source manifest changed')
    indices = {key: i for i, key in enumerate(ids)}
    train = manifest['train_ids']
    size = len(train)
    require(size > 0, 'Empty source training split')

    protocol = dict(config_sha256=config_hash, experiment_config_sha256=a0.sha_file(
        args.experiment_config), initial_sha256=DIGEST, manifest_sha256=lineage['manifest_sha256'],
        git_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip(),
        gpu=torch.cuda.get_device_name(device), backend=backend, options=options,
        settings=a0.SETTINGS, alpha=norm._d4_alpha, frozen_checksum=frozen,
        scheduler='constant LambdaLR', optimizer='Adam',
        weight_decay=cfg.SOLVER.WEIGHT_DECAY, trainable_tensors=len(params), trainable_elements=sum(p.numel() for p in params))
    if strategy is not None:
        protocol['frequency_mode'] = args.mode
    if preflight:
        from u3_a2_v2_preflight import run
        order = list(train)
        random.Random(0).shuffle(order)
        sample_id = order[0]
        loader = DataLoader(dataset, batch_size=1, sampler=[indices[sample_id]],
                            num_workers=0, collate_fn=reference.collate_fn,
                            generator=torch.Generator().manual_seed(0))
        run(strategy, model, optimizer, scheduler, protocol, size, frozen, lr,
            next(iter(loader)), sample_id, device)
        return
    if not args.resume:
        os.makedirs(output, exist_ok=False)
        for name in ('checkpoints', 'logs', 'evaluation'):
            os.makedirs(os.path.join(output, name))
        a0.write_json(os.path.join(output, 'provenance.json'), protocol)
    else:
        with open(os.path.join(output, 'provenance.json')) as stream:
            require(json.load(stream) == protocol, 'Run provenance mismatch')
    latest = os.path.join(output, 'checkpoints', 'latest.pth')
    epoch, step, consumed, metrics = (resume(latest, model, optimizer, scheduler, protocol,
                                            size, frozen, lr, strategy) if args.resume else (0, 0, 0, []))

    def render(images, targets, enabled=False):
        if strategy is not None and enabled:
            return strategy.render(teacher, images, targets)
        return teacher.dist_prog(teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]

    def checkpoint():
        require(a0.checksum(teacher, prefix) == frozen, 'Frozen state changed')
        save(latest, model, optimizer, scheduler, protocol, epoch, step, consumed, metrics, strategy)
        a0.write_json(os.path.join(output, 'metrics.json'), metrics)

    while step < options['max_steps']:
        order = list(train)
        random.Random(epoch).shuffle(order)
        # Use a private generator so rebuilding the loader does not consume the
        # resumed RNG. Sample only the unconsumed suffix, never replay transforms.
        generator = torch.Generator().manual_seed(epoch)
        loader = DataLoader(dataset, batch_size=1, sampler=[indices[key] for key in order[consumed:]],
                            num_workers=0, collate_fn=reference.collate_fn, generator=generator)
        for images, metas, targets, *_ in loader:
            meta = metas[0]
            stats = meta['img_norm']
            require(str(meta['img_info']['id']) == order[consumed] and len(targets) == 1
                    and not meta.get('flip', False) and stats['to_01']
                    and list(stats['mean']) == list(stats['std']) == [.5] * 3,
                    'Unexpected sample or image normalization')
            images = images.to(device)
            targets = [target.to(device) for target in targets]
            if step == 0:
                with torch.no_grad():
                    e2 = render(images, targets)
                    if strategy is None:
                        norm._d4_enabled = True
                    require(torch.equal(e2, render(images, targets, True)), 'Nonzero initial deviation')
            if strategy is None:
                norm._d4_enabled = True
            p6 = render(images, targets, True)
            terms = detection(teacher, images, metas, targets, p6)
            row = dict((key, finite(value.item())) for key, value in terms.items())
            update(model, optimizer, terms['total'], lr, strategy)
            scheduler.step()
            step += 1
            consumed += 1
            end_epoch = consumed == size
            if end_epoch:
                epoch, consumed = epoch + 1, 0
            row.update(step=step, epoch=epoch, consumed_iterations=consumed, lr=lr)
            metrics.append(row)
            with open(os.path.join(output, 'logs', 'train.jsonl'), 'a') as stream:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
            print(row, flush=True)
            if step % options['checkpoint_interval'] == 0 or step == options['max_steps'] or end_epoch:
                checkpoint()
            del p6, terms
            if end_epoch or step == options['max_steps']:
                break


if __name__ == '__main__':
    main()
