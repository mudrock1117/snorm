"""Isolated full-size A2-V2 GPU acceptance run."""
import json
import os
import tempfile
import time

import torch

import train_u3_a0_detection_finetune as a0
from u3_a1_frequency_diagnostics import detection, require


def validate_gpu(selection, order):
    require(selection in ('1', '2', '3') and order == 'PCI_BUS_ID',
            'Preflight requires CUDA_DEVICE_ORDER=PCI_BUS_ID and exactly one visible GPU in 1,2,3')


def validate_resize(transforms):
    resize = [item['min_size'] for item in transforms if item['name'] == 'resize']
    require(len(resize) == 1 and (resize[0] == 800 or
                                  isinstance(resize[0], (list, tuple)) and list(resize[0]) == [800]),
            'Preflight requires the original 800-pixel test resize')


def backward(terms, p6, params, model):
    require(set(terms) == set(a0.KEYS) | {'total'}, 'Unexpected detection losses')
    losses = {}
    for key, value in terms.items():
        require(value.ndim == 0 and torch.isfinite(value).item(), 'Invalid loss: ' + key)
        losses[key] = value.item()
        if key != 'total':
            gradient, = torch.autograd.grad(value, p6, retain_graph=True, allow_unused=True)
            require(gradient is not None and torch.isfinite(gradient).all().item(),
                    'Invalid P6 gradient: ' + key)
    terms['total'].backward()
    for param in params:
        require(param.grad is not None and torch.isfinite(param.grad).all().item()
                and param.grad.ne(0).any().item(), 'Invalid frequency gate gradient')
    require(all(p.grad is None for p in model.parameters() if not p.requires_grad),
            'Frozen parameter received gradient')
    return losses


def run(strategy, model, optimizer, scheduler, protocol, size, frozen, lr,
        batch, expected_id, device):
    from train_u3_a2_v1_d4 import audit, resume, save

    teacher = model.teacher
    images, metas, targets = batch[:3]
    meta = metas[0]
    stats = meta['img_norm']
    require(len(metas) == len(targets) == 1 and str(meta['img_info']['id']) == expected_id
            and not meta.get('flip', False) and stats['to_01']
            and list(stats['mean']) == list(stats['std']) == [.5] * 3,
            'Invalid preflight input')
    images = images.to(device)
    targets = [target.to(device) for target in targets]
    original = a0.checksum(teacher)
    params = audit(model, optimizer, lr, strategy)
    initial = [p.detach().clone() for p in params]
    require(all(not p.ne(0).any().item() for p in initial), 'Expected zero gate')
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    print('[PREFLIGHT] zero parity', flush=True)
    with torch.no_grad():
        a0_output = teacher.dist_prog(teacher.prev_norm(images), targets, stride=8, moe_mode=7)[0]
        zero = strategy.render(teacher, images, targets)
        require(torch.isfinite(zero).all().item() and torch.equal(a0_output, zero),
                'A0 zero-gate exact parity failed')
    del a0_output

    print('[PREFLIGHT] CUDA forward and backward', flush=True)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    p6 = strategy.render(teacher, images, targets)
    terms = detection(teacher, images, metas, targets, p6)
    torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - start
    start = time.perf_counter()
    losses = backward(terms, p6, params, model)
    torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - start
    require(torch.equal(p6.detach(), zero), 'Grad-enabled zero parity failed')
    grad_abs_max = max(p.grad.abs().max().item() for p in params)
    del p6, terms, zero

    print('[PREFLIGHT] disposable checkpoint round-trip', flush=True)
    prefix = 'proj_norm.frequency_gate.'
    try:
        # A disposable step populates real Adam moments for the production resume path.
        optimizer.step()
        scheduler.step()
        require(all(torch.isfinite(p).all().item() for p in params)
                and any(not torch.equal(p, old) for p, old in zip(params, initial)),
                'Disposable optimizer step did not update the gate')
        with torch.no_grad():
            expected = strategy.render(teacher, images, targets)
        updated = a0.checksum(teacher)
        epoch, consumed = divmod(1, size)
        with tempfile.TemporaryDirectory(prefix='u3-a2-v2-preflight-') as directory:
            path = os.path.join(directory, 'resume.pth')
            save(path, model, optimizer, scheduler, protocol, epoch, 1, consumed,
                 [losses], strategy)
            with torch.no_grad():
                for p, old in zip(params, initial):
                    p.copy_(old)
            require(a0.checksum(teacher) == original, 'Unexpected state before reload')
            restored = resume(path, model, optimizer, scheduler, protocol, size,
                              frozen, lr, strategy)
            require(restored == (epoch, 1, consumed, [losses])
                    and a0.checksum(teacher) == updated, 'Checkpoint state mismatch')
            with torch.no_grad():
                require(torch.isfinite(expected).all().item()
                        and torch.equal(expected, strategy.render(teacher, images, targets)),
                        'Checkpoint output mismatch')
    finally:
        with torch.no_grad():
            for p, old in zip(params, initial):
                p.copy_(old)
        optimizer.zero_grad()
    require(a0.checksum(teacher, prefix) == frozen and a0.checksum(teacher) == original,
            'Model parameters or buffers changed')
    print('[PREFLIGHT RESULT] ' + json.dumps(dict(
        status='PASS', provenance=protocol, sample_id=expected_id,
        gpu_selection=os.environ['CUDA_VISIBLE_DEVICES'], image_shape=list(meta['img_shape']),
        forward_seconds=forward_seconds, backward_seconds=backward_seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        losses=losses, gate_gradient_abs_max=grad_abs_max, zero_parity=True,
        frozen_state_unchanged=True, checkpoint_roundtrip=True), sort_keys=True), flush=True)
