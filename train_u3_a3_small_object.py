"""Source-only U3-A3: A0 control, small detail preservation, or small localization."""
import json
import math
import os

import train_u3_a0_detection_finetune as a0
from u3_a3_objectives import Localization, SMALL, features_with_sdp


ROOT = './debug/city_2_foggy/U3_A3_SmallObjectLocalization'
ARMS = ('a3-0', 'a3-1', 'a3-2')
BUDGET = 200
# Fixed before looking at target predictions. These are experiment hypotheses.
SDP_LAMBDA = .05
SLO_RATIO = 2.


def policy(arm):
    if arm not in ARMS:
        raise ValueError('Choose a single A3 arm')
    return dict(arm=arm, small_fraction_lt=SMALL,
                sdp_lambda=SDP_LAMBDA if arm == 'a3-1' else 0.,
                slo_ratio=SLO_RATIO if arm == 'a3-2' else 1.,
                sdp_stage='backbone_1', pool=[3, 3], resize=800,
                optimizer='AdamW', weight_decay=0, selection='holdout_mAP_0_100_200_earliest_tie',
                settings=dict(a0.SETTINGS))


def check_resize(sequence):
    sizes = [item['min_size'] for item in sequence if item['name'] == 'resize']
    if len(sizes) != 1 or sizes[0] not in (800, [800], (800,)):
        raise RuntimeError('Expected a single 800 short-edge resize before max_size cap')


def verify_plan(state, expected):
    if state['provenance'] != expected or state['step'] not in (0, 50, 100, 150, 200):
        raise RuntimeError('Stale or incompatible A3 checkpoint')
    if (not math.isfinite(state['best']) or not 0 <= state['best'] <= 1
            or state['scheduler']['last_epoch'] != state['step']):
        raise RuntimeError('Invalid A3 progress or scheduler')
    if (set(state['ahdr']) != {name[len('proj_norm.render_net.'):] for name in state['model']
                               if name.startswith('proj_norm.render_net.')}):
        raise RuntimeError('Unexpected renderer keys')
    import torch
    for name, value in state['ahdr'].items():
        other = state['model']['proj_norm.render_net.' + name]
        if value.dtype != other.dtype or not torch.equal(value, other):
            raise RuntimeError('Renderer mismatch: ' + name)


class Experiment(object):
    def add_arguments(self, parser):
        parser.add_argument('--arm', choices=ARMS, required=True)
        parser.add_argument('--base-sha256', required=True, help='Trusted original A5-0 SHA256')
        parser.add_argument('--config-sha256', required=True, help='Trusted A0 800 YAML SHA256')
        parser.add_argument('--grad-audit', action='store_true')
        parser.add_argument('--smoke-update', action='store_true',
                            help='One disposable training batch after G0, no checkpoint')

    def prepare(self, args, base, digest):
        if args.grad_audit and args.base_only:
            raise RuntimeError('Choose one preflight action')
        self.smoke = args.smoke_update
        if self.smoke and (args.grad_audit or args.resume or args.base_only):
            raise RuntimeError('Run the isolated update check as a separate process')
        self.plan = policy(args.arm)
        self.arm = args.arm
        if digest(base) != args.base_sha256 or digest(args.config_file) != args.config_sha256:
            raise RuntimeError('Unverified A5-0 or 800 detector YAML')
        self.hashes = (args.base_sha256, args.config_sha256)
        self.slo = Localization(SLO_RATIO) if args.arm == 'a3-2' else None
        self.audit = args.grad_audit or args.base_only
        self.stats = {}
        self.signal_seen = False
        for key, value in ((a0.SWITCH, '1'), (a0.MP, '1'), (a0.MP_DEVICES, '0,1,2'),
                           (a0.STRICT_FP32, '1'), (a0.CHECKPOINT, '1'),
                           (a0.ATTENTION_CHECKPOINT, '1'), (a0.AUDIT, str(int(args.grad_audit)))):
            if os.environ.get(key, value) != value:
                raise RuntimeError('Unexpected A3 execution switch: ' + key)
            os.environ[key] = value
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '1,2,3':
            raise RuntimeError('Require single process with CUDA_VISIBLE_DEVICES=1,2,3')
        return os.path.join(ROOT, args.arm)

    def check_config(self, cfg):
        check_resize(cfg.INPUT.TRANSFORMS_TEST)

    def check_transform(self, dataset):
        if not len(dataset):
            raise RuntimeError('Empty source dataset')

    def bind(self, teacher):
        norm = teacher.proj_norm
        if (norm._input_normalizer != 'identity' or norm.asan is not None or norm._d4_enabled
                or hasattr(norm, 'frequency_gate')):
            raise RuntimeError('A3 requires the original U1 renderer path')
        teacher.rpn_norm._u3_a3 = True
        teacher.box_head_norm._u3_a3 = True
        if self.slo is not None:
            teacher.rpn_norm._u3_a3_slo = self.slo
            teacher.box_head_norm._u3_a3_slo = self.slo

    def register(self, provenance, parameters, initial_hash, output, split, resume):
        if ((provenance['base_sha256'], provenance['config_sha256']) != self.hashes
                or provenance['initial_teacher_sha256'] != initial_hash
                or not split['holdout_ids'] or not split['train_ids']
                or set(split['holdout_ids']) & set(split['train_ids'])):
            raise RuntimeError('Invalid identity or source split')
        provenance.update(a3=self.plan, trainable_elements=sum(p.numel() for p in parameters))
        # Persist the same representation used by JSON and torch.save.
        provenance.update(json.loads(json.dumps(provenance)))
        self.provenance = provenance
        self.ids = {id(p) for p in parameters}
        self.steps = os.path.join(output, 'steps')
        path = os.path.join(output, 'protocol.json')
        if os.path.exists(path):
            with open(path) as stream:
                if json.load(stream) != provenance:
                    raise RuntimeError('Incompatible A3 directory')
        else:
            a0.write_json(path, provenance)
        if os.path.isfile(os.path.join(output, 'a0_latest.pth')) and not resume:
            raise RuntimeError('Completed or partial run found. Only --resume is allowed.')
        if self.smoke:
            self.steps = os.path.join(output, 'smoke')
        if (not self.smoke and not self.audit and not resume
                and os.path.exists(os.path.join(self.steps, 'step_001.json'))):
            raise RuntimeError('Existing update log. Resume or archive this arm.')
        self.passed = os.path.join(output, 'update_pass.json')
        if not self.audit:
            os.makedirs(self.steps, exist_ok=True)
            if not self.smoke:
                with open(self.passed) as stream:
                    if json.load(stream) != provenance:
                        raise RuntimeError('Missing compatible smoke update')

    def features(self, teacher, images, p6, metas, targets):
        self.stats = {}
        self.aux = None
        if self.slo is not None:
            self.slo.stats.clear()
        if self.arm == 'a3-1':
            features, self.aux, count = features_with_sdp(teacher, images, p6, metas, targets)
            self.stats.update(small_gt=count, relative_l1=float(self.aux.detach().item()))
            return features
        return teacher.back_norm_w_snorm(p6)

    def augment(self, terms):
        if set(terms) != set(a0.KEYS):
            raise RuntimeError('Changed detection loss contract')
        if self.aux is not None:
            terms['sdp'] = self.plan['sdp_lambda'] * self.aux
            self.aux = None
        if self.slo is not None:
            self.stats.update(self.slo.stats)
            for head in ('rpn', 'roi'):
                n = self.stats[head + '_positive']
                self.signal_seen |= 0 < self.stats[head + '_small'] < n
        print('[A3]', self.arm, self.stats, flush=True)

    def gradient_seen(self, stats):
        if self.arm == 'a3-1':
            self.signal_seen |= stats['sdp']['grad_norm'] > 0
        return self.arm == 'a3-0' or self.signal_seen

    def verify_optimizer(self, model, optimizer):
        actual = [id(p) for group in optimizer.param_groups for p in group['params']]
        if (set(actual) != self.ids or len(actual) != len(self.ids)
                or {id(p) for p in model.parameters() if p.requires_grad} != self.ids
                or any(m.training for m in model.modules())):
            raise RuntimeError('Optimizer whitelist or frozen evaluation flags violated')
        for group in optimizer.param_groups:
            if (group['weight_decay'] != 0 or group['initial_lr'] != 1e-6
                    or tuple(group['betas']) != (.9, .999) or group['eps'] != 1e-8
                    or group['amsgrad']):
                raise RuntimeError('Unexpected AdamW group')

    def audit_checkpoint(self, state, optimizer, params):
        import torch
        verify_plan(state, self.provenance)
        saved = state['optimizer']
        keys = saved['param_groups'][0]['params']
        if (len(saved['param_groups']) != 1 or len(set(keys)) != len(params)
                or keys != optimizer.state_dict()['param_groups'][0]['params']
                or set(saved['state']) != (set(keys) if state['step'] else set())):
            raise RuntimeError('Invalid optimizer parameter order or state')
        for key, param in zip(keys, params):
            if not state['step']:
                break
            item = saved['state'][key]
            if (int(item['step']) != state['step'] or any(
                    item[name].shape != param.shape or item[name].dtype != param.dtype
                    or not torch.isfinite(item[name]).all().item()
                    for name in ('exp_avg', 'exp_avg_sq'))):
                raise RuntimeError('Inconsistent AHDR AdamW moments')

    def before_update(self, model, parameters):
        if any(p.grad is not None for p in model.parameters() if id(p) not in self.ids):
            raise RuntimeError('Unexpected detector gradient')
        self.previous = [p.detach().cpu().clone() for p in parameters]

    def after_update(self, step, image_id, parameters, terms, norm, optimizer):
        delta = sum(float((p.detach().cpu() - old).norm().item()) ** 2
                    for p, old in zip(parameters, self.previous)) ** .5
        del self.previous
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError('No finite AHDR update')
        row = dict(arm=self.arm, step=step, source_id=str(image_id), grad_norm=norm,
                   update_l2=delta, lr=optimizer.param_groups[0]['lr'], audit=self.stats,
                   terms={k: float(v.detach().item()) for k, v in terms.items()})
        # Replaying an interrupted suffix replaces only the corresponding step log.
        a0.write_json(os.path.join(self.steps, 'step_{:03d}.json'.format(step)), row)


if __name__ == '__main__':
    a0.main(Experiment())
