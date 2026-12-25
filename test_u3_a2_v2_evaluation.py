import copy
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn

import eval_u3_a2_v2_frequency as entry
from test_u3_a2_v2_frequency import Norm, blur


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.teacher = nn.Module()
        norm = Norm('high')
        del norm.frequency_gate
        norm.asan = None
        norm._d4_enabled = False
        norm.register_buffer('frozen_state', torch.ones(1))
        self.teacher.proj_norm = norm
        self.teacher.detector = nn.Linear(1, 1)

    def forward(self, a, b, moe_mode=7):
        norm = self.teacher.proj_norm
        current = b
        for _ in range(6):
            current = norm._legacy_render_tensor(a, current, b)
        return current


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ToyModel()
        teacher = self.model.teacher
        self.lineage = dict(source=entry.a0.SOURCE, config_sha256='config',
                            manifest_sha256='manifest',
                            initial_teacher_sha256=entry.a0.checksum(teacher))
        self.initial = dict(step=0, provenance=self.lineage,
                            model=copy.deepcopy(teacher.state_dict()), ahdr={})

    def checkpoint(self, arm, shape):
        protocol = dict(frozen_checksum=self.lineage['initial_teacher_sha256'],
                        config_sha256='config', manifest_sha256='manifest',
                        initial_sha256='initial', frequency_mode=arm,
                        settings=entry.a0.SETTINGS, options={'max_steps': 200})
        state = copy.deepcopy(self.initial['model'])
        state[entry.GATE_KEY] = torch.full(shape, .2)
        return dict(version=entry.VERSION, world_size=1, model=state, protocol=protocol,
                    global_step=200, experiment=entry.Experiment.experiment)

    def test_baseline_strict_load_and_output_parity(self):
        a, b = torch.rand(1, 4, 7, 9), torch.rand(1, 4, 7, 9)
        expected = self.model(a, b)
        with torch.no_grad():
            self.model.teacher.detector.weight.zero_()
        entry.load_initial(self.model.teacher, self.initial, 'config')
        wrapper = entry.EvaluationModel(self.model, 'baseline', blur)
        self.assertTrue(torch.equal(wrapper(a, b), expected))
        self.assertFalse(wrapper.training)
        self.assertFalse(any(p.requires_grad for p in wrapper.parameters()))

    def test_four_gate_modes_and_frozen_checkpoint(self):
        for arm, shape in zip(entry.MODES, ((1, 1), (1, 1), (2, 1), (2, 3))):
            with self.subTest(arm=arm), tempfile.TemporaryFile() as stream:
                model = ToyModel()
                entry.load_initial(model.teacher, self.initial, 'config')
                torch.save(self.checkpoint(arm, shape), stream)
                stream.seek(0)
                state = torch.load(stream, map_location='cpu')
                entry.load_gate(model.teacher, state, arm, self.lineage, 'initial')
                wrapper = entry.EvaluationModel(model, arm, blur)
                gate = model.teacher.proj_norm.frequency_gate
                self.assertEqual(gate.mode, arm)
                self.assertTrue(torch.equal(gate.coefficients, state['model'][entry.GATE_KEY]))
                self.assertFalse(any(p.requires_grad for p in wrapper.parameters()))
                self.assertEqual(entry.a0.checksum(model.teacher, entry.GATE_PREFIX),
                                 self.lineage['initial_teacher_sha256'])
                a, b = torch.rand(1, 4, 7, 9), torch.rand(1, 4, 7, 9)
                with torch.no_grad():
                    self.assertFalse(torch.equal(wrapper(a, b), model(a, b)))

    def test_rejects_wrong_arm_and_changed_frozen_tensor(self):
        state = self.checkpoint('high', (1, 1))
        for mode, reason in (('low', 'Wrong arm'), ('high', 'Frozen state differs')):
            state['model']['proj_norm.frozen_state'].zero_()
            with self.assertRaisesRegex(RuntimeError, reason):
                entry.load_gate(self.model.teacher, state, mode, self.lineage, 'initial')

    def test_dataset_and_label_order(self):
        class Dataset:
            ids = ['one', 'two']
            CLASSES = ('background',) + entry.g2.CLASSES
            IS_USE = [True] * len(CLASSES)

            def __len__(self):
                return len(self.ids)

        loaders = []
        for name in entry.g2.DOMAINS:
            dataset = Dataset()
            dataset.dataset_name = name
            loaders.append(SimpleNamespace(dataset=dataset))
        result = entry.dataset_protocol(loaders)
        self.assertEqual([name for _, name in result['ordered_classes']], list(entry.g2.CLASSES))
        with self.assertRaisesRegex(RuntimeError, 'dataset order'):
            entry.dataset_protocol(loaders[::-1])
        loaders[-1].dataset.CLASSES = loaders[-1].dataset.CLASSES[::-1]
        with self.assertRaisesRegex(RuntimeError, 'VOC classes'):
            entry.dataset_protocol(loaders)
