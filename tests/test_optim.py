"""Hybrid Muon/AdamW and the WSD schedule equal the previous optimizers.py step for step."""
import copy
import json
from pathlib import Path

import pytest

import optim

torch = pytest.importorskip('torch')


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.RMSNorm(16), torch.nn.Linear(16, 4, bias=False))


def test_updates_match_reference_optimizer(reference):
    ref = reference('optimizers.py', 'ref_optimizers', prerequisites=[('muon_scaling.py', 'muon_scaling')])
    expected_model, actual_model = tiny_model(), tiny_model()
    kwargs = dict(lr=4e-4, weight_decay=0.04, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn='match_rms_adamw',
                  muon_eps=1e-7, adamw_betas=(0.9, 0.95), adamw_eps=1e-8, adamw_fused=False, muon_rms_scale=0.2)
    expected = ref.HybridMuonAdamW(expected_model.parameters(), **kwargs)
    actual = optim.HybridMuonAdamW(actual_model.parameters(), **kwargs)
    assert actual.partition == expected.partition == dict(muon_tensors=2, muon_parameters=8 * 16 + 16 * 4,
                                                           adamw_decay_tensors=0, adamw_decay_parameters=0,
                                                           adamw_no_decay_tensors=2, adamw_no_decay_parameters=32)
    for step in range(4):
        torch.manual_seed(100 + step)
        grads = [torch.randn_like(p) for p in expected_model.parameters()]
        for model, optimizer in ((expected_model, expected), (actual_model, actual)):
            for p, g in zip(model.parameters(), grads):
                p.grad = g.clone()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for a, b in zip(expected_model.parameters(), actual_model.parameters()):
            assert torch.equal(a, b)
    saved = actual.state_dict()
    restored_model = tiny_model(seed=1)
    restored = optim.HybridMuonAdamW(restored_model.parameters(), **kwargs)
    restored.load_state_dict(saved)
    assert [g['algorithm'] for g in restored.param_groups] == ['muon', 'adamw']
    for key in saved['state']:
        for name, value in saved['state'][key].items():
            assert torch.equal(value, restored.state_dict()['state'][key][name])


def test_non_native_rms_scale_is_rejected():
    with pytest.raises(ValueError):
        optim.HybridMuonAdamW(tiny_model().parameters(), muon_rms_scale=0.4)


def test_schedule_matches_reference_and_frozen_boundaries(reference):
    ref = reference('optimizers.py', 'ref_optimizers', prerequisites=[('muon_scaling.py', 'muon_scaling')])
    budget = json.loads((Path(__file__).resolve().parents[1] / 'assets/frozen_full_bvd_e2/manifest.json').read_text())['schedule']
    total, warmup, decay = budget['total_steps'], budget['warmup_steps'], budget['decay_steps']
    boundary = budget['main_steps']
    expected_opt = torch.optim.SGD(tiny_model().parameters(), lr=4e-4)
    actual_opt = torch.optim.SGD(tiny_model().parameters(), lr=4e-4)
    expected = ref.LinearWarmupStableDecay(expected_opt, total_steps=total, warmup_steps=warmup, decay_steps=decay,
                                           start_factor=0.25, end_factor=0.0, decay_type='linear')
    actual = optim.build_scheduler(actual_opt, dict(start_lr=0.0001, end_lr=0.0, decay_type='linear'),
                                   total_steps=total, warmup_steps=warmup, decay_steps=decay)
    factor = actual.lr_lambdas[0]
    for step in (0, 1, warmup - 1, warmup, warmup + 1, boundary - 1, boundary, boundary + 1, total - 1, total):
        assert factor(step) == expected.lr_lambdas[0](step)
    assert factor(0) == 0.25 and factor(warmup) == 1.0 and factor(boundary) == 1.0 and factor(total) == 0.0
    assert factor(boundary + 1) < 1.0  # decay starts immediately after the two-pass boundary
    assert actual.stable_steps == total - warmup - decay
    with pytest.raises(ValueError):
        optim.LinearWarmupStableDecay(actual_opt, total_steps=10, warmup_steps=6, decay_steps=5)
