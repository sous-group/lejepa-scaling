"""EMA semantics, full-state save/restore, RNG capture, and preemption markers (single process)."""
import json
import os

import numpy as np
import pytest

import checkpoint as ckpt
import optim
import sampling

torch = pytest.importorskip('torch')


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 6)
        self.norm = torch.nn.RMSNorm(6)
        self.register_buffer('count', torch.zeros(1, dtype=torch.int64))

    def forward(self, x):
        return self.norm(self.proj(x))


def test_ema_follows_previous_callback_semantics():
    torch.manual_seed(0)
    encoder = Encoder()
    ema = ckpt.EncoderEMA(encoder, decay=0.99, device='cpu')
    assert set(ema.state) == {'proj.weight', 'proj.bias', 'norm.weight'}  # buffers are not tracked
    reference = {k: v.detach().clone() for k, v in encoder.named_parameters()}
    for step in range(1, 4):
        with torch.no_grad():
            for p in encoder.parameters():
                p.add_(0.1 * step)
        ema.update(encoder, step)
        for name, p in encoder.named_parameters():
            reference[name].mul_(0.99).add_(p.detach(), alpha=0.01)  # WeightEMA's exact expression
            assert torch.equal(ema.state[name], reference[name])
    # a skipped boundary applies decay ** elapsed exactly like WeightEMA
    with torch.no_grad():
        for p in encoder.parameters():
            p.add_(1.0)
    ema.update(encoder, 6)
    for name, p in encoder.named_parameters():
        reference[name].mul_(0.99**3).add_(p.detach(), alpha=1 - 0.99**3)
        assert torch.equal(ema.state[name], reference[name])
    assert ema.num_updates == 4 and ema.last_step == 6
    online = {k: v.detach().clone() for k, v in encoder.named_parameters()}
    ema.swap_in(encoder)
    assert all(torch.equal(dict(encoder.named_parameters())[k], v) for k, v in ema.state.items())
    with pytest.raises(RuntimeError):
        ema.swap_in(encoder)
    ema.swap_out(encoder)
    assert all(torch.equal(dict(encoder.named_parameters())[k], v) for k, v in online.items())
    state = ema.state_dict()
    fresh = ckpt.EncoderEMA(Encoder(), decay=0.99, device='cpu')
    fresh.load_state_dict(state)
    assert fresh.num_updates == 4 and all(torch.equal(fresh.state[k], ema.state[k]) for k in state['parameters'])


def make_run(tmp_path, seed):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(Encoder(), torch.nn.Linear(6, 3))
    optimizer = optim.HybridMuonAdamW(model.parameters(), lr=4e-4)
    budget = sampling.schedule(60000123)
    scheduler = optim.build_scheduler(optimizer, dict(start_lr=1e-4, end_lr=0.0), total_steps=budget['total_steps'],
                                      warmup_steps=budget['warmup_steps'], decay_steps=budget['decay_steps'])
    ema = ckpt.EncoderEMA(model[0], decay=0.99, device='cpu')
    plan = sampling.MixPlan((60000123, 2400000, 1200000, 160000), 0)
    recovery = ckpt.Recovery(run_root=tmp_path, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                             plan=plan, budget=budget, identity=dict(path='m', sha256='abc'), config={'seed': 0},
                             rank=0, world_size=1)
    return model, optimizer, scheduler, ema, recovery


def train_steps(model, optimizer, scheduler, ema, start, count):
    for step in range(start, start + count):
        model(torch.randn(5, 4)).square().mean().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(model[0], step + 1)


def test_full_state_roundtrip_resumes_identically(tmp_path):
    model, optimizer, scheduler, ema, recovery = make_run(tmp_path, seed=0)
    torch.manual_seed(42)
    train_steps(model, optimizer, scheduler, ema, 0, 3)
    recovery.saved_milestones.add(2)
    path = recovery.save_rolling(3, keep=1, wandb_identity=dict(id='run', project='p', entity='e'))
    assert path.name == 'recovery-00000003.pt' and (tmp_path / 'checkpoints' / 'last.pt').is_file()
    assert os.path.samefile(path, tmp_path / 'checkpoints' / 'last.pt')
    payload = ckpt.load_payload(path)
    assert payload['completed_updates'] == 3 and payload['sampler']['global_batch'] == 3
    assert payload['stage'] == 'warmup' and payload['wandb']['id'] == 'run' and payload['milestones_saved'] == [2]
    train_steps(model, optimizer, scheduler, ema, 3, 2)  # uninterrupted continuation to 5
    uninterrupted = [p.detach().clone() for p in model.parameters()]
    uninterrupted_ema = {k: v.clone() for k, v in ema.state.items()}
    draw_after = torch.rand(3)

    model2, optimizer2, scheduler2, ema2, recovery2 = make_run(tmp_path / 'resumed', seed=99)
    assert recovery2.restore(payload) == 3
    assert recovery2.saved_milestones == {2} and scheduler2.last_epoch == 3
    train_steps(model2, optimizer2, scheduler2, ema2, 3, 2)  # resumed continuation to 5
    for a, b in zip(uninterrupted, model2.parameters()):
        assert torch.equal(a, b)
    for k, v in uninterrupted_ema.items():
        assert torch.equal(v, ema2.state[k])
    assert torch.equal(draw_after, torch.rand(3))  # RNG restored to the saved position
    bad = dict(payload, manifest=dict(path='m', sha256='other'))
    with pytest.raises(RuntimeError, match='identity'):
        recovery2.restore(bad)


def test_rng_state_roundtrip():
    state = ckpt.rng_state()
    expected = (np.random.rand(), torch.rand(2), os.urandom(0))
    ckpt.set_rng_state(state)
    assert np.random.rand() == expected[0] and torch.equal(torch.rand(2), expected[1])


def test_sparse_ema_cadence_elapsed_decay_and_mid_interval_resume():
    encoder = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        encoder.weight.zero_()
    ema = ckpt.EncoderEMA(encoder, decay=0.9999, update_every=32, device='cpu')
    expected = torch.zeros_like(encoder.weight)
    for step in range(1, 97):
        with torch.no_grad():
            encoder.weight.fill_(step)
        ema.update(encoder, step)
        if step % 32 == 0:
            expected.mul_(0.9999 ** 32).add_(encoder.weight.detach(), alpha=1 - 0.9999 ** 32)
        assert torch.equal(ema.state['weight'], expected)
        assert ema.last_step == step // 32 * 32 and ema.num_updates == step // 32
        if step == 47:
            resumed = ckpt.EncoderEMA(encoder, decay=0.9999, update_every=32, device='cpu')
            resumed.load_state_dict(ema.state_dict())
            ema = resumed


def test_ready_marker_matches_only_this_attempt(tmp_path, monkeypatch):
    import run
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_RESTART_COUNT', '1')
    checkpoint = tmp_path / 'last.pt'
    checkpoint.write_bytes(b'x')
    marker = tmp_path / ckpt.READY_MARKER
    ckpt.write_json_atomic(marker, dict(status='checkpoint_ready', job_id='123', restart_count=1, checkpoint=str(checkpoint)))
    assert run.ready_entry(tmp_path) == 0
    ckpt.write_json_atomic(marker, dict(status='checkpoint_ready', job_id='123', restart_count=0, checkpoint=str(checkpoint)))
    assert run.ready_entry(tmp_path) == 1
    marker.unlink()
    assert run.ready_entry(tmp_path) == 1
