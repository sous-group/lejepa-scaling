"""Planning, dry runs, bounded presets, and the self-containment audit (torch-free)."""
import json
from pathlib import Path

import pytest
import yaml

import run
import sampling

ROOT = Path(__file__).resolve().parents[1]


def plan_for(*argv):
    args = run.parser().parse_args(list(argv))
    return run.build_plan(args, args.command)


def test_train_plan_resolves_recipe_budget_and_command():
    plan = plan_for('train', '--name', 'demo', '--output', '/tmp/le-vjepa-scaling-demo', '--node', 'node_name')
    assert plan['mode'] == 'train' and plan['bounded'] == {} and plan['profile'] is None
    budget = plan['budget']
    assert budget['warmup_steps'] == 9330 and budget['bvd_passes'] == 2
    target = 2 * budget['bvd_slots']
    assert sampling.cumulative_draws(budget['main_steps'] - 1)[0] < target <= sampling.cumulative_draws(budget['main_steps'])[0]
    assert budget['decay_steps'] == (budget['main_steps'] + 9) // 10
    assert budget['total_steps'] == budget['main_steps'] + budget['decay_steps']
    cfg = plan['config']
    assert cfg['training_backend'] == 'stable_pretraining'
    assert cfg['loss']['sigreg']['implementation'] == 'levjepa2_per_rank_v1'
    assert cfg['data']['world_size'] * cfg['data']['batch_per_rank'] == 1024 and cfg['data']['accumulation'] == 1
    assert cfg['augmentation']['local_crops'] == 6 and cfg['loss']['sigreg_weight'] == 0.06
    assert cfg['optimizer']['muon_rms_scale'] == 0.2 and cfg['optimizer']['lr'] == 0.0004
    assert cfg['ema']['decay'] == 0.99 and cfg['ema']['update_every'] == 1
    assert cfg['loss']['prediction_reduction'] == 'locals_only_v1'
    assert cfg['data']['weights'] == [70, 15, 10, 5]
    command = plan['command']
    assert command[0] == 'sbatch' and '--signal=B:TERM@600' in command and '--requeue' in command
    assert '--nodelist=node_name' in command and command[-1] == str(ROOT / 'submit.slurm')
    export = next(c for c in command if c.startswith('--export='))
    assert f'LE_VJEPA_SCALING_ROOT={ROOT}' in export and 'LE_VJEPA_SCALING_PLAN=/tmp/le-vjepa-scaling-demo/launch/plan.json' in export
    summary = run.summarize_plan(plan)
    assert summary['status'].startswith('dry-run') and 'recipe' in summary and 'assets' in summary
    assert plan['assets']['manifest_sha256'] == sampling.sha256(ROOT / cfg['data']['manifest'])
    assert set(plan['assets']['source_sha256']) == set(run.RUNTIME_FILES)


def test_smoke_and_profile_keep_the_production_horizon():
    smoke = plan_for('smoke', '--name', 'rehearsal')
    assert smoke['bounded'] == dict(stop_after=66, signal_at=33, validation_every=33, log_every=1)
    assert smoke['config']['loader']['request_digest_batches'] > smoke['bounded']['signal_at']
    assert smoke['budget'] == plan_for('train', '--name', 'production')['budget'] and smoke['resources']['time'] == '01:00:00'
    profile = plan_for('profile', '--name', 'perf')
    assert profile['profile'] == dict(warmup=50, measure=150) and profile['bounded']['stop_after'] == 200
    assert profile['budget'] == smoke['budget']
    with pytest.raises(ValueError):
        plan_for('profile', '--name', 'perf', '--warmup', '0')


def test_resume_requires_existing_checkpoint_and_new_output(tmp_path):
    checkpoint = tmp_path / 'last.pt'
    with pytest.raises(ValueError, match='does not exist'):
        plan_for('resume', '--checkpoint', str(checkpoint), '--name', 'r', '--output', str(tmp_path / 'new'))
    checkpoint.write_bytes(b'x')
    with pytest.raises(ValueError, match='NEW --output'):
        plan_for('resume', '--checkpoint', str(checkpoint), '--name', 'r')
    plan = plan_for('resume', '--checkpoint', str(checkpoint), '--name', 'r', '--output', str(tmp_path / 'new'))
    assert plan['mode'] == 'train' and plan['resume_checkpoint'] == str(checkpoint) and plan['job_type'] == 'pretrain'


def test_recipe_invariants_are_enforced(tmp_path):
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
    for mutate in (lambda c: c['data'].__setitem__('batch_per_rank', 64),
                   lambda c: c['scheduler'].__setitem__('warmup_steps', 1000),
                   lambda c: c['data'].__setitem__('weights', [70, 10, 10, 10]),
                   lambda c: c['data'].__setitem__('bvd_passes', 4),
                   lambda c: c['loss'].__setitem__('prediction_reduction', 'all_views_v1'),
                   lambda c: c['model'].__setitem__('drop_path_rate', 0.1),
                   lambda c: c.__setitem__('seed', 1)):
        broken = yaml.safe_load((ROOT / 'config.yaml').read_text())
        mutate(broken)
        path = tmp_path / 'broken.yaml'
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError):
            plan_for('train', '--config', str(path), '--name', 'x')
    assert cfg['data']['manifest'] == 'assets/frozen_full_bvd_e2/manifest.json'


def test_self_containment_audit_passes():
    report = run.audit()
    assert report['violations'] == [], report
    assert report['status'] == 'pass' and report['runtime_file_count'] <= 9
    assert any('$ORIGIN/../rocdecode/lib' in note for note in report['notes'])


def test_native_pins_are_enforced_at_verify():
    assets = dict(bridge_sha256='a', rocdecode_sha256='b')
    run.check_native_pins(assets, dict(bridge_sha256='a', rocdecode_sha256='b'))
    with pytest.raises(RuntimeError, match='bridge_sha256'):
        run.check_native_pins(assets, dict(bridge_sha256='changed', rocdecode_sha256='b'))
    with pytest.raises(RuntimeError, match='rocdecode_sha256'):
        run.check_native_pins(assets, dict(bridge_sha256='a', rocdecode_sha256='changed'))


def test_plan_survives_json_roundtrip_without_policy_drift():
    plan=plan_for('smoke','--name','roundtrip')
    restored=json.loads(json.dumps(plan))
    assert restored['checkpoint_policy']==sampling.retained_checkpoint_policy(restored['config'],restored['budget'])
