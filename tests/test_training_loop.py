"""train_epoch and run_training end to end, on the fake cluster (conftest.py)."""
import json
from pathlib import Path

import pytest
import torch
import yaml

from conftest import make_system
from mllf.cb.bandit_config import with_hindsight_defaults
from mllf.cb.epoch_runs import EpochOptions
from mllf.cb.policy import UnimolPolicy
from mllf.cb.reinforce_trainer import train_epoch
from mllf.cb.training_loop import run_training


def _config(tmp_path, systems, **extra):
    cfg = {'seed': 7, 'phase1_workers': 1, 'max_concurrent_jobs': 2, 'max_retries': 1,
           'poll_interval': 0, 'output': {'base_dir': str(tmp_path / 'ck'), 'checkpoint_freq': 1},
           'training': {'policy': {}}, 'reward': {'T_baseline': 20.0}, 'systems': systems}
    cfg.update(extra)
    return cfg


def _policy(bayesian):
    torch.manual_seed(0)
    # the default model inputs (UNIMOL_DEFAULTS: phase flags and site size, 515-D nodes),
    # which the fake cluster's graphs are built with
    return UnimolPolicy(unimol_dim=512, mlp_hidden=64, mlp_out_dim=4, use_dual_embeddings=True,
                        use_bayesian_heads=bayesian, env_input='phase', site_size_input=True)


def _hindsight(cfg):
    cfg['bandit'] = {'algorithm': 'hindsight', 'regression': {'replay_weight': 0.0, 'steps': 2}}
    return with_hindsight_defaults(cfg)


def test_train_epoch_hindsight_records_runs_and_pair_state(tmp_path, fake_cluster):
    sys_a, combos = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    cfg = _hindsight(_config(tmp_path, [sys_a]))
    cmap = {c: sys_a for c in combos}
    policy = _policy(bayesian=True)
    opt = torch.optim.Adam(policy.edge_mlp.parameters(), lr=1e-3)
    fake_cluster.fail_first = ('subs_2_3',)
    state = {}
    stats = train_epoch(policy, opt, combos, cmap, 0, cfg, bandit_state=state,
                        stage_of_system={'sysA': 'pairs'})

    assert stats['num_combos'] == 3 and stats['permanently_failed'] == []
    assert len(stats['run_dirs']) == 3 and all(ok for _, _, ok in stats['run_dirs'])
    assert stats['pair_success']['total'] == 3
    # the failed first attempt was resubmitted with sbatch and then succeeded
    assert max(fake_cluster.attempts.values()) == 2
    for c in combos:
        rec = torch.load(Path(sys_a['out_dir']) / Path(c).name / 'run_000' / 'epoch_results.pt',
                         weights_only=False)
        assert rec['run_id'] == cfg['output']['base_dir'] and rec['actions'].shape == (2, 4)
    # per-pair offsets and outcomes were recorded for all three pairs
    assert len(state['_pair_offsets']) == 3
    assert 'hindsight' in stats and 'regression' in stats


def test_train_epoch_takes_options_or_keywords_not_both(tmp_path, fake_cluster):
    sys_a, combos = make_system(tmp_path, 'sysA', [(1, [1, 2])])
    with pytest.raises(TypeError):
        train_epoch(_policy(False), None, combos, {}, 0, _config(tmp_path, [sys_a]),
                    options=EpochOptions(), update_policy=False)


def test_train_epoch_reinforce_updates_only_when_training(tmp_path, fake_cluster):
    sys_a, combos = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    cfg = _config(tmp_path, [sys_a])
    cmap = {c: sys_a for c in combos}
    policy = _policy(bayesian=False)
    opt = torch.optim.Adam(policy.edge_mlp.parameters(), lr=1e-2)

    def weights():
        return torch.cat([p.detach().flatten().clone() for p in policy.edge_mlp.parameters()])
    before = weights()
    train_epoch(policy, opt, combos, cmap, 0, cfg, update_policy=False, deterministic_actions=True)
    assert torch.equal(before, weights())
    stats = train_epoch(policy, opt, combos, cmap, 1, cfg, ema_baseline={})
    assert stats['n_success'] == 3 and not torch.equal(before, weights())


def test_failed_runs_are_replaced_and_an_epoch_without_data_aborts(tmp_path, fake_cluster):
    sys_a, combos = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    cfg = _config(tmp_path, [sys_a], max_retries=0)
    cmap = {c: sys_a for c in combos}
    fake_cluster.fail_always = ('subs_1_2',)
    stats = train_epoch(_policy(False), None, combos[:1], cmap, 0, cfg, update_policy=False,
                        reserve_pool=combos[1:2])
    assert stats['permanently_failed'] == ['sysA/pair_site1_subs_1_2']
    assert [Path(d).parent.name for _, d, ok in stats['run_dirs'] if ok] == ['pair_site1_subs_1_3']

    fake_cluster.fail_always = ('subs_1_2', 'subs_1_3', 'subs_2_3')
    with pytest.raises(SystemExit):
        train_epoch(_policy(False), torch.optim.Adam(_policy(False).parameters()), combos, cmap,
                    1, cfg)


def _write_config(tmp_path, cfg):
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_run_training_per_system_stages(tmp_path, fake_cluster):
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    sys_b, _ = make_system(tmp_path, 'sysB', [(1, [1, 2]), (2, [1, 2])])
    for s in (sys_a, sys_b):
        s['combo_sets'] = {'groups': [{1: [1, 2]}], 'refpairs': {'pairs_of': 'groups'}}
        s['export_combo_set'] = 'groups'
    cfg = _hindsight(_config(tmp_path, [sys_a, sys_b], validation_per_system=1))
    cfg['archive'] = {'when': 'system'}
    cfg['curriculum'] = {
        'enabled': True, 'per_system': True, 'max_train_combos_per_stage': 4,
        'min_combos_per_system': 1,
        'stages': [
            {'name': 'pairs', 'epochs': 1, 'min_sites': 1, 'max_sites': 1, 'min_subs_per_site': 2,
             'max_subs_per_site': 2, 'run_steps': {'equil': 100, 'prod': 400},
             'advance': {'type': 'pairs_resolved', 'successes': 1}},
            {'name': 'groups', 'epochs': 1, 'combo_set': 'refpairs', 'group_set': 'groups',
             'reference_set': 'refpairs', 'group_ready_fraction': 0.0,
             'advance': {'type': 'groups_done'}},
        ]}
    torch.manual_seed(0)
    run_training(_write_config(tmp_path, cfg))

    ck = tmp_path / 'ck'
    final = torch.load(ck / 'final_model.pt', weights_only=False)
    assert len(final['all_stats']) == 2
    stages = json.loads((ck / 'system_stages.json').read_text())
    assert all(st['done'] for st in stages.values())
    assert len(json.loads((ck / 'validation_combos.json').read_text())) == 2   # 1 per system
    assert (ck / 'cost_ledger.json').exists()
    assert 'Epoch 1' in (ck / 'epoch_summary.log').read_text()
    # both systems finished their last stage: final biases exported per group
    for name in ('sysA', 'sysB'):
        assert list((ck / 'final_biases' / name).rglob('variables.py'))
        # each system's combo directories, archived when it finished
        assert (ck / 'archive' / f'{name}.tar.gz').exists()
    # every message, including the per-combo detail, is in training.log
    log_text = (ck / 'training.log').read_text()
    assert 'Bayesian head update' in log_text and 'Submitted 1/' in log_text


def test_stage_with_nothing_left_to_run_moves_on(tmp_path, fake_cluster):
    """Every pair retired without resolving and no group ready: the system
    moves to its next stage (pool_empty) instead of an empty epoch aborting."""
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    sys_a['combo_sets'] = {'groups': [{1: [1, 2, 3]}], 'refpairs': {'pairs_of': 'groups'}}
    sys_a['export_combo_set'] = 'groups'
    cfg = _hindsight(_config(tmp_path, [sys_a], validation_per_system=0))
    cfg['curriculum'] = {
        'enabled': True, 'per_system': True, 'max_train_combos_per_stage': 10,
        'stages': [
            {'name': 'pairs', 'epochs': 5, 'combo_set': 'refpairs', 'reference_set': 'refpairs',
             'retire_after_epochs': 1, 'run_steps': {'equil': 100, 'prod': 400},
             'advance': {'type': 'pairs_resolved', 'fraction': 1.0, 'successes': 99}},
            {'name': 'groups', 'epochs': 1, 'combo_set': 'refpairs', 'group_set': 'groups',
             'reference_set': 'refpairs', 'group_ready_fraction': 0.0,
             'advance': {'type': 'groups_done'}}]}
    torch.manual_seed(0)
    run_training(_write_config(tmp_path, cfg))

    hist = json.loads((tmp_path / 'ck' / 'system_stages.json').read_text())['sysA']['history']
    assert hist[0]['stage'] == 'pairs' and hist[0]['reason'] == 'pool_empty'
    assert hist[0]['epochs'] < 5
    assert 'nothing left to run in stage pairs' in (tmp_path / 'ck' / 'training.log').read_text()


def test_run_training_resumes_and_finishes_with_no_epochs_left(tmp_path, fake_cluster):
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    cfg = _config(tmp_path, [sys_a], validation_per_system=0)
    cfg['bandit'] = {'algorithm': 'reinforce'}
    cfg['training']['context_baseline'] = {'enabled': True}
    cfg['curriculum'] = {'enabled': True, 'max_train_combos_per_stage': 2, 'stages': [
        {'name': 's1', 'epochs': 2, 'min_sites': 1, 'max_sites': 1, 'min_subs_per_site': 2,
         'max_subs_per_site': 2}]}
    path = _write_config(tmp_path, cfg)
    torch.manual_seed(0)
    run_training(path)
    ck = tmp_path / 'ck'
    names = sorted(p.name for p in ck.glob('checkpoint_*.pt'))
    assert names == ['checkpoint_000.pt', 'checkpoint_001.pt']
    # Resuming a finished run trains no epoch and still saves the final model
    # (with the context baseline) -- this used to raise NameError.
    (ck / 'final_model.pt').unlink()
    run_training(path)
    final = torch.load(ck / 'final_model.pt', weights_only=False)
    assert final['all_stats'] == [] and 'baseline_state_dict' in final


def test_failed_group_resolves_its_reference_pairs_in_a_groups_only_stage(tmp_path, fake_cluster):
    """group_reopen_set: a group failing group_max_failures runs sends only its
    reference pairs back; they run although the stage has no pair pool, and
    the group runs again once they are resolved (or retired)."""
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    sys_a['combo_sets'] = {'groups': [{1: [1, 2, 3]}], 'no_pairs': [],
                           'refpairs': {'pairs_of': 'groups', 'reference_only': True}}
    sys_a['export_combo_set'] = 'groups'
    cfg = _hindsight(_config(tmp_path, [sys_a], validation_per_system=0))
    cfg['curriculum'] = {
        'enabled': True, 'per_system': True, 'max_train_combos_per_stage': 10,
        'stages': [{
            'name': 'groups_only', 'epochs': 4, 'combo_set': 'no_pairs', 'group_set': 'groups',
            'reference_set': 'refpairs', 'group_ready_fraction': 0.0,
            'group_max_failures': 1, 'group_reopen_set': 'refpairs', 'retire_after_epochs': 2,
            'run_steps': {'equil': 100, 'prod': 400}, 'explore_min_transitions': 1,
            'explore_min_fraction': 0.0,
            # the fake runs carry no endpoint counts: every group run fails
            'advance': {'type': 'groups_done', 'successes': 1,
                        'production': {'min_end_share': 0.02}}}]}
    torch.manual_seed(0)
    run_training(_write_config(tmp_path, cfg))

    out = Path(sys_a['out_dir'])
    group = out / 'group01_site1_subs_1_2_3'
    runs = sorted(p.name for p in group.glob('run_*'))
    # epoch 0 fails; epochs 1-2 the group waits while only its reference pairs
    # (with substituent 1) run; once they are resolved or retired
    # (retire_after_epochs: 2) the group runs again
    assert runs[0] == 'run_000' and 'run_001' not in runs and len(runs) >= 2
    pairs = sorted(p.parent.name for p in out.glob('pair*/run_*'))
    assert pairs and all('subs_1_' in c for c in pairs)
    assert not list(out.glob('pair*/run_000'))
    log_text = (tmp_path / 'ck' / 'epoch_summary.log').read_text()
    assert 'Groups back to pairs: sysA/group01 (2 pairs reopened)' in log_text


def test_group_route_sends_an_unsampled_group_to_its_pairs(tmp_path, fake_cluster):
    """group_route: after check_runs runs with fewer than min_sampled of its
    substituents sampled (the fake runs carry no endpoint counts: none are),
    the reference pairs of its unsampled substituents reopen and it waits
    until pairs_release of them settle, then runs again."""
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    sys_a['combo_sets'] = {'groups': [{1: [1, 2, 3]}], 'no_pairs': [],
                           'refpairs': {'pairs_of': 'groups', 'reference_only': True}}
    sys_a['export_combo_set'] = 'groups'
    cfg = _hindsight(_config(tmp_path, [sys_a], validation_per_system=0))
    cfg['curriculum'] = {
        'enabled': True, 'per_system': True, 'max_train_combos_per_stage': 10,
        'stages': [{
            'name': 'groups_only', 'epochs': 5, 'combo_set': 'no_pairs', 'group_set': 'groups',
            'reference_set': 'refpairs', 'group_ready_fraction': 0.0,
            'group_reopen_set': 'refpairs', 'retire_after_epochs': 1,
            'run_steps': {'equil': 100, 'prod': 400}, 'explore_min_transitions': 1,
            'explore_min_fraction': 0.0,
            'group_route': {'check_runs': 1, 'min_sampled': 0.5, 'pairs_release': 0.5},
            'advance': {'type': 'groups_done', 'successes': 1,
                        'production': {'min_end_share': 0.02}}}]}
    torch.manual_seed(0)
    run_training(_write_config(tmp_path, cfg))

    out = Path(sys_a['out_dir'])
    group = out / 'group01_site1_subs_1_2_3'
    runs = sorted(p.name for p in group.glob('run_*'))
    # epoch 0 fails the check; epoch 1 its reference pairs run while it waits;
    # once they retire (retire_after_epochs: 1) it runs again
    assert runs[0] == 'run_000' and 'run_001' not in runs and len(runs) >= 2
    assert sorted(p.parent.name for p in out.glob('pair*/run_001'))
    log_text = (tmp_path / 'ck' / 'epoch_summary.log').read_text()
    assert 'Groups back to pairs: sysA/group01' in log_text


def test_failed_group_keeps_running_with_its_reference_pairs_alongside(tmp_path, fake_cluster):
    """group_reopen_hold: false: the failing group runs every epoch while its
    reopened reference pairs run next to it."""
    sys_a, _ = make_system(tmp_path, 'sysA', [(1, [1, 2, 3])])
    sys_a['combo_sets'] = {'groups': [{1: [1, 2, 3]}], 'no_pairs': [],
                           'refpairs': {'pairs_of': 'groups', 'reference_only': True}}
    sys_a['export_combo_set'] = 'groups'
    cfg = _hindsight(_config(tmp_path, [sys_a], validation_per_system=0))
    cfg['curriculum'] = {
        'enabled': True, 'per_system': True, 'max_train_combos_per_stage': 10,
        'stages': [{
            'name': 'groups_only', 'epochs': 3, 'combo_set': 'no_pairs', 'group_set': 'groups',
            'reference_set': 'refpairs', 'group_ready_fraction': 0.0,
            'group_max_failures': 1, 'group_reopen_set': 'refpairs',
            'group_reopen_hold': False, 'retire_after_epochs': 2,
            'run_steps': {'equil': 100, 'prod': 400},
            'advance': {'type': 'groups_done', 'successes': 1,
                        'production': {'min_end_share': 0.02}}}]}
    torch.manual_seed(0)
    run_training(_write_config(tmp_path, cfg))

    out = Path(sys_a['out_dir'])
    group = out / 'group01_site1_subs_1_2_3'
    assert sorted(p.name for p in group.glob('run_*')) == ['run_000', 'run_001', 'run_002']
    pairs = sorted(p.parent.name for p in out.glob('pair*/run_001'))
    assert len(pairs) == 2 and all('subs_1_' in c for c in pairs)
    log_text = (tmp_path / 'ck' / 'epoch_summary.log').read_text()
    assert 'Pairs alongside groups: sysA/group01 (2 pairs reopened)' in log_text
    assert 'Groups back to pairs' not in log_text
