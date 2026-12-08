"""Tests for the stage run-length settings: workflow_utils.run_length, the
lengths training_loop.run_steps gives each kind of run, and short runs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from mllf.cb import epoch_runs
from mllf.cb import training_loop as tl
from mllf.cb.workflow_utils import run_length


TPL = {'equil': 125000, 'prod': 375000, 'timestep': 0.002}     # 0.25 + 0.75 ns
GROUP = 'group01_site1_subs_1_2_3'
PAIR = 'pair01_site1_subs_1_2'


def test_run_length_reads_steps_ns_of_each_and_total_ns():
    assert run_length({'equil': 100, 'prod': 300}) == (100, 300)
    assert run_length({'equil_ns': 0.25, 'prod_ns': 1.0}, TPL) == (125000, 500000)
    # the whole run, split as the template splits its own (1:3)
    assert run_length({'ns': 0.5}, TPL) == (62500, 187500)
    # without a template: 2 fs steps, a quarter equilibration
    assert run_length({'ns': 1.0}) == (125000, 375000)
    assert run_length(None) is None and run_length({}) is None


@pytest.mark.parametrize('spec', [0.5, {'ns': 0.0}, {'equil': 10}, {'equil': -1, 'prod': 5},
                                  {'ns': 'half'}])
def test_run_length_refuses_unreadable_settings(spec):
    with pytest.raises(ValueError):
        run_length(spec)


def _run(tmp_path, stage, mode=None, monkeypatch=None):
    (tmp_path / 'msld_flat.py').write_text("timestep = 0.002\nesteps = 125000\nnsteps = 375000\n")
    route = {GROUP: {'mode': mode}} if mode else {}
    run = SimpleNamespace(per_system=True, stages=[stage], bandit_state={},
                          systems_cfg=[{'name': 's', 'input_dir': str(tmp_path)}],
                          stage_state={'s': {'stage': 0, 'done': False, 'group_route': route}})
    monkeypatch.setattr(tl, '_group_names', lambda run, sn: {GROUP})
    return run


def test_full_run_steps_set_groups_and_pairs_without_their_own_length(tmp_path, monkeypatch):
    stage = {'name': 'g', 'full_run_steps': {'ns': 0.5}}
    run = _run(tmp_path, stage, monkeypatch=monkeypatch)
    plan = SimpleNamespace()
    assert tl.run_steps(run, plan, 's', GROUP) == (62500, 187500)
    assert tl.run_steps(run, plan, 's', PAIR) == (62500, 187500)
    assert tl.full_run_steps(run, 's') == (62500, 187500)
    stage['group_run_steps'] = {'equil_ns': 0.1, 'prod_ns': 0.2}
    assert tl.run_steps(run, plan, 's', GROUP) == (50000, 100000)


def test_long_runs_take_long_run_steps_else_twice_the_group_run(tmp_path, monkeypatch):
    stage = {'name': 'g', 'group_run_steps': {'ns': 0.5}, 'group_route': {'long_factor': 2.0}}
    run = _run(tmp_path, stage, mode='long', monkeypatch=monkeypatch)
    plan = SimpleNamespace()
    assert tl.run_steps(run, plan, 's', GROUP) == (62500, 437500)            # 1 ns in all
    stage['group_route']['long_run_steps'] = {'ns': 3.0}
    assert tl.run_steps(run, plan, 's', GROUP) == (375000, 1125000)


def test_without_settings_every_run_keeps_the_template_length(tmp_path, monkeypatch):
    run = _run(tmp_path, {'name': 'g'}, monkeypatch=monkeypatch)
    plan = SimpleNamespace()
    assert tl.run_steps(run, plan, 's', GROUP) is None
    assert tl.run_steps(run, plan, 's', PAIR) is None
    assert tl.full_run_steps(run, 's') is None


def test_an_unreadable_length_stops_the_run_naming_stage_and_key():
    stages = [{'name': 'ok', 'run_steps': {'equil': 1, 'prod': 3}},
              {'name': 'bad', 'group_route': {'long_run_steps': {'minutes': 5}}}]
    with pytest.raises(ValueError, match="'bad' group_route.long_run_steps"):
        tl._check_run_lengths(stages)
    tl._check_run_lengths(stages[:1])


@pytest.mark.parametrize('full, ns, short', [(None, 0.4, True), (None, 0.5, False),
                                             ((25000, 75000), 0.1, False),
                                             ((25000, 75000), 0.04, True)])
def test_short_runs_are_judged_against_the_full_length(monkeypatch, full, ns, short):
    # template 1 ns; full_run_steps (0.2 ns here) moves the line to 0.1 ns
    monkeypatch.setattr(epoch_runs, 'simulated_ns', lambda path: ns)
    fake = SimpleNamespace(
        opts=SimpleNamespace(run_steps_fn=lambda s, c: None, full_steps_fn=lambda s: full),
        sys_cfg=lambda combo: {'name': 's'}, template=lambda cfg: TPL)
    assert epoch_runs.EpochRun.is_short_run(fake, Path('c'), Path('c/run_000')) is short
