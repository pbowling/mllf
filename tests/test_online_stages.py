"""Multi-substituent hindsight, the per-site b fit, the cost ledger, per-system
stages and the final-bias export's labelling."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from mllf.cb import system_stages as ss
from mllf.cb import training_loop as tl
from mllf.cb.cost_ledger import alf_cost, record_runs, simulated_ns, summarize_ledger
from mllf.cb.export_biases import (
    UNCONVERGED_SUFFIX,
    best_group_run,
    input_dir_labels,
    label_group_export,
)
from mllf.cb.hindsight import (
    KB_KCAL,
    OFFSET_KEY,
    depth_config,
    depth_end_hindsight,
    endpoint_depth,
    hindsight_targets,
    lambda_states,
    linear_edge_variance,
    linear_hindsight,
    pair_key,
    pair_succeeded,
    record_pair_outcomes,
    uncrossed_pairs,
)
from mllf.cb.workflow_utils import set_msld_steps, template_steps
from mllf.file_handling import combo_sets as cs
from mllf.file_handling.manifests import build_combo_dir_lookup, ensure_combo_dir_exists
from mllf.file_handling.read_output import parse_endpoint_entries, parse_endpoint_nodes
from mllf.file_handling.write_bias_coeff import fit_site_b, write_variables_from_actions


KT = KB_KCAL * 298.15
# One site, three substituents: every directed edge.
EI3 = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]])


def _applied(n, b=None):
    z = [[0.0] * n for _ in range(n)]
    return {'b': b or [0.0] * n, 'c': z, 'x': z, 's': z}


# Item 1: pairs that exchange through other substituents

def test_linear_measured_through_other_substituents():
    # Both sampled, no direct transitions, but each exchanged with the site.
    t, v = linear_hindsight(0.0, 100, 50, 0, KT, node_transitions=(10, 10))
    assert t == pytest.approx(-KT * math.log(50 / 100))
    assert v < (3.0 / 2.0) ** 2          # tighter than a directional step


def test_linear_still_directional_when_a_side_unsampled():
    t, v = linear_hindsight(0.0, 100, 0, 0, KT, node_transitions=(10, 0))
    assert t == pytest.approx(3.0)          # step toward the unsampled substituent


def test_hindsight_targets_three_sub_pair_without_direct_crossings():
    saved = {'populations': [100, 80, 60],
             'transition_pairs': {'2_3': 10, '2_4': 10, '3_4': 0}}
    t, v, d = hindsight_targets(EI3, _applied(3), saved, barrier_target=1.2,
                                return_directional=True)
    k = 3                                 # edge 1 -> 2
    assert not bool(d[k, 0])
    assert float(t[k, 0]) == pytest.approx(-KT * math.log(60 / 80))
    # Each of nodes 1 and 2 exchanged 10 times (with node 0).
    step = -KT * math.log(60 / 80)
    assert float(v[k, 0]) == pytest.approx(KT ** 2 * (2 / 10 + 2 / 10) + 0.35 ** 2
                                           + (0.25 * step) ** 2)


def test_uncrossed_only_when_whole_site_stuck():
    moving = {'populations': [100, 80, 0],
              'transition_pairs': {'2_3': 10, '2_4': 0, '3_4': 0}}
    assert not uncrossed_pairs(EI3, moving).any()
    stuck = {'populations': [100, 0, 0],
             'transition_pairs': {'2_3': 0, '2_4': 0, '3_4': 0}}
    flags = uncrossed_pairs(EI3, stuck)
    assert flags.tolist() == [True, True, True, False, True, False]


def test_two_sub_uncrossed_unchanged():
    ei = torch.tensor([[0, 1], [1, 0]])
    saved = {'populations': [100, 0], 'transition_pairs': {'2_3': 0}}
    assert uncrossed_pairs(ei, saved).all()


def test_pair_succeeded_uses_node_transitions_on_larger_site():
    saved = {'populations': [100, 80, 60],
             'transition_pairs': {'2_3': 12, '2_4': 12, '3_4': 0}}
    assert pair_succeeded(saved, 1, 2, site=[0, 1, 2])
    assert not pair_succeeded(saved, 1, 2)          # direct count alone: 0


# Item 2: pinned / stranded on larger sites

def test_pinned_only_for_pairs_with_the_starting_substituent():
    ep = {'edge': 1000, 'at_lo': 1000, 'near_lo': 0, 'near_hi': 0, 'at_hi': 0}
    saved = {'populations': [100, 0, 0], 'endpoint_pairs': {'2_3': ep, '2_4': ep, '3_4': {}}}
    pinned, stranded = lambda_states(EI3, saved)
    assert pinned.tolist() == [True, True, True, False, True, False]
    assert not stranded.any()               # 1-2 was simply never reached


def test_stranded_only_when_no_substituent_sampled():
    pinned, stranded = lambda_states(EI3, {'populations': [0, 0, 0]})
    assert stranded.all() and not pinned.any()
    _, stranded = lambda_states(EI3, {'populations': [0, 50, 0]})
    assert not stranded.any()


def test_two_sub_pinned_and_stranded_unchanged():
    ei = torch.tensor([[0, 1], [1, 0]])
    ep = {'edge': 1000, 'at_lo': 995, 'near_lo': 5, 'near_hi': 0, 'at_hi': 0}
    pinned, _ = lambda_states(ei, {'populations': [100, 0], 'endpoint_pairs': {'2_3': ep}})
    assert pinned.all()
    _, stranded = lambda_states(ei, {'populations': [0, 0]})
    assert stranded.all()


# Item 3: b from every within-site edge

def test_fit_site_b_consistent_differences_exact():
    lin = {(0, 1): 1.0, (1, 0): -1.0, (0, 2): 3.0, (2, 0): -3.0, (1, 2): 2.0, (2, 1): -2.0}
    b, fit = fit_site_b([0, 1, 2], lin)
    assert b[0] == 0.0 and b[1] == pytest.approx(1.0) and b[2] == pytest.approx(3.0)
    assert fit['rms'] == pytest.approx(0.0, abs=1e-9)


def test_fit_site_b_uses_non_reference_edges_and_weights():
    # The model says 0->2 is 3, but 0->1->2 says 1 + 4 = 5; the well-measured
    # 1->2 pair (small variance) pulls b[2] toward the path.
    lin = {(0, 1): 1.0, (1, 0): -1.0, (0, 2): 3.0, (2, 0): -3.0, (1, 2): 4.0, (2, 1): -4.0}
    var = {e: 9.0 for e in lin}
    var[(1, 2)] = var[(2, 1)] = 0.01
    b_eq, fit = fit_site_b([0, 1, 2], lin)
    b_w, _ = fit_site_b([0, 1, 2], lin, var)
    assert 3.0 < b_eq[2] < 5.0 and fit['rms'] > 0
    assert b_w[2] - b_w[1] == pytest.approx(4.0, abs=0.05)


def test_fit_site_b_pair_is_direction_mean():
    b, _ = fit_site_b([0, 1], {(0, 1): 2.0, (1, 0): -1.0})
    assert b[1] == pytest.approx(1.5)


def test_write_variables_uses_all_edges(tmp_path):
    data = SimpleNamespace(x=torch.zeros(3, 4), edge_index=EI3, edge_type=None)
    extras = {'relation_names': ['linear', 'quadratic', 'skew', 'end'],
              'base_relation_map': {}, 'nsubs_per_site': [3]}
    actions = torch.zeros(6, 4)
    actions[:, 0] = torch.tensor([1.0, 3.0, -1.0, 4.0, -3.0, -4.0])
    write_variables_from_actions(str(tmp_path), data, extras, actions)
    ns = {}
    exec((tmp_path / 'variables.py').read_text(), ns)
    b = yaml.safe_load(ns['bias_string'])['b'][0]
    assert b[0] == 0.0 and 3.0 < b[2] < 5.0     # not the reference edge's 3.0 alone
    assert (tmp_path / 'b_fit.json').exists()


def test_linear_edge_variance_uses_pair_observations():
    labels = [(1, 1), (1, 2), (1, 3)]
    key, _ = pair_key('sys', (1, 2), (1, 3))
    state = {OFFSET_KEY: {key: {'linear': [[1.0, 0.25, False]]}}}
    v = linear_edge_variance(state, 'sys', labels, EI3)
    assert float(v[3]) < 0.25 and float(v[0]) == pytest.approx(9.0)


# Item 12: cost ledger

_OUT = """ header
   NSTEP =   125000    NSAVC =     1000    NSAVV =       10
 ...
  TIME STEP =  4.09097E-02 AKMA       2.00000E-03 PS
   NSTEP =   375000    NSAVC =     1000    NSAVV =       10
  TIME STEP =  4.09097E-02 AKMA       2.00000E-03 PS
"""


def test_simulated_ns_sums_dynamics_calls(tmp_path):
    (tmp_path / 'output.out').write_text(_OUT)
    assert simulated_ns(tmp_path / 'output.out') == pytest.approx(1.0)
    assert simulated_ns(tmp_path / 'missing') is None


def test_ledger_records_once_and_summarizes(tmp_path):
    run = tmp_path / 'combo' / 'run_000'
    run.mkdir(parents=True)
    (run / 'output.out').write_text(_OUT)
    ledger = tmp_path / 'cost_ledger.json'
    assert record_runs(ledger, [('sysA', str(run), True)], 'train', 0, {'sysA': 'pairs'}) == 1
    assert record_runs(ledger, [('sysA', str(run), True)], 'train', 0, {'sysA': 'pairs'}) == 0
    summ = summarize_ledger(json.loads(ledger.read_text()))
    assert summ['sysA']['stages']['pairs'] == {'runs': 1, 'ns': pytest.approx(1.0)}


def test_alf_cost_follows_metadata_source(tmp_path):
    src = tmp_path / 'alf' / 'run1'
    src.mkdir(parents=True)
    (src / 'output').write_text(_OUT)
    ds = tmp_path / 'pretraining' / 'sys_group1'
    (ds / 'run1').mkdir(parents=True)
    (ds / 'run1' / 'metadata.json').write_text('{"source_run_dir": "%s"}' % src)
    (ds / 'run2').mkdir()
    cost = alf_cost([ds])['sys_group1']
    assert cost == {'runs': 1, 'ns': pytest.approx(1.0), 'missing': 1}


# Items 4-5: per-system stages

STAGES = [
    {'name': 'pairs', 'epochs': 5, 'systems': ['a'],
     'advance': {'type': 'pairs_resolved', 'fraction': 0.5}},
    {'name': 'site', 'epochs': 3, 'advance': {'type': 'combos_balanced', 'fraction': 1.0}},
]


def test_init_state_skips_stages_a_system_is_not_in():
    st = ss.init_state(['a', 'b'], STAGES)
    assert st['a']['stage'] == 0 and st['b']['stage'] == 1


def test_combo_pair_keys_from_name():
    keys = ss.combo_pair_keys('s', '/x/comb_0012_site1_subs_3_1_5__site2_subs_2_4')
    assert set(keys) == {'s|s1|1|3', 's|s1|3|5', 's|s1|1|5', 's|s2|2|4'}


def test_pair_resolved_needs_stage_successes_and_narrow_offset():
    entry = {'stages': {'pairs': {'visits': 3, 'successes': 2}}}
    assert ss.pair_resolved(entry, 'pairs', successes=2)
    assert not ss.pair_resolved(entry, 'site', successes=2)
    assert not ss.pair_resolved(entry, 'pairs', 2, max_offset_sd={'linear': 1.0})
    entry['linear'] = [[0.5, 0.1, False]]
    assert ss.pair_resolved(entry, 'pairs', 2, max_offset_sd={'linear': 1.0})


def test_record_pair_outcomes_counts_per_stage():
    ei = torch.tensor([[0, 1], [1, 0]])
    saved = {'populations': [100, 100], 'transition_pairs': {'2_3': 20}}
    state = {}
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, saved, stage='pairs')
    entry = state[OFFSET_KEY]['s|s1|1|2']
    assert entry['stages']['pairs'] == {'visits': 1, 'successes': 1}


def test_pairs_progress_pool_and_visited():
    state = {OFFSET_KEY: {'s|s1|1|2': {'stages': {'pairs': {'visits': 2, 'successes': 2}}},
                          's|s1|1|3': {'stages': {'pairs': {'visits': 1, 'successes': 0}}}}}
    keys = ['s|s1|1|2', 's|s1|1|3', 's|s1|2|3']
    assert ss.pairs_progress(state, keys, 'pairs', {}) == (1, 3)
    assert ss.pairs_progress(state, keys, 'pairs', {'scope': 'visited'}) == (1, 2)


def test_site_balanced():
    good = {'populations': [100, 90, 80, 50, 60], 'transitions': [20, 15]}
    assert ss.site_balanced(good, [3, 2])
    assert not ss.site_balanced({**good, 'populations': [100, 90, 5, 50, 60]}, [3, 2])
    assert not ss.site_balanced({**good, 'transitions': [20, 3]}, [3, 2])


def test_advance_through_stages_to_done():
    st = ss.init_state(['a'], STAGES)['a']
    st['stage_epochs'] = 2
    assert ss.advance(st, STAGES, 'a', 4, 'criterion', (3, 4)) == 1
    assert st['stage_epochs'] == 0 and st['history'][0]['reason'] == 'criterion'
    assert ss.advance(st, STAGES, 'a', 7, 'max_epochs') is None
    assert st['done'] and st['converged'] is False
    st2 = ss.init_state(['b'], STAGES)['b']
    ss.advance(st2, STAGES, 'b', 2, 'epochs')       # a stage without a criterion
    assert st2['done'] and st2['converged'] is None


def test_advance_clears_group_holds():
    """A group held on its reopened pairs (group_max_failures) is not held into
    the next stage, which may have no pair runs to free it."""
    st = ss.init_state(['a'], STAGES)['a']
    st['group_hold'] = {'group01': ['a|s1|1|2']}
    st['groups_done'] = {'group02': 'run_003'}
    ss.advance(st, STAGES, 'a', 4, 'max_epochs')
    assert 'group_hold' not in st and st['groups_done'] == {'group02': 'run_003'}


def test_criterion_met_respects_min_combos():
    assert ss.criterion_met({'fraction': 0.5}, 1, 2)
    assert not ss.criterion_met({'type': 'combos_balanced', 'min_combos': 3}, 2, 2)
    assert not ss.criterion_met({}, 0, 0)


# Item 13: export labels for a system input dir

def test_input_dir_labels_sorted_numerically(tmp_path):
    prep = tmp_path / 'prep'
    prep.mkdir()
    for name in ['site1_sub10_frag.pdb', 'site1_sub2_frag.pdb', 'site2_sub1_frag.pdb',
                 'site1_sub1_frag.pdb']:
        (prep / name).write_text('')
    assert input_dir_labels(tmp_path) == [(1, 1), (1, 2), (1, 10), (2, 1)]


# Item 7: explicit combo sets from ALF groups

def _rtf(path, source, atoms):
    lines = ['* stream', f'* (fragment from {source})', '*', 'PRES S1S1 0.0']
    lines += [f'ATOM {n} {t} {q:.6f}' for n, t, q in atoms]
    path.write_text('\n'.join(lines) + '\n')


def _alf_group(root, name, nodes):
    """An ALF group whose fragments are written with LOCAL numbering
    (site1_sub1..n), as some groups were prepared."""
    src = root / 'alf_src' / name
    src.mkdir(parents=True)
    run = root / 'pretraining' / name / 'run1'
    run.mkdir(parents=True)
    sites = {}
    for n, (source, atoms) in enumerate(nodes, start=1):
        f = src / f'site1_sub{n}_pres.rtf'
        _rtf(f, source, atoms)
        sites[f'site1_sub{n}'] = {'site': 1, 'sub': n, 'filepath': str(f)}
    (run / 'graph_info.json').write_text(__import__('json').dumps({'sites': sites}))


A = ('1', [('C1', 'CG2R61', -0.1)])
B = ('2', [('C1', 'CG2R61', -0.2)])
C = ('3', [('C1', 'CG2R61', -0.3)])
D = ('4', [('N1', 'NG2R50', -0.4)])


def _system(root):
    prep = root / 'sys' / 'prep'
    prep.mkdir(parents=True)
    for n, (source, atoms) in enumerate([A, B, C, D], start=1):
        _rtf(prep / f'site1_sub{n}_pres.rtf', source, atoms)
    return root / 'sys'


def test_alf_groups_matched_by_content_not_name(tmp_path):
    sysdir = _system(tmp_path)
    _alf_group(tmp_path, 'sysA_group1', [A, B, C])
    _alf_group(tmp_path, 'sysA_group2', [A, D, ('9', [('X', 'Y', 0.0)])])   # local numbering
    groups, warns = cs.read_alf_groups('sysA', tmp_path / 'pretraining', sysdir)
    assert groups == [{1: [1, 2, 3]}, {1: [1, 4]}]
    assert any('matches no substituent' in w for w in warns)


def test_alf_group_from_another_prep_matched_by_source_and_types(tmp_path):
    # mllf prep tags fragments with the ligand name and renumbers atoms in every build;
    # a group prepared on its own also renormalizes charges against its own substituents
    prep = tmp_path / 'sysG' / 'prep'
    prep.mkdir(parents=True)
    system = [('L27', [('C031', 'CG2R61', -0.115), ('H032', 'HGR61', 0.115)]),
              ('p1_oh', [('C033', 'CG2R61', 0.11), ('O034', 'OG311', -0.53)]),
              ('m1_oh', [('C035', 'CG2R61', 0.11), ('O036', 'OG311', -0.53)])]
    for n, (source, atoms) in enumerate(system, start=1):
        _rtf(prep / f'site1_sub{n}_pres.rtf', source, atoms)
    _alf_group(tmp_path, 'sysG_group1', [
        ('L27', [('C029', 'CG2R61', -0.115), ('H030', 'HGR61', 0.115)]),
        ('m1_oh', [('C031', 'CG2R61', 0.112), ('O032', 'OG311', -0.532)])])
    groups, warns = cs.read_alf_groups('sysG', tmp_path / 'pretraining', tmp_path / 'sysG')
    assert groups == [{1: [1, 3]}]
    assert any('charges differ by up to 0.002' in w for w in warns)


def test_source_and_types_fallback_needs_a_source_tag(tmp_path):
    prep = tmp_path / 'sysH' / 'prep'
    prep.mkdir(parents=True)
    for n, atoms in enumerate([[('C1', 'CG2R61', -0.1)], [('C2', 'CG2R61', -0.2)]], start=1):
        (prep / f'site1_sub{n}_pres.rtf').write_text(
            '\n'.join(['* stream', 'PRES S1S1 0.0'] + [f'ATOM {a} {t} {q}' for a, t, q in atoms]))
    _alf_group(tmp_path, 'sysH_group1', [('7', [('C9', 'CG2R61', -0.1)]),
                                         ('8', [('C8', 'CG2R61', -0.2)])])
    groups, warns = cs.read_alf_groups('sysH', tmp_path / 'pretraining', tmp_path / 'sysH')
    assert groups == []                      # no source tags in the system: nothing to match on
    assert sum('matches no substituent' in w for w in warns) == 2


E = ('5', [('S1', 'SG2R50', -0.5)])


def _two_site_system(root):
    """Site 1: A, B, C; site 2: D, E (system numbering)."""
    prep = root / 'sys2' / 'prep'
    prep.mkdir(parents=True)
    for site, frags in ((1, [A, B, C]), (2, [D, E])):
        for n, (source, atoms) in enumerate(frags, start=1):
            _rtf(prep / f'site{site}_sub{n}_pres.rtf', source, atoms)
    return root / 'sys2'


def _core_subs(root, name, fragment):
    """Record in an ALF dataset the fragment its runs held fixed in the core."""
    ds = root / 'pretraining' / name
    (ds / 'prep').mkdir(parents=True, exist_ok=True)
    _rtf(ds / 'prep' / 'core_site1_pres.rtf', *fragment)
    (ds / cs.CORE_SUBS_FILE).write_text(json.dumps({'fragments': ['prep/core_site1_pres.rtf']}))


def test_alf_group_core_follows_core_subs_json(tmp_path):
    # A site-2 group (local numbering) whose runs held site 1 at C, not at A
    sysdir = _two_site_system(tmp_path)
    _alf_group(tmp_path, 'sysD_group1', [D, E])
    _core_subs(tmp_path, 'sysD_group1', C)
    _alf_group(tmp_path, 'sysD_group2', [A, B])       # no record: the default core
    groups, cores, _ = cs.read_alf_groups('sysD', tmp_path / 'pretraining', sysdir,
                                          with_core=True)
    assert groups == [{2: [1, 2]}, {1: [1, 2]}]
    assert cores == [{1: 3}, {}]
    entry = {'name': 'sysD', 'input_dir': str(sysdir), 'out_dir': str(tmp_path / 'out'),
             'combo_sets': {'groups': 'alf_groups', 'refs': 'alf_group_ref_pairs'}}
    registry = {}
    sets, _ = cs.build_combo_sets(entry, tmp_path / 'pretraining', registry=registry)
    assert registry[sets['groups'][0]]['core_subs'] == {1: 3}
    assert 'core_subs' not in registry[sets['groups'][1]]
    # Pairs are our own runs: a left-out site keeps its first substituent.
    assert not any('core_subs' in registry[p] for p in sets['refs'])


def test_alf_group_core_at_a_perturbed_site_raises(tmp_path):
    sysdir = _two_site_system(tmp_path)
    _alf_group(tmp_path, 'sysE_group1', [A, B])
    _core_subs(tmp_path, 'sysE_group1', C)            # site 1, which the group perturbs
    with pytest.raises(ValueError, match='perturbs'):
        cs.read_alf_groups('sysE', tmp_path / 'pretraining', sysdir, with_core=True)


def test_alf_group_core_matching_no_substituent_raises(tmp_path):
    sysdir = _two_site_system(tmp_path)
    _alf_group(tmp_path, 'sysF_group1', [D, E])
    _core_subs(tmp_path, 'sysF_group1', ('9', [('X', 'Y', 0.0)]))
    with pytest.raises(ValueError, match='cannot be replicated'):
        cs.read_alf_groups('sysF', tmp_path / 'pretraining', sysdir, with_core=True)


def test_group_pairs_reference_only():
    g = [{1: [3, 1, 2]}, {1: [3, 4]}]
    assert cs.group_pairs(g) == [(1, 3, 1), (1, 3, 2), (1, 1, 2), (1, 3, 4)]
    assert cs.group_pairs(g, reference_only=True) == [(1, 3, 1), (1, 3, 2), (1, 3, 4)]


def test_group_combo_info_names_parse_back():
    info = cs.group_combo_info('group', 1, {1: [3, 2], 2: [15, 6]}, '/out')
    assert info['subs'] == [3, 2, 15, 6] and info['subs_per_site_counts'] == (2, 2)
    assert ss.combo_sites(info['path']) == [(1, [3, 2]), (2, [15, 6])]


def test_build_combo_sets_registers_for_creation(tmp_path):
    sysdir = _system(tmp_path)
    _alf_group(tmp_path, 'sysB_group1', [A, B, C])
    entry = {'name': 'sysB', 'input_dir': str(sysdir), 'out_dir': str(tmp_path / 'out'),
             'combo_sets': {'refs': 'alf_group_ref_pairs', 'groups': 'alf_groups'}}
    registry = {}
    sets, _ = cs.build_combo_sets(entry, tmp_path / 'pretraining', registry=registry)
    assert len(sets['refs']) == 2 and len(sets['groups']) == 1
    assert set(registry) == set(sets['refs']) | set(sets['groups'])
    lookup = build_combo_dir_lookup(sets['groups'], {}, explicit=registry)
    assert lookup[sets['groups'][0]] is registry[sets['groups'][0]]
    # Without the registry nothing is recorded anywhere else.
    assert build_combo_dir_lookup(sets['groups'], {}) == {}


def test_explicit_combo_needs_its_info_to_be_created(tmp_path):
    entry = {'name': 'sysC', 'input_dir': str(tmp_path), 'out_dir': str(tmp_path / 'out'),
             'combo_sets': {'groups': [{1: [1, 2]}]}}
    registry = {}
    sets, _ = cs.build_combo_sets(entry, registry=registry)
    with pytest.raises(FileNotFoundError):        # no manifest metadata to fall back on
        ensure_combo_dir_exists(Path(sets['groups'][0]), entry, {})


def test_combos_progress_pool_scope():
    st = {'combos': {'g1': True}}
    assert ss.combos_progress(st, {}, ['g1', 'g2']) == (1, 2)
    assert ss.combos_progress(st, {'scope': 'visited'}, ['g1', 'g2']) == (1, 1)


def test_explicit_groups_and_their_pairs(tmp_path):
    entry = {'name': 'sysC', 'input_dir': str(tmp_path), 'out_dir': str(tmp_path / 'out'),
             'combo_sets': {'groups': [{1: [1, 2, 3, 4]}],
                            'ref_pairs': {'pairs_of': 'groups', 'reference_only': True}}}
    sets, _ = cs.build_combo_sets(entry)
    assert [p.split('/')[-1] for p in sets['ref_pairs']] == [
        'pair01_site1_subs_1_2', 'pair02_site1_subs_1_3', 'pair03_site1_subs_1_4']
    assert len(sets['groups']) == 1


# Short exploratory runs + full-length confirmation

_MSLD = """timestep = 0.002            # ps
esteps = 125000             # number of time steps for equilibration
nsteps = 375000             # number of time steps for production
"""


def test_set_msld_steps_and_template(tmp_path):
    (tmp_path / 'msld_flat.py').write_text(_MSLD)
    assert template_steps(tmp_path) == {'equil': 125000, 'prod': 375000, 'timestep': 0.002}
    assert set_msld_steps(tmp_path, 13000, 39000)
    assert template_steps(tmp_path)['equil'] == 13000 and template_steps(tmp_path)['prod'] == 39000
    assert '# number of time steps for production' in (tmp_path / 'msld_flat.py').read_text()
    assert not set_msld_steps(tmp_path, 13000, 39000)          # unchanged


def test_short_run_flags_confirm_not_success():
    ei = torch.tensor([[0, 1], [1, 0]])
    state = {}
    promising = {'populations': [100, 80], 'transition_pairs': {'2_3': 3}}
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, promising, stage='p', short=True)
    e = state[OFFSET_KEY]['s|s1|1|2']
    assert e['awaiting_confirm'] and e['stages']['p']['successes'] == 0
    assert not e['last_failed']
    # the confirming full-length run succeeds -> counts, flag cleared
    full_ok = {'populations': [100, 80], 'transition_pairs': {'2_3': 30}}
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, full_ok, stage='p')
    assert not e['awaiting_confirm'] and e['stages']['p']['successes'] == 1
    # a short run with too few crossings is not promising
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei,
                         {'populations': [100, 80], 'transition_pairs': {'2_3': 1}},
                         stage='p', short=True)
    assert not e['awaiting_confirm'] and e['last_failed']


def test_combo_pair_flags_and_resolved():
    state = {OFFSET_KEY: {
        's|s1|1|2': {'awaiting_confirm': True, 'stages': {'p': {'visits': 1, 'successes': 0}}},
        's|s1|1|3': {'stages': {'p': {'visits': 2, 'successes': 1}}}}}
    assert ss.combo_pair_flags(state, 's', '/x/pair01_site1_subs_1_2', 'p') == (True, False)
    assert ss.combo_pair_flags(state, 's', '/x/pair02_site1_subs_1_4', 'p') == (False, True)
    assert ss.combo_resolved(state, 's', '/x/pair03_site1_subs_1_3', 'p', {'successes': 1})
    assert not ss.combo_resolved(state, 's', '/x/pair01_site1_subs_1_2', 'p', {'successes': 1})


# Groups run when ready, retire once every substituent is sampled

def test_group_test_every_sub_sampled():
    sampled = {'populations': [5, 900, 1, 40, 2000], 'transitions': [0, 1]}
    # uneven, no transitions: still passes
    assert ss.site_balanced(sampled, [3, 2], 0.0, 0)
    assert not ss.site_balanced({**sampled, 'populations': [5, 900, 0, 40, 2000]}, [3, 2], 0.0, 0)
    assert not ss.site_balanced(sampled, [3, 2])               # the strict default still applies


def test_group_ready_needs_all_its_reference_pairs_resolved():
    ref = {'s|s1|1|2', 's|s1|1|3', 's|s1|1|4'}
    ok = {'stages': {'p': {'visits': 1, 'successes': 1}}}
    state = {OFFSET_KEY: {'s|s1|1|2': ok, 's|s1|1|3': ok,
                          's|s1|1|4': {'stages': {'p': {'visits': 3, 'successes': 0}}}}}
    adv = {'successes': 1}
    assert ss.group_ready(state, 's', '/x/group01_site1_subs_1_2_3', ref, 'p', adv)
    assert not ss.group_ready(state, 's', '/x/group02_site1_subs_1_2_4', ref, 'p', adv)


def test_short_test_without_balance_requirement():
    ei = torch.tensor([[0, 1], [1, 0]])
    state = {}
    lopsided = {'populations': [1000, 20], 'transition_pairs': {'2_3': 3}}   # each visited twice
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, lopsided, stage='p', short=True,
                         short_min_transitions=3, short_min_fraction=0.0)
    assert state[OFFSET_KEY]['s|s1|1|2']['awaiting_confirm']
    record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei,
                         {'populations': [1000, 20], 'transition_pairs': {'2_3': 2}}, stage='p',
                         short=True, short_min_transitions=3, short_min_fraction=0.0)
    assert not state[OFFSET_KEY]['s|s1|1|2']['awaiting_confirm']


def test_group_ready_fraction():
    ref = {'s|s1|1|2', 's|s1|1|3', 's|s1|1|4', 's|s1|1|5'}
    ok = {'stages': {'p': {'visits': 2, 'successes': 2}}}
    state = {OFFSET_KEY: {'s|s1|1|2': ok, 's|s1|1|3': ok, 's|s1|1|4': ok}}
    g = '/x/group01_site1_subs_1_2_3_4_5'
    assert ss.group_ready(state, 's', g, ref, 'p', {'successes': 2}, fraction=0.75)      # 3 of 4
    assert not ss.group_ready(state, 's', g, ref, 'p', {'successes': 2}, fraction=1.0)


def test_group_ready_held_fraction():
    # group_route: a group held on 4 reopened pairs returns once half are settled
    ok = {'stages': {'p': {'visits': 2, 'successes': 2}}}
    held = ['s|s1|1|2', 's|s1|1|3', 's|s1|1|4', 's|s1|1|5']
    state = {OFFSET_KEY: {'s|s1|1|2': ok}}
    g = '/x/group01_site1_subs_1_2_3_4_5'
    assert not ss.group_ready(state, 's', g, set(), 'p', {'successes': 2}, fraction=0.0,
                              held=held, held_fraction=0.5)          # 1 of 4
    state[OFFSET_KEY]['s|s1|1|3'] = ok
    assert ss.group_ready(state, 's', g, set(), 'p', {'successes': 2}, fraction=0.0,
                          held=held, held_fraction=0.5)              # 2 of 4
    assert not ss.group_ready(state, 's', g, set(), 'p', {'successes': 2}, fraction=0.0,
                              held=held)                             # default: every pair


def _route_saved(shares, entries):
    """epoch_results for a 1 ns production run: per node, its endpoint share and entries."""
    frames = ss.SAMPLED_FRAMES_PER_NS
    return {'endpoint_nodes': {'frames': frames,
                               'core': {str(i + 2): v * frames for i, v in enumerate(shares)},
                               'entries': {str(i + 2): e for i, e in enumerate(entries)}},
            'transition_pairs': {'2_3': 1}}


def test_group_route_keeps_a_large_group_on_long_runs_once_they_work():
    # two sites of 2: after check_runs (2) runs with 3 of 4 substituents sampled
    # the group gets long runs; a long run holding every endpoint share keeps
    # it on long runs (no return to full-length runs, where it may fail again)
    stage = {'name': 'g', 'advance': {'production': {'min_end_share': 0.02}},
             'group_route': {'check_runs': 2, 'min_sampled': 0.5, 'long_runs': 3}}
    st, rec = {}, tl.EpochRecord()
    cdir = Path('/x/group01_site1_subs_1_2__site2_subs_1_3')
    part = _route_saved([0.3, 0.3, 0.3, 0.0], [3, 3, 3, 0])
    for _ in range(2):
        tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    route = st['group_route'][cdir.name]
    assert route['mode'] == 'long' and route['runs'] == 0
    shares_met = _route_saved([0.3, 0.3, 0.3, 0.02], [3, 3, 3, 1])     # entries short
    tl._route_group(None, rec, 's', st, stage, cdir, shares_met, [2, 2])
    assert route['mode'] == 'long' and route['long_kept']
    assert any('stays on long runs' in m for m in rec.routed)
    for _ in range(5):              # no further routing while it stays long
        tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    assert route['mode'] == 'long' and len(rec.routed) == 2


def test_group_route_long_runs_without_improvement_reopen_pairs(monkeypatch):
    # after long_runs long runs no better than its full-length runs, the
    # substituents still unsampled in them have their reference pairs reopened
    stage = {'name': 'g', 'advance': {'production': {'min_end_share': 0.02}},
             'group_route': {'check_runs': 1, 'min_sampled': 0.5, 'long_runs': 2}}
    st, rec = {}, tl.EpochRecord()
    cdir = Path('/x/group01_site1_subs_1_2__site2_subs_1_3')
    part = _route_saved([0.3, 0.3, 0.3, 0.0], [3, 3, 3, 0])
    tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    sent = []
    monkeypatch.setattr(tl, '_route_to_pairs',
                        lambda run, rec, sn, st, stage, cdir, missing, why: sent.append(missing))
    for _ in range(2):
        tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    assert sent == [[3]]


def test_group_route_low_sampled_long_sends_a_small_group_to_long_runs(monkeypatch):
    # low_sampled: long: a one-site group of 3 (not large) with 1 of 3 sampled
    # gets long runs instead of its pairs
    stage = {'name': 'g', 'advance': {'production': {'min_end_share': 0.02}},
             'group_route': {'check_runs': 1, 'min_sampled': 0.5, 'low_sampled': 'long'}}
    st, rec = {}, tl.EpochRecord()
    cdir = Path('/x/group01_site1_subs_1_2_3')
    sent = []
    monkeypatch.setattr(tl, '_route_to_pairs', lambda *a: sent.append(a))
    tl._route_group(None, rec, 's', st, stage, cdir, _route_saved([0.3, 0.0, 0.0], [3, 0, 0]),
                    [3])
    assert st['group_route'][cdir.name]['mode'] == 'long' and not sent


def test_group_route_failing_pairs_alongside_return_the_group_to_full_length(monkeypatch):
    # failing_pairs: alongside: long runs that did not improve reopen the
    # unsampled substituents' pairs next to the group, which is not held
    stage = {'name': 'g', 'advance': {'production': {'min_end_share': 0.02}},
             'group_route': {'check_runs': 1, 'min_sampled': 0.5, 'long_runs': 2,
                             'failing_pairs': 'alongside'}}
    st, rec = {}, tl.EpochRecord()
    cdir = Path('/x/group01_site1_subs_1_2__site2_subs_1_3')
    part = _route_saved([0.3, 0.3, 0.3, 0.0], [3, 3, 3, 0])
    tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    sent = []
    monkeypatch.setattr(tl, '_pairs_alongside',
                        lambda run, rec, sn, stage, st, cdir, failing, why: sent.append(failing))
    for _ in range(2):
        tl._route_group(None, rec, 's', st, stage, cdir, part, [2, 2])
    route = st['group_route'][cdir.name]
    assert sent == [[3]] and route['mode'] == 'normal' and 'group_hold' not in st


def test_group_route_kept_check_runs_pairs_the_failing_substituents(monkeypatch):
    # a group kept on long runs that has not passed after kept_check_runs more
    # runs reopens the pairs of the substituents none of them sampled, and
    # stays on long runs
    stage = {'name': 'g', 'advance': {'production': {'min_end_share': 0.02}},
             'group_route': {'kept_check_runs': 2}}
    cdir = Path('/x/group01_site1_subs_1_2__site2_subs_1_3')
    st = {'group_route': {cdir.name: {'mode': 'long', 'runs': 3, 'long_kept': True}}}
    rec = tl.EpochRecord()
    sent = []
    monkeypatch.setattr(tl, '_pairs_alongside',
                        lambda run, rec, sn, stage, st, cdir, failing, why: sent.append(failing))
    tl._route_group(None, rec, 's', st, stage, cdir,
                    _route_saved([0.3, 0.3, 0.0, 0.0], [3, 3, 0, 0]), [2, 2])
    assert not sent
    tl._route_group(None, rec, 's', st, stage, cdir,
                    _route_saved([0.3, 0.0, 0.3, 0.0], [3, 0, 3, 0]), [2, 2])
    route = st['group_route'][cdir.name]
    assert sent == [[3]] and route['mode'] == 'long' and route['kept_runs'] == 0


def test_pairs_run_steps_set_the_length_of_reopened_pairs(monkeypatch):
    # group_route pairs_run_steps: a pair reopened for a group runs that long;
    # another pair keeps the stage's run_steps
    stage = {'name': 'g', 'run_steps': {'equil': 100, 'prod': 400},
             'group_route': {'pairs_run_steps': {'equil': 100, 'prod': 900}}}
    held, other = 'pair01_site1_subs_1_2', 'pair02_site1_subs_1_3'
    run = SimpleNamespace(per_system=True, stages=[stage], bandit_state={},
                          stage_state={'s': {'stage': 0, 'done': False, 'group_pairs_open': {
                              'group01_site1_subs_1_2_3': ss.combo_pair_keys('s', held)}}})
    monkeypatch.setattr(tl, '_group_names', lambda run, sn: set())
    plan = SimpleNamespace()
    assert tl.run_steps(run, plan, 's', held) == (100, 900)
    assert tl.run_steps(run, plan, 's', other) == (100, 400)


def test_group_route_long_runs_double_the_run_length(tmp_path):
    (tmp_path / 'msld_flat.py').write_text("esteps = 125000\nnsteps = 375000\n")
    g = 'group01_site1_subs_1_2__site2_subs_1_3'
    stage = {'name': 'g', 'group_route': {'long_factor': 2.0}}
    run = SimpleNamespace(stage_state={'s': {'group_route': {g: {'mode': 'long'}}}},
                          systems_cfg=[{'name': 's', 'input_dir': str(tmp_path)}])
    assert tl._long_group_steps(run, 's', g, stage) == (125000, 875000)   # 2 ns in all
    run.stage_state['s']['group_route'][g]['mode'] = 'normal'
    assert tl._long_group_steps(run, 's', g, stage) is None


def test_group_route_long_runs_double_the_stage_group_run_length(tmp_path):
    # group_run_steps (0.5 ns) is the base of a long run, not the template's 1 ns
    (tmp_path / 'msld_flat.py').write_text("esteps = 125000\nnsteps = 375000\n")
    g = 'group01_site1_subs_1_2_3'
    stage = {'name': 'g', 'group_route': {'long_factor': 2.0},
             'group_run_steps': {'equil': 62500, 'prod': 187500}}
    run = SimpleNamespace(stage_state={'s': {'group_route': {g: {'mode': 'long'}}}},
                          systems_cfg=[{'name': 's', 'input_dir': str(tmp_path)}])
    assert tl._long_group_steps(run, 's', g, stage) == (62500, 437500)    # 1 ns in all


def test_short_runs_count_without_confirmation():
    ei = torch.tensor([[0, 1], [1, 0]])
    state = {}
    good = {'populations': [1000, 20], 'transition_pairs': {'2_3': 3}}
    for _ in range(2):
        record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, good, stage='p', short=True,
                             short_min_transitions=3, short_min_fraction=0.0, confirm=False)
    e = state[OFFSET_KEY]['s|s1|1|2']
    assert e['stages']['p']['successes'] == 2 and not e['awaiting_confirm']


def test_label_group_export_renames_unconverged(tmp_path):
    g = tmp_path / 'sys' / 'group01_site1_subs_1_2_3'
    g.mkdir(parents=True)
    (g / 'variables.py').write_text('x')
    rows = [{'pair': 's1 1-2', 'reference': True, 'status': 'resolved', 'visits': 3,
             'good_runs': 2, 'b_offset_sd': 0.4, 'c_offset_sd': 0.9},
            {'pair': 's1 2-3', 'reference': False, 'status': 'never run', 'visits': 0,
             'good_runs': 0, 'b_offset_sd': 3.0, 'c_offset_sd': 8.0}]
    out = label_group_export(g, 'sys', g, None, rows)
    assert out.name == 'group01_site1_subs_1_2_3' + \
        UNCONVERGED_SUFFIX and (out / 'variables.py').exists()
    assert 'did NOT pass' in (out / 'CONFIDENCE.txt').read_text()
    out2 = label_group_export(out, 'sys', g, '/runs/run_007',
                              rows)        # later passed: renamed back
    assert out2.name == 'group01_site1_subs_1_2_3' and (out2 / 'confidence.json').exists()


def test_unconverged_group_exports_its_best_training_run(tmp_path):
    combo = tmp_path / 'runs' / 'group01_site1_subs_1_2'
    cfg = {'min_end_share': 0.02, 'min_visits_per_ns': 2.0}
    # run_000: sub 2 short of its share; run_001: both pass, rarer; run_002: both
    # pass with the larger rarest share (the best); run_003: no endpoint counts
    cores = [{'2': 20000, '3': 100}, {'2': 20000, '3': 600}, {'2': 20000, '3': 900}, None]
    for i, core in enumerate(cores):
        r = combo / f'run_{i:03d}'
        r.mkdir(parents=True)
        (r / 'variables.py').write_text(f'run {i}')
        nodes = {'frames': 50000, 'core': core, 'entries': {'2': 3, '3': 3}} if core else None
        torch.save({'endpoint_nodes': nodes, 'transition_pairs': {'2_3': 6}},
                   r / 'epoch_results.pt')
    best = best_group_run(combo, [2], cfg)
    assert best['run'].endswith('run_002') and best['subs_ok'] == 2
    g = tmp_path / 'export' / 'group01_site1_subs_1_2'
    g.mkdir(parents=True)
    (g / 'variables.py').write_text('estimate')
    out = label_group_export(g, 'sys', g, None, [], best)
    assert (out / 'variables.py').read_text() == 'run 2'
    assert (out / 'variables_estimate.py').read_text() == 'estimate'
    info = json.loads((out / 'confidence.json').read_text())
    assert info['biases'] == 'best_run' and info['best_run']['run'].endswith('run_002')
    out = label_group_export(out, 'sys', g, None, [], best)      # idempotent
    assert (out / 'variables_estimate.py').read_text() == 'estimate'
    out = label_group_export(out, 'sys', g, '/runs/run_009', [], best)   # passed since
    assert (out / 'variables.py').read_text() == 'estimate'
    assert not (out / 'variables_estimate.py').exists()


# Retirement, group holds, reversed partners

def _st(successes=0, epochs=0):
    return {'stages': {'p': {'visits': epochs, 'successes': successes, 'epochs': epochs}}}


def test_pair_retired_after_epochs_unless_resolved():
    adv = {'successes': 2}
    assert not ss.pair_retired(_st(epochs=9), 'p', 10)
    assert ss.pair_retired(_st(epochs=10), 'p', 10)
    assert not ss.pair_retired(_st(epochs=50), 'p', None)
    assert ss.pair_settled(_st(epochs=10), 'p', adv, retire_after=10)
    assert ss.pair_settled(_st(successes=2), 'p', adv, retire_after=10)
    state = {OFFSET_KEY: {'s|s1|1|2': _st(epochs=10)}}
    assert not ss.combo_resolved(state, 's', '/x/pair01_site1_subs_1_2', 'p', adv)
    assert ss.combo_resolved(state, 's', '/x/pair01_site1_subs_1_2', 'p', adv, retire_after=10)


def test_group_ready_leaves_out_retired_reference_pairs():
    ref = {'s|s1|1|2', 's|s1|1|3', 's|s1|1|4'}
    state = {OFFSET_KEY: {'s|s1|1|2': _st(successes=2), 's|s1|1|3': _st(epochs=10),
                          's|s1|1|4': _st(epochs=10)}}
    g = '/x/group01_site1_subs_1_2_3_4'
    adv = {'successes': 2}
    assert not ss.group_ready(state, 's', g, ref, 'p', adv, fraction=0.67)
    assert ss.group_ready(state, 's', g, ref, 'p', adv, fraction=0.67, retire_after=10)   # 1 of 1


def test_group_ready_waits_for_held_pairs():
    ref = {'s|s1|1|2', 's|s1|1|3'}
    state = {OFFSET_KEY: {'s|s1|1|2': _st(successes=2), 's|s1|1|3': _st(successes=2),
                          's|s1|2|3': _st()}}
    g = '/x/group01_site1_subs_1_2_3'
    adv = {'successes': 2}
    assert ss.group_ready(state, 's', g, ref, 'p', adv)
    assert not ss.group_ready(state, 's', g, ref, 'p', adv, held=['s|s1|2|3'])
    state[OFFSET_KEY]['s|s1|2|3'] = _st(epochs=10)                     # retired: no longer waits
    assert ss.group_ready(state, 's', g, ref, 'p', adv, retire_after=10, held=['s|s1|2|3'])


def test_group_failed_pairs_are_those_with_an_unsampled_substituent(tmp_path):
    g = tmp_path / 'group01_site1_subs_1_5_9'
    g.mkdir()
    (g / 'mapping.json').write_text(json.dumps([
        {'original_site': 1, 'original_sub': s, 'new_site': 1,
            'new_sub': n, 'new_name': f'site1_sub{n}_pres.rtf'}
        for n, s in ((1, 1), (2, 5), (3, 9))]))
    keys = ss.group_failed_pairs('s', g, {'populations': [800, 0, 300]})
    assert sorted(keys) == ['s|s1|1|5', 's|s1|5|9']


def test_reopen_pairs_restarts_stage_count():
    state = {OFFSET_KEY: {'s|s1|1|2': {**_st(successes=2, epochs=4), 'successes': 2, 'visits': 4,
                                       'retired': 'satisfied'}}}
    assert ss.reopen_pairs(state, ['s|s1|1|2'], 'p') == 1
    e = state[OFFSET_KEY]['s|s1|1|2']
    assert e['stages']['p']['successes'] == 0 and e['stages']['p']['epochs'] == 0
    assert 'retired' not in e and e['reopened'] == 1
    assert not ss.pair_resolved(e, 'p', 2)


def test_reversed_pair_partner(tmp_path):
    registry = {}
    p = cs.reversed_pair(tmp_path / 'pair07_site1_subs_1_9', registry)
    assert p == str(tmp_path / 'pair07r_site1_subs_9_1')
    info = registry[p]
    assert info['subs'] == [9, 1] and info['sites'] == [1]
    assert ss.combo_pair_keys(
        's', p) == ss.combo_pair_keys(
        's', tmp_path / 'pair07_site1_subs_1_9')
    assert cs.reversed_pair(p) is None                                 # a partner has no partner
    assert cs.reversed_pair(tmp_path / 'group01_site1_subs_1_2_3') is None


# Retirement rules, partial resolving, scouting, long runs, group window

def test_retire_terms_reference_rule_applies_to_reference_pairs_only():
    rule = {'keys': {'s|s1|1|2'}, 'after_epochs': 10, 'min_successes': 0}
    assert ss.retire_terms('s|s1|1|2', 5, rule) == (10, 0)
    assert ss.retire_terms('s|s1|2|3', 5, rule) == (5, 0)
    assert ss.retire_terms('s|s1|2|3', 5, True) == (5, 1)
    assert ss.retire_terms('s|s1|2|3', 5, False) == (5, 0)


def test_pair_retired_needs_min_successes():
    assert not ss.pair_retired(_st(epochs=10), 'p', 10, min_successes=1)
    assert ss.pair_retired(_st(successes=1, epochs=10), 'p', 10, min_successes=1)
    assert ss.pair_retired(_st(epochs=10), 'p', 10, min_successes=0)


def test_partial_runs_resolve_a_slow_crossing_pair():
    ei = torch.tensor([[0, 1], [1, 0]])
    state = {}
    slow = {'populations': [1000, 200], 'transition_pairs': {
        '2_3': 3}}   # 3 crossings: not a good short run
    for epoch in range(3):
        record_pair_outcomes(state, 's', [(1, 1), (1, 2)], ei, slow, stage='p', short=True,
                             short_min_transitions=5, short_min_fraction=0.1, confirm=False,
                             epoch=epoch, partial_min_transitions=3, partial_runs=3)
        e = state[OFFSET_KEY]['s|s1|1|2']
        assert e['stages']['p']['successes'] == 0
        assert ss.pair_resolved(e, 'p', 2) == (epoch == 2)


def test_scouting_passes_groups_and_resolves_pairs_once():
    summary = {'groups': {'s/group01': {'run': 'r1', 'all_sampled': True},
                          's/group02': {'run': 'r2', 'all_sampled': False},
                          't/group01': {'run': 'r3', 'all_sampled': True}},
               'pass_pairs': ['s|s1|1|2', 't|s1|1|2']}
    st, bandit = {}, {}
    passed, resolved, runs = ss.apply_scouting(
        st, bandit, 's', 'p', summary, ['group01', 'group02'])
    assert passed == {'group01': 'r1'} and st['groups_done'] == {'group01': 'r1'}
    assert resolved == ['s|s1|1|2'] and sorted(runs) == ['r1', 'r2']
    assert ss.pair_resolved(bandit[OFFSET_KEY]['s|s1|1|2'], 'p', 2)
    assert 't|s1|1|2' not in bandit[OFFSET_KEY]
    assert ss.apply_scouting(st, bandit, 's', 'p', summary, ['group01', 'group02']) == ({}, [], [])


def test_scout_tier_is_the_hardest_pair_unknown_in_the_middle():
    tiers = {'s|s1|1|2': 2, 's|s1|1|3': 0}
    assert ss.combo_scout_tier(tiers, 's', '/x/group01_site1_subs_1_2_3') == 0
    assert ss.combo_scout_tier(tiers, 's', '/x/pair01_site1_subs_1_2') == 2
    assert ss.combo_scout_tier(tiers, 's', '/x/pair02_site1_subs_2_3') == ss.SCOUT_TIER_UNKNOWN


def test_bracketed_pairs_keep_long_runs_until_settled_when_sticky():
    closed = {'b_bracket': {'lo': 1.0, 'hi': 3.0}}
    was_long = {'b_bracket': {'lo': 1.0}, 'long_runs': True}           # bracket cleared since
    assert ss.pair_bracketed(closed) and ss.pair_bracketed({'barrier_trap': True})
    assert not ss.pair_bracketed(was_long) and ss.pair_bracketed(was_long, sticky=True)
    state = {OFFSET_KEY: {'s|s1|1|2': was_long}}
    combo = '/x/pair01_site1_subs_1_2'
    assert ss.combo_bracketed(state, 's', combo, sticky=True)
    assert not ss.combo_bracketed(state, 's', combo, sticky=True, settled=lambda k, e: True)


def test_pooled_group_test_passes_when_every_sub_sampled_in_some_run():
    hist = [{'run': 'a', 'populations': [500, 0, 300], 'transitions': [4]},
            {'run': 'b', 'populations': [500, 20, 0], 'transitions': [3]},
            {'run': 'c', 'populations': [600, 0, 100], 'transitions': [5]}]
    assert ss.pooled_group_test(hist, [3], 0.0, 0) == (True, 'c')      # ties: the most recent
    assert ss.pooled_group_test(hist[::2], [3], 0.0, 0)[0] is False     # sub 2 never sampled
    assert ss.pooled_group_test([], [3], 0.0, 0) == (False, None)


def test_held_off_sites_needs_dominance_and_several_partners():
    site = {
        'blocks': [
            2,
            3,
            4],
        'dom': 2,
        'dom_frac': 0.9,
        'at_frac': 0.01,
        'partners': {
            3: 0.1,
            4: 0.05}}
    assert [h['dom'] for h in ss.held_off_sites({'site_holdoff': [site]})] == [2]
    # reaches its endpoint
    assert ss.held_off_sites({'site_holdoff': [{**site, 'at_frac': 0.2}]}) == []
    assert ss.held_off_sites(
        {'site_holdoff': [{**site, 'dom_frac': 0.5}]}) == []    # does not dominate
    assert ss.held_off_sites(
        {'site_holdoff': [{**site, 'partners': {3: 0.1, 4: 0.01}}]}) == []  # one partner


def test_group_failed_pairs_pools_failed_runs(tmp_path):
    g = tmp_path / 'group01_site1_subs_1_5_9'
    g.mkdir()
    (g / 'mapping.json').write_text(json.dumps([
        {'original_site': 1, 'original_sub': s, 'new_site': 1,
            'new_sub': n, 'new_name': f'site1_sub{n}_pres.rtf'}
        for n, s in ((1, 1), (2, 5), (3, 9))]))
    runs = [{'populations': [800, 0, 300]}, {
        'populations': [800, 0, 0]}, {'populations': [0, 0, 0]}]
    # sub 5 is empty in every run with any population; sub 9 only in one
    assert sorted(ss.group_failed_pairs('s', g, runs)) == ['s|s1|1|5', 's|s1|5|9']


def test_endpoint_nodes_and_the_production_test():
    lam = [1.0] * 60 + [0.97] * 10 + [0.0] * 30
    text = " LAMBDA.......TIME(ps).. .BLOCKS   2   THRU BLOCK    3\n" + ''.join(
        f" LAMBDA>  {0.02 * (k + 1):.4f}  {a:.4f}  {1 - a:.4f}\n" for k, a in enumerate(lam))
    nodes = parse_endpoint_nodes(text)
    assert nodes == {'frames': 100, 'core': {'2': 60, '3': 30}, 'shoulder': {'2': 10, '3': 0}}
    saved = {'endpoint_nodes': {'frames': 37500, 'core': {'2': 20000, '3': 17000}},
             'transition_pairs': {'2_3': 10}, 'populations': [20000, 17000]}
    assert ss.production_balanced(saved, [2], {'min_end_fraction': 0.01,
                                               'min_visits_per_ns': 2})
    saved['transition_pairs'] = {'2_3': 2}  # one visit per ns
    assert not ss.production_balanced(saved, [2], {'min_visits_per_ns': 2})
    assert not ss.production_balanced({'populations': [1, 1]}, [2], {})


def test_endpoint_entries_skip_the_starting_state_and_use_production_ns():
    # starts at sub 1 (block 2), then 2, 1, 2: entries 1 into block 2, 2 into block 3
    lam = [1.0] * 5 + [0.5] * 2 + [0.0] * 5 + [1.0] * 5 + [0.0] * 5
    text = " LAMBDA.......TIME(ps).. .BLOCKS   2   THRU BLOCK    3\n" + ''.join(
        f" LAMBDA>  {0.02 * (k + 1):.4f}  {a:.4f}  {1 - a:.4f}\n" for k, a in enumerate(lam))
    assert parse_endpoint_entries(text, [(2, 3)]) == {'2': 1, '3': 2}
    # 1 ns of production (50000 frames): 2 entries each pass; the starting state
    # does not make up for a missing entry
    nodes = {'frames': ss.SAMPLED_FRAMES_PER_NS, 'core': {'2': 20000, '3': 17000},
             'entries': {'2': 2, '3': 2}}
    saved = {'endpoint_nodes': nodes, 'transition_pairs': {'2_3': 4}}
    assert ss.production_balanced(saved, [2], {'min_end_share': 0.02, 'min_visits_per_ns': 2})
    nodes['entries'] = {'2': 1, '3': 2}
    assert not ss.production_balanced(saved, [2], {'min_end_share': 0.02,
                                                   'min_visits_per_ns': 2})
    # without direct counts (ALF), half the transitions: 3 / 2 = 1.5 per ns
    del nodes['entries']
    saved['transition_pairs'] = {'2_3': 3}
    assert not ss.production_balanced(saved, [2], {'min_end_share': 0.02,
                                                   'min_visits_per_ns': 2})


def test_production_test_floor_scales_with_site_size():
    # 5 substituents, the weakest at 0.6% of frames: under the flat 1% floor,
    # over 0.02 / 5 = 0.4%
    core = {'2': 20000, '3': 8000, '4': 5000, '5': 4000, '6': 225}
    tp = {f'{a}_{b}': 6 for a in range(2, 7) for b in range(a + 1, 7)}
    saved = {'endpoint_nodes': {'frames': 37500, 'core': core}, 'transition_pairs': tp}
    assert not ss.production_balanced(saved, [5], {'min_end_fraction': 0.01})
    assert ss.production_balanced(saved, [5], {'min_end_share': 0.02})
    assert not ss.production_balanced(saved, [5], {'min_end_share': 0.05})     # 1% each


def test_endpoint_depth_targets_s_toward_the_site_size_target():
    cfg = depth_config(True)
    nodes = {'core': {'3': 400}, 'shoulder': {'3': 100}}
    K, held = endpoint_depth(nodes, 3, 0.593)
    assert K is not None and not held
    s_new, var = depth_end_hindsight(1.0, K, held, 2, cfg)
    assert var < float('inf') and s_new != 1.0
    # too shallow (below target) steps s down; held off steps down by the cap
    s_held, _ = depth_end_hindsight(1.0, None, True, 2, cfg, step_cap=1.5)
    assert s_held == -0.5
    assert depth_end_hindsight(1.0, None, False, 2, cfg)[1] == float('inf')
