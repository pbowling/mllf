"""mllf.analysis.replicates: averaging online analyses over replicate runs."""
import numpy as np
import pytest


pd = pytest.importorskip('pandas')
pytest.importorskip('matplotlib')

# E402: these modules import pandas and matplotlib, so they follow the skips above
from mllf.analysis import replicates as rp  # noqa: E402


LABELS = ['r1', 'r2', 'r3']


def _system_rows(ns, converged, alf_ns=50.0):
    return pd.DataFrame({'system': ['sysA'] * 3, 'replicate': LABELS, 'mllf_ns': ns,
                         'mllf_converged': converged, 'alf_ns': [alf_ns] * 3,
                         'alf_converged': [True] * 3})


def test_all_converged_is_the_mean_of_every_replicate_without_a_marker():
    s = rp.summarize(_system_rows([10.0, 20.0, 30.0], [True] * 3), ['system'], 'mllf_ns',
                     'mllf_converged', LABELS).iloc[0]
    assert (s['n'], s['n_done'], s['converged'], s['marker']) == (3, 3, True, '')
    assert s['mean'] == pytest.approx(20.0)
    assert s['std'] == pytest.approx(10.0)                 # sample s.d. (n - 1)
    assert [s[f'mllf_ns_{lab}'] for lab in LABELS] == [10.0, 20.0, 30.0]


@pytest.mark.parametrize('converged, marker, mean, std', [
    ([True, False, False], '*', 10.0, np.nan),
    ([True, True, False], '**', 15.0, np.sqrt(50.0)),
])
def test_some_converged_uses_those_replicates_and_marks_them(converged, marker, mean, std):
    s = rp.summarize(_system_rows([10.0, 20.0, 90.0], converged), ['system'], 'mllf_ns',
                     'mllf_converged', LABELS).iloc[0]
    assert s['converged'] and s['marker'] == marker
    assert s['mean'] == pytest.approx(mean)
    assert (np.isnan(s['std']) if np.isnan(std) else s['std'] == pytest.approx(std))


def test_none_converged_is_the_mean_of_every_replicate_unmarked():
    s = rp.summarize(_system_rows([10.0, 20.0, 90.0], [False] * 3), ['system'], 'mllf_ns',
                     'mllf_converged', LABELS).iloc[0]
    assert (s['converged'], s['marker'], s['n_done']) == (False, '', 0)
    assert s['mean'] == pytest.approx(40.0)


def _write_replicate(d, k):
    """One replicate's analysis tables: sysA converges in r1 and r2 only,
    sysB_vac in every replicate; r3 ran one epoch fewer."""
    t = d / 'analysis' / 'tables'
    t.mkdir(parents=True)
    n_ep = 2 if k == 3 else 3
    pd.DataFrame({'epoch': range(n_ep), 'pairs_pct': [40.0 + k, 50.0, 60.0][:n_ep],
                  'groups_pct': [0.0, 50.0, 100.0 - k][:n_ep],
                  'validation_pct': [10.0, np.nan, 20.0][:n_ep]}).to_csv(t / 'epochs.csv',
                                                                         index=False)
    runs = []
    for e in range(n_ep):
        for s in ('sysA', 'sysB_vac'):
            runs.append({'system': s, 'combo': 'group01', 'run': f'run_{e:03d}', 'epoch': e,
                         'role': 'group', 'test': 'group',
                         'outcome': 'passed' if (e + k) % 2 else 'uneven'})
            runs.append({'system': s, 'combo': 'comb_1', 'run': f'run_{e:03d}', 'epoch': e,
                         'role': 'other pair', 'test': 'pair', 'outcome': 'success'})
    pd.DataFrame(runs).to_csv(t / 'runs.csv', index=False)
    pd.DataFrame([{'epoch': e, 'system': s, 'stage': 'groups_only',
                   'reason': 'criterion' if e == n_ep - 1 else ''}
                  for e in range(n_ep) for s in ('sysA', 'sysB_vac')]).to_csv(
        t / 'stages.csv', index=False)
    pd.DataFrame({'system': ['sysA', 'sysB_vac'], 'environment': ['solvent', 'vacuum'],
                  'mllf_converged': [k < 3, True], 'mllf_ns': [10.0 * k, 3.0 + k],
                  'mllf_groups_passed': [2 if k < 3 else 1, 1], 'groups': [2, 1],
                  'alf_converged': [True, False], 'alf_ns': [40.0, 8.0]}).to_csv(
        t / 'convergence_systems.csv', index=False)
    pd.DataFrame({'system': ['sysA', 'sysA', 'sysB_vac'], 'group': [1, 2, 1],
                  'mllf_passed': [True, k < 3, True], 'mllf_ns': [4.0 * k, 6.0, 3.0 + k],
                  'alf_passed': [True, True, False], 'alf_ns': [20.0, 20.0, 8.0]}).to_csv(
        t / 'convergence_groups.csv', index=False)


def test_replicates_draw_every_figure_and_report(tmp_path):
    dirs = []
    for k in (1, 2, 3):
        _write_replicate(tmp_path / f'run_r{k}', k)
        dirs.append(tmp_path / f'run_r{k}')
    report = rp.analyze_replicates(dirs, tmp_path / 'out')
    figs = tmp_path / 'out' / 'figures'
    for name in rp.FIGURES:
        assert (figs / f'{name}.png').exists(), name
    sys_sum = pd.read_csv(tmp_path / 'out' / 'tables' / 'convergence_systems.csv')
    a = sys_sum.set_index('system').loc['sysA']
    assert (a['n_done'], a['marker'], a['mean']) == (2, '**', 15.0)
    ep = pd.read_csv(tmp_path / 'out' / 'tables' / 'epochs.csv').set_index('epoch')
    assert ep.loc[2, 'pairs_pct_n'] == 2                   # r3 ended an epoch earlier
    text = report.read_text()
    assert 'sysA' in text and '2/3' in text and '**' in text


def test_missing_tables_name_the_replicate(tmp_path):
    with pytest.raises(FileNotFoundError, match='mllf analyze online'):
        rp.load_replicates([tmp_path])
