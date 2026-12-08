"""Tests for mllf.cb.epoch_runs.submission_order: the longest jobs reach the queue first."""
from pathlib import Path

from mllf.cb.epoch_runs import submission_order


def _pending(name, state=None):
    cfg = {'name': name} if state is None else {'name': name, 'solvent_state': state}
    return (Path(name), Path(name) / 'run_000', None, None, cfg)


def test_protein_then_solvent_then_vacuum_keeping_combo_order():
    pending = [_pending('a_vac', 'gas'), _pending('b_solvent', 'solv'),
               _pending('c_protein', 'protein'), _pending('d_vac'), _pending('e_water'),
               _pending('f_prot')]
    order = [p[4]['name'] for p in submission_order(pending)]
    assert order == ['c_protein', 'f_prot', 'b_solvent', 'e_water', 'a_vac', 'd_vac']
