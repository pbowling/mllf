"""Starter workflow configuration for the legs ``mllf prep`` writes.

The configuration is the deploy run of the user guide (Running on Your System, The
Configuration) with the prepared legs and their groups filled in, so a series can go
straight to ``mllf train`` and then ``mllf production``. The model path and the
``slurm:`` block depend on the user's installation and cluster and are marked to set.
"""
from __future__ import annotations


__all__ = ['starter_config']


def _flow(group: dict) -> str:
    """A group as a YAML flow mapping, ``{1: [1, 2, 3]}``."""
    return '{' + ', '.join(f"{s}: [{', '.join(str(m) for m in subs)}]"
                           for s, subs in group.items()) + '}'


def _flow_list(groups) -> str:
    return '[' + ',\n               '.join(_flow(g) for g in groups) + ']'


def starter_config(legs, grouping, runs_dir: str = 'runs') -> str:
    """YAML text of a deploy configuration for the prepared legs.

    Parameters
    ----------
    legs : list of tuple
        ``(name, input_dir, phase)`` per leg, ``phase`` ``'solv'`` or ``'protein'``.
    grouping : Grouping
        From :func:`mllf.prep.groups.make_groups`; every leg runs the same groups.
    runs_dir : str, optional
        Directory for the simulations, embeddings cache and checkpoints.

    Returns
    -------
    str
    """
    lines = [
        '# Starter configuration written by mllf prep: the deploy run of the user guide',
        '# (Running on Your System) with the prepared legs and their groups. Set the model',
        '# path and the slurm: block, check the groups (groups.txt beside the build), then',
        '#   mllf train <this file>',
        '# and run production on the exported biases (Production Runs).',
        'mode: deploy',
        'deploy:',
        '  model_path: models/mllf/best_policy_bayesian.pt   # SET: the trained model',
        '  update_shared_model: false        # learn per-pair corrections only',
        '',
        'systems:',
    ]
    for name, input_dir, phase in legs:
        lines += [
            f'  - name: {name}',
            f'    input_dir: {input_dir}',
            f'    out_dir: {runs_dir}/{name}/      # its name sets the phase',
            f'    solvent_state: {phase}',
            '    include_patterns: [msld_flat.py]',
            '    combo_sets:',
            f'      groups: {_flow_list(grouping.groups)}',
            '      ref_pairs: {pairs_of: groups, reference_only: true}',
            '      no_pairs: []',
        ]
        if grouping.bridges:
            lines += ['      # pairs that change the net charge: run them as separate',
                      '      # perturbations with a charge correction (not in the stage below)',
                      f'      charge_bridges: {_flow_list(grouping.bridges)}']
        lines += ['    export_combo_set: groups        # production biases per group']
    lines += [
        '',
        'curriculum:',
        '  enabled: true',
        '  per_system: true',
        '  stages:',
        '    - name: groups_only',
        '      combo_set: no_pairs',
        '      reference_set: ref_pairs',
        '      group_set: groups',
        '      group_ready_fraction: 0.0     # every group runs from the first epoch',
        '      group_min_resolved_per_site: 0',
        '      epochs: 20                    # the most epochs before the run stops',
        '      advance:',
        '        type: groups_done',
        '        min_population_ratio: 0.0',
        '        min_site_transitions: 0',
        '        production: {min_end_share: 0.02, min_visits_per_ns: 2.0}',
        '',
        'bandit:',
        '  algorithm: hindsight',
        '',
        'unimol:',
        f'  cache_dir: {runs_dir}/embeddings_cache',
        'output:',
        f'  base_dir: {runs_dir}/checkpoints',
        'slurm:                              # SET for your cluster (Launching Simulations)',
        '  partition: gpu',
        '  gres: gpu:1',
        "  time: '02:00:00'",
        '  module: charmm/charmm/c51a1',
    ]
    return '\n'.join(lines) + '\n'
