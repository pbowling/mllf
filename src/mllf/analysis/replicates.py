"""``mllf analyze replicates``: the figures of ``mllf analyze online``
averaged over replicate runs of one config.

Each replicate is analyzed first (``mllf analyze online``); this reads the
tables those analyses wrote (``<analysis>/tables/*.csv``) and draws:

* ``success_over_epochs``: the mean percent of runs passing their test per
  epoch, with a band of one standard deviation
* ``outcomes_by_epoch`` / ``outcomes_by_system``: the mean number of training
  runs by outcome, with the standard deviation of the total
* ``stage_timeline``: per system, the epochs spent in its stage
* ``convergence_systems`` / ``convergence_groups``: simulated ns to
  convergence, per system and per group, next to ALF's

Bars give the mean and standard deviation (sample, n - 1) over replicates.
Where some replicates converged and others did not, a bar is the mean of the
converged replicates alone, solid, marked ``*`` (one converged) or ``**``
(two), and so on; a hatched bar is a system or group no replicate converged,
the mean of every replicate's ns. ``tables/`` holds every replicate's values
and the summary of each figure, and ``report.txt`` the convergence per system.
"""
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mllf.analysis import style as bs
from mllf.analysis.common import (
    Output,
    environment_of,
    env_axes_in,
    env_panel_axes,
    env_panel_labels,
    env_panel_width,
    environment_panels,
    finish_env_panels,
    group_panel_axes,
    panel_title,
    system_order,
    table_text,
)
from mllf.analysis.online_data import GROUP_OUTCOMES, PAIR_OUTCOMES


log = logging.getLogger(__name__)

FIGURES = ('success_over_epochs', 'outcomes_by_epoch', 'outcomes_by_system', 'stage_timeline',
           'convergence_systems', 'convergence_groups')
TABLES = ('epochs', 'runs', 'stages', 'convergence_systems', 'convergence_groups')
_ROW_IN = 0.24          # inches per system row, as in mllf.analysis.online_plots


# reading and summarizing

def tables_dir(path) -> Path:
    """The ``tables/`` of an analysis directory, or of a run directory's
    ``analysis/``."""
    path = Path(path)
    for d in (path / 'tables', path / 'analysis' / 'tables', path):
        if (d / 'epochs.csv').exists():
            return d
    raise FileNotFoundError(f'no analysis tables (epochs.csv) under {path}; run '
                            "'mllf analyze online' on the replicate first")


def load_replicates(paths: Sequence, labels: Sequence[str] | None = None) -> dict:
    """Every replicate's tables, concatenated with a ``replicate`` column:
    {table name: DataFrame}, plus 'labels'."""
    import pandas as pd
    labels = list(labels) if labels else [f'r{k}' for k in range(1, len(paths) + 1)]
    if len(labels) != len(paths):
        raise ValueError(f'{len(labels)} labels for {len(paths)} replicates')
    if len(set(labels)) != len(labels):
        raise ValueError('replicate labels must differ')
    out = {'labels': labels}
    for name in TABLES:
        frames = []
        for lab, p in zip(labels, paths):
            f = tables_dir(p) / f'{name}.csv'
            if f.exists():
                frames.append(pd.read_csv(f).assign(replicate=lab))
        out[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


def _std(values) -> float:
    """Sample standard deviation; NaN for fewer than two values."""
    v = np.asarray(values, float)
    return float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')


def summarize(df, keys: list[str], value: str, done: str, labels: Sequence[str]):
    """Per ``keys``, the mean and standard deviation of ``value`` over the
    replicates in which ``done`` is true (all replicates when none is), the
    number done (``n_done`` of ``n``), the marker (``*`` per replicate done
    when some but not all are) and each replicate's value."""
    import pandas as pd
    rows = []
    for key, g in df.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        ok = g[done].fillna(False).astype(bool)
        k, n = int(ok.sum()), len(g)
        used = g.loc[ok, value] if k else g[value]
        used = used.dropna()
        row = dict(zip(keys, key))
        row.update({'n': n, 'n_done': k, 'converged': k > 0,
                    'mean': float(used.mean()) if len(used) else float('nan'),
                    'std': _std(used), 'marker': '*' * k if 0 < k < n else ''})
        for lab in labels:
            v = g.loc[g['replicate'] == lab, value]
            row[f'{value}_{lab}'] = float(v.iloc[0]) if len(v) else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)


def convergence_summaries(data: dict):
    """(per-system, per-group) summaries of MLLF's ns to convergence, with
    ALF's (the same in every replicate) alongside."""
    labels = data['labels']
    sys_df, grp_df = data['convergence_systems'], data['convergence_groups']
    sys_sum = grp_sum = None
    if not sys_df.empty:
        sys_sum = summarize(sys_df, ['system'], 'mllf_ns', 'mllf_converged', labels)
        alf = sys_df.drop_duplicates('system').set_index('system')
        for c in ('environment', 'alf_ns', 'alf_converged', 'groups'):
            if c in alf:
                sys_sum[c] = sys_sum['system'].map(alf[c])
        passed = sys_df.groupby('system')['mllf_groups_passed'].mean()
        sys_sum['groups_passed_mean'] = sys_sum['system'].map(passed)
    if not grp_df.empty:
        grp_sum = summarize(grp_df, ['system', 'group'], 'mllf_ns', 'mllf_passed', labels)
        alf = grp_df.drop_duplicates(['system', 'group']).set_index(['system', 'group'])
        idx = list(zip(grp_sum['system'], grp_sum['group']))
        for c in ('alf_ns', 'alf_passed'):
            if c in alf:
                grp_sum[c] = [alf[c].get(i) for i in idx]
    return sys_sum, grp_sum


def stage_summary(data: dict):
    """Per system, the epochs it spent in its stages, summarized over the
    replicates by whether it converged (``summarize``)."""
    import pandas as pd
    st = data['stages']
    if st.empty:
        return None
    conv = data['convergence_systems']
    conv = ({} if conv.empty else
            conv.set_index(['replicate', 'system'])['mllf_converged'].to_dict())
    rows = []
    for (rep, s), g in st.groupby(['replicate', 'system']):
        done = conv.get((rep, s))
        if done is None or done != done:
            done = bool((g['reason'] == 'criterion').any()) if 'reason' in g else False
        rows.append({'replicate': rep, 'system': s, 'epochs': int(g['epoch'].nunique()),
                     'converged': bool(done)})
    return summarize(pd.DataFrame(rows), ['system'], 'epochs', 'converged', data['labels'])


def epoch_summary(data: dict):
    """Per epoch, the mean, standard deviation and number of replicates of
    each success percentage."""
    import pandas as pd
    ep = data['epochs']
    if ep.empty:
        return None
    cols = [c for c in ('pairs_pct', 'groups_pct', 'validation_pct') if c in ep]
    g = ep.groupby('epoch')[cols]
    out = pd.concat({'mean': g.mean(), 'std': g.std(ddof=1), 'n': g.count()}, axis=1)
    out.columns = [f'{c}_{stat}' for stat, c in out.columns]
    return out.reset_index()


def outcome_counts(data: dict, by: str, test: str):
    """Training runs of one test ('pair' or 'group') per replicate, ``by``
    ('epoch' or 'system') and outcome; a replicate's missing combinations
    count 0 where it ran that epoch or system."""
    runs = data['runs']
    if runs.empty:
        return None
    train = runs[~runs['role'].isin(['validation', 'scouting']) & (runs['test'] == test)]
    if train.empty:
        return None
    t = train.groupby(['replicate', by, 'outcome']).size().unstack(fill_value=0)
    seen = runs[~runs['role'].isin(['validation', 'scouting'])][['replicate', by]]
    t = t.reindex(seen.drop_duplicates().set_index(['replicate', by]).index, fill_value=0)
    return t


def environments(data: dict) -> dict[str, str]:
    """System -> environment, from the convergence table or the names."""
    df = data['convergence_systems']
    env = ({} if df.empty or 'environment' not in df
           else dict(zip(df['system'], df['environment'])))
    for table in ('stages', 'runs', 'convergence_groups'):
        if not data[table].empty:
            for s in data[table]['system'].unique():
                env.setdefault(s, environment_of(s))
    return env


# figures

def _plt():
    import matplotlib.pyplot as plt
    return plt


def _errorbars(ax, y, mean, std, offset=0.0):
    """Horizontal s.d. bars, the lower arm stopping at zero (simulated time
    and epochs are never negative)."""
    std, mean = np.asarray(std, float), np.asarray(mean, float)
    ok = ~np.isnan(std)
    if ok.any():
        lower = np.minimum(std[ok], np.clip(mean[ok], 0, None))
        ax.errorbar(mean[ok], np.asarray(y, float)[ok] + offset,
                    xerr=[lower, std[ok]], fmt='none', ecolor=bs.INK, elinewidth=1.0,
                    capsize=3, capthick=1.0, zorder=3)


def _rep_bars(ax, y, summ, color, light, height, offset):
    """MLLF bars from a ``summarize`` table: solid when some replicate
    converged, light and hatched when none did; standard deviation as error
    bars."""
    mean = np.nan_to_num(summ['mean'].to_numpy(float), nan=0.0)
    conv = summ['converged'].to_numpy(bool)
    y = np.asarray(y, float)
    ax.barh(y[conv] + offset, mean[conv], height=height, color=color, edgecolor=bs.INK)
    ax.barh(y[~conv] + offset, mean[~conv], height=height, color=light, edgecolor=bs.INK,
            hatch='///')
    _errorbars(ax, y, mean, summ['std'], offset)


def _alf_bars(ax, y, values, converged, height, offset):
    P = bs.PALETTE
    values = np.nan_to_num(np.asarray(values, float), nan=0.0)
    conv = np.asarray([bool(c) if c is not None and c == c else False for c in converged])
    ax.barh(y[conv] + offset, values[conv], height=height, color=P['orange'], edgecolor=bs.INK)
    ax.barh(y[~conv] + offset, values[~conv], height=height, color=P['apricot'],
            edgecolor=bs.INK, hatch='///')


def _labels(ax, y, values, std=None, markers=None):
    """Each bar's value (one decimal) and marker past its error bar, with
    headroom on the axis for the labels."""
    values = np.asarray(values, float)
    std = np.nan_to_num(np.asarray(std if std is not None else np.zeros(len(values)), float))
    ends = values + std
    vmax = np.nanmax(ends) if len(ends) else np.nan
    drawn = ax.dataLim.x1 if ax.dataLim.width > 0 else np.nan
    vmax = np.nanmax([vmax, drawn])                # e.g. ALF bars drawn before
    if vmax == vmax and vmax > 0:
        ax.update_datalim([[1.25 * vmax, y[0]]])
        ax.autoscale_view()
    markers = list(markers) if markers is not None else [''] * len(values)
    size = bs.mpl.rcParams['font.size'] - 1
    for yy, v, e, m in zip(y, values, ends, markers):
        if v == v:
            text = f'{v:.1f}'
            ax.annotate(text, xy=(e, yy), xytext=(3, 0), textcoords='offset points',
                        va='center', fontsize=size)
            if m:          # converged in only some replicates: after the value, larger
                ax.annotate(m, xy=(e, yy), xytext=(3 + 0.62 * size * len(text) + 2, -1),
                            textcoords='offset points', va='center', fontsize=size + 4,
                            fontweight='bold', color=bs.INK)


def _legend_handles(n_reps: int, alf: bool = True):
    from matplotlib.patches import Patch
    P = bs.PALETTE
    handles = [Patch(facecolor=P['plum'], edgecolor=bs.INK, label='MLLF, converged'),
               Patch(facecolor=P['lavender'], edgecolor=bs.INK, hatch='///',
                     label='MLLF, not converged')]
    if alf:
        handles += [Patch(facecolor=P['orange'], edgecolor=bs.INK, label='ALF, converged'),
                    Patch(facecolor=P['apricot'], edgecolor=bs.INK, hatch='///',
                          label='ALF, not converged')]
    return _two_columns(handles, _marker_handles(n_reps))


def _two_columns(bars, marks):
    """Legend handles for ``ncol=2``: the bar types in the first column, the
    s.d. bar and markers in the second (the shorter padded with blanks)."""
    from matplotlib.patches import Patch
    rows = max(len(bars), len(marks))

    def pad(h):
        return h + [Patch(visible=False, label=' ')] * (rows - len(h))
    return pad(list(bars)) + pad(list(marks))


def _marker_handles(n_reps: int):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=bs.INK, marker='|', ms=6, lw=0.8,
                      label=f'Mean ± s.d. over {n_reps} replicates')]
    for k in range(1, n_reps):
        stars = '*' * k
        handles.append(Line2D([], [], ls='', marker=f'${stars}$', ms=5 * k, color=bs.INK,
                              label=f'Converged in {k} of {n_reps} (mean of those)'))
    return handles


def success_over_epochs(ep_sum, validation: bool = True):
    """Mean percent of runs passing their test per epoch over the
    replicates, with a band of one standard deviation."""
    if ep_sum is None or ep_sum.empty:
        return None
    series = [('Pairs (all runs)', 'pairs_pct'), ('Group runs', 'groups_pct')]
    if validation:
        series.append(('Held-out pairs', 'validation_pct'))
    series = [(lab, c) for lab, c in series
              if f'{c}_mean' in ep_sum and ep_sum[f'{c}_mean'].notna().any()]
    if not series:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(bs.WIDTHS['onehalf'], 2.6))
    for st, (lab, c) in zip(bs.styles(len(series), 'line'), series):
        d = ep_sum.dropna(subset=[f'{c}_mean'])
        m, s = d[f'{c}_mean'], d[f'{c}_std'].fillna(0)
        ax.plot(d['epoch'], m, label=lab, **st)
        ax.fill_between(d['epoch'], (m - s).clip(0), (m + s).clip(upper=100),
                        color=st.get('color'), alpha=0.2, lw=0)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Runs passing their test (%)')
    _int_axis(ax, 'x', ep_sum['epoch'].min(), ep_sum['epoch'].max())
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), title='Mean ± s.d.')
    return fig


def _outcome_styles(order):
    from mllf.analysis.online_plots import _outcome_styles as styles
    return styles(order)


def _outcome_panels(data, by):
    panels = []
    for lab, test, order in (('Pair runs', 'pair', PAIR_OUTCOMES),
                             ('Group runs', 'group', GROUP_OUTCOMES)):
        t = outcome_counts(data, by, test)
        if t is not None and not t.empty:
            # mean over the replicates that ran the epoch (system); s.d. of the total
            mean = t.groupby(level=by).mean()
            std = t.sum(axis=1).groupby(level=by).std(ddof=1)
            panels.append((lab, mean, std, order))
    return panels


def outcomes_by_epoch(data):
    """Mean training runs per epoch by outcome over the replicates (pair runs
    top, group runs bottom); error bars: s.d. of the total."""
    panels = _outcome_panels(data, 'epoch')
    if not panels:
        return None
    plt = _plt()
    fig, axes = plt.subplots(len(panels), 1, figsize=bs.figsize('onehalf', 0.42, len(panels)),
                             sharex=True, squeeze=False)
    epochs = sorted(set().union(*[set(m.index) for _, m, _, _ in panels]))
    for ax, (lab, mean, std, order) in zip(axes[:, 0], panels):
        mean = mean.reindex(epochs, fill_value=0)
        styles = _outcome_styles(order)
        bottom = np.zeros(len(mean))
        for o in order:
            if o in mean:
                ax.bar(mean.index, mean[o], bottom=bottom, width=0.8, label=o, **styles[o])
                bottom += mean[o].values
        s = std.reindex(epochs).to_numpy(float)
        ok = ~np.isnan(s)
        ax.errorbar(np.asarray(epochs)[ok], bottom[ok], yerr=s[ok], fmt='none', ecolor=bs.INK,
                    elinewidth=0.8, capsize=2)
        ax.set_title(lab)
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
        top = float(np.nanmax(bottom + np.nan_to_num(s))) if len(bottom) else 1
        _int_axis(ax, 'y', 0, top)
    axes[-1, 0].set_xlabel('Epoch')
    _int_axis(axes[-1, 0], 'x', min(epochs), max(epochs), pad=0.6)
    bs.shared_label(fig, axes[:, 0], f"Runs (mean of {len(data['labels'])} replicates)")
    return fig


def outcomes_by_system(data, env):
    """Mean training runs per system by outcome over the replicates: pair
    runs (top row) and group runs (bottom row), one panel per environment
    (``environment_panels``) with its own x range; error bars: s.d. of the
    total."""
    kinds = _outcome_panels(data, 'system')
    if not kinds:
        return None
    panels = environment_panels(set().union(*[set(m.index) for _, m, _, _ in kinds]), env)
    rows = max(len(ss) for _, ss in panels)
    plt = _plt()
    fig = plt.figure(figsize=(env_panel_width(panels),
                              len(kinds) * (_ROW_IN * rows + 1.6)))
    subs = fig.subfigures(len(kinds), 1, squeeze=False)[:, 0]
    xlabel = f"Runs (mean of {len(data['labels'])} replicates)"
    for sub, (lab, mean, std, order) in zip(subs, kinds):
        styles = _outcome_styles(order)
        axes = env_axes_in(sub, panels)
        handles = {}
        for ax, (e, systems) in zip(axes, panels):
            m = mean.reindex(systems, fill_value=0)
            sd = std.reindex(systems)
            y = np.arange(len(systems))
            left = np.zeros(len(m))
            for o in order:
                if o in m:
                    handles.setdefault(o, ax.barh(y, m[o], left=left, height=0.75, label=o,
                                                  **styles[o]))
                    left += m[o].values
            _errorbars(ax, y, left, sd)
            top = float(np.nanmax(left + np.nan_to_num(sd.to_numpy(float)))) if len(left) else 1
            _int_axis(ax, 'x', 0, top if top > 0 else 1)
            env_panel_labels(ax, e, systems)
        labels = [o for o in order if o in handles]
        sub.legend([handles[o] for o in labels], labels, loc='outside upper center',
                   ncol=min(len(labels), 4), title=lab)
        if len(axes) > 1:
            bs.shared_label(sub, axes, xlabel, axis='x')
        else:
            axes[0].set_xlabel(xlabel)
    return fig


def stage_timeline(st_sum, sys_sum, env, n_reps: int):
    """Per system, the mean epochs spent in its stage: solid when some
    replicate converged (the mean of those, ``*`` per converged replicate
    when not all did), light and hatched when none did; right axis, the mean
    groups passed. One panel per environment (``environment_panels``), on one
    epoch range."""
    if st_sum is None or st_sum.empty:
        return None
    from mllf.analysis.online_plots import _lighten
    panels = environment_panels(st_sum['system'], env)
    by_sys = st_sum.set_index('system')
    g = sys_sum.set_index('system') if sys_sum is not None and 'groups' in sys_sum else None
    fig, axes = env_panel_axes(_plt(), panels, row_in=_ROW_IN)
    face = bs.PALETTE['lavender']
    for ax, (e, systems) in zip(axes, panels):
        df = by_sys.loc[systems].reset_index()
        y = np.arange(len(df))
        _rep_bars(ax, y, df, face, _lighten(face), 0.7, 0)
        _labels(ax, y, df['mean'], df['std'], df['marker'])
        env_panel_labels(ax, e, systems)
        bs.value_grid(ax, axis='x')
        if g is not None:
            right = ax.twinx()
            right.set_ylim(ax.get_ylim())
            right.set_yticks(y)
            right.set_yticklabels([f"{g.at[s, 'groups_passed_mean']:.1f}/{int(g.at[s, 'groups'])}"
                                   if s in g.index and g.at[s, 'groups'] == g.at[s, 'groups']
                                   else '-' for s in systems])
    if g is not None:
        right.set_ylabel('Groups passed (mean)')
    for ax in axes:                     # room for the labels before the right axis
        ax.update_datalim([[1.15 * ax.dataLim.x1, 0]])
    finish_env_panels(fig, axes, True, 'Epochs in stage')
    from matplotlib.patches import Patch
    handles = _two_columns([Patch(facecolor=face, edgecolor=bs.INK, label='Converged'),
                            Patch(facecolor=_lighten(face), edgecolor=bs.INK, hatch='///',
                                  label='Not converged')], _marker_handles(n_reps))
    fig.legend(handles=handles, loc='outside upper center', ncol=2)
    return fig


def convergence_systems(sys_sum, env, n_reps: int, shared_x: bool = False):
    """Per system, simulated ns to convergence: MLLF's mean over the
    replicates (``summarize``) and ALF's; side by side, one panel per
    environment (``environment_panels``) with its own x range, or one range
    for all with ``shared_x``."""
    if sys_sum is None or sys_sum.empty:
        return None
    panels = environment_panels(sys_sum['system'], env)
    by_sys = sys_sum.set_index('system')
    has_alf = 'alf_ns' in by_sys and by_sys['alf_ns'].notna().any()
    fig, axes = env_panel_axes(_plt(), panels)
    P = bs.PALETTE
    h = 0.38 if has_alf else 0.7
    off = -h / 2 if has_alf else 0
    for ax, (e, systems) in zip(axes, panels):
        df = by_sys.loc[systems].reset_index()
        y = np.arange(len(df))
        _rep_bars(ax, y, df, P['plum'], P['lavender'], h, off)
        if has_alf:
            _alf_bars(ax, y, df['alf_ns'], df['alf_converged'], h, h / 2)
        _labels(ax, y + off, df['mean'], df['std'], df['marker'])
        if has_alf:
            _labels(ax, y + h / 2, df['alf_ns'])
        env_panel_labels(ax, e, systems)
        bs.value_grid(ax, axis='x')
    finish_env_panels(fig, axes, shared_x, 'Simulated time (ns)')
    fig.legend(handles=_legend_handles(n_reps, has_alf), loc='outside upper center', ncol=2)
    return fig


PANELS_PER_PAGE = 12


def group_pages(grp_sum, env) -> list[list[str]]:
    """The systems of each ``convergence_groups`` page."""
    if grp_sum is None or grp_sum.empty:
        return []
    from mllf.analysis.common import group_count_order
    systems = group_count_order(grp_sum, env)
    return [systems[k:k + PANELS_PER_PAGE] for k in range(0, len(systems), PANELS_PER_PAGE)]


def convergence_groups(grp_sum, sys_sum, env, n_reps: int, systems=None, ncols: int = 3):
    """One panel per system: per group, MLLF's mean ns to pass over the
    replicates (``summarize``) and ALF's. The title gives the mean groups
    passed; the bars' * / ** mark groups passed in only some replicates."""
    if grp_sum is None or grp_sum.empty:
        return None
    from mllf.analysis.common import group_count_order
    systems = systems or group_count_order(grp_sum, env)
    counts = grp_sum.groupby('system').size()
    fig, axes = group_panel_axes(_plt(), [int(counts[s]) for s in systems], ncols)
    P = bs.PALETTE
    ss = {} if sys_sum is None else sys_sum.set_index('system')
    for ax, s in zip(axes, systems):
        g = grp_sum[grp_sum['system'] == s].sort_values('group').reset_index(drop=True)
        y = np.arange(len(g))
        has_alf = 'alf_ns' in g and g['alf_ns'].notna().any()
        h = 0.38 if has_alf else 0.7
        off = -h / 2 if has_alf else 0
        _rep_bars(ax, y, g, P['plum'], P['lavender'], h, off)
        if has_alf:
            _alf_bars(ax, y, g['alf_ns'], g['alf_passed'], h, h / 2)
        _labels(ax, y + off, g['mean'], g['std'], g['marker'])
        ax.set_yticks(y)
        ax.set_yticklabels([f"G{int(r)}" for r in g['group']])
        ax.set_ylim(len(g) - 0.5, -0.5)
        detail = ''
        if s in getattr(ss, 'index', ()):
            r = ss.loc[s]
            detail = f"{r['groups_passed_mean']:.1f}/{len(g)} groups passed (mean)"
        ax.set_title(panel_title(s, detail), fontsize=bs.mpl.rcParams['font.size'] - 1)
    bs.shared_label(fig, axes, 'Simulated time (ns)', axis='x')
    fig.legend(handles=_legend_handles(n_reps), loc='outside upper center', ncol=2)
    fig.get_layout_engine().set(h_pad=0.08)
    return fig


def _int_axis(ax, which, lo, hi, pad=0.0):
    from mllf.analysis.online_plots import _int_axis as int_axis
    int_axis(ax, which, lo, hi, pad)


# report and driver

def report_text(data, sys_sum, st_sum) -> str:
    """Per system: replicates converged, MLLF's mean ns (and s.d.) to
    convergence, ALF's ns and the mean epochs in stage."""
    labels = data['labels']
    lines = [f"Replicates: {len(labels)} ({', '.join(labels)})",
             'Mean ± s.d. (n - 1) over the converged replicates where any converged, '
             'over all otherwise; * per converged replicate when not all converged.', '']
    if sys_sum is not None and not sys_sum.empty:
        env = environments(data)
        df = sys_sum.set_index('system').loc[system_order(sys_sum['system'], env)]
        epochs = {} if st_sum is None else st_sum.set_index('system')
        rows = []
        for s, r in df.iterrows():
            ns = f"{r['mean']:.1f}" + (f" ± {r['std']:.1f}" if r['std'] == r['std'] else '')
            ep = (f"{epochs.at[s, 'mean']:.1f}" if s in getattr(epochs, 'index', ()) else '-')
            rows.append([s, f"{int(r['n_done'])}/{int(r['n'])}", ns + r['marker'],
                         '' if r.get('alf_ns') != r.get('alf_ns') else f"{r['alf_ns']:.1f}"
                         + ('' if r.get('alf_converged') else ' (not conv.)'), ep])
        lines.append(table_text(rows, ['system', 'converged', 'MLLF ns', 'ALF ns',
                                       'epochs']))
        n_all = int((df['n_done'] == df['n']).sum())
        n_any = int((df['n_done'] > 0).sum())
        lines += ['', f'Systems converged in every replicate: {n_all}/{len(df)}; in at '
                      f'least one: {n_any}/{len(df)}']
    return '\n'.join(lines) + '\n'


def analyze_replicates(paths: Sequence, out_dir, labels: Sequence[str] | None = None,
                       only: Sequence[str] | None = None, validation: bool = True,
                       fmt: str = 'png', grayscale: bool = False,
                       shared_x: bool = False) -> Path:
    """Write the averaged figures, tables and report; returns the report's
    path. ``shared_x``: one x range for convergence_systems' environment
    panels."""
    bs.apply_style()
    data = load_replicates(paths, labels)
    n = len(data['labels'])
    env = environments(data)
    out = Output(out_dir, only=only, fmt=fmt, grayscale=grayscale)
    sys_sum, grp_sum = convergence_summaries(data)
    st_sum, ep_sum = stage_summary(data), epoch_summary(data)
    for name, df in (('convergence_systems', sys_sum), ('convergence_groups', grp_sum),
                     ('stage_timeline', st_sum), ('epochs', ep_sum)):
        if df is not None and not df.empty:
            out.table(name, df)
    log.info(f'Figures in {out.figures}')
    out.figure('success_over_epochs', lambda: success_over_epochs(ep_sum, validation))
    out.figure('outcomes_by_epoch', lambda: outcomes_by_epoch(data))
    out.figure('outcomes_by_system', lambda: outcomes_by_system(data, env))
    out.figure('stage_timeline', lambda: stage_timeline(st_sum, sys_sum, env, n))
    out.figure('convergence_systems',
               lambda: convergence_systems(sys_sum, env, n, shared_x=shared_x))
    pages = group_pages(grp_sum, env)
    for k, systems in enumerate(pages, start=1):
        name = 'convergence_groups' if len(pages) == 1 else f'convergence_groups/part{k}'
        out.figure(name, lambda s=systems: convergence_groups(grp_sum, sys_sum, env, n, s))
    path = out.report(report_text(data, sys_sum, st_sum))
    log.info(f'Report: {path}')
    return path
