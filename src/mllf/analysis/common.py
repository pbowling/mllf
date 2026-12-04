"""Shared pieces of the analyses: dependency check, environments, the output
directory (figures, tables, report) and a small pickle cache."""
import logging
import os
import pickle
import re
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


log = logging.getLogger(__name__)

ENVIRONMENTS = ('vacuum', 'solvent', 'protein')


def require_plotting() -> None:
    """Raise a clear error when the analysis dependencies are missing."""
    missing = []
    for mod in ('matplotlib', 'pandas', 'PIL'):
        try:
            __import__(mod)
        except ImportError:
            missing.append('pillow' if mod == 'PIL' else mod)
    if missing:
        raise ImportError(f"mllf analyze needs {', '.join(missing)}: "
                          "pip install 'mllf[analysis]'")
    # mathtext's font setup reports missing fallback families (e.g. 'cursive')
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)


def environment_of(system: str, solvent_state: str | None = None) -> str:
    """'vacuum', 'solvent' or 'protein', from the system's solvent_state when
    given, else from its name's suffix."""
    state = (solvent_state or '').lower()
    if state in ('gas', 'vacuum', 'vac'):
        return 'vacuum'
    if state == 'protein':
        return 'protein'
    if state in ('solv', 'solvent'):
        return 'solvent'
    n = system.lower()
    if n.endswith(('_vac', '_vacuum', '_gas')):
        return 'vacuum'
    if n.endswith(('_protein', '_prot')):
        return 'protein'
    return 'solvent'


def system_order(systems: Iterable[str], env: dict[str, str] | None = None) -> list[str]:
    """Systems by environment (vacuum, solvent, protein), then name."""
    env = env or {}
    rank = {e: i for i, e in enumerate(ENVIRONMENTS)}
    return sorted(set(systems), key=lambda s: (rank[env.get(s) or environment_of(s)], s))


SPLIT_ENVIRONMENTS_FROM = 15    # systems; fewer share one panel


def environment_panels(systems: Iterable[str], env: dict[str, str] | None = None,
                       split_from: int = SPLIT_ENVIRONMENTS_FROM
                       ) -> list[tuple[str, list[str]]]:
    """[(environment, its systems in ``system_order``)] for each environment
    (vacuum, solvent, protein) that has any of ``systems``; with fewer than
    ``split_from`` systems, one panel [('', all of them)]."""
    env = env or {}
    order = system_order(systems, env)
    if len(order) < split_from:
        return [('', order)]
    panels = [(e, [s for s in order if (env.get(s) or environment_of(s)) == e])
              for e in ENVIRONMENTS]
    return [(e, ss) for e, ss in panels if ss]


_ENV_TOKEN_RE = re.compile(r'_(?:vac|vacuum|gas|solvent|solv|water|protein|prot)(?=_|$)')


def short_name(system: str) -> str:
    """The system's name without its environment token (``biovia_cdk21_vacuum``
    -> ``biovia_cdk21``, ``abl_protein_mutant`` -> ``abl_mutant``), for panels
    already headed by the environment."""
    return _ENV_TOKEN_RE.sub('', system, count=1) or system


def panel_title(name: str, detail: str = '', width: int = 26) -> str:
    """A small-panel title: ``name`` broken at underscores to lines of at
    most ``width`` characters, then ``detail`` on its own line."""
    lines, line = [], ''
    for part in name.split('_'):
        piece = f'{line}_{part}' if line else part
        if line and len(piece) > width:
            lines.append(line + '_')
            line = part
        else:
            line = piece
    lines.append(line)
    return '\n'.join(lines + ([detail] if detail else []))


def env_panel_axes(plt, panels: list[tuple[str, list[str]]], row_in: float = 0.3):
    """(figure, axes) for ``environment_panels``: side by side, double width
    when split, every panel as tall as the longest so rows line up."""
    rows = max(len(ss) for _, ss in panels)
    fig = plt.figure(figsize=(env_panel_width(panels), row_in * rows + 1.6))
    return fig, env_axes_in(fig, panels)


def env_panel_width(panels) -> float:
    """Figure width (inches): wider than double width for side-by-side
    environment panels, one and a half otherwise."""
    from mllf.analysis import style as bs
    return 1.15 * bs.WIDTHS['double'] if len(panels) > 1 else bs.WIDTHS['onehalf']


def env_axes_in(container, panels) -> list:
    """One axes per environment panel, side by side in ``container`` (a
    figure or subfigure), every panel as tall as the longest."""
    rows = max(len(ss) for _, ss in panels)
    axes = list(container.subplots(1, len(panels), squeeze=False)[0])
    for ax in axes:
        ax.set_ylim(rows - 0.5, -0.5)
    return axes


def env_panel_labels(ax, environment: str, systems: list[str]) -> None:
    """System tick labels (short names under an environment heading) and the
    heading."""
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([short_name(s) for s in systems] if environment else systems)
    if environment:
        ax.set_title(environment.capitalize())


def finish_env_panels(fig, axes, shared_x: bool, xlabel: str) -> None:
    """Every panel from 0: to its own data (labels' headroom included) or,
    with ``shared_x``, to the widest panel's; a few ticks each; one x label."""
    from matplotlib.ticker import MaxNLocator
    top = max(ax.dataLim.x1 for ax in axes)
    for ax in axes:
        ax.set_xlim(0, top if shared_x else ax.dataLim.x1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4 if len(axes) > 1 else 6))
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, 'set'):
        engine.set(h_pad=0.08)                   # room between the legend and headings
    if len(axes) > 1:
        from mllf.analysis import style as bs
        bs.shared_label(fig, axes, xlabel, axis='x')
    else:
        axes[0].set_xlabel(xlabel)


def group_count_order(grp_df, env: dict[str, str] | None = None) -> list[str]:
    """The systems of a per-group table (one row per group) by their number
    of groups, then environment and name, so the panels of a row of
    ``group_panel_axes`` mostly have the same number of groups."""
    counts = grp_df.groupby('system').size()
    rank = {s: k for k, s in enumerate(system_order(counts.index, env))}
    return sorted(counts.index, key=lambda s: (int(counts[s]), rank[s]))


def group_panel_axes(plt, counts: list[int], ncols: int = 3, row_in: float = 0.3,
                     extra_in: float = 1.0):
    """(figure, one axes per system) for per-group panels: ``ncols`` to a
    row, each panel as tall as its own group count (``counts``) at one bar
    thickness, top-aligned, blank space below the shorter panels of a row."""
    from mllf.analysis import style as bs
    nrows = -(-len(counts) // ncols)
    heights = [max(counts[r * ncols:(r + 1) * ncols]) for r in range(nrows)]
    fig = plt.figure(figsize=(bs.WIDTHS['double'],
                              sum(row_in * h + 0.9 for h in heights) + extra_in))
    gs = fig.add_gridspec(nrows, ncols, height_ratios=heights)
    axes = []
    for k, n in enumerate(counts):
        cell, top = gs[k // ncols, k % ncols], heights[k // ncols]
        if n < top:
            cell = cell.subgridspec(2, 1, height_ratios=[n, top - n], hspace=0)[0]
        ax = fig.add_subplot(cell)
        ax.set_ylim(n - 0.5, -0.5)
        axes.append(ax)
    return fig, axes


def load_cache(path: Path) -> dict:
    """A pickled analysis cache, or {} if it is missing or unreadable."""
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):
        return {}


def save_cache(path: Path, data: dict) -> None:
    """Pickle ``data`` to ``path`` through a temporary file, so readers never
    see a partial cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # a temporary file of its own: analyses running at once share caches
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    with os.fdopen(fd, 'wb') as f:
        pickle.dump(data, f)
    os.replace(tmp, path)


FORMATS = ('png', 'pdf')


class Output:
    """The analysis output directory: ``figures/`` (each figure as PNG, the
    default, or as a vector PDF with editable text; ``grayscale`` adds a
    grayscale PNG preview), ``tables/`` (one CSV per figure or table) and
    ``report.txt``. ``only`` limits which figures (or folders of figures)
    are made."""

    def __init__(self, out_dir, only: Sequence[str] | None = None, fmt: str = 'png',
                 grayscale: bool = False):
        if fmt not in FORMATS:
            raise ValueError(f"figure format {fmt!r}; choose from {', '.join(FORMATS)}")
        self.fmt = fmt
        self.grayscale = grayscale
        self.dir = Path(out_dir)
        self.figures = self.dir / 'figures'
        self.tables = self.dir / 'tables'
        for d in (self.figures, self.tables):
            d.mkdir(parents=True, exist_ok=True)
        self.only = set(only) if only else None
        self.written: list[str] = []
        self.skipped: dict[str, str] = {}

    def wanted(self, name: str) -> bool:
        """``name`` is selected; a name in a folder (``parity_systems/x``) is
        selected by its folder."""
        return self.only is None or name in self.only or name.split('/')[0] in self.only

    def figure(self, name: str, make: Callable[[], object | None]) -> None:
        """Make and save one figure. ``make`` returns the matplotlib figure, or
        None (or raises ValueError) when the data cannot support it."""
        if not self.wanted(name):
            return
        import matplotlib.pyplot as plt

        from mllf.analysis import style as bs
        try:
            fig = make()
        except ValueError as e:
            self.skipped[name] = str(e)
            log.info(f"  {name}: skipped ({e})")
            return
        if fig is None:
            self.skipped[name] = 'no data'
            log.info(f"  {name}: skipped (no data)")
            return
        (self.figures / name).parent.mkdir(parents=True, exist_ok=True)
        bs.save(fig, str(self.figures / name), formats=(self.fmt,), gray_preview=self.grayscale)
        plt.close(fig)
        self.written.append(name)
        log.info(f"  {name}")

    def table(self, name: str, df) -> Path:
        """Write ``df`` to ``tables/<name>.csv`` and return the path."""
        path = self.tables / f'{name}.csv'
        df.to_csv(path, index=False)
        return path

    def report(self, text: str) -> Path:
        """Write the text report to ``report.txt`` and return the path."""
        path = self.dir / 'report.txt'
        path.write_text(text)
        return path


def table_text(rows: list[Sequence], header: Sequence[str]) -> str:
    """A plain-text table with aligned columns (numbers right-aligned)."""
    cells = [[str(h) for h in header]] + [[_cell(v) for v in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    numeric = [all(_is_num(r[i]) for r in rows) if rows else False for i in range(len(header))]
    lines = []
    for k, r in enumerate(cells):
        parts = [c.rjust(w) if numeric[i] and k else c.ljust(w)
                 for i, (c, w) in enumerate(zip(r, widths))]
        lines.append('  ' + '  '.join(parts).rstrip())
        if k == 0:
            lines.append('  ' + '  '.join('-' * w for w in widths))
    return '\n'.join(lines)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) or v is None


def _cell(v) -> str:
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, float):
        if v != v:            # NaN
            return '-'
        return f'{v:.2f}' if abs(v) < 100 else f'{v:.0f}'
    return str(v)
