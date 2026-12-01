"""Group-level end-term correction (bandit.group_correction).

In a group run, each substituent's endpoint collects the end terms (x, s) of
all its partners at the site. Each pair's terms are fine in its own pair run,
but together they can hold an endpoint off:

* one endpoint (``endpoint``): a substituent dominates the site yet almost
  never reaches lambda 0.99, its partners' terms acting there together
  (``system_stages.held_off_sites``; e.g. 1benz g01/g02);
* the whole site (``site``): no substituent at the site reaches 0.99 and it
  barely transitions, while another site in the same run samples normally
  (e.g. indolizine site 1: halving the site's x and s let all 8 substituents
  sample, 103 transitions; zeroing them trapped endpoints). Only the pairs
  holding lambda between their endpoints (``hindsight.edge_between_share`` >=
  ``hindsight.STRANDED_EDGE_SHARE``) are corrected, and only their per-pair
  rules are set aside; when no pair does (lambda spread over three or more
  substituents), every pair at the site.

Pair runs cannot see either, so the correction lives with the group, in
``bandit_state[GROUP_KEY]['<system>|<group combo>']``: per directed pair
(i -> j, original subs) the x[i][j] / s[i][j] the group first ran with
(``base_x`` / ``base_s``) and a ratio for each, ``r_x`` / ``r_s`` (1 =
uncorrected). A flagged run lowers each by its own step (``step_x`` /
``step_s``, scaled by the partner's lambda share for an endpoint) down to its
floor (``floor_x`` / ``floor_s``): x is stepped harder than s, since in the
groups the correction flagged (stage 1 and 1b) the summed x on a substituent
was about twice ALF's and the summed s about 1.2 times. If a later run finds a
substituent whose terms were shrunk now trapped at its own endpoint (it
dominates the site, sits at lambda >= 0.99 in at least ``guard_at_min`` of
those frames, and a site partner is unsampled), half of the last step of each
corrected pair acting on it is undone; other trapped sites (few transitions,
b / c) are left alone. The group's runs then use base x r for those pairs
(``apply_group_values``) in place of the model + pair offsets, and the
corrected values are the model's training targets for those edges
(``correction_targets``), so the model learns what works in the group.
c and b are not touched. Entries written with one ratio (``r`` / ``last``)
read as that ratio for both terms.
"""
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from mllf.cb.hindsight import OFFSET_DIMS, STRANDED_EDGE_SHARE, edge_between_share, pair_key
from mllf.cb.system_stages import held_off_sites


GROUP_KEY = 'group_offsets'
DEFAULTS = {
    # ratio lowered per flagged run (x partner weight), and the lowest ratio
    'step_x': 0.35, 'floor_x': 0.4,
    'step_s': 0.15, 'floor_s': 0.7,
    # endpoint trigger: as bandit.group_holdoff (system_stages.held_off_sites)
    'dominant_min': 0.7, 'at_max': 0.05, 'partner_min': 0.02, 'min_partners': 2,
    # whole-site trigger
    'site_min_subs': 3,            # sites of 2 are left to the pair rules
    'site_max_transitions': 2,
    'other_min_transitions': 10,   # another site in the run sampled normally
    # over-correction guard: a substituent whose partners' terms on it were
    # shrunk dominates its site and sits at lambda >= 0.99 in at least
    # guard_at_min of those frames, with a site partner unsampled (indolizine,
    # x / s zeroed: 3 of 8 unsampled, 0.48 at the endpoint; halved: all
    # sampled, 0.06)
    'guard_at_min': 0.3,
    # training target sd: max(target_sd_frac x |value|, target_sd_min)
    'target_sd_frac': 0.1, 'target_sd_min': 0.1,
    'history': 20,
}
END_COLS = (OFFSET_DIMS['skew'], OFFSET_DIMS['end'])   # x, s
TERMS = ('x', 's')


def correction_config(bandit_cfg: dict | None) -> dict | None:
    """bandit.group_correction merged over DEFAULTS; None when not set."""
    cfg = (bandit_cfg or {}).get('group_correction')
    if cfg is None or cfg is False:
        return None
    cfg = dict(cfg) if isinstance(cfg, dict) else {}
    # a single step / floor (the former keys) sets both terms
    for k in ('step', 'floor'):
        if k in cfg:
            v = cfg.pop(k)
            for t in TERMS:
                cfg.setdefault(f'{k}_{t}', v)
    return {**DEFAULTS, **cfg}


def ratios(p: dict) -> tuple[float, float]:
    """(r_x, r_s) of a pair entry; a one-ratio entry (``r``) gives it for both."""
    r = float(p.get('r', 1.0))
    return float(p.get('r_x', r)), float(p.get('r_s', r))


def _corrected(p: dict | None) -> bool:
    return p is not None and min(ratios(p)) < 1.0


def group_id(system: str, combo_name: str) -> str:
    """Key of a group combo in the correction state."""
    return f"{system}|{combo_name}"


def edge_id(system: str, a: tuple[int, int], b: tuple[int, int]) -> str:
    """Directed pair a -> b (original (site, sub) labels)."""
    key, forward = pair_key(system, a, b)
    return f"{key}|{'fwd' if forward else 'rev'}"


def run_sites(labels: Sequence[tuple[int, int]]) -> list[tuple[int, list[int]]]:
    """(original site, nodes) in node order, the order of the output's per-site transitions."""
    out: list[tuple[int, list[int]]] = []
    for n, (site, _) in enumerate(labels):
        if not out or out[-1][0] != site:
            out.append((site, []))
        out[-1][1].append(n)
    return out


def _site_transitions(saved_data: dict) -> list[float]:
    tr = saved_data.get('transitions') or []
    return [float(v) for v in (tr.values() if isinstance(tr, dict) else tr)]


def flagged_sites(saved_data: dict, labels: Sequence[tuple[int, int]], cfg: dict,
                  block_offset: int = 2) -> list[dict]:
    """Sites of a group run whose end terms hold an endpoint off.

    Returns [{'kind': 'endpoint' | 'site', 'site', 'nodes', 'edges': {(i, j):
    weight}, 'whole'}]: the directed edges (node indices) whose x[i][j] /
    s[i][j] are shrunk, weighted 0-1. Endpoint: each partner j -> the held-off
    substituent v, weighted by j's lambda share over the largest partner's.
    Site: both directions of each pair holding lambda between its endpoints
    (weight 1), or, when none does, every directed edge within the site.
    'whole': the per-pair rules of every pair at the site are set aside for
    this run (an endpoint, or a site with no such pair), not only the
    corrected edges'."""
    pops = [float(p) for p in (saved_data.get('populations') or [])]
    trans = _site_transitions(saved_data)
    sites = run_sites(labels)
    out: dict[int, dict] = {}
    for idx, (site, nodes) in enumerate(sites):
        if len(nodes) < int(cfg['site_min_subs']) or idx >= len(trans):
            continue
        others = [t for k, t in enumerate(trans) if k != idx]
        if (sum(pops[n] for n in nodes if n < len(pops)) <= 0
                and trans[idx] <= float(cfg['site_max_transitions'])
                and others and max(others) >= float(cfg['other_min_transitions'])):
            held = {(i, j): 1.0 for i in nodes for j in nodes if i != j
                    and (edge_between_share(saved_data, min(i, j), max(i, j), block_offset)
                         or 0.0) >= STRANDED_EDGE_SHARE}
            out[site] = {'kind': 'site', 'site': site, 'nodes': nodes, 'whole': not held,
                         'edges': held or {(i, j): 1.0 for i in nodes for j in nodes if i != j}}
    for h in held_off_sites(saved_data, cfg):
        v = int(h['dom']) - block_offset
        if not 0 <= v < len(labels) or labels[v][0] in out:
            continue
        shares = {int(b) - block_offset: float(s) for b, s in h['partners'].items()}
        shares = {j: s for j, s in shares.items() if 0 <= j < len(labels)}
        if not shares:
            continue
        top = max(shares.values())
        site = labels[v][0]
        out[site] = {'kind': 'endpoint', 'site': site, 'dom': v, 'whole': True,
                     'nodes': next(n for s, n in sites if s == site),
                     'edges': {(j, v): s / top for j, s in shares.items()}}
    return list(out.values())


def _trapped_target(saved_data: dict, nodes: Sequence[int], targets: Sequence[int], cfg: dict,
                    block_offset: int = 2) -> int | None:
    """The node among ``targets`` (substituents whose partners' terms on
    them were shrunk) now trapped at its own endpoint: it dominates the site
    at lambda >= 0.99 in at least guard_at_min of those frames while a site
    partner is unsampled. None otherwise."""
    pops = [float(p) for p in (saved_data.get('populations') or [])]
    if all(n < len(pops) and pops[n] > 0 for n in nodes):
        return None
    for h in saved_data.get('site_holdoff') or []:
        v = int(h.get('dom', -1)) - block_offset
        if v in targets and float(h.get('at_frac', 0)) >= float(cfg['guard_at_min']):
            return v
    return None


def _lowest_ratio(pairs: dict, system: str, labels, edges, k: int) -> float:
    """Lowest ratio (k 0: x, 1: s) of a flagged site's pairs (1 if none stored)."""
    vals = [ratios(pairs[e])[k] for e in (edge_id(system, labels[i], labels[j]) for i, j in edges)
            if e in pairs]
    return min(vals, default=1.0)


def _m(mat, r, c) -> float | None:
    try:
        v = float(mat[r][c])
    except (IndexError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def update_group(state: dict, system: str, combo_name: str, saved_data: dict,
                 labels: Sequence[tuple[int, int]], applied: dict, cfg: dict,
                 epoch: int, run: str) -> dict:
    """Record one group run: step the flagged sites' pairs, or guard back a
    corrected site that overshot. ``applied``: the run's own x/s matrices
    (``read_applied_biases``), the base for pairs seen for the first time.

    Returns {'flagged': flagged_sites output, 'stepped': any ratio lowered,
    'capped': a flagged pair already at both floors, 'guarded': sites guarded,
    'edges': {(i, j): (base_x, base_s, r_x, r_s)} for every edge at a flagged
    or guarded site (the values the group now uses)}."""
    flagged = flagged_sites(saved_data, labels, cfg)
    entry = state.setdefault(GROUP_KEY, {}).setdefault(group_id(system, combo_name),
                                                       {'pairs': {}, 'history': []})
    pairs = entry['pairs']
    xm, sm = applied.get('x') or [], applied.get('s') or []
    step = {t: float(cfg[f'step_{t}']) for t in TERMS}
    floor = {t: float(cfg[f'floor_{t}']) for t in TERMS}
    out = {'flagged': flagged, 'stepped': False, 'capped': False, 'guarded': [], 'edges': {}}
    flagged_site_ids = {f['site'] for f in flagged}

    def _pair(i, j):
        eid = edge_id(system, labels[i], labels[j])
        p = pairs.get(eid)
        if p is None:
            bx, bs = _m(xm, i, j), _m(sm, i, j)
            if bx is None or bs is None:
                return eid, None
            p = pairs[eid] = {'base_x': bx, 'base_s': bs}
        if 'r' in p:            # one-ratio entry: split it
            r, last = float(p.pop('r')), float(p.pop('last', 0.0))
            p.update({'r_x': r, 'r_s': r, 'last_x': last, 'last_s': last})
        for t in TERMS:
            p.setdefault(f'r_{t}', 1.0)
            p.setdefault(f'last_{t}', 0.0)
        return eid, p

    def _vals(p):
        return (p['base_x'], p['base_s']) + ratios(p)

    for f in flagged:
        for (i, j), w in f['edges'].items():
            eid, p = _pair(i, j)
            if p is None:
                continue
            moved = False
            for t in TERMS:
                new = max(floor[t], p[f'r_{t}'] - step[t] * w)
                if new < p[f'r_{t}'] - 1e-9:
                    p[f'last_{t}'], p[f'r_{t}'] = p[f'r_{t}'] - new, new
                    moved = True
            if moved:
                out['stepped'] = True
            else:
                out['capped'] = True
        for i in f['nodes']:
            for j in f['nodes']:
                if i != j:
                    p = pairs.get(edge_id(system, labels[i], labels[j]))
                    # a targeted site keeps its other pairs' rules unless corrected earlier
                    if p is not None and (f.get('whole', True) or (i, j) in f['edges']
                                          or _corrected(p)):
                        out['edges'][(i, j)] = _vals(p)
    for _idx, (site, nodes) in enumerate(run_sites(labels)):
        if site in flagged_site_ids:
            continue
        ids = [(i, j, edge_id(system, labels[i], labels[j]))
               for i in nodes for j in nodes if i != j]
        corrected = [(i, j, e) for i, j, e in ids if _corrected(pairs.get(e))]
        if not corrected:
            continue
        v = _trapped_target(saved_data, nodes, sorted({j for _, j, _ in corrected}), cfg)
        if v is None:
            continue
        for i, j, _e in corrected:
            if j != v:
                continue
            _, p = _pair(i, j)
            for t in TERMS:
                back = p[f'last_{t}'] / 2.0
                p[f'r_{t}'], p[f'last_{t}'] = min(1.0, p[f'r_{t}'] + back), back
            out['edges'][(i, j)] = _vals(p)
        out['guarded'].append(site)
    if flagged or out['guarded']:
        entry['history'].append({
            'epoch': int(epoch), 'run': str(run), 'stepped': out['stepped'],
            'capped': out['capped'],
            'flagged': [{'kind': f['kind'], 'site': f['site'],
                         **({'dom': f"s{labels[f['dom']][0]}:{labels[f['dom']][1]}"}
                            if 'dom' in f else {})}
                        for f in flagged],
            'guarded': out['guarded'],
            # lowest ratio of each flagged site's pairs: 'ratio' x, 'ratio_s' s
            **{key: {str(f['site']): round(_lowest_ratio(pairs, system, labels, f['edges'], k), 3)
                     for f in flagged}
               for key, k in (('ratio', 0), ('ratio_s', 1))}})
        del entry['history'][:-int(cfg['history'])]
    return out


def apply_group_values(actions: torch.Tensor, state: dict | None, system: str, combo_name: str,
                       labels: Sequence[tuple[int, int]] | None,
                       edge_index: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Set each corrected pair's x / s (columns skew / end) to base_x r_x /
    base_s r_s, on a copy. Groups without corrections (and pair combos) are
    unchanged."""
    entry = ((state or {}).get(GROUP_KEY) or {}).get(group_id(system, combo_name))
    if not entry or not labels:
        return actions, 0
    pairs = entry.get('pairs') or {}
    out, n = actions.clone(), 0
    for k in range(edge_index.size(1)):
        i, j = int(edge_index[0, k]), int(edge_index[1, k])
        if i >= len(labels) or j >= len(labels):
            continue
        p = pairs.get(edge_id(system, labels[i], labels[j]))
        if not _corrected(p):
            continue
        rx, rs = ratios(p)
        out[k, END_COLS[0]] = p['base_x'] * rx
        out[k, END_COLS[1]] = p['base_s'] * rs
        n += 1
    return out, n


def correction_targets(edge_index: torch.Tensor, result: dict, cfg: dict
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For ``update_group``'s result: ([E, 4] targets, [E, 4] var, [E] mask of
    edges at a flagged or guarded site; at a targeted ``site`` flag, of its
    corrected edges only). Masked edges get their pair's corrected x / s as
    targets (sd max(target_sd_frac x |value|, target_sd_min)); their b and c
    (var inf) and other edges are untouched by the caller."""
    E = edge_index.size(1)
    t = torch.zeros(E, 4, dtype=torch.float64)
    v = torch.full((E, 4), math.inf, dtype=torch.float64)
    mask = torch.zeros(E, dtype=torch.bool)
    nodes = {n for f in result['flagged'] if f.get('whole', True) for n in f['nodes']}
    edges = result['edges']
    frac, floor = float(cfg['target_sd_frac']), float(cfg['target_sd_min'])
    for k in range(E):
        i, j = int(edge_index[0, k]), int(edge_index[1, k])
        if (i, j) in edges:
            bx, bs, rx, rs = edges[(i, j)]
            for col, val in zip(END_COLS, (bx * rx, bs * rs)):
                t[k, col] = val
                v[k, col] = max(frac * abs(val), floor) ** 2
            mask[k] = True
        elif i in nodes and j in nodes:
            mask[k] = True
    return t, v, mask


def run_record(state: dict | None, system: str, combo_name: str, run: str) -> dict | None:
    """The history record ``update_group`` wrote for this run, if any."""
    entry = ((state or {}).get(GROUP_KEY) or {}).get(group_id(system, combo_name)) or {}
    name = Path(str(run)).name
    return next((h for h in reversed(entry.get('history') or [])
                if Path(h.get('run', '')).name == name), None)
