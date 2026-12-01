"""Substituent groups for multisite runs.

Large series cannot run as one group: a group passes only when one run visits every
substituent, and convergence falls as a site grows (in refinement runs, 98% of groups
whose largest site had 4-5 substituents passed, 82% at 6, 59% at 7-8 and none at 9 or
more). Every group also costs simulations, so this module makes the fewest groups that
follow the rules of the user guide (Running on Your System, Building Groups That
Converge):

1. At most ``max_per_site`` substituents per site in a group (default 6). A site that
   fits stays whole; a larger one is cut into the fewest lists that fit, each with the
   site's reference.
2. Like with like, by size first: substituents are sorted by the heavy atoms they add
   to the site's reference substituent and cut into contiguous lists, so a list holds
   substituents of similar size; the chemistry class (:func:`describe`) breaks ties.
   Groups converged nearly as often with a spread of 0-8 added heavy atoms (80-85%), so
   different chemistry of similar size shares a group; a spread of 9 or more (67%) is
   flagged. Sulfonyl substituents, which trapped the groups they shared, get lists of
   their own when a site is cut anyway.
3. Substituents of different net charge never share a list. Charged substituents are
   split by charge alone and run without the neutral reference, with a bridge pair to
   it; that perturbation changes the net charge and needs a charge correction.
4. Lists of different sites run together, so a series needs as many groups as its
   most crowded site, and every ligand is an end state of some group: a compound with
   substituents at two or more sites joins the group that needs the fewest additions.
   Every group connects to the reference through its reference substituent or a bridge.

The classes, in order: ``small`` (alkyl, ether, alcohol, amine, nitro ...), ``halogen``,
``carbonyl``, ``amide/acid``, ``ring`` with the ring's heteroatoms (``ring``,
``ring N``, ``ring N2`` ...), ``ring system`` (two or more new rings), ``sulfonyl``
(sulfonamides, sulfones, sulfonates) and ``phosphorus``. Expect the rules to be refined
as more series are tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mllf.prep.crn import MICRO


__all__ = ['DEFAULT_MAX_PER_SITE', 'Grouping', 'SubstituentInfo', 'describe', 'make_groups',
           'report']

DEFAULT_MAX_PER_SITE = 6
# Two atoms of the same CGenFF type this close (Angstrom) are the same atom of the site's
# reference substituent: the common-core search's tolerance (cutoff 0.8 + 0.3).
SAME_ATOM_A = 1.1
HALOGENS = ('F', 'Cl', 'Br', 'I')
# Size spread (heavy atoms added) at a site from which groups converged less often: 67%
# of refinement groups with a spread of 9 or more passed, 80-85% below it.
SIZE_SPREAD_FLAG = 9
CLASS_ORDER = ('small', 'halogen', 'carbonyl', 'amide/acid', 'ring', 'ring system',
               'sulfonyl', 'phosphorus')


@dataclass
class SubstituentInfo:
    """What a substituent adds to its site's reference substituent.

    Attributes
    ----------
    site, index : int
        Site and substituent number (from 1).
    ligand : str
        The ligand it comes from.
    label : str
        Its class (module docstring).
    size : int
        Heavy atoms it adds to the reference substituent.
    charge : int
        Its charge relative to the reference substituent, rounded to an integer (e);
        nonzero only for a substituent that changes the ligand's net charge.
    """

    site: int
    index: int
    ligand: str
    label: str
    size: int
    charge: int


@dataclass
class Grouping:
    """Groups for a series, with the bridges and the substituent classes behind them.

    Attributes
    ----------
    groups : list of dict
        ``{site: [substituents]}``, the first substituent at each site its reference.
    labels : list of str
        A short description of each group.
    bridges : list of dict
        Pairs ``{site: [reference, substituent]}`` linking each charged group to the
        neutral reference; they change the net charge.
    info : dict
        ``(site, index)`` to :class:`SubstituentInfo`.
    compounds : dict
        Ligand name to the substituent it carries at each site.
    """

    groups: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    bridges: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    compounds: dict = field(default_factory=dict)


def _rings(lig) -> list[list[str]]:
    """Smallest set of smallest rings of the ligand's heavy atoms (from its bonds)."""
    from rdkit import Chem
    heavy = lig.heavy_atoms()
    index = {a: i for i, a in enumerate(heavy)}
    mol = Chem.RWMol()
    for _ in heavy:
        mol.AddAtom(Chem.Atom(0))
    for a, b in lig.bonds:
        if a in index and b in index:
            mol.AddBond(index[a], index[b], Chem.BondType.SINGLE)
    mol = mol.GetMol()
    # the smallest set of smallest rings: a fused bicycle is two rings, not its envelope
    return [[heavy[i] for i in ring] for ring in Chem.GetSymmSSSR(mol)]


def _label(lig, new: set, rings) -> str:
    """The class of a substituent from the heavy atoms it adds (``new``)."""
    nbrs = lig.neighbors()

    def heavy_nbrs(a):
        return [b for b in nbrs[a] if lig.element[b] not in ('H', 'LP')]

    def terminal_o(b):
        return lig.element[b] == 'O' and len(nbrs[b]) == 1

    el = {a: lig.element[a] for a in new}
    if any(e == 'S' and sum(terminal_o(b) for b in heavy_nbrs(a)) >= 2 for a, e in el.items()):
        return 'sulfonyl'
    if 'P' in el.values():
        return 'phosphorus'
    new_rings = [r for r in rings if sum(a in new for a in r) * 2 > len(r)]
    if len(new_rings) >= 2:
        return 'ring system'
    if new_rings:
        hetero = sorted(lig.element[a] for a in new_rings[0] if lig.element[a] in ('N', 'O', 'S'))
        counts = ''.join(f'{e}{hetero.count(e) if hetero.count(e) > 1 else ""}'
                         for e in sorted(set(hetero)))
        return f'ring {counts}' if counts else 'ring'
    if any(e in HALOGENS for e in el.values()):
        return 'halogen'
    for a in new:
        if el[a] != 'C' or not any(terminal_o(b) for b in heavy_nbrs(a)):
            continue
        donors = [b for b in heavy_nbrs(a) if lig.element[b] == 'N'
                  or (lig.element[b] == 'O' and any(lig.is_hydrogen(h) for h in nbrs[b]))]
        return 'amide/acid' if donors else 'carbonyl'
    return 'small'


def describe(hybrid) -> dict[tuple[int, int], SubstituentInfo]:
    """Class, size and charge of every substituent of a hybrid ligand.

    A substituent's heavy atoms that coincide with an atom of the same CGenFF type in
    its site's reference substituent (within :data:`SAME_ATOM_A`) are shared scaffold;
    the rest are what it adds, and they decide its class and size. Its charge is the
    difference from the reference substituent's.
    """
    out = {}
    for s, site in enumerate(hybrid.sites, start=1):
        ref = site[0]
        ref_atoms = [(ref.ligand.atom_type[a], ref.ligand.xyz[a]) for a in ref.atoms
                     if ref.ligand.element[a] not in ('H', 'LP')]
        for m, sub in enumerate(site, start=1):
            g = sub.ligand
            new = set()
            for a in sub.atoms:
                if g.element[a] in ('H', 'LP'):
                    continue
                if not any(t == g.atom_type[a] and np.linalg.norm(x - g.xyz[a]) <= SAME_ATOM_A
                           for t, x in ref_atoms):
                    new.add(a)
            # Relative to the reference: renormalization can leave every substituent of
            # a site with the same fractional charge (+0.74 e, say), and only a
            # difference from the reference changes the ligand's net charge.
            charge = round((sum(sub.charge.values()) - sum(ref.charge.values())) / MICRO)
            label = _label(g, new, _rings(g)) if m > 1 else 'reference'
            out[(s, m)] = SubstituentInfo(s, m, g.name, label, len(new), charge)
    return out


def _class_rank(info: SubstituentInfo) -> int:
    base = 'ring' if info.label.startswith('ring ') else info.label
    return CLASS_ORDER.index(base) if base in CLASS_ORDER else len(CLASS_ORDER)


def _even(members, room):
    """``members`` cut into the fewest contiguous chunks of at most ``room``, sizes even."""
    n = math.ceil(len(members) / room)
    size = math.ceil(len(members) / n)
    return [members[i:i + size] for i in range(0, len(members), size)]


def _describe_chunk(subs, info, site) -> str:
    members = [info[(site, m)] for m in subs if m != 1]
    labels = sorted({i.label for i in members}, key=lambda lab: (
        _class_rank(SubstituentInfo(0, 0, '', lab, 0, 0)), lab))
    sizes = [i.size for i in members]
    return f"adds {min(sizes)}-{max(sizes)} heavy atoms ({', '.join(labels)})"


def _site_chunks(site: int, subs, info, max_per_site: int):
    """A site's substituents as group site lists: the fewest that fit, similar in size.

    Returns (neutral lists, charged lists). Neutral lists start with the site's
    reference (substituent 1). A site whose neutral substituents fit in one list stays
    whole; otherwise they are sorted by the heavy atoms they add (class breaks ties) and
    cut into the fewest even chunks, with sulfonyl substituents, which trapped the groups
    they shared, in chunks of their own. Charged substituents are split by charge alone,
    each list without the reference; a single one becomes a pair with the reference.
    Each charged entry is (list, charge, bridge or None).
    """
    others = [m for m in subs if m != 1]
    neutral = sorted((m for m in others if info[(site, m)].charge == 0),
                     key=lambda m: (info[(site, m)].size, _class_rank(info[(site, m)]), m))
    room = max_per_site - 1
    if len(neutral) <= room:
        parts = [neutral] if neutral else []
    else:
        sulfonyl = [m for m in neutral if info[(site, m)].label == 'sulfonyl']
        rest = [m for m in neutral if m not in sulfonyl]
        parts = (_even(rest, room) if rest else []) + (_even(sulfonyl, room) if sulfonyl else [])
    charged = []
    for q in sorted({info[(site, m)].charge for m in others} - {0}):
        members = sorted((m for m in others if info[(site, m)].charge == q),
                         key=lambda m: (info[(site, m)].size, m))
        for part in _even(members, max_per_site):
            if len(part) == 1:
                charged.append(([1] + part, q, None))
            else:
                charged.append((part, q, [1, part[0]]))
    return [[1] + p for p in parts], charged


def _covers(group: dict, combo: dict) -> bool:
    """Whether a compound ({site: sub}) is an end state of a group."""
    for s, m in combo.items():
        if s in group:
            if m not in group[s]:
                return False
        elif m != 1:
            return False
    return True


def make_groups(hybrid, compounds: dict, max_per_site: int = DEFAULT_MAX_PER_SITE) -> Grouping:
    """The fewest groups that cover every compound of a series by the module's rules.

    Parameters
    ----------
    hybrid : Hybrid
        From :func:`mllf.prep.crn.renormalize`.
    compounds : dict
        Ligand name to ``{site: substituent}``, from
        :func:`mllf.prep.mcs.ligand_substituents`.
    max_per_site : int, optional
        Most substituents per site in a group (default 6).

    Returns
    -------
    Grouping

    Raises
    ------
    ValueError
        If ``max_per_site`` is below 2 or a compound is left uncovered.
    """
    if max_per_site < 2:
        raise ValueError('max_per_site must be at least 2')
    info = describe(hybrid)
    result = Grouping(info=info, compounds=compounds)
    nsites = len(hybrid.sites)
    neutral, charged = {}, {}
    for s in range(1, nsites + 1):
        neutral[s], charged[s] = _site_chunks(s, range(1, len(hybrid.sites[s - 1]) + 1), info,
                                              max_per_site)
    # Neutral lists of different sites run together: as many groups as the site that
    # needs the most, not their sum.
    groups = []
    for i in range(max((len(v) for v in neutral.values()), default=0)):
        groups.append({s: list(v[i]) for s, v in neutral.items() if i < len(v)})
    charged_at = []                         # (group index, site, charge) of charged lists
    for s in range(1, nsites + 1):
        for lst, q, bridge in charged[s]:
            charged_at.append((len(groups), s, q))
            groups.append({s: list(lst)})
            if bridge:
                result.bridges.append({s: bridge})

    def charge_of(lst, s):
        qs = {info[(s, m)].charge for m in lst if m != 1}
        return qs.pop() if len(qs) == 1 else 0

    # Compounds not yet end states (substituents at two or more sites) join the group
    # that needs the fewest additions and has room, with matching charges.
    for name, combo in compounds.items():
        if any(_covers(g, combo) for g in groups + result.bridges):
            continue
        best = None
        for gi, g in enumerate(groups):
            adds, ok = 0, True
            for s, m in combo.items():
                lst = g.get(s, [1])
                if m in lst:
                    continue
                q = info[(s, m)].charge
                # a substituent joins only a list of its own charge; a charged one never
                # starts a list in a neutral group
                same = charge_of(lst, s) == q if len(lst) > 1 else q == 0
                if m == 1 or len(lst) + 1 > max_per_site or not same:
                    ok = False
                    break
                adds += 1
            if ok and (best is None or adds < best[0]):
                best = (adds, gi)
        if best is None:
            groups.append({s: [1, m] for s, m in combo.items() if m != 1})
        else:
            g = groups[best[1]]
            for s, m in combo.items():
                if m != 1 and m not in g.get(s, [1]):
                    g.setdefault(s, [1]).append(m)
    for g in groups:
        g = dict(sorted((s, v) for s, v in g.items() if v != [1]))
        if not g or g in result.groups:
            continue
        result.groups.append(g)
        parts = []
        for s, lst in g.items():
            q = charge_of(lst, s)
            text = f'site {s}: ' + _describe_chunk(lst, info, s)
            if q:
                text += f', charge {q:+d}' + (' (charge-changing pair)' if lst[0] == 1 else '')
            spread = [info[(s, m)].size for m in lst]
            if max(spread) - min(spread) >= SIZE_SPREAD_FLAG:
                text += f' [size spread {max(spread) - min(spread)} heavy atoms]'
            parts.append(text)
        result.labels.append('; '.join(parts))
    missing = [name for name, c in compounds.items()
               if not any(_covers(g, c) for g in result.groups + result.bridges)]
    if missing:
        raise ValueError(f'compounds {missing} are in no group; report this as a bug')
    return result


def report(grouping: Grouping) -> str:
    """Text report: each group with its substituents' ligands and classes, then each
    substituent and the compounds of the series."""
    info = grouping.info

    def subs_text(site, subs):
        return ', '.join(f'{m} ({info[(site, m)].ligand})' for m in subs)

    lines = ['# Groups (mllf prep): each site lists its reference first.', '']
    for n, (group, label) in enumerate(zip(grouping.groups, grouping.labels), start=1):
        lines.append(f'group {n:02d}  {label}')
        lines += [f'    site {s}: {subs_text(s, subs)}' for s, subs in group.items()]
    if grouping.bridges:
        lines += ['', '# Bridges: pairs that change the net charge (separate perturbations '
                  'with a charge correction)']
        lines += [f'    site {s}: {subs_text(s, subs)}' for b in grouping.bridges
                  for s, subs in b.items()]
    lines += ['', '# Substituents', f"{'site':>4s} {'sub':>4s} {'ligand':>12s} {'charge':>6s} "
              f"{'adds':>5s}  class"]
    lines += [f'{i.site:4d} {i.index:4d} {i.ligand:>12s} {i.charge:+6d} {i.size:5d}  {i.label}'
              for _, i in sorted(info.items())]
    lines += ['', '# Compounds: substituent at each site']
    lines += [f'    {name}: ' + ', '.join(f'site {s} sub {m}' for s, m in sorted(c.items()))
              for name, c in grouping.compounds.items()]
    return '\n'.join(lines) + '\n'
