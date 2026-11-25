"""Common core and per-site substituents of an aligned ligand series.

The partition follows msld-py-prep's maximum common substructure search
(https://github.com/Vilseck-Lab/msld-py-prep; Vilseck et al., J. Chem. Inf.
Model. 2022, 62, 1479-1488). This is a new implementation of the same rules, not
a copy of its code:

1. A heavy atom is a core atom when every ligand has a heavy atom with the same
   CGenFF type and the same multiset of neighbor types, within ``cutoff + 0.3``
   Angstrom of it (the ligands must be aligned). Hydrogens follow their heavy
   atom.
2. In each ligand, the remaining heavy atoms form connected fragments; each
   fragment is one site. Sites are ordered by where they first bond to the core,
   walking the reference ligand's core atoms in mol2 file order.
   A site bonded to the core by one bond has that core atom as its anchor; a
   site bonded by two or more (a ring closing on the core) has none (``DUM``).
3. The reference ligand is the one with the fewest fragment heavy atoms (the
   first such ligand on ties).
4. At each site, two ligands' fragments are the same substituent when their
   heavy atoms agree in type, neighbor types and bond distance from the core.
   The reference ligand's substituent is listed first, then new ones in ligand
   order.

Three details differ from msld-py-prep: ambiguous matches are resolved by
distance directly rather than after a cascade of connectivity checks; core atoms
are listed in the reference's file order (msld-py-prep lists atoms matched in its
later checks last); and the bond distance of a fragment bonded to the core at
several atoms is measured from the nearest of them. The core, sites and
substituents are the same on the series checked (tests/test_prep.py).

The result reads and writes msld-py-prep's ``MCS_for_MSLD.txt`` format, so a
partition can be checked and edited by hand before the charges are set.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


__all__ = ['DEFAULT_CUTOFF_A', 'Partition', 'find_partition', 'ligand_substituents', 'read_mcs',
           'write_mcs']

log = logging.getLogger(__name__)

# msld-py-prep's default cutoff (Angstrom). Matched atoms may be up to
# cutoff + 0.3 A apart, as in its distance check.
DEFAULT_CUTOFF_A = 0.8
_MATCH_SLACK_A = 0.3


@dataclass
class Partition:
    """Core and substituents of a ligand series (the content of ``MCS_for_MSLD.txt``).

    Attributes
    ----------
    names : list of str
        Ligand names, in input order.
    reference : str
        The reference ligand.
    core : dict
        Ligand name to its core atom names; position ``i`` is the same core atom
        in every ligand (each heavy atom followed by its hydrogens).
    anchors : dict
        Ligand name to one entry per site: the core atom the site is bonded to,
        or ``'DUM'`` when the site is bonded to the core at several atoms.
    sites : list of list of tuple
        Per site, the substituents as ``(ligand, atom names)``, each heavy atom
        followed by its hydrogens.
    """

    names: list = field(default_factory=list)
    reference: str = ''
    core: dict = field(default_factory=dict)
    anchors: dict = field(default_factory=dict)
    sites: list = field(default_factory=list)

    @property
    def nsubs(self) -> list[int]:
        """Substituents per site."""
        return [len(s) for s in self.sites]


def _order(lig) -> dict[str, int]:
    """Atom name to its position in the mol2 file (lone pairs last)."""
    return {a: i for i, a in enumerate(lig.file_order)}


def _sorted_neighbors(lig) -> dict[str, list[str]]:
    """Bonded atoms of each atom, in mol2 order, without lone pairs."""
    pos = _order(lig)
    return {a: sorted((b for b in nb if not lig.is_lone_pair(b)), key=pos.get)
            for a, nb in lig.neighbors().items()}


def _signature(lig, nbrs, atom) -> tuple:
    """Atom type and sorted neighbor types: the key two atoms must share to match."""
    return lig.atom_type[atom], tuple(sorted(lig.atom_type[b] for b in nbrs[atom]))


def _match(lig_a, lig_b, max_dist_a: float) -> dict[str, str]:
    """Heavy atoms of ``lig_a`` matched to ``lig_b`` by signature, closest pairs first."""
    nb_a, nb_b = _sorted_neighbors(lig_a), _sorted_neighbors(lig_b)
    heavy_b = lig_b.heavy_atoms()
    sig_b = {b: _signature(lig_b, nb_b, b) for b in heavy_b}
    pairs = []
    for a in lig_a.heavy_atoms():
        sig = _signature(lig_a, nb_a, a)
        for b in heavy_b:
            if sig_b[b] == sig:
                d = float(np.linalg.norm(lig_a.xyz[a] - lig_b.xyz[b]))
                if d <= max_dist_a:
                    pairs.append((d, a, b))
    matched: dict[str, str] = {}
    used = set()
    for _, a, b in sorted(pairs):
        if a not in matched and b not in used:
            matched[a] = b
            used.add(b)
    return matched


def _common_core(ligands, max_dist_a: float) -> dict[str, dict[str, str]]:
    """Core heavy atoms: first ligand's atom name to the matching atom of each ligand."""
    hub = ligands[0]
    maps = {lig.name: _match(hub, lig, max_dist_a) for lig in ligands[1:]}
    core = [a for a in hub.heavy_atoms() if all(a in m for m in maps.values())]
    # A core bond must be a bond in every ligand; drop atoms that break one.
    changed = True
    while changed:
        changed = False
        keep = set(core)
        for a, b in hub.bonds:
            if a in keep and b in keep:
                for lig in ligands[1:]:
                    m = maps[lig.name]
                    pair = {m[a], m[b]}
                    if not any(set(bond) == pair for bond in lig.bonds):
                        keep -= {a, b}
                        changed = True
                        break
        core = [a for a in core if a in keep]
    out = {hub.name: {a: a for a in core}}
    for lig in ligands[1:]:
        out[lig.name] = {a: maps[lig.name][a] for a in core}
    return out


def _fragments(lig, core_heavy: set, nbrs) -> list[list[str]]:
    """Connected non-core heavy atoms, in order of first contact with the core.

    Each fragment is grown depth first from the atom that bonds it to the core,
    visiting neighbors in mol2 file order.
    """
    frags: list[list[str]] = []
    seen: set = set()
    heavy = set(lig.heavy_atoms())
    for c in lig.file_order:
        if c not in core_heavy:
            continue
        for seed in nbrs[c]:
            if seed not in heavy or seed in core_heavy or seed in seen:
                continue
            frag, stack, cur = [seed], [], seed
            while True:
                stack += [b for b in nbrs[cur]
                          if b in heavy and b not in core_heavy and b not in frag]
                if not stack:
                    break
                cur = stack.pop()
                if cur not in frag:
                    frag.append(cur)
            seen.update(frag)
            frags.append(frag)
    return frags


def _with_hydrogens(lig, heavy_atoms, nbrs) -> list[str]:
    """``heavy_atoms``, each followed by its bonded hydrogens in mol2 file order."""
    out = []
    for a in heavy_atoms:
        out.append(a)
        out += [b for b in nbrs[a] if lig.is_hydrogen(b)]
    return out


def _bond_distances(heavy_nbrs, sources) -> dict[str, int]:
    """Bonds from the nearest of ``sources`` to every heavy atom (breadth first)."""
    dist = {s: 0 for s in sources}
    queue = deque(sources)
    while queue:
        a = queue.popleft()
        for b in heavy_nbrs[a]:
            if b not in dist:
                dist[b] = dist[a] + 1
                queue.append(b)
    return dist


def _fragment_key(lig, frag, attach, nbrs) -> tuple:
    """What two fragments at a site must share to be the same substituent."""
    heavy_nbrs = {a: [b for b in nb if lig.element[b] not in ('H', 'LP')]
                  for a, nb in nbrs.items()}
    dist = _bond_distances(heavy_nbrs, attach)
    return tuple(sorted((*_signature(lig, nbrs, a), dist.get(a, -1)) for a in frag))


def find_partition(ligands, cutoff_a: float = DEFAULT_CUTOFF_A) -> Partition:
    """Find the common core and the substituents at each site.

    Parameters
    ----------
    ligands : list of Ligand
        Aligned ligands, from :func:`mllf.prep.ligands.read_ligands`.
    cutoff_a : float, optional
        Matched atoms may be at most ``cutoff_a + 0.3`` Angstrom apart (default
        0.8, as msld-py-prep).

    Returns
    -------
    Partition

    Raises
    ------
    ValueError
        If the ligands share no core (usually because they are not aligned),
        or the ligands do not have the same sites.
    """
    if len(ligands) < 2:
        raise ValueError('at least two ligands are needed')
    core_maps = _common_core(ligands, cutoff_a + _MATCH_SLACK_A)
    hub = ligands[0].name
    if not core_maps[hub]:
        raise ValueError('the ligands share no core atoms. Check that they are aligned '
                         f'(matched atoms must be within {cutoff_a + _MATCH_SLACK_A:.1f} A) and '
                         'typed with the same CGenFF version')

    # Reference: fewest fragment heavy atoms, first on ties.
    def n_fragment(lig):
        return len(lig.heavy_atoms()) - len(core_maps[lig.name])
    ref = min(ligands, key=n_fragment)
    # Core heavy atoms in the reference's mol2 file order, mapped to every ligand.
    to_hub = {v: k for k, v in core_maps[ref.name].items()}
    ref_core = [a for a in ref.file_order if a in to_hub]
    core_map = {lig.name: {a: core_maps[lig.name][to_hub[a]] for a in ref_core}
                for lig in ligands}

    nbrs = {lig.name: _sorted_neighbors(lig) for lig in ligands}
    partition = Partition(names=[lig.name for lig in ligands], reference=ref.name)
    # Core rows: each heavy atom, then its hydrogens paired with the reference's
    # by distance so that position i is the same atom in every ligand.
    for lig in ligands:
        row = []
        for a in ref_core:
            mine = core_map[lig.name][a]
            row.append(mine)
            ref_h = [b for b in nbrs[ref.name][a] if ref.is_hydrogen(b)]
            own_h = [b for b in nbrs[lig.name][mine] if lig.is_hydrogen(b)]
            if len(own_h) != len(ref_h):
                raise ValueError(f'{lig.name}: core atom {mine} has {len(own_h)} hydrogens; '
                                 f'{ref.name} has {len(ref_h)}')
            for h in ref_h:
                best = min(own_h, key=lambda b: np.linalg.norm(lig.xyz[b] - ref.xyz[h]))
                own_h.remove(best)
                row.append(best)
        partition.core[lig.name] = row

    # Fragments of each ligand, assigned to the reference's sites by the core atoms
    # they bond to, then by position when two sites bond to the same core atoms.
    site_frags = {}
    for lig in ligands:
        core_heavy = set(core_map[lig.name].values())
        back = {v: k for k, v in core_map[lig.name].items()}
        frags = _fragments(lig, core_heavy, nbrs[lig.name])
        entries = []
        for frag in frags:
            # one entry per bond to the core: a fragment bonded twice to one core
            # atom (a ring closing on it) has no single anchor
            attach = sorted((back[b] for a in frag for b in nbrs[lig.name][a]
                             if b in core_heavy), key=ref_core.index)
            centroid = np.mean([lig.xyz[a] for a in frag], axis=0)
            entries.append((frag, attach, centroid))
        site_frags[lig.name] = entries
    ref_sites = site_frags[ref.name]
    shared = {}
    for _, attach, _ in ref_sites:
        if len(attach) == 1:
            shared[attach[0]] = shared.get(attach[0], 0) + 1
    if any(n > 1 for n in shared.values()):
        raise ValueError(f'a core atom of {ref.name} bonds to two sites; move it into a '
                         'fragment by editing the MCS file')
    assigned = {}
    for lig in ligands:
        entries = site_frags[lig.name]
        if len(entries) != len(ref_sites):
            raise ValueError(f'{lig.name} has {len(entries)} sites; {ref.name} has '
                             f'{len(ref_sites)}. Check the alignment and atom types.')
        free = list(range(len(entries)))
        order = []
        for _, ref_attach, ref_centroid in ref_sites:
            same = [i for i in free if entries[i][1] == ref_attach]
            if not same:
                raise ValueError(f'{lig.name} has no site bonded to core atoms {ref_attach}')
            i = min(same, key=lambda j: np.linalg.norm(entries[j][2] - ref_centroid))
            free.remove(i)
            order.append(entries[i])
        assigned[lig.name] = order

    for lig in ligands:
        partition.anchors[lig.name] = [
            core_map[lig.name][attach[0]] if len(attach) == 1 else 'DUM'
            for _, attach, _ in assigned[lig.name]]

    # Unique substituents per site: the reference first, then new ones in order.
    for s in range(len(ref_sites)):
        keys, subs = [], []
        for lig in [ref] + [lg for lg in ligands if lg is not ref]:
            frag, attach, _ = assigned[lig.name][s]
            own_attach = sorted({core_map[lig.name][a] for a in attach})
            key = _fragment_key(lig, frag, own_attach, nbrs[lig.name])
            if key not in keys:
                keys.append(key)
                subs.append((lig.name, _with_hydrogens(lig, frag, nbrs[lig.name])))
        partition.sites.append(subs)
    # Substituents in ligand order after the reference, as msld-py-prep lists them.
    rank = {n: i for i, n in enumerate(partition.names)}
    partition.sites = [[s[0]] + sorted(s[1:], key=lambda t: rank[t[0]])
                       for s in partition.sites]
    log.info(f"common core: {len(ref_core)} heavy atoms; reference ligand {ref.name}; "
             f"substituents per site {partition.nsubs}")
    return partition


def ligand_substituents(ligands, partition: Partition) -> dict[str, dict[int, int]]:
    """The substituent each ligand carries at each site.

    Each ligand's non-core heavy atoms (its core taken from ``partition``, so a
    hand-edited MCS file counts) are split into fragments, and each fragment is
    matched to the substituent with the same core attachment and the same
    atom types, neighbor types and bond distances from the core.

    Parameters
    ----------
    ligands : list of Ligand
        The ligands of ``partition``.
    partition : Partition
        From :func:`find_partition` or :func:`read_mcs`.

    Returns
    -------
    dict
        Ligand name to ``{site: substituent}`` (both numbered from 1). A ligand
        with a fragment that matches no substituent is logged and keeps only
        the sites that matched.
    """
    lig = {g.name: g for g in ligands}
    nbrs = {n: _sorted_neighbors(g) for n, g in lig.items()}

    def heavy(g, atoms):
        return [a for a in atoms if g.element.get(a) not in ('H', 'LP')]

    def key_of(g, frag):
        row = partition.core[g.name]
        core_heavy = set(heavy(g, row))
        attach = sorted({row.index(b) for a in frag for b in nbrs[g.name][a] if b in core_heavy})
        own = [row[i] for i in attach]
        return tuple(attach), _fragment_key(g, frag, own, nbrs[g.name])

    known = {}
    for s, subs in enumerate(partition.sites, start=1):
        for m, (name, atoms) in enumerate(subs, start=1):
            known.setdefault(key_of(lig[name], heavy(lig[name], atoms)), (s, m))
    out = {}
    for name in partition.names:
        g = lig[name]
        frags = _fragments(g, set(heavy(g, partition.core[name])), nbrs[name])
        out[name] = dict(known[k] for k in (key_of(g, f) for f in frags) if k in known)
        if len(out[name]) != len(partition.sites):
            log.warning(f'{name}: only sites {sorted(out[name])} match a substituent; its '
                        'other sites are left out of the coverage check')
    return out


def write_mcs(partition: Partition, path) -> None:
    """Write a partition in msld-py-prep's ``MCS_for_MSLD.txt`` format."""
    lines = ['# Maximum common substructure for multisite lambda dynamics (mllf prep;',
             "# msld-py-prep's MCS_for_MSLD.txt format). Edit the atom lists to move",
             '# atoms between the core and the fragments, then rerun mllf prep.',
             f'# {len(partition.names)} molecules processed', '',
             'NSUBS ' + ' '.join(str(n) for n in partition.nsubs), '',
             f'REFLIG {partition.reference}', '', 'CORE']
    lines += [f"{n} {' '.join(partition.core[n])}" for n in partition.names]
    lines += ['', 'ANCHOR ATOMS']
    lines += [f"{n} {' '.join(partition.anchors[n])}" for n in partition.names]
    for s, subs in enumerate(partition.sites, start=1):
        lines += ['', f'SITE {s} FRAGMENTS']
        lines += [f"{lig} {' '.join(atoms)}" for lig, atoms in subs]
    lines += ['', 'END']
    Path(path).write_text('\n'.join(lines) + '\n')


def read_mcs(path) -> Partition:
    """Read a partition from a ``MCS_for_MSLD.txt`` file (ours or msld-py-prep's).

    Raises
    ------
    ValueError
        If a section is missing or the rows disagree in length.
    """
    partition = Partition()
    section = None
    for raw in Path(path).read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        words = line.split()
        head = words[0].upper()
        if head == 'END':
            break
        if head == 'REFLIG':
            partition.reference = words[1]
        elif head == 'NSUBS':
            continue
        elif head == 'CORE':
            section = 'core'
        elif head == 'ANCHOR':
            section = 'anchors'
        elif head == 'SITE':
            section = 'site'
            partition.sites.append([])
        elif section == 'core':
            partition.names.append(words[0])
            partition.core[words[0]] = words[1:]
        elif section == 'anchors':
            partition.anchors[words[0]] = words[1:]
        elif section == 'site':
            partition.sites[-1].append((words[0], words[1:]))
    if not (partition.reference and partition.core and partition.sites):
        raise ValueError(f'{path}: needs REFLIG, CORE and SITE sections')
    ncore = {len(row) for row in partition.core.values()}
    nanch = {len(row) for row in partition.anchors.values()}
    if len(ncore) != 1 or nanch != {len(partition.sites)}:
        raise ValueError(f'{path}: every CORE row needs the same number of atoms and every '
                         'ANCHOR ATOMS row one entry per site')
    return partition
