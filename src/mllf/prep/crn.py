"""Charge renormalization of a hybrid ligand for multisite lambda dynamics.

Follows the charge renormalization of msld-py-prep (Vilseck et al., J. Chem.
Inf. Model. 2022, 62, 1479-1488), reimplemented here:

1. A core atom bonded to a single site (its *anchor*) moves into every
   substituent at that site, with its hydrogens, so the substituents rather
   than the core absorb the change in its charge.
2. Each remaining core atom takes its charge averaged over all ligands.
3. Every substituent at a site is shifted to the site's mean substituent
   charge.
4. The core absorbs what remains, so every end state carries the ligand's net
   charge.

Shifts are spread over a group's atoms (lone pairs excepted) in steps of
1e-6 e, cycling from the group's first atom. Charges are kept in integer units
of 1e-6 e, so the totals are exact at the six decimals CHARMM reads.

When the ligands differ in net charge, each substituent keeps the integer
nearest its charge and only the remainders are averaged (step 3), as
msld-py-prep does with ``ChkQChange``. The end states then differ in net
charge, and free energies between them need a charge-change correction that
this module does not make.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field


__all__ = ['Hybrid', 'Substituent', 'renormalize']

log = logging.getLogger(__name__)

MICRO = 1_000_000       # charges are stored in units of 1e-6 e


@dataclass
class Substituent:
    """One substituent of the hybrid ligand.

    Attributes
    ----------
    ligand : Ligand
        The ligand it comes from.
    atoms : list of str
        Its atoms, by name in ``ligand``: the fragment, its lone pairs, then the
        anchor atom and the anchor's hydrogens.
    charge : dict
        Atom name to renormalized charge, in units of 1e-6 e.
    """

    ligand: object
    atoms: list = field(default_factory=list)
    charge: dict = field(default_factory=dict)


@dataclass
class Hybrid:
    """The hybrid ligand: the reference ligand's core and every substituent.

    Attributes
    ----------
    reference : Ligand
        The reference ligand, which supplies the core's atoms and coordinates.
    core : list of str
        Core atoms by name in the reference, in order.
    core_charge : dict
        Core atom name to renormalized charge, in units of 1e-6 e.
    core_rows : dict
        Ligand name to its atoms in the core positions (``core`` in that
        ligand's names), used to bond substituents to the core.
    sites : list of list of Substituent
        Substituents per site.
    report : list of str
        Each substituent's charge before and after renormalization, written to
        ``crn_report.txt`` with the build.
    """

    reference: object
    core: list = field(default_factory=list)
    core_charge: dict = field(default_factory=dict)
    core_rows: dict = field(default_factory=dict)
    sites: list = field(default_factory=list)
    report: list = field(default_factory=list)

    @property
    def nsubs(self) -> list[int]:
        """Substituents per site."""
        return [len(s) for s in self.sites]

    def net_charge(self) -> float:
        """Charge of the core plus the first substituent at each site (e)."""
        total = sum(self.core_charge.values())
        total += sum(sum(site[0].charge.values()) for site in self.sites)
        return total / MICRO

    def charge_changing(self) -> bool:
        """Whether substituents at a site differ in charge (charge-changing end states)."""
        return any(len({sum(sub.charge.values()) for sub in site}) > 1 for site in self.sites)


def _micro(q: float) -> int:
    return round(q * MICRO)


def _spread(charges: dict, atoms, shift: int, skip) -> None:
    """Add ``shift`` (1e-6 e units) to ``atoms`` one unit at a time, cycling in order."""
    targets = [a for a in atoms if not skip(a)]
    if not targets or shift == 0:
        return
    base, extra = divmod(abs(shift), len(targets))
    sign = 1 if shift > 0 else -1
    for i, a in enumerate(targets):
        charges[a] += sign * (base + (1 if i < extra else 0))


def renormalize(ligands, partition) -> Hybrid:
    """Build the hybrid ligand of a partition with renormalized charges.

    Parameters
    ----------
    ligands : list of Ligand
        The ligands of ``partition``.
    partition : Partition
        Core and substituents, from :func:`mllf.prep.mcs.find_partition` or
        :func:`mllf.prep.mcs.read_mcs`.

    Returns
    -------
    Hybrid

    Raises
    ------
    ValueError
        If the partition names ligands or atoms that were not given.
    """
    lig = {g.name: g for g in ligands}
    missing = [n for n in partition.names if n not in lig]
    if missing:
        raise ValueError(f'the MCS file names ligands that were not given: {missing}')
    ref = lig[partition.reference]
    charge_change = len({_micro(lig[n].net_charge) for n in partition.names}) > 1
    if charge_change:
        detail = ', '.join(f'{n} {lig[n].net_charge:+g}' for n in partition.names
                           if _micro(lig[n].net_charge) != _micro(ref.net_charge))
        log.warning(f'the ligands differ in net charge from {ref.name} ({ref.net_charge:+g}): '
                    f'{detail}. Substituents keep their integer charge, so the end states '
                    'differ in charge and their free energies need a charge-change correction.')
    for n in partition.names:
        unknown = [a for a in partition.core[n] if a not in lig[n].charge]
        if unknown:
            raise ValueError(f'{n}: core atoms {unknown} are not in its topology')

    # Core positions, with lone pairs whose host is a core atom appended, then
    # the lone pairs of substituent atoms added to those substituents.
    rows = {n: list(partition.core[n]) for n in partition.names}
    for n in partition.names:
        hosts = {lp['host']: lp['lp'] for lp in lig[n].lone_pairs}
        rows[n] += [hosts[a] for a in partition.core[n] if a in hosts]
    width = {len(r) for r in rows.values()}
    if len(width) != 1:
        raise ValueError('the ligands have different lone pairs on their core atoms')
    sites = []
    for subs in partition.sites:
        site = []
        for name, atoms in subs:
            g = lig[name]
            hosts = {lp['host']: lp['lp'] for lp in g.lone_pairs}
            site.append(Substituent(g, list(atoms) + [hosts[a] for a in atoms if a in hosts]))
        sites.append(site)

    # Anchors move from the core into each substituent of their site, with the
    # reference's hydrogens on them (the same positions in every ligand).
    ref_row = rows[ref.name]
    ref_nbrs = ref.neighbors()
    moved = set()
    for s, anchor in enumerate(partition.anchors[ref.name]):
        if anchor == 'DUM':
            continue
        cols = [ref_row.index(anchor)]
        cols += [ref_row.index(h) for h in ref_nbrs[anchor]
                 if ref.is_hydrogen(h) and h in ref_row]
        moved.update(cols)
        for sub in sites[s]:
            sub.atoms += [rows[sub.ligand.name][c] for c in cols]
    keep = [c for c in range(len(ref_row)) if c not in moved]

    # (2) Core charges averaged over the ligands.
    core = [ref_row[c] for c in keep]
    core_charge = {}
    for c, atom in zip(keep, core):
        values = [lig[n].charge[rows[n][c]] for n in partition.names]
        core_charge[atom] = _micro(sum(values) / len(values))

    # (3) Substituents shifted to their site's mean charge. With charge changes,
    # the integer part of each substituent's charge stays with it and only the
    # remainders are averaged; the core is set against the site's majority integer.
    site_means = []
    report = ['# Charge renormalization (e): each substituent\'s charge before and after,',
              '# the change, and the change per atom (lone pairs excluded)',
              f"{'site':>4s} {'sub':>4s} {'ligand':>12s} {'before':>10s} {'after':>10s} "
              f"{'change':>10s} {'per atom':>10s}"]
    for s, site in enumerate(sites, start=1):
        for sub in site:
            sub.charge = {a: _micro(sub.ligand.charge[a]) for a in sub.atoms}
        totals = [sum(sub.charge.values()) for sub in site]
        integers = [round(t / MICRO) * MICRO if charge_change else 0 for t in totals]
        mean = round(sum(t - q for t, q in zip(totals, integers)) / len(totals))
        site_means.append(mean + round(sum(integers) / len(integers) / MICRO) * MICRO)
        largest = 0
        for m, (sub, total, integer) in enumerate(zip(site, totals, integers), start=1):
            shift = mean + integer - total
            _spread(sub.charge, sub.atoms, shift, sub.ligand.is_lone_pair)
            n = sum(1 for a in sub.atoms if not sub.ligand.is_lone_pair(a))
            largest = max(largest, abs(shift))
            report.append(f'{s:4d} {m:4d} {sub.ligand.name:>12s} {total / MICRO:+10.6f} '
                          f'{(total + shift) / MICRO:+10.6f} {shift / MICRO:+10.6f} '
                          f'{shift / n / MICRO:+10.6f}')
        log.info(f'site {s}: {len(site)} substituents set to {mean / MICRO:+.6f} e'
                 f"{' plus their integer charge' if charge_change else ''}; largest change "
                 f'{largest / MICRO:.6f} e')

    # (4) The core absorbs the rest, so each end state has the net charge.
    shift = _micro(ref.net_charge) - sum(core_charge.values()) - sum(site_means)
    _spread(core_charge, core, shift, ref.is_lone_pair)
    report.append(f'# core: {len(core)} atoms, changed by {shift / MICRO:+.6f} e after averaging')
    hybrid = Hybrid(reference=ref, core=core, core_charge=core_charge,
                    core_rows={n: [rows[n][c] for c in keep] for n in partition.names},
                    sites=sites, report=report)
    log.info(f'charges renormalized; core changed by {shift / MICRO:+.6f} e, net charge '
             f'{hybrid.net_charge():+.6f} e')
    return hybrid
