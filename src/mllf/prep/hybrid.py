"""Topology, coordinate and parameter files of a hybrid ligand.

Writes the files of msld-py-prep's ``build.NAME`` directory, in its formats (the
pyCHARMM template and ``mllf combos`` read them):

* ``core.rtf`` and ``core.pdb``: the core as residue ``LIG``.
* ``site{N}_sub{M}_pres.rtf`` and ``site{N}_sub{M}_frag.pdb``: each
  substituent as patch ``p{N}_{M}``, bonded to the core.
* ``full_ligand.prm``: the ligands' own (CGenFF penalty) parameters that the
  hybrid uses.
* ``lpsites.inp``: lone-pair definitions, streamed by the template.
* ``translation.txt``: each ligand atom's new name.
* ``crn_report.txt``: each substituent's charge before and after renormalization.

Atoms are renamed by element and a running number (``C001``, ``H002``; ``Cl0A``
for two-letter elements and ``LP0B`` for lone pairs), so names are unique across
the hybrid.
"""
from __future__ import annotations

import logging
from pathlib import Path

from mllf.file_handling.write_pdb import write_pdb
from mllf.prep.crn import MICRO


__all__ = ['write_build']

log = logging.getLogger(__name__)

SEGID = 'LIG'


class _Namer:
    """New atom names: one-letter elements numbered 001-999, two-letter 0A-9Z."""

    def __init__(self):
        self.single = 0
        self.double = 0

    def __call__(self, element: str) -> str:
        # two-letter elements keep the mol2 case (Cl, Br), as msld-py-prep names
        # them; CHARMM reads names case-insensitively
        if len(element) == 1:
            element = element.upper()
            self.single += 1
            if self.single > 999:
                raise ValueError('more than 999 one-letter-element atoms in the hybrid')
            return f'{element}{self.single:03d}'
        if self.double >= 260:
            raise ValueError('more than 260 two-letter-element atoms in the hybrid')
        digit, letter = divmod(self.double, 26)
        self.double += 1
        return f'{element[:2]}{digit}{chr(65 + letter)}'


def _header(kind: str, source: str, version: str) -> list[str]:
    return [f'* {kind} rtf file generated with mllf prep for MSLD',
            f'* ({kind} from {source})', '* ', f'  {version}', '']


def _atom_line(name: str, atom_type: str, charge_micro: int) -> str:
    return f'ATOM {name:<4s} {atom_type:<6s} {charge_micro / MICRO:10.6f} '


def _masses(hybrid) -> list[str]:
    """MASS lines of every ligand used, once per atom type."""
    seen, out = set(), []
    ligands = [hybrid.reference] + [sub.ligand for site in hybrid.sites for sub in site]
    for g in ligands:
        for line in g.masses:
            words = line.split()
            if len(words) > 2 and words[2] not in seen:
                seen.add(words[2])
                out.append(line)
    return out


def _parameters(hybrid, atom_types: dict, bonds: list, impropers: list) -> list[str]:
    """``full_ligand.prm``: the ligands' parameters for the hybrid's bonded terms.

    Bonds, angles and dihedrals are walked over the whole hybrid's bond graph;
    each term found in a ligand's own parameters is written once. Terms in the
    standard CGenFF files are not repeated here.
    """
    ligands = {sub.ligand.name: sub.ligand for site in hybrid.sites for sub in site}
    ligands[hybrid.reference.name] = hybrid.reference
    merged = {'bonds': {}, 'angles': {}, 'dihedrals': {}, 'impropers': {}}
    for g in ligands.values():
        for section, table in merged.items():
            for key, value in getattr(g.parameters, section).items():
                if key in table and table[key] != value:
                    log.warning(f"{g.name}: {section[:-1]} {' '.join(key)} differs from "
                                f'another ligand ({value} vs {table[key]}); the first is kept')
                table.setdefault(key, value)

    nbrs = {a: [] for a in atom_types}
    for a, b in bonds:
        nbrs[a].append(b)
        nbrs[b].append(a)
    out = {'BONDS': [], 'ANGLES': [], 'DIHEDRALS': [], 'IMPROPERS': []}
    done = set()

    def add(section, table, types, suffix=()):
        for key in (types + suffix, types[::-1] + suffix):
            if key in table and key not in done:
                done.add(key)
                out[section].append(f"{' '.join(key[:len(types)])} {table[key]}")
                return

    for a in atom_types:
        for b in nbrs[a]:
            add('BONDS', merged['bonds'], (atom_types[a], atom_types[b]))
            for c in nbrs[b]:
                if c == a:
                    continue
                add('ANGLES', merged['angles'], (atom_types[a], atom_types[b], atom_types[c]))
                for d in nbrs[c]:
                    if d == b:
                        continue
                    t = (atom_types[a], atom_types[b], atom_types[c], atom_types[d])
                    for mult in '123456':
                        add('DIHEDRALS', merged['dihedrals'], t, (mult,))
    for imp in impropers:
        add('IMPROPERS', merged['impropers'], tuple(atom_types[x] for x in imp))
    lines = ['* MSLD ligand prm file generated with mllf prep', '* ', '']
    for section, entries in out.items():
        lines += [section] + entries + ['']
    return lines + ['END']


def write_build(hybrid, out_dir) -> dict:
    """Write the hybrid ligand's files to ``out_dir``.

    Parameters
    ----------
    hybrid : Hybrid
        From :func:`mllf.prep.crn.renormalize`.
    out_dir : str or Path
        Directory to write (created if needed).

    Returns
    -------
    dict
        ``nsubs`` (substituents per site) and ``net_charge`` (e).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref = hybrid.reference
    new = _Namer()
    lp_lines = ['* Load LP Site Definitions (if applicable)', '*', '']

    def lone_pairs(g, names):
        for lp in g.lone_pairs:
            if lp['lp'] in names:
                lp_lines.extend([
                    f"LONEPAIR COLI sele atom @ligseg @resnum {names[lp['lp']]} end -",
                    f"              sele atom @ligseg @resnum {names[lp['host']]} end -",
                    f"              sele atom @ligseg @resnum {names[lp['other']]} end -",
                    f"         DIST {lp['dist']} SCAL 0.00", 'coor shake', ''])

    # Core: residue LIG, the reference's atoms and coordinates.
    core_name = {a: new(ref.element[a]) for a in hybrid.core}
    in_core = set(hybrid.core)
    core_bonds = [(a, b) for a, b in ref.bonds if a in in_core and b in in_core]
    core_imprs = [i for i in ref.impropers if all(x in in_core for x in i)]
    core_q = sum(hybrid.core_charge.values()) / MICRO
    rtf = _header('core', ref.name, ref.rtf_version) + _masses(hybrid) + [
        '', f'RESI  {SEGID}    {core_q:5.3f}', 'GROUP ']
    rtf += [_atom_line(core_name[a], ref.atom_type[a], hybrid.core_charge[a])
            for a in hybrid.core]
    rtf += [f'BOND {core_name[a]:<4s} {core_name[b]:<4s}' for a, b in core_bonds]
    rtf += ['IMPR ' + ' '.join(f'{core_name[x]:<4s}' for x in i) for i in core_imprs]
    rtf += ['PATCH FIRST NONE LAST NONE', '', 'END']
    (out / 'core.rtf').write_text('\n'.join(rtf))
    write_pdb(out / 'core.pdb', [(core_name[a], SEGID, 1, SEGID, ref.xyz[a])
                                 for a in hybrid.core if not ref.is_lone_pair(a)])
    lone_pairs(ref, core_name)

    atom_types = {core_name[a]: ref.atom_type[a] for a in hybrid.core}
    all_bonds = [(core_name[a], core_name[b]) for a, b in core_bonds]
    all_imprs = [tuple(core_name[x] for x in i) for i in core_imprs]
    translation = ['Original Atom Name -> New Atom Name', 'CORE']
    translation += [f'{a} {core_name[a]}' for a in hybrid.core] + ['']

    for s, site in enumerate(hybrid.sites, start=1):
        for m, sub in enumerate(site, start=1):
            g = sub.ligand
            names = {a: new(g.element[a]) for a in sub.atoms}
            mine = set(sub.atoms)
            # this ligand's core atoms, named as the hybrid's core
            core_of = dict(zip(hybrid.core_rows[g.name], (core_name[a] for a in hybrid.core)))
            names_all = {**core_of, **names}
            bonds = [(a, b) for a, b in g.bonds
                     if (a in mine or b in mine) and a in names_all and b in names_all]
            imprs, skipped = [], 0
            for imp in g.impropers:
                if any(x in mine for x in imp):
                    if all(x in names_all for x in imp):
                        imprs.append(imp)
                    else:
                        skipped += 1
            if skipped:
                log.warning(f'site {s} sub {m} ({g.name}): {skipped} improper(s) span two '
                            'sites and were left out')
            total = sum(sub.charge.values()) / MICRO
            rtf = _header('fragment', g.name, ref.rtf_version) + [
                f'PRES p{s}_{m}    {total:5.3f}', 'GROUP ']
            rtf += [_atom_line(names[a], g.atom_type[a], sub.charge[a]) for a in sub.atoms]
            rtf += [f'BOND {names_all[a]:<4s} {names_all[b]:<4s}' for a, b in bonds]
            rtf += ['IMPR ' + ' '.join(f'{names_all[x]:<4s}' for x in i) for i in imprs]
            rtf += ['', 'END']
            (out / f'site{s}_sub{m}_pres.rtf').write_text('\n'.join(rtf))
            write_pdb(out / f'site{s}_sub{m}_frag.pdb',
                      [(names[a], SEGID, 1, SEGID, g.xyz[a])
                       for a in sub.atoms if not g.is_lone_pair(a)])
            lone_pairs(g, names_all)
            atom_types.update({names[a]: g.atom_type[a] for a in sub.atoms})
            all_bonds += [(names_all[a], names_all[b]) for a, b in bonds]
            all_imprs += [tuple(names_all[x] for x in i) for i in imprs]
            translation += [f'SITE {s} site{s}_sub{m} (from {g.name})']
            translation += [f'{a} {names[a]}' for a in sub.atoms] + ['']

    (out / 'full_ligand.prm').write_text(
        '\n'.join(_parameters(hybrid, atom_types, all_bonds, all_imprs)))
    (out / 'lpsites.inp').write_text('\n'.join(lp_lines) + '\n')
    (out / 'translation.txt').write_text('\n'.join(translation) + '\n')
    (out / 'crn_report.txt').write_text('\n'.join(hybrid.report) + '\n')
    return {'nsubs': hybrid.nsubs, 'net_charge': hybrid.net_charge()}
