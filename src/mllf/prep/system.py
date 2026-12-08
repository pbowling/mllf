"""Assemble MSLD system directories (legs) from a ligand series.

A leg is the directory a workflow's ``input_dir`` points to: ``prep/`` with the
hybrid ligand, the environment and the box, and ``msld_flat.py`` beside it. The
solvent leg holds the ligand in water; the protein leg holds it in the
protein, in water. Both legs use the same hybrid ligand, so the cycle closes
on identical substituents and charges.

``prep/`` holds, for the pyCHARMM template:

* the ligand files from the build (``core.*``, ``site*_sub*``,
  ``full_ligand.prm``, ``lpsites.inp``), moved to the box center;
* ``segments/``, one PDB file per CHARMM segment (protein chains, waters in
  segments of at most 9999 residues, ions), listed in ``segments.txt``;
* ``cubic.xtl`` (periodic images) and ``alf_info.py``;

and, for the model's environment features, ``protein.pdb`` (all protein
chains) and ``solvent.pdb`` (all waters).
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from importlib import resources
from pathlib import Path

import numpy as np

from mllf.file_handling.read_pdb import calculate_min_distance, parse_pdb_file, parse_pdb_records
from mllf.file_handling.read_rtf import read_residue_charges
from mllf.file_handling.write_pdb import MAX_PDB_RESID, translate_pdb, write_pdb
from mllf.prep import protein as prot
from mllf.prep import solvate as solv


__all__ = ['LIGAND_FILES', 'write_leg']

log = logging.getLogger(__name__)

# Build files copied into every leg.
LIGAND_FILES = ('core.pdb', 'core.rtf', 'full_ligand.prm', 'lpsites.inp')
# The ions and their charges live in mllf.prep.solvate (ION_CHARGES).
# Water and ion residues of toppar_water_ions.str, which are generated as rigid residues
# rather than as chains (see _segment_kind).
WATER_RESNAMES = ('TIP3', 'TP3M')
ION_RESNAMES = ('LIT', 'SOD', 'MG', 'POT', 'CAL', 'RUB', 'CES', 'BAR', 'ZN2', 'CD2', 'CLA')
# CHARMM36 protein topology and the water/ion stream, read for residue charges.
TOPOLOGY_FILES = ('top_all36_prot.rtf', 'toppar_water_ions.str')
# Farther than this (Angstrom) from every protein heavy atom, a ligand is not in
# a binding site, which almost always means the files are in different frames.
MAX_CONTACT_A = 6.0
# Closer than this (Angstrom), ligand and protein heavy atoms clash.
MIN_CONTACT_A = 2.0
# A pose from the wrong frame sits inside the protein, so most of the ligand clashes;
# a pose in the right frame clashes at a few atoms at most, which the minimisation at the
# start of every simulation relieves. The fraction of the end state's heavy atoms within
# MIN_CONTACT_A tells the two apart.
MAX_CLASHING_FRACTION = 0.25
# Two heavy atoms this close (Angstrom) are superimposed, not merely overlapping.
SUPERIMPOSED_A = 0.5


def _data(name: str) -> str:
    return (resources.files('mllf.prep') / 'data' / name).read_text()


def _template() -> str:
    return (resources.files('mllf.prep') / 'templates' / 'msld_flat.py').read_text()


def _ligand_pdbs(build: Path) -> list[Path]:
    return [build / 'core.pdb'] + sorted(build.glob('site*_sub*_frag.pdb'))


def _segment_kind(records, first_patch: str) -> str:
    """What a segment of the protein file is, for ``msld_flat.py``.

    Waters and ions are generated without angles or dihedrals (CHARMM's water is rigid
    and an ion is one atom) and imaged by residue, so they are told apart from the
    protein chains here. Crystal waters and ions come from
    :func:`mllf.prep.titration.write_charmm_protein`.
    """
    resnames = {r['resname'].upper() for r in records}
    if resnames <= set(WATER_RESNAMES):
        return 'water'
    if resnames and all(len(r) <= 4 and r in ION_RESNAMES for r in resnames):
        return 'ions'
    return 'protein' if first_patch != 'NONE' else 'other'


def _write_segment(path: Path, segid: str, resname: str, molecules, names) -> None:
    """Write molecules (each an (n, 3) array) as residues 1..N of one segment."""
    records = [(name, resname, i, segid, xyz)
               for i, mol in enumerate(molecules, start=1)
               for name, xyz in zip(names, mol)]
    write_pdb(path, records)


def _alf_info(name: str, nsubs, temperature_k: float) -> str:
    return '\n'.join([
        'import os', '', 'import numpy as np', '',
        'alf_info = {}',
        f"alf_info['name'] = {name!r}",
        f"alf_info['nsubs'] = {list(nsubs)}",
        # ALF calls .tolist() on nblocks (alf/SetVars.py), so it stays a numpy integer;
        # it converts nsubs itself, which is left a list so mllf's own readers match it
        "alf_info['nblocks'] = np.sum(alf_info['nsubs'])",
        "alf_info['ncentral'] = 0",
        "alf_info['nreps'] = 1",
        "alf_info['nnodes'] = 1",
        "alf_info['enginepath'] = os.environ.get('CHARMMEXEC', '')",
        f"alf_info['temp'] = {temperature_k}", ''])


def _set_line(text: str, name: str, value) -> str:
    """Replace the template's ``name = ...`` line with ``name = value``."""
    new, n = re.subn(rf'(?m)^{name}\s*=.*$', f'{name} = {value}', text, count=1)
    if n != 1:
        raise ValueError(f'the msld_flat.py template has no "{name} = ..." line')
    return new


def write_leg(build_dir, leg_dir, name: str, nsubs, ligand_charge: float, *,
              protein_pdb=None, toppar=None, termini: str = 'charged',
              protein_charge: float | None = None,
              padding_a: float = solv.DEFAULT_PADDING_A,
              clearance_a: float = solv.DEFAULT_CLEARANCE_A,
              salt_molar: float = solv.DEFAULT_SALT_M, cation: str = solv.DEFAULT_CATION,
              anion: str = solv.DEFAULT_ANION,
              temperature_k: float = 298.15, seed: int = 0) -> dict:
    """Write one leg: ``prep/`` and ``msld_flat.py`` in ``leg_dir``.

    Parameters
    ----------
    build_dir : str or Path
        The hybrid ligand's files (from :func:`mllf.prep.hybrid.write_build`).
    leg_dir : str or Path
        Directory to write; its name sets the phase the model sees (``prot`` in
        the name for the protein leg).
    name : str
        System name (``alf_info['name']``).
    nsubs : list of int
        Substituents per site.
    ligand_charge : float
        Net charge of the hybrid ligand at any end state (e).
    protein_pdb : str or Path, optional
        CHARMM-style PDB of the protein (CHARMM residue names, a segment ID per
        chain), in the same frame as the ligand mol2 files. Omit for the
        solvent leg.
    toppar : str or Path, optional
        CHARMM36 parameter directory, read for residue charges of the protein.
    termini : {'charged', 'capped'}
        Terminal patches of the protein chains.
    protein_charge : float, optional
        Net charge of the protein (e), instead of reading it from ``toppar``.
    padding_a : float
        Solute to box-edge distance (Angstrom).
    clearance_a : float
        Smallest water-oxygen to solute heavy-atom distance (Angstrom).
    salt_molar : float
        Salt added beyond neutralization (mol/L, default 0.15); 0 adds counter ions only.
    cation, anion : str
        The salt's ions, from :data:`mllf.prep.solvate.ION_CHARGES` (default ``'SOD'``
        and ``'CLA'``, physiological saline).
    temperature_k : float
        Simulation temperature (K).
    seed : int
        Seed of the ion placement.

    Returns
    -------
    dict
        Summary of the leg, also written to ``prep/prep_summary.json``.
    """
    build, leg = Path(build_dir), Path(leg_dir)
    prep = leg / 'prep'
    segdir = prep / 'segments'
    segdir.mkdir(parents=True, exist_ok=True)

    lig_pdbs = _ligand_pdbs(build)
    lig_xyz, lig_el, per_file = [], [], {}
    for p in lig_pdbs:
        xyz, el = parse_pdb_file(str(p))
        per_file[p.name] = np.array(xyz, dtype=float)[[e != 'H' for e in el]]
        lig_xyz += xyz
        lig_el += el
    lig_xyz = np.array(lig_xyz, dtype=float)
    lig_heavy = lig_xyz[[e != 'H' for e in lig_el]]
    # One end state: the core and the first substituent at each site. The hybrid holds
    # every substituent of a site at once, which no single compound does, so its overlaid
    # substituents are not what the pose should be judged by.
    end_state = np.vstack([per_file['core.pdb']]
                          + [v for name, v in sorted(per_file.items())
                             if re.match(r'site\d+_sub1_frag\.pdb$', name)])

    segments, contact, crowded = {}, None, {}
    solute = lig_xyz
    heavy = lig_heavy
    total_charge = ligand_charge
    if protein_pdb is not None:
        records = parse_pdb_records(protein_pdb)
        segments = prot.split_segments(records)
        for segid in segments:
            if segid in ('LIG', 'IONS') or segid.startswith('WT'):
                raise ValueError(f'{protein_pdb}: segment ID {segid} is reserved for the '
                                 'ligand, waters and ions; rename it')
            breaks = prot.chain_breaks(segments[segid])
            if breaks:
                gaps = ', '.join(f'{a}-{b} ({d:.1f} A)' for a, b, d in breaks[:5])
                raise ValueError(
                    f'{protein_pdb}: segment {segid} has chain breaks between residues {gaps}. '
                    'CHARMM would bond across them; model the missing residues or split the '
                    'chain into segments with capped termini.')
        p_xyz = np.array([r['xyz'] for r in records])
        p_heavy = np.array([r['xyz'] for r in records if not r['name'].startswith('H')])
        contact = calculate_min_distance(end_state.tolist(), p_heavy.tolist())
        if contact > MAX_CONTACT_A:
            raise ValueError(
                f'the ligand is {contact:.1f} A from the nearest protein heavy atom; the mol2 '
                f'files and {protein_pdb} must share one coordinate frame (the ligands posed '
                'in the binding site)')
        clashing = int(sum(
            np.linalg.norm(p_heavy - x, axis=1).min() < MIN_CONTACT_A for x in end_state))
        fraction = clashing / len(end_state)
        if fraction > MAX_CLASHING_FRACTION or contact < SUPERIMPOSED_A:
            raise ValueError(
                f'{clashing} of {len(end_state)} heavy atoms of the reference end state (the '
                f"core and each site's first substituent) are within {MIN_CONTACT_A:g} A of "
                f'the protein (closest {contact:.2f} A): the ligand overlaps {protein_pdb}. '
                'The mol2 files (or --pose) and the protein must share one coordinate frame, '
                'with the ligands posed in the binding site')
        if clashing:
            log.warning(
                f'{clashing} heavy atom(s) of the reference end state are within '
                f'{MIN_CONTACT_A:g} A of the protein (closest {contact:.2f} A). The '
                'minimisation at the start of each simulation relieves contacts like these, '
                'but check the pose: a crystal pose only places the atoms its ligand shares '
                'with the series, so a substituent the reference ligand lacks is modelled')
        # Substituents the pose puts into the protein: in MSLD only one per site is
        # physical at a time, so these are not an error, but their poses are worth a look
        crowded = {}
        for name, xyz in sorted(per_file.items()):
            if not len(xyz):
                continue
            nearest = np.array([np.linalg.norm(p_heavy - x, axis=1).min() for x in xyz])
            n = int((nearest < MIN_CONTACT_A).sum())
            if n:
                crowded[name.replace('_frag.pdb', '').replace('.pdb', '')] = {
                    'atoms_within': n, 'closest_a': round(float(nearest.min()), 2)}
        if crowded:
            worst = sorted(crowded.items(), key=lambda kv: -kv[1]['atoms_within'])
            named = ', '.join(f"{k} ({v['atoms_within']} atoms, {v['closest_a']} A)"
                              for k, v in worst[:8])
            log.warning(f'{len(crowded)} part(s) of the hybrid ligand reach within '
                        f'{MIN_CONTACT_A:g} A of the protein in the pose, so the series does '
                        f'not all fit the site equally: {named}'
                        + ('; ...' if len(crowded) > 8 else ''))
        if protein_charge is None:
            if toppar is None:
                raise ValueError('give --toppar (or set CHARMM_TOPPAR) to read the protein '
                                 'charge, or give --protein-charge')
            charges = read_residue_charges([Path(toppar) / f for f in TOPOLOGY_FILES])
            protein_charge = prot.net_charge(segments, charges, termini)
        total_charge += protein_charge
        solute = np.vstack([lig_xyz, p_xyz])
        heavy = np.vstack([lig_heavy, p_heavy])

    # Center the solute's bounding box on the origin, where the box is.
    shift = -(solute.min(axis=0) + solute.max(axis=0)) / 2.0
    edge = max(solv.box_edge(solute, padding_a), solv.MIN_BOX_A)
    for p in lig_pdbs:
        translate_pdb(p, prep / p.name, shift)
    for f in LIGAND_FILES[1:]:
        if (build / f).is_file():
            shutil.copy2(build / f, prep / f)
    if not (prep / 'lpsites.inp').is_file():
        # older builds without lone pairs may lack it; the template reads it
        (prep / 'lpsites.inp').write_text('* Load LP Site Definitions (if applicable)\n*\n')
    for f in sorted(build.glob('site*_sub*_pres.rtf')):
        shutil.copy2(f, prep / f.name)

    seg_lines = ['# segid  file  first_patch  last_patch  kind (read by msld_flat.py)']
    if segments:
        # Each segment keeps the user's own lines; only the coordinates move.
        translate_pdb(protein_pdb, prep / 'protein.pdb', shift)
        atom_lines = [line for line in (prep / 'protein.pdb').read_text().splitlines()
                      if line.startswith(('ATOM', 'HETATM'))]
        (prep / 'protein.pdb').write_text('\n'.join(atom_lines + ['TER', 'END']) + '\n')
        for segid, recs in segments.items():
            first, last = prot.segment_patches(recs, termini)
            kind = _segment_kind(recs, first)
            path = segdir / f'{segid.lower()}.pdb'
            path.write_text('\n'.join([line for line in atom_lines
                                       if line[72:76].strip() == segid] + ['TER', 'END']) + '\n')
            seg_lines.append(f'{segid} prep/segments/{path.name} {first} {last} {kind}')

    heavy_centered = heavy + shift
    waters = solv.solvate(heavy_centered, edge, clearance_a)
    n_cat, n_an = solv.ion_counts(total_charge, len(waters), salt_molar, cation, anion)
    rng = np.random.default_rng(seed)
    waters, cat_xyz, an_xyz = solv.place_ions(waters, heavy_centered, n_cat, n_an, edge, rng)

    water_lines = []
    for k, start in enumerate(range(0, len(waters), MAX_PDB_RESID)):
        segid = f'WT{k:02d}'
        path = segdir / f'{segid.lower()}.pdb'
        _write_segment(path, segid, 'TIP3', waters[start:start + MAX_PDB_RESID],
                       ('OH2', 'H1', 'H2'))
        water_lines += [line for line in path.read_text().splitlines()
                        if line.startswith('ATOM')]
        seg_lines.append(f'{segid} prep/segments/{path.name} NONE NONE water')
    (prep / 'solvent.pdb').write_text('\n'.join(water_lines + ['TER', 'END']) + '\n')
    if n_cat + n_an:
        records = [(cation, cation, i, 'IONS', xyz) for i, xyz in enumerate(cat_xyz, 1)]
        records += [(anion, anion, i, 'IONS', xyz)
                    for i, xyz in enumerate(an_xyz, len(cat_xyz) + 1)]
        write_pdb(segdir / 'ions.pdb', records)
        seg_lines.append('IONS prep/segments/ions.pdb NONE NONE ions')
    (prep / 'segments.txt').write_text('\n'.join(seg_lines) + '\n')
    (prep / 'cubic.xtl').write_text(_data('cubic.xtl'))
    (prep / 'alf_info.py').write_text(_alf_info(name, nsubs, temperature_k))

    grid = solv.pme_grid(edge)
    script = _set_line(_set_line(_template(), 'box', f'{edge:.6f}'), 'pmegrid', grid)
    (leg / 'msld_flat.py').write_text(script)

    summary = {
        'name': name, 'phase': 'protein' if segments else 'solvent',
        'box_a': round(edge, 6), 'pmegrid': grid, 'waters': int(len(waters)),
        'cations': {cation: int(n_cat)} if n_cat else {},
        'anions': {anion: int(n_an)} if n_an else {},
        'salt_molar_added': salt_molar,
        'ion_molarity': {name: round(solv.molarity(n, len(waters)), 4)
                         for name, n in ((cation, n_cat), (anion, n_an)) if n},
        'ligand_charge': round(ligand_charge, 6),
        'protein_charge': None if protein_charge is None else round(protein_charge, 6),
        'shift_a': [round(float(v), 3) for v in shift],
        'ligand_protein_contact_a': None if contact is None else round(contact, 2),
        'crowded_substituents': crowded,
        'segments': [line.split()[0] for line in seg_lines[1:]],
        'nsubs': list(nsubs),
    }
    (prep / 'prep_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    reached = ', '.join(f'{name} {n} ({solv.molarity(n, len(waters)):.3f} M)'
                        for name, n in ((cation, n_cat), (anion, n_an)) if n) or 'no ions'
    log.info(f'{leg.name}: box {edge:.2f} A (PME grid {grid}), {len(waters)} waters, '
             f'{reached}')
    return summary
