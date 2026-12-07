"""CHARMM-ready protein structures: titration states and naming.

A crystal structure names residues by chemistry (``HIS``, ``ASP``), while CHARMM names
them by protonation state (``HSD``, ``HSE`` or ``HSP``), so every titratable residue has
to be assigned a state before a protein leg is built. This module does that with
PROPKA (Olsson et al., *J. Chem. Theory Comput.* 2011, 7, 525-537), which predicts each
group's pKa from the structure, and compares it with the pH:

* ``HIS``: ``HSP`` when its pKa is above the pH, otherwise neutral. PROPKA gives the
  pKa, not which ring nitrogen carries the proton, so the tautomer comes from hydrogen
  bonds: ``HSE`` when only NE2 has an acceptor within 3.3 Angstrom, else ``HSD``
  (CHARMM's own default).
* ``ASP`` and ``GLU``: ``ASPP`` and ``GLUP`` when their pKa is above the pH.
* ``LYS`` and ``CYS``: ``LSN`` and ``CYM`` when their pKa is below the pH.

It also makes the other changes CHARMM needs: one segment per chain, ``CD1`` of
isoleucine renamed ``CD``, and ``OXT``, hydrogens, waters, ligands and alternate
locations removed, so hydrogens and missing side-chain atoms are built by the
simulation. PROPKA is an optional dependency (``pip install "mllf[prep]"``); without it,
the histidine tautomers still come from hydrogen bonds and every other residue keeps its
standard state.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


__all__ = ['DEFAULT_PH', 'PROTONATED_ABOVE', 'DEPROTONATED_BELOW', 'propka_pkas',
           'titration_states', 'write_charmm_protein']

log = logging.getLogger(__name__)

# The pH titration states are assigned at; 7.4 is physiological and the pH of most
# binding assays.
DEFAULT_PH = 7.4
# Residues that take their protonated CHARMM form when their pKa is above the pH.
PROTONATED_ABOVE = {'HIS': 'HSP', 'ASP': 'ASPP', 'GLU': 'GLUP'}
# Residues that take their deprotonated CHARMM form when their pKa is below the pH.
DEPROTONATED_BELOW = {'LYS': 'LSN', 'CYS': 'CYM'}
# Longest N...acceptor distance (Angstrom) read as a hydrogen bond when choosing a
# neutral histidine's tautomer: past 3.3 A, N-H...O is no longer a hydrogen bond.
HBOND_A = 3.3
# Residues PROPKA titrates that CHARMM36 has no alternative state for; a prediction
# that disagrees with the standard state is reported rather than acted on.
NO_CHARMM_STATE = ('TYR', 'ARG')
# Atom and residue names dropped from the structure.
DROP_ATOMS = ('OXT',)
WATERS = ('HOH', 'WAT', 'TIP3', 'SOL')
# Ions CHARMM36 parameterizes (toppar_water_ions.str), as PDB residue name to the CHARMM
# residue and atom name. An ion or cofactor not listed here cannot be simulated without
# parameters of its own, so it is reported and left out.
CHARMM_IONS = {
    'ZN': ('ZN2', 'ZN'), 'NA': ('SOD', 'SOD'), 'CL': ('CLA', 'CLA'), 'K': ('POT', 'POT'),
    'CA': ('CAL', 'CAL'), 'MG': ('MG', 'MG'), 'LI': ('LIT', 'LIT'), 'RB': ('RUB', 'RUB'),
    'CS': ('CES', 'CES'), 'BA': ('BAR', 'BAR'), 'CD': ('CD2', 'CD'),
}
# Segments the retained crystal waters and ions are written as. They are deliberately
# not WT* or IONS, which mllf prep uses for the water box and its counter ions.
CRYSTAL_WATER_SEGID = 'XWAT'
CRYSTAL_ION_SEGID = 'XION'
# A crystal water this close (Angstrom) to the ligand is part of the binding site: 3.5 A
# covers a hydrogen bond to the ligand and its first shell.
SITE_WATER_A = 3.5
_SUMMARY = re.compile(r'^\s*([A-Z][A-Z0-9+-]{0,3})\s+(-?\d+)\s+([A-Za-z0-9])\s+'
                      r'(-?\d+\.\d+)\s+(-?\d+\.\d+)')


def _records(pdb_path, altloc: str = 'A'):
    """ATOM and HETATM lines of a PDB file, keeping one alternate location."""
    return [line for line in Path(pdb_path).read_text().splitlines()
            if line.startswith(('ATOM', 'HETATM')) and line[16] in (' ', altloc)]


def _xyz(line: str) -> np.ndarray:
    return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])


def _chain(line: str) -> str:
    """The record's chain: column 22, or the segment ID's last character.

    CHARMM-style PDB files (those ``mllf`` writes) leave the chain column blank and
    carry the chain in the segment ID instead.
    """
    return line[21].strip() or (line[72:76].strip()[-1:] or 'A')


def _element(line: str) -> str:
    """The record's element, from columns 77-78 or the start of the atom name."""
    elem = line[76:78].strip()
    return elem or line[12:16].strip().lstrip('0123456789')[:1]


def propka_pkas(pdb_path, executable: str | None = None) -> dict[tuple, float]:
    """Predicted pKa of every titratable group of a protein.

    PROPKA reads one structure, so strip ligands and alternate locations first (the
    protein written by :func:`write_charmm_protein` is what this is run on).

    Parameters
    ----------
    pdb_path : str or Path
        Protein PDB file with standard residue names.
    executable : str, optional
        The ``propka3`` program (default: the one on ``PATH``).

    Returns
    -------
    dict
        ``(chain, resid, resname)`` to pKa. Termini (``N+``, ``C-``) are included under
        those residue names.

    Raises
    ------
    FileNotFoundError
        If PROPKA is not installed.
    RuntimeError
        If PROPKA fails or writes no summary.
    """
    exe = executable or shutil.which('propka3')
    if not exe:
        raise FileNotFoundError('propka3')
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / 'protein.pdb'
        local.write_text('\n'.join(_records(pdb_path)) + '\nEND\n')
        proc = subprocess.run([exe, local.name], cwd=tmp, capture_output=True, text=True)
        out = Path(tmp) / 'protein.pka'
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f'propka3 failed on {pdb_path}: '
                               f'{(proc.stderr or proc.stdout).strip()[-500:]}')
        text = out.read_text()
    summary = text.split('SUMMARY OF THIS PREDICTION', 1)
    if len(summary) < 2:
        raise RuntimeError(f'propka3 wrote no summary for {pdb_path}')
    pkas = {}
    for line in summary[1].splitlines():
        if line.startswith('-') or 'pKa' in line:
            continue
        m = _SUMMARY.match(line)
        if m:
            resname, resid, chain, pka, _ = m.groups()
            pkas[(chain, int(resid), resname)] = float(pka)
    return pkas


def _his_tautomer(atoms: dict, acceptors) -> str:
    """``HSD`` or ``HSE`` for a neutral histidine, from its ring nitrogens' acceptors."""
    near = {}
    for nitrogen in ('ND1', 'NE2'):
        if nitrogen in atoms:
            near[nitrogen] = min(
                (float(np.linalg.norm(atoms[nitrogen] - x)) for x in acceptors),
                default=np.inf)
    # the proton goes on the nitrogen without an acceptor, so the other can accept one
    return 'HSE' if (near.get('NE2', np.inf) <= HBOND_A
                     and near.get('ND1', np.inf) > HBOND_A) else 'HSD'


def titration_states(records, pkas: dict, ph: float = DEFAULT_PH):
    """CHARMM residue names for the titratable residues of a structure.

    Parameters
    ----------
    records : list of str
        The structure's ATOM lines.
    pkas : dict
        Predicted pKa per residue, from :func:`propka_pkas`; ``{}`` leaves every residue
        in its standard state and assigns histidine tautomers from hydrogen bonds alone.
    ph : float, optional
        The pH the states are assigned at (default 7.4).

    Returns
    -------
    tuple
        ``(states, notes)``: ``states`` maps ``(chain, resid)`` to a CHARMM residue name
        for every residue whose name differs from the structure's, and ``notes`` holds
        one line per assignment for the report.
    """
    residues: dict[tuple, dict] = {}
    for line in records:
        key = (_chain(line), int(line[22:26]))
        residues.setdefault(key, {'resname': line[17:20].strip(), 'atoms': {}})
        residues[key]['atoms'][line[12:16].strip()] = _xyz(line)
    # hydrogen-bond acceptors for the histidine tautomers: backbone and side-chain
    # oxygens and nitrogens of every other residue
    acceptor_xyz = {key: np.array([x for name, x in res['atoms'].items()
                                   if name.startswith(('O', 'N'))])
                    for key, res in residues.items()}
    states, notes = {}, []
    for key, res in sorted(residues.items()):
        resname = res['resname']
        pka = next((p for (c, r, n), p in pkas.items()
                    if (c, r) == key and n == resname), None)
        new = resname
        if resname == 'HIS':
            if pka is not None and pka > ph:
                new = 'HSP'
            else:
                others = [x for k, v in acceptor_xyz.items() if k != key for x in v]
                new = _his_tautomer(res['atoms'], others)
        elif resname in PROTONATED_ABOVE and pka is not None and pka > ph:
            new = PROTONATED_ABOVE[resname]
        elif resname in DEPROTONATED_BELOW and pka is not None and pka < ph:
            new = DEPROTONATED_BELOW[resname]
        elif resname in NO_CHARMM_STATE and pka is not None and pka < ph:
            notes.append(f'{resname} {key[0]}{key[1]}: pKa {pka:.1f} below pH {ph:g}, but '
                         'CHARMM36 has no deprotonated form; kept standard')
        if new != resname:
            states[key] = new
        if resname == 'HIS' or new != resname:
            notes.append(f'{resname} {key[0]}{key[1]} -> {new}'
                         + (f' (pKa {pka:.1f})' if pka is not None else ' (no pKa; geometry)'))
    return states, notes


def write_charmm_protein(pdb_in, pdb_out, ph: float = DEFAULT_PH, use_propka: bool = True,
                         altloc: str = 'A', segid_prefix: str = 'PRO',
                         propka_executable: str | None = None, keep_ions: bool = True,
                         keep_waters: str | None = None, site_xyz=None,
                         site_cutoff_a: float = SITE_WATER_A) -> dict:
    """Write a CHARMM-ready protein from a crystal structure.

    Names each chain's segment ``PRO<chain>`` and renames titratable residues for the pH
    (see the module docstring). Ions CHARMM parameterizes are kept as segment ``XION``,
    and crystal waters as ``XWAT`` when ``keep_waters`` asks for them: those of the
    binding site are the ones a ligand's own hydrogen bonds depend on. Hydrogens are
    dropped, so the simulation builds them.

    Parameters
    ----------
    pdb_in : str or Path
        The structure, with standard residue names.
    pdb_out : str or Path
        File to write.
    ph : float, optional
        The pH the titration states are assigned at (default 7.4).
    use_propka : bool, optional
        Predict pKa values with PROPKA. Without it, residues keep their standard state.
    altloc : str, optional
        The alternate location to keep (default ``'A'``).
    segid_prefix : str, optional
        Segment ID prefix; the chain ID is appended (default ``'PRO'``).
    propka_executable : str, optional
        The ``propka3`` program.
    keep_ions : bool, optional
        Keep the ions of :data:`CHARMM_IONS` as segment ``XION`` (default True).
    keep_waters : {'site', 'all', None}, optional
        Which crystal waters to keep as segment ``XWAT``: those within
        ``site_cutoff_a`` of ``site_xyz``, all of them, or none (default). ``'site'``
        needs ``site_xyz``.
    site_xyz : array_like, optional
        Coordinates of the binding site (the reference ligand's atoms), needed for
        ``keep_waters='site'``.
    site_cutoff_a : float, optional
        How close to ``site_xyz`` a water must be to count as part of the site
        (Angstrom, default 3.5).

    Returns
    -------
    dict
        ``chains`` (segment ID to first and last residue), ``states`` (renamed residues),
        ``notes`` (one line per assignment), ``ph``, ``propka`` (whether PROPKA ran),
        ``dropped`` (counts of removed records by kind) and ``kept`` (the ions and waters
        retained).
    """
    records = _records(pdb_in, altloc)
    dropped = {'hydrogen': 0, 'water': 0, 'hetero': 0, 'terminal_oxygen': 0}
    site = None if site_xyz is None else np.asarray(site_xyz, dtype=float).reshape(-1, 3)
    if keep_waters == 'site' and site is None:
        raise ValueError("keep_waters='site' needs site_xyz, the binding site's coordinates")
    protein, ions, waters, other = [], [], [], {}
    for line in records:
        resname = line[17:20].strip()
        if _element(line) == 'H':
            dropped['hydrogen'] += 1
        elif resname in WATERS:
            if _element(line) != 'O':             # crystal water hydrogens are rebuilt
                dropped['hydrogen'] += 1
            elif keep_waters == 'all' or (
                    keep_waters == 'site'
                    and np.linalg.norm(site - _xyz(line), axis=1).min() <= site_cutoff_a):
                waters.append(line)
            else:
                dropped['water'] += 1
        elif line.startswith('HETATM') and resname in CHARMM_IONS and keep_ions:
            ions.append(line)
        elif line.startswith('HETATM'):
            dropped['hetero'] += 1
            other[resname] = other.get(resname, 0) + 1
        elif line[12:16].strip() in DROP_ATOMS:
            dropped['terminal_oxygen'] += 1
        else:
            protein.append(line)
    if other:
        log.info('left out of the protein leg: '
                 + ', '.join(f'{n} {r} atom(s)' for r, n in sorted(other.items()))
                 + (' (the ligand comes from the series; a cofactor or an ion CHARMM36 has no '
                    'parameters for cannot be simulated without its own)'))
    if not protein:
        raise ValueError(f'{pdb_in}: no protein ATOM records (it may hold only hetero '
                         'groups, or every chain may be a ligand)')

    pkas = {}
    if use_propka:
        # PROPKA reads the cleaned protein, not the original file, so ligands and waters
        # cannot shift the predictions
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / 'protein.pdb'
            local.write_text('\n'.join(protein) + '\nEND\n')
            try:
                pkas = propka_pkas(local, propka_executable)
            except FileNotFoundError:
                log.warning('propka3 is not installed, so titratable residues keep their '
                            'standard state and histidine tautomers come from hydrogen bonds '
                            'alone. Install it with pip install "mllf[prep]"')
            except RuntimeError as err:
                log.warning(f'{err}; titratable residues keep their standard state')
    states, notes = titration_states(protein, pkas, ph)

    out, chains = [], {}
    for line in protein:
        chain, resid = _chain(line), int(line[22:26])
        name = line[12:16].strip()
        resname = states.get((chain, resid), line[17:20].strip())
        if resname == 'ILE' and name == 'CD1':
            name = 'CD'                       # CHARMM's isoleucine delta carbon
        segid = f'{segid_prefix}{chain}'
        atom = name if len(name) == 4 else f' {name:<3s}'
        out.append(f'{line[:12]}{atom} {resname:<4s}{line[21:54]}  1.00  0.00      {segid:<4s}')
        first, last = chains.get(segid, (resid, resid))
        chains[segid] = (min(first, resid), max(last, resid))

    kept = {'ions': {}, 'waters': len(waters)}
    for number, line in enumerate(ions, start=1):
        resname, name = CHARMM_IONS[line[17:20].strip()]
        kept['ions'][resname] = kept['ions'].get(resname, 0) + 1
        out.append(f'ATOM  {len(out) + 1:5d} {name:<4s} {resname:<4s}{number:4d}    '
                   f'{line[30:54]}  1.00  0.00      {CRYSTAL_ION_SEGID:<4s}')
    for number, line in enumerate(waters, start=1):
        out.append(f'ATOM  {len(out) + 1:5d} OH2  TIP3{number:4d}    {line[30:54]}'
                   f'  1.00  0.00      {CRYSTAL_WATER_SEGID:<4s}')
    if kept['ions']:
        chains[CRYSTAL_ION_SEGID] = (1, len(ions))
        log.info('kept ' + ', '.join(f'{n} {r}' for r, n in sorted(kept['ions'].items()))
                 + f' as segment {CRYSTAL_ION_SEGID}')
    if waters:
        chains[CRYSTAL_WATER_SEGID] = (1, len(waters))
        log.info(f'kept {len(waters)} crystal water(s) as segment {CRYSTAL_WATER_SEGID}'
                 + (f' (within {site_cutoff_a:g} A of the site)' if keep_waters == 'site'
                    else ''))
    Path(pdb_out).write_text('\n'.join(out + ['TER', 'END']) + '\n')
    log.info(f"{pdb_out}: {len(out)} atoms, segments "
             + ', '.join(f'{s} ({a}-{b})' for s, (a, b) in chains.items())
             + (f'; {len(states)} residues renamed at pH {ph:g}' if states else ''))
    return {'chains': chains, 'states': {f'{c}{r}': n for (c, r), n in states.items()},
            'notes': notes, 'ph': ph, 'propka': bool(pkas), 'dropped': dropped, 'kept': kept}
