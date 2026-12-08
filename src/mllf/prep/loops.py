"""Missing residues built with MODELLER, for ``mllf prep --model-loops``.

A crystal structure rarely resolves every residue, and CHARMM bonds each residue of a
segment to the next, so an unresolved loop becomes one peptide bond several Angstrom
long. Splitting the chain there avoids the wrong bond but removes the loop from the
simulation; this module builds it instead, with MODELLER (Sali and Blundell, *J. Mol.
Biol.* 1993, 234, 779-815).

Only the missing residues are built: every atom the structure does resolve is copied
back from it afterwards, so the modelled loop is the only new coordinate in the file and
nothing observed is perturbed.

MODELLER needs the identity of the missing residues, which a PDB file carries in its
``SEQRES`` records when it has them. Give the full sequence per chain with
``--sequence`` when it does not (as a FASTA file whose records are numbered from the
chain's first residue, or one record per chain named for it).

MODELLER is an optional dependency and is not open source: it needs its own academic
licence (https://salilab.org/modeller). Without it, ``mllf prep`` reports the unresolved
loops and leaves the structure alone.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np


__all__ = ['AMINO_ONE_LETTER', 'missing_residues', 'model_loops', 'read_fasta',
           'sequence_from_seqres']

log = logging.getLogger(__name__)

AMINO_ONE_LETTER = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    # CHARMM protonation variants read as their parent amino acid
    'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'ASPP': 'D', 'GLUP': 'E', 'LSN': 'K', 'CYM': 'C',
}
ONE_TO_THREE = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN',
                'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS',
                'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP',
                'Y': 'TYR', 'V': 'VAL'}
# Loops longer than this are reported but not built: MODELLER can place them, but a long
# unresolved stretch is usually disordered and its modelled conformation is a guess.
MAX_LOOP = 12
# Closest a modelled loop atom should come to an atom it is not bonded to (Angstrom):
# below this, two heavy atoms overlap rather than touch.
CLASH_A = 2.2


def _chain(line: str) -> str:
    return line[21].strip() or (line[72:76].strip()[-1:] or 'A')


def _observed(records) -> dict[str, dict[int, str]]:
    """Chain to residue number to one-letter code, for the amino acids present."""
    out: dict[str, dict[int, str]] = {}
    for line in records:
        resname = line[17:20].strip()
        if resname in AMINO_ONE_LETTER:
            out.setdefault(_chain(line), {})[int(line[22:26])] = AMINO_ONE_LETTER[resname]
    return out


def missing_residues(pdb_path, sequences: dict | None = None):
    """Residues a structure does not resolve, per chain.

    Parameters
    ----------
    pdb_path : str or Path
        The structure.
    sequences : dict, optional
        Chain to its full sequence as ``{residue number: one-letter code}``, which names
        the residues inside and beyond the resolved range. Without it, only gaps between
        resolved residues are found, and their identities come from ``SEQRES``.

    Returns
    -------
    dict
        Chain to a list of ``(first, last, sequence)`` per unresolved stretch.
    """
    records = [line for line in Path(pdb_path).read_text().splitlines()
               if line.startswith('ATOM')]
    observed = _observed(records)
    seqs = sequences or sequence_from_seqres(pdb_path) or {}
    gaps: dict[str, list] = {}
    for chain, residues in observed.items():
        full = seqs.get(chain, {})
        ids = sorted(residues)
        # inside the resolved range always; beyond it only where a sequence says so
        wanted = sorted(set(full) | set(ids)) if full else ids
        for resid in range(min(wanted), max(wanted) + 1):
            if resid in residues:
                continue
            code = full.get(resid)
            runs = gaps.setdefault(chain, [])
            if runs and runs[-1][1] == resid - 1:
                runs[-1] = (runs[-1][0], resid, runs[-1][2] + (code or 'X'))
            else:
                runs.append((resid, resid, code or 'X'))
    return gaps


def sequence_from_seqres(pdb_path) -> dict[str, dict[int, str]]:
    """The full sequence of each chain from a structure's ``SEQRES`` records.

    ``SEQRES`` lists residues in order without numbers, so the numbering is taken from
    the first resolved residue of the chain, which holds when the deposited sequence
    starts there. Returns ``{}`` when the file has no ``SEQRES``.
    """
    lines = Path(pdb_path).read_text().splitlines()
    seqres: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith('SEQRES'):
            seqres.setdefault(line[11], []).extend(
                AMINO_ONE_LETTER.get(x, 'X') for x in line[19:].split())
    if not seqres:
        return {}
    observed = _observed([line for line in lines if line.startswith('ATOM')])
    out = {}
    for chain, codes in seqres.items():
        start = min(observed.get(chain, {1: ''}))
        out[chain] = {start + i: c for i, c in enumerate(codes)}
    return out


def read_fasta(path) -> dict[str, dict[int, str]]:
    """Full sequences from a FASTA file, as ``{chain: {residue number: code}}``.

    Each record's header names the chain and, optionally, the number of its first
    residue: ``>B`` or ``>B 17`` (also ``>chain B start=17``). The sequence must run
    without gaps from that residue.
    """
    out: dict[str, dict[int, str]] = {}
    chain, start, codes = None, 1, []

    def store():
        if chain is not None and codes:
            out[chain] = {start + i: c for i, c in enumerate(''.join(codes))}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('>'):
            store()
            fields = line[1:].replace('chain', ' ').replace('start=', ' ').split()
            if not fields:
                raise ValueError(f'{path}: a FASTA header names no chain')
            chain, codes = fields[0][:1], []
            start = int(fields[1]) if len(fields) > 1 and fields[1].lstrip('-').isdigit() else 1
        elif line:
            codes.append(line.replace(' ', '').upper())
    store()
    if not out:
        raise ValueError(f'{path}: no FASTA records')
    return out


def _alignment_file(path, pdb_name: str, chains, observed, full, first: str, last: str) -> None:
    """A MODELLER alignment of the structure against the full sequence.

    One row per chain, chains separated by ``/``: the template row holds ``-`` where a
    residue is unresolved, and the target row the full sequence.
    """
    template, target = [], []
    for chain in chains:
        residues, seq = observed[chain], full[chain]
        ids = sorted(seq)
        template.append(''.join(residues.get(i, '-') for i in ids))
        target.append(''.join(seq[i] for i in ids))
    # a PIR header has exactly 10 colon-separated fields; the residue and chain of the
    # first and last residue tell MODELLER to read every chain, not just the first
    structure = ':'.join(['structureX', pdb_name, first, chains[0], last, chains[-1],
                          '', '', '', ''])
    sequence = ':'.join(['sequence', 'target', '', '', '', '', '', '', '', ''])
    Path(path).write_text(
        f'>P1;{pdb_name}\n{structure}\n' + '/'.join(template) + '*\n\n'
        + f'>P1;target\n{sequence}\n' + '/'.join(target) + '*\n')


def model_loops(pdb_in, pdb_out, sequences: dict | None = None, max_loop: int = MAX_LOOP,
                seed: int = 1):
    """Build a structure's missing residues with MODELLER, keeping every observed atom.

    Parameters
    ----------
    pdb_in : str or Path
        The structure, with standard or CHARMM residue names and one chain per protein
        chain.
    pdb_out : str or Path
        File to write: the observed atoms unchanged, with the modelled residues inserted
        in numbering order.
    sequences : dict, optional
        Chain to ``{residue number: one-letter code}``; without it, ``SEQRES`` is used.
    max_loop : int, optional
        Longest stretch built (default 12); longer ones are reported and left out.
    seed : int, optional
        MODELLER's random seed.

    Returns
    -------
    dict
        ``built`` (chain to the stretches modelled), ``skipped`` (those left out, with
        the reason) and ``unknown`` (stretches whose residues no sequence names).

    Raises
    ------
    ImportError
        If MODELLER is not installed.
    RuntimeError
        If MODELLER builds no model.
    """
    gaps = missing_residues(pdb_in, sequences)
    report = {'built': {}, 'skipped': {}, 'unknown': {}}
    build: dict[str, list] = {}
    for chain, runs in gaps.items():
        for first, last, seq in runs:
            n = last - first + 1
            if 'X' in seq:
                report['unknown'].setdefault(chain, []).append((first, last))
            elif n > max_loop:
                report['skipped'].setdefault(chain, []).append((first, last, f'{n} residues'))
            else:
                build.setdefault(chain, []).append((first, last, seq))
    for chain, runs in report['unknown'].items():
        log.warning(f'chain {chain}: residues {runs} are unresolved and no sequence names '
                    'them, so they cannot be built. Give --sequence, or the chain is split '
                    'at the gap')
    for chain, runs in report['skipped'].items():
        log.warning(f'chain {chain}: unresolved stretches {runs} are longer than '
                    f'{max_loop} residues and were not built; such a loop is usually '
                    'disordered, so the chain is split there instead')
    if not build:
        shutil.copy2(pdb_in, pdb_out)
        return report

    try:
        from modeller import Environ, Selection
        from modeller import log as mlog  # noqa: N813
        from modeller.automodel import AutoModel, refine
    except ImportError as err:
        raise ImportError(
            'MODELLER is needed to build missing residues: load its module (module load '
            'modeller) or install it from https://salilab.org/modeller (it needs its own '
            'academic licence). Without it, run without --model-loops and split the chain '
            'at the gap instead') from err

    records = [line for line in Path(pdb_in).read_text().splitlines()
               if line.startswith('ATOM')]
    observed = _observed(records)
    full = dict(sequences or sequence_from_seqres(pdb_in))
    for chain, residues in observed.items():       # chains with no gap keep their own
        full.setdefault(chain, dict(sorted(residues.items())))
    chains = sorted(observed)
    # MODELLER numbers the model it builds from 1 and continues across chains, keeping the
    # chain names, so each (chain, residue) is mapped to that number and back
    number, residue_of = {}, {}
    for position, (chain, resid) in enumerate(
            ((c, r) for c in chains for r in sorted(full[c])), start=1):
        number[(chain, resid)] = position
        residue_of[position] = (chain, resid)
    built_lines: dict[tuple, list[str]] = {}
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # MODELLER reads the template, so give it the protein chains alone: a ligand or
        # ion HETATM record would be counted as a residue the alignment does not hold
        (tmp / 'template.pdb').write_text('\n'.join(records) + '\nEND\n')
        _alignment_file(tmp / 'align.ali', 'template', chains, observed, full,
                        str(min(observed[chains[0]])), str(max(observed[chains[-1]])))
        ranges = [(c, number[(c, f)], number[(c, last)])
                  for c, runs in build.items() for f, last, _ in runs]
        mlog.none()
        os.chdir(tmp)
        try:
            env = Environ(rand_seed=-abs(seed) - 1)
            env.io.atom_files_directory = ['.']

            class _LoopsOnly(AutoModel):
                """Only the missing residues move; every observed atom stays put."""

                def select_atoms(self):
                    return Selection(*[self.residue_range(f'{f}:{c}', f'{last}:{c}')
                                       for c, f, last in ranges])

            model = _LoopsOnly(env, alnfile='align.ali', knowns='template',
                               sequence='target')
            model.starting_model = model.ending_model = 1
            model.md_level = refine.fast
            model.make()
            out = Path('target.B99990001.pdb')
            if not out.is_file():
                raise RuntimeError(f'MODELLER wrote no model for {pdb_in}')
            # MODELLER renumbers each chain from 1, so map its residues back by position
            modelled = [line for line in out.read_text().splitlines()
                        if line.startswith('ATOM')]
        finally:
            os.chdir(cwd)
    wanted = {(c, r) for c, runs in build.items() for f, last, _ in runs
              for r in range(f, last + 1)}
    for line in modelled:
        key = residue_of.get(int(line[22:26]))
        if key is None or key not in wanted:
            continue
        chain, resid = key
        built_lines.setdefault(key, []).append(
            f'{line[:21]}{chain}{resid:4d}{line[26:54]}  1.00  0.00      {line[72:76]}')
    # Write the observed atoms with the modelled residues inserted in numbering order
    out_lines, inserted = [], set()
    for line in records:
        chain, resid = _chain(line), int(line[22:26])
        for (c, r), built in sorted(built_lines.items()):
            if c == chain and (c, r) not in inserted and r < resid:
                out_lines += built
                inserted.add((c, r))
        out_lines.append(line)
    for (c, r), built in sorted(built_lines.items()):
        if (c, r) not in inserted:
            out_lines += built
    Path(pdb_out).write_text('\n'.join(out_lines + ['TER', 'END']) + '\n')
    report['built'] = {c: [(f, last, seq) for f, last, seq in runs] for c, runs in build.items()}
    for chain, runs in report['built'].items():
        for first, last, seq in runs:
            n = sum(1 for (c, r) in built_lines if c == chain and first <= r <= last)
            log.info(f'chain {chain}: built residues {first}-{last} ({seq}), {n} of '
                     f'{last - first + 1} residues placed')
    return report


def loop_geometry(pdb_path, built: dict) -> list[str]:
    """Checks on the modelled loops: their peptide bonds and closest approach.

    Returns one line per loop with the longest peptide bond inside it and across each
    join, and the shortest distance from a loop atom to an atom outside it.
    """
    records = [line for line in Path(pdb_path).read_text().splitlines()
               if line.startswith('ATOM')]
    xyz = {}
    for line in records:
        xyz[(_chain(line), int(line[22:26]), line[12:16].strip())] = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    out = []
    for chain, runs in (built or {}).items():
        for first, last, seq in runs:
            bonds = []
            for a in range(first - 1, last + 1):
                c, n = xyz.get((chain, a, 'C')), xyz.get((chain, a + 1, 'N'))
                if c is not None and n is not None:
                    bonds.append((float(np.linalg.norm(c - n)), f'{a}-{a + 1}'))
            loop = np.array([v for (c, r, _), v in xyz.items()
                             if c == chain and first <= r <= last])
            # the flanking residues are bonded to the loop, so their contacts are bonds
            # and 1-3 distances, not clashes
            other = np.array([v for (c, r, _), v in xyz.items()
                              if not (c == chain and first - 1 <= r <= last + 1)])
            close = float(np.sqrt(((loop[:, None] - other[None]) ** 2).sum(2)).min()) \
                if len(loop) and len(other) else float('nan')
            worst = max(bonds) if bonds else (float('nan'), '-')
            shortest = min(bonds) if bonds else (float('nan'), '-')
            note = ''
            if close < CLASH_A:
                note = f' ** a contact below {CLASH_A:g} A: check the loop'
            out.append(f'chain {chain} {first}-{last} ({seq}): peptide bonds '
                       f'{shortest[0]:.2f}-{worst[0]:.2f} A (ideal 1.33; the minimisation at '
                       f'the start of each simulation relaxes them), closest non-bonded '
                       f'approach {close:.2f} A{note}')
    return out
