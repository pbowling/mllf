"""Lambda trajectories from CHARMM's binary lambda file (``.lmd``).

Dynamics with ``iunldm`` writes a Fortran unformatted file: a header (the
``MSLD`` control record, the time step, a title, the variable biases, the
site of each block, the temperature and the fixed biases), then two records
per saved frame, the lambda of every block (block 1, the environment, first)
and the theta of every substituent block. Reading the file directly is much
faster than parsing the ``traj lamb print`` lines of the output, and it
holds every frame even when the output was cut short.
"""
from pathlib import Path

import numpy as np


AKMA_PS = 0.04888821          # one AKMA time unit in ps


def _record(buf: bytes, pos: int) -> tuple[bytes, int]:
    n = int(np.frombuffer(buf, '<i4', 1, pos)[0])
    end = pos + 4 + n
    if end + 4 > len(buf) or int(np.frombuffer(buf, '<i4', 1, end)[0]) != n:
        raise ValueError(f"bad record at byte {pos}")
    return buf[pos + 4:end], end + 4


def read_lmd(path) -> tuple[np.ndarray, dict]:
    """(lambda frames, header) of one ``.lmd`` file.

    Frames are float32, one row per saved frame and one column per
    substituent block (the environment block dropped). The header holds
    'nblocks' (substituent blocks), 'nsites', 'nsavl', 'dt_ps' (time between
    frames), 'temperature', 'fixed_bias' (b of each substituent block),
    'block_site' (the site, from 1, of each substituent block) and
    'frames_in_header'. A file cut short (a job that stopped) gives the
    frames written before the cut."""
    buf = Path(path).read_bytes()
    rec, pos = _record(buf, 0)
    if rec[:4] not in (b'MSLD', b'LAMB'):
        raise ValueError(f"{path}: not a lambda file (header {rec[:4]!r})")
    icntrl = np.frombuffer(rec, '<i4', 20, 4)
    nfile, nsavl, nblocks, nsites = (int(icntrl[0]), int(icntrl[2]), int(icntrl[6]),
                                     int(icntrl[10]))
    rec, pos = _record(buf, pos)
    delta = float(np.frombuffer(rec, '<f4', 1)[0])
    _, pos = _record(buf, pos)                          # title
    _, pos = _record(buf, pos)                          # number of variable biases
    _, pos = _record(buf, pos)                          # the variable biases
    rec, pos = _record(buf, pos)                        # site of each block
    # CHARMM numbers the environment block's site 1, so substituent sites are 2, 3, ...
    block_site = np.frombuffer(rec, '<i4', nblocks).astype(int) - 1
    rec, pos = _record(buf, pos)
    temperature = float(np.frombuffer(rec, '<f4', 1)[0])
    rec, pos = _record(buf, pos)
    fixed = np.frombuffer(rec, '<f4').astype(float)
    header = {'nblocks': nblocks - 1, 'nsites': nsites - 1, 'nsavl': nsavl,
              'dt_ps': delta * AKMA_PS * nsavl, 'temperature': temperature,
              'fixed_bias': fixed[1:], 'block_site': block_site[1:],
              'frames_in_header': nfile}
    if pos >= len(buf):
        return np.zeros((0, nblocks - 1), np.float32), header
    lam_len = int(np.frombuffer(buf, '<i4', 1, pos)[0])
    theta_len = int(np.frombuffer(buf, '<i4', 1, pos + lam_len + 8)[0])
    if lam_len != 4 * nblocks:
        raise ValueError(f"{path}: frame of {lam_len // 4} lambdas for {nblocks} blocks")
    size = lam_len + theta_len + 16
    n = (len(buf) - pos) // size
    words = np.frombuffer(buf, '<f4', n * size // 4, pos).reshape(n, size // 4)
    return np.ascontiguousarray(words[:, 2:1 + nblocks]), header


# Endpoint cutoffs of CHARMM's ``traj lamb print ctlo 0.95 cthi 0.99`` tables.
LAMBDA_CUTOFFS = (0.95, 0.99)
BOLTZMANN_KCAL = 0.0019872041   # kcal/(mol K)


def _site_states(lam: np.ndarray, cutoff: float) -> np.ndarray:
    """Per frame, the column of a site's substituent at or above ``cutoff``
    (-1 when none is). Cutoffs above 0.5 allow at most one per frame."""
    above = lam >= cutoff
    return np.where(above.any(axis=1), above.argmax(axis=1), -1)


def _state_visits(states: np.ndarray) -> int:
    """Visits to physical states: every change of state, counting the first
    state reached (CHARMM's SINGLE TRANSITIONS)."""
    s = states[states >= 0]
    return int(np.count_nonzero(np.diff(s))) + 1 if s.size else 0


def lambda_statistics(frames: np.ndarray, header: dict,
                      cutoffs: tuple[float, ...] = LAMBDA_CUTOFFS) -> dict:
    """CHARMM's ``traj lamb print`` summary tables, from a lambda trajectory.

    Reproduces what an MSLD output holds when its input ends with
    ``traj lamb print ctlo 0.95 cthi 0.99``, so a run whose input did not
    print them can still be read (e.g. ALF inputs without that line).

    Parameters
    ----------
    frames : np.ndarray
        Lambda of every substituent block per frame, as ``read_lmd`` returns.
    header : dict
        ``read_lmd``'s header ('block_site', 'fixed_bias', 'temperature',
        'dt_ps').
    cutoffs : tuple of float
        Lambda cutoffs of the table columns, lowest first.

    Returns
    -------
    dict
        Keys as the output parsers name them, blocks numbered as CHARMM
        does (2 for the first substituent block):

        * 'populations': {block: {'counts': {cutoff: frames with lambda >=
          cutoff}, 'site': site}} (SINGLE POPULATION)
        * 'transitions': {site: {cutoff: visits}}, every change of physical
          state plus the first state reached (SINGLE TRANSITIONS)
        * 'rates': {site: {cutoff: visits per ps}} (SINGLE TRANS RATES)
        * 'ddg': {(block_i, block_j): biased -kT ln(P_j / P_i) at the highest
          cutoff, None when either population is zero} (the last SINGLE DDG
          column)
        * 'fraction_physical': share of frames in which every site has a
          substituent at lambda >= the highest cutoff (the last column of
          the first FRACTION PHYSICAL LIGAND line: MULTI-SITE for a ligand
          with more than one site)
        * 'first_block': 2; 'frames': number of frames
    """
    lam = np.asarray(frames, float)
    sites = np.asarray(header['block_site'])
    bias = np.asarray(header['fixed_bias'], float)
    kT = BOLTZMANN_KCAL * float(header['temperature'])
    total_ps = len(lam) * float(header['dt_ps'])
    counts = {c: (lam >= c).sum(axis=0) for c in cutoffs}
    populations = {k + 2: {'counts': {c: int(counts[c][k]) for c in cutoffs},
                           'site': int(sites[k])} for k in range(lam.shape[1])}
    transitions, rates, ddg = {}, {}, {}
    top = cutoffs[-1]
    physical = np.ones(len(lam), bool)
    for site in sorted(set(sites.tolist())):
        cols = np.flatnonzero(sites == site)
        physical &= (lam[:, cols] >= top).any(axis=1)
        visits = {c: _state_visits(_site_states(lam[:, cols], c)) for c in cutoffs}
        transitions[int(site)] = visits
        rates[int(site)] = {c: v / total_ps if total_ps > 0 else 0.0 for c, v in visits.items()}
        for a, i in enumerate(cols):
            for j in cols[a + 1:]:
                p_i, p_j = counts[top][i], counts[top][j]
                ddg[(int(i) + 2, int(j) + 2)] = (
                    None if p_i == 0 or p_j == 0
                    else -kT * np.log(p_j / p_i) + bias[j] - bias[i])
    return {'populations': populations, 'transitions': transitions, 'rates': rates,
            'ddg': {k: (None if v is None else float(v)) for k, v in ddg.items()},
            'fraction_physical': float(physical.mean()) if len(lam) else None,
            'first_block': 2, 'frames': len(lam)}


def find_flat_lmd(run_dir) -> Path | None:
    """The production lambda file of a run (``res/*_flat.lmd``), or None."""
    return next(iter(sorted((Path(run_dir) / 'res').glob('*_flat.lmd'))), None)
