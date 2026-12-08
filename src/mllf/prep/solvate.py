"""Water box and counter ions for ``mllf prep``.

A cubic box centered at the origin is filled by tiling the pre-equilibrated,
periodic TIP3P box that OpenMM ships (``data/tip3p_openmm.pdb``, MIT License, see
``data/LICENSE-OpenMM.txt``). Waters that overlap the solute, or their own
periodic images across the new box faces, are removed, and counter ions replace
waters far from the solute. This is the same tile-and-carve approach as MMTSB's
``convpdb.pl -solvate`` (used by msld-py-prep's ``Lg_Solvate.sh``), without the
Perl dependency. The minimization at the start of every simulation relaxes the
remaining contacts.
"""
from __future__ import annotations

import math
from importlib import resources
from pathlib import Path

import numpy as np

from mllf.file_handling.read_pdb import parse_pdb_records


__all__ = [
    'DEFAULT_ANION',
    'DEFAULT_CATION',
    'DEFAULT_CLEARANCE_A',
    'DEFAULT_PADDING_A',
    'DEFAULT_SALT_M',
    'ION_CHARGES',
    'MIN_BOX_A',
    'box_edge',
    'ion_counts',
    'load_water_box',
    'molarity',
    'place_ions',
    'pme_grid',
    'solvate',
]

# Box edge (Angstrom) below which the template's nonbonded cutoff (cutim = cutnb =
# 12 A in msld_flat.py) would reach an atom's own periodic image.
MIN_BOX_A = 24.0
# Solute-to-box-edge distance, as msld-py-prep's Lg_Solvate.sh default (Angstrom).
DEFAULT_PADDING_A = 12.0
# Closest water oxygen to a solute heavy atom (Angstrom): the O...O/N distance of
# a hydrogen bond, so no water sits closer than a hydrogen-bonded contact.
DEFAULT_CLEARANCE_A = 2.8
# Closest oxygen pair kept across the new box faces (Angstrom). Below 2 A the two
# waters' hydrogens can overlap; contacts of 2.0-2.5 A are strained but relax in
# the minimization. Removing pairs up to 2.0 A leaves the box 2-4% below the
# tile's density (33-76 A boxes; 2.4 A would remove 3-6%), which constant-pressure
# dynamics recovers.
MIN_WATER_OO_A = 2.0
# Smallest distance (Angstrom) of an ion from the solute and from other ions.
ION_MIN_DISTANCE_A = 5.0
# Molarity of pure water (mol/L at 298 K), to turn a salt concentration into ion
# pairs per water.
WATER_MOLARITY_M = 55.5
# Ions CHARMM36 parameterizes (toppar_water_ions.str), with their charges. A salt is
# named by one cation and one anion from this table.
ION_CHARGES = {'LIT': 1, 'SOD': 1, 'POT': 1, 'RUB': 1, 'CES': 1,
               'MG': 2, 'CAL': 2, 'BAR': 2, 'ZN2': 2, 'CD2': 2,
               'CLA': -1}
# 0.15 M NaCl is physiological saline and the usual choice for a CHARMM simulation.
DEFAULT_SALT_M = 0.15
DEFAULT_CATION = 'SOD'
DEFAULT_ANION = 'CLA'
# Rows per block in the distance calculations (bounds memory to ~10 MB per block).
_BLOCK = 256


def load_water_box() -> tuple[float, np.ndarray]:
    """The OpenMM TIP3P box: its edge (Angstrom) and waters as an (n, 3, 3) array.

    Each water is (O, H1, H2), moved as a whole so its oxygen lies inside the
    cell, which makes the box tile without gaps or overlaps.
    """
    ref = resources.files('mllf.prep') / 'data' / 'tip3p_openmm.pdb'
    with resources.as_file(ref) as path:
        cryst = next(line for line in Path(path).read_text().splitlines()
                     if line.startswith('CRYST1'))
        records = parse_pdb_records(path)
    edge = float(cryst[6:15])
    names = [r['name'] for r in records[:3]]
    if names != ['O', 'H1', 'H2'] or len(records) % 3:
        raise ValueError(f'{ref}: expected O, H1, H2 per water, got {names}')
    waters = np.array([r['xyz'] for r in records], dtype=float).reshape(-1, 3, 3)
    waters -= (np.floor(waters[:, 0] / edge) * edge)[:, None, :]
    return edge, waters


def box_edge(solute_xyz, padding_a: float = DEFAULT_PADDING_A) -> float:
    """Cubic box edge (Angstrom) leaving ``padding_a`` around the solute's widest extent."""
    xyz = np.asarray(solute_xyz, dtype=float).reshape(-1, 3)
    return float((xyz.max(axis=0) - xyz.min(axis=0)).max() + 2.0 * padding_a)


def pme_grid(edge_a: float) -> int:
    """PME grid points per box edge.

    The smallest even number at least ``edge_a`` with no prime factor above 5,
    so the grid spacing is at most 1 Angstrom and the FFT size is efficient.
    """
    n = math.ceil(edge_a)
    n += n % 2
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def _nearest_distance(points, ref) -> np.ndarray:
    """Distance (Angstrom) from each of ``points`` to its nearest atom in ``ref``."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    ref = np.asarray(ref, dtype=float).reshape(-1, 3)
    out = np.full(len(points), np.inf)
    if len(ref) == 0:
        return out
    for i in range(0, len(points), _BLOCK):
        d = points[i:i + _BLOCK, None, :] - ref[None, :, :]
        out[i:i + _BLOCK] = np.sqrt((d * d).sum(axis=2)).min(axis=1)
    return out


def _fill(edge_a: float, box_edge_a: float, box_waters: np.ndarray) -> np.ndarray:
    """Waters of the tiled box whose oxygen lies in the cube [-edge/2, edge/2)."""
    half = edge_a / 2.0
    k = np.arange(math.floor(-half / box_edge_a), math.ceil(half / box_edge_a))
    shifts = np.stack(np.meshgrid(k, k, k, indexing='ij'), axis=-1).reshape(-1, 3) * box_edge_a
    tiled = (box_waters[None, :, :, :] + shifts[:, None, None, :]).reshape(-1, 3, 3)
    inside = np.all((tiled[:, 0] >= -half) & (tiled[:, 0] < half), axis=1)
    return tiled[inside]


def _remove_boundary_overlaps(waters: np.ndarray, edge_a: float, min_oo_a: float) -> np.ndarray:
    """Drop waters that clash with another water's periodic image across a box face.

    Within the box the tiled waters keep their equilibrated contacts; only pairs
    brought together by the new periodic boundary can clash. Of each clashing
    pair, the later water is removed.
    """
    o = waters[:, 0]
    near = np.flatnonzero(np.any(np.abs(o) > edge_a / 2.0 - min_oo_a, axis=1))
    removed = np.zeros(len(waters), dtype=bool)
    p = o[near]
    for a, i in enumerate(near):
        if removed[i]:
            continue
        d = p[a + 1:] - p[a]
        direct = np.sqrt((d * d).sum(axis=1))
        d -= edge_a * np.round(d / edge_a)
        image = np.sqrt((d * d).sum(axis=1))
        clash = near[a + 1:][(image < min_oo_a) & (direct >= min_oo_a)]
        removed[clash] = True
    return waters[~removed]


def solvate(solute_heavy_xyz, edge_a: float, clearance_a: float = DEFAULT_CLEARANCE_A,
            min_oo_a: float = MIN_WATER_OO_A) -> np.ndarray:
    """Waters filling a cubic box around a solute centered at the origin.

    Parameters
    ----------
    solute_heavy_xyz : array_like, shape (n, 3)
        Solute heavy atoms (Angstrom), already centered on the origin.
    edge_a : float
        Box edge (Angstrom), at least :data:`MIN_BOX_A`.
    clearance_a : float, optional
        Smallest water oxygen to solute heavy-atom distance (Angstrom).
    min_oo_a : float, optional
        Smallest oxygen-oxygen distance across the box faces (Angstrom).

    Returns
    -------
    numpy.ndarray, shape (m, 3, 3)
        Waters as (O, H1, H2) coordinates in Angstrom.
    """
    if edge_a < MIN_BOX_A:
        raise ValueError(f'box edge {edge_a:.1f} A is below {MIN_BOX_A:.0f} A, twice the '
                         '12 A nonbonded cutoff; increase --padding')
    box_edge_a, box_waters = load_water_box()
    waters = _remove_boundary_overlaps(_fill(edge_a, box_edge_a, box_waters), edge_a, min_oo_a)
    solute = np.asarray(solute_heavy_xyz, dtype=float).reshape(-1, 3)
    keep = np.ones(len(waters), dtype=bool)
    if len(solute):
        o = waters[:, 0]
        near = np.all((o > solute.min(axis=0) - clearance_a)
                      & (o < solute.max(axis=0) + clearance_a), axis=1)
        idx = np.flatnonzero(near)
        keep[idx[_nearest_distance(o[idx], solute) < clearance_a]] = False
    return waters[keep]


def molarity(n_ions: int, n_waters: int) -> float:
    """Concentration (mol/L) of ``n_ions`` in a box holding ``n_waters``.

    The water itself sets the volume, at :data:`WATER_MOLARITY_M` mol/L.
    """
    return n_ions * WATER_MOLARITY_M / n_waters if n_waters else 0.0


def ion_counts(net_charge: float, n_waters: int, salt_molar: float = DEFAULT_SALT_M,
               cation: str = DEFAULT_CATION, anion: str = DEFAULT_ANION) -> tuple[int, int]:
    """Ions that add ``salt_molar`` of salt and then neutralize the box.

    ``salt_molar`` is the salt added beyond neutralization, so a charged solute ends up
    with slightly more of one ion than the other; :func:`molarity` gives what each
    species actually reaches. The salt's formula unit follows the two charges, so one
    unit of a 2:1 salt such as CaCl2 is one cation and two anions.

    Parameters
    ----------
    net_charge : float
        Net charge of the solute (e); must be within 0.01 e of an integer.
    n_waters : int
        Waters in the box, which set the volume for ``salt_molar``.
    salt_molar : float, optional
        Added salt concentration (mol/L, default 0.15); 0 neutralizes only.
    cation, anion : str, optional
        The salt's ions, from :data:`ION_CHARGES` (default ``'SOD'`` and ``'CLA'``).

    Returns
    -------
    tuple of int
        ``(n_cations, n_anions)``.

    Raises
    ------
    ValueError
        If the net charge is not an integer, an ion is not one CHARMM parameterizes, or
        the two ions do not have opposite signs.
    """
    for name in (cation, anion):
        if name not in ION_CHARGES:
            raise ValueError(f'{name} is not an ion CHARMM36 parameterizes; choose from '
                             f"{', '.join(sorted(ION_CHARGES))}")
    z_cation, z_anion = ION_CHARGES[cation], ION_CHARGES[anion]
    if z_cation <= 0 or z_anion >= 0:
        raise ValueError(f'{cation} ({z_cation:+d}) and {anion} ({z_anion:+d}) are not a '
                         'cation and an anion')
    q = round(net_charge)
    if abs(net_charge - q) > 0.01:
        raise ValueError(f'net charge {net_charge:+.4f} e is not an integer; check the '
                         'ligand and protein charges')
    if salt_molar < 0:
        raise ValueError(f'salt concentration {salt_molar} is negative')
    # one formula unit of the salt is neutral: a cation and z_cation/|z_anion| anions
    units = round(salt_molar * n_waters / WATER_MOLARITY_M)
    n_cation, n_anion = units, units * (z_cation // -z_anion)
    # then neutralize what the solute carries, cations first so a divalent cation cannot
    # overshoot without an anion to correct it
    residual = q
    while residual < 0:
        n_cation += 1
        residual += z_cation
    while residual > 0:
        n_anion += 1
        residual += z_anion
    return n_cation, n_anion


def place_ions(waters: np.ndarray, solute_heavy_xyz, n_cations: int, n_anions: int,
               edge_a: float, rng: np.random.Generator,
               min_distance_a: float = ION_MIN_DISTANCE_A):
    """Replace randomly chosen waters with ions, away from the solute and each other.

    Parameters
    ----------
    waters : numpy.ndarray, shape (m, 3, 3)
        Waters from :func:`solvate`.
    solute_heavy_xyz : array_like, shape (n, 3)
        Solute heavy atoms (Angstrom).
    n_cations, n_anions : int
        Ions to place.
    edge_a : float
        Box edge (Angstrom), for distances between periodic images.
    rng : numpy.random.Generator
        Source of the random choice, for reproducible boxes.
    min_distance_a : float, optional
        Smallest ion distance to the solute and to other ions (Angstrom).

    Returns
    -------
    tuple
        ``(waters, cation_xyz, anion_xyz)``: the remaining waters and the ion
        positions, each ion at the oxygen of the water it replaced.

    Raises
    ------
    ValueError
        If the box has too few waters far enough from the solute.
    """
    n = n_cations + n_anions
    if n == 0:
        return waters, np.zeros((0, 3)), np.zeros((0, 3))
    o = waters[:, 0]
    free = np.flatnonzero(_nearest_distance(o, solute_heavy_xyz) >= min_distance_a)
    chosen: list[int] = []
    for i in rng.permutation(free):
        if chosen:
            d = o[chosen] - o[i]
            d -= edge_a * np.round(d / edge_a)
            if np.sqrt((d * d).sum(axis=1)).min() < min_distance_a:
                continue
        chosen.append(int(i))
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise ValueError(f'room for {len(chosen)} of {n} ions {min_distance_a:.0f} A from the '
                         'solute and each other; increase --padding')
    keep = np.ones(len(waters), dtype=bool)
    keep[chosen] = False
    return waters[keep], o[chosen[:n_cations]], o[chosen[n_cations:]]
