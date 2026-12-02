"""mllf.analysis.structures: structures drawn from a system's prep (mllf analyze structures).

Uses the minimal example's prep (examples/minimal/14benz/prep): 1,4-disubstituted benzenes,
two sites of 6 and 5 substituents on a neutral benzene core.
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('rdkit')
from rdkit import Chem  # noqa: E402

from mllf.analysis import structures as st  # noqa: E402


PREP = Path(__file__).resolve().parents[1] / 'examples' / 'minimal' / '14benz' / 'prep'


@pytest.fixture(scope='module')
def series():
    return st.read_series(PREP)


def test_series_reads_sites_and_reference(series):
    assert series.sites == [1, 2]
    assert [len(series.subs[s]) for s in series.sites] == [6, 5]
    assert series.reference == {1: 1, 2: 1}


def test_ligand_gets_bond_orders_and_its_net_charge(series):
    for site, sub in ((1, 1), (1, 4), (2, 3)):
        mol, ok = series.ligand({**series.reference, site: sub})
        assert ok
        assert sum(a.GetFormalCharge() for a in mol.GetAtoms()) == 0
        # the benzene core comes out aromatic, not as single bonds
        assert any(a.GetIsAromatic() for a in mol.GetAtoms())


def test_chemical_core_has_one_position_per_site(series):
    rows = st._chemical_rows(series, [])
    core = rows[0][0][0]
    labels = sorted(a.GetProp('atomLabel') for a in core.GetAtoms() if a.GetAtomicNum() == 0)
    assert labels == ['R<sub>1</sub>', 'R<sub>2</sub>']
    assert [len(r) for r in rows[1:]] == [6, 5]


def test_groups_attach_in_the_direction_of_their_core_bond(series):
    rows = st._chemical_rows(series, [])
    core = rows[0][0][0]
    want = {a.GetProp('atomLabel'): st._attachment_direction(core, a.GetIdx())
            for a in core.GetAtoms() if a.GetAtomicNum() == 0}
    for row, label in zip(rows[1:], ('R<sub>1</sub>', 'R<sub>2</sub>')):
        for mol, *_ in row:
            dummy = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
            # the group's bond runs from the attachment into the group, along the core's
            np.testing.assert_allclose(-st._attachment_direction(mol, dummy), want[label],
                                       atol=1e-6)


def test_orient_rotates_about_the_attachment():
    mol = st._depict(Chem.MolFromSmiles('*C(F)(F)F'))
    st._orient(mol, np.array([0.0, 1.0]))
    np.testing.assert_allclose(-st._attachment_direction(mol, 0), [0.0, 1.0], atol=1e-6)


@pytest.mark.parametrize('core', ['chemical', 'msld'])
def test_rgroup_figure_writes_svg_and_png(series, tmp_path, core):
    files = st.rgroup_figure(series, tmp_path / 'benz', formats=('svg', 'png'), core=core)
    assert {f.suffix for f in files} == {'.svg', '.png'}
    assert 'R' in (tmp_path / 'benz.svg').read_text()


def test_ligand_figure_shades_the_core(series, tmp_path):
    files = st.ligand_figure(series, tmp_path / 'lig', formats=('svg',))
    assert files == [tmp_path / 'lig.svg']
