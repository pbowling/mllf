"""mllf prep: common core, charge renormalization, solvation, ions and legs.

The 14benz checks compare against msld-py-prep's output for the same ligands:
tests/samples/prep/14benz_MCS_for_MSLD.txt (its common-core search) and
examples/minimal/14benz/prep (its build, used by the minimal example).
"""
import copy
import re
from pathlib import Path

import numpy as np
import pytest

from mllf.file_handling.read_pdb import parse_pdb_records
from mllf.file_handling.read_rtf import read_residue_charges
from mllf.file_handling.write_pdb import translate_pdb, write_pdb
from mllf.prep import protein as prot
from mllf.prep import solvate as solv
from mllf.prep.config import starter_config
from mllf.prep.crn import MICRO, renormalize
from mllf.prep.groups import describe, make_groups
from mllf.prep.hybrid import write_build
from mllf.prep.ligands import ligand_names, read_ligands
from mllf.prep.mcs import find_partition, ligand_substituents, read_mcs, write_mcs
from mllf.prep.system import write_leg


ROOT = Path(__file__).resolve().parents[1]
LIGANDS = ROOT / 'examples' / 'minimal' / 'ligands'
PY_PREP_BUILD = ROOT / 'examples' / 'minimal' / '14benz' / 'prep'
PY_PREP_MCS = ROOT / 'tests' / 'samples' / 'prep' / '14benz_MCS_for_MSLD.txt'


@pytest.fixture(scope='module')
def benz():
    """The 14benz ligands, their partition and hybrid ligand."""
    ligands = read_ligands(LIGANDS, ligand_names(LIGANDS))
    partition = find_partition(ligands)
    return ligands, partition, renormalize(ligands, partition)


def _rtf_atoms(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('ATOM'):
            _, name, atom_type, q = line.split()[:4]
            out[name] = (atom_type, float(q))
    return out


def _rtf_bonds(path):
    return {frozenset(line.split()[1:3]) for line in Path(path).read_text().splitlines()
            if line.startswith('BOND')}


# Common core and substituents

def test_14benz_partition_matches_msld_py_prep(benz):
    _, partition, _ = benz
    expected = read_mcs(PY_PREP_MCS)
    assert partition.reference == expected.reference == '11'
    assert partition.nsubs == expected.nsubs == [6, 5]
    assert partition.core == expected.core
    assert partition.anchors == expected.anchors
    assert partition.sites == expected.sites


def test_mcs_file_round_trips(benz, tmp_path):
    _, partition, _ = benz
    write_mcs(partition, tmp_path / 'mcs.txt')
    again = read_mcs(tmp_path / 'mcs.txt')
    assert (again.reference, again.core, again.anchors, again.sites) == (
        partition.reference, partition.core, partition.anchors, partition.sites)


def test_unaligned_ligands_share_no_core():
    ligands = read_ligands(LIGANDS, ['11', '12'])
    for a in ligands[1].xyz:
        ligands[1].xyz[a] = ligands[1].xyz[a] + 5.0
    with pytest.raises(ValueError, match='aligned'):
        find_partition(ligands)


def test_edited_topology_without_prm_takes_parameters_from_the_stream_file(tmp_path):
    import shutil
    shutil.copy(LIGANDS / '22.mol2', tmp_path)
    text = (LIGANDS / '22.str').read_text()
    text = text.replace('BONDS\n', 'BONDS\nCG2R61 OG311   334.30     1.4110 ! test\n', 1)
    (tmp_path / '22.str').write_text(text)
    rtf = text.split('read rtf card append', 1)[1].split('\nEND', 1)[0]
    (tmp_path / '22.rtf').write_text(rtf.replace('0.108', '0.109'))   # an edited charge
    lig = read_ligands(tmp_path, ['22'])[0]
    assert lig.charge['C5'] == pytest.approx(0.109)                  # topology from NAME.rtf
    assert lig.parameters.bonds[('CG2R61', 'OG311')] == '334.30 1.4110'   # from NAME.str


# Charge renormalization and build files

def test_every_end_state_has_the_ligand_net_charge(benz):
    _, _, hybrid = benz
    core = sum(hybrid.core_charge.values())
    for site in hybrid.sites:
        totals = {sum(sub.charge.values()) for sub in site}
        assert len(totals) == 1            # all substituents of a site carry one charge
    assert core + sum(sum(site[0].charge.values()) for site in hybrid.sites) == 0


def test_14benz_build_matches_msld_py_prep(benz, tmp_path):
    _, _, hybrid = benz
    write_build(hybrid, tmp_path)
    files = ['core.rtf'] + sorted(p.name for p in PY_PREP_BUILD.glob('site*_pres.rtf'))
    for name in files:
        ours, theirs = _rtf_atoms(tmp_path / name), _rtf_atoms(PY_PREP_BUILD / name)
        assert ours.keys() == theirs.keys(), name
        for atom, (atom_type, q) in theirs.items():
            assert ours[atom][0] == atom_type
            # msld-py-prep sums 1e-6 steps in floating point; allow one step
            assert ours[atom][1] == pytest.approx(q, abs=1.5e-6), (name, atom)
        assert _rtf_bonds(tmp_path / name) == _rtf_bonds(PY_PREP_BUILD / name), name
    for pdb in ['core.pdb'] + sorted(p.name for p in PY_PREP_BUILD.glob('site*_frag.pdb')):
        ours = {r['name']: r['xyz'] for r in parse_pdb_records(tmp_path / pdb)}
        theirs = {r['name']: r['xyz'] for r in parse_pdb_records(PY_PREP_BUILD / pdb)}
        assert ours.keys() == theirs.keys(), pdb
        for atom in theirs:
            np.testing.assert_allclose(ours[atom], theirs[atom], atol=1e-3)


def test_pres_lines_keep_the_patch_names_mllf_renumbers(benz, tmp_path):
    _, _, hybrid = benz
    write_build(hybrid, tmp_path)
    first = next(line for line in (tmp_path / 'site2_sub3_pres.rtf').read_text().splitlines()
                 if line.startswith('PRES'))
    assert first.split()[1] == 'p2_3'


def test_charged_substituent_keeps_its_integer_charge(benz):
    _, partition, _ = benz
    ligands = read_ligands(LIGANDS, ligand_names(LIGANDS))
    by_name = {g.name: g for g in ligands}
    # ligand 12 (site 2, substituent 2) made +1: one more unit on its oxygen
    by_name['12'].charge['O103'] += 1.0
    by_name['12'].net_charge = 1.0
    hybrid = renormalize(ligands, partition)
    assert hybrid.charge_changing()
    totals = [sum(sub.charge.values()) for sub in hybrid.sites[1]]
    assert totals[1] - totals[0] == MICRO
    assert len({t - MICRO * round(t / MICRO) for t in totals}) == 1
    assert hybrid.net_charge() == pytest.approx(0.0)       # the reference end state


# Groups

def test_each_ligand_maps_to_its_substituents(benz):
    ligands, partition, _ = benz
    compounds = ligand_substituents(ligands, partition)
    assert compounds['11'] == {1: 1, 2: 1}          # the reference ligand
    assert compounds['12'] == {1: 1, 2: 2}          # site 2 substituent 2
    assert compounds['26'] == {1: 6, 2: 1}
    assert len(compounds) == 11


def test_14benz_classes(benz):
    _, _, hybrid = benz
    info = describe(hybrid)
    by_ligand = {(i.site, i.ligand): i.label for i in info.values()}
    assert by_ligand[(1, '26')] == 'ring'           # phenyl
    assert by_ligand[(2, '13')] == 'small'          # methyl
    assert by_ligand[(1, '24')] == 'carbonyl'       # formyl


def test_groups_cover_every_compound_within_the_site_limit(benz):
    ligands, partition, hybrid = benz
    compounds = ligand_substituents(ligands, partition)
    for cap in (3, 6):
        grouping = make_groups(hybrid, compounds, cap)
        for group in grouping.groups:
            assert all(len(subs) <= cap for subs in group.values())
            assert all(subs[0] == 1 for subs in group.values())     # neutral: reference first
        for name, combo in compounds.items():
            assert any(all(combo[s] in g.get(s, [1]) for s in combo)
                       for g in grouping.groups), name


def test_series_that_fits_runs_as_one_group(benz):
    ligands, partition, hybrid = benz
    grouping = make_groups(hybrid, ligand_substituents(ligands, partition))   # 6 per site
    assert grouping.groups == [{1: [1, 2, 3, 4, 5, 6], 2: [1, 2, 3, 4, 5]}]


def test_crowded_sites_split_into_the_fewest_groups(benz):
    ligands, partition, hybrid = benz
    grouping = make_groups(hybrid, ligand_substituents(ligands, partition), max_per_site=4)
    # site 1 (5 others) needs two lists of 3, site 2 (4 others) two of 2: two groups, not four
    assert len(grouping.groups) == 2
    sizes = describe(hybrid)
    first = [sizes[(1, m)].size for m in grouping.groups[0][1][1:]]
    second = [sizes[(1, m)].size for m in grouping.groups[1][1][1:]]
    assert max(first) <= min(second)                  # cut by size


def test_compound_varying_at_two_sites_runs_both_sites_together(benz):
    ligands, partition, hybrid = benz
    compounds = ligand_substituents(ligands, partition)
    compounds['two_site'] = {1: 3, 2: 4}
    grouping = make_groups(hybrid, compounds)
    assert any(3 in g.get(1, []) and 4 in g.get(2, []) for g in grouping.groups)


def test_fractional_charge_shared_by_a_site_is_not_a_charge_change(benz):
    # Renormalization can leave every substituent of a site, reference included, with
    # the same fractional charge; rounding it alone made neutral substituents +1.
    _, _, hybrid = benz
    hybrid = copy.deepcopy(hybrid)
    for sub in hybrid.sites[1]:
        atom = next(iter(sub.charge))
        sub.charge[atom] += round(0.74 * MICRO)
    info = describe(hybrid)
    assert all(info[(2, m)].charge == 0 for m in range(1, len(hybrid.sites[1]) + 1))


def test_charged_substituent_gets_a_charge_changing_pair(benz):
    _, partition, _ = benz
    ligands = read_ligands(LIGANDS, ligand_names(LIGANDS))
    by_name = {g.name: g for g in ligands}
    by_name['12'].charge['O103'] += 1.0
    by_name['12'].net_charge = 1.0
    hybrid = renormalize(ligands, partition)
    grouping = make_groups(hybrid, ligand_substituents(ligands, partition))
    pair = grouping.groups[grouping.labels.index(
        next(lab for lab in grouping.labels if 'charge-changing' in lab))]
    assert pair == {2: [1, 2]}
    assert not any(2 in g.get(2, []) for g in grouping.groups if g != pair)


def test_starter_config_resolves_in_the_workflow(benz, tmp_path):
    import yaml

    from mllf.file_handling.combo_sets import build_combo_sets
    ligands, partition, hybrid = benz
    grouping = make_groups(hybrid, ligand_substituents(ligands, partition))
    text = starter_config([('benz_solv', 'systems/benz_solv', 'solv'),
                           ('benz_prot', 'systems/benz_prot', 'protein')], grouping)
    cfg = yaml.safe_load(text)
    assert [s['solvent_state'] for s in cfg['systems']] == ['solv', 'protein']
    sets, _ = build_combo_sets({**cfg['systems'][0], 'out_dir': str(tmp_path)})
    assert len(sets['groups']) == len(grouping.groups)
    assert sets['no_pairs'] == []


# Solvation and ions

def test_pme_grid_is_even_5_smooth_and_covers_the_box():
    for edge, grid in [(32.964, 36), (26.6, 30), (39.0, 40), (43.0, 48), (92.0, 96)]:
        assert solv.pme_grid(edge) == grid


def test_box_edge_pads_the_widest_extent():
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 4.0, 2.0]])
    assert solv.box_edge(xyz, 12.0) == pytest.approx(34.0)


def test_tiled_water_has_liquid_density_and_no_clashes_across_faces():
    edge = 40.0
    waters = solv.solvate(np.zeros((0, 3)), edge)
    oxygens = waters[:, 0]
    assert np.all(np.abs(oxygens) <= edge / 2)
    # the OpenMM tile holds 895 waters in 30^3 A^3; the waters removed across the
    # faces cost at most 5% of that in a 40 A box
    assert len(waters) / edge ** 3 == pytest.approx(895 / 30.0 ** 3, rel=0.05)
    d = oxygens[:, None, :] - oxygens[None, :, :]
    d -= edge * np.round(d / edge)
    r = np.sqrt((d * d).sum(axis=2)) + np.eye(len(oxygens)) * 10
    assert r.min() >= solv.MIN_WATER_OO_A


def test_waters_keep_clear_of_the_solute():
    solute = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.5, 0.0]])
    waters = solv.solvate(solute, 30.0, clearance_a=2.8)
    d = waters[:, 0, None, :] - solute[None, :, :]
    assert np.sqrt((d * d).sum(axis=2)).min() >= 2.8


def test_box_smaller_than_twice_the_cutoff_is_refused():
    with pytest.raises(ValueError, match='padding'):
        solv.solvate(np.zeros((1, 3)), 20.0)


@pytest.mark.parametrize('charge, waters, salt, expected', [
    (0.0, 1000, 0.0, (0, 0)),
    (3.0, 1000, 0.0, (0, 3)),          # positive protein: chlorides
    (-2.0, 1000, 0.0, (2, 0)),
    (0.0, 5550, 0.15, (15, 15)),       # 0.15 M with 5550 waters (100 L of 55.5 M water)
    (-1.0, 5550, 0.15, (16, 15)),
])
def test_ion_counts_neutralize_and_add_salt(charge, waters, salt, expected):
    assert solv.ion_counts(charge, waters, salt) == expected


def test_default_salt_is_physiological_saline():
    # 5550 waters is 100 L of 55.5 M water, so 0.15 M is 15 formula units
    assert solv.ion_counts(0.0, 5550) == (15, 15)
    assert solv.DEFAULT_SALT_M == 0.15
    assert (solv.DEFAULT_CATION, solv.DEFAULT_ANION) == ('SOD', 'CLA')


def test_ion_counts_follow_the_chosen_ions_charges():
    # CaCl2: one formula unit is one Ca2+ and two Cl-, and the salt stays neutral
    assert solv.ion_counts(0.0, 5550, 0.15, cation='CAL') == (15, 30)
    # a -1 solute takes one more divalent cation, which overshoots by +1, so one more
    # anion corrects it
    assert solv.ion_counts(-1.0, 5550, 0.0, cation='CAL') == (1, 1)
    assert solv.ion_counts(-2.0, 5550, 0.0, cation='CAL') == (1, 0)
    assert solv.ion_counts(2.0, 5550, 0.0, cation='CAL') == (0, 2)
    for counts in (solv.ion_counts(0.0, 5550, 0.15, 'POT'),
                   solv.ion_counts(0.0, 5550, 0.15, 'LIT')):
        assert counts == (15, 15)


def test_unknown_or_wrongly_signed_ions_are_refused():
    with pytest.raises(ValueError, match='not an ion CHARMM36 parameterizes'):
        solv.ion_counts(0.0, 1000, 0.15, cation='NA')      # the PDB name, not CHARMM's
    with pytest.raises(ValueError, match='not a cation and an anion'):
        solv.ion_counts(0.0, 1000, 0.15, cation='CLA', anion='CLA')
    with pytest.raises(ValueError, match='negative'):
        solv.ion_counts(0.0, 1000, -0.1)


def test_molarity_is_set_by_the_water_count():
    assert solv.molarity(15, 5550) == pytest.approx(0.15)
    assert solv.molarity(0, 0) == 0.0


def test_fractional_net_charge_is_refused():
    with pytest.raises(ValueError, match='not an integer'):
        solv.ion_counts(0.4, 1000)


def test_ions_replace_waters_away_from_the_solute_and_each_other():
    edge = 36.0
    solute = np.zeros((1, 3))
    waters = solv.solvate(solute, edge)
    kept, cat, an = solv.place_ions(waters, solute, 3, 2, edge, np.random.default_rng(7))
    assert len(kept) == len(waters) - 5
    ions = np.vstack([cat, an])
    assert np.linalg.norm(ions, axis=1).min() >= solv.ION_MIN_DISTANCE_A
    d = ions[:, None, :] - ions[None, :, :]
    d -= edge * np.round(d / edge)
    assert (np.sqrt((d * d).sum(axis=2)) + np.eye(5) * 99).min() >= solv.ION_MIN_DISTANCE_A
    again = solv.place_ions(waters, solute, 3, 2, edge, np.random.default_rng(7))
    np.testing.assert_array_equal(again[1], cat)


# Protein segments

def _peptide(path, gap_a=1.33, segid='PROA'):
    """Three residues (LYS, GLY, ASP) along x; ``gap_a`` between the second and third."""
    records, x = [], 0.0
    for i, res in enumerate(['LYS', 'GLY', 'ASP'], start=1):
        if i == 3:
            x += gap_a - 1.33
        for name, dx in [('N', 0.0), ('CA', 1.46), ('C', 2.5)]:
            records.append((name, res, i, segid, np.array([x + dx, 0.0, 0.0])))
        x += 2.5 + 1.33
    write_pdb(path, records)


TOPOLOGY = """\
RESI LYS 1.00
RESI GLY 0.00
RESI ASP -1.00
PRES NTER 1.00 ! standard N-terminus
PRES GLYP 1.00
PRES CTER -1.00
PRES ACE 0.00
PRES CT3 0.00
"""


def test_protein_charge_includes_terminal_patches(tmp_path):
    _peptide(tmp_path / 'p.pdb')
    (tmp_path / 'top.rtf').write_text(TOPOLOGY)
    charges = read_residue_charges([tmp_path / 'top.rtf'])
    segments = prot.split_segments(parse_pdb_records(tmp_path / 'p.pdb'))
    assert prot.segment_patches(segments['PROA'], 'charged') == ('NTER', 'CTER')
    assert prot.net_charge(segments, charges, 'charged') == pytest.approx(0.0)
    assert prot.net_charge(segments, charges, 'capped') == pytest.approx(0.0)
    charges.pop('ASP')
    with pytest.raises(ValueError, match='ASP'):
        prot.net_charge(segments, charges)


def test_chain_break_is_found(tmp_path):
    _peptide(tmp_path / 'p.pdb', gap_a=6.0)
    records = parse_pdb_records(tmp_path / 'p.pdb')
    assert [(a, b) for a, b, _ in prot.chain_breaks(records)] == [('2', '3')]


def test_cysteinate_does_not_break_the_chain(tmp_path):
    # A deprotonated cysteine (CYM, as at zinc sites) is an amino acid; skipping it
    # measured residue 1's C to residue 3's N (5.2 A) and reported a break.
    _peptide(tmp_path / 'p.pdb')
    records = parse_pdb_records(tmp_path / 'p.pdb')
    for r in records:
        if r['resid'] == '2':
            r['resname'] = 'CYM'
    assert prot.chain_breaks(records) == []


def test_translate_pdb_moves_only_the_coordinates(tmp_path):
    src = tmp_path / 'a.pdb'
    src.write_text('REMARK x\nATOM      1  CA  GLY A   7A      1.000   2.000   3.000'
                   '  1.00  0.00      PROA\nEND\n')
    translate_pdb(src, tmp_path / 'b.pdb', [1.0, -2.0, 0.5])
    a, b = src.read_text().splitlines(), (tmp_path / 'b.pdb').read_text().splitlines()
    assert b[1][:30] == a[1][:30] and b[1][54:] == a[1][54:]
    assert b[1][30:54] == '   2.000   0.000   3.500'


# Legs

def _box_lines(script):
    return (re.search(r'(?m)^box = (.*)$', script).group(1),
            re.search(r'(?m)^pmegrid = (.*)$', script).group(1))


def test_solvent_leg_is_centered_solvated_and_complete(tmp_path):
    summary = write_leg(PY_PREP_BUILD, tmp_path / 'benz_solv', 'benz', [6, 5], 0.0,
                        salt_molar=0.0)
    prep = tmp_path / 'benz_solv' / 'prep'
    for f in ['core.rtf', 'core.pdb', 'full_ligand.prm', 'site2_sub5_frag.pdb',
              'site1_sub6_pres.rtf', 'solvent.pdb', 'segments.txt', 'cubic.xtl',
              'alf_info.py', 'segments/wt00.pdb']:
        assert (prep / f).is_file(), f
    assert not (prep / 'segments' / 'ions.pdb').exists()   # neutral ligand, no salt asked
    box, grid = _box_lines((tmp_path / 'benz_solv' / 'msld_flat.py').read_text())
    assert float(box) == pytest.approx(summary['box_a']) and int(grid) == summary['pmegrid']
    # core and fragments move together: same shift as msld-py-prep's coordinates
    shift = np.array(summary['shift_a'])
    moved = {r['name']: r['xyz'] for r in parse_pdb_records(prep / 'site1_sub2_frag.pdb')}
    for r in parse_pdb_records(PY_PREP_BUILD / 'site1_sub2_frag.pdb'):
        np.testing.assert_allclose(moved[r['name']], r['xyz'] + shift, atol=2e-3)
    assert 'alf_info' in (prep / 'alf_info.py').read_text()


def test_salt_is_added_on_top_of_neutralization(tmp_path):
    lig = np.array([r['xyz'] for r in parse_pdb_records(PY_PREP_BUILD / 'core.pdb')])
    records = [(name, 'LYS', i + 1, 'PROA', lig.mean(axis=0) + [4.0, i * 3.83 + dx - 6, 0.0])
               for i in range(3) for name, dx in [('N', 0.0), ('CA', 1.46), ('C', 2.5)]]
    write_pdb(tmp_path / 'p.pdb', records)
    (tmp_path / 'top_all36_prot.rtf').write_text(TOPOLOGY)
    summary = write_leg(PY_PREP_BUILD, tmp_path / 'benz_prot', 'benz', [6, 5], 0.0,
                        protein_pdb=tmp_path / 'p.pdb', toppar=tmp_path)   # default salt
    # the protein is +3, so the chlorides are the salt's share plus three to neutralize
    assert summary['anions']['CLA'] - summary['cations']['SOD'] == 3
    assert summary['ion_molarity']['SOD'] == pytest.approx(0.15, abs=0.02)


def test_leg_adds_the_salt_asked_for(tmp_path):
    summary = write_leg(PY_PREP_BUILD, tmp_path / 'benz_solv', 'benz', [6, 5], 0.0,
                        salt_molar=0.15, cation='POT')
    assert set(summary['cations']) == {'POT'} and set(summary['anions']) == {'CLA'}
    assert summary['ion_molarity']['POT'] == pytest.approx(0.15, abs=0.01)
    assert summary['ion_molarity']['CLA'] == pytest.approx(0.15, abs=0.01)
    ions = parse_pdb_records(tmp_path / 'benz_solv' / 'prep' / 'segments' / 'ions.pdb')
    assert {r['resname'] for r in ions} == {'POT', 'CLA'}
    assert {r['name'] for r in ions} == {'POT', 'CLA'}        # CHARMM's own atom names
    assert {r['segid'] for r in ions} == {'IONS'}
    assert 'IONS prep/segments/ions.pdb NONE NONE ions' in (
        tmp_path / 'benz_solv' / 'prep' / 'segments.txt').read_text()


def test_protein_leg_adds_counter_ions_and_refuses_wrong_frames(tmp_path):
    core = np.array([r['xyz'] for r in parse_pdb_records(PY_PREP_BUILD / 'core.pdb')])
    # a lysine-rich strand 4 A from the ligand: +3 from lysines, +1 N-terminus, -1 C-terminus
    records = []
    for i in range(3):
        for name, dx in [('N', 0.0), ('CA', 1.46), ('C', 2.5)]:
            records.append((name, 'LYS', i + 1, 'PROA',
                            core.mean(axis=0) + [4.0, i * 3.83 + dx - 6, 0.0]))
    write_pdb(tmp_path / 'p.pdb', records)
    (tmp_path / 'top.rtf').write_text(TOPOLOGY)
    (tmp_path / 'top_all36_prot.rtf').write_text(TOPOLOGY)
    summary = write_leg(PY_PREP_BUILD, tmp_path / 'benz_prot', 'benz', [6, 5], 0.0,
                        protein_pdb=tmp_path / 'p.pdb', toppar=tmp_path, salt_molar=0.0)
    assert summary['protein_charge'] == pytest.approx(3.0)
    assert summary['anions'] == {'CLA': 3}       # neutralizing only, no salt asked
    prep = tmp_path / 'benz_prot' / 'prep'
    segs = (prep / 'segments.txt').read_text()
    assert 'PROA prep/segments/proa.pdb NTER CTER protein' in segs
    assert 'IONS prep/segments/ions.pdb NONE NONE ions' in segs
    assert (prep / 'protein.pdb').is_file()
    # the same protein 30 A away: not in the ligand's frame
    far = [(n, r, i, s, xyz + 30.0) for n, r, i, s, xyz in records]
    write_pdb(tmp_path / 'far.pdb', far)
    with pytest.raises(ValueError, match='coordinate frame'):
        write_leg(PY_PREP_BUILD, tmp_path / 'x_prot', 'benz', [6, 5], 0.0,
                  protein_pdb=tmp_path / 'far.pdb', toppar=tmp_path, salt_molar=0.0)


def test_prep_command_writes_build_and_solvent_leg(tmp_path):
    from mllf.cli.main import main
    assert main(['prep', str(LIGANDS), '--name', 'benz', '--out', str(tmp_path)]) == 0
    assert (tmp_path / 'benz_build' / 'MCS_for_MSLD.txt').is_file()
    assert (tmp_path / 'benz_solv' / 'msld_flat.py').is_file()
    assert not (tmp_path / 'benz_prot').exists()
    assert (tmp_path / 'benz_build' / 'groups.txt').is_file()
    assert 'benz_solv' in (tmp_path / 'benz_workflow.yaml').read_text()
    total = 0
    for p in (tmp_path / 'benz_solv' / 'prep').glob('*.rtf'):
        if p.name == 'core.rtf' or '_sub1_' in p.name:
            total += sum(q for _, q in _rtf_atoms(p).values())
    assert total == pytest.approx(0.0, abs=1e-9 + 1 / MICRO)


# Ligands from SMILES

BENZ_SMILES = {   # 14benz: the reference (11), a site-2 phenol (12) and a site-1 biphenyl (26)
    '11': 'c1ccccc1', '12': 'Oc1ccccc1', '26': 'c1ccc(-c2ccccc2)cc1'}


def _table(tmp_path, rows, name='series.csv'):
    path = tmp_path / name
    path.write_text('ID,SMILES\n' + ''.join(f'{n},{s}\n' for n, s in rows))
    return path


def test_smiles_tables_read_names_and_smiles(tmp_path):
    from mllf.prep.smiles import read_smiles_table
    csv_path = _table(tmp_path, [('lig 1', 'CCO'), ('lig2', 'CCN')])
    assert read_smiles_table(csv_path) == [('lig_1', 'CCO'), ('lig2', 'CCN')]
    smi = tmp_path / 'series.smi'
    smi.write_text('# a comment\nCCO ethanol\nCCN ethylamine\n')
    assert read_smiles_table(smi) == [('ethanol', 'CCO'), ('ethylamine', 'CCN')]
    with pytest.raises(ValueError, match='two ligands'):
        read_smiles_table(_table(tmp_path, [('a', 'C'), ('a', 'CC')], 'dup.csv'))


def test_ligands_are_posed_on_the_reference_core():
    from rdkit import Chem

    from mllf.prep.smiles import pose_ligands, read_pose
    ref = read_pose(LIGANDS / '11.mol2')
    results = pose_ligands(list(BENZ_SMILES.items()), ref)
    assert [r.name for r in results] == list(BENZ_SMILES)
    for r in results:
        assert r.core_rmsd_a < 0.01                         # core held on the reference
        names = [a.GetProp('_Name') for a in r.mol.GetAtoms()]
        assert len(set(names)) == len(names) == r.mol.GetNumAtoms()
        assert all(len(n) <= 4 for n in names)
        assert Chem.MolToSmiles(Chem.RemoveHs(r.mol)) == Chem.CanonSmiles(BENZ_SMILES[r.name])


def test_mol2_keeps_names_bonds_and_aromatic_types(tmp_path):
    from rdkit import Chem

    from mllf.prep.smiles import pose_ligands, read_pose, write_mol2
    res = pose_ligands([('12', BENZ_SMILES['12']), ('11', 'c1ccccc1')],
                       read_pose(LIGANDS / '11.mol2'))[0]
    write_mol2(res.mol, tmp_path / '12.mol2', '12')
    back = Chem.MolFromMol2File(str(tmp_path / '12.mol2'), removeHs=False)
    assert back is not None and back.GetNumAtoms() == res.mol.GetNumAtoms()
    assert Chem.MolToSmiles(Chem.RemoveHs(back)) == Chem.CanonSmiles('Oc1ccccc1')
    text = (tmp_path / '12.mol2').read_text()
    assert ' C.ar ' in text and ' O.3 ' in text


def test_without_cgenff_the_mol2_files_wait_for_stream_files(tmp_path, monkeypatch):
    import shutil

    from mllf.prep.smiles import ligands_from_smiles
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    table = _table(tmp_path, list(BENZ_SMILES.items()))
    out = tmp_path / 'ligands'
    assert not ligands_from_smiles(table, out, LIGANDS / '11.mol2')
    assert sorted(p.name for p in out.glob('*.mol2')) == ['11.mol2', '12.mol2', '26.mol2']
    assert (out / 'mol_list.txt').read_text().split() == list(BENZ_SMILES)
    assert 'core RMSD' in (out / 'poses.txt').read_text()


def test_cgenff_versions_are_read_from_stream_and_parameter_files():
    from mllf.prep.smiles import cgenff_version
    assert cgenff_version((LIGANDS / '11.str').read_text()) == '5.0'
    assert cgenff_version('* For use with CGenFF topology and parameter files version 5.0') \
        == '5.0'
    assert cgenff_version('*  CGenFF: Parameters for the Charmm General Force Field v. 4.6  *') \
        == '4.6'


def test_substituents_share_a_position_on_a_symmetric_core():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from mllf.prep.smiles import pose_ligands
    ref = Chem.AddHs(Chem.MolFromSmiles('c1ccccc1'))
    AllChem.EmbedMolecule(ref, randomSeed=1)
    table = [('phenol', 'Oc1ccccc1'), ('toluene', 'Cc1ccccc1'), ('chloro', 'Clc1ccccc1')]
    ipso = []
    for res in pose_ligands(table, ref):
        sub = next(a for a in res.mol.GetAtoms() if a.GetSymbol() in ('O', 'Cl')
                   or (a.GetSymbol() == 'C' and not a.GetIsAromatic()))
        ring = next(n for n in sub.GetNeighbors() if n.GetIsAromatic())
        ipso.append(res.mol.GetConformer().GetAtomPosition(ring.GetIdx()))
    for p in ipso[1:]:
        assert (p - ipso[0]).Length() < 0.1        # the same ring carbon of the reference


def test_protein_overlapping_the_ligand_is_refused(tmp_path):
    lig = np.array([r['xyz'] for r in parse_pdb_records(PY_PREP_BUILD / 'core.pdb')])
    # a strand running through the ligand: protein heavy atoms on its core atoms
    records = [(name, 'GLY', 1, 'PROA', xyz) for name, xyz in zip(['N', 'CA', 'C'], lig[::2])]
    write_pdb(tmp_path / 'p.pdb', records)
    (tmp_path / 'top_all36_prot.rtf').write_text(TOPOLOGY)
    with pytest.raises(ValueError, match='overlaps'):
        write_leg(PY_PREP_BUILD, tmp_path / 'x_prot', 'benz', [6, 5], 0.0,
                  protein_pdb=tmp_path / 'p.pdb', toppar=tmp_path)


def test_stream_files_for_another_cgenff_version_are_reported(tmp_path, capsys):
    import shutil

    from mllf.prep.smiles import ligands_from_smiles
    out = tmp_path / 'ligands'
    out.mkdir()
    for n in ('11', '12'):                       # posed and parameterized already: kept
        shutil.copy(LIGANDS / f'{n}.mol2', out)
        shutil.copy(LIGANDS / f'{n}.str', out)   # written for CGenFF 5.0
    toppar = tmp_path / 'toppar'
    toppar.mkdir()
    (toppar / 'par_all36_cgenff.prm').write_text(
        '*  CGenFF: Parameters for the Charmm General Force Field v. 4.6  *\n')
    assert ligands_from_smiles(_table(tmp_path, [('11', 'c1ccccc1'), ('12', 'Oc1ccccc1')]),
                               out, toppar=toppar)
    shown = capsys.readouterr().out          # mllf's messages go to stdout (conftest)
    assert "CGenFF ['5.0']" in shown and 'is CGenFF 4.6' in shown


# Titration states and CHARMM-ready proteins

def _his_pdb(path, ne2_acceptor=True, nd1_acceptor=False):
    """A histidine with a neighbouring serine whose OG sits near ND1, NE2 or neither."""
    his = {'N': (0.0, 0.0, 0.0), 'CA': (1.46, 0.0, 0.0), 'C': (2.0, 1.4, 0.0),
           'CB': (1.9, -0.8, 1.2), 'CG': (3.3, -1.2, 1.2), 'ND1': (4.0, -2.3, 1.7),
           'CD2': (4.2, -0.4, 0.6), 'CE1': (5.3, -2.1, 1.5), 'NE2': (5.4, -0.9, 0.9)}
    records = [(n, 'HIS', 10, 'PROA', np.array(x)) for n, x in his.items()]
    og = None
    if ne2_acceptor:
        og = np.array(his['NE2']) + np.array([2.8, 0.0, 0.0])
    elif nd1_acceptor:
        og = np.array(his['ND1']) + np.array([-2.8, 0.0, 0.0])
    if og is not None:
        records += [('OG', 'SER', 20, 'PROA', og), ('CB', 'SER', 20, 'PROA', og + 1.4)]
    write_pdb(path, records)
    return path


def test_neutral_histidine_tautomer_follows_its_hydrogen_bonds(tmp_path):
    from mllf.prep.titration import titration_states
    for kwargs, expected in [({'ne2_acceptor': True}, 'HSE'),
                             ({'ne2_acceptor': False, 'nd1_acceptor': True}, 'HSD'),
                             ({'ne2_acceptor': False}, 'HSD')]:
        records = [line for line in
                   _his_pdb(tmp_path / 'h.pdb', **kwargs).read_text().splitlines()
                   if line.startswith('ATOM')]
        states, notes = titration_states(records, {}, ph=7.4)
        assert states[('A', 10)] == expected, kwargs
        assert any('no pKa; geometry' in n for n in notes)


@pytest.mark.parametrize('resname, pka, expected', [
    ('HIS', 9.0, 'HSP'),        # pKa above the pH: protonated
    ('HIS', 6.6, 'HSD'),        # below: neutral, tautomer from geometry
    ('ASP', 8.5, 'ASPP'),
    ('ASP', 3.8, 'ASP'),
    ('GLU', 9.1, 'GLUP'),
    ('LYS', 6.0, 'LSN'),        # pKa below the pH: deprotonated
    ('LYS', 10.5, 'LYS'),
    ('CYS', 5.5, 'CYM'),
])
def test_titration_states_follow_the_predicted_pka(tmp_path, resname, pka, expected):
    from mllf.prep.titration import titration_states
    _his_pdb(tmp_path / 'h.pdb', ne2_acceptor=False)
    records = [line.replace('HIS', resname) for line
               in (tmp_path / 'h.pdb').read_text().splitlines() if line.startswith('ATOM')]
    states, _ = titration_states(records, {('A', 10, resname): pka}, ph=7.4)
    assert states.get(('A', 10), resname) == expected


def test_charmm_protein_keeps_the_protein_and_names_its_segments(tmp_path):
    from mllf.prep.titration import write_charmm_protein
    _his_pdb(tmp_path / 'raw.pdb', ne2_acceptor=False)
    extra = [
        'HETATM    1  O   HOH A 900      10.000  10.000  10.000  1.00  0.00           O',
        'HETATM    2  C1  LIG A 201       0.000   1.000   2.000  1.00  0.00           C',
        'ATOM      3  HA  HIS A  10       1.000   1.000   1.000  1.00  0.00           H',
        'ATOM      4  CD1 ILE A  11       3.000   4.000   5.000  1.00  0.00           C',
        'ATOM      5  OXT ILE A  11       3.500   4.500   5.500  1.00  0.00           O',
    ]
    (tmp_path / 'raw.pdb').write_text((tmp_path / 'raw.pdb').read_text()
                                      + '\n'.join(extra) + '\n')
    info = write_charmm_protein(tmp_path / 'raw.pdb', tmp_path / 'out.pdb', use_propka=False)
    text = (tmp_path / 'out.pdb').read_text()
    assert info['dropped'] == {'hydrogen': 1, 'water': 1, 'hetero': 1, 'terminal_oxygen': 1}
    assert 'HOH' not in text and 'LIG' not in text and 'OXT' not in text
    assert ' CD  ILE' in text and ' CD1' not in text        # CHARMM's isoleucine
    assert info['chains'] == {'PROA': (10, 11)}
    assert all(line[72:76].strip() == 'PROA' for line in text.splitlines()
               if line.startswith('ATOM'))
    assert info['states'] == {'A10': 'HSD'} and not info['propka']


def test_charmm_protein_without_protein_atoms_is_refused(tmp_path):
    from mllf.prep.titration import write_charmm_protein
    (tmp_path / 'lig.pdb').write_text(
        'HETATM    1  C1  LIG A 201       0.000   1.000   2.000  1.00  0.00           C\n')
    with pytest.raises(ValueError, match='no protein ATOM records'):
        write_charmm_protein(tmp_path / 'lig.pdb', tmp_path / 'out.pdb', use_propka=False)


# Missing residues and retained crystal waters and ions

def _gapped_pdb(path, gap=(3, 4)):
    """Three-residue-per-chain backbones with a gap in chain B, as a crystal file would."""
    records = []
    for chain, resids in (('A', [1, 2]), ('B', [1, 2, 5, 6])):
        for resid in resids:
            base = np.array([3.8 * resid, 0.0, 0.0 if chain == 'A' else 10.0])
            for name, dx in [('N', 0.0), ('CA', 1.46), ('C', 2.5)]:
                records.append((name, 'ALA', resid, f'PRO{chain}', base + [dx, 0.0, 0.0]))
    write_pdb(path, records)
    # a crystal PDB carries the chain in column 22, which write_pdb leaves blank
    text = '\n'.join(f'{line[:21]}{line[72:76].strip()[-1]}{line[22:]}'
                     if line.startswith('ATOM') else line
                     for line in path.read_text().splitlines())
    path.write_text(text + '\n')
    return path


def test_missing_residues_found_from_a_sequence(tmp_path):
    from mllf.prep.loops import missing_residues
    _gapped_pdb(tmp_path / 'g.pdb')
    assert missing_residues(tmp_path / 'g.pdb') == {'B': [(3, 4, 'XX')]}
    seqs = {'A': {1: 'A', 2: 'A'}, 'B': {1: 'A', 2: 'A', 3: 'G', 4: 'K', 5: 'A', 6: 'A'}}
    assert missing_residues(tmp_path / 'g.pdb', seqs) == {'B': [(3, 4, 'GK')]}


def test_fasta_sequences_carry_their_first_residue_number(tmp_path):
    from mllf.prep.loops import read_fasta
    (tmp_path / 's.fasta').write_text('>B 17\nMLE\nDG\n\n>A\nAC\n')
    assert read_fasta(tmp_path / 's.fasta') == {
        'B': {17: 'M', 18: 'L', 19: 'E', 20: 'D', 21: 'G'}, 'A': {1: 'A', 2: 'C'}}
    (tmp_path / 'bad.fasta').write_text('ACGT\n')
    with pytest.raises(ValueError, match='no FASTA records'):
        read_fasta(tmp_path / 'bad.fasta')


def test_long_or_unnamed_gaps_are_reported_and_the_file_is_unchanged(tmp_path, capsys):
    from mllf.prep.loops import model_loops
    _gapped_pdb(tmp_path / 'g.pdb')
    report = model_loops(tmp_path / 'g.pdb', tmp_path / 'out.pdb')      # no sequence
    assert report['unknown'] == {'B': [(3, 4)]} and not report['built']
    assert (tmp_path / 'out.pdb').read_text() == (tmp_path / 'g.pdb').read_text()
    assert 'no sequence names them' in capsys.readouterr().out
    seqs = {'B': {1: 'A', 2: 'A', 3: 'G', 4: 'K', 5: 'A', 6: 'A'}}
    report = model_loops(tmp_path / 'g.pdb', tmp_path / 'out2.pdb', seqs, max_loop=1)
    assert report['skipped'] == {'B': [(3, 4, '2 residues')]} and not report['built']


def test_crystal_ions_and_site_waters_are_kept_as_their_own_segments(tmp_path):
    from mllf.prep.titration import CRYSTAL_ION_SEGID, CRYSTAL_WATER_SEGID, write_charmm_protein
    _his_pdb(tmp_path / 'raw.pdb', ne2_acceptor=False)
    site = np.array([[20.0, 0.0, 0.0]])
    extra = [
        'HETATM    1 ZN    ZN  B 301      10.000   0.000   0.000  1.00  0.00          ZN',
        'HETATM    2  O   HOH A 901      20.000   1.000   0.000  1.00  0.00           O',
        'HETATM    3  O   HOH A 902      40.000   0.000   0.000  1.00  0.00           O',
        'HETATM    4  C1  LIG A 201       0.000   1.000   2.000  1.00  0.00           C',
    ]
    (tmp_path / 'raw.pdb').write_text((tmp_path / 'raw.pdb').read_text()
                                      + '\n'.join(extra) + '\n')
    info = write_charmm_protein(tmp_path / 'raw.pdb', tmp_path / 'out.pdb', use_propka=False,
                                keep_waters='site', site_xyz=site, site_cutoff_a=3.5)
    text = (tmp_path / 'out.pdb').read_text()
    assert info['kept'] == {'ions': {'ZN2': 1}, 'waters': 1}     # the far water is dropped
    assert info['dropped']['water'] == 1 and info['dropped']['hetero'] == 1
    assert 'ZN2' in text and CRYSTAL_ION_SEGID in text
    assert ' OH2  TIP3' in text and CRYSTAL_WATER_SEGID in text
    # without retention, both are dropped
    plain = write_charmm_protein(tmp_path / 'raw.pdb', tmp_path / 'bare.pdb', use_propka=False,
                                 keep_ions=False, keep_waters=None)
    assert plain['kept'] == {'ions': {}, 'waters': 0}
    assert 'ZN2' not in (tmp_path / 'bare.pdb').read_text()


def test_site_waters_need_the_site_coordinates(tmp_path):
    from mllf.prep.titration import write_charmm_protein
    _his_pdb(tmp_path / 'raw.pdb', ne2_acceptor=False)
    with pytest.raises(ValueError, match='needs site_xyz'):
        write_charmm_protein(tmp_path / 'raw.pdb', tmp_path / 'out.pdb', use_propka=False,
                             keep_waters='site')


@pytest.mark.parametrize('resnames, patch, expected', [
    ({'TIP3'}, 'NONE', 'water'),
    ({'ZN2'}, 'NONE', 'ions'),
    ({'SOD', 'CLA'}, 'NONE', 'ions'),
    ({'ALA', 'GLY'}, 'ACE', 'protein'),
    ({'HEM'}, 'NONE', 'other'),
])
def test_segment_kinds_tell_water_and_ions_from_chains(resnames, patch, expected):
    from mllf.prep.system import _segment_kind
    records = [{'resname': r} for r in resnames]
    assert _segment_kind(records, patch) == expected


def test_a_kept_ligand_that_no_longer_matches_the_table_is_refused(tmp_path, monkeypatch):
    """A rerun keeps written files, so an edited SMILES must not be used silently."""
    import shutil

    from mllf.prep.smiles import ligands_from_smiles
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    out = tmp_path / 'ligands'
    table = _table(tmp_path, [('11', 'c1ccccc1'), ('12', 'Oc1ccccc1')])
    assert not ligands_from_smiles(table, out, LIGANDS / '11.mol2')
    # the table now asks for a protonated amine where the written file is neutral
    edited = _table(tmp_path, [('11', 'c1ccccc1'), ('12', '[NH3+]c1ccccc1')], 'edited.csv')
    with pytest.raises(ValueError, match='no longer match the table'):
        ligands_from_smiles(edited, out, LIGANDS / '11.mol2')
    # the same table runs again without complaint
    assert not ligands_from_smiles(table, out, LIGANDS / '11.mol2')


def test_alf_info_keeps_nblocks_as_a_numpy_integer(tmp_path):
    """ALF calls .tolist() on nblocks, so a plain int stops alf.initialize."""
    import numpy as np

    write_leg(PY_PREP_BUILD, tmp_path / 'benz_solv', 'benz', [6, 5], 0.0, salt_molar=0.0)
    namespace = {}
    exec((tmp_path / 'benz_solv' / 'prep' / 'alf_info.py').read_text(), namespace)
    info = namespace['alf_info']
    assert hasattr(info['nblocks'], 'tolist') and int(info['nblocks']) == 11
    assert info['nsubs'] == [6, 5]            # a list, which mllf's own readers parse
    assert np.sum(info['nsubs']) == info['nblocks']
