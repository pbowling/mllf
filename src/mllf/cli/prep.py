"""``mllf prep``: MSLD system directories from aligned ligands (and a protein)."""
import argparse
import logging
import os
import shutil
from pathlib import Path

from mllf.cli.common import UsageError


log = logging.getLogger(__name__)

DESCRIPTION = """\
Prepare MSLD systems from aligned ligands: find the common core and the
substituents at each site, renormalize the charges, and write a solvated
solvent leg (NAME_solv) and, with --protein, a protein leg (NAME_prot), each
ready to use as a workflow's input_dir. The substituents are split into groups
that cover every ligand (OUT/NAME_build/groups.txt), and a starter workflow
config with both legs and those groups is written to OUT/NAME_workflow.yaml.

LIGANDS is a directory holding NAME.mol2 and the CGenFF stream file NAME.str
(or NAME.rtf and NAME.prm) of every ligand, all aligned in one frame, or a
table of names and SMILES (.csv, .tsv or .smi). From a table, the ligands are
posed on a reference ligand (--pose) by their common substructure and written
with their cgenff stream files to OUT/NAME_ligands, then prepared as above."""

EPILOG = """\
The common-core search is written to OUT/NAME_build/MCS_for_MSLD.txt and reused
on later runs, so you can check it (--mcs-only), edit it, and run again.

Examples:
  mllf prep ligands --name benz --out systems
  mllf prep ligands --name kinase --protein protein.pdb --out systems
  mllf prep series.csv --pose lead.sdf --name kinase --protein protein.pdb --out systems
"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the ``mllf prep`` arguments to ``parser``."""
    parser.add_argument('ligand_dir', type=Path, metavar='LIGANDS',
                        help='directory of NAME.mol2 and NAME.str per ligand, or a table of '
                             'names and SMILES (.csv, .tsv, .smi)')
    parser.add_argument('--name', required=True,
                        help='system name; the legs are NAME_solv and NAME_prot')
    parser.add_argument('--out', type=Path, default=Path('.'),
                        help='directory for the build and the legs (default: .)')
    parser.add_argument('--mol-list', type=Path, default=None, metavar='FILE',
                        help='ligand names in order, one per line (default: '
                             'LIGAND_DIR/mol_list.txt, else every .mol2 in natural order)')
    g = parser.add_argument_group('from SMILES')
    g.add_argument('--pose', type=Path, default=None, metavar='FILE',
                   help='posed reference ligand (.sdf, .mol or .mol2) that sets the frame; '
                        'for a protein leg, the ligand in the binding site')
    g.add_argument('--conformers', type=int, default=None, metavar='N',
                   help='conformers embedded per ligand; the one with fewest protein contacts '
                        'is kept (default: 10 with --protein, else 1)')
    g.add_argument('--cgenff', default=None, metavar='PATH',
                   help='the cgenff program (default: cgenff on PATH)')
    g = parser.add_argument_group('common core')
    g.add_argument('--mcs', type=Path, default=None, metavar='FILE',
                   help='use this MCS_for_MSLD.txt instead of searching')
    g.add_argument('--mcs-only', action='store_true',
                   help='stop after writing the common-core search, to check it')
    g.add_argument('--mcs-cutoff', type=float, default=0.8, metavar='A',
                   help='matched atoms may be this + 0.3 A apart (default: 0.8)')
    g = parser.add_argument_group('groups')
    g.add_argument('--max-per-site', type=int, default=6, metavar='N',
                   help='most substituents per site in a group (default: 6)')
    g = parser.add_argument_group('protein leg')
    g.add_argument('--protein', type=Path, default=None, metavar='PDB',
                   help='CHARMM-style protein PDB (CHARMM residue names, a segment ID per '
                        "chain) in the ligands' frame; adds the protein leg")
    g.add_argument('--model-loops', action='store_true',
                   help="build --protein's unresolved residues with MODELLER, keeping every "
                        'observed atom (needs MODELLER and its licence; implies '
                        '--prepare-protein)')
    g.add_argument('--sequence', type=Path, default=None, metavar='FASTA',
                   help='full sequence per chain for --model-loops, when the PDB has no '
                        'SEQRES records (headers name the chain and its first residue, '
                        'e.g. ">B 17")')
    g.add_argument('--keep-waters', choices=('site', 'all', 'none'), default='site',
                   help="crystal waters kept from --protein: those near the reference "
                        'ligand, all, or none (default: site)')
    g.add_argument('--keep-ions', dest='keep_ions', action='store_true', default=True,
                   help='keep the ions CHARMM parameterizes (default)')
    g.add_argument('--no-keep-ions', dest='keep_ions', action='store_false',
                   help='leave out crystallographic ions, for example one from the '
                        'crystallization buffer')
    g.add_argument('--prepare-protein', action='store_true',
                   help='clean --protein for CHARMM first: protein chains only, one segment '
                        'per chain, and titratable residues named for --ph with PROPKA '
                        '(HIS -> HSD/HSE/HSP, ASPP, GLUP, LSN, CYM)')
    g.add_argument('--ph', type=float, default=7.4, metavar='PH',
                   help='pH the titration states of --prepare-protein are assigned at '
                        '(default: 7.4)')
    g.add_argument('--termini', choices=('charged', 'capped'), default='charged',
                   help='terminal patches: NTER/CTER or ACE/CT3 (default: charged)')
    g.add_argument('--protein-charge', type=float, default=None, metavar='Q',
                   help='net protein charge (e), instead of reading it from --toppar')
    g.add_argument('--toppar', type=Path, default=os.environ.get('CHARMM_TOPPAR'),
                   metavar='DIR',
                   help='CHARMM36 parameter directory, for the protein charge '
                        '(default: $CHARMM_TOPPAR)')
    g = parser.add_argument_group('box')
    g.add_argument('--padding', type=float, default=12.0, metavar='A',
                   help='solute to box-edge distance (default: 12 A)')
    g.add_argument('--clearance', type=float, default=2.8, metavar='A',
                   help='closest water oxygen to a solute heavy atom (default: 2.8 A)')
    g.add_argument('--salt', type=float, default=0.15, metavar='M',
                   help='salt added beyond neutralization (mol/L, default: 0.15, '
                        'physiological saline); 0 adds counter ions only')
    g.add_argument('--cation', default='SOD', metavar='RESNAME',
                   help='cation of the salt and the counter ions: SOD, POT, LIT, RUB, '
                        'CES, MG, CAL, BAR, ZN2 or CD2 (default: SOD)')
    g.add_argument('--anion', default='CLA', metavar='RESNAME',
                   help='anion of the salt and the counter ions (default: CLA, the only '
                        'anion CHARMM36 parameterizes)')
    g.add_argument('--seed', type=int, default=0,
                   help='seed of the ion placement and of embedding from SMILES (default: 0)')
    parser.add_argument('--temperature', type=float, default=298.15, metavar='K',
                        help='simulation temperature (default: 298.15 K)')
    parser.add_argument('--overwrite', action='store_true',
                        help='replace legs that already exist')


def _clear_leg(leg: Path, overwrite: bool) -> None:
    if (leg / 'prep').exists():
        if not overwrite:
            raise UsageError(f'{leg} already exists; give --overwrite to replace it')
        shutil.rmtree(leg / 'prep')
        (leg / 'msld_flat.py').unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    """Run ``mllf prep`` with the parsed ``args``."""
    from mllf.prep.config import starter_config
    from mllf.prep.crn import renormalize
    from mllf.prep.groups import make_groups, report
    from mllf.prep.hybrid import write_build
    from mllf.prep.ligands import ligand_names, read_ligands
    from mllf.prep.mcs import find_partition, ligand_substituents, read_mcs, write_mcs
    from mllf.prep.system import write_leg

    if args.protein is not None and not args.protein.is_file():
        raise FileNotFoundError(args.protein)
    if args.prepare_protein or args.model_loops:
        if args.protein is None:
            raise UsageError('--prepare-protein and --model-loops need --protein')
        from mllf.prep.titration import write_charmm_protein
        args.out.mkdir(parents=True, exist_ok=True)
        loop_notes: list[str] = []
        if args.model_loops:
            from mllf.prep.loops import loop_geometry, model_loops, read_fasta
            sequences = read_fasta(args.sequence) if args.sequence else None
            modelled = args.out / f'{args.name}_protein_loops.pdb'
            built = model_loops(args.protein, modelled, sequences)
            loop_notes.append('# Unresolved residues built with MODELLER')
            for chain, runs in sorted(built['built'].items()):
                loop_notes += [f'chain {chain}: {f}-{last} ({seq})' for f, last, seq in runs]
            loop_notes += loop_geometry(modelled, built['built'])
            for chain, runs in sorted(built['skipped'].items()) + sorted(
                    built['unknown'].items()):
                loop_notes.append(f'chain {chain}: not built: {runs}')
            args.protein = modelled
        # the reference ligand marks the binding site, so its waters can be kept
        site, waters = None, None if args.keep_waters == 'none' else args.keep_waters
        if waters == 'site':
            if args.pose is None:
                log.warning('--keep-waters site needs --pose to say where the site is, so '
                            'the crystal waters are left out')
                waters = None
            else:
                from mllf.prep.smiles import read_pose
                site = read_pose(args.pose).GetConformer().GetPositions()
        cleaned = args.out / f'{args.name}_protein_charmm.pdb'
        info = write_charmm_protein(args.protein, cleaned, ph=args.ph,
                                    keep_ions=args.keep_ions, keep_waters=waters,
                                    site_xyz=site)
        header = f"# Titration states at pH {info['ph']:g}"
        if not info['propka']:
            header += ' (PROPKA did not run; standard states)'
        (args.out / f'{args.name}_protein_states.txt').write_text(
            '\n'.join(loop_notes + ['', header] + info['notes']) + '\n')
        log.info(f"protein prepared for CHARMM: {cleaned} "
                 f"({args.name}_protein_states.txt lists the loops and titration states)")
        args.protein = cleaned

    if args.ligand_dir.is_file():
        # a SMILES table: pose the ligands and make their stream files first
        from mllf.prep.smiles import ligands_from_smiles
        if args.pose is not None and not args.pose.is_file():
            raise FileNotFoundError(args.pose)
        if args.protein is not None and args.pose is None:
            raise UsageError('a protein leg from SMILES needs --pose, the reference ligand '
                             'in the binding site')
        lig_dir = args.out / f'{args.name}_ligands'
        ready = ligands_from_smiles(args.ligand_dir, lig_dir, args.pose, args.protein,
                                    args.cgenff, args.conformers, args.seed, args.toppar)
        if not ready:
            return
        args.ligand_dir = lig_dir
    elif not args.ligand_dir.is_dir():
        raise UsageError(f'{args.ligand_dir} is neither a directory nor a SMILES table')
    elif args.pose is not None:
        raise UsageError('--pose applies to a SMILES table; the mol2 files in a ligand '
                         'directory are already posed')
    names = ligand_names(args.ligand_dir, args.mol_list)
    if len(names) < 2:
        raise UsageError(f'{args.ligand_dir}: need at least two ligands, found {len(names)}')
    ligands = read_ligands(args.ligand_dir, names)
    log.info(f'{len(ligands)} ligands: {" ".join(names)}')

    build = args.out / f'{args.name}_build'
    build.mkdir(parents=True, exist_ok=True)
    mcs_file = build / 'MCS_for_MSLD.txt'
    if args.mcs is not None:
        partition = read_mcs(args.mcs)
        if args.mcs.resolve() != mcs_file.resolve():
            shutil.copy2(args.mcs, mcs_file)
        log.info(f'common core from {args.mcs}')
    elif mcs_file.is_file():
        partition = read_mcs(mcs_file)
        log.info(f'common core from {mcs_file} (delete it to search again)')
    else:
        partition = find_partition(ligands, args.mcs_cutoff)
        write_mcs(partition, mcs_file)
    if args.mcs_only:
        log.info(f'wrote {mcs_file}; check it, edit it if needed, then run without --mcs-only')
        return

    hybrid = renormalize(ligands, partition)
    built = write_build(hybrid, build)
    log.info(f"hybrid ligand in {build}: substituents per site {built['nsubs']}, "
             f"net charge {built['net_charge']:+.3f} e")
    grouping = make_groups(hybrid, ligand_substituents(ligands, partition), args.max_per_site)
    (build / 'groups.txt').write_text(report(grouping))
    n = len(grouping.groups)
    log.info(f"{n} group{'s' if n != 1 else ''} of at most {args.max_per_site} substituents per "
             f"site {'covers' if n == 1 else 'cover'} the {len(ligands)} ligands"
             + (f'; {len(grouping.bridges)} charge-changing bridge(s)' if grouping.bridges
                else '') + f' ({build / "groups.txt"})')

    common = dict(padding_a=args.padding, clearance_a=args.clearance, salt_molar=args.salt,
                  cation=args.cation, anion=args.anion,
                  temperature_k=args.temperature, seed=args.seed)
    legs = [(args.out / f'{args.name}_solv', {})]
    if args.protein is not None:
        legs.append((args.out / f'{args.name}_prot',
                     dict(protein_pdb=args.protein, toppar=args.toppar, termini=args.termini,
                          protein_charge=args.protein_charge)))
    for leg, extra in legs:
        _clear_leg(leg, args.overwrite)
        write_leg(build, leg, args.name, built['nsubs'], built['net_charge'], **common, **extra)

    config = args.out / f'{args.name}_workflow.yaml'
    if config.exists() and not args.overwrite:
        log.warning(f'{config} exists and was kept (it may hold your edits); give --overwrite '
                    'to write it again')
    else:
        phases = ['solv'] + (['protein'] if args.protein is not None else [])
        config.write_text(starter_config(
            [(leg.name, str(leg), phase) for (leg, _), phase in zip(legs, phases)],
            grouping, runs_dir=str(args.out / 'runs')))
        log.info(f'starter workflow config {config}: set its model_path and slurm: block, '
                 'then run mllf train on it (docs/preparing.rst)')


def main(argv=None):
    """Parse ``argv`` (default: the command line) and run ``mllf prep``."""
    from mllf.cli.common import run_command
    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    return run_command(parser, run, argv)


if __name__ == '__main__':
    main()
