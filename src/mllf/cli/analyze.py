"""``mllf analyze``: figures and a report for a pretrained model or an
online-training run (``mllf.analysis``)."""
import argparse
import logging
import os
from pathlib import Path


log = logging.getLogger(__name__)

DESCRIPTION = 'Figures and a report for a pretrained model or an online-training run'
EPILOG = ('Examples:\n'
          '  mllf analyze online online_1.yaml --pretraining-root ../pretraining\n'
          '  mllf analyze online online_1.yaml --only success_over_epochs stage_timeline\n'
          '  mllf analyze replicates ckpt_r1 ckpt_r2 ckpt_r3 --out analysis_replicates\n'
          '  mllf analyze pretrain models/pretraining_Nov02b\n'
          '  mllf analyze structures training/systems/luis_mcl1_solvent --embeddings\n'
          'Each writes figures/ (PNG, or PDF with --format pdf), tables/ (CSV) and '
          'report.txt.\n'
          'Needs matplotlib, pandas and pillow: pip install "mllf[analysis]".')


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the ``mllf analyze`` arguments to ``parser``."""
    sub = parser.add_subparsers(dest='target', metavar='TARGET', required=True)

    p = sub.add_parser('online', help='an online-training run',
                       description='Figures and a report for an online-training run: success '
                                   'over epochs, run outcomes, stage timeline, convergence vs '
                                   'ALF and free-energy profiles.')
    p.add_argument('config', help='the run\'s workflow YAML')
    p.add_argument('--run-dir', default=None,
                   help="the run's output directory (default: output.base_dir)")
    p.add_argument('--out', default=None, metavar='DIR',
                   help='output directory (default: <run dir>/analysis)')
    p.add_argument('--pretraining-root', default=None, metavar='DIR',
                   help="pretraining datasets holding ALF's runs (default: the config's "
                        'alf_root); "none" skips the ALF comparison')
    p.add_argument('--no-validation', action='store_true',
                   help='leave held-out pairs out of success_over_epochs')
    p.add_argument('--free-energy', nargs='*', default=None, metavar='SYSTEM',
                   help="also draw free-energy profiles of the passed groups' runs (of these "
                        'systems; default all). Reads every run trajectory: minutes per system')
    p.add_argument('--group-test', choices=('stage', 'balance', 'sampling'), default='stage',
                   help="how group runs, ours and ALF's, pass: 'stage' as training judged "
                        'them (the end-state test where the stage uses it; default), '
                        "'balance' by the less strict balance test (--balance-test), "
                        "'sampling' when every substituent reached its endpoint at least once "
                        'in one run; writes to <run dir>/analysis_balance or analysis_sampling '
                        'by default')
    p.add_argument('--balance-test', nargs=2, type=float, default=(0.5, 10),
                   metavar=('RATIO', 'TRANSITIONS'),
                   help='the balance test of --group-test balance: each substituent >= RATIO '
                        '/ n of its site and >= TRANSITIONS site transitions (default 0.5 10)')
    p.add_argument('--last-epoch', type=int, default=None, metavar='N',
                   help='analyze only through epoch N (counted from 0, as in '
                        'epoch_summary.log); a system or group that converged later counts as '
                        'not converged')
    p.add_argument('--shared-x', action='store_true',
                   help='one x range for the vacuum, solvent and protein panels of '
                        'convergence_systems (default: each its own)')
    _common(p)

    p = sub.add_parser('replicates', help='replicate online runs, averaged',
                       description="The online figures averaged over replicate runs of one "
                                   "config, from each replicate's 'mllf analyze online' tables: "
                                   'mean and standard deviation over the replicates; where only '
                                   'some converged, the mean of those, marked * per converged '
                                   'replicate.')
    p.add_argument('runs', nargs='+', metavar='DIR',
                   help="each replicate's analysis directory (or run directory holding "
                        'analysis/)')
    p.add_argument('--out', required=True, metavar='DIR', help='output directory')
    p.add_argument('--labels', nargs='+', default=None, metavar='LABEL',
                   help='a name per replicate, in order (default r1, r2, ...)')
    p.add_argument('--no-validation', action='store_true',
                   help='leave held-out pairs out of success_over_epochs')
    p.add_argument('--shared-x', action='store_true',
                   help='one x range for the vacuum, solvent and protein panels of '
                        'convergence_systems (default: each its own)')
    _common(p)

    p = sub.add_parser('pretrain', help='a pretrained model',
                       description='Figures and a report for a pretrained model on the runs it '
                                   'was trained on: parity plots, predictions, embedding PCA, '
                                   'similarity between systems and dataset statistics.')
    p.add_argument('model_dir', help='pretraining output directory (best_policy*.pt, '
                                     'pretraining_manifest.json)')
    p.add_argument('--model', default=None,
                   help='checkpoint (default: best_policy_bayesian.pt, else best_policy.pt)')
    p.add_argument('--config', default=None,
                   help="pretraining config, for the unimol settings when the model's "
                        'pretrain_metadata.json lacks them')
    p.add_argument('--out', default=None, metavar='DIR',
                   help='output directory (default: <model dir>/analysis)')
    p.add_argument('--device', default=None, help='torch device (default: cuda if available)')
    p.add_argument('--similarity-full', action='store_true',
                   help='also draw similarity_full: per system and environment, with the full '
                        '515-D node input (ligand embedding, phase flags, site size)')
    p.add_argument('--dataset-stats', action='store_true',
                   help='also draw dataset_stats; lists every pretraining directory (minutes '
                        'for a full set; cached in <out>/cache)')
    p.add_argument('--max-runs-per-dataset', type=int, default=None, metavar='N',
                   help='analyze the N runs of each dataset with the most scored targets, of 50 '
                        'read at random (default 10; 0: every run, hours for a full set)')
    _common(p)

    p = sub.add_parser('structures', help="a system's substituents, drawn from its prep",
                       description="Structure figures of each system's hybrid ligand, from its "
                                   'prep: the core with R1, R2 ... at the sites above each '
                                   "site's substituents (<name>_rgroups, the default style), "
                                   'every substituent as the whole ligand with the core shaded '
                                   '(<name>_ligands, --style ligands or both) and, with '
                                   "--embeddings, the substituents' Uni-Mol ligand embeddings "
                                   'on two principal components (<name>_embedding, numbered as '
                                   'the structures).')
    p.add_argument('systems', nargs='+', metavar='SYSTEM',
                   help='system directories (holding prep/) or prep directories')
    p.add_argument('--out', default='structures', metavar='DIR',
                   help='output directory (default: structures)')
    p.add_argument('--toppar', default=os.environ.get('CHARMM_TOPPAR'), metavar='DIR',
                   help='CHARMM toppar directory, for the elements of atom types the prep '
                        'does not define (default: $CHARMM_TOPPAR)')
    p.add_argument('--formats', nargs='+', choices=('svg', 'png', 'pdf'),
                   default=['svg', 'png', 'pdf'],
                   help='structure figure formats (default: svg png pdf; pdf needs cairosvg '
                        'or rsvg-convert)')
    p.add_argument('--per-row', type=int, default=3, metavar='N',
                   help='structures per row (default 3)')
    p.add_argument('--core', choices=('chemical', 'msld'), default='chemical',
                   help="the R-group figure's core: 'chemical', the scaffold every ligand "
                        "shares with R labels at the varied positions (default), or 'msld', "
                        "the hybrid ligand's own core and fragments")
    p.add_argument('--style', choices=('rgroups', 'ligands', 'both'), default='rgroups',
                   help="'rgroups': the core with R1, R2 ... and each site's R groups "
                        "(default); 'ligands': every substituent as the whole ligand, core "
                        "atoms shaded; 'both'")
    p.add_argument('--bw', action='store_true',
                   help='draw every atom in black (default: O, N, S, P and halogens in '
                        'element colours)')
    p.add_argument('--embeddings', action='store_true',
                   help='also embed every substituent with Uni-Mol and plot the embeddings '
                        '(needs the analysis extras; cached in <out>/cache)')
    p.add_argument('--no-other-sites', action='store_true',
                   help="embed each substituent without the other sites' references "
                        '(default: with them, as models with unimol.ligand_other_sites)')


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument('--format', choices=('png', 'pdf'), default='png', dest='fmt',
                   help='figure file format (default png; pdf is vector with editable text)')
    p.add_argument('--grayscale', action='store_true',
                   help='also write a grayscale PNG of each figure, to check print legibility')
    p.add_argument('--only', nargs='+', default=None, metavar='FIGURE',
                   help='make only these figures (the report and tables are always written)')
    p.add_argument('--workers', type=int, default=8, help='threads reading run files')
    p.add_argument('--rescan', action='store_true',
                   help='ignore the cached data in <out>/cache and read everything again')


def run(args: argparse.Namespace) -> int:
    """Run ``mllf analyze`` with the parsed ``args``."""
    from mllf.analysis.common import require_plotting
    from mllf.cli.common import UsageError
    from mllf.log import log_to_file
    if args.target == 'structures':
        return _structures(args, UsageError)
    try:
        require_plotting()
    except ImportError as e:
        raise UsageError(str(e))
    if args.target == 'replicates':
        from mllf.analysis.replicates import FIGURES, analyze_replicates
        _check_only(args.only, FIGURES, UsageError)
        out = Path(args.out)
        try:
            with log_to_file(out / 'analysis.log'):
                analyze_replicates(args.runs, out, labels=args.labels, only=args.only,
                                   validation=not args.no_validation, fmt=args.fmt,
                                   grayscale=args.grayscale, shared_x=args.shared_x)
        except (FileNotFoundError, ValueError) as e:
            raise UsageError(str(e))
        return 0
    if args.target == 'online':
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        run_dir = Path(args.run_dir or (config.get('output') or {}).get('base_dir') or '.')
        default_out = {'balance': 'analysis_balance',
                       'sampling': 'analysis_sampling'}.get(args.group_test, 'analysis')
        out = Path(args.out or run_dir / default_out)
        root = args.pretraining_root or config.get('alf_root')
        if root and str(root).lower() == 'none':
            root = None
        from mllf.analysis.online import FIGURES, analyze_online
        _check_only(args.only, FIGURES, UsageError)
        with log_to_file(out / 'analysis.log'):
            analyze_online(config, out, run_dir=run_dir, pretraining_root=root, only=args.only,
                           validation=not args.no_validation, workers=args.workers,
                           rescan=args.rescan, free_energy=args.free_energy, fmt=args.fmt,
                           grayscale=args.grayscale, group_test=args.group_test,
                           balance_test=(args.balance_test[0], int(args.balance_test[1])),
                           last_epoch=args.last_epoch, shared_x=args.shared_x)
        return 0
    from mllf.analysis.pretrain import FIGURES, analyze_pretrain
    _check_only(args.only, FIGURES, UsageError)
    out = Path(args.out or Path(args.model_dir) / 'analysis')
    with log_to_file(out / 'analysis.log'):
        analyze_pretrain(Path(args.model_dir), out, model=args.model, config_path=args.config,
                         device=args.device, max_runs=args.max_runs_per_dataset,
                         only=args.only, workers=args.workers, rescan=args.rescan,
                         fmt=args.fmt, grayscale=args.grayscale,
                         dataset_stats=args.dataset_stats,
                         similarity_full=args.similarity_full)
    return 0


def _structures(args: argparse.Namespace, error) -> int:
    from mllf.analysis import structures as st
    from mllf.log import log_to_file
    out = Path(args.out)
    if args.embeddings:
        from mllf.analysis.common import require_plotting
        try:
            require_plotting()
        except ImportError as e:
            raise error(str(e))
    with log_to_file(out / 'analysis.log'):
        for system in args.systems:
            try:
                series = st.read_series(system, toppar=args.toppar)
            except FileNotFoundError as e:
                raise error(str(e))
            files = []
            if args.style in ('rgroups', 'both'):
                files += st.rgroup_figure(series, out / f'{series.name}_rgroups', args.formats,
                                          args.per_row, core=args.core, color=not args.bw)
            if args.style in ('ligands', 'both'):
                files += st.ligand_figure(series, out / f'{series.name}_ligands', args.formats,
                                          args.per_row, color=not args.bw)
            if args.embeddings:
                keys, X = st.substituent_embeddings(
                    series, ligand_other_sites=not args.no_other_sites,
                    cache_dir=out / 'cache' / series.name)
                figs, table = st.embedding_figure(
                    series, keys, X, out / f'{series.name}_embedding',
                    [f for f in args.formats if f in ('pdf', 'png')] or ['pdf'])
                table.to_csv(out / f'{series.name}_embedding.csv', index=False)
                files += figs + [out / f'{series.name}_embedding.csv']
            n = sum(len(v) for v in series.subs.values())
            log.info(f'{series.name}: {len(series.sites)} site(s), {n} substituents; wrote '
                     + ', '.join(f.name for f in files))
    return 0


def _check_only(only, figures, error) -> None:
    unknown = [o for o in only or () if o not in figures]
    if unknown:
        raise error(f"unknown figure(s) {', '.join(unknown)}; choose from {', '.join(figures)}")
