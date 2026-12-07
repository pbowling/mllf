"""Pretraining settings: the command-line options (``PretrainOptions``) and
the ``unimol:`` block of the pretraining config (``UnimolSettings``)."""
from dataclasses import dataclass, field
from pathlib import Path

from mllf.cb.policy import UNIMOL_DEFAULTS, unimol_options


@dataclass(frozen=True)
class PretrainOptions:
    """How one pretraining run selects data, trains and what it writes.

    Run selection (applied in this order; see ``filters.select_runs``):
        use_best_only: keep only the best run per system.
        min_transitions: keep runs whose every site has >= N transitions at the
            highest lambda; takes precedence over the two below.
        stratified_negative_fraction: keep every positive-reward run and sample
            negative-reward buckets with a quadratic ramp up to this fraction;
            takes precedence over min_reward_threshold.
        min_reward_threshold: keep runs with reward >= this.
        max_runs_per_combo / cap_exempt_ns: keep at most N runs of each combo,
            end-state passes first (``filters.cap_runs_per_combo``); runs of
            at least cap_exempt_ns ns are exempt (None: none).
        filter_outliers / outlier_std_threshold: drop runs with any coefficient
            outside mean +- N std.

    Training:
        epochs: the most epochs; learning_rate (cosine annealed to lr/100 over
            them), device (None: auto).
        val_fraction / val_seed: each bias head keeps the weights of its epoch
            with the lowest training loss (its loss averaged over the training
            runs), and best_policy.pt joins them. A fraction > 0 holds out every
            run of that fraction of the combo directories (seeded); their loss is
            reported each epoch (default 0: no hold-out).
        select_on: 'training' (default) or 'validation': the loss each head's
            best epoch and the early stop (patience) use. 'validation' needs
            val_fraction > 0.
        patience: stop after this many epochs in which no head improved.
        reward_weighted: weight each run's loss by its (clamped) reward.
        awr_temperature: beta in exp(r / beta).
        use_per_pair_awr: per-edge, per-bias-type advantages from the online
            pair reward instead of one scalar weight per run.
        data_hygiene: a target counts only where the run measured what sets it.
        system_emphasis: {system-name substring: weight} up-weighting in the loss.
        init_checkpoint: start from this checkpoint's policy_state.
        resume_checkpoint: continue an interrupted run (same data and output dir).
        data_cache: file of the prepared data (selected runs, graphs, targets,
            pairwise weights, per-pair advantages; ``trainer.prepare_data``):
            loaded when it exists, so runs that differ only in training
            settings (learning rate, AWR temperature, epochs, ...) share one
            preparation, else written after preparing. A cache prepared with
            other selection, reward or unimol settings is refused.
        prepare_only: write the data cache and stop before training.

    Bayesian heads (``bayesian_init``):
        bayesian_heads: also write best/final_policy_bayesian.pt.
        bayesian_prior_precision, exploration_fraction.
    """
    epochs: int = 20
    learning_rate: float = 1e-3
    device: str | None = None
    use_best_only: bool = False
    filter_outliers: bool = True
    outlier_std_threshold: float = 3.0
    min_reward_threshold: float | None = None
    min_transitions: int | None = None
    stratified_negative_fraction: float | None = None
    max_runs_per_combo: int | None = None
    cap_exempt_ns: float | None = 5.0
    patience: int = 10
    val_fraction: float = 0.0
    val_seed: int = 0
    select_on: str = 'training'
    reward_weighted: bool = False
    awr_temperature: float = 0.5
    use_per_pair_awr: bool = True
    bayesian_heads: bool = False
    bayesian_prior_precision: float = 1.0
    exploration_fraction: float = 0.3
    system_emphasis: dict[str, float] | None = None
    data_hygiene: bool = True
    init_checkpoint: Path | None = None
    resume_checkpoint: Path | None = None
    data_cache: Path | None = None
    prepare_only: bool = False


@dataclass(frozen=True)
class UnimolSettings:
    """The config's ``unimol:`` block (the representation of each substituent).

    Defaults are ``UNIMOL_DEFAULTS`` (the current pretrained model's settings:
    phase flags, site size and other-site reference substituents, 515-D).

    structure_selection: 'minimized', 'unrelaxed' (default) or 'random'; random
        picks a structure per run (``features._select_structure_type_for_run``)
        and records the choice in pretraining_representations_used.csv.
    env_input: 'phase' (2 phase flags; default), 'phase_ligmean' (mean ligand
        embedding + phase flags) or 'dual' (environment embedding); see UnimolPolicy.
    ligand_other_sites: the ligand half is core + substituent + every other
        site's reference substituent (as each combo holds them fixed).
    site_size_input: the edge input also carries 1 / (n - 1) for the n
        substituents at the edge's site (policy.fill_site_size).
    ligand_from_minimized: runs given the minimized structure embed the ligand
        in its minimized.pdb geometry, not the unrelaxed fragment files.
    use_environment_consensus: with env_input 'dual', filter each site's
        environment to the atoms shared by all its substituents
        (``environment_consensus``); unused by the phase inputs.
    cache_embeddings / cache_dir: persistent on-disk embedding cache (default
        <output_dir>/embeddings_cache).
    """
    structure_selection: str = UNIMOL_DEFAULTS['structure_selection']
    environment_cutoff: float = 8.0
    use_environment_difference: bool = True
    env_input: str = UNIMOL_DEFAULTS['env_input']
    ligand_other_sites: bool = UNIMOL_DEFAULTS['ligand_other_sites']
    site_size_input: bool = UNIMOL_DEFAULTS['site_size_input']
    ligand_from_minimized: bool = UNIMOL_DEFAULTS['ligand_from_minimized']
    use_environment_consensus: bool = True
    skip_unrelaxed_for_systems: list[str] = field(default_factory=list)
    cache_embeddings: bool = False
    cache_dir: str | None = None

    @classmethod
    def from_config(cls, config: dict) -> 'UnimolSettings':
        """Settings from the config's ``unimol`` section, with defaults filled in."""
        u = unimol_options(config)
        return cls(
            structure_selection=u['structure_selection'].lower(),
            environment_cutoff=u.get('environment_cutoff', 8.0),
            use_environment_difference=u.get('use_environment_difference', True),
            env_input=u['env_input'],
            ligand_other_sites=u['ligand_other_sites'],
            site_size_input=u['site_size_input'],
            ligand_from_minimized=u['ligand_from_minimized'],
            use_environment_consensus=u.get('use_environment_consensus', True),
            skip_unrelaxed_for_systems=u.get('skip_unrelaxed_for_systems', []),
            cache_embeddings=bool(u.get('cache_embeddings', False)),
            cache_dir=u.get('cache_dir'),
        )

    @property
    def per_system(self) -> bool:
        """Embeddings are the same for every run of a system (built once)."""
        return self.structure_selection in ('minimized', 'unrelaxed')

    def embedding_kwargs(self) -> dict:
        """Keyword arguments of ``compute_unimol_embeddings_and_edges``."""
        return dict(env_cutoff=self.environment_cutoff,
                    use_environment_difference=self.use_environment_difference,
                    env_input=self.env_input, ligand_other_sites=self.ligand_other_sites,
                    ligand_minimized=self.ligand_from_minimized,
                    site_size_input=self.site_size_input)

    def epoch_config(self) -> dict:
        """The ``unimol_config`` dict ``pretrain_epoch`` takes."""
        return {'environment_cutoff': self.environment_cutoff,
                'use_environment_difference': self.use_environment_difference,
                'env_input': self.env_input, 'ligand_other_sites': self.ligand_other_sites,
                'site_size_input': self.site_size_input}
