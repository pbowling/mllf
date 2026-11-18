How the Model Learns
====================

Online training proposes biases for a system, simulates them, and learns from each
simulation's λ trajectory. Learning happens at two levels: a **shared model**, which
predicts biases for any substituents from their chemistry, and a **per-pair correction**
for each pair of the system being run, which holds what the shared model does not yet get
right. This page explains what the model predicts, what one run teaches it, and the
settings that control each step. :doc:`running` covers using a trained model on a new
system, and :doc:`workflow` the stages and configuration of a training run.

What the Model Predicts
-----------------------

MSLD biases are terms between pairs of substituents at the same site: a linear term b for
each substituent and, for each pair, a quadratic term c, a skew term x and an end term s
(:doc:`background`). The model therefore predicts per pair. For every ordered pair (i, j)
at a site, it predicts all four coefficients, in both directions because x and s differ
by direction. Pairs at different sites are not connected, so couplings between sites are
not predicted.

Each substituent is described by a frozen Uni-Mol embedding of its ligand, with the
other sites' reference substituents in place (:doc:`unimol_representation`). A pair's
input combines two parts:

* the **difference** of the two substituents' embeddings, which carries how they differ
  and so what their biases must offset, and
* what the pair **shares**: whether it is in vacuum, solvent or protein, and the number
  of substituents at its site in this run. The phase is given as two flags rather than an
  embedding of the surroundings, so the legs of one system differ by phase alone. The site
  size matters because in a group run every partner's end terms act at a shared endpoint,
  so a pair's x and s that sample well on their own can hold that endpoint off in a group.

Four separate networks, one per coefficient, map this input to the coefficient's value.
The coefficients differ in physics and in magnitude, and separate networks keep training
on one from disturbing what another has learned. Each network's output is bounded to the
range of the coefficient in the pretraining data, with a margin, so no prediction leaves
the range of biases that have been seen to work.

The last layer of each network is a Bayesian linear regression, so every prediction comes
with an uncertainty. A proposal is a draw from that posterior (Thompson sampling), which
explores more where the model is less certain, and the same uncertainty tells the
training run which pairs it would learn most from.

From Pair Predictions to Biases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pair predictions are assembled into one ``variables.py`` per run (:doc:`file_handling`).
c is symmetric, so its two directions are averaged. x and s are kept per direction. The
linear predictions estimate differences :math:`b_j - b_i`, so b is fitted per site from all
of the site's pairs, weighted by how well each pair's correction is known, with the
reference substituent at 0.

What One Run Teaches the Model
------------------------------

Each simulation goes through the same steps, and the sections below follow them in order.

1. **Propose.** The shared model's prediction plus the pair's correction, drawn from their
   combined uncertainty.
2. **Simulate**, and read the λ trajectory: each substituent's population, the crossings
   between substituents, and the λ profile along each pair.
3. **Hindsight targets.** For each pair and coefficient, the run gives the value it shows
   should have been used, with a measurement uncertainty (:ref:`Hindsight Targets`).
4. **Per-pair corrections** move toward those targets (:ref:`Per-Pair Corrections`).
5. **Group correction.** In a group run, end terms that stack over a substituent's
   partners are lowered for that group (:ref:`Group End-Term Correction`).
6. **Shared model update.** At the end of the epoch, the targets of all runs train the
   shared model (:ref:`Updating the Shared Model`). In ``mode: deploy`` with
   ``update_shared_model: false``, this step is skipped and only the corrections learn.

.. _Hindsight Targets:

Hindsight Targets
-----------------

A run whose biases were off does not need to be scored and retried. Its λ trajectory
shows which way each coefficient was off and by about how much, so each run is relabelled
with the biases it measured it should have used.

* **b** (pair i → j): :math:`\Delta b^* = \Delta b - kT \ln(p_j / p_i)`, from the two
  substituents' populations, or a capped step toward a substituent the run never sampled.
* **c**: from the pair's midpoint barrier :math:`B` (the free energy of the biased profile
  halfway between the two substituents, relative to the mean of the two ends),
  :math:`c^* = c + (B - B_0)/|s_c|`, where :math:`B_0` is ``reward.barrier_target`` and
  :math:`s_c` is the barrier's response to c. The quadratic term changes the midpoint and
  not the ends, so B responds to c alone.
* **x and s**: the step that removes the pair's remaining asymmetry along its profile,
  between the two flanks for x and between the sharpness of the two endpoints for s. When
  λ crowds toward an endpoint without reaching it, that endpoint's end term is holding it
  off, and s moves part of the way toward a typical converged value (``end_reference_s``,
  1.5).

Each target comes with a variance from how well the run measured it (the crossings behind
b, the scatter of the barrier or asymmetry), so a well-sampled run counts for more than a
marginal one. Steps are capped (``hindsight_{linear,quadratic,skew,end}_step_cap``, 3, 12,
3 and 1.5) because these responses hold only near sensible biases.

``endpoint_depth: true`` makes s target the depth of each substituent's own endpoint well,
measured from the frames at and short of it, with targets that depend on the number
of substituents at the site; a mapping with ``groups_only: true`` applies it to group runs
only.

Runs That Never Cross
~~~~~~~~~~~~~~~~~~~~~

A run in which a pair never crosses has one of two problems: b favours one substituent,
or the barrier between them is too high. Raising c helps only the second and makes the
first worse, so the trajectory is used to tell them apart.

* **One-sided**: one substituent sampled and the other not, so b steps toward the
  unsampled one. Repeated steps in the same direction double, up to ``linear_step_max``.
* **Pinned**: λ never left its starting substituent. b is stepped first, because b is
  measured directly by the populations and is cheaper to get right than a c raised too
  early.
* **Stranded**: λ stayed between the endpoints, so the quadratic term flattens too much
  and c steps down.

Each pair keeps a **b bracket**, the values of b at which it was stuck on either side,
and the next b is their midpoint. When the bracket has closed and λ still does not cross,
b is no longer the problem and c steps up (the barrier trap), doubling up to
``quadratic_step_max``. A bracket that inverts, stuck high above a value where it was
stuck low, means λ ends wherever the barrier catches it, so it is cleared and c steps up.
``c_cap`` keeps each pair's c within :math:`\max(15, 0.5\,|c_{\text{model}}|)` of the
model's prediction, because a pair still failing at a c far above it is limited by
something other than its barrier.

.. _Per-Pair Corrections:

Per-Pair Corrections
--------------------

Each pair of the system keeps its last ``offset_history`` (5) targets. Its next proposal
combines them with the shared model's prediction as a prior, so a pair the model already
predicts well moves little, and one it predicts poorly is corrected from its own runs
without distorting the model for every other system. Corrections are stored under each
substituent's original numbers, so a pair keeps its history across every combination it
appears in. Validation runs use the shared model alone, so they measure what it has
learned.

A proposal draws each correction from its posterior (``offset_sampling``). A coefficient
the pair has not yet measured is explored with a spread that doubles after each failure
that gives no direction (up to ``explore_factor_max``, 8) and halves after a success, so
a pair whose failures cannot be diagnosed searches more widely until a run is measurable.

In group runs, ``group_offset_dims`` chooses which corrections apply. x and s corrections
learned in a pair's own runs add up over a substituent's partners in a group, so
``[linear, quadratic]`` keeps only the b and c corrections there and leaves x and s to the
model and the group correction.

.. _Group End-Term Correction:

Group End-Term Correction
-------------------------

In a group, each substituent's endpoint collects the end terms of all of its partners.
Terms that sample well pair by pair can add up to a well that holds an endpoint off, and
no pair run can see this. Two patterns are detected in group runs:

* **Endpoint held off**: one substituent dominates the site but almost never reaches
  λ = 0.99 while several partners share the rest (``group_holdoff``).
* **Site held off**: no substituent at a site of three or more reaches λ = 0.99 and the
  site barely transitions, while another site in the run samples normally.

A flagged run lowers the x and s of the pairs acting on that endpoint, for that group
only, by a fraction per run (``group_correction``: ``step_x`` 0.35, ``step_s`` 0.15) down
to a floor (``floor_x`` 0.4, ``floor_s`` 0.7). x is lowered faster than s, because in
held-off groups the x summed on one substituent sits further above that of groups that
sample well than the summed s does. If the substituent then gets trapped at
its own endpoint, half of the last step is undone. b and c are left unchanged, and a run
that applied a correction does not count as a failed run of the group.

.. _Updating the Shared Model:

Updating the Shared Model
-------------------------

At the end of each epoch, the hindsight targets of the epoch's runs, and of the last
``regression.online_history`` (5) epochs, train the whole network by gradient descent,
each target weighted by its measurement variance (``shared_update: regression``).

* **Replay.** Runs from the pretraining data are mixed into the same loss
  (``regression.replay_weight``, 0.5), so fitting the new pairs does not overwrite what
  the model knew. The replay set is chosen to cover every pretraining system's pairs
  (``regression.replay_selection: coverage``, ``replay_runs`` 2000) and is built once
  (``mllf replay``).
* **Uncertainty.** Each Bayesian layer is then reset to the trained weights with its
  pretraining precision. Online runs do not narrow it, so the uncertainty keeps measuring
  how far a pair is from the pretraining data, and the pairs' own failures bring them
  back for more runs.
* **Validation gate.** In ``train`` mode, a validation pass on held-out pairs that scores
  worse than the last accepted model by more than ``regression.gate_margin`` (2) restores
  that model, keeping the per-pair corrections.

``hindsight_weight_scale`` sets how strongly the shared model follows the online targets
per coefficient (linear 0.1, quadratic 0.01, skew 0.1, end 0.1). c is damped most, because
one system's c corrections would otherwise shift c for every system, while the per-pair
corrections still adjust it pair by pair. For the same reason, ``stranded_c_shared:
false`` keeps the c steps of stranded runs in the pairs' corrections only.

Choosing What to Run
--------------------

In a groups-only stage, every unfinished group runs each epoch. Stages with pair runs
(:ref:`Stage Designs`) choose pairs by the shared model's uncertainty plus
``selection_attention_weight`` (0.5) times the pair's own state, which rises after a
failure, so stuck pairs keep coming back. Pairs in progress are also revisited each epoch
(``revisit``: up to half of each system's slots, until two good runs or ``max_visits``,
12), because the corrections above need consecutive runs of the same pair.

.. _Bandit Defaults:

Settings
--------

With ``bandit.algorithm: hindsight``, these settings take the defaults shown, and a
config sets only what it changes. A key set in the config wins; ``null`` turns off
``c_cap`` or ``group_holdoff``, and ``group_correction: false`` turns off the group
correction.

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Key
     - Default
     - Effect
   * - ``exploration_scale``
     - 0.4
     - Width of the Thompson draw relative to the model's uncertainty.
   * - ``offset_sampling``
     - true
     - Draw each pair's correction from its posterior rather than using its mean.
   * - ``hindsight_weight_scale``
     - 0.1, 0.01, 0.1, 0.1
     - How strongly the shared model follows online targets (linear, quadratic, skew,
       end).
   * - ``group_offset_dims``
     - all four
     - Which per-pair corrections group runs use.
   * - ``endpoint_depth``
     - off
     - Target each endpoint's depth for s.
   * - ``linear_step_max`` / ``quadratic_step_max``
     - 12 / 48
     - Largest b and c steps after repeated failures in one direction.
   * - ``c_cap``
     - floor 15, fraction 0.5
     - How far a pair's c may move from the model's prediction.
   * - ``group_holdoff`` / ``group_correction``
     - on
     - Detection and correction of held-off endpoints in group runs.
   * - ``stranded_c_shared``
     - true
     - Whether stranded runs' c steps also train the shared model.
   * - ``revisit``
     - on, ``max_visits`` 12
     - Rerun pairs in progress each epoch.
   * - ``regression.replay_weight``
     - 0.5
     - Share of the shared-model loss from pretraining runs.
   * - ``regression.replay_cache``
     - none
     - The prebuilt replay set (``mllf replay``).
   * - ``reward.barrier_target``
     - 1.2 kcal/mol
     - The midpoint barrier c aims for; 2.0 is used for production-quality sampling.

Other Update Rules
------------------

Two older rules remain for comparison. ``algorithm: reinforce`` (the default when no
algorithm is set) and ``update_target: awr`` learn from a reward per pair and per
coefficient instead of hindsight targets: they raise the probability of the biases a run
used in proportion to how well it sampled, which says whether a proposal was good but not
which way it was off. Pretraining uses the same per-pair reward to weight its runs
(:doc:`cb_pretraining`).

An unvisited pair scores −1. For a visited pair, each coefficient is scored on the part
of the λ profile it controls:

* **b**: the minority fraction :math:`\min(p_i, p_j)/(p_i + p_j)`.
* **c**: :math:`0.5 + 0.5\exp[-\tfrac{1}{2}((B - B_0)/\sigma)^2]` from the midpoint
  barrier above (``reward.barrier_target`` and ``barrier_width``).
* **x and s**: :math:`0.5 + 0.5\exp[-\tfrac{1}{2}(v/w)^2]`, where v is the pair's skew or
  end asymmetry (``reward.skew_width``, ``reward.end_width``).

See Also
--------

* :doc:`running`: using the trained model on a new system
* :doc:`workflow`: stages, configuration and outputs of a training run
* :doc:`cb_pretraining`: how the model is pretrained
* :doc:`unimol_representation`: the substituent embeddings
