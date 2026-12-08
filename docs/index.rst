.. image:: mllf_logo_v2.png
  :align: center
  :width: 300px

Machine Learned Landscape Flattening (mllf)
===========================================

Multisite λ-dynamics samples many alchemical perturbations in one simulation, but only
after each system has bias coefficients that flatten its alchemical landscape. Finding
those biases iteratively costs many simulations per system, and nothing learned on one
system carries over to the next.

``mllf`` predicts the biases instead. A shared model, conditioned on Uni-Mol embeddings
of each substituent in its environment, proposes biases for systems it has never
simulated. Each simulation then corrects both the model and the pair of substituents it
sampled. The aim is converged biases in fewer simulated nanoseconds than iterative
flattening, including for systems absent from the training data.

Where to start
--------------

* New to MSLD biases: read :doc:`background`.
* Running the trained model on your system: follow :doc:`installation`, prepare the
  system's solvent and protein legs from aligned ligands (:doc:`preparing`), then
  :doc:`running`, which starts with a check of the installation on a small example.
* Production runs and their free energies: see :doc:`production`.
* Every command and its options: see :doc:`cli`.

The pages under *Developing the model* are for training or changing the model itself:
how it learns (:doc:`cb_setup`), the full workflow reference (:doc:`workflow`),
pretraining (:doc:`cb_pretraining`), the systems it trains and is tested on
(:doc:`systems`) and the analysis of a model or a training run (:doc:`analysis`).

.. toctree::
   :maxdepth: 2
   :caption: Using mllf

   background
   installation
   preparing
   running
   production
   cli

.. toctree::
   :maxdepth: 2
   :caption: Developing the model

   cb_setup
   workflow
   cb_pretraining
   systems
   analysis
   unimol_representation
   file_handling
   api
   references
