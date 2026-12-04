Training and Test Systems
=========================

This page lists the ligand series online training refines the model on and the series
kept back to test it on systems it has never simulated, with the environments each runs
in, how many ligands each can reach, the chemistry its substituents vary, and the free
energies published for its ligands.

How to Read the Tables
----------------------

* **Environments**: the legs set up for the series. Solvent and protein legs give
  relative binding free energies; solvent and vacuum legs give relative hydration free
  energies.
* **System**: the series and its source, and for a series with a protein, the target and
  the PDB entry the source study built its protein leg from. A target set up twice, once
  from a study's own ligand set and once from the subsets Raman et al. built around a
  shared core, has one row per prep.
* **Sites × substituents**: substituents at each perturbed site, the reference included.
* **Ligands**: the distinct end states the system can sample (one substituent per site),
  counted from its hybrid ligand, so a multisite series counts every combination. For the
  Raman et al. subsets the number of compounds in the paper follows in parentheses.
* **Reference data**: the experimental and computed free energies other studies
  published for these ligands, with a citation for each. These are those studies'
  numbers for the same compounds, not ours. They are what a prediction can be scored
  against, and nothing on this page was fitted to them. A potency reported only as a
  bound (an IC\ :sub:`50` above an assay's range) is not a value and does not enter a
  comparison.
* **Chemistry varied**: functional groups among the substituents, with the number of
  substituents that carry each one. A group counts when it lies in the substituent
  rather than the shared core; a ring counts when the substituent adds the whole ring,
  and *ring N* marks a substituent that puts a nitrogen into a ring of the core. The
  groups were assigned from each substituent's atoms and bonds, so treat them as a guide
  to the chemistry, not a curated annotation.
* **Structures**: after each table, each system's ligands (click a name to show them),
  drawn from the system's prep by ``mllf analyze structures`` (:ref:`Structures of a
  System`): the core the ligands share, with R\ :sub:`1`, R\ :sub:`2` ... where the sites
  attach, then each site's substituents as R groups, numbered as in the prep and followed
  by the source ligand's ID. A site that varies a whole ring or chain branch is drawn
  with it at one R; a site that decorates the scaffold's own ring keeps one R per
  position (R\ :sub:`2a`, R\ :sub:`2b` ...). Where the ligands share no core (the
  benzo-fused ring systems), the figure shows the hybrid ligand's own core and fragments.
  ``mllf analyze structures --style ligands`` draws every substituent as the whole ligand
  with the core atoms shaded instead.

Every series also contributes its iterative-flattening runs to pretraining
(:doc:`cb_pretraining`), except where noted for the test systems below.

Training Systems
----------------

Online training refines the model on 82 legs (28 solvent, 25 protein and 29 vacuum) from
46 systems. Together they hold 672 substituents and 2,683 reachable ligands, counted per
system.

They come from 27 series studied by earlier multisite λ-dynamics (MSλD), single-site
λ-dynamics (λD) and free energy perturbation work. The seven at the end of the table
are the congeneric series Raman et al. split into subsets around a common core
:cite:`RamPauHay20`. Every subset of a
target keeps the same reference ligand, so a target's ligands belong to one series, and
the table and figures below describe each of those targets as a whole, from one hybrid
ligand built from all of its ligands. MCL1 is the exception, since its subsets replace
the bicyclic core itself and share no core; its row and its figures stay subset by
subset, as in the paper.

.. list-table::
   :header-rows: 1
   :widths: 23 14 11 7 21 24

   * - System
     - Environments
     - Sites × substituents
     - Ligands
     - Chemistry varied
     - Reference data
   * - Monosubstituted benzenes :cite:`VilCerHay22`
     - solvent, vacuum
     - 54
     - 54
     - heteroaromatic rings 13, amides 9, sulfonamides 6, ketones 5, amines 5, phosphorus
       5, halogens, nitro, ester, carboxylic acid
     - experimental ΔG\ :sub:`hyd` in FreeSolv :cite:`DuaKyuLoe17`
   * - 1,2-Disubstituted benzenes and 2-fluorophenyl heteroaryls :cite:`VilCerHay22`
     - solvent, vacuum
     - 10
     - 10
     - F, Cl, Br, I; heteroaromatic rings 4; amides 3
     - experimental ΔG\ :sub:`hyd` in FreeSolv :cite:`DuaKyuLoe17`
   * - Benzo-fused ring systems :cite:`VilCerHay22`
     - solvent, vacuum
     - 41
     - 41
     - heteroaromatic rings 30, aromatic rings 10, amides 7, saturated rings 6
     - experimental ΔG\ :sub:`hyd` in FreeSolv :cite:`DuaKyuLoe17`
   * - 1,4-Disubstituted benzenes :cite:`HayCerAba24`
     - solvent, vacuum
     - 6 × 5
     - 27
     - alkyl, alcohols 2, ketones 2
     - experimental ΔG\ :sub:`hyd` :cite:`DuaKyuLoe17`;
       λD ΔΔG\ :sub:`hyd` :cite:`HayCerAba24`
   * - 4-Aminoquinazolines from ChEMBL :cite:`VilCerHay22`
     - solvent, vacuum
     - 19 × 24
     - 456
     - amines 24, aromatic rings 18, ethers 6, F, Cl, Br, I, CF\ :sub:`3`, nitro
     - none published; the series was built for a method test
   * - FAAH inhibitors :cite:`VilCerHay22`

       fatty acid amide hydrolase; PDB `6MRG <https://www.rcsb.org/structure/6MRG>`__
     - solvent, vacuum
     - 32
     - 32
     - F 14, CF\ :sub:`3` 11, ethers 11, Cl 5, nitrile
     - experimental IC\ :sub:`50` and ΔG\ :sub:`bind`
       :cite:`SahShiMir18`; MSλD ΔG\ :sub:`bind`
       :cite:`VilCerHay22`
   * - HIV-1 reverse transcriptase, indolizine NNRTIs :cite:`VilArmHay18, BowVilBro26`

       non-nucleoside inhibitor pocket of HIV-1 RT; PDB `4MFB <https://www.rcsb.org/structure/4MFB>`__
     - solvent, protein
     - 8 × 8 × 8
     - 512
     - F 6, Cl 3, CF\ :sub:`3` 3, nitriles 3, alcohols 3, ethers 3
     - experimental EC\ :sub:`50` :cite:`LeeGalFre13, LeeFreGal14`;
       MSλD ΔΔG\ :sub:`bind` :cite:`VilArmHay18, BowVilBro26`
   * - Abl kinase, wild type and T315I :cite:`LieHayBro25`

       Abelson tyrosine kinase ABL1, kinase domain, and its T315I gatekeeper mutant; PDB `3KF4 <https://www.rcsb.org/structure/3KF4>`__
       (ligand placement guided by `3EN7 <https://www.rcsb.org/structure/3EN7>`__ and `3OXZ <https://www.rcsb.org/structure/3OXZ>`__)
     - solvent, protein (wild type), protein (T315I)
     - 11
     - 11
     - aromatic rings 11, alcohols 3, ethers 3, F, Cl
     - experimental, MMλD and single-molecule λD
       ΔΔG\ :sub:`bind` :cite:`LieHayBro25`
   * - c-Met kinase :cite:`RobHayDin23`

       hepatocyte growth factor receptor kinase; PDB `4R1Y <https://www.rcsb.org/structure/4R1Y>`__
     - solvent, protein, vacuum
     - 11
     - 11
     - heteroaromatic rings 9, amides 2
     - experimental ΔG\ :sub:`bind`; LaDyBUGS, λD and TI/MBAR
       ΔG\ :sub:`bind` :cite:`RobHayDin23`
   * - DNA ligase :cite:`RobHayDin23`

       DNA ligase; PDB `4CC5 <https://www.rcsb.org/structure/4CC5>`__
     - solvent, protein, vacuum
     - 7
     - 7
     - F 2, Cl, CF\ :sub:`3`, saturated ring
     - experimental ΔG\ :sub:`bind`; LaDyBUGS, λD and TI/MBAR
       ΔG\ :sub:`bind` :cite:`RobHayDin23`
   * - MUP1 :cite:`RobHayDin23`

       major urinary protein 1; PDB `1I06 <https://www.rcsb.org/structure/1I06>`__
     - solvent, protein
     - 6
     - 6
     - alkyl chains
     - experimental ΔG\ :sub:`bind`; LaDyBUGS, λD and TI/MBAR
       ΔG\ :sub:`bind` :cite:`RobHayDin23`
   * - PFKFB3 :cite:`RobHayDin23`

       6-phosphofructo-2-kinase/fructose-2,6-bisphosphatase 3; PDB `6HVI <https://www.rcsb.org/structure/6HVI>`__
     - solvent, protein, vacuum
     - 10
     - 10
     - F 4, Br 2, CF\ :sub:`3` 2, heteroaromatic rings 4
     - experimental ΔG\ :sub:`bind`; LaDyBUGS, λD and TI/MBAR
       ΔG\ :sub:`bind` :cite:`RobHayDin23`
   * - BACE :cite:`WanWuDen15`

       β-secretase 1 (BACE1); PDB `4DJW <https://www.rcsb.org/structure/4DJW>`__
     - solvent, protein
     - 15 × 17
     - 255
     - heteroaromatic rings 15, aromatic rings 8, saturated rings 6, nitriles 2
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - CDK2 :cite:`WanWuDen15`

       cyclin-dependent kinase 2; PDB `1H1Q <https://www.rcsb.org/structure/1H1Q>`__
     - solvent, protein
     - 16
     - 16
     - sulfonamides 5, ethers 3, alcohols 2, Cl, Br
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - JNK1 :cite:`WanWuDen15`

       c-Jun N-terminal kinase 1; PDB `2GMX <https://www.rcsb.org/structure/2GMX>`__
     - solvent, protein
     - 5 × 21
     - 85
     - aromatic rings 21, ethers 17, sulfonyl 3, Cl, Br
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - MCL1 :cite:`WanWuDen15`

       myeloid cell leukemia 1, an anti-apoptotic BCL-2 family protein; PDB `4HW3 <https://www.rcsb.org/structure/4HW3>`__
     - solvent, protein
     - 22 × 11
     - 242
     - aromatic rings 33, heteroaromatic rings 13, Cl 12, carboxylic acids 11
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - p38 MAP kinase :cite:`WanWuDen15`

       p38α mitogen-activated protein kinase; PDB `3FLY <https://www.rcsb.org/structure/3FLY>`__
     - solvent (the protein leg is a test system)
     - 16 × 12
     - 168
     - amines 16, amides 13, ring N 12, alcohols 8, sulfonyl 7, saturated rings 8
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`;
       MSλD ΔΔG\ :sub:`bind` for all 192 ligands :cite:`HayCerAba24`
   * - PTP1B :cite:`WanWuDen15`

       protein tyrosine phosphatase 1B; PDB `2QBS <https://www.rcsb.org/structure/2QBS>`__
     - solvent, protein
     - 20 × 4
     - 80
     - amines 13, saturated rings 11, amides 6, sulfonamides 4
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - Thrombin :cite:`WanWuDen15`

       thrombin, a serine protease of the coagulation cascade; PDB `2ZFF <https://www.rcsb.org/structure/2ZFF>`__
     - solvent, protein
     - 11
     - 11
     - aromatic rings 11, F, Cl, Br, I
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - TYK2 :cite:`WanWuDen15`

       tyrosine kinase 2, a Janus kinase; PDB `4GIH <https://www.rcsb.org/structure/4GIH>`__
     - solvent, protein
     - 16
     - 16
     - amides 16, saturated rings 8
     - experimental and FEP+ ΔG\ :sub:`bind` and ΔΔG\ :sub:`bind`
       :cite:`WanWuDen15`
   * - HSP90, Raman et al. subsets :cite:`RamPauHay20`

       heat shock protein 90, N-terminal ATP-binding domain; PDB `4YKR <https://www.rcsb.org/structure/4YKR>`__
     - solvent, protein, vacuum
     - 12 × 3 × 5
     - 180 (18)
     - phenols, amides, ring N, F, Cl, CF\ :sub:`3`, nitrile, nitro, sulfonamide
     - experimental IC\ :sub:`50` :cite:`GatLiuChi16`; per-subset accuracy only
       :cite:`RamPauHay20`
   * - TNKS2, Raman et al. subsets :cite:`RamPauHay20`

       tankyrase 2, PARP catalytic domain; PDB `4UI5 <https://www.rcsb.org/structure/4UI5>`__
     - solvent, protein, vacuum
     - 6 × 12
     - 72 (18)
     - aryl amides, F, aromatic rings, ethers, alcohols
     - affinities from the benchmark the series comes from, not released per ligand
       :cite:`SchBauBlu20`; per-subset accuracy only :cite:`RamPauHay20`
   * - p38 MAP kinase, Raman et al. subsets :cite:`RamPauHay20`

       p38α mitogen-activated protein kinase; PDB `3FLY <https://www.rcsb.org/structure/3FLY>`__
     - subset 1: solvent. Subset 2: solvent, vacuum. Others: vacuum
     - 11 × 17
     - 187 (27)
     - aryl ethers, aryl amides, amines, alcohols, sulfonyl, ring N, F
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`; per-subset accuracy
       only :cite:`RamPauHay20`
   * - FAAH, Raman et al. subsets :cite:`RamPauHay20`

       fatty acid amide hydrolase; PDB `6MRG <https://www.rcsb.org/structure/6MRG>`__
     - protein
     - 32
     - 32 (32)
     - F, Cl, CF\ :sub:`3`, ethers, nitrile, ketone
     - experimental IC\ :sub:`50` and ΔG\ :sub:`bind` :cite:`SahShiMir18`; per-subset
       accuracy only :cite:`RamPauHay20`
   * - CDK2, Raman et al. subsets :cite:`RamPauHay20`

       cyclin-dependent kinase 2; PDB `1H1Q <https://www.rcsb.org/structure/1H1Q>`__
     - vacuum
     - 15
     - 15 (16)
     - sulfonamides, sulfonyl, alcohols, ethers, Cl, Br
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`; per-subset accuracy
       only :cite:`RamPauHay20`
   * - PTP1B, Raman et al. subsets :cite:`RamPauHay20`

       protein tyrosine phosphatase 1B; PDB `2QBS <https://www.rcsb.org/structure/2QBS>`__
     - vacuum
     - 15
     - 15 (15)
     - amines, saturated rings, amides
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`; per-subset accuracy
       only :cite:`RamPauHay20`
   * - MCL1, Raman et al. subsets 1 to 7 :cite:`RamPauHay20`

       myeloid cell leukemia 1; PDB `4HW3 <https://www.rcsb.org/structure/4HW3>`__
     - subset 6: solvent, protein, vacuum. Others: vacuum
     - 7; 7; 6; 4 × 5; 6 × 4; 4 × 4 × 7; 8 × 8
     - by subset (32)
     - Cl, ring N, carboxylic acids, ethers, CF\ :sub:`3`
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`; per-subset accuracy
       only :cite:`RamPauHay20`

Structures of these series:

.. raw:: html

   <details><summary>Monosubstituted benzenes</summary>

.. figure:: _static/systems/monosubstituted_benzenes.png
   :width: 100%
   :alt: Monosubstituted benzenes: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>1,2-Disubstituted benzenes and 2-fluorophenyl heteroaryls</summary>

.. figure:: _static/systems/disubstituted_benzenes_12.png
   :width: 100%
   :alt: 1,2-Disubstituted benzenes and 2-fluorophenyl heteroaryls: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>Benzo-fused ring systems</summary>

.. figure:: _static/systems/benzo_fused_rings.png
   :width: 100%
   :alt: Benzo-fused ring systems: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>1,4-Disubstituted benzenes</summary>

.. figure:: _static/systems/disubstituted_benzenes_14.png
   :width: 100%
   :alt: 1,4-Disubstituted benzenes: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>4-Aminoquinazolines from ChEMBL</summary>

.. figure:: _static/systems/chembl_aminoquinazolines.png
   :width: 100%
   :alt: 4-Aminoquinazolines from ChEMBL: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>FAAH inhibitors</summary>

.. figure:: _static/systems/faah_inhibitors.png
   :width: 100%
   :alt: FAAH inhibitors: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>HIV-1 reverse transcriptase, indolizine NNRTIs</summary>

.. figure:: _static/systems/hivrt_indolizines.png
   :width: 100%
   :alt: HIV-1 reverse transcriptase, indolizine NNRTIs: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>Abl kinase, wild type and T315I</summary>

.. figure:: _static/systems/abl_kinase.png
   :width: 100%
   :alt: Abl kinase, wild type and T315I: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>c-Met kinase</summary>

.. figure:: _static/systems/cmet_kinase.png
   :width: 100%
   :alt: c-Met kinase: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>DNA ligase</summary>

.. figure:: _static/systems/dna_ligase.png
   :width: 100%
   :alt: DNA ligase: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MUP1</summary>

.. figure:: _static/systems/mup1.png
   :width: 100%
   :alt: MUP1: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>PFKFB3</summary>

.. figure:: _static/systems/pfkfb3.png
   :width: 100%
   :alt: PFKFB3: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>BACE</summary>

.. figure:: _static/systems/bace.png
   :width: 100%
   :alt: BACE: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>CDK2</summary>

.. figure:: _static/systems/cdk2.png
   :width: 100%
   :alt: CDK2: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>JNK1</summary>

.. figure:: _static/systems/jnk1.png
   :width: 100%
   :alt: JNK1: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1</summary>

.. figure:: _static/systems/mcl1.png
   :width: 100%
   :alt: MCL1: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>p38 MAP kinase</summary>

.. figure:: _static/systems/p38.png
   :width: 100%
   :alt: p38 MAP kinase: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>PTP1B</summary>

.. figure:: _static/systems/ptp1b.png
   :width: 100%
   :alt: PTP1B: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>Thrombin</summary>

.. figure:: _static/systems/thrombin.png
   :width: 100%
   :alt: Thrombin: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>TYK2</summary>

.. figure:: _static/systems/tyk2.png
   :width: 100%
   :alt: TYK2: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

The Raman et al. targets, all of a target's ligands in one figure; MCL1 subset by
subset, since its subsets share no core:

.. raw:: html

   <details><summary>HSP90, all 18 ligands</summary>

.. figure:: _static/systems/raman_hsp90.png
   :width: 100%
   :alt: HSP90, all 18 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>TNKS2, all 18 ligands</summary>

.. figure:: _static/systems/raman_tnks2.png
   :width: 100%
   :alt: TNKS2, all 18 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>p38 MAP kinase, all 27 ligands</summary>

.. figure:: _static/systems/raman_p38mk.png
   :width: 100%
   :alt: p38 MAP kinase, all 27 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>FAAH, all 32 ligands</summary>

.. figure:: _static/systems/raman_faah.png
   :width: 100%
   :alt: FAAH, all 32 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>CDK2, all 16 ligands</summary>

.. figure:: _static/systems/raman_cdk2.png
   :width: 100%
   :alt: CDK2, all 16 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>PTP1B, all 15 ligands</summary>

.. figure:: _static/systems/raman_ptp1b.png
   :width: 100%
   :alt: PTP1B, all 15 ligands: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 1</summary>

.. figure:: _static/systems/raman_mcl1_1.png
   :width: 100%
   :alt: MCL1 1: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 2</summary>

.. figure:: _static/systems/raman_mcl1_2.png
   :width: 100%
   :alt: MCL1 2: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 3</summary>

.. figure:: _static/systems/raman_mcl1_3.png
   :width: 100%
   :alt: MCL1 3: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 4</summary>

.. figure:: _static/systems/raman_mcl1_4.png
   :width: 100%
   :alt: MCL1 4: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 5</summary>

.. figure:: _static/systems/raman_mcl1_5.png
   :width: 100%
   :alt: MCL1 5: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 6</summary>

.. figure:: _static/systems/raman_mcl1_6.png
   :width: 100%
   :alt: MCL1 6: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>MCL1 7</summary>

.. figure:: _static/systems/raman_mcl1_7.png
   :width: 100%
   :alt: MCL1 7: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

Chemistry Across the Training Systems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Substituents carrying each group over the 46 training systems, and the number of systems
that vary it:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20

   * - Group
     - Substituents
     - Systems
   * - Aromatic ring added
     - 177
     - 25
   * - Ether
     - 113
     - 33
   * - Amide
     - 101
     - 21
   * - Heteroaromatic ring added
     - 99
     - 12
   * - F
     - 96
     - 31
   * - Amine
     - 86
     - 12
   * - Cl
     - 82
     - 31
   * - Saturated ring added
     - 62
     - 15
   * - Alcohol or phenol
     - 55
     - 19
   * - CF\ :sub:`3`
     - 47
     - 19
   * - Ring N (a heteroatom put into a core ring)
     - 44
     - 8
   * - Carboxylic acid
     - 27
     - 4
   * - Sulfonamide
     - 24
     - 9
   * - Sulfonyl
     - 18
     - 7
   * - Br
     - 13
     - 9
   * - Nitrile
     - 11
     - 8
   * - Ketone or aldehyde
     - 9
     - 4
   * - Nitro
     - 7
     - 5
   * - Phosphorus
     - 5
     - 1
   * - I
     - 4
     - 4
   * - Ester
     - 3
     - 3

Halogens, ethers, amides, amines and added rings are well represented. Esters, nitro
groups, iodine, ketones and phosphorus appear in few series, so predictions for new
substituents of those kinds rest on little training data.

Test Systems
------------

These systems test the model on series it has not been trained on. None of them enters
online training, and none of their iterative-flattening runs enters pretraining, so the
comparison with iterative flattening on them is a test on unseen data.

.. list-table::
   :header-rows: 1
   :widths: 24 17 11 7 19 22

   * - System
     - Environments
     - Sites × substituents
     - Ligands
     - Chemistry varied
     - Reference data
   * - 1,2,3-Trisubstituted and 1,3-disubstituted halo- and methylbenzenes
       :cite:`VilCerHay22`
     - solvent, vacuum
     - 9
     - 9
     - F, Cl, Br, I, methyl
     - experimental ΔG\ :sub:`hyd` in FreeSolv :cite:`DuaKyuLoe17`
   * - HIV-1 reverse transcriptase, indole NNRTIs :cite:`VilArmHay18, BowVilBro26`

       non-nucleoside inhibitor pocket of HIV-1 RT; PDB `4MFB <https://www.rcsb.org/structure/4MFB>`__
     - solvent, protein
     - 8 × 8 × 8
     - 512
     - F 6, Cl 3, CF\ :sub:`3` 3, nitriles 3, alcohols 3, ethers 3
     - experimental EC\ :sub:`50` for eight combinations
       :cite:`LeeGalFre13, LeeFreGal14`; MSλD ΔΔG\ :sub:`bind` :cite:`BowVilBro26`
   * - p38 MAP kinase in the protein :cite:`WanWuDen15`

       p38α mitogen-activated protein kinase; PDB `3FLY <https://www.rcsb.org/structure/3FLY>`__
     - protein
     - 16 × 12
     - 168
     - as for p38 above
     - experimental and FEP+ ΔG\ :sub:`bind` :cite:`WanWuDen15`; MSλD
       ΔΔG\ :sub:`bind` for all 192 ligands :cite:`HayCerAba24`
   * - Human neutrophil elastase (HNE) :cite:`GarKhoMiz24`

       a serine protease of neutrophils; PDB `5A8X <https://www.rcsb.org/structure/5A8X>`__
     - solvent, protein
     - 10
     - 10
     - amides 4, sulfonamides 2, amines 2, saturated rings 2
     - experimental IC\ :sub:`50` and ΔG\ :sub:`bind`, and MSλD ΔΔG\ :sub:`bind` in
       four protein and ligand force-field combinations :cite:`GarKhoMiz24`
   * - Proteinase 3 (PR3) :cite:`GarKhoMiz24`

       a neutrophil serine protease related to HNE; chain A of the tetramer; PDB `1FUJ <https://www.rcsb.org/structure/1FUJ>`__
     - protein (its solvent leg is HNE's: the same ligands)
     - 10
     - 10
     - as for HNE
     - as for HNE, but the IC\ :sub:`50` values were measured for five of the compounds
       only :cite:`GarKhoMiz24`

The indole NNRTIs share the indolizine series' substituents on a different scaffold, and
the p38 protein leg shares its ligands with the p38 solvent leg in training, so both test
a new core or a new environment for familiar substituents. The HNE and PR3 inhibitors
are the out-of-distribution test: a new scaffold, two new proteins, and sulfonamide and
amide chemistry that training covers only on other cores.

Structures of the test systems (p38 MAP kinase in the protein has the ligands of the
p38 figure above):

.. raw:: html

   <details><summary>1,2,3-Trisubstituted and 1,3-disubstituted halo- and methylbenzenes</summary>

.. figure:: _static/systems/substituted_benzenes_123.png
   :width: 100%
   :alt: 1,2,3-Trisubstituted and 1,3-disubstituted halo- and methylbenzenes: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>HIV-1 reverse transcriptase, indole NNRTIs</summary>

.. figure:: _static/systems/hivrt_indoles.png
   :width: 100%
   :alt: HIV-1 reverse transcriptase, indole NNRTIs: the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>

.. raw:: html

   <details><summary>Human neutrophil elastase and proteinase 3 (the same ligands)</summary>

.. figure:: _static/systems/hne_pr3.png
   :width: 100%
   :alt: Human neutrophil elastase and proteinase 3 (the same ligands): the core with its R positions, then each substituent as an R group

.. raw:: html

   </details>
