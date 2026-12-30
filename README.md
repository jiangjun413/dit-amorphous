# Data deposit — diffusion-generated amorphous oxides

**Version 1.5** accompanies the second revision of the manuscript. It adds a licence for
the data and the trained models (CC BY 4.0); nothing else changed. Version 1.4 made the
checkpoints of `dit2/` loadable without a GPU, added four small tables (see below) and
corrected this README; no earlier data file changed. Version 1.3 added the test of
generated cells relaxed with a machine-learning potential, version 1.2 the data of the
other new tests and the corrections to v1.1.

This repository holds the **primary result artefacts** behind the manuscript:
the trained model checkpoints, the generated configurations, the reference and
calibration energies, the structural-verification output, and the training-loss
curves. The generation code is in `dit2/`; the training code is not part of this
deposit.

Artefacts are identified below by the manuscript's float and section *labels*
rather than by number, because numbering shifts between revisions.

## Corrections to v1.1

- **Generator checkpoint.** v1.1 described `production_generator_g2_min1_full_ema.pt`
  as the generator behind every reported configuration. It is a later checkpoint of
  the same training run, not the one used for the search, the a-GeO₂ cells or the
  validity scan. The checkpoint that made those is now deposited as `production_generator_g2_min1_final_ema.pt`; the other file is kept
  under the name `later_checkpoint_g2_min1_full_ema.pt`. The multilayers and the
  doping series came from a third, earlier model, now also deposited.
- **Calibration energies.** The v1.1 file `conditioning_calibration_scan6.csv` was
  described as DFT. Its energies are a MACE pre-screen. The DFT single points that
  the manuscript uses are now in `energies/geo2_calibration_dft.csv`; the old file is
  kept as `energies/calibration_mace_prescreen_scan6.csv`. The manuscript used the
  DFT values, so none of its numbers change.
- **Amorphous GeO₂ reference.** The v1.1 table `energies/ENERGY_REFERENCES.md` listed a
  heated α-quartz frame (−6.4141 eV/atom) as the lowest amorphous GeO₂. It is a crystal;
  the correct value is −6.3633 eV/atom.

## `checkpoints/`

| file | role | parameters | loads with |
|---|---|---|---|
| `production_generator_g2_min1_final_ema.pt` | the production generator: search (`sec:explore`), a-GeO₂ cells and size series (`sec:genverify`), validity and conditioning of eight systems | 595,376 | `dit2/` |
| `early_model_graphite_9_sigmaloss_ema.pt` | the early model (1,652 training configurations): multilayers and (Ti,Ge)O₂ doping series of `sec:versatility` | 593,392 | `dit2.legacy.load_legacy` |
| `sparse_corpus_g6_lite_840k_ema.pt` | the 1,781-configuration data-requirement test (`tab:liteverify`) | 606,584 | `dit6` |
| `best_geo2_calibration_g6_edm_ema.pt` | the best a-GeO₂ calibration (`fig:geo2calib`a) | 606,584 | `dit6` |
| `checkpoint_run_4040k_ema.pt` | final checkpoint of the single run followed in `tab:checkpoints` | 625,669 | `dit6` |
| `later_checkpoint_g2_min1_full_ema.pt` | later checkpoint of the production run; not used for reported structures | 595,376 | `dit2/` |

Frozen EMA weights. Parameter counts are
measured from the files, not declared: they differ because the species
embedding scales with the number of chemical species in each run's corpus at
otherwise identical architecture.

Each file is a **pickled model object**, not a bare `state_dict`, so
`torch.load` needs the package that wrote it on `sys.path`. For the production
generator that package is `dit2/`, deposited here, so it loads directly:

```python
import sys; sys.path.insert(0, ".")
from dit2.compat import load_model_raw
model = load_model_raw("checkpoints/production_generator_g2_min1_final_ema.pt")   # CPU or GPU machine
```

A plain `torch.load` works only where CUDA is available, because the file contains
compiled e3nn code. The early model loads with `dit2.legacy.load_legacy`.

The three `dit6` files were written by a sibling package that is not deposited,
and `torch.load` on them raises `ModuleNotFoundError: No module named 'dit6'`.
They are deposited so the weights behind those results are archived and
checkable against `MANIFEST.tsv`; request that loader from the corresponding
author.

## `structures/`

VASP POSCAR format, as generated (not relaxed) unless stated; the `.extxyz` files hold
several cells with name and energies (eV/atom) in each header.

| file | role |
|---|---|
| `record_a-ZrTaO_Ta40Zr40O180_CONTCAR.vasp` | the lowest-energy generated structure of `sec:explore`, −9.57126 eV/atom, DFT-relaxed at fixed cell, ρ = 6.500 g cm⁻³ |
| `generated_GeO2_3000atom.vasp` | the a-GeO₂ partial RDFs of `sec:rdf` |
| `generated_TiGeO_1008atom.vasp` | the six Ti–Ge–O partial RDFs of `sec:rdf` |
| `generated_interface_SiO2_TiGeO2_480atom.vasp` | the interface of `fig:interface` |
| `generated_multilayer_4layer_36000atom.vasp` | the four-layer, three-oxide stack of `fig:interface` |
| `generated_bilayer_138345atom.vasp` | the largest multilayer of `fig:interface` |
| `generated_HfO2_27pct_SiO2_9999atom.vasp` | the mixed Hf–Si–O cell of `sec:versatility` |
| `generated_GeO2_99999atom.vasp` | the largest a-GeO₂ cell of the size series |
| `search_relaxed_202.extxyz` | the 202 DFT-relaxed cells of the search; `force_converged` marks the 90 that reached 0.05 eV/Å |
| `meltquench_ZrTaO_relaxed_20.extxyz` | the 20 UMA melt-quench cells after DFT relaxation |
| `doping_series_generated_110.extxyz`, `doping_series_relaxed_110.extxyz` | the (Ti,Ge)O₂ doping series before and after DFT relaxation |

## `energies/`

- `ENERGY_REFERENCES.md` — the per-family relaxed-crystal energy and
  lowest-known amorphous energy that define the two references of
  `sec:assistedopt`. Excess energy is measured against these throughout.
- `geo2_calibration_dft.csv` — 1,427 DFT single points (1,019 of them for the seven checkpoints of the manuscript) behind `fig:geo2calib` and
  `tab:checkpoints`: requested and achieved excess energy (above −6.35267 eV/atom),
  repeat, minimum interatomic distance and validity. The manuscript counts seven
  checkpoints (1,020 cells, one without a DFT energy) plus the two sparse-corpus checkpoints `g6_lite` and
  `g6_lite_840k`.
- `calibration_mace_prescreen_scan6.csv` — the MACE pre-screen of the same cells; not
  used in the manuscript.
- `density_energy_map.txt` — 193,206 configurations as
  `density, energy/atom, atom count, per-element counts`; the (ρ, E) coverage
  map of `sec:versatility`.

## `revision2/` — data of the second revision

| folder | content |
|---|---|
| `random_start/` | validity of 1,600 random starting cells (`tab:S6`) |
| `validity/` | the 49,600-cell validity scan (`tab:S3`), gzipped CSV; `checkpoints.csv` gives the number of each checkpoint in Supplementary Fig. S2 |
| `energy_test_8_systems/` | the 118 cells of the eight-system energy test (`sec:conditioning`), made with an earlier checkpoint of the production run (not deposited); `failure` marks the 15 cells excluded from the fits |
| `independent_loss/` | losses of 17 models on independent configurations (`tab:S7`); `membership.csv` gives the training set of each model |
| `search/` | single-point energies of the 14,445 screened cells and the relaxation table of the 202 relaxed ones (111 come from the screen; the other 91, with names starting `rc_` or `rg_` after the round prefix, from earlier generation rounds) |
| `uma_screen/` | UMA and DFT single points of the 1,858 Zr–Ta–O cells; UMA relaxations of the 40 relaxed ones |
| `melt_quench/` | energies of the melt-quench baseline |
| `generated_plus_potential/` | Ta40Zr40O180 relaxed with UMA (uma-s-1p1, `omat` task, FIRE, fixed cell, 0.02 eV/Å, no DFT relaxation): 40 generated cells drawn at random from the 586 at 6.45–6.55 g cm⁻³ with a requested excess energy up to 0.05 eV/atom; 16 random starting cells; and the UMA energies of the 20 melt-quench cells. Relaxation times depend on the GPU and exclude generation |
| `crystallinity/` | long-range order of crystals, references and all reported relaxed structures; `long_range_order_reference_minima.csv`: the five amorphous reference minima taken from training data |
| `pbe_plus_u/` | PBE and PBE+U energies and moments (Supplementary Note 5) |
| `doping/` | requested and DFT energies per composition; relaxation of the 110 cells |
| `elastic/` | UMA moduli of generated and melt-quench cells, DFT moduli of the doping series, and UMA against DFT for 365 cells. `dft_doping_series.csv` holds medians over all cells, `dft_doping_cells_32.csv` the single cells with the flag of the eight excluded from the medians in the text. In `uma_moduli_cells.csv` the manuscript excludes the 7 tensors with an asymmetry above 0.1; `flagged` is a stricter internal mark |

Energies are in eV (per atom unless a column says otherwise), lengths in Å, moduli in GPa.

## `training_loss/`

One CSV per backbone — `graphite.csv`, `uvu.csv`, `dual_cutoff.csv` — each 431
epochs of `epoch, train_mse_online, train_mse_eval, valid_mse, valid_mse_ema,
epoch_seconds`, extracted from the run logs of the three-backbone comparison.
These are the curves plotted in the training-loss figure. Best validation loss
is 0.0743 at epoch 281 (graphite), 0.0794 at epoch 361 (UVU) and 0.0675 at
epoch 423 (dual-cutoff), which is how these three runs were identified among
the archived logs.

## `verification/lite_verify_20260819/`

The structural-verification campaign for the sparse-corpus model
(`tab:liteverify`): partial RDFs and coordination-number histograms for
generated cells and their DFT references, computed through one code path for
both sides. `analysis/*.npz` holds the raw g(r) arrays and CN histograms;
`results.csv` is the machine-readable summary; `tables.md` and `RESULTS.md` are
the campaign's own write-ups; `refs.json` records which DFT calculation each
reference came from.

## `dit2/` — generation code

The generation path of the DiT package: the network definition, the checkpoint
loader, the sampler, the neighbour-list and structure builders, and the
RDF/coordination analysis. 21 modules, no training code. This is what is needed
to load the deposited production checkpoint and to generate and analyse
configurations with it.

```
dit2/model/        network definition (graphite backbone, convolutions,
                   embeddings, EMA wrapper) -- required to unpickle a checkpoint
dit2/generation/   sampler (core), neighbour lists, structure construction,
                   RDF/CN analysis, interfaces, multi-GPU, config search, TLS
dit2/compat.py     checkpoint-compatibility patches and the model loader
dit2/legacy.py     loader for the early model (new in v1.2)
dit2/constants.py  element tables and cutoffs
dit2/config.py     configuration parsing
dit2/utils/        physics helpers
```

Dependencies and the versions this was verified with are in
`requirements-generation.txt`. Conditioned generation additionally requires the
per-chemistry energy floor of the checkpoint's own training corpus, which is an
input the caller supplies, not a property of the weights.

Verified after assembling this subset, with only these modules on
`sys.path`: it imports, it loads the production checkpoint (595,376
parameters), and its analysis code run on `structures/generated_GeO2_3000atom.vasp`
returns an O--O first peak at 2.851 Å, Ge--Ge at 3.181 Å, Ge--O at 1.751 Å (one
histogram bin from the 1.770 Å reported), and four-fold Ge coordination.

Not deposited: the training pipeline, the dataset and graph-building code, the
distributed-training layer and the Streamlit user interface. Those are
available from the corresponding author on reasonable request.

## Licence and citation

| part | licence |
|---|---|
| code: `dit2/`, `requirements-generation.txt` | **MIT** (`LICENSE`) |
| data and trained models: `checkpoints/`, `structures/`, `energies/`, `training_loss/`, `verification/`, `revision2/` | **CC BY 4.0** (`LICENSE-DATA`) |

You may use, change and share the data and the models, also commercially, if you
credit the authors, link to the licence and say what you changed.

Please cite the manuscript when you use anything from this repository:

> J. Jiang, I. Berry, J. N. Fry and H.-P. Cheng, *A generative model as a queryable
> database of amorphous oxides and beyond*, submitted (2026).

Some tables contain energies, structures or moduli computed with the UMA potential
(`uma-s-1p1`, arXiv:2506.23971). The potential itself is not part of this repository
and has its own licence.

## Provenance and integrity

`MANIFEST.tsv` lists every deposited file with its size and SHA-256. Absolute
source paths, account names and compute-node names have been removed from the
provenance fields; reference paths in `refs.json` and `results.csv` are
rewritten relative to `<dft-archive>/`, keeping the identity of each
calculation without the archive's internal layout.

## What is not here

- **The training code.** The generation path is in `dit2/`; the training
  pipeline, the dataset and graph-building code, the distributed-training layer
  and the Streamlit interface are not deposited.
- **DFT input and output files**, including the licensed VASP pseudopotentials.
- **The raw DFT electronic-structure output** the training set was derived from
  (92,721 `vasprun.xml` decks, well over 100 GB). Available from the
  corresponding author on reasonable request.
- **The derived training and validation trajectories.** Not in this deposit.
