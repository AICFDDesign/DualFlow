Data availability
=================

This repository does not include the full training and evaluation datasets.
The data sources follow the Data availability statement in the manuscript:

1. Flapping-airfoil dataset
   The flapping-airfoil dataset generated for this study is openly available in Zenodo:
   [Zenodo dataset](https://doi.org/10.5281/zenodo.20795773)

2. Vorticity and Wave datasets
   The Vorticity and Wave datasets follow the public data release and evaluation protocol of Zebra:
   [LouisSerrano/zebra](https://github.com/LouisSerrano/zebra)

3. Turbulent radiative layer and magnetohydrodynamics datasets
   The turbulent radiative layer and magnetohydrodynamics datasets are available through The Well benchmark:
   [PolymathicAI/the_well](https://github.com/PolymathicAI/the_well)

Expected local organization
---------------------------
Each experiment folder contains a `dataset/` directory for local data files. Place downloaded or generated
data in the corresponding dataset folder before running the scripts:

- `D_ICOL/Vorticity/dataset/`
- `D_ICOL/Wave/dataset/`
- `STF_BCViT/Flapping/dataset/`
- `STF_BCViT/TRL/dataset/`
- `STF_BCViT/MHD/dataset/`

The configuration files may need to be adjusted to match your local file names. Tokenized files are generated
by the tokenizer scripts and are not included in this repository.
