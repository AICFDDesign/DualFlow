# DualFlow

Code release for DualFlow, a regime-aware discrete latent autoregressive framework for parametric fluid prediction.

## 1. Structure

- `D_ICOL/`: discrete in-context operator learning experiments for parameter-dense Vorticity and Wave tasks.
- `STF_BCViT/`: spatio-temporal factorized block-causal ViT experiments for long-horizon TRL, flapping-airfoil and MHD tasks.
- `Data/README.md`: dataset availability and local data placement notes.
- `requirements.txt`: core Python dependencies for Python 3.10.

## 2. Data

The full datasets are not included in this repository. See `Data/README.md` for dataset sources and expected local organization.

External dataset sources:

1. Zebra Vorticity and Wave datasets: [LouisSerrano/zebra](https://github.com/LouisSerrano/zebra)
2. The Well TRL and MHD datasets: [PolymathicAI/the_well](https://github.com/PolymathicAI/the_well)
3. Flapping-airfoil dataset: [Zenodo dataset](https://doi.org/10.5281/zenodo.20795773)

Each experiment folder has a `dataset/` directory for local data files. Place the relevant downloaded or generated data there before running training, tokenization or inference scripts.

## 3. Installation

```bash
conda create -n DualFlow python=3.10
conda activate DualFlow
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA driver if the default wheel is not suitable for your system.

## 4. Run Model

DualFlow uses a two-stage pipeline. The first stage trains a VQGAN tokenizer that maps continuous flow fields into discrete latent tokens. The second stage trains a token predictor, either D-ICOL or STF-BCViT, to autoregressively predict future latent tokens.

The following example uses the flapping-airfoil setting with STF-BCViT.

1. Place the flapping-airfoil data in the local dataset folder:

```text
STF_BCViT/Flapping/dataset/
```

2. Train the VQGAN tokenizer:

```bash
cd STF_BCViT/Flapping
python train_ddp_vqgan.py
```

3. Tokenize the flow snapshots with the trained VQGAN. Before running this step, edit `tokenizer.py` and set `log_dir` and `pth_file` to the VQGAN output directory and checkpoint file produced in step 2.

```bash
python tokenizer.py
```

This generates tokenized data under:

```text
STF_BCViT/Flapping/dataset/tokenized_data/
```

4. Train the STF-BCViT token predictor:

```bash
python train_ddp_vit.py
```

5. Run inference. Before running this step, edit `infer_vit.py` and set the ViT and VQGAN checkpoint paths, including `log_dir`, `log_dir_vqgan`, `pth_file` and `pth_dir_vqgan`.

```bash
python infer_vit.py
```

The other experiment folders follow the same pattern: train the tokenizer, tokenize the dataset, then train and evaluate the corresponding token predictor.

## 5. Acknowledgements
We acknowledge the following repositories:
1. Transformer implementation from Hugging Face: [huggingface/transformers](https://github.com/huggingface/transformers)
2. VQGAN implementation reference: [CompVis/taming-transformers](https://github.com/CompVis/taming-transformers)
3. Zebra dataset and baseline protocol: [LouisSerrano/zebra](https://github.com/LouisSerrano/zebra)
4. The Well benchmark: [PolymathicAI/the_well](https://github.com/PolymathicAI/the_well)
5. Gen4Turbulence: [vivekoommen/Gen4Turbulence](https://github.com/vivekoommen/Gen4Turbulence)

