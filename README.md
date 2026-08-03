# PLF for Out-of-Distribution Detection

This repository implements **Piecewise Linear Feature Shaping (PLF)** on top of the [OpenOOD](https://github.com/Jingkang50/OpenOOD) codebase. PLF is a post-hoc OOD detection method: it keeps a pretrained classifier fixed, transforms its penultimate-layer features with a piecewise-linear function, and uses the resulting logits to compute an OOD confidence score.

The PLF hyperparameters are selected with Bayesian optimization on an ID/OOD validation dataset. The optimized configuration is then evaluated using the standard OpenOOD pipeline.

## Repository layout

The main PLF components are:

```text
configs/postprocessors/plf.yml
    PLF default hyperparameters, Bayesian-optimization search ranges,
    and optimization settings

openood/postprocessors/plf_postprocessor.py
    PLF feature-transformation and OOD-scoring implementation

openood/networks/plf_net.py
    PLF network wrapper for extracting and transforming penultimate-layer
    features before passing them through the pretrained classifier head

scripts/ood/plf/
    Example scripts for PLF hyperparameter tuning and evaluation

scripts/eval_ood.py
    OpenOOD evaluation entry point, extended with Bayesian optimization
    for PLF hyperparameter selection
```

## Installation

### 1. Create the environment

Create and activate the environment by following [`install_openood.md`](install_openood.md). Then install this repository in editable mode from its root:

```bash
python -m pip install -U pip setuptools wheel

pip install git+https://github.com/Jingkang50/OpenOOD
pip install libmr

python -m pip install "numpy<2.0"
python -m pip install statsmodels
pip install timm
pip install foolbox
python -m pip install scikit-optimize
```


## Dataset preparation

Prepare the standard ID and OOD datasets by following the [OpenOOD Get Started guide](https://github.com/Jingkang50/OpenOOD/wiki/0.-Get-Started).


### Covariate-shift evaluation with BROAD

The covariate-shift datasets used in this project are prepared with [ServiceNow/BROAD](https://github.com/ServiceNow/broad). Follow the BROAD repository's instructions to download and construct the required benchmark subsets.

## Pretrained classifiers

This project uses the pretrained checkpoints provided by OpenOOD:

- CIFAR-10 [[Google Drive]](https://drive.google.com/file/d/1byGeYxM_PlLjT72wZsMQvP6popJeWBgt/view?usp=drive_link): ResNet-18 classifiers trained with cross-entropy loss from 3 training runs.
- CIFAR-100 [[Google Drive]](https://drive.google.com/file/d/1s-1oNrRtmA0pGefxXJOUVRYpaoAML0C-/view?usp=drive_link): ResNet-18 classifiers trained with cross-entropy loss from 3 training runs.
- ImageNet-200 [[Google Drive]](https://drive.google.com/file/d/1ddVmwc8zmzSjdLUO84EuV4Gz1c7vhIAs/view?usp=drive_link): ResNet-18 classifiers trained with cross-entropy loss from 3 training runs.
- ImageNet-1K [[Google Drive]](https://drive.google.com/file/d/15PdDMNRfnJ7f2oxW6lI-Ge4QJJH3Z0Fy/view?usp=drive_link): ResNet-50

Our codebase accesses the datasets from `./data/` and pretrained models from `./results/checkpoints/` by default.
```
├── ...
├── data
│   ├── benchmark_imglist
│   ├── images_classic
│   └── images_largescale
├── openood
├── results
│   ├── checkpoints
│   └── ...
├── scripts
├── main.py
├── ...
```

## PLF method

## Configuration

PLF is configured in:

```text
configs/postprocessors/plf.yml
```

The configuration contains:

- default PLF hyperparameters;
- Bayesian-optimization search ranges;
- number of initial random evaluations;
- number of Bayesian-optimization evaluations;
- candidate batch size; and
- acquisition function.

The search parameters must be listed or read in this exact order:

```text
y_start, y_end, delta_y, q1, u, m1, m2
```

## Bayesian optimization

PLF uses [`scikit-optimize`](https://scikit-optimize.github.io/) with a Gaussian-process surrogate. The procedure is:

1. Run the frozen classifier once and cache the ID and OOD validation features.
2. Evaluate the initial randomly selected hyperparameter configurations.
3. Fit and update the Gaussian-process surrogate.
4. Propose new configurations with the configured acquisition function.
5. Select the configuration with the highest validation AUROC.
6. Apply that configuration during final OOD evaluation.


## Running PLF

Example scripts are provided under:

```text
scripts/ood/plf/
```

Run a script from the repository root, for example:

```bash
bash scripts/ood/plf/<script-name>.sh
```

Sample bash scripts

```bash
python scripts/eval_ood.py \
    --id-data imagenet200 \
    --root outputs/plf/imagenet200_resnet18_224x224_base_e90_lr0.1_default \
    --postprocessor plf \
    --save-score \
    --save-csv
```

## PLF Results
All PLF checkpoints and experimental results reported in the paper are saved under:
OpenOOD/plf_results/


## Acknowledgements

This implementation builds on:

- [OpenOOD](https://github.com/Jingkang50/OpenOOD) for OOD datasets, pretrained classifiers, evaluation pipelines, and metrics;
- [BROAD](https://github.com/ServiceNow/broad) for broad OOD and covariate-shift dataset preparation; and
