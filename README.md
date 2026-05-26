# Symmetries in PAC-Bayes Learning

## Overview

This repository accompanies the paper **“Symmetries in PAC-Bayes Learning”**, which investigates how incorporating group symmetries into neural network architectures can tighten PAC-Bayes generalization bounds. Specifically, we show that equivariant models achieve smaller Kullback–Leibler (KL) divergences between posterior and prior distributions by respecting underlying symmetries in the data, thereby yielding sharper McAllester-style PAC-Bayes bounds.

Our experiments include:

- a simple sanitized toy regression experiment,
- **Rotated MNIST**,
- **Rotated + Translated MNIST**,
- **Rotated CIFAR10**,
- **Rotated + Translated CIFAR100**,
- **Rotated ModelNet10**,
- **Scaled ModelNet10**, and
- **Lorentz-Transformed Top Tagging**.

For each dataset, we compare:

- a **Baseline Network**, and
- an **Equivariant CNN (G-CNN)**.

Across all experiments, the equivariant models consistently exhibit smaller KL divergences, supporting the theoretical claim that respecting symmetries leads to tighter PAC-Bayes bounds.

---

## Repository Structure

The repository is organized as follows:

```
Symmetries_in_PAC_Bayes/
├── create_data/
│   ├── dataset.py              # dataset utilities
│   ├── generators.py           # dataset transformation generation
│   ├── transforms.py           # transformation definitions
│   └── visualize               # visualization utilities for toy datasets
├── models/
│   ├── models_cifar.py
│   ├── models_cifar100.py
│   ├── models_mnist.py
│   ├── models_modelnet.py
│   └── models_top_tagging.py
├── toy_linear_regression             # toy regression experiment
│   ├── experiment.py
├── training/
│   ├── evaluate.py
│   ├── train_model.py          # posterior trainig
│   └── train_prior.py          # prior training
├── utils/
│   ├── evaluate.py
│   ├── pacbayes_utils.py
│   ├── params.py
│   └── prior_posterior.py
├── main.py                 
├── README.md
├── run_datset.py
├── run_plot.py  # train equivariant CNN
└── run_training.py
```

---

## Experimental Design

### Datasets and Splits

Each transformed dataset is partitioned into four independent subsets:

* **train**: model training
* **val**: choosing the best model
* **prior**: used to fit a data-dependent Gaussian prior
* **test**: final evaluation and PAC-Bayes bound estimation

The script `run_datset.py` creates these splits and stores them as `.pt` tensors.

---

### Priors and Posteriors

* **Prior**: A *data-dependent isotropic Gaussian prior* is learned using the held-out *prior set*.
  The mean $\mu_P$ is obtained from a model trained solely on the prior set.
  The prior variance $\sigma_P$ is fixed to 0.05, which yielded stable performances across all experiments.

* **Posterior**: The posterior is modeled as an isotropic Gaussian with mean $\mu_Q$ and variance $\sigma_Q^2$, optimized by minimizing the McAllester PAC-Bayes objective.

The KL divergence $D_{\mathrm{KL}}(Q | P)$ is computed analytically for isotropic Gaussians.

---

### PAC-Bayes Bound (McAllester)

We employ the **McAllester PAC-Bayes bound**:

$$
    Q[R] \le Q[\hat{R}_S] + \sqrt{\frac{D*{\mathrm{KL}}(Q|P) + \ln\frac{2\sqrt{n}}{\delta}}{2(n - 1)}}
$$

where

* $\hat{R}_S(Q)$ denotes the empirical Gibbs risk estimated via Monte Carlo sampling,
* $n$ is the number of test examples,
* $\delta$ is the confidence parameter (set to 0.05)).

The experiments demonstrate that for the same dataset and architecture depth, the equivariant model yields a smaller KL term and a tighter bound.

---

## Reproducing the Experiment

The main experiments report for both the baseline and the equivariant model:
* the KL divergence between posterior and prior,
* the McAllester PAC-Bayes bound,
* the complexity term in McAllester's bound,
* the approximated test risk under the posterior.

To reproduce the complete experimental pipeline, run:

```bash
python main.py
```

This executes the following steps:

1. **Dataset generation** (`run_dataset.py`)

   Loads the datasets and applies the corresponding symmetry transformations.

2. **Model training** (`run_training.py`)

   Trains both the prior and posterior distributions.

3. **Evaluation and plotting** (`run_plot.py`)

   Estimates the Gibbs risk, computes PAC-Bayes bounds, and visualizes the results.

Each step can also be executed independently. Once the transformed datasets have been generated, they do not need to be recreated for subsequent runs.

## Dependencies

This project uses only standard scientific Python libraries:

* Python ≥ 3.10
* PyTorch ≥ 2.0
* torchvision
* e2cnn
* e3nn
* trimesh
* tqdm
* numpy
* matplotlib

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Key Results

Across datasets, the equivariant posteriors consistently match or outperform the baseline models in terms of risk. In particular, substantial improvements are observed on datasets such as CIFAR10 and ModelNet, while on CIFAR100 the performance gap is comparatively small. This suggests that, in some settings, the non-symmetric baseline may already learn approximate symmetries from the data, thereby reducing the practical advantage of explicitly enforcing equivariance at the level of predictive performance.

More importantly, from the perspective of PAC-Bayesian generalization theory, the symmetric posteriors consistently achieve smaller generalization bounds. This reduction is driven primarily by a decrease in the KL divergence term, exactly as predicted by our theoretical analysis.

---

## Citation

If you use this repository in your research, please cite:

```bibtex
@inproceedings{beck2025symmetriespacbayesianlearning,
  title     = {Symmetries in PAC-Bayes Learning},
  author    = {Armin Beck and Peter Ochs},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```


---

## License

This repository is released for academic research purposes only.

All random seeds are fixed to support reproducibility.