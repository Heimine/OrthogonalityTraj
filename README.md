# Orthogonality of Generalization and Memorization Trajectories in Diffusion Models

[Xiao Li](https://heimine.github.io/)<sup>&#42;</sup>, [Wendong Li](https://scholar.google.se/citations?user=Cj34UPEAAAAJ&hl=en)<sup>&#42;</sup>, [Yi Ma](https://people.eecs.berkeley.edu/~yima/), [Peng Wang](https://peng8wang.github.io/)

arXiv (forthcoming) · [OpenReview](https://openreview.net/forum?id=PGFldvKUqS) · [Project page](https://heimine.github.io/OrthogonalityTraj/)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

## Official implementation of the ICLR 2027 paper

![The denoiser first approaches the population solution, then turns toward the empirical solution as memorization emerges.](docs/demo_updated.png)

**Abstract.** *Diffusion models trained on limited data often generalize early in training and progressively memorize the training set. We characterize this transition through the geometry of denoiser outputs. We decompose the denoiser’s displacement along population and empirical directions that are orthogonal in expectation. Across synthetic and real-world datasets, the trajectory first approaches the population Bayes-optimal denoiser, then makes a sharp, nearly orthogonal turn toward the empirical Bayes-optimal denoiser as memorization emerges. An analysis of the output-space training kernel reveals substantially faster learning along the population direction. Motivated by this separation, we propose Direction-Aware Orthogonal (DAO) regularization, which selectively penalizes movement along the estimated empirical direction. Across four limited-data settings, DAO reduces final memorization by more than 90% relative to standard training and improves the best FID in every setting.*

## Setup

Follow the [NVIDIA EDM instructions](https://github.com/NVlabs/edm) to set up the environment and prepare the dataset. From the root of this repository, copy the training and analysis scripts into a fresh EDM checkout.

```bash
git clone https://github.com/NVlabs/edm.git
cp train.py learning_dynamic.py edm/
cp loss.py edm/training/
cd edm
mkdir -p learning_dynamic
```

The baseline, DAO, and trajectory analysis must use the same training subset. To select the first `max_size` examples consistently, remove the shuffle in `training/dataset.py` and retain the indexing step.

```diff
- np.random.RandomState(random_seed % (1 << 31)).shuffle(self._raw_idx)
  self._raw_idx = np.sort(self._raw_idx[:max_size])
```

## Reproducing the training trajectory

Train an unconditional EDM on 2,048 CIFAR-10 images.

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs \
    --data=datasets/cifar10-32x32.zip \
    --cond=0 --arch=ddpmpp \
    --precond edm \
    --tick 10 --snap 10 \
    --duration 50 --batch 512 --seed 0 \
    --max_size 2048
```

Set `RUN_DIR` to the training run directory and `FULL_REF` to an EDM checkpoint trained on the full dataset, such as `edm-cifar10-32x32-uncond-vp.pkl`. The analysis uses this checkpoint to approximate the population denoiser.

```bash
python learning_dynamic.py \
    --run-dir="$RUN_DIR" \
    --data-zip=datasets/cifar10-32x32.zip \
    --ref-pkl="$FULL_REF" \
    --sigma=0.3 \
    --n-probe=2048 \
    --size-num=2048 \
    --n-heldout=2048 \
    --out=learning_dynamic/trajectory_cifar10_sigma_p3.npz
```

The script saves the trajectory coordinates and held-out loss to an NPZ file and plots the results.

## Training with DAO

DAO uses a frozen early checkpoint from the same training subset as its population reference. Below is an example of baseline training.

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs \
    --data=datasets/cifar10-32x32.zip \
    --cond=0 --arch=ddpmpp \
    --precond edm \
    --tick 10 --snap 10 \
    --duration 30 --batch 512 --seed 0 \
    --max_size 2048
```

Select an early checkpoint before overfitting using FID or held-out denoising loss. Set `DAO_REF` to its path and train a new model from scratch with DAO.

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs \
    --data=datasets/cifar10-32x32.zip \
    --cond=0 --arch=ddpmpp \
    --precond pen_edm --dao-ref="$DAO_REF" \
    --tick 10 --snap 10 \
    --duration 30 --batch 512 --seed 0 \
    --max_size 2048
```

Use the EDM sampling and evaluation scripts to compute FID. For the final memorization ratio, follow the evaluation protocol in the paper’s appendix.

## Citation

If you find this work useful, please cite our paper.

```bibtex
@inproceedings{li2026orthogonality,
  title = {Orthogonality of Generalization and Memorization Trajectories in Diffusion Models},
  author = {Li, Xiao and Li, Wendong and Ma, Yi and Wang, Peng},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
}
```

## Licensing

Licensed under [MITNC-1.0](LICENSE) · EDM adaptations retain CC BY-NC-SA 4.0.
