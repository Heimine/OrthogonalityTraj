# Orthogonality of Generalization and Memorization Trajectories in Diffusion Models

Xiao Li*, Wendong Li*, Yi Ma, Peng Wang · *Equal contribution

[Paper](docs/paper.pdf) · [Project page source](docs/index.html)

This repository provides the EDM training and trajectory analysis scripts for the paper. DAO uses an early checkpoint to penalize motion toward the empirical denoiser. The code archive contains the scripts and these instructions. The paper and page are available in the full repository.

## Setup

Use a fresh checkout of [NVIDIA EDM](https://github.com/NVlabs/edm) and follow its environment and dataset preparation instructions. From this repository, run

```bash
git clone https://github.com/NVlabs/edm.git
cp train.py learning_dynamic.py edm/
cp loss.py edm/training/
cd edm
mkdir -p learning_dynamic
```

We also make one change to `training/dataset.py` for deterministic subset selection. We replace

```python
np.random.RandomState(random_seed % (1 << 31)).shuffle(self._raw_idx)
self._raw_idx = np.sort(self._raw_idx[:max_size])
```

with

```python
self._raw_idx = np.sort(self._raw_idx[:max_size])
```

This ensures the baseline, DAO and analysis scripts use the same first N examples. Use the same dataset ZIP across runs.

## Reproducing the Orthogonal Training Trajectory

First, train EDM on a subset of the training data. E.g, for CIFAR-10 with 2,048 training samples:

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

Set `RUN_DIR` and `FULL_REF` to the run directory and full-data checkpoint. After training, use `learning_dynamic.py` to record and visualize the training trajectory:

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

For trajectory analysis use a matching full-data EDM checkpoint, e.g. `edm-cifar10-32x32-uncond-vp.pkl`. Replace the example paths with your own.

## Training with DAO

DAO uses an early checkpoint from the subset-trained baseline as the reference population model. So first train the baseline model on the same subset:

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

Next, one will need to evaluate the saved checkpoints, either using the generation and evaluation scripts provided by EDM or by computing the held-out loss, and select the best early checkpoint before overfitting as the DAO reference model.

Set `DAO_REF` to the selected early checkpoint path and train a fresh model with DAO.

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

The resulting models can be evaluated using the sampling and FID scripts from the EDM repository or by following Appendix D.2.4 of the paper to calculate final memorization ratio.

## Attribution

The modified EDM files retain NVIDIA's [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) notices. Changes include subset selection options, DAO training and the directional loss.

## Licensing

The original trajectory analysis script, README text and project page source use [MIT + NO CLAUDE](docs/licenses/MITNC-1.0.txt). The modified NVIDIA EDM scripts use [CC BY-NC-SA 4.0](docs/licenses/CC-BY-NC-SA-4.0.txt). See [LICENSE](LICENSE) for the scope and exclusions.
