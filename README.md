# Explainability-driven band reduction for hyperspectral images

Code for *Explainability-Driven Dimensionality Reduction for Hyperspectral Imaging*
([arXiv:2509.02340](https://arxiv.org/abs/2509.02340)).

A classifier trained on all spectral bands is explained with a post-hoc method (LRP, RISE or SHAP). The band
relevances are scored with deletion and insertion tests, the most influential bands are selected, and the classifier
is retrained on those bands only. The experiments cover two datasets (Pavia University, Salinas), two architectures
(HSI-CNN, TRI-CNN) and three explanation methods.

This repository is the code that produced the paper's results, in one package with one command line.

## Install

Python 3.11 (tested with 3.11.8). The experiments need a CUDA GPU: on the full scenes they would take days on a CPU.
The tests (`pytest`) do not need a GPU. They check the models and band lists, and run every command on a tiny
synthetic scene with very short settings, which only shows that the pipeline works.

```bash
# PyTorch first, matching your CUDA version (see requirements.txt), e.g. CUDA 12.1:
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pytest          # about 5 minutes on a CPU
```

## Data

The scenes are not redistributed. Download them from the
[Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
page and place them as:

```
data/raw/PaviaU/PaviaU.mat              data/raw/PaviaU/PaviaU_gt.mat
data/raw/Salinas/Salinas_corrected.mat  data/raw/Salinas/Salinas_gt.mat
```

The train / test splits used in the paper are shipped in `splits/` as pixel positions and labels (no spectra).
`prepare` cuts the patches from the scenes at those positions and writes `data/processed/{model}_{dataset}.h5`.
`prepare` stops with an error if a label does not match the ground truth, which catches a wrong or modified scene
file.

## Running the experiments

Each step runs for one model (`hsicnn`, `tricnn`) and one dataset (`paviau`, `salinas`); explanation steps also take
a method (`lrp`, `rise`, `shap`). Results are written to `runs/{model}_{dataset}/`.

```bash
python main.py prepare  --model tricnn --dataset paviau
python main.py train    --model tricnn --dataset paviau                    # full-band models (5 seeds)
python main.py explain  --model tricnn --dataset paviau --method lrp       # relevance of every test sample
python main.py evaluate --model tricnn --dataset paviau --method lrp       # Average Drop, deletion/insertion
python main.py select   --model tricnn --dataset paviau --method lrp       # top 15, 30 and 50 bands
python main.py retrain  --model tricnn --dataset paviau --method lrp --use-paper-bands
python main.py tables                                                      # Tables 1 and 2 -> runs/tables/
```

| Result in the paper | Steps |
|---|---|
| Table 1 (Average Drop) | `prepare`, `train`, then `explain` and `evaluate` for each method; `tables` |
| Selected bands | `select` after `evaluate` (written to `runs/.../xai/{method}/selected_k{k}.json`) |
| Table 2 (accuracy) | `train`; `retrain --use-paper-bands` for each method; `tables` |

`band_lists/paper_bands.json` holds the band lists used in the paper (0-based band indices). `retrain
--use-paper-bands` trains on these lists; without the flag it trains on the lists `select` produced from your own
explanations, and `tables --derived-bands` reports those models.

`train` also trains the model that `explain` explains: for PaviaU a separate full-band model with per-position
normalisation (`runs/{model}_paviau/xai_model/`), for Salinas the full-band model of one seed.

Data are split into `train`, `test_split1` and `test_split2`. Explanations and their evaluation use `test_split1`;
all accuracies are measured on `test_split2`.

Other options: `--device cpu|cuda`, `--seeds`, `--max-samples N` (explain and evaluate only the first N test samples),
`--force` (retrain existing runs) and `--quick` (2 epochs, 64 samples, few masks and trials; for testing the pipeline
only).

### Seeds and run-to-run variation

* **Explanations.** LRP is deterministic. RISE draws its masks from a fixed seed. SHAP is a Monte Carlo estimate,
  so a rerun gives values that vary slightly; the seed is fixed so that reruns repeat.
* **Evaluation and band selection.** Each experiment's settings are listed in `xaiband/xai_settings.py`.
* **Training.** Training is seeded. On other hardware or library versions, results can vary slightly.

### Compute

HSI-CNN trains in minutes per seed on a laptop GPU. TRI-CNN is much larger (about 350 M parameters) and needs
several GB of GPU memory. RISE (5000 masks per sample) and SHAP (up to 30 trials per band and sample) are the
slowest steps; `--max-samples` limits them for a first look.

## Repository layout

```
main.py                  command line
xaiband/config.py        training settings per model and dataset
xaiband/xai_settings.py  explanation and evaluation settings per experiment
xaiband/data/            patch preparation from the scenes and data loading
xaiband/models/          HSI-CNN and TRI-CNN
xaiband/train.py         training and test accuracy
xaiband/explain/         LRP, RISE and SHAP
xaiband/evaluate/        Average Drop, deletion/insertion, band selection
xaiband/tables.py        Tables 1 and 2
splits/                  split indices of the paper
band_lists/              band lists of the paper
tools/export_splits.py   how splits/ was extracted from the paper's data files
```

## Architectures

* HSI-CNN: Luo et al., *HSI-CNN: A Novel Convolution Neural Network for Hyperspectral Image*, ICALIP 2018,
  doi:10.1109/ICALIP.2018.8455251.
* TRI-CNN: Alkhatib et al., *Tri-CNN: A Three Branch Model for Hyperspectral Image Classification*, Remote Sensing
  15(2):316, 2023.

## Citation

```bibtex
@article{haidar2025explainability,
  title   = {Explainability-Driven Dimensionality Reduction for Hyperspectral Imaging},
  author  = {Haidar, Salma and Oramas, Jos{\'e}},
  journal = {arXiv preprint arXiv:2509.02340},
  year    = {2025}
}
```
