"""Experiment configuration: one preset per (model, dataset) pair."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

MODELS = ("hsicnn", "tricnn")
DATASETS = ("paviau", "salinas")
METHODS = ("lrp", "rise", "shap")
SEEDS = [42, 1975, 2020, 1234, 5678]

RAW_FILES = {
    "paviau": dict(dir="PaviaU", cube="PaviaU.mat", cube_key="paviaU", gt="PaviaU_gt.mat", gt_key="paviaU_gt"),
    "salinas": dict(dir="Salinas", cube="Salinas_corrected.mat", cube_key="salinas_corrected",
                    gt="Salinas_gt.mat", gt_key="salinas_gt"),
}

# Training recipe per (model, dataset).
#   norm = "band":     mean/std per band, recomputed from X_train (after band selection when retraining).
#   norm = "position": the per-pixel-position mean/std stored with the patches (np.mean(X_train, axis=0)).
#   pil_transform:     ToPILImage() + ToTensor() applied to every normalised patch (HSI-CNN only).
_HSICNN = dict(ws=3, epochs=100, batch_size=128, optimizer="sgd", lr=0.01, momentum=0.9, weight_decay=5e-4,
               l2_weight=5e-5, step_size=50, gamma=0.9, dropout=0.0, norm="band", pil_transform=True)
_TRICNN = dict(epochs=100, optimizer="adam", lr=1e-3, momentum=0.0, weight_decay=0.0, l2_weight=0.0,
               dropout=0.3, pil_transform=False)
PRESETS = {
    # The explanations were computed on a separate model trained with per-position normalisation (31 Oct 2024),
    # not on a Table 2 model; xai_norm rebuilds that model (same data and recipe otherwise).
    ("hsicnn", "paviau"): dict(_HSICNN, xai_seed=1234, xai_norm="position"),
    # The Salinas explanations used the Table 2 model of seed 2020 (trained with per-band statistics), but fed it
    # patches normalised with the stored per-position statistics.
    ("hsicnn", "salinas"): dict(_HSICNN, xai_seed=2020, xai_input_norm="position"),
    # As for HSI-CNN PaviaU: the explanations used a separate model trained with per-position normalisation
    # (27 Nov 2024, seed 42), not a Table 2 model.
    ("tricnn", "paviau"): dict(_TRICNN, ws=13, batch_size=100, norm="band", xai_seed=42, xai_norm="position"),
    ("tricnn", "salinas"): dict(_TRICNN, ws=11, batch_size=128, norm="position", xai_seed=42),
}

# HSI-CNN first 3-D convolution (spectral kernel, spectral stride), read from the saved model summaries.
# Full band set: (24, 9). Reduced band sets: (3, 1), except the Salinas SHAP and RISE retrains, which used stride 3.
HSICNN_CONV1_FULL = (24, 9)
HSICNN_CONV1_SELECTED = {("paviau", "lrp"): (3, 1), ("paviau", "rise"): (3, 1), ("paviau", "shap"): (3, 1),
                         ("salinas", "lrp"): (3, 1), ("salinas", "rise"): (3, 3), ("salinas", "shap"): (3, 3)}

# TRI-CNN spectral kernel/stride of the spectral branch and of the spectral-spatial branch.
TRICNN_KERNELS_FULL = {"paviau": dict(spec_kernel=7, spec_stride=3, ss_kernel=3, ss_stride=3),
                       "salinas": dict(spec_kernel=24, spec_stride=6, ss_kernel=24, ss_stride=6)}
TRICNN_KERNELS_SELECTED = dict(spec_kernel=3, spec_stride=1, ss_kernel=3, ss_stride=1)


@dataclass
class ExperimentConfig:
    model: str
    dataset: str
    ws: int = 3
    # training
    epochs: int = 100
    batch_size: int = 128
    optimizer: str = "sgd"
    lr: float = 0.01
    momentum: float = 0.0
    weight_decay: float = 0.0
    l2_weight: float = 0.0
    step_size: int = 0
    gamma: float = 0.9
    dropout: float = 0.0
    norm: str = "band"
    pil_transform: bool = False
    seeds: list = field(default_factory=lambda: list(SEEDS))
    xai_seed: int = 42
    xai_norm: str = ""  # "" = explain the Table 2 model of seed xai_seed; otherwise train a separate model this way
    xai_input_norm: str = ""  # normalisation of the patches that are explained and evaluated; "" = the model's own
    # explanation
    max_samples: int = 0  # 0 = all of test_split1
    # io
    data_dir: str = "data"
    out_dir: str = "runs"
    device: str = "cuda"
    quick: bool = False

    @property
    def name(self) -> str:
        return f"{self.model}_{self.dataset}"

    @property
    def h5_path(self) -> Path:
        return Path(self.data_dir) / "processed" / f"{self.name}.h5"

    @property
    def raw_dir(self) -> Path:
        return Path(self.data_dir) / "raw" / RAW_FILES[self.dataset]["dir"]

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def model_dir(self, tag: str, seed: int) -> Path:
        return self.run_dir / tag / f"seed_{seed}"

    def xai_dir(self, method: str) -> Path:
        return self.run_dir / "xai" / method

    @property
    def xai_tag(self) -> str:
        return "xai_model" if self.xai_norm else "full"

    def xai_model_path(self) -> Path:
        return self.model_dir(self.xai_tag, self.xai_seed) / "model.pth"

    def xai_config(self) -> "ExperimentConfig":
        """Config of the explained model: same as this one, but with its own normalisation if it had one."""
        return replace(self, norm=self.xai_norm or self.norm, seeds=[self.xai_seed])

    def xai_input_config(self) -> "ExperimentConfig":
        """Config whose ``norm`` is the one used for the patches given to the explainers and the evaluation."""
        return replace(self.xai_config(), norm=self.xai_input_norm or self.xai_norm or self.norm)


def build_config(model: str, dataset: str, **overrides) -> ExperimentConfig:
    """Preset for (model, dataset) with CLI overrides (None values are ignored)."""
    cfg = ExperimentConfig(model=model, dataset=dataset, **PRESETS[(model, dataset)])
    valid = {f.name for f in fields(cfg)}
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None and k in valid})
    if cfg.quick:
        # Smoke test: the explained model is the one trained with the first seed given.
        cfg = replace(cfg, epochs=2, max_samples=cfg.max_samples or 64, xai_seed=cfg.seeds[0])
    return cfg
