import json
from pathlib import Path

import numpy as np
import pytest
import torch

from xaiband.config import DATASETS, METHODS, MODELS, build_config
from xaiband.evaluate.del_ins import select_bands
from xaiband.models import build_model
from xaiband.xai_settings import SETTINGS

N_BANDS = {"paviau": 103, "salinas": 204}
N_CLASSES = {"paviau": 9, "salinas": 16}
BANDS_FILE = Path(__file__).resolve().parent.parent / "band_lists" / "paper_bands.json"


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dataset", DATASETS)
def test_full_model_shapes(model, dataset):
    cfg = build_config(model, dataset)
    net = build_model(cfg, N_BANDS[dataset], N_CLASSES[dataset]).eval()
    x = torch.randn(2, cfg.ws * cfg.ws, N_BANDS[dataset])
    assert net(net.to_model_input(x)).shape == (2, N_CLASSES[dataset])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [15, 30, 50])
def test_selected_model_shapes(model, dataset, method, k):
    cfg = build_config(model, dataset)
    net = build_model(cfg, k, N_CLASSES[dataset], method=method).eval()
    x = torch.randn(2, cfg.ws * cfg.ws, k)
    assert net(net.to_model_input(x)).shape == (2, N_CLASSES[dataset])


def test_paper_band_lists():
    bands = json.loads(BANDS_FILE.read_text())
    count = 0
    for model, per_ds in bands.items():
        for dataset, per_method in per_ds.items():
            assert set(per_method) == set(METHODS)
            for method, per_k in per_method.items():
                for k, lst in per_k.items():
                    assert len(lst) == int(k)
                    assert len(set(lst)) == len(lst)
                    assert all(0 <= b < N_BANDS[dataset] for b in lst)
                    count += 1
    assert count == 36


def test_every_experiment_has_settings():
    assert set(SETTINGS) == {(m, d, x) for m in MODELS for d in DATASETS for x in METHODS}
    for (model, dataset, method), s in SETTINGS.items():
        assert s["eval_model"] in ("xai", "full")
        assert ("shap_eval" in s) == (method == "shap")


def test_select_bands():
    # Two bands lead the drop and gain lists; each list is scaled by its maximum and the scores are added.
    drop = np.array([0.5, 0.4, 0.0, 0.1, 0.3])
    gain = np.array([0.0, 0.2, 0.6, 0.1, 0.3])
    result = {"band_drop_sum": drop, "band_gain_sum": gain, "band_drop_pct": drop, "band_gain_pct": gain}
    bands, scores = select_bands(result, 2)
    assert bands == [0, 2] and scores == [1.0, 1.0]
