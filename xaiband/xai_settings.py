"""Explanation and evaluation settings per experiment (model, dataset, method).

The ``explain``, ``evaluate`` and ``select`` commands take their settings from this file.

Keys
  explain     settings of the explainer (see xaiband/explain/__init__.py)
  eval_model  "xai": evaluate with the explained model; "full": with the Table 2 model of seed xai_seed
  avg_drop_model  optional: a different model for Average Drop only (same values as eval_model)
  avg_drop    Average Drop (LRP, RISE): mask type, eps in the denominator, batch size, mixed precision
  del_ins     deletion/insertion (LRP, RISE): batch size, attribution of the step change to bands, the TRI-CNN
              rescaling, insertion baseline, and an optional random test subset
  shap_eval   name of the preset in xaiband/evaluate/shap_eval.py (SHAP)
  select      how the band scores were copied into the selection step (see del_ins.select_bands)
"""
from __future__ import annotations

_SEL4 = dict(values="percent", decimals=4, sort_kind="stable")       # LRP: percent values with 4 decimals
_SEL_FRAC = dict(values="fraction", decimals=4, sort_kind="stable")  # HSI-CNN RISE: fractions with 4 decimals
_SEL_SHAP = dict(values="percent", decimals=2, sort_kind="quicksort")  # SHAP: percent values with 2 decimals

_TRI_RISE_EVAL = dict(
    eval_model="xai",
    avg_drop=dict(mask="per_pixel", eps=1e-8, batch=1000, amp=False),
    del_ins=dict(batch=1000, attribution="mean_share", insertion_from_means=True),
    select=dict(values="percent", decimals=8, sort_kind="stable"),
)

SETTINGS = {
    # ---------------------------------------------------------------- HSI-CNN PaviaU
    ("hsicnn", "paviau", "lrp"): dict(
        explain=dict(), eval_model="xai",
        avg_drop=dict(mask="per_pixel", eps=0.0, batch=500, amp=False),
        del_ins=dict(batch=1000, attribution="per_sample"), select=_SEL4),
    ("hsicnn", "paviau", "rise"): dict(
        explain=dict(normalise="n_masks"),
        eval_model="xai", avg_drop_model="full",
        avg_drop=dict(mask="per_band_normalized", eps=1e-8, batch=500, amp=False),
        del_ins=dict(batch=1000, attribution="per_sample"), select=_SEL_FRAC),
    ("hsicnn", "paviau", "shap"): dict(
        explain=dict(estimator="batch", trials=30, batch=400), eval_model="xai", shap_eval="HSICNN",
        select=_SEL_SHAP),
    # ---------------------------------------------------------------- HSI-CNN Salinas
    ("hsicnn", "salinas", "lrp"): dict(
        explain=dict(), eval_model="xai",
        avg_drop=dict(mask="per_band_sum", eps=1e-8, batch=1000, amp=False),
        del_ins=dict(batch=1000, attribution="per_sample"), select=_SEL4),
    ("hsicnn", "salinas", "rise"): dict(
        explain=dict(normalise="minmax_sum"), eval_model="xai",
        avg_drop=dict(mask="per_band_normalized", eps=1e-8, batch=1000, amp=False),
        del_ins=dict(batch=1000, attribution="per_sample"), select=_SEL_FRAC),
    ("hsicnn", "salinas", "shap"): dict(
        explain=dict(estimator="per_sample", trials=5, prediction_batch=100), eval_model="xai",
        shap_eval="HSICNN_SALINAS", select=_SEL_SHAP),
    # ---------------------------------------------------------------- TRI-CNN PaviaU
    ("tricnn", "paviau", "lrp"): dict(
        explain=dict(), eval_model="xai",
        avg_drop=dict(mask="per_pixel", eps=1e-8, batch=500, amp=True),
        del_ins=dict(batch=500, attribution="per_sample", rescale=True), select=_SEL4),
    ("tricnn", "paviau", "rise"): dict(explain=dict(normalise="n_masks"), **_TRI_RISE_EVAL),
    ("tricnn", "paviau", "shap"): dict(
        explain=dict(estimator="shared_subsets", trials=30, prediction_batch=32), eval_model="xai",
        shap_eval="TRICNN", select=_SEL_SHAP),
    # ---------------------------------------------------------------- TRI-CNN Salinas
    ("tricnn", "salinas", "lrp"): dict(
        explain=dict(), eval_model="xai",
        avg_drop=dict(mask="per_band_normalized", eps=1e-8, batch=500, amp=True),
        del_ins=dict(batch=500, attribution="per_sample", subset=6000), select=_SEL4),
    ("tricnn", "salinas", "rise"): dict(explain=dict(normalise="n_masks"), **_TRI_RISE_EVAL),
    ("tricnn", "salinas", "shap"): dict(
        explain=dict(estimator="per_sample", trials=10, prediction_batch=100), eval_model="xai",
        shap_eval="TRICNN_SALINAS", float32_norm=True, cudnn_benchmark=True, select=_SEL_SHAP),
}


def settings(model: str, dataset: str, method: str) -> dict:
    return SETTINGS[(model, dataset, method)]
