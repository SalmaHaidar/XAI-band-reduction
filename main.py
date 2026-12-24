"""Command line for "Explainability-Driven Dimensionality Reduction for Hyperspectral Imaging" (arXiv:2509.02340).

Steps, per model (hsicnn, tricnn) and dataset (paviau, salinas):
    python main.py prepare  --model tricnn --dataset paviau                  # .mat scenes -> patches (.h5)
    python main.py train    --model tricnn --dataset paviau                  # Table 2 "full" models (5 seeds)
    python main.py explain  --model tricnn --dataset paviau --method lrp     # relevance on test_split1
    python main.py evaluate --model tricnn --dataset paviau --method lrp     # Average Drop (Table 1), AUCs
    python main.py select   --model tricnn --dataset paviau --method lrp     # top 15/30/50 bands
    python main.py retrain  --model tricnn --dataset paviau --method lrp --use-paper-bands   # Table 2 columns
    python main.py tables                                                   # Tables 1 and 2 from runs/

Methods: lrp, rise, shap. Results go to runs/<model>_<dataset>/.
"""
from __future__ import annotations

import argparse

from xaiband.bands import band_tag, load_bands
from xaiband.config import DATASETS, METHODS, MODELS, SEEDS, build_config


def add_common(p: argparse.ArgumentParser, method: bool = False, ks: bool = False) -> None:
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    if method:
        p.add_argument("--method", required=True, choices=METHODS)
    if ks:
        p.add_argument("--k", type=int, nargs="+", default=[15, 30, 50], help="numbers of bands to keep")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--device", default="cuda", help="cuda or cpu (falls back to cpu if CUDA is missing)")
    p.add_argument("--seeds", type=int, nargs="+", help=f"training seeds (default {SEEDS})")
    p.add_argument("--max-samples", type=int, help="explain/evaluate only the first N test_split1 samples")
    p.add_argument("--quick", action="store_true",
                   help="smoke test only: 2 epochs, 64 samples, 100 RISE masks, 2 SHAP trials")


def make_cfg(a):
    return build_config(a.model, a.dataset, data_dir=a.data_dir, out_dir=a.out_dir, device=a.device, quick=a.quick,
                        seeds=a.seeds, max_samples=a.max_samples)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="cut the patches of every split from the .mat scenes")
    add_common(p)
    p.add_argument("--splits-dir", help="split indices (default: the shipped splits/)")
    p = sub.add_parser("train", help="train the full-band models (all seeds) and the explained model")
    add_common(p)
    p.add_argument("--force", action="store_true", help="retrain even if a finished run exists")
    add_common(sub.add_parser("explain", help="relevance of every test_split1 sample"), method=True)
    add_common(sub.add_parser("evaluate", help="Average Drop, deletion/insertion AUC and band scores"), method=True)
    add_common(sub.add_parser("select", help="top-k bands from the band scores"), method=True, ks=True)
    p = sub.add_parser("retrain", help="train on selected bands (all seeds)")
    add_common(p, method=True, ks=True)
    p.add_argument("--use-paper-bands", action="store_true",
                   help="use the band lists of the paper (band_lists/paper_bands.json) instead of `select` output")
    p.add_argument("--force", action="store_true", help="retrain even if a finished run exists")
    p = sub.add_parser("tables", help="print and save Tables 1 and 2 from runs/")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--k", type=int, nargs="+", default=[15, 30, 50])
    p.add_argument("--derived-bands", action="store_true",
                   help="Table 2 from models retrained on this repo's `select` output instead of the paper's lists")
    a = parser.parse_args(argv)

    if a.command == "tables":
        from xaiband.tables import run_tables
        run_tables(a.out_dir, a.k, paper=not a.derived_bands)
        return

    cfg = make_cfg(a)
    if a.command == "prepare":
        from xaiband.data import prepare
        if a.splits_dir:
            prepare(cfg, a.splits_dir)
        else:
            prepare(cfg)
    elif a.command == "train":
        from xaiband.train import run_seeds, train_xai_model
        run_seeds(cfg, "full", force=a.force)
        train_xai_model(cfg, force=a.force)
    elif a.command == "explain":
        from xaiband.explain import run_explain
        run_explain(cfg, a.method)
    elif a.command == "evaluate":
        from xaiband.evaluate import run_evaluate
        run_evaluate(cfg, a.method)
    elif a.command == "select":
        from xaiband.evaluate import run_select
        run_select(cfg, a.method, a.k)
    elif a.command == "retrain":
        from xaiband.train import run_seeds
        for k in a.k:
            run_seeds(cfg, tag=band_tag(a.method, k, a.use_paper_bands),
                      bands=load_bands(cfg, a.method, k, a.use_paper_bands), method=a.method, force=a.force)


if __name__ == "__main__":
    main()
