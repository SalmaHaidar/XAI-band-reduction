"""Tables 1 and 2 of the paper from the results in runs/ (written to <out_dir>/tables/ as CSV and Markdown).

Table 1: Average Drop (%) per model, dataset and explanation method (``evaluate``).
Table 2: overall accuracy on test_split2, mean +- population standard deviation over the seeds, for the full band
set (``train``) and for the models retrained on the selected bands (``retrain``).
"""
from __future__ import annotations

from pathlib import Path

from .bands import band_tag
from .config import DATASETS, METHODS, MODELS, build_config
from .utils import load_json

LABELS = {"hsicnn": "HSI-CNN", "tricnn": "TRI-CNN", "paviau": "PaviaU", "salinas": "Salinas"}


def _rows():
    for model in MODELS:
        for dataset in DATASETS:
            yield f"{LABELS[model]} {LABELS[dataset]}", model, dataset


def _write(name: str, header: list, rows: list, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.csv").write_text("\n".join(",".join(r) for r in [header, *rows]) + "\n")
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md) + "\n")


def table1(out_dir) -> list:
    rows = []
    for label, model, dataset in _rows():
        cfg = build_config(model, dataset, out_dir=out_dir)
        cells = []
        for m in METHODS:
            p = cfg.xai_dir(m) / "metrics.json"
            cells.append(f"{load_json(p)['Average Drop']:.3f}" if p.exists() else "-")
        rows.append([label, *cells])
    return rows


def _acc(cfg, tag) -> str:
    p = cfg.run_dir / tag / "summary.json"
    if not p.exists():
        return "-"
    s = load_json(p)
    return f"{s['oa_mean']:.2f} ± {s['oa_std']:.2f}"


def table2(out_dir, ks, paper: bool) -> list:
    rows = []
    for label, model, dataset in _rows():
        cfg = build_config(model, dataset, out_dir=out_dir)
        rows.append([label, _acc(cfg, "full"), *[_acc(cfg, band_tag(m, k, paper)) for m in METHODS for k in ks]])
    return rows


def run_tables(out_dir="runs", ks=(15, 30, 50), paper: bool = True) -> None:
    out = Path(out_dir) / "tables"
    print("Table 1: Average Drop (%), lower is better")
    _write("table1_average_drop", ["Model / dataset", *[m.upper() for m in METHODS]], table1(out_dir), out)
    print(f"Table 2: overall accuracy (%) on test_split2, mean ± std over seeds "
          f"({'paper' if paper else 'this run'}'s band lists)")
    header = ["Model / dataset", "Full", *[f"{m.upper()}-{k}" for m in METHODS for k in ks]]
    _write("table2_accuracy", header, table2(out_dir, ks, paper), out)
