"""End-to-end run of every command on a small synthetic scene (CPU, --quick). Checks that the pipeline runs, not
the paper's numbers (those need the real scenes and the full settings)."""
import numpy as np
import pytest
from scipy.io import savemat

from main import main

N_BANDS = 60


def _split_file(path, gt, ws, padded, rng):
    m = ws // 2
    rows, cols = np.nonzero(gt[m:gt.shape[0] - m, m:gt.shape[1] - m])
    rows, cols = rows + m, cols + m  # centre pixels whose window lies inside the scene
    order = rng.permutation(len(rows))
    rows, cols = rows[order], cols[order]
    # Positions are window top-left corners: in the padded scene that is the centre pixel's own coordinate.
    pos = np.stack([rows, cols], 1) if padded else np.stack([rows - m, cols - m], 1)
    y = gt[rows, cols].astype(np.int32) - 1
    parts = np.array_split(np.arange(len(rows)), [300, 500])
    np.savez(path, ws=np.int32(ws), padded=np.bool_(padded),
             **{f"{k}_{s}": v[idx] for s, idx in zip(("train", "test_split1", "test_split2"), parts)
                for k, v in (("positions", pos.astype(np.int32)), ("y", y))})


@pytest.fixture()
def workdir(tmp_path):
    rng = np.random.default_rng(0)
    h = w = 40
    gt = np.zeros((h, w), dtype=np.uint8)
    gt[:, :13], gt[:, 13:26], gt[:, 26:] = 1, 2, 3
    gt[:2] = 0  # a few unlabelled pixels
    signature = rng.normal(size=(3, N_BANDS))
    cube = signature[gt.clip(1) - 1] * 100 + rng.normal(scale=20, size=(h, w, N_BANDS)) + 500
    raw = tmp_path / "data" / "raw" / "PaviaU"
    raw.mkdir(parents=True)
    savemat(raw / "PaviaU.mat", {"paviaU": cube.astype(np.uint16)})
    savemat(raw / "PaviaU_gt.mat", {"paviaU_gt": gt})
    splits = tmp_path / "splits"
    splits.mkdir()
    _split_file(splits / "hsicnn_paviau.npz", gt, 3, False, rng)
    _split_file(splits / "tricnn_paviau.npz", gt, 13, True, rng)
    return tmp_path


@pytest.mark.parametrize("model", ["hsicnn", "tricnn"])
def test_full_pipeline(workdir, model):
    common = ["--dataset", "paviau", "--model", model, "--device", "cpu", "--quick", "--seeds", "42",
              "--data-dir", str(workdir / "data"), "--out-dir", str(workdir / "runs")]
    main(["prepare", *common, "--splits-dir", str(workdir / "splits")])
    main(["train", *common])
    for method in ("lrp", "rise", "shap"):
        main(["explain", *common, "--method", method])
        main(["evaluate", *common, "--method", method])
        main(["select", *common, "--method", method, "--k", "15", "30"])
        main(["retrain", *common, "--method", method, "--k", "15"])
    main(["tables", "--out-dir", str(workdir / "runs"), "--k", "15", "--derived-bands"])

    run = workdir / "runs" / f"{model}_paviau"
    assert (run / "full" / "summary.json").exists()
    assert (run / "lrp_k15" / "summary.json").exists()
    for method in ("lrp", "rise", "shap"):
        assert (run / "xai" / method / "metrics.json").exists()
        assert (run / "xai" / method / "selected_k30.json").exists()
    tables = workdir / "runs" / "tables"
    assert (tables / "table1_average_drop.csv").exists() and (tables / "table2_accuracy.csv").exists()
