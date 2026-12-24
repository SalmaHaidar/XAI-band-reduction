"""Training and test accuracy for HSI-CNN and TRI-CNN.

Per seed: set_seed(seed) -> build the model -> train for all epochs -> keep the final-epoch model -> overall
accuracy on test_split2. Table 2 reports the mean and the population standard deviation over the five seeds.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from .config import ExperimentConfig
from .data.dataset import available_splits, compute_stats, load_split, make_loader, n_classes
from .models import build_model
from .utils import get_device, load_json, save_json


def set_seed(seed):
    # numpy is not seeded; nothing in training draws from numpy.
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def multi_class_acc(output, label):
    output_softmax = torch.log_softmax(output, dim=1)
    _, predicted = torch.max(output_softmax, dim=1)
    acc = (predicted == label).float().sum() / len(label)
    return torch.round(acc * 100)


def _l2_term(model):
    return model.compute_l2_loss(torch.cat([p.view(-1) for p in model.parameters()]))


def fit_hsicnn(model, trainloader, validloader, cfg, criterion, device):
    """HSI-CNN training: SGD + StepLR, cross-entropy + l2_weight * sum of squared weights."""
    opt = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    scheduler = StepLR(opt, step_size=cfg.step_size, gamma=cfg.gamma)
    for epoch in range(cfg.epochs):
        model.train()
        loss_sum = acc_sum = itr = 0
        for sample, label, _ in tqdm(trainloader, desc=f"Training Epoch {epoch + 1}/{cfg.epochs}", leave=False):
            sample, label = sample.to(device), label.to(device)
            opt.zero_grad()
            output = model(model.to_model_input(sample).float())
            loss = criterion(output, label) + cfg.l2_weight * _l2_term(model)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            acc_sum += multi_class_acc(output, label).item()
            itr += 1
        msg = f"Epoch {epoch + 1}/{cfg.epochs}, Train Loss: {loss_sum / itr:.3f}, Train Accuracy: {acc_sum / itr:.3f}%"

        # Validation is only logged; it does not select the model (the final-epoch model is kept).
        if validloader is not None:
            model.eval()
            v_loss = v_acc = v_itr = 0
            with torch.no_grad():
                for sample, label, _ in validloader:
                    sample, label = sample.to(device), label.to(device)
                    output = model(model.to_model_input(sample).float())
                    v_loss += (criterion(output, label) + cfg.l2_weight * _l2_term(model)).item()
                    v_acc += multi_class_acc(output, label).item()
                    v_itr += 1
            msg += f", Valid Loss: {v_loss / v_itr:.3f}, Valid Accuracy: {v_acc / v_itr:.3f}%"
        scheduler.step()
        print(msg)


def fit_tricnn(model, trainloader, cfg, criterion, device):
    """TRI-CNN training: Adam, no validation set."""
    opt = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for epoch in range(cfg.epochs):
        model.train()
        loss_sum = acc_sum = itr = 0
        for sample, label, _ in tqdm(trainloader, desc=f"Training Epoch {epoch + 1}/{cfg.epochs}", leave=False):
            sample, label = sample.to(device), label.to(device)
            opt.zero_grad()
            output = model(model.to_model_input(sample).float())
            loss = criterion(output, label)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            acc_sum += multi_class_acc(output, label).item()
            itr += 1
        print(f"epoch {epoch + 1}/{cfg.epochs}, train loss: {loss_sum / itr:.3f}, "
              f"train accuracy: {acc_sum / itr:.3f}%")


@torch.no_grad()
def test(model, testloader, n_cls, device) -> dict:
    """Overall accuracy and accuracy per class on the test loader."""
    model.eval()
    preds, labels = [], []
    for sample, label, _ in testloader:
        output = model(model.to_model_input(sample.to(device)).float())
        preds.append(torch.max(output, 1)[1].cpu())
        labels.append(label)
    pred, y = torch.cat(preds), torch.cat(labels)
    per_class = [100.0 * (pred[y == c] == c).float().mean().item() for c in range(n_cls) if (y == c).any()]
    return {"overall_accuracy": 100.0 * (pred == y).sum().item() / len(y),
            "average_accuracy_per_class": float(np.mean(per_class)), "class_accuracy": per_class}


def load_trained_model(cfg: ExperimentConfig, path, n_bands: int, n_cls: int, method=None, device="cpu"):
    model = build_model(cfg, n_bands, n_cls, method=method)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def run_seeds(cfg: ExperimentConfig, tag: str = "full", bands=None, method=None, force: bool = False) -> dict:
    """Train one model per seed on all bands (tag 'full') or on ``bands`` selected by ``method``."""
    device = get_device(cfg.device)
    n_cls = n_classes(cfg.h5_path, cfg.ws)
    stats = compute_stats(cfg, bands)
    splits = available_splits(cfg.h5_path, cfg.ws)
    train_data = load_split(cfg, "train", stats, bands)
    test_data = load_split(cfg, "test_split2", stats, bands)
    n_bands = train_data[0].shape[-1]
    trainloader = make_loader(*train_data, cfg.batch_size, shuffle=True)
    testloader = make_loader(*test_data, cfg.batch_size, shuffle=False)
    validloader = None
    if cfg.model == "hsicnn" and "valid" in splits:
        validloader = make_loader(*load_split(cfg, "valid", stats, bands), cfg.batch_size, shuffle=False)

    results = {}
    for seed in cfg.seeds:
        out_dir = cfg.model_dir(tag, seed)
        if (out_dir / "metrics.json").exists() and (out_dir / "model.pth").exists() and not force:
            print(f"[train] {cfg.name}/{tag}/seed_{seed}: found an existing run, skipping (use --force to redo)")
            results[seed] = load_json(out_dir / "metrics.json")
            continue
        t0 = time.time()
        set_seed(seed)
        model = build_model(cfg, n_bands, n_cls, method=method).to(device)
        criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([1.0] * n_cls).to(device))
        if cfg.model == "hsicnn":
            fit_hsicnn(model, trainloader, validloader, cfg, criterion, device)
        else:
            fit_tricnn(model, trainloader, cfg, criterion, device)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "model.pth")
        metrics = test(model, testloader, n_cls, device)
        metrics.update(seed=seed, n_bands=n_bands, bands=bands, seconds=time.time() - t0)
        save_json(metrics, out_dir / "metrics.json")
        print(f"[train] {cfg.name}/{tag}/seed_{seed}: OA = {metrics['overall_accuracy']:.4f}")
        results[seed] = metrics
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oas = np.array([results[s]["overall_accuracy"] for s in cfg.seeds])
    # std = sqrt(sum((x - mean)^2) / n), the population standard deviation.
    summary = {"tag": tag, "n_bands": n_bands, "bands": bands, "seeds": list(cfg.seeds), "oa": oas.tolist(),
               "oa_mean": float(oas.mean()), "oa_std": float(oas.std())}
    save_json(summary, cfg.run_dir / tag / "summary.json")
    print(f"[train] {cfg.name}/{tag}: OA = {summary['oa_mean']:.2f} +- {summary['oa_std']:.2f}")
    return summary


def train_xai_model(cfg: ExperimentConfig, force: bool = False) -> None:
    """Train the model that is explained, when it is not one of the Table 2 models (see config.xai_norm)."""
    if cfg.xai_norm:
        run_seeds(cfg.xai_config(), tag=cfg.xai_tag, force=force)
