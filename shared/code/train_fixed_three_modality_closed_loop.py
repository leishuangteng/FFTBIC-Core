from __future__ import annotations

import copy
import csv
import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_true_closed_loop_kspace_fano_pca as base


SEED = 20260714
PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
OUT = PROJECT / "03_DeepLearning/01_BIC_Window/09_Fixed_Architecture_Three_Modality_Closed_Loop"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODEL = OUT / "models"
AUDIT = OUT / "audit"
STRUCTURES = ["AC", "AD", "CSR", "DAN", "PX", "SR", "TY"]
VARIANTS = ["realspace_only", "kspace_only", "realspace_plus_kspace"]
COLORS = {"realspace_only": "#D55E00", "kspace_only": "#0072B2", "realspace_plus_kspace": "#009E73"}
KSPACE_FINAL = PROJECT / "03_DeepLearning/01_BIC_Window/08_True_Closed_Loop_Kspace_Fano_PCA"


def seed_all(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def ensure_dirs():
    for p in (OUT, FIG, TAB, MODEL, AUDIT): p.mkdir(parents=True, exist_ok=True)


def save_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


class FixedEncoder(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.full = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, padding=2), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, 112, 3, padding=1), nn.BatchNorm2d(112), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.low = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 56, 3, padding=1), nn.BatchNorm2d(56), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(56, 72, 3, padding=1), nn.BatchNorm2d(72), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.embedding = nn.Embedding(7, 24)
        self.shared = nn.Sequential(
            nn.Linear(112 * 16 + 72 * 16 + 24, 512), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.06),
        )

    def forward(self, x, sid):
        full = self.full(x).flatten(1)
        low = self.low(x[:, :, 17:50, 17:50]).flatten(1)
        return self.shared(torch.cat([full, low, self.embedding(sid)], dim=1))


class FixedNineByNineExpert(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 40, 3, padding=1), nn.BatchNorm2d(40), nn.GELU(),
            nn.Conv2d(40, 72, 3, padding=1), nn.BatchNorm2d(72), nn.GELU(),
            nn.Conv2d(72, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.embedding = nn.Embedding(7, 24)
        self.shared = nn.Sequential(
            nn.Linear(96 * 9 + 24, 256), nn.GELU(), nn.Dropout(0.08),
            nn.Linear(256, 128), nn.GELU(),
        )

    def forward(self, x, sid):
        crop = x[:, :, 29:38, 29:38]
        return self.shared(torch.cat([self.conv(crop).flatten(1), self.embedding(sid)], dim=1))


class FixedClosedLoopModel(base.TrueClosedLoopFanoNet):
    def __init__(self, in_channels, center_mean, center_std, logq_mean, logq_std, depth_mean, depth_std, pca_pack):
        super().__init__(center_mean, center_std, logq_mean, logq_std, depth_mean, depth_std, pca_pack)
        self.in_channels = in_channels
        self.encoder = FixedEncoder(in_channels)
        self.peak_expert = FixedNineByNineExpert(in_channels)


def normalize_channel(x: np.ndarray, train_idx: np.ndarray):
    mean = x[train_idx].mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = np.maximum(x[train_idx].std(axis=(0, 2, 3), keepdims=True), 1e-6).astype(np.float32)
    return np.clip((x - mean) / std, -8, 8).astype(np.float32), mean, std


def make_all_inputs(raw, d, train_idx):
    idx = d["raw_index"].astype(int)
    real_raw = raw["eps2d"][idx, None].astype(np.float32)
    real, real_mean, real_std = normalize_channel(real_raw, train_idx)
    kspace, k_mean, k_std = base.make_inputs(raw, d, train_idx)
    fusion = np.concatenate([real, kspace], axis=1).astype(np.float32)
    return {
        "realspace_only": real,
        "kspace_only": kspace,
        "realspace_plus_kspace": fusion,
    }, {
        "realspace_only": {"mean": real_mean, "std": real_std},
        "kspace_only": {"mean": k_mean, "std": k_std},
        "realspace_plus_kspace": {"real_mean": real_mean, "real_std": real_std, "k_mean": k_mean, "k_std": k_std},
    }


def read_history(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"stage": r["stage"], "epoch": int(r["epoch"]), "train_loss": float(r["train_loss"]), "val_loss": float(r["val_loss"]), "lr": float(r["lr"])} for r in rows]


def train_or_load_variant(name, x, d, background, bg_coeff, fano_q_target, stats, pca_pack, device):
    in_channels = x.shape[1]
    model = FixedClosedLoopModel(in_channels, *stats, pca_pack).to(device)
    if name == "kspace_only":
        checkpoint = torch.load(KSPACE_FINAL / "models/true_closed_loop_kspace_fano.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        history = read_history(KSPACE_FINAL / "tables/training_history.csv")
    else:
        split = d["split"].astype(str); tr = np.where(split == "train")[0]; va = np.where(split == "val")[0]
        train_loader = torch.utils.data.DataLoader(base.ClosedLoopDataset(x, d, background, bg_coeff, fano_q_target, tr), batch_size=40, shuffle=True)
        val_loader = torch.utils.data.DataLoader(base.ClosedLoopDataset(x, d, background, bg_coeff, fano_q_target, va), batch_size=96)
        history = []
        history += base.train_stage(model, train_loader, val_loader, device, "background", 260, 8e-4, 140, 70)
        history += base.train_stage(model, train_loader, val_loader, device, "peak", 360, 7e-4, 180, 90)
        history += base.train_stage(model, train_loader, val_loader, device, "joint", 420, 1.5e-4, 220, 110)
    all_loader = torch.utils.data.DataLoader(base.ClosedLoopDataset(x, d, background, bg_coeff, fano_q_target, np.arange(len(x))), batch_size=96)
    predictions = base.predict(model, all_loader, len(x), device)
    torch.save({"state_dict": model.state_dict(), "input_preprocessing": stats, "variant": name, "in_channels": in_channels}, MODEL / f"{name}.pt")
    save_csv(TAB / f"{name}_training_history.csv", history)
    return model, predictions, history


class InverseDataset(torch.utils.data.Dataset):
    def __init__(self, spectra, wavelength, labels, indices):
        self.spectra = spectra.astype(np.float32); self.wl = wavelength.astype(np.float32)
        self.labels = labels.astype(np.int64); self.indices = indices.astype(np.int64)

    def __len__(self): return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j]); wl = (self.wl[i] - 1500.0) / 220.0
        return torch.from_numpy(np.stack([self.spectra[i], wl], axis=0).astype(np.float32)), torch.tensor(self.labels[i]), torch.tensor(i)


class InverseStructureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 56, 5, padding=2), nn.BatchNorm1d(56), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(56, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(96, 112, 3, padding=1), nn.BatchNorm1d(112), nn.GELU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(),
            nn.Linear(112 * 8, 192), nn.GELU(), nn.Dropout(0.10), nn.Linear(192, 7),
        )

    def forward(self, x): return self.net(x)


def inverse_epoch(model, loader, optimizer, device, class_weight):
    training = optimizer is not None; model.train(training); total = count = correct = 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        logits = model(x); loss = F.cross_entropy(logits, y, weight=class_weight)
        if training:
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
        total += float(loss.detach()) * len(x); count += len(x); correct += int((logits.argmax(1) == y).sum())
    return total / count, correct / count


def train_inverse(d, train_idx, val_idx, device):
    labels = d["structure_label"].astype(int); counts = np.bincount(labels[train_idx], minlength=7)
    weights = torch.tensor(len(train_idx) / (7 * counts), dtype=torch.float32, device=device)
    train_loader = torch.utils.data.DataLoader(InverseDataset(d["bic_spectrum"], d["bic_wavelength_nm"], labels, train_idx), batch_size=48, shuffle=True)
    val_loader = torch.utils.data.DataLoader(InverseDataset(d["bic_spectrum"], d["bic_wavelength_nm"], labels, val_idx), batch_size=96)
    model = InverseStructureNet().to(device); opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.65, patience=16)
    best = math.inf; state = None; patience = 0; history = []
    for epoch in range(1, 301):
        tr_loss, tr_acc = inverse_epoch(model, train_loader, opt, device, weights)
        with torch.no_grad(): va_loss, va_acc = inverse_epoch(model, val_loader, None, device, weights)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "train_accuracy": tr_acc, "val_accuracy": va_acc, "lr": opt.param_groups[0]["lr"]})
        sched.step(va_loss)
        if va_loss < best - 1e-5: best = va_loss; state = copy.deepcopy(model.state_dict()); patience = 0
        else: patience += 1
        if epoch == 1 or epoch % 25 == 0: print(f"inverse epoch {epoch:03d}: val_loss={va_loss:.4f} val_acc={va_acc:.3f}", flush=True)
        if epoch >= 100 and patience >= 60: break
    model.load_state_dict(state); torch.save({"state_dict": state, "classes": STRUCTURES}, MODEL / "inverse_spectrum_to_structure.pt")
    save_csv(TAB / "inverse_training_history.csv", history)
    return model, history


def inverse_predict(model, spectra, d, indices, device):
    loader = torch.utils.data.DataLoader(InverseDataset(spectra, d["bic_wavelength_nm"], d["structure_label"], indices), batch_size=96)
    pred = np.zeros(len(indices), int); cursor = 0; model.eval()
    with torch.no_grad():
        for x, _, _ in loader:
            p = model(x.to(device)).argmax(1).cpu().numpy(); pred[cursor:cursor + len(p)] = p; cursor += len(p)
    return pred


def plot_losses(histories, inverse_history):
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
    for ax, stage in zip(axes[:3], ["background", "peak", "joint"]):
        for name in VARIANTS:
            rows = [r for r in histories[name] if r["stage"] == stage]
            ax.plot([r["epoch"] for r in rows], [r["val_loss"] for r in rows], color=COLORS[name], lw=1, label=name.replace("_", " "))
        ax.set_title(stage.capitalize()); ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss"); ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=6)
    axes[3].plot([r["epoch"] for r in inverse_history], [r["train_loss"] for r in inverse_history], color="#999999", label="train")
    axes[3].plot([r["epoch"] for r in inverse_history], [r["val_loss"] for r in inverse_history], color="#CC79A7", label="validation")
    axes[3].set_title("Inverse classifier"); axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("Cross-entropy"); axes[3].set_yscale("log"); axes[3].legend(frameon=False, fontsize=6)
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"training_loss_comparison.{ext}", dpi=dpi)
    plt.close(fig)


def plot_metric_comparison(results, inverse_results):
    specs = [
        ("spectral_mae", "Spectral MAE", False), ("spectral_rmse", "Spectral RMSE", False),
        ("median_spectral_correlation", "Median spectral r", True), ("center_mae_nm", "Center MAE (nm)", False),
        ("center_hit_5nm", "Center hit ±5 nm", True), ("logq_rmse", "log10(Q) RMSE", False),
        ("depth_rmse", "Depth RMSE", False), ("inverse_accuracy", "Inverse accuracy", True),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for ax, (key, title, _) in zip(axes.ravel(), specs):
        vals = [inverse_results[n]["accuracy"] if key == "inverse_accuracy" else results[n]["test"][key] for n in VARIANTS]
        ax.bar(range(3), vals, color=[COLORS[n] for n in VARIANTS]); ax.set_xticks(range(3), ["Real", "K", "Real+K"], rotation=20); ax.set_title(title)
        for i, v in enumerate(vals): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"complete_metric_comparison.{ext}", dpi=dpi)
    plt.close(fig)


def plot_confusions(confusions, inverse_results):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), constrained_layout=True)
    order = ["FDTD_test"] + VARIANTS
    for ax, name in zip(axes, order):
        cm = confusions[name].astype(float); norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(7):
            for j in range(7): ax.text(j, i, f"{int(cm[i,j])}", ha="center", va="center", fontsize=5, color="white" if norm[i,j] > .55 else "black")
        title = "FDTD ceiling" if name == "FDTD_test" else name.replace("_", " ")
        acc = inverse_results[name]["accuracy"]; ax.set_title(f"{title}\naccuracy={acc:.3f}", fontsize=7)
        ax.set_xticks(range(7), STRUCTURES, rotation=45); ax.set_yticks(range(7), STRUCTURES); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, ax=axes, fraction=.015, pad=.01, label="Row-normalized fraction")
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"inverse_structure_confusion_matrices.{ext}", dpi=dpi)
    plt.close(fig)


def plot_spectrum_overlay(d, predictions, test_idx):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for sid, name in enumerate(STRUCTURES):
        ax = axes.ravel()[sid]; q = test_idx[d["structure_label"][test_idx] == sid]
        combined = sum(np.mean(np.abs(predictions[v]["spectrum"][q] - d["bic_spectrum"][q]), axis=1) for v in VARIANTS)
        i = q[np.argsort(combined)[len(q)//2]]
        ax.plot(d["bic_wavelength_nm"][i], d["bic_spectrum"][i], color="#222222", lw=1.2, label="FDTD")
        for v in VARIANTS: ax.plot(d["bic_wavelength_nm"][i], predictions[v]["spectrum"][i], color=COLORS[v], lw=.9, label=v.replace("_", " "))
        ax.set_title(name, fontweight="bold"); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Transmission")
    axes.ravel()[7].axis("off"); axes.ravel()[0].legend(frameon=False, fontsize=5)
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"three_modality_spectrum_comparison.{ext}", dpi=dpi)
    plt.close(fig)


def best_variable_slice(d, sid, vary):
    labels = d["structure_label"].astype(int); q = np.where(labels == sid)[0]
    fixed_key = "p2_index" if vary == "p1" else "p1_index"; vary_key = "p1_value" if vary == "p1" else "p2_value"
    values, counts = np.unique(d[fixed_key][q], return_counts=True); max_count = counts.max(); choices = values[counts == max_count]
    fixed = choices[len(choices)//2]; chosen = q[d[fixed_key][q] == fixed]
    return chosen[np.argsort(d[vary_key][chosen])], vary_key, fixed_key, fixed


def plot_variable_maps(d, prediction, variant, vary):
    fig, axes = plt.subplots(7, 3, figsize=(9, 14), constrained_layout=True)
    residual_limit = float(np.quantile(np.abs(prediction["spectrum"] - d["bic_spectrum"]), .98)); residual_limit = max(residual_limit, .03)
    im_t = im_r = None
    for sid, name in enumerate(STRUCTURES):
        idx, vary_key, fixed_key, fixed = best_variable_slice(d, sid, vary)
        true = d["bic_spectrum"][idx]; pred = prediction["spectrum"][idx]; resid = pred - true
        extent = [float(d["bic_wavelength_nm"][idx].min()), float(d["bic_wavelength_nm"][idx].max()), float(d[vary_key][idx].min()), float(d[vary_key][idx].max())]
        for col, (arr, title) in enumerate([(true, "FDTD"), (pred, "Prediction"), (resid, "Pred-FDTD")]):
            if col < 2: im_t = axes[sid, col].imshow(arr, aspect="auto", origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=1.05)
            else: im_r = axes[sid, col].imshow(arr, aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-residual_limit, vmax=residual_limit)
            axes[sid, col].set_title(f"{name} {title}" if sid == 0 else title, fontsize=7)
            axes[sid, col].set_xlabel("Wavelength (nm)"); axes[sid, col].set_ylabel(vary.upper())
        axes[sid, 0].text(.02, .95, f"{name}; fixed {fixed_key}={fixed}", transform=axes[sid,0].transAxes, va="top", color="white", fontsize=6)
    fig.colorbar(im_t, ax=axes[:, :2], fraction=.012, pad=.01, label="Transmission")
    fig.colorbar(im_r, ax=axes[:, 2], fraction=.022, pad=.01, label="Residual")
    for ext, dpi in [("svg", None), ("png", 250)]: fig.savefig(FIG / f"{variant}_{vary}_wavelength_transmission_residual_maps.{ext}", dpi=dpi)
    plt.close(fig)


def main():
    seed_all(); ensure_dirs(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(base.DATASET, allow_pickle=True)); raw = dict(np.load(base.RAW, allow_pickle=True))
    split = d["split"].astype(str); tr = np.where(split == "train")[0]; va = np.where(split == "val")[0]; te = np.where(split == "test")[0]
    labels = d["structure_label"].astype(int)
    inputs, preprocessing = make_all_inputs(raw, d, tr)
    background = base.resonance_removed_background(d["bic_spectrum"], d["bic_wavelength_nm"], d["center_nm"])
    pca_pack = base.pca_fit(background[tr], 32); bg_coeff = base.pca_transform(background, pca_pack)
    fano_q_target = base.fit_fano_q_labels(d["bic_spectrum"], background, d["bic_wavelength_nm"], d["center_nm"], d["q_factor"], d["dip_depth"])
    logq = np.log10(np.maximum(d["q_factor"], 1)); cm, cs = base.structure_stats(d["center_nm"], labels, tr); qm, qs = base.structure_stats(logq, labels, tr); dm, ds = base.structure_stats(d["dip_depth"], labels, tr)
    model_stats = (cm, cs, qm, qs, dm, ds)

    predictions = {}; histories = {}; results = {}
    for i, name in enumerate(VARIANTS):
        seed_all(SEED + i); print(f"=== {name} ===", flush=True)
        _, predictions[name], histories[name] = train_or_load_variant(name, inputs[name], d, background, bg_coeff, fano_q_target, model_stats, pca_pack, device)
        results[name] = {"validation": base.metrics(d, va, predictions[name]), "test": base.metrics(d, te, predictions[name])}
        np.savez_compressed(AUDIT / f"{name}_predictions.npz", split=split, sample_id=d["sample_id"], **predictions[name])

    inverse, inverse_history = train_inverse(d, tr, va, device)
    inverse_results = {}; confusions = {}; inverse_rows = []
    spectra_sources = {"FDTD_test": d["bic_spectrum"], **{name: predictions[name]["spectrum"] for name in VARIANTS}}
    for name, spectra in spectra_sources.items():
        pred_label = inverse_predict(inverse, spectra, d, te, device); true_label = labels[te]
        cmatrix = confusion_matrix(true_label, pred_label, labels=np.arange(7)); confusions[name] = cmatrix
        inverse_results[name] = {"accuracy": float(accuracy_score(true_label, pred_label)), "macro_f1": float(f1_score(true_label, pred_label, average="macro"))}
        inverse_rows.append({"spectrum_source": name, **inverse_results[name]})
        np.savetxt(TAB / f"confusion_matrix_{name}.csv", cmatrix, fmt="%d", delimiter=",")

    overall = {"fixed_architecture": {"background": "32-component resonance-removed PCA", "peak_expert": "central 9x9 crop", "physics": "differentiable standard Fano", "stages": ["background", "peak", "joint"], "split": {"train": len(tr), "validation": len(va), "test": len(te)}}, "forward_results": results, "inverse_results": inverse_results}
    (TAB / "complete_metrics.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    save_csv(TAB / "inverse_structure_metrics.csv", inverse_rows)
    metric_rows = []
    for name in VARIANTS:
        metric_rows.append({"variant": name, **results[name]["test"], "inverse_accuracy": inverse_results[name]["accuracy"], "inverse_macro_f1": inverse_results[name]["macro_f1"]})
    save_csv(TAB / "forward_inverse_test_metrics.csv", metric_rows)
    per_structure = []
    for name in VARIANTS:
        for sid, structure in enumerate(STRUCTURES):
            q = te[labels[te] == sid]; per_structure.append({"variant": name, "structure": structure, "n_test": len(q), **base.metrics(d, q, predictions[name])})
    save_csv(TAB / "per_structure_forward_metrics.csv", per_structure)

    config = {"architecture_name": "fixed_PCA_Fano_closed_loop_v1", "modalities": {"realspace_only": 1, "kspace_only": 5, "realspace_plus_kspace": 6}, "image_size": [67,67], "peak_crop": [9,9], "pca_components": 32, "parameter_heads": ["center_nm", "log10Q", "depth", "Fano_q"], "inference_forbidden": ["P1", "P2", "true_center", "true_Q", "true_depth"], "seed": SEED}
    (OUT / "fixed_architecture_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"pca_pack": pca_pack, "preprocessing": preprocessing, "fano_q_target": fano_q_target}, MODEL / "shared_preprocessing_and_pca.pt")

    plot_losses(histories, inverse_history); plot_metric_comparison(results, inverse_results); plot_confusions(confusions, inverse_results); plot_spectrum_overlay(d, predictions, te)
    for name in VARIANTS:
        for vary in ("p1", "p2"): plot_variable_maps(d, predictions[name], name, vary)
    print(json.dumps(overall, indent=2, ensure_ascii=False)); print(OUT)


if __name__ == "__main__": main()
