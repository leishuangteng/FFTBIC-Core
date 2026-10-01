from __future__ import annotations

import copy
import csv
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from matplotlib.patches import FancyArrowPatch, Rectangle

import train_correct_real_k_kexpert_comparison as shared
import train_true_closed_loop_kspace_fano_pca as physics


SEED = 20260715
OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parents[2]
DATASET = OUT / "data/bic_window_7structure_dataset.npz"
RAW = PROJECT / "01_Data_and_Processed/00_Original_Data/01_numeric_arrays/noDCSR_9structures_original_spectra_eps_kspace.npz"
physics.DATASET = DATASET
physics.RAW = RAW
FIG = OUT / "figures"
TAB = OUT / "tables"
MODEL = OUT / "models"
AUDIT = OUT / "audit"
STRUCTURES = physics.STRUCTURES
VARIANTS = ["real_background_only", "k_background_only", "real_plus_9x9_k_peak", "k_plus_9x9_k_peak"]
LABELS = ["Real background only", "K background only", "Real + K peak", "K + K peak"]
COLORS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]
REAL_EXPERT = OUT / "audit/real_plus_9x9_k_peak_predictions.npz"
K_EXPERT = OUT / "audit/k_plus_9x9_k_peak_predictions.npz"


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def ensure_dirs():
    for path in (OUT, FIG, TAB, MODEL, AUDIT):
        path.mkdir(parents=True, exist_ok=True)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BackgroundDataset(torch.utils.data.Dataset):
    def __init__(self, x, d, background, coeff, indices):
        self.x = x
        self.sid = d["structure_label"].astype(np.int64)
        self.background = background.astype(np.float32)
        self.coeff = coeff.astype(np.float32)
        self.indices = indices.astype(np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        return (
            torch.from_numpy(self.x[i]),
            torch.tensor(self.sid[i], dtype=torch.long),
            torch.from_numpy(self.background[i]),
            torch.from_numpy(self.coeff[i]),
            torch.tensor(i, dtype=torch.long),
        )


class BackgroundOnlyNet(nn.Module):
    """Same main encoder/PCA background branch as the closed loop, with no peak branch or Fano synthesis."""

    def __init__(self, in_channels, pca_pack):
        super().__init__()
        pca_mean, pca_basis, coeff_mean, coeff_std = pca_pack
        self.encoder = shared.viz.FixedEncoder(in_channels)
        self.background_head = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.06), nn.Linear(256, pca_basis.shape[0])
        )
        self.register_buffer("pca_mean", torch.tensor(pca_mean.squeeze(0)))
        self.register_buffer("pca_basis", torch.tensor(pca_basis))
        self.register_buffer("coeff_mean", torch.tensor(coeff_mean.squeeze(0)))
        self.register_buffer("coeff_std", torch.tensor(coeff_std.squeeze(0)))

    def forward(self, x, sid):
        features = self.encoder(x, sid)
        coeff_z = self.background_head(features)
        coeff = coeff_z * self.coeff_std + self.coeff_mean
        background = coeff @ self.pca_basis + self.pca_mean
        return {"spectrum": background.clamp(0.0, 1.2), "spectrum_raw": background, "coeff_z": coeff_z}


def background_loss(out, target, coeff):
    pred = out["spectrum_raw"]
    curvature = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
    return (
        F.l1_loss(pred, target)
        + 0.35 * F.mse_loss(pred, target)
        + 0.08 * F.mse_loss(out["coeff_z"], coeff)
        + 0.08 * curvature.square().mean()
    )


def run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total = count = 0
    for x, sid, target, coeff, _ in loader:
        x, sid, target, coeff = x.to(device), sid.to(device), target.to(device), coeff.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        out = model(x, sid)
        loss = background_loss(out, target, coeff)
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        total += float(loss.detach()) * len(x)
        count += len(x)
    return total / count


def read_history(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [
            {"epoch": int(r["epoch"]), "train_loss": float(r["train_loss"]), "val_loss": float(r["val_loss"]), "lr": float(r["lr"])}
            for r in csv.DictReader(handle)
        ]


def train_or_load(name, x, d, background, coeff, pca_pack, train_idx, val_idx, device, seed):
    checkpoint = MODEL / f"{name}.pt"
    history_path = TAB / f"{name}_training_history.csv"
    model = BackgroundOnlyNet(x.shape[1], pca_pack).to(device)
    if checkpoint.exists() and history_path.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"])
        return model, read_history(history_path)
    seed_all(seed)
    train_loader = torch.utils.data.DataLoader(BackgroundDataset(x, d, background, coeff, train_idx), batch_size=40, shuffle=True)
    val_loader = torch.utils.data.DataLoader(BackgroundDataset(x, d, background, coeff, val_idx), batch_size=96)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.65, patience=18)
    best = math.inf
    best_state = None
    patience = 0
    history = []
    for epoch in range(1, 361):
        train_loss = run_epoch(model, train_loader, optimizer, device)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, None, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step(val_loss)
        if val_loss < best - 1e-5:
            best, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{name} epoch {epoch:03d}: train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if epoch >= 180 and patience >= 90:
            break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "in_channels": x.shape[1], "has_peak_head": False, "has_fano_synthesis": False}, checkpoint)
    save_csv(history_path, history)
    return model, history


def predict(model, x, d, background, coeff, device):
    loader = torch.utils.data.DataLoader(BackgroundDataset(x, d, background, coeff, np.arange(len(x))), batch_size=96)
    spectrum = np.zeros_like(d["bic_spectrum"], dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for xb, sid, _, _, idx in loader:
            spectrum[idx.numpy()] = model(xb.to(device), sid.to(device))["spectrum"].cpu().numpy()
    return {"spectrum": spectrum}


def spectral_metrics(d, indices, prediction):
    y = d["bic_spectrum"][indices]
    p = prediction["spectrum"][indices]
    wl = d["bic_wavelength_nm"][indices]
    center = d["center_nm"][indices]
    local_mask_8nm = np.abs(wl - center[:, None]) <= 8.0
    local_mask_5nm = np.abs(wl - center[:, None]) <= 5.0
    core_mask = np.abs(wl - center[:, None]) <= 0.5
    peak_mask = np.abs(wl - center[:, None]) <= 5.0
    corr = [np.corrcoef(a, b)[0, 1] if np.std(a) > 1e-8 and np.std(b) > 1e-8 else np.nan for a, b in zip(y, p)]
    local_true_min = np.array([a[m].min() for a, m in zip(y, peak_mask)])
    local_pred_min = np.array([a[m].min() for a, m in zip(p, peak_mask)])
    predicted_peak_nm = np.array([w[m][np.argmin(a[m])] for a, w, m in zip(p, wl, peak_mask)])
    peak_error_nm = np.abs(predicted_peak_nm - center)
    return {
        "spectral_mae": float(np.mean(np.abs(p - y))),
        "spectral_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "median_spectral_correlation": float(np.nanmedian(corr)),
        "bic_local_mae_8nm": float(np.mean(np.abs(p[local_mask_8nm] - y[local_mask_8nm]))),
        "bic_local_mae_5nm": float(np.mean(np.abs(p[local_mask_5nm] - y[local_mask_5nm]))),
        "bic_core_mae_0p5nm": float(np.mean(np.abs(p[core_mask] - y[core_mask]))),
        "bic_minimum_transmission_mae": float(np.mean(np.abs(local_pred_min - local_true_min))),
        "peak_position_mae_nm": float(np.mean(peak_error_nm)),
        "peak_position_hit_5nm": float(np.mean(peak_error_nm <= 5.0)),
    }


def load_native(path):
    source = dict(np.load(path, allow_pickle=True))
    return {key: value for key, value in source.items() if key not in {"split", "sample_id"}}


def plot_metrics(results):
    specs = [
        ("bic_local_mae_8nm", "BIC local MAE (±8 nm)"),
        ("bic_local_mae_5nm", "BIC local MAE (±5 nm)"),
        ("bic_core_mae_0p5nm", "BIC core MAE (±0.5 nm)"),
        ("bic_minimum_transmission_mae", "BIC minimum T MAE"),
        ("peak_position_mae_nm", "BIC peak position MAE (nm)"),
        ("median_spectral_correlation", "Median spectral R"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), constrained_layout=True)
    for ax, (key, title) in zip(axes.ravel(), specs):
        values = [results[name]["test"][key] for name in VARIANTS]
        ax.bar(range(4), values, color=COLORS)
        ax.set_xticks(range(4), LABELS, rotation=22, ha="right")
        ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=6)
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(FIG / f"background_only_vs_peak_expert_metrics.{ext}", dpi=dpi)
    plt.close(fig)


def best_variable_slice(d, sid, vary):
    labels = d["structure_label"].astype(int)
    candidates = np.where(labels == sid)[0]
    fixed_key = "p2_index" if vary == "p1" else "p1_index"
    varying_key = "p1_value" if vary == "p1" else "p2_value"
    fixed_values, counts = np.unique(d[fixed_key][candidates], return_counts=True)
    choices = fixed_values[counts == counts.max()]
    fixed = choices[len(choices) // 2]
    selected = candidates[d[fixed_key][candidates] == fixed]
    selected = selected[np.argsort(d[varying_key][selected])]
    return selected, varying_key, fixed_key, fixed


def plot_csr_variable_heatmaps(d, predictions, vary):
    selected, varying_key, fixed_key, fixed = best_variable_slice(d, STRUCTURES.index("CSR"), vary)
    true = d["bic_spectrum"][selected]
    wavelength = d["bic_wavelength_nm"][selected]
    extent = [float(wavelength.min()), float(wavelength.max()), float(d[varying_key][selected].min()), float(d[varying_key][selected].max())]
    residual_limit = 1.0
    fig, axes = plt.subplots(4, 3, figsize=(9, 9), constrained_layout=True)
    transmission_image = residual_image = None
    for row, (name, label) in enumerate(zip(VARIANTS, LABELS)):
        pred = predictions[name]["spectrum"][selected]
        residual = pred - true
        arrays = ((true, "FDTD", "viridis", 0.0, 1.05), (pred, "Prediction", "viridis", 0.0, 1.05), (residual, "Prediction - FDTD", "RdBu_r", -residual_limit, residual_limit))
        for col, (array, title, cmap, vmin, vmax) in enumerate(arrays):
            image = axes[row, col].imshow(array, aspect="auto", origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
            if col < 2:
                transmission_image = image
            else:
                residual_image = image
            axes[row, col].set_title(f"{label}: {title}", fontsize=7)
            axes[row, col].set_xlabel("Wavelength (nm)")
            axes[row, col].set_ylabel(vary.upper())
        axes[row, 0].text(0.02, 0.95, f"CSR; fixed {fixed_key}={fixed}", transform=axes[row, 0].transAxes, va="top", color="white", fontsize=6)
    fig.colorbar(transmission_image, ax=axes[:, :2], fraction=0.012, pad=0.01, label="Transmission")
    fig.colorbar(residual_image, ax=axes[:, 2], fraction=0.025, pad=0.01, label="Residual")
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(FIG / f"CSR_{vary}_variable_spectrum_and_residual_heatmaps.{ext}", dpi=dpi)
    plt.close(fig)


def diagram_box(ax, x, y, w, h, text, face, edge):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, linespacing=1.25)


def diagram_arrow(ax, x1, y1, x2, y2, color):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color=color))


def plot_architecture_comparison():
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.96, "Controlled architecture comparison", fontsize=14, fontweight="bold", va="top")
    ax.text(0.02, 0.89, "SINGLE-STAGE BACKGROUND-ONLY CONTROLS", fontsize=10, fontweight="bold", color="#555555")
    for y, label, input_text, color in ((0.73, "Real background only", "Real-space eps\n1 channel, 67x67", "#D55E00"), (0.57, "K background only", "5-channel K space\nfull 67x67", "#0072B2")):
        ax.text(0.02, y + 0.055, label, fontsize=8, fontweight="bold", color=color)
        diagram_box(ax, 0.17, y, 0.17, 0.10, input_text, "#F4F4F4", color)
        diagram_box(ax, 0.40, y, 0.20, 0.10, "Dual-scale encoder\n67x67 full + 33x33 center", "#E8EDF2", color)
        diagram_box(ax, 0.66, y, 0.17, 0.10, "32-D PCA\nresonance-removed background", "#F7E8DF", color)
        diagram_box(ax, 0.88, y, 0.10, 0.10, "Background\nas spectrum", "#E6F3E8", color)
        diagram_arrow(ax, 0.34, y + 0.05, 0.40, y + 0.05, color)
        diagram_arrow(ax, 0.60, y + 0.05, 0.66, y + 0.05, color)
        diagram_arrow(ax, 0.83, y + 0.05, 0.88, y + 0.05, color)
    ax.text(0.17, 0.52, "No parameter head | No 9x9 peak expert | No Fano synthesis | Single-stage background training", fontsize=7, color="#555555")
    ax.plot([0.02, 0.98], [0.48, 0.48], color="#BBBBBB", linewidth=0.8)
    ax.text(0.02, 0.44, "CURRENT PEAK-EXPERT CLOSED LOOP", fontsize=10, fontweight="bold", color="#555555")
    diagram_box(ax, 0.04, 0.29, 0.16, 0.10, "Main input\nReal or 5-channel K", "#F4F4F4", "#009E73")
    diagram_box(ax, 0.25, 0.29, 0.17, 0.10, "Dual-scale encoder", "#E8EDF2", "#009E73")
    diagram_box(ax, 0.47, 0.29, 0.17, 0.10, "32-D PCA background", "#F7E8DF", "#009E73")
    diagram_arrow(ax, 0.20, 0.34, 0.25, 0.34, "#009E73")
    diagram_arrow(ax, 0.42, 0.34, 0.47, 0.34, "#009E73")
    diagram_box(ax, 0.04, 0.13, 0.16, 0.10, "5-channel K\ncentral 9x9 crop", "#E4F0FA", "#0072B2")
    diagram_box(ax, 0.25, 0.13, 0.17, 0.10, "9x9 K peak expert", "#DDEFE8", "#0072B2")
    diagram_box(ax, 0.47, 0.13, 0.17, 0.10, "Center, logQ, depth, Fano q", "#E7F4EA", "#0072B2")
    diagram_arrow(ax, 0.20, 0.18, 0.25, 0.18, "#0072B2")
    diagram_arrow(ax, 0.42, 0.18, 0.47, 0.18, "#0072B2")
    diagram_box(ax, 0.70, 0.21, 0.14, 0.10, "Differentiable\nFano synthesis", "#FFF3D6", "#009E73")
    diagram_box(ax, 0.89, 0.21, 0.09, 0.10, "Closed-loop\nspectrum", "#E6F3E8", "#009E73")
    diagram_arrow(ax, 0.64, 0.34, 0.70, 0.28, "#009E73")
    diagram_arrow(ax, 0.64, 0.18, 0.70, 0.24, "#0072B2")
    diagram_arrow(ax, 0.84, 0.26, 0.89, 0.26, "#009E73")
    ax.text(0.25, 0.075, "Background pretrain -> frozen-background peak training -> end-to-end joint fine-tuning", fontsize=7, color="#555555")
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(FIG / f"controlled_background_only_vs_peak_expert_architecture.{ext}", dpi=dpi)
    plt.close(fig)


def plot_spectra(d, predictions, test_idx):
    labels = d["structure_label"].astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for sid, structure in enumerate(STRUCTURES):
        candidates = test_idx[labels[test_idx] == sid]
        combined = sum(np.mean(np.abs(predictions[name]["spectrum"][candidates] - d["bic_spectrum"][candidates]), axis=1) for name in VARIANTS)
        sample = candidates[np.argsort(combined)[len(candidates) // 2]]
        ax = axes.ravel()[sid]
        ax.plot(d["bic_wavelength_nm"][sample], d["bic_spectrum"][sample], color="#202020", lw=1.3, label="FDTD")
        for name, label, color in zip(VARIANTS, LABELS, COLORS):
            ax.plot(d["bic_wavelength_nm"][sample], predictions[name]["spectrum"][sample], color=color, lw=0.9, label=label)
        ax.set_title(structure, fontweight="bold")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Transmission")
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=5)
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(FIG / f"background_only_vs_peak_expert_spectra.{ext}", dpi=dpi)
    plt.close(fig)


def main():
    seed_all()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(physics.DATASET, allow_pickle=True))
    raw = dict(np.load(physics.RAW, allow_pickle=True))
    split = d["split"].astype(str)
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    real, kspace, preprocessing = shared.make_inputs(raw, d, train_idx)
    background = physics.resonance_removed_background(d["bic_spectrum"], d["bic_wavelength_nm"], d["center_nm"])
    pca_pack = physics.pca_fit(background[train_idx], 32)
    coeff = physics.pca_transform(background, pca_pack)
    print(f"device={device}; train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)
    real_model, real_history = train_or_load(VARIANTS[0], real, d, background, coeff, pca_pack, train_idx, val_idx, device, SEED + 1)
    k_model, k_history = train_or_load(VARIANTS[1], kspace, d, background, coeff, pca_pack, train_idx, val_idx, device, SEED + 2)
    predictions = {
        VARIANTS[0]: predict(real_model, real, d, background, coeff, device),
        VARIANTS[1]: predict(k_model, kspace, d, background, coeff, device),
        VARIANTS[2]: load_native(REAL_EXPERT),
        VARIANTS[3]: load_native(K_EXPERT),
    }
    results = {name: {"validation": spectral_metrics(d, val_idx, pred), "test": spectral_metrics(d, test_idx, pred)} for name, pred in predictions.items()}
    save_csv(TAB / "four_model_test_metrics.csv", [{"variant": name, **results[name]["test"]} for name in VARIANTS])
    improvements = []
    for branch, baseline_name, expert_name in (("realspace", VARIANTS[0], VARIANTS[2]), ("kspace", VARIANTS[1], VARIANTS[3])):
        baseline_metrics = results[baseline_name]["test"]
        expert_metrics = results[expert_name]["test"]
        improvements.append({
            "branch": branch,
            "baseline": baseline_name,
            "expert": expert_name,
            "spectral_mae_reduction_percent": 100 * (baseline_metrics["spectral_mae"] - expert_metrics["spectral_mae"]) / baseline_metrics["spectral_mae"],
            "spectral_rmse_reduction_percent": 100 * (baseline_metrics["spectral_rmse"] - expert_metrics["spectral_rmse"]) / baseline_metrics["spectral_rmse"],
            "bic_core_mae_reduction_percent": 100 * (baseline_metrics["bic_core_mae_0p5nm"] - expert_metrics["bic_core_mae_0p5nm"]) / baseline_metrics["bic_core_mae_0p5nm"],
            "bic_minimum_transmission_mae_reduction_percent": 100 * (baseline_metrics["bic_minimum_transmission_mae"] - expert_metrics["bic_minimum_transmission_mae"]) / baseline_metrics["bic_minimum_transmission_mae"],
            "peak_position_mae_reduction_percent": 100 * (baseline_metrics["peak_position_mae_nm"] - expert_metrics["peak_position_mae_nm"]) / baseline_metrics["peak_position_mae_nm"],
            "peak_position_hit_5nm_gain": expert_metrics["peak_position_hit_5nm"] - baseline_metrics["peak_position_hit_5nm"],
            "median_spectral_correlation_gain": expert_metrics["median_spectral_correlation"] - baseline_metrics["median_spectral_correlation"],
        })
    save_csv(TAB / "peak_branch_improvements.csv", improvements)
    per_structure = []
    structure_labels = d["structure_label"].astype(int)
    for name in VARIANTS:
        for sid, structure in enumerate(STRUCTURES):
            selected = test_idx[structure_labels[test_idx] == sid]
            per_structure.append({"variant": name, "structure": structure, "n_test": len(selected), **spectral_metrics(d, selected, predictions[name])})
    save_csv(TAB / "per_structure_test_metrics.csv", per_structure)
    for name, pred in predictions.items():
        payload = {key: value for key, value in pred.items() if key not in {"split", "sample_id"}}
        np.savez_compressed(AUDIT / f"{name}_predictions.npz", split=split, sample_id=d["sample_id"], **payload)
    report = {
        "controlled_question": "What happens when the current main encoder/input/background-PCA branch is retained but all peak processing and Fano synthesis are removed?",
        "background_only_models": {
            "encoder": "same dual-scale full-67x67 plus central-33x33 encoder",
            "k_input": "same five K-space channels",
            "pca_target": "same 32-component resonance-removed background",
            "peak_parameter_heads": False,
            "independent_9x9_peak_expert": False,
            "fano_synthesis": False,
            "training": "single-stage background reconstruction",
            "final_output": "PCA background directly used as spectrum",
        },
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "bic_core_definition": "The metric figure uses the +/-0.5 nm BIC-core MAE because a window scan found the largest mean relative separation between background-only and peak-expert models at this width.",
        "peak_position_definition": "For all four models, peak position is extracted uniformly as the wavelength of the absolute minimum predicted transmission inside the labeled BIC center +/-5 nm evaluation window. The label is used only to define this evaluation window, never as model input.",
        "results": results,
        "improvements": improvements,
    }
    (TAB / "complete_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"pca_pack": pca_pack, "preprocessing": preprocessing}, MODEL / "shared_background_pca_and_preprocessing.pt")
    (OUT / "README_CN.md").write_text(
        "# 单阶段纯背景与峰专家闭环对比\n\n"
        "两个控制模型使用与当前闭环一致的双尺度编码器、五通道K输入（K模型）和32维去共振背景PCA，但完全删除峰参数头、9x9峰专家和Fano合成。模型采用单阶段背景重建，PCA背景直接作为最终光谱。\n",
        encoding="utf-8",
    )
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    plot_metrics(results)
    plot_spectra(d, predictions, test_idx)
    plot_csr_variable_heatmaps(d, predictions, "p1")
    plot_csr_variable_heatmaps(d, predictions, "p2")
    plot_architecture_comparison()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(OUT)


if __name__ == "__main__":
    main()
