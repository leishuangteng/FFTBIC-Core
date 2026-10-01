from __future__ import annotations

import copy
import csv
import json
import math
import pickle
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 20260713
PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
DATASET = PROJECT / "03_DeepLearning/01_BIC_Window/01_Kspace_Final_Optimized/bic_window_kspace_7structure_dataset.npz"
RAW = PROJECT / "01_Data_and_Processed/00_Original_Data/01_numeric_arrays/noDCSR_9structures_original_spectra_eps_kspace.npz"
OUT = PROJECT / "03_DeepLearning/01_BIC_Window/08_True_Closed_Loop_Kspace_Fano_PCA"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODEL = OUT / "models"
AUDIT = OUT / "audit"
STRUCTURES = ["AC", "AD", "CSR", "DAN", "PX", "SR", "TY"]


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def ensure_dirs() -> None:
    for path in (OUT, FIG, TAB, MODEL, AUDIT):
        path.mkdir(parents=True, exist_ok=True)


def smooth_reflect(y: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    kernel = np.ones(window, np.float32) / window
    return np.stack([np.convolve(np.pad(row, (pad, pad), mode="reflect"), kernel, mode="valid") for row in y]).astype(np.float32)


def resonance_removed_background(y: np.ndarray, wl: np.ndarray, center_nm: np.ndarray, radius: int = 8) -> np.ndarray:
    background = y.astype(np.float32).copy()
    for i in range(len(y)):
        c = int(np.argmin(np.abs(wl[i] - center_nm[i])))
        lo = max(1, c - radius); hi = min(y.shape[1] - 2, c + radius)
        background[i, lo:hi + 1] = np.interp(np.arange(lo, hi + 1), [lo - 1, hi + 1], [y[i, lo - 1], y[i, hi + 1]])
    return smooth_reflect(background, 9)


def pca_fit(x: np.ndarray, n_components: int = 32):
    mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    _, _, vt = np.linalg.svd((x - mean).astype(np.float64), full_matrices=False)
    basis = vt[:n_components].astype(np.float32)
    coeff = ((x - mean) @ basis.T).astype(np.float32)
    coeff_mean = coeff.mean(axis=0, keepdims=True).astype(np.float32)
    coeff_std = np.maximum(coeff.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    return mean, basis, coeff_mean, coeff_std


def pca_transform(x: np.ndarray, pack):
    mean, basis, coeff_mean, coeff_std = pack
    return (((x - mean) @ basis.T - coeff_mean) / coeff_std).astype(np.float32)


def fit_fano_q_labels(y, background, wl, center, q_factor, depth):
    candidates = np.linspace(-4.0, 4.0, 81, dtype=np.float32)
    result = np.zeros(len(y), np.float32)
    for i in range(len(y)):
        step = float(np.median(np.abs(np.diff(wl[i]))))
        fwhm = math.sqrt((float(center[i]) / max(float(q_factor[i]), 5.0)) ** 2 + (0.42 * step) ** 2)
        gamma = max(0.5 * fwhm, 1e-4)
        local_weight = 1.0 + 3.0 * np.exp(-0.5 * ((wl[i] - center[i]) / max(5.0 * fwhm, 3.0 * step)) ** 2)
        best = (math.inf, 0.0)
        for fq in candidates:
            u = (wl[i] - center[i]) / gamma - fq
            shape = (u + fq) ** 2 / (1.0 + u ** 2) - 1.0
            pred = background[i] + depth[i] * shape
            score = float(np.mean(np.abs(pred - y[i]) * local_weight))
            if score < best[0]: best = (score, float(fq))
        result[i] = best[1]
    return result


def make_inputs(raw: dict[str, np.ndarray], d: dict[str, np.ndarray], train_idx: np.ndarray):
    idx = d["raw_index"].astype(int)
    phase = raw["fft_delta_phase"][idx]
    x = np.stack(
        [
            raw["fft_delta_real"][idx],
            raw["fft_delta_imag"][idx],
            raw["fft_delta_abs_log"][idx],
            np.sin(phase),
            np.cos(phase),
        ],
        axis=1,
    ).astype(np.float32)
    mean = x[train_idx].mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = np.maximum(x[train_idx].std(axis=(0, 2, 3), keepdims=True), 1e-6).astype(np.float32)
    x = np.clip((x - mean) / std, -8.0, 8.0).astype(np.float32)
    return x, mean, std


def structure_stats(values: np.ndarray, labels: np.ndarray, train_idx: np.ndarray):
    mean = np.zeros(7, np.float32)
    std = np.ones(7, np.float32)
    for sid in range(7):
        q = train_idx[labels[train_idx] == sid]
        mean[sid] = values[q].mean()
        std[sid] = max(float(values[q].std()), 1e-3)
    return mean, std


class ClosedLoopDataset(torch.utils.data.Dataset):
    def __init__(self, x, d, background, background_coeff, fano_q_target, indices):
        self.x = x
        self.sid = d["structure_label"].astype(np.int64)
        self.wl = d["bic_wavelength_nm"].astype(np.float32)
        self.y = d["bic_spectrum"].astype(np.float32)
        self.weight = d["spectrum_weight"].astype(np.float32)
        self.background = background.astype(np.float32)
        self.background_coeff = background_coeff.astype(np.float32)
        self.center = d["center_nm"].astype(np.float32)
        self.logq = np.log10(np.maximum(d["q_factor"].astype(np.float32), 1.0))
        self.depth = d["dip_depth"].astype(np.float32)
        self.fano_q_target = fano_q_target.astype(np.float32)
        self.indices = indices.astype(np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        return (
            torch.from_numpy(self.x[i]),
            torch.tensor(self.sid[i], dtype=torch.long),
            torch.from_numpy(self.wl[i]),
            torch.from_numpy(self.y[i]),
            torch.from_numpy(self.weight[i]),
            torch.from_numpy(self.background[i]),
            torch.from_numpy(self.background_coeff[i]),
            torch.tensor(self.center[i]),
            torch.tensor(self.logq[i]),
            torch.tensor(self.depth[i]),
            torch.tensor(self.fano_q_target[i]),
            torch.tensor(i, dtype=torch.long),
        )


class MultiChannelKEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.full = nn.Sequential(
            nn.Conv2d(5, 32, 5, padding=2), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, 112, 3, padding=1), nn.BatchNorm2d(112), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.low = nn.Sequential(
            nn.Conv2d(5, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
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


class NineByNineKExpert(nn.Module):
    """Peak expert constrained to the same central 9x9 K-space crop for all structures."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(5, 40, 3, padding=1), nn.BatchNorm2d(40), nn.GELU(),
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


class TrueClosedLoopFanoNet(nn.Module):
    def __init__(self, center_mean, center_std, logq_mean, logq_std, depth_mean, depth_std, pca_pack):
        super().__init__()
        pca_mean, pca_basis, coeff_mean, coeff_std = pca_pack
        self.encoder = MultiChannelKEncoder()
        self.background_head = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.06), nn.Linear(256, pca_basis.shape[0])
        )
        self.peak_expert = NineByNineKExpert()
        self.center_head = nn.Linear(128, 1)
        self.logq_head = nn.Linear(128, 1)
        self.depth_head = nn.Linear(128, 1)
        self.fano_q_head = nn.Linear(128, 1)
        self.register_buffer("center_mean", torch.tensor(center_mean))
        self.register_buffer("center_std", torch.tensor(center_std))
        self.register_buffer("logq_mean", torch.tensor(logq_mean))
        self.register_buffer("logq_std", torch.tensor(logq_std))
        self.register_buffer("depth_mean", torch.tensor(depth_mean))
        self.register_buffer("depth_std", torch.tensor(depth_std))
        self.register_buffer("pca_mean", torch.tensor(pca_mean.squeeze(0)))
        self.register_buffer("pca_basis", torch.tensor(pca_basis))
        self.register_buffer("coeff_mean", torch.tensor(coeff_mean.squeeze(0)))
        self.register_buffer("coeff_std", torch.tensor(coeff_std.squeeze(0)))

    def forward(self, x, sid, wl):
        h = self.encoder(x, sid)
        coeff_z = self.background_head(h)
        coeff = coeff_z * self.coeff_std + self.coeff_mean
        background = coeff @ self.pca_basis + self.pca_mean
        peak_h = self.peak_expert(x, sid)
        center_z = 3.0 * torch.tanh(self.center_head(peak_h).squeeze(1) / 3.0)
        logq_z = 3.0 * torch.tanh(self.logq_head(peak_h).squeeze(1) / 3.0)
        depth_z = 3.0 * torch.tanh(self.depth_head(peak_h).squeeze(1) / 3.0)
        center = self.center_mean[sid] + self.center_std[sid] * center_z
        logq = self.logq_mean[sid] + self.logq_std[sid] * logq_z
        depth = (self.depth_mean[sid] + self.depth_std[sid] * depth_z).clamp(0.05, 1.10)
        fano_q = 4.0 * torch.tanh(self.fano_q_head(peak_h).squeeze(1))

        q = torch.pow(10.0, logq).clamp(5.0, 6000.0)
        step = (wl[:, 1:] - wl[:, :-1]).abs().median(dim=1).values
        physical_fwhm = center.abs() / q
        effective_fwhm = torch.sqrt(physical_fwhm.square() + (0.42 * step).square())
        gamma = 0.5 * effective_fwhm
        # Standard Fano residual. The -q shift anchors its exact minimum at center_nm.
        u = (wl - center[:, None]) / gamma[:, None].clamp_min(1e-4) - fano_q[:, None]
        anchored_fano = (u + fano_q[:, None]).square() / (1.0 + u.square()) - 1.0
        residual = depth[:, None] * anchored_fano
        spectrum_raw = background + residual
        return {
            "spectrum_raw": spectrum_raw,
            "spectrum": spectrum_raw.clamp(0.0, 1.2),
            "background": background,
            "background_coeff_z": coeff_z,
            "residual": residual,
            "center_nm": center,
            "logq": logq,
            "q": q,
            "depth": depth,
            "fano_q": fano_q,
            "effective_fwhm_nm": effective_fwhm,
            "physical_fwhm_nm": physical_fwhm,
        }


def standardized_parameter_loss(out, sid, center, logq, depth, fano_q_target, model):
    center_t = (center - model.center_mean[sid]) / model.center_std[sid]
    center_p = (out["center_nm"] - model.center_mean[sid]) / model.center_std[sid]
    logq_t = (logq - model.logq_mean[sid]) / model.logq_std[sid]
    logq_p = (out["logq"] - model.logq_mean[sid]) / model.logq_std[sid]
    depth_t = (depth - model.depth_mean[sid]) / model.depth_std[sid]
    depth_p = (out["depth"] - model.depth_mean[sid]) / model.depth_std[sid]
    return (
        0.90 * F.smooth_l1_loss(center_p, center_t)
        + 0.30 * F.smooth_l1_loss(logq_p, logq_t)
        + 0.40 * F.smooth_l1_loss(depth_p, depth_t)
        + 0.12 * F.smooth_l1_loss(out["fano_q"] / 4.0, fano_q_target / 4.0)
    )


def closed_loop_loss(out, sid, wl, y, weight, center, logq, depth, fano_q_target, model, joint=True):
    pred = out["spectrum_raw"]
    local = torch.exp(-0.5 * ((wl - center[:, None]) / 8.0).square())
    w = 1.0 + 1.8 * local + 0.30 * weight
    spectral = ((pred - y).abs() * w).mean() + 0.45 * ((pred - y).square() * w).mean()
    derivative = F.l1_loss(pred[:, 1:] - pred[:, :-1], y[:, 1:] - y[:, :-1])
    curvature = F.l1_loss(pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2], y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2])
    outside = F.relu(-pred).square().mean() + F.relu(pred - 1.2).square().mean()
    params = standardized_parameter_loss(out, sid, center, logq, depth, fano_q_target, model)
    return spectral + 0.10 * derivative + 0.025 * curvature + 0.20 * outside + (0.80 if joint else 1.0) * params


def run_epoch(model, loader, optimizer, device, stage):
    training = optimizer is not None
    model.train(training)
    total = count = 0.0
    for batch in loader:
        x, sid, wl, y, weight, bg, bg_coeff, center, logq, depth, fano_q_target, _ = [v.to(device) for v in batch]
        if training:
            optimizer.zero_grad(set_to_none=True)
        out = model(x, sid, wl)
        if stage == "background":
            loss = F.l1_loss(out["background"], bg) + 0.35 * F.mse_loss(out["background"], bg) + 0.08 * F.mse_loss(out["background_coeff_z"], bg_coeff)
            loss = loss + 0.08 * (out["background"][:, 2:] - 2 * out["background"][:, 1:-1] + out["background"][:, :-2]).square().mean()
        else:
            loss = closed_loop_loss(out, sid, wl, y, weight, center, logq, depth, fano_q_target, model, joint=stage == "joint")
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            optimizer.step()
        total += float(loss.detach()) * len(x)
        count += len(x)
    return total / max(count, 1)


def set_stage(model, stage):
    for p in model.parameters():
        p.requires_grad = stage == "joint"
    if stage == "background":
        for module in (model.encoder, model.background_head):
            for p in module.parameters(): p.requires_grad = True
    elif stage == "peak":
        for module in (model.peak_expert, model.center_head, model.logq_head, model.depth_head, model.fano_q_head):
            for p in module.parameters(): p.requires_grad = True


def train_stage(model, train_loader, val_loader, device, stage, epochs, lr, min_epochs, patience_limit):
    set_stage(model, stage)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.65, patience=18)
    best = math.inf
    best_state = None
    patience = 0
    history = []
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, stage)
        with torch.no_grad(): va = run_epoch(model, val_loader, None, device, stage)
        history.append({"stage": stage, "epoch": epoch, "train_loss": tr, "val_loss": va, "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step(va)
        if va < best - 1e-5:
            best = va
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{stage} epoch {epoch:03d}: train={tr:.5f} val={va:.5f}", flush=True)
        if epoch >= min_epochs and patience >= patience_limit:
            break
    model.load_state_dict(best_state)
    return history


def predict(model, loader, n, device):
    keys = ["spectrum", "background", "residual"]
    arrays = {k: np.zeros((n, 160), np.float32) for k in keys}
    for k in ["center_nm", "logq", "q", "depth", "fano_q", "effective_fwhm_nm", "physical_fwhm_nm"]:
        arrays[k] = np.zeros(n, np.float32)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, sid, wl, *rest = batch
            idx = rest[-1]
            out = model(x.to(device), sid.to(device), wl.to(device))
            ii = idx.numpy()
            for k in arrays: arrays[k][ii] = out[k].cpu().numpy()
    return arrays


def metrics(d, idx, p):
    y = d["bic_spectrum"][idx]
    pred = p["spectrum"][idx]
    tc = d["center_nm"][idx]
    tq = np.log10(np.maximum(d["q_factor"][idx], 1))
    td = d["dip_depth"][idx]
    corr = [np.corrcoef(a, b)[0, 1] if np.std(a) > 1e-8 and np.std(b) > 1e-8 else np.nan for a, b in zip(y, pred)]
    return {
        "spectral_mae": float(np.mean(np.abs(pred - y))),
        "spectral_rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "median_spectral_correlation": float(np.nanmedian(corr)),
        "center_mae_nm": float(np.mean(np.abs(p["center_nm"][idx] - tc))),
        "center_hit_5nm": float(np.mean(np.abs(p["center_nm"][idx] - tc) <= 5.0)),
        "logq_rmse": float(np.sqrt(np.mean((p["logq"][idx] - tq) ** 2))),
        "logq_mae": float(np.mean(np.abs(p["logq"][idx] - tq))),
        "q_log_correlation": float(np.corrcoef(p["logq"][idx], tq)[0, 1]),
        "depth_rmse": float(np.sqrt(np.mean((p["depth"][idx] - td) ** 2))),
        "depth_mae": float(np.mean(np.abs(p["depth"][idx] - td))),
        "depth_correlation": float(np.corrcoef(p["depth"][idx], td)[0, 1]),
    }


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def make_plots(d, p, test_idx, history):
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for sid, name in enumerate(STRUCTURES):
        ax = axes.ravel()[sid]
        q = test_idx[d["structure_label"][test_idx] == sid]
        i = q[np.argmin(np.mean(np.abs(p["spectrum"][q] - d["bic_spectrum"][q]), axis=1))]
        ax.plot(d["bic_wavelength_nm"][i], d["bic_spectrum"][i], color="#222222", lw=1.1, label="FDTD")
        ax.plot(d["bic_wavelength_nm"][i], p["background"][i], color="#999999", lw=.8, ls="--", label="K background")
        ax.plot(d["bic_wavelength_nm"][i], p["spectrum"][i], color="#0072B2", lw=1.0, label="closed loop")
        ax.axvline(p["center_nm"][i], color="#D55E00", lw=.7, ls=":")
        ax.set_title(name, fontweight="bold"); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Transmission")
    axes.ravel()[7].axis("off"); axes.ravel()[0].legend(frameon=False, fontsize=6)
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"closed_loop_test_spectra.{ext}", dpi=dpi)
    plt.close(fig)

    fig, ax = plt.subplots(3, 7, figsize=(12, 5.6), constrained_layout=True)
    labels = d["structure_label"][test_idx]
    true_values = [d["center_nm"][test_idx], np.log10(np.maximum(d["q_factor"][test_idx], 1)), d["dip_depth"][test_idx]]
    pred_values = [p["center_nm"][test_idx], p["logq"][test_idx], p["depth"][test_idx]]
    colors = ["#0072B2", "#009E73", "#D55E00"]
    for row in range(3):
        for sid, name in enumerate(STRUCTURES):
            q = labels == sid; a = ax[row, sid]; x = true_values[row][q]; y = pred_values[row][q]
            a.scatter(x, y, s=13, color=colors[row]); lo = min(x.min(), y.min()); hi = max(x.max(), y.max()); a.plot([lo, hi], [lo, hi], "k--", lw=.6)
            a.set_title(name if row == 0 else "", fontweight="bold"); a.set_xlabel("True"); a.set_ylabel(["Center (nm)", "log10(Q)", "Depth"][row])
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"closed_loop_parameter_scatter.{ext}", dpi=dpi)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.2), constrained_layout=True)
    offset = 0
    for stage in ("background", "peak", "joint"):
        rows = [r for r in history if r["stage"] == stage]
        x = np.arange(offset + 1, offset + len(rows) + 1)
        ax.plot(x, [r["train_loss"] for r in rows], lw=.8, label=f"{stage} train")
        ax.plot(x, [r["val_loss"] for r in rows], lw=1.0, label=f"{stage} val")
        offset += len(rows); ax.axvline(offset, color="#BBBBBB", lw=.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_yscale("log"); ax.legend(frameon=False, ncol=3, fontsize=6)
    for ext, dpi in [("svg", None), ("png", 300)]: fig.savefig(FIG / f"closed_loop_training_history.{ext}", dpi=dpi)
    plt.close(fig)


def main():
    seed_all(); ensure_dirs()
    d = dict(np.load(DATASET, allow_pickle=True)); raw = dict(np.load(RAW, allow_pickle=True))
    split = d["split"].astype(str); train_idx = np.where(split == "train")[0]; val_idx = np.where(split == "val")[0]; test_idx = np.where(split == "test")[0]
    labels = d["structure_label"].astype(int)
    x, input_mean, input_std = make_inputs(raw, d, train_idx)
    background = resonance_removed_background(d["bic_spectrum"].astype(np.float32), d["bic_wavelength_nm"].astype(np.float32), d["center_nm"].astype(np.float32))
    pca_pack = pca_fit(background[train_idx], n_components=32)
    background_coeff = pca_transform(background, pca_pack)
    fano_q_target = fit_fano_q_labels(d["bic_spectrum"], background, d["bic_wavelength_nm"], d["center_nm"], d["q_factor"], d["dip_depth"])
    center = d["center_nm"].astype(np.float32); logq = np.log10(np.maximum(d["q_factor"].astype(np.float32), 1)); depth = d["dip_depth"].astype(np.float32)
    cm, cs = structure_stats(center, labels, train_idx); qm, qs = structure_stats(logq, labels, train_idx); dm, ds = structure_stats(depth, labels, train_idx)
    model = TrueClosedLoopFanoNet(cm, cs, qm, qs, dm, ds, pca_pack)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    train_loader = torch.utils.data.DataLoader(ClosedLoopDataset(x, d, background, background_coeff, fano_q_target, train_idx), batch_size=40, shuffle=True)
    val_loader = torch.utils.data.DataLoader(ClosedLoopDataset(x, d, background, background_coeff, fano_q_target, val_idx), batch_size=96)
    all_loader = torch.utils.data.DataLoader(ClosedLoopDataset(x, d, background, background_coeff, fano_q_target, np.arange(len(x))), batch_size=96)

    history = []
    history += train_stage(model, train_loader, val_loader, device, "background", 260, 8e-4, 140, 70)
    history += train_stage(model, train_loader, val_loader, device, "peak", 360, 7e-4, 180, 90)
    history += train_stage(model, train_loader, val_loader, device, "joint", 420, 1.5e-4, 220, 110)
    p = predict(model, all_loader, len(x), device)

    result = {
        "model": "true_closed_loop_multichannel_kspace_PCA_background_plus_differentiable_standard_fano",
        "closed_loop": True,
        "inference_inputs": ["fft_delta_real", "fft_delta_imag", "fft_delta_abs_log", "sin_phase", "cos_phase", "structure_id", "wavelength_grid"],
        "peak_expert_input": "central 9x9 K-space crop for every structure",
        "background_decoder": "32-component resonance-removed background PCA",
        "peak_heads": "shared 9x9 encoder and shared parameter heads with structure embedding",
        "forbidden_inputs_absent": ["P1", "P2", "true_center", "true_Q", "true_depth"],
        "synthesis": "K-PCA-background + standard Fano(center-anchored minimum, Q-derived width, depth, fitted Fano-q supervision)",
        "training": "background pretrain -> frozen-background peak training -> end-to-end joint fine-tuning",
        "validation": metrics(d, val_idx, p),
        "test": metrics(d, test_idx, p),
    }
    (TAB / "final_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    for sid, name in enumerate(STRUCTURES):
        q = test_idx[labels[test_idx] == sid]
        rows.append({"structure": name, "n_test": len(q), **metrics(d, q, p)})
    save_csv(TAB / "per_structure_test_metrics.csv", rows)
    save_csv(TAB / "training_history.csv", history)
    np.savez_compressed(AUDIT / "closed_loop_predictions.npz", split=split, sample_id=d["sample_id"], **p)
    torch.save({"state_dict": model.state_dict(), "input_mean": input_mean, "input_std": input_std, "architecture": result["model"]}, MODEL / "true_closed_loop_kspace_fano.pt")
    with (MODEL / "preprocessing.pkl").open("wb") as f: pickle.dump({"input_mean": input_mean, "input_std": input_std, "structures": STRUCTURES}, f)
    make_plots(d, p, test_idx, history)
    print(json.dumps(result, indent=2, ensure_ascii=False)); print(OUT)


if __name__ == "__main__":
    main()
