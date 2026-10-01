from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 20260717
STRUCTURES = ["AC", "AD", "CSR", "DAN", "PX", "SR", "TY"]
PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
DATASET = PROJECT_ROOT / "01_Data_and_Processed" / "01_Processed_For_DeepLearning" / "strict_split"
OUT = PROJECT_ROOT / "03_DeepLearning" / "03_Inverse_Design" / "01_Spectrum_Kspace_Real_vs_Direct_7structures_67_Strict_20260915"
REALSPACE_CMAP = LinearSegmentedColormap.from_list(
    "si_pink_purple",
    ["#F8DCE8", "#E9B6D1", "#C96BAF", "#A03C92", "#7A1F78"],
    N=256,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_data(dataset_root: Path = DATASET) -> dict[str, np.ndarray]:
    """Merge the current strict 67x67 split files in canonical row order."""
    root = Path(dataset_root)
    parts: list[tuple[str, dict[str, np.ndarray]]] = []
    for split_name in ("train", "val", "test"):
        path = root / "realspace" / f"{split_name}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        part = dict(np.load(path, allow_pickle=True))
        n = len(part["full_dataset_index"])
        if tuple(part["x_realspace_raw"].shape[1:]) != (67, 67):
            raise RuntimeError(f"Expected 67x67 real-space data, found {part['x_realspace_raw'].shape}")
        if part["bic_spectrum"].ndim != 2 or part["bic_wavelength_nm"].shape != part["bic_spectrum"].shape:
            raise RuntimeError(f"Spectrum/wavelength shape mismatch in {path}")
        if len(part["structure_order"]) != len(STRUCTURES):
            raise RuntimeError("Unexpected structure_order length")
        parts.append((split_name, part))

    structure_order = [str(x) for x in parts[0][1]["structure_order"].tolist()]
    if structure_order != STRUCTURES:
        raise RuntimeError(f"Unexpected structure order: {structure_order}")

    full_index = np.concatenate([part["full_dataset_index"].astype(np.int64) for _, part in parts])
    if len(np.unique(full_index)) != len(full_index) or not np.array_equal(np.sort(full_index), np.arange(len(full_index), dtype=np.int64)):
        raise RuntimeError("Strict split full_dataset_index is not a unique 0..N-1 cover")
    order = np.argsort(full_index)
    d: dict[str, np.ndarray] = {}
    row_keys = set()
    for _, part in parts:
        n = len(part["full_dataset_index"])
        row_keys.update(key for key, value in part.items() if getattr(value, "ndim", 0) >= 1 and value.shape[0] == n)
    for key in sorted(row_keys):
        d[key] = np.concatenate([part[key] for _, part in parts], axis=0)[order]
    d["structure_order"] = np.asarray(STRUCTURES)
    d["global_sample_id"] = d["sample_id"].astype(str)
    d["raw_index"] = d["full_dataset_index"].astype(np.int64)

    if len(d["bic_spectrum"]) != 2015 or d["bic_spectrum"].shape[1] != 2001:
        raise RuntimeError(f"Expected current 2015x2001 BIC spectra, found {d['bic_spectrum'].shape}")
    counts = {name: int(np.sum(d["split"].astype(str) == name)) for name in ("train", "val", "test")}
    if counts != {"train": 1556, "val": 238, "test": 221}:
        raise RuntimeError(f"Unexpected strict split counts: {counts}")

    eps67 = d["x_realspace_raw"].astype(np.float32)
    lo, hi = float(eps67.min()), float(eps67.max())
    d["real_mask"] = (eps67 > (lo + hi) / 2.0).astype(np.float32)
    return d


def geometry_hashes(masks: np.ndarray) -> np.ndarray:
    return np.array([hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in masks])


class InverseDataset(torch.utils.data.Dataset):
    def __init__(self, d: dict[str, np.ndarray], indices: np.ndarray):
        self.spectrum = d["bic_spectrum"].astype(np.float32)
        wavelength = d["bic_wavelength_nm"].astype(np.float32)
        self.wavelength = ((wavelength - wavelength.mean(axis=1, keepdims=True)) / np.maximum(wavelength.std(axis=1, keepdims=True), 1e-6)).astype(np.float32)
        self.mask = d["real_mask"].astype(np.float32)
        self.label = d["structure_label"].astype(np.int64)
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        i = int(self.indices[item])
        x = np.stack([self.spectrum[i], self.wavelength[i]], axis=0)
        return torch.from_numpy(x), torch.from_numpy(self.mask[i]), torch.tensor(self.label[i]), torch.tensor(i)


class SpectrumEncoder(nn.Module):
    """Same four-block 1D backbone family as the existing seven-class inverse model."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 56, 5, padding=2), nn.BatchNorm1d(56), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(56, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(96, 112, 3, padding=1), nn.BatchNorm1d(112), nn.GELU(),
        )
        self.project = nn.Sequential(nn.Linear(224, 256), nn.GELU(), nn.Dropout(0.08), nn.Linear(256, 192), nn.GELU())
        self.classifier = nn.Linear(192, len(STRUCTURES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.features(x)
        pooled = torch.cat([F.adaptive_avg_pool1d(z, 1).squeeze(-1), F.adaptive_max_pool1d(z, 1).squeeze(-1)], dim=1)
        latent = self.project(pooled)
        return latent, self.classifier(latent)


class DirectRealModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrumEncoder()
        self.seed = nn.Sequential(nn.Linear(192 + len(STRUCTURES), 128 * 9 * 9), nn.GELU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.ConvTranspose2d(96, 48, 4, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 1, 5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        latent, class_logits = self.encoder(x)
        class_prob = class_logits.softmax(dim=1)
        z = self.seed(torch.cat([latent, class_prob], dim=1)).view(-1, 128, 9, 9)
        logits = self.decoder(z)[:, 0, :67, :67]
        return {"real_logits": logits, "class_logits": class_logits}


class KspaceIFFTModel(nn.Module):
    """Predict a complex orthonormal rFFT, then reconstruct real space by irFFT."""

    def __init__(self, k_mean: torch.Tensor, k_scale: torch.Tensor):
        super().__init__()
        self.encoder = SpectrumEncoder()
        self.head = nn.Sequential(
            nn.Linear(192 + len(STRUCTURES), 512), nn.GELU(), nn.Dropout(0.08),
            nn.Linear(512, 2 * 67 * 34),
        )
        self.register_buffer("k_mean", k_mean)
        self.register_buffer("k_scale", k_scale)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        latent, class_logits = self.encoder(x)
        class_prob = class_logits.softmax(dim=1)
        k_norm = self.head(torch.cat([latent, class_prob], dim=1)).view(-1, 2, 67, 34)
        k_pair = k_norm * self.k_scale + self.k_mean
        k_complex = torch.complex(k_pair[:, 0], k_pair[:, 1])
        real_logits = torch.fft.irfft2(k_complex, s=(67, 67), norm="ortho")
        return {"real_logits": real_logits, "class_logits": class_logits, "k_norm": k_norm}


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = logits.sigmoid()
    intersection = (prob * target).sum(dim=(1, 2))
    denom = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean()


def epoch(model, loader, optimizer, device, pos_weight, k_target_norm, class_weight, loss_mode):
    training = optimizer is not None
    model.train(training)
    sums = {"loss": 0.0, "bce": 0.0, "dice": 0.0, "class": 0.0, "k": 0.0}
    n = 0
    for spectrum, mask, label, index in loader:
        spectrum, mask, label = spectrum.to(device), mask.to(device), label.to(device)
        with torch.set_grad_enabled(training):
            out = model(spectrum)
            cls = F.cross_entropy(out["class_logits"], label, weight=class_weight)
            kl = torch.zeros((), device=device)
            if "k_norm" in out:
                kt = k_target_norm[index.numpy()].to(device)
                kl = F.smooth_l1_loss(out["k_norm"], kt)
            if loss_mode == "k_only":
                # No real-space BCE/Dice contributes to this optimization.
                bce = torch.zeros((), device=device)
                dl = torch.zeros((), device=device)
                loss = kl + 0.20 * cls
            else:
                bce = F.binary_cross_entropy_with_logits(out["real_logits"], mask, pos_weight=pos_weight)
                dl = dice_loss(out["real_logits"], mask)
                loss = bce + 0.75 * dl + 0.20 * cls
                if loss_mode == "k_real_joint":
                    loss = loss + 0.08 * kl
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        batch = len(mask)
        n += batch
        for key, value in [("loss", loss), ("bce", bce), ("dice", dl), ("class", cls), ("k", kl)]:
            sums[key] += float(value.detach()) * batch
    return {key: value / n for key, value in sums.items()}


def predict(model, loader, device):
    model.eval()
    probs, class_logits, indices = [], [], []
    with torch.no_grad():
        for spectrum, _, _, index in loader:
            out = model(spectrum.to(device))
            probs.append(out["real_logits"].sigmoid().cpu().numpy())
            class_logits.append(out["class_logits"].cpu().numpy())
            indices.append(index.numpy())
    return np.concatenate(indices), np.concatenate(probs), np.concatenate(class_logits)


def metrics(mask: np.ndarray, prob: np.ndarray, label: np.ndarray, class_logits: np.ndarray) -> dict[str, float]:
    pred = prob >= 0.5
    true = mask >= 0.5
    inter = np.logical_and(pred, true).sum(axis=(1, 2))
    union = np.logical_or(pred, true).sum(axis=(1, 2))
    dice = (2 * inter + 1) / (pred.sum(axis=(1, 2)) + true.sum(axis=(1, 2)) + 1)
    iou = (inter + 1) / (union + 1)
    return {
        "n": int(len(mask)),
        "pixel_accuracy": float((pred == true).mean()),
        "foreground_iou_mean": float(iou.mean()),
        "foreground_iou_median": float(np.median(iou)),
        "dice_mean": float(dice.mean()),
        "probability_mae": float(np.abs(prob - mask).mean()),
        "aux_class_accuracy": float((class_logits.argmax(axis=1) == label).mean()),
        "exact_mask_accuracy": float(np.all(pred == true, axis=(1, 2)).mean()),
    }


def train_model(name, model, loaders, device, pos_weight, k_target_norm, class_weight, epochs, patience, loss_mode):
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=2e-6)
    best, best_state, stale, history = float("inf"), None, 0, []
    started = time.time()
    for ep in range(1, epochs + 1):
        tr = epoch(model, loaders["train"], optimizer, device, pos_weight, k_target_norm, class_weight, loss_mode)
        with torch.no_grad():
            va = epoch(model, loaders["val"], None, device, pos_weight, k_target_norm, class_weight, loss_mode)
        scheduler.step(va["loss"])
        row = {"epoch": ep, "lr": optimizer.param_groups[0]["lr"], **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        if va["loss"] < best - 1e-5:
            best, stale = va["loss"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if ep == 1 or ep % 10 == 0:
            print(f"{name} epoch {ep:03d}: train={tr['loss']:.4f} val={va['loss']:.4f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_state)
    return history, best_state, time.time() - started


def make_figures(histories, predictions, d, test_idx, table_dir, figure_dir):
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.8})
    colors = {
        "spectrum_to_kspace_to_real": "#0072B2",
        "spectrum_to_kspace_to_real_konly": "#009E73",
        "spectrum_direct_to_real": "#D55E00",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    for name, hist in histories.items():
        axes[0].plot([r["epoch"] for r in hist], [r["train_loss"] for r in hist], color=colors[name], alpha=0.45, label=f"{name} train")
        axes[0].plot([r["epoch"] for r in hist], [r["val_loss"] for r in hist], color=colors[name], label=f"{name} validation")
    axes[0].set(xlabel="Epoch", ylabel="Route-specific loss", title="Training history")
    axes[0].legend(frameon=False, fontsize=6)
    names = list(predictions)
    metric_rows = list(csv.DictReader((table_dir / "test_metrics.csv").open(encoding="utf-8-sig")))
    all_rows = {r["route"]: r for r in metric_rows if r["subset"] == "all_test"}
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, [float(all_rows[n]["foreground_iou_mean"]) for n in names], 0.36, label="IoU", color=[colors[n] for n in names])
    axes[1].bar(x + 0.18, [float(all_rows[n]["dice_mean"]) for n in names], 0.36, label="Dice", color=[colors[n] for n in names], alpha=0.55)
    axes[1].set_xticks(x, ["K + real loss", "K-only loss", "Direct real loss"])
    axes[1].set_ylim(0, 1)
    axes[1].set(ylabel="Score", title="Held-out reconstruction")
    axes[1].legend(frameon=False)
    for ext, dpi in [("png", 300), ("svg", None)]:
        fig.savefig(figure_dir / f"training_and_test_comparison.{ext}", dpi=dpi)
    plt.close(fig)

    # One representative per structure, selected by median direct-route IoU.
    direct = predictions["spectrum_direct_to_real"][0]
    true = d["real_mask"][test_idx]
    direct_bin = direct >= 0.5
    direct_iou = (np.logical_and(direct_bin, true).sum((1, 2)) + 1) / (np.logical_or(direct_bin, true).sum((1, 2)) + 1)
    chosen = []
    labels = d["structure_label"][test_idx]
    for sid in range(7):
        local = np.where(labels == sid)[0]
        chosen.append(local[np.argsort(direct_iou[local])[len(local) // 2]])
    fig, axes = plt.subplots(7, 4, figsize=(7.2, 11.0), constrained_layout=True)
    col_titles = ["Ground truth", "K + real loss", "K-only loss", "Direct real loss"]
    for row, local in enumerate(chosen):
        arrays = [
            true[local],
            predictions["spectrum_to_kspace_to_real"][0][local],
            predictions["spectrum_to_kspace_to_real_konly"][0][local],
            direct[local],
        ]
        for col, arr in enumerate(arrays):
            axes[row, col].imshow(arr, cmap=REALSPACE_CMAP, vmin=0, vmax=1, interpolation="nearest")
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col])
        axes[row, 0].set_ylabel(STRUCTURES[row], rotation=0, labelpad=18, va="center")
    for ext, dpi in [("png", 300), ("svg", None)]:
        fig.savefig(figure_dir / f"representative_test_reconstructions.{ext}", dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.patience = 2, 2
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sub in ["models", "tables", "audit", "figures"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    d = load_data()
    split = np.array([str(x) for x in d["split"].tolist()])
    idx = {s: np.where(split == s)[0] for s in ["train", "val", "test"]}
    loaders = {s: torch.utils.data.DataLoader(InverseDataset(d, idx[s]), batch_size=args.batch_size if s == "train" else 128, shuffle=s == "train", num_workers=0) for s in idx}

    train_mask = torch.from_numpy(d["real_mask"][idx["train"]])
    foreground = float(train_mask.mean())
    pos_weight = torch.tensor(min(5.0, (1.0 - foreground) / max(foreground, 1e-6)), device=device)
    counts = np.bincount(d["structure_label"][idx["train"]], minlength=7).astype(np.float32)
    class_weight = torch.tensor(counts.sum() / (7 * counts), device=device)

    target_logits = torch.where(torch.from_numpy(d["real_mask"]) > 0.5, torch.tensor(4.0), torch.tensor(-4.0))
    k_complex = torch.fft.rfft2(target_logits, norm="ortho")
    k_pair = torch.stack([k_complex.real, k_complex.imag], dim=1)
    k_mean = k_pair[idx["train"]].mean(dim=0, keepdim=True)
    k_scale = k_pair[idx["train"]].std(dim=0, keepdim=True).clamp_min(0.05)
    k_target_norm = ((k_pair - k_mean) / k_scale).float()

    model_factories = {
        "spectrum_to_kspace_to_real": (lambda: KspaceIFFTModel(k_mean, k_scale), "k_real_joint"),
        "spectrum_to_kspace_to_real_konly": (lambda: KspaceIFFTModel(k_mean, k_scale), "k_only"),
        "spectrum_direct_to_real": (DirectRealModel, "real_only"),
    }
    histories, predictions, summary = {}, {}, {}
    for name, (factory, loss_mode) in model_factories.items():
        set_seed(args.seed)
        model = factory().to(device)
        print(f"Training {name} on {device}; parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
        history, state, seconds = train_model(
            name, model, loaders, device, pos_weight, k_target_norm,
            class_weight, args.epochs, args.patience, loss_mode,
        )
        histories[name] = history
        torch.save({"state_dict": state, "structures": STRUCTURES, "seed": args.seed, "route": name, "loss_mode": loss_mode}, OUT / "models" / f"{name}.pt")
        save_csv(OUT / "tables" / f"{name}_training_history.csv", history)
        order, prob, logits = predict(model, loaders["test"], device)
        if not np.array_equal(order, idx["test"]):
            raise RuntimeError("Prediction order changed")
        predictions[name] = (prob, logits)
        summary[name] = {"parameters": sum(p.numel() for p in model.parameters()), "loss_mode": loss_mode, "epochs_run": len(history), "best_val_loss": min(r["val_loss"] for r in history), "training_seconds": seconds}

    hashes = geometry_hashes(d["real_mask"])
    train_hash = set(hashes[idx["train"]].tolist())
    novel_local = np.array([i for i, global_i in enumerate(idx["test"]) if hashes[global_i] not in train_hash], dtype=np.int64)
    rows, per_structure = [], []
    for name, (prob, logits) in predictions.items():
        subsets = {"all_test": np.arange(len(idx["test"])), "novel_geometry_test": novel_local}
        for subset_name, local in subsets.items():
            m = metrics(d["real_mask"][idx["test"]][local], prob[local], d["structure_label"][idx["test"]][local], logits[local])
            rows.append({"route": name, "subset": subset_name, **m})
        for sid, structure in enumerate(STRUCTURES):
            local = np.where(d["structure_label"][idx["test"]] == sid)[0]
            per_structure.append({"route": name, "structure": structure, **metrics(d["real_mask"][idx["test"]][local], prob[local], d["structure_label"][idx["test"]][local], logits[local])})
        np.savez_compressed(OUT / "audit" / f"{name}_test_predictions.npz", test_index=idx["test"], sample_id=d["global_sample_id"][idx["test"]], true_mask=d["real_mask"][idx["test"]], predicted_probability=prob, predicted_class_logits=logits)
    save_csv(OUT / "tables" / "test_metrics.csv", rows)
    save_csv(OUT / "tables" / "per_structure_test_metrics.csv", per_structure)

    true_test = d["real_mask"][idx["test"]] >= 0.5
    def sample_iou(probability):
        binary = probability >= 0.5
        intersection = np.logical_and(binary, true_test).sum(axis=(1, 2))
        union = np.logical_or(binary, true_test).sum(axis=(1, 2))
        return (intersection + 1) / (union + 1)
    route_iou = {name: sample_iou(value[0]) for name, value in predictions.items()}
    paired_comparisons = []
    comparison_pairs = [
        ("spectrum_to_kspace_to_real_konly", "spectrum_to_kspace_to_real"),
        ("spectrum_direct_to_real", "spectrum_to_kspace_to_real"),
        ("spectrum_direct_to_real", "spectrum_to_kspace_to_real_konly"),
    ]
    for comparison_index, (left, right) in enumerate(comparison_pairs):
        paired_delta = route_iou[left] - route_iou[right]
        bootstrap_rng = np.random.default_rng(args.seed + comparison_index)
        bootstrap_mean = np.array([
            bootstrap_rng.choice(paired_delta, len(paired_delta), replace=True).mean()
            for _ in range(10000)
        ])
        paired_comparisons.append({
            "comparison": f"{left} minus {right}",
            "metric": "per-sample foreground IoU",
            "n": int(len(paired_delta)),
            "mean_difference": float(paired_delta.mean()),
            "bootstrap_95ci_low": float(np.quantile(bootstrap_mean, 0.025)),
            "bootstrap_95ci_high": float(np.quantile(bootstrap_mean, 0.975)),
            "left_better_fraction": float((paired_delta > 0).mean()),
            "bootstrap_resamples": 10000,
            "interpretation": "single-seed paired descriptive comparison; not a multi-seed architecture significance test",
        })
    save_csv(OUT / "tables" / "paired_route_comparison.csv", paired_comparisons)

    provenance = {
        "status": "smoke" if args.smoke else "complete",
        "scientific_scope": "seven-structure BIC-window spectrum inverse reconstruction",
        "structures": STRUCTURES,
        "dataset": str(DATASET),
        "raw_realspace_source": str(DATASET / "realspace"),
        "split": {k: len(v) for k, v in idx.items()},
        "test_geometry_overlap_with_train": int(len(idx["test"]) - len(novel_local)),
        "novel_geometry_test_n": int(len(novel_local)),
        "input": "current BIC spectrum[2001] + normalized wavelength[2001]",
        "target": "binary 67x67 eps2d mask from the current 67x67 real-space package",
        "label_use": "auxiliary seven-class supervision and predicted class probabilities; no ground-truth label supplied to decoder at inference",
        "routes": {
            "spectrum_to_kspace_to_real": "complex rFFT2 prediction and irFFT2; optimized with K-space plus real-space reconstruction losses",
            "spectrum_to_kspace_to_real_konly": "complex rFFT2 prediction and irFFT2; optimized with K-space reconstruction loss only, plus shared auxiliary class loss",
            "spectrum_direct_to_real": "transpose-convolution real-space decoder optimized with real-space reconstruction losses",
        },
        "losses": {
            "spectrum_to_kspace_to_real": "weighted BCE(real) + 0.75 Dice(real) + 0.08 SmoothL1(K) + 0.20 class CE",
            "spectrum_to_kspace_to_real_konly": "SmoothL1(K) + 0.20 class CE; no real-space BCE or Dice",
            "spectrum_direct_to_real": "weighted BCE(real) + 0.75 Dice(real) + 0.20 class CE",
        },
        "foreground_fraction_train": foreground,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "model_training": summary,
        "test_metrics": rows,
        "paired_route_comparisons": paired_comparisons,
        "limitations": [
            "The inverse spectrum-to-geometry map is non-unique; one paired target is learned for each spectrum.",
            "The fixed random split contains repeated 67x67 geometries across splits, so novel_geometry_test is reported separately.",
            "This experiment reconstructs dielectric masks, not continuous fabrication parameters and not unseen topology classes.",
        ],
    }
    (OUT / "tables" / "complete_metrics.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figures(histories, predictions, d, idx["test"], OUT / "tables", OUT / "figures")
    print(json.dumps({"status": provenance["status"], "metrics": rows, "output": str(OUT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
