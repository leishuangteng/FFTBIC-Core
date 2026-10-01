from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.nn import functional as F


PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
# Shared network/loss implementations are bundled locally.
OLD_PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
FINAL = PROJECT / "shared"
OUT = PROJECT / "03_DeepLearning/01_BIC_Window/Four_Model_Strict_Current2015_20260914_seed20260717"
DATASET = PROJECT / "01_Data_and_Processed/01_Processed_For_DeepLearning/strict_split"

sys.path.insert(0, str(FINAL / "code"))

import train_true_closed_loop_kspace_fano_pca as physics  # noqa: E402
import train_correct_real_k_kexpert_comparison as direct  # noqa: E402
import train_controlled_background_only_vs_peak_expert as controlled  # noqa: E402


STRUCTURES = tuple(physics.STRUCTURES)
SEEDS = (20260717, 20260718, 20260719, 20260720, 20260721)
VARIANTS = (
    "real_background_only",
    "k_background_only",
    "real_plus_9x9_k_peak",
    "k_plus_9x9_k_peak",
)
LABELS = {
    "real_background_only": "Real bg only",
    "k_background_only": "K bg only",
    "real_plus_9x9_k_peak": "Real + K peak",
    "k_plus_9x9_k_peak": "K + K peak",
}
COLORS = {
    "real_background_only": "#D55E00",
    "k_background_only": "#0072B2",
    "real_plus_9x9_k_peak": "#009E73",
    "k_plus_9x9_k_peak": "#CC79A7",
}
BACKGROUND_VARIANTS = {"real_background_only", "k_background_only"}
EXPERT_VARIANTS = {"real_plus_9x9_k_peak", "k_plus_9x9_k_peak"}
THRESHOLDS = (0.05, 0.04, 0.03)
BATCH_SIZE = 40
BACKGROUND_SPEC = ("background", 360, 8e-4, 180, 90)
EXPERT_STAGE_SPECS = (
    ("background", 260, 8e-4, 140, 70),
    ("peak", 360, 7e-4, 180, 90),
    ("joint", 420, 1.5e-4, 220, 110),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=[20260717])
    parser.add_argument("--variants", nargs="*", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--split-policy",
        default="geometry_sha256_529_grouped_plus_structure_specific_primary_scan_axis_blocked",
    )
    return parser.parse_args()


def _merge_current_modality(modality_dir: Path) -> dict[str, np.ndarray]:
    """Read the three final split files and restore canonical full-dataset order."""
    parts = []
    for split_name in ("train", "val", "test"):
        path = modality_dir / f"{split_name}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        parts.append(dict(np.load(path, allow_pickle=True)))
    lengths = [len(part["full_dataset_index"]) for part in parts]
    merged: dict[str, np.ndarray] = {}
    keys = set().union(*(part.keys() for part in parts))
    for key in sorted(keys):
        values = [part[key] for part in parts if key in part]
        if len(values) != len(parts):
            continue
        # Split-invariant descriptors (structure_order, input_contract, and
        # normalization constants) are stored once; sample-aligned arrays are
        # concatenated and sorted by full_dataset_index below.
        if values[0].ndim >= 1 and all(value.shape[0] == length for value, length in zip(values, lengths)):
            merged[key] = np.concatenate(values, axis=0)
        else:
            merged[key] = values[0]
    order = np.argsort(merged["full_dataset_index"].astype(np.int64))
    for key, value in list(merged.items()):
        if value.ndim >= 1 and value.shape[0] == len(order):
            merged[key] = value[order]
    return merged


def _derive_dip_depth(spectrum: np.ndarray, wavelength: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Derive the bounded depth label required by the legacy expert loss."""
    depth = np.empty(len(spectrum), dtype=np.float32)
    for i, (y, wl, c) in enumerate(zip(spectrum, wavelength, center)):
        distance = np.abs(wl - c)
        local = distance <= 8.0
        edge = (distance >= 4.0) & (distance <= 8.0)
        baseline = float(np.median(y[edge])) if int(edge.sum()) >= 4 else float(np.percentile(y[local], 75))
        depth[i] = np.clip(max(baseline - float(np.min(y[local])), 0.05), 0.05, 1.10)
    return depth


def load_current_dataset(root: Path):
    """Load the current 2015-sample contract without rebuilding or re-normalizing it."""
    root = Path(root)
    real_data = _merge_current_modality(root / "realspace")
    k_data = _merge_current_modality(root / "kspace")
    real_idx = real_data["full_dataset_index"].astype(np.int64)
    k_idx = k_data["full_dataset_index"].astype(np.int64)
    if not np.array_equal(real_idx, k_idx):
        raise RuntimeError("Real/K split records are not aligned by full_dataset_index")
    if not np.array_equal(real_data["record_id"], k_data["record_id"]):
        raise RuntimeError("Real/K split records are not aligned by record_id")
    if not np.array_equal(real_idx, np.arange(len(real_idx), dtype=np.int64)):
        raise RuntimeError("Current final data are not in complete 0..N-1 canonical order")
    if len(real_idx) != 2015:
        raise RuntimeError(f"Expected 2015 retained samples, found {len(real_idx)}")
    if tuple(real_data["x_realspace_norm"].shape[1:]) != (1, 67, 67):
        raise RuntimeError(f"Unexpected real-space input shape: {real_data['x_realspace_norm'].shape}")
    if tuple(k_data["x_kspace_norm"].shape[1:]) != (5, 67, 67):
        raise RuntimeError(f"Unexpected K-space input shape: {k_data['x_kspace_norm'].shape}")
    topology = real_data["topology_name"].astype(str)
    if "DAN231" in set(real_data["record_id"].astype(str)) or "DAN231" in set(real_data["sample_id"].astype(str)):
        raise RuntimeError("DAN231 is present in the current final package")
    if set(topology) != set(STRUCTURES):
        raise RuntimeError(f"Unexpected structures in current final package: {sorted(set(topology))}")

    d: dict[str, np.ndarray] = {}
    # The real-space metadata are the canonical row metadata; K-space is used
    # only for the raw/normalized five-channel input.
    for key, value in real_data.items():
        if key.startswith("x_") or key in {"normalization_mean", "normalization_std"}:
            continue
        d[key] = value
    d["center_nm"] = real_data["peak_center_nm"].astype(np.float32)
    d["q_factor"] = np.maximum(real_data["interpolated_q"].astype(np.float32), 1.0)
    d["dip_depth"] = _derive_dip_depth(
        real_data["bic_spectrum"].astype(np.float32),
        real_data["bic_wavelength_nm"].astype(np.float32),
        d["center_nm"],
    )
    # Keep the full target and a neutral weight.  In particular, do not call
    # resonance_removed_background: peak points remain in every model target.
    d["spectrum_weight"] = np.ones_like(real_data["bic_spectrum"], dtype=np.float32)
    d["raw_index"] = real_idx.copy()
    real = real_data["x_realspace_norm"].astype(np.float32, copy=False)
    kspace = k_data["x_kspace_norm"].astype(np.float32, copy=False)
    preprocessing = {
        "data_root": str(root),
        "real_input": "x_realspace_norm: 1x67x67 from full 529x529 eps2d proportional [::8,::8]",
        "k_input": "x_kspace_norm: five raw FFT channels, full 529x529 center crop [231:298,231:298]",
        "k_expert": "legacy NineByNineKExpert center crop [29:38,29:38] from the 67x67 K input",
        "normalization_source": "current final package; no additional normalization in runner",
        "target": "full bic_spectrum, 2001 points, peaks retained",
        "excluded": "DAN231 and the seven previously discarded non-converged/CSR187 records",
    }
    return d, real, kspace, preprocessing


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_dirs(base: Path) -> dict[str, Path]:
    paths = {name: base / name for name in ("code", "models", "audit", "tables", "figures", "logs")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        converted = {}
        for key, value in row.items():
            if key in {"variant", "stage"}:
                converted[key] = value
            elif key in {"seed", "epoch"}:
                converted[key] = int(value)
            else:
                try:
                    converted[key] = float(value)
                except (TypeError, ValueError):
                    converted[key] = value
        output.append(converted)
    return output


class RealBackgroundKPeakNet(physics.TrueClosedLoopFanoNet):
    """Real-space PCA background plus the canonical five-channel 9x9 K-space peak expert."""

    def __init__(self, center_mean, center_std, logq_mean, logq_std, depth_mean, depth_std, pca_pack):
        super().__init__(center_mean, center_std, logq_mean, logq_std, depth_mean, depth_std, pca_pack)
        self.encoder = direct.viz.FixedEncoder(1)

    def forward(self, real, kspace, sid, wl):
        h = self.encoder(real, sid)
        coeff_z = self.background_head(h)
        coeff = coeff_z * self.coeff_std + self.coeff_mean
        background = coeff @ self.pca_basis + self.pca_mean

        peak_h = self.peak_expert(kspace, sid)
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
        u = (wl - center[:, None]) / gamma[:, None].clamp_min(1e-4) - fano_q[:, None]
        fano = (u + fano_q[:, None]).square() / (1.0 + u.square()) - 1.0
        residual = depth[:, None] * fano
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


class ClosedLoopPairDataset(torch.utils.data.Dataset):
    def __init__(self, real, kspace, d, background, background_coeff, fano_q, indices):
        self.real = real
        self.kspace = kspace
        self.base = physics.ClosedLoopDataset(kspace, d, background, background_coeff, fano_q, indices)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, j):
        row = self.base[j]
        i = int(row[-1])
        return (torch.from_numpy(self.real[i]), torch.from_numpy(self.kspace[i]), *row[1:])


def model_stats(d, train_idx):
    labels = d["structure_label"].astype(int)
    center = d["center_nm"].astype(np.float32)
    logq = np.log10(np.maximum(d["q_factor"].astype(np.float32), 1.0))
    depth = d["dip_depth"].astype(np.float32)
    cm, cs = physics.structure_stats(center, labels, train_idx)
    qm, qs = physics.structure_stats(logq, labels, train_idx)
    dm, ds = physics.structure_stats(depth, labels, train_idx)
    return cm, cs, qm, qs, dm, ds


def instantiate_model(variant, pca_pack, stats, device):
    if variant == "real_background_only":
        return controlled.BackgroundOnlyNet(1, pca_pack).to(device)
    if variant == "k_background_only":
        return controlled.BackgroundOnlyNet(5, pca_pack).to(device)
    if variant == "real_plus_9x9_k_peak":
        return RealBackgroundKPeakNet(*stats, pca_pack).to(device)
    if variant == "k_plus_9x9_k_peak":
        return physics.TrueClosedLoopFanoNet(*stats, pca_pack).to(device)
    raise ValueError(variant)


def sync_compatible_state(target: nn.Module, source: nn.Module) -> None:
    target_state = target.state_dict()
    source_state = source.state_dict()
    for key, value in source_state.items():
        if key in target_state and target_state[key].shape == value.shape:
            target_state[key] = value.detach().clone()
    target.load_state_dict(target_state)


def make_initial_states(seed, pca_pack, stats, device):
    seed_all(seed)
    k_expert = instantiate_model("k_plus_9x9_k_peak", pca_pack, stats, device)
    seed_all(seed)
    real_expert = instantiate_model("real_plus_9x9_k_peak", pca_pack, stats, device)
    sync_compatible_state(real_expert, k_expert)
    real_bg = instantiate_model("real_background_only", pca_pack, stats, device)
    k_bg = instantiate_model("k_background_only", pca_pack, stats, device)
    sync_compatible_state(real_bg, real_expert)
    sync_compatible_state(k_bg, k_expert)
    models = {
        "real_background_only": real_bg,
        "k_background_only": k_bg,
        "real_plus_9x9_k_peak": real_expert,
        "k_plus_9x9_k_peak": k_expert,
    }
    states = {
        name: {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        for name, model in models.items()
    }
    del models, real_bg, k_bg, real_expert, k_expert
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return states


def background_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total = count = 0.0
    for x, sid, target, coeff, _ in loader:
        x, sid, target, coeff = x.to(device), sid.to(device), target.to(device), coeff.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        out = model(x, sid)
        loss = controlled.background_loss(out, target, coeff)
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        total += float(loss.detach()) * len(x)
        count += len(x)
    return total / max(count, 1)


def set_expert_stage(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad = stage == "joint"
    if stage == "background":
        for module in (model.encoder, model.background_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
    elif stage == "peak":
        for module in (model.peak_expert, model.center_head, model.logq_head, model.depth_head, model.fano_q_head):
            for parameter in module.parameters():
                parameter.requires_grad = True


def expert_epoch(model, variant, loader, optimizer, device, stage):
    training = optimizer is not None
    model.train(training)
    total = count = 0.0
    for batch in loader:
        real, kspace, sid, wl, y, weight, bg, bg_coeff, center, logq, depth, fano_q, _ = [v.to(device) for v in batch]
        if training:
            optimizer.zero_grad(set_to_none=True)
        if variant == "real_plus_9x9_k_peak":
            out = model(real, kspace, sid, wl)
        else:
            out = model(kspace, sid, wl)
        if stage == "background":
            loss = F.l1_loss(out["background"], bg)
            loss += 0.35 * F.mse_loss(out["background"], bg)
            loss += 0.08 * F.mse_loss(out["background_coeff_z"], bg_coeff)
            curvature = out["background"][:, 2:] - 2 * out["background"][:, 1:-1] + out["background"][:, :-2]
            loss += 0.08 * curvature.square().mean()
        else:
            loss = physics.closed_loop_loss(
                out, sid, wl, y, weight, center, logq, depth, fano_q, model, joint=stage == "joint"
            )
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            optimizer.step()
        total += float(loss.detach()) * len(real)
        count += len(real)
    return total / max(count, 1)


def train_stage(model, variant, train_dataset, val_loader, device, seed, stage_index, spec, smoke=False):
    stage, max_epochs, lr, min_epochs, patience_limit = spec
    if smoke:
        max_epochs = min_epochs = patience_limit = 1
    if variant in BACKGROUND_VARIANTS:
        for parameter in model.parameters():
            parameter.requires_grad = True
    else:
        set_expert_stage(model, stage)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.65, patience=18)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed * 10 + stage_index),
    )
    best = math.inf
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        if variant in BACKGROUND_VARIANTS:
            train_loss = background_epoch(model, train_loader, optimizer, device)
            with torch.no_grad():
                val_loss = background_epoch(model, val_loader, None, device)
        else:
            train_loss = expert_epoch(model, variant, train_loader, optimizer, device, stage)
            with torch.no_grad():
                val_loss = expert_epoch(model, variant, val_loader, None, device, stage)
        scheduler.step(val_loss)
        history.append(
            {
                "seed": seed,
                "variant": variant,
                "stage": stage,
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        if val_loss < best - 1e-5:
            best = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(
                f"seed={seed} variant={variant} stage={stage} epoch={epoch:03d} "
                f"train={train_loss:.5f} val={val_loss:.5f} best={best:.5f}",
                flush=True,
            )
        if epoch >= min_epochs and stale >= patience_limit:
            break
    if best_state is None:
        raise RuntimeError(f"No checkpoint for seed={seed}, variant={variant}, stage={stage}")
    model.load_state_dict(best_state)
    return history, {"stage": stage, "epochs_run": len(history), "best_epoch": best_epoch, "best_val_loss": best}


def train_one(
    seed,
    variant,
    initial_state,
    pca_pack,
    stats,
    train_dataset,
    val_loader,
    device,
    paths,
    smoke=False,
):
    seed_all(seed)
    model = instantiate_model(variant, pca_pack, stats, device)
    model.load_state_dict(initial_state)
    specs = (BACKGROUND_SPEC,) if variant in BACKGROUND_VARIANTS else EXPERT_STAGE_SPECS
    history = []
    stage_summary = []
    start = time.time()
    for stage_index, spec in enumerate(specs, start=1):
        rows, summary = train_stage(
            model, variant, train_dataset, val_loader, device, seed, stage_index, spec, smoke=smoke
        )
        history.extend(rows)
        stage_summary.append(summary)
        torch.save(
            {
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "seed": seed,
                "variant": variant,
                "completed_stage": spec[0],
            },
            paths["audit"] / f"seed_{seed}_{variant}_in_progress.pt",
        )
    elapsed = time.time() - start
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "seed": seed,
            "variant": variant,
            "warm_start": False,
            "architecture_changed": False,
            "stage_summary": stage_summary,
            "elapsed_seconds": elapsed,
        },
        paths["models"] / f"seed_{seed}_{variant}.pt",
    )
    save_csv(paths["tables"] / f"seed_{seed}_{variant}_history.csv", history)
    print(f"completed seed={seed} variant={variant} elapsed_min={elapsed / 60:.2f}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"seed": seed, "variant": variant, "elapsed_seconds": elapsed, "stage_summary": stage_summary}


def predict_background(model, variant, real, kspace, d, background, coeff, device):
    x = real if variant == "real_background_only" else kspace
    return controlled.predict(model, x, d, background, coeff, device)


def predict_expert(model, variant, real, kspace, d, background, coeff, fano_q, device):
    loader = torch.utils.data.DataLoader(
        ClosedLoopPairDataset(real, kspace, d, background, coeff, fano_q, np.arange(len(real))), batch_size=96
    )
    keys = ("spectrum", "center_nm", "logq", "q", "depth", "fano_q", "effective_fwhm_nm", "physical_fwhm_nm")
    output = {key: np.zeros((len(real), d["bic_spectrum"].shape[1]), np.float32) if key == "spectrum" else np.zeros(len(real), np.float32) for key in keys}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            real_b, k_b, sid, wl, *rest = batch
            idx = rest[-1].numpy()
            if variant == "real_plus_9x9_k_peak":
                out = model(real_b.to(device), k_b.to(device), sid.to(device), wl.to(device))
            else:
                out = model(k_b.to(device), sid.to(device), wl.to(device))
            for key in keys:
                output[key][idx] = out[key].cpu().numpy()
    return output


def expert_head_metrics(d, idx, prediction, fano_q_target):
    center = d["center_nm"][idx]
    target_logq = np.log10(np.maximum(d["q_factor"][idx], 1.0))
    true_fwhm = np.maximum(np.abs(center) / np.maximum(d["q_factor"][idx], 1.0), 1e-8)
    pred_fwhm = np.maximum(prediction["physical_fwhm_nm"][idx], 1e-8)
    return {
        "center_head_mae_nm": float(np.mean(np.abs(prediction["center_nm"][idx] - center))),
        "logq_head_mae": float(np.mean(np.abs(prediction["logq"][idx] - target_logq))),
        "logq_head_rmse": float(np.sqrt(np.mean((prediction["logq"][idx] - target_logq) ** 2))),
        "depth_head_mae": float(np.mean(np.abs(prediction["depth"][idx] - d["dip_depth"][idx]))),
        "fano_q_head_mae": float(np.mean(np.abs(prediction["fano_q"][idx] - fano_q_target[idx]))),
        "log10_fwhm_rmse": float(np.sqrt(np.mean((np.log10(pred_fwhm) - np.log10(true_fwhm)) ** 2))),
    }


def full_metrics(d, idx, prediction, fano_q_target, variant):
    result = controlled.spectral_metrics(d, idx, prediction)
    if variant in EXPERT_VARIANTS:
        result.update(expert_head_metrics(d, idx, prediction, fano_q_target))
    return result


def threshold_epoch(rows, stage, field, threshold):
    values = [row for row in rows if row["stage"] == stage and float(row[field]) < threshold]
    return int(values[0]["epoch"]) if values else math.nan


def build_training_summaries(histories):
    summary_rows = []
    for (seed, variant), rows in sorted(histories.items()):
        result = {"seed": seed, "variant": variant}
        for stage in sorted({row["stage"] for row in rows}):
            selected = [row for row in rows if row["stage"] == stage]
            result[f"{stage}_epochs_run"] = len(selected)
            best = min(selected, key=lambda row: row["val_loss"])
            result[f"{stage}_best_epoch"] = int(best["epoch"])
            result[f"{stage}_best_val_loss"] = float(best["val_loss"])
            for threshold in THRESHOLDS:
                tag = str(threshold).replace(".", "p")
                result[f"{stage}_train_epoch_lt_{tag}"] = threshold_epoch(rows, stage, "train_loss", threshold)
                result[f"{stage}_val_epoch_lt_{tag}"] = threshold_epoch(rows, stage, "val_loss", threshold)
        summary_rows.append(result)
    return summary_rows


def aggregate_mean_std(rows, group_keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = {k: v for k, v in zip(group_keys, key)}
        numeric_keys = []
        for row in group:
            for metric, value in row.items():
                if metric not in group_keys and metric not in {"seed", "structure", "n_test"} and isinstance(value, (int, float, np.number)):
                    if metric not in numeric_keys:
                        numeric_keys.append(metric)
        for metric in numeric_keys:
            values = np.asarray([float(row.get(metric, math.nan)) for row in group], dtype=float)
            values = values[np.isfinite(values)]
            result[f"{metric}_mean"] = float(values.mean()) if len(values) else math.nan
            result[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) == 1 else math.nan
            result[f"{metric}_n"] = int(len(values))
        result["n_seeds"] = len(group)
        output.append(result)
    return output


def paired_change_rows(metric_rows, baseline, expert, pair_name):
    indexed = {}
    for row in metric_rows:
        indexed.setdefault(row["seed"], {})[row["variant"]] = row
    output = []
    for seed, pair in sorted(indexed.items()):
        if baseline not in pair or expert not in pair:
            continue
        row = {"seed": seed, "pair": pair_name, "baseline": baseline, "expert": expert}
        common = set(pair[baseline]) & set(pair[expert])
        for metric in common:
            if metric in {"seed", "variant"}:
                continue
            a, b = pair[baseline][metric], pair[expert][metric]
            if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
                row[f"{metric}_delta"] = float(b - a)
                row[f"{metric}_reduction_percent"] = float(100.0 * (a - b) / a) if a != 0 else math.nan
        output.append(row)
    return output


def background_convergence_pairs(training_rows):
    indexed = {}
    for row in training_rows:
        indexed.setdefault(row["seed"], {})[row["variant"]] = row
    output = []
    for seed, pair in sorted(indexed.items()):
        if not BACKGROUND_VARIANTS.issubset(pair):
            continue
        result = {"seed": seed}
        real = pair["real_background_only"]
        kspace = pair["k_background_only"]
        for threshold in THRESHOLDS:
            tag = str(threshold).replace(".", "p")
            for split_name in ("train", "val"):
                key = f"background_{split_name}_epoch_lt_{tag}"
                r = float(real.get(key, math.nan))
                k = float(kspace.get(key, math.nan))
                result[f"real_{split_name}_epoch_lt_{tag}"] = r
                result[f"k_{split_name}_epoch_lt_{tag}"] = k
                result[f"k_minus_real_{split_name}_epoch_lt_{tag}"] = k - r if np.isfinite(r) and np.isfinite(k) else math.nan
                result[f"k_reduction_percent_{split_name}_epoch_lt_{tag}"] = 100.0 * (r - k) / r if np.isfinite(r) and np.isfinite(k) and r else math.nan
        output.append(result)
    return output


def history_matrix(histories, variant, field, stage="background"):
    selected = []
    for (seed, name), rows in histories.items():
        if name != variant:
            continue
        values = [float(row[field]) for row in rows if row["stage"] == stage]
        selected.append(values)
    width = max(len(values) for values in selected)
    matrix = np.full((len(selected), width), np.nan)
    for i, values in enumerate(selected):
        matrix[i, : len(values)] = values
    return matrix


def make_figures(histories, overall_rows, paths):
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, field, title in zip(axes, ("train_loss", "val_loss"), ("Training loss", "Validation loss")):
        for variant in VARIANTS:
            matrix = history_matrix(histories, variant, field)
            x = np.arange(1, matrix.shape[1] + 1)
            mean = np.nanmean(matrix, axis=0)
            valid = np.sum(np.isfinite(matrix), axis=0)
            std = np.nanstd(matrix, axis=0, ddof=1)
            std[valid < 2] = 0.0
            ax.plot(x, mean, color=COLORS[variant], lw=1.1, label=LABELS[variant])
            ax.fill_between(x, mean - std, mean + std, color=COLORS[variant], alpha=0.13, linewidth=0)
        for threshold in THRESHOLDS:
            ax.axhline(threshold, color="#888888", lw=0.55, ls="--")
        ax.set_xlabel("Epoch within background stage")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=6)
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(paths["figures"] / f"four_model_multiseed_background_convergence.{ext}", dpi=dpi)
    plt.close(fig)

    metrics = (
        ("spectral_mae", "Full-spectrum MAE"),
        ("bic_core_mae_0p5nm", "BIC-core MAE"),
        ("bic_minimum_transmission_mae", "Minimum-T MAE"),
        ("peak_position_mae_nm", "Peak-position MAE (nm)"),
        ("median_spectral_correlation", "Median spectral correlation"),
    )
    summary = aggregate_mean_std(overall_rows, ("variant",))
    fig, axes = plt.subplots(1, 5, figsize=(12.0, 2.8), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        means, stds = [], []
        for variant in VARIANTS:
            row = next(item for item in summary if item["variant"] == variant)
            means.append(row[f"{metric}_mean"])
            stds.append(row[f"{metric}_std"])
        ax.bar(range(4), means, yerr=stds, capsize=2, color=[COLORS[v] for v in VARIANTS], edgecolor="none")
        ax.set_xticks(range(4), ["Real bg", "K bg", "Real+K peak", "K+K peak"], rotation=25, ha="right")
        ax.set_title(title)
    for ext, dpi in (("svg", None), ("png", 300)):
        fig.savefig(paths["figures"] / f"four_model_test_metrics_mean_std.{ext}", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seeds = tuple(args.seeds)
    variants = tuple(args.variants)
    if not seeds or not variants:
        raise ValueError("At least one seed and one variant are required")
    run_out = args.output / "_smoke" if args.smoke else args.output
    paths = ensure_dirs(run_out)
    source_script = Path(__file__).resolve()
    archived_script = (paths["code"] / Path(__file__).name).resolve()
    if source_script != archived_script:
        shutil.copy2(source_script, archived_script)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device}; torch={torch.__version__}; seeds={seeds}; variants={variants}; "
        f"dataset={args.dataset}; split_policy={args.split_policy}; output={run_out}",
        flush=True,
    )

    d, real, kspace, preprocessing = load_current_dataset(args.dataset)
    split = d["split"].astype(str)
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    split_counts = (len(train_idx), len(val_idx), len(test_idx))
    if split_counts != (1556, 238, 221):
        raise RuntimeError(f"Current strict split changed; found {split_counts}, expected (1556, 238, 221)")
    if min(split_counts) == 0 or sum(split_counts) != len(split):
        raise RuntimeError(f"Invalid train/validation/test split: {split_counts}")
    if STRUCTURES != ("AC", "AD", "CSR", "DAN", "PX", "SR", "TY"):
        raise RuntimeError(f"Unexpected structures: {STRUCTURES}")

    # This is intentionally the full measured/simulated BIC spectrum.  The
    # old variable name ``background`` is retained so the legacy datasets and
    # losses remain unchanged, but no resonance-removal operation is applied.
    background = d["bic_spectrum"].astype(np.float32, copy=True)
    pca_pack = physics.pca_fit(background[train_idx], 32)
    background_coeff = physics.pca_transform(background, pca_pack)
    # The current final NPZ has no separately fitted Fano-asymmetry label.  A
    # neutral zero prior keeps the legacy expert head/train loop usable while
    # leaving the full spectrum (including its narrow peak) as the target.
    fano_q_target = np.zeros(len(d["bic_spectrum"]), dtype=np.float32)
    stats = model_stats(d, train_idx)

    datasets = {
        "real_background_only": controlled.BackgroundDataset(real, d, background, background_coeff, train_idx),
        "k_background_only": controlled.BackgroundDataset(kspace, d, background, background_coeff, train_idx),
        "real_plus_9x9_k_peak": ClosedLoopPairDataset(real, kspace, d, background, background_coeff, fano_q_target, train_idx),
        "k_plus_9x9_k_peak": ClosedLoopPairDataset(real, kspace, d, background, background_coeff, fano_q_target, train_idx),
    }
    val_loaders = {
        "real_background_only": torch.utils.data.DataLoader(
            controlled.BackgroundDataset(real, d, background, background_coeff, val_idx), batch_size=96, shuffle=False
        ),
        "k_background_only": torch.utils.data.DataLoader(
            controlled.BackgroundDataset(kspace, d, background, background_coeff, val_idx), batch_size=96, shuffle=False
        ),
        "real_plus_9x9_k_peak": torch.utils.data.DataLoader(
            ClosedLoopPairDataset(real, kspace, d, background, background_coeff, fano_q_target, val_idx), batch_size=96, shuffle=False
        ),
        "k_plus_9x9_k_peak": torch.utils.data.DataLoader(
            ClosedLoopPairDataset(real, kspace, d, background, background_coeff, fano_q_target, val_idx), batch_size=96, shuffle=False
        ),
    }

    run_summary = []
    for seed in seeds:
        initial_states = make_initial_states(seed, pca_pack, stats, device)
        torch.save(
            {"seed": seed, "paired_compatible_initial_states": initial_states},
            paths["audit"] / f"seed_{seed}_four_model_initial_states.pt",
        )
        for variant in variants:
            checkpoint_path = paths["models"] / f"seed_{seed}_{variant}.pt"
            history_path = paths["tables"] / f"seed_{seed}_{variant}_history.csv"
            if checkpoint_path.exists() and history_path.exists() and not args.smoke:
                stored = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                print(f"resume: completed seed={seed} variant={variant}", flush=True)
                run_summary.append(
                    {
                        "seed": seed,
                        "variant": variant,
                        "elapsed_seconds": stored.get("elapsed_seconds", math.nan),
                        "stage_summary": stored.get("stage_summary", []),
                    }
                )
                continue
            run_summary.append(
                train_one(
                    seed,
                    variant,
                    initial_states[variant],
                    pca_pack,
                    stats,
                    datasets[variant],
                    val_loaders[variant],
                    device,
                    paths,
                    smoke=args.smoke,
                )
            )
        del initial_states

    save_csv(
        paths["tables"] / "training_run_summary.csv",
        [
            {
                "seed": row["seed"],
                "variant": row["variant"],
                "elapsed_seconds": row["elapsed_seconds"],
                "stage_summary_json": json.dumps(row["stage_summary"], ensure_ascii=False),
            }
            for row in run_summary
        ],
    )
    histories = {
        (seed, variant): read_csv(paths["tables"] / f"seed_{seed}_{variant}_history.csv")
        for seed in seeds
        for variant in variants
    }
    training_rows = build_training_summaries(histories)
    save_csv(paths["tables"] / "training_convergence_by_seed.csv", training_rows)
    save_csv(paths["tables"] / "training_convergence_mean_std.csv", aggregate_mean_std(training_rows, ("variant",)))
    background_pairs = background_convergence_pairs(training_rows)
    save_csv(paths["tables"] / "real_vs_k_background_convergence_by_seed.csv", background_pairs)
    save_csv(paths["tables"] / "real_vs_k_background_convergence_summary.csv", aggregate_mean_std(background_pairs, tuple()))

    if args.smoke:
        print("smoke training complete; test set not read", flush=True)
        return
    if set(variants) != set(VARIANTS):
        print("partial variant run complete; test aggregation deferred until all four variants are present", flush=True)
        return

    expected = len(seeds) * len(VARIANTS)
    checkpoints = [paths["models"] / f"seed_{seed}_{variant}.pt" for seed in seeds for variant in VARIANTS]
    if sum(path.exists() for path in checkpoints) != expected:
        raise RuntimeError("All four-model checkpoints must exist before test evaluation")

    overall_rows = []
    per_structure_rows = []
    labels = d["structure_label"].astype(int)
    for seed in seeds:
        for variant in VARIANTS:
            checkpoint = torch.load(paths["models"] / f"seed_{seed}_{variant}.pt", map_location=device, weights_only=False)
            model = instantiate_model(variant, pca_pack, stats, device)
            model.load_state_dict(checkpoint["state_dict"])
            if variant in BACKGROUND_VARIANTS:
                prediction = predict_background(model, variant, real, kspace, d, background, background_coeff, device)
            else:
                prediction = predict_expert(model, variant, real, kspace, d, background, background_coeff, fano_q_target, device)
            overall_rows.append({"seed": seed, "variant": variant, **full_metrics(d, test_idx, prediction, fano_q_target, variant)})
            for sid, structure in enumerate(STRUCTURES):
                selected = test_idx[labels[test_idx] == sid]
                per_structure_rows.append(
                    {
                        "seed": seed,
                        "variant": variant,
                        "structure": structure,
                        "n_test": len(selected),
                        **full_metrics(d, selected, prediction, fano_q_target, variant),
                    }
                )
            np.savez_compressed(
                paths["audit"] / f"seed_{seed}_{variant}_test_predictions.npz",
                test_idx=test_idx,
                sample_id=d["sample_id"][test_idx],
                **{key: value[test_idx] for key, value in prediction.items()},
            )
            del model, prediction
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    overall_summary = aggregate_mean_std(overall_rows, ("variant",))
    per_structure_summary = aggregate_mean_std(per_structure_rows, ("variant", "structure"))
    paired_rows = []
    paired_rows.extend(paired_change_rows(overall_rows, "real_background_only", "real_plus_9x9_k_peak", "real_branch"))
    paired_rows.extend(paired_change_rows(overall_rows, "k_background_only", "k_plus_9x9_k_peak", "k_branch"))
    paired_summary = aggregate_mean_std(paired_rows, ("pair",))

    save_csv(paths["tables"] / "overall_test_metrics_by_seed.csv", overall_rows)
    save_csv(paths["tables"] / "overall_test_metrics_mean_std.csv", overall_summary)
    save_csv(paths["tables"] / "per_structure_test_metrics_by_seed.csv", per_structure_rows)
    save_csv(paths["tables"] / "per_structure_test_metrics_mean_std.csv", per_structure_summary)
    save_csv(paths["tables"] / "paired_peak_expert_changes_by_seed.csv", paired_rows)
    save_csv(paths["tables"] / "paired_peak_expert_changes_mean_std.csv", paired_summary)
    make_figures(histories, overall_rows, paths)

    report = {
        "status": "supplementary_four_model_strict_single_seed_complete",
        "canonical_project_modified": False,
        "scope": list(STRUCTURES),
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "split_policy": args.split_policy,
        "dataset": str(args.dataset),
        "sample_count": len(d["bic_spectrum"]),
        "seeds": list(seeds),
        "variants": list(VARIANTS),
        "data_contract": {
            "real_input": "x_realspace_norm, 1x67x67; proportional sampling from full 529x529 eps2d",
            "k_input": "x_kspace_norm, 5x67x67; raw FFT channels, center crop [231:298,231:298] from 529x529",
            "k_expert_input": "legacy NineByNineKExpert center crop [29:38,29:38], i.e. center 9x9 of K 67x67",
            "target": "full bic_spectrum, 2001 points, narrow peaks retained",
            "background_variable_note": "legacy variable name only; no resonance_removed_background is used",
            "fano_q_target": "zero prior because current final NPZ has no separate Fano-asymmetry label",
            "excluded": ["DAN231", "CSR187", "the six prior non-converged CSR records"],
        },
        "environment": {
            "python": sys.executable,
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "warm_start": False,
        "gan_used": False,
        "architecture_changed": False,
        "paired_design": "Within each seed all four models share deterministic shuffle seeds; all compatible parameters are synchronized at initialization, while input-shape-specific first-layer kernels remain independently initialized.",
        "thresholds": list(THRESHOLDS),
        "background_training_spec": list(BACKGROUND_SPEC),
        "expert_stage_specs": [list(spec) for spec in EXPERT_STAGE_SPECS],
        "test_read_after_all_checkpoints": True,
        "overall_metrics_mean_std": overall_summary,
        "background_convergence_summary": aggregate_mean_std(background_pairs, tuple()),
        "paired_peak_expert_summary": paired_summary,
    }
    (paths["tables"] / "complete_four_model_multiseed_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (paths["audit"] / "TEST_READ_ONCE.json").write_text(
        json.dumps(
            {
                "read_after_all_training": True,
                "checkpoint_count_before_test": expected,
                "seeds": list(seeds),
                "variants": list(VARIANTS),
                "test_n": len(test_idx),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.save(
        {"pca_pack": pca_pack, "preprocessing": preprocessing, "fano_q_target": fano_q_target},
        paths["models"] / "shared_train_only_preprocessing.pt",
    )
    readme = [
        "# Four-model strict single-seed supplementary experiment",
        "",
        "The canonical project checkpoints and manuscript artifacts are unchanged.",
        "",
        "- Environment: TA (PyTorch/CUDA)",
        "- Scope: AC, AD, CSR, DAN, PX, SR, TY",
        f"- Split: train {len(train_idx)} / validation {len(val_idx)} / test {len(test_idx)}",
        f"- Split policy: {args.split_policy}",
        f"- Dataset: `{args.dataset}`",
        "- Inputs: real `1x67x67` proportional 529-to-67; raw K `5x67x67` center crop from 529; expert center `9x9`",
        "- Target: complete 2001-point `bic_spectrum` for all four variants; narrow peaks are retained",
        "- No `resonance_removed_background` is used (the legacy variable name `background` is only an implementation interface).",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}",
        "- Variants: Real bg only, K bg only, Real + K peak, K + K peak",
        "- All models are trained from random initialization; no checkpoint warm-start is used.",
        "- Test is evaluated only after all four-model checkpoints are frozen.",
        "- No adversarial training and no inverse model are included.",
        "",
        "Primary evidence:",
        "",
        "- `tables/training_convergence_mean_std.csv`",
        "- `tables/real_vs_k_background_convergence_summary.csv`",
        "- `tables/overall_test_metrics_mean_std.csv`",
        "- `tables/paired_peak_expert_changes_mean_std.csv`",
        "- `tables/complete_four_model_multiseed_results.json`",
    ]
    (run_out / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(json.dumps({"overall": overall_summary, "paired_peak": paired_summary}, indent=2), flush=True)
    print(run_out, flush=True)


if __name__ == "__main__":
    main()
