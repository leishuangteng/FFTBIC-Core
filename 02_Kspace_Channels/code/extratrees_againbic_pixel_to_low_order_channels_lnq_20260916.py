from __future__ import annotations

import json
import hashlib
import math
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
DL_ROOT = PROJECT_ROOT / "01_Data_and_Processed" / "01_Processed_For_DeepLearning"
DISCOVERY_SPLIT_POLICY = "strict_split"
DISCOVERY_SPLIT_ROOT = DL_ROOT / DISCOVERY_SPLIT_POLICY
SOURCE_SPECTRA = (
    DL_ROOT
    / "source_spectra"
    / "againbic_7structures_bic_window_spectra_eps_kspace_CSR7excluded.npz"
)
OUT_ROOT = PROJECT_ROOT / "02_Kspace_Channels" / "02_With_Variables" / "05_ExtraTrees_Pixel_To_LowOrder_Channels"
OUT = OUT_ROOT / "peak_position"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SPLITS = ("train", "val", "test")
EXPECTED_RAW_CHANNELS = (
    "fft_raw_real",
    "fft_raw_imag",
    "fft_raw_abs_log",
    "sin_fft_raw_phase",
    "cos_fft_raw_phase",
)
TARGET_KIND = "peak_position"

RANDOM_SEEDS = [113, 271, 419, 557, 701, 887]
N_ESTIMATORS = 256
MAX_FEATURES = 0.25
MIN_SAMPLES_LEAF = 2
MIN_POINTS_PER_SLICE = 4
LOW_ORDER_RADIUS = 6
TOP_PAIR_COUNT_PER_MODE = 10
SUPPORT_R2_MIN = 0.25
SUPPORT_DELTA_NULL_MIN = 0.10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Channel:
    name: str
    physical_name: str
    offsets: tuple[tuple[int, int], ...]
    transform: str = "raw_log_mean"
    source: str = "discovered_structured_candidate"


def safe_r2(y: np.ndarray, pred: np.ndarray) -> float:
    if len(y) < 2 or np.nanstd(y) <= 1e-12:
        return float("nan")
    return float(r2_score(y, pred))


def canonical_pair(m: int, n: int) -> tuple[int, int]:
    if m > 0 or (m == 0 and n >= 0):
        return m, n
    return -m, -n


def symmetric_offsets(offsets: set[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: set[tuple[int, int]] = set()
    for m, n in offsets:
        if (m, n) == (0, 0):
            continue
        out.add((int(m), int(n)))
        out.add((int(-m), int(-n)))
    return tuple(sorted(out))


def offset_text(offsets: tuple[tuple[int, int], ...]) -> str:
    return ";".join(f"({m:+d},{n:+d})" for m, n in offsets)


def build_pair_index(height: int, width: int) -> list[dict]:
    cy, cx = height // 2, width // 2
    seen: set[tuple[int, int]] = set()
    rows = []
    for iy in range(height):
        for ix in range(width):
            m, n = ix - cx, iy - cy
            key = canonical_pair(m, n)
            if key in seen:
                continue
            seen.add(key)
            km, kn = key
            coords = [(km, kn)]
            if (km, kn) != (0, 0):
                coords.append((-km, -kn))
            flat = [int((cy + nn) * width + (cx + mm)) for mm, nn in coords]
            rows.append(
                {
                    "pair_m": km,
                    "pair_n": kn,
                    "order_inf": max(abs(km), abs(kn)),
                    "order_l2": float(math.hypot(km, kn)),
                    "pixel_count": len(flat),
                    "flat_indices": flat,
                }
            )
    return rows


def build_structured_candidates(radius: int = LOW_ORDER_RADIUS) -> list[Channel]:
    channels: list[Channel] = []

    def add(name: str, physical_name: str, offsets: set[tuple[int, int]]) -> None:
        sym = symmetric_offsets(offsets)
        if sym:
            channels.append(Channel(name, physical_name, sym))

    add(
        "Gamma_shell_1",
        "near-Gamma first shell",
        {
            (m, n)
            for m in range(-1, 2)
            for n in range(-1, 2)
            if (m, n) != (0, 0)
        },
    )
    for r in [2, 3]:
        add(
            f"Gamma_box_{2 * r + 1}x{2 * r + 1}",
            f"compact near-Gamma box with |m|,|n|<={r}",
            {
                (m, n)
                for m in range(-r, r + 1)
                for n in range(-r, r + 1)
                if (m, n) != (0, 0)
            },
        )

    for r in [3, 4, 6]:
        add(
            f"kx_axis_r{r}",
            f"kx-axis low-order line to order {r}",
            {(m, 0) for m in range(1, r + 1)},
        )
        add(
            f"ky_axis_r{r}",
            f"ky-axis low-order line to order {r}",
            {(0, n) for n in range(1, r + 1)},
        )
        add(
            f"axis_cross_r{r}",
            f"kx/ky low-order cross to order {r}",
            {(m, 0) for m in range(1, r + 1)}
            | {(0, n) for n in range(1, r + 1)},
        )
        add(
            f"diag_pos_r{r}",
            f"positive-diagonal low-order line to order {r}",
            {(q, q) for q in range(1, r + 1)},
        )
        add(
            f"diag_neg_r{r}",
            f"negative-diagonal low-order line to order {r}",
            {(q, -q) for q in range(1, r + 1)},
        )
        add(
            f"diag_cross_r{r}",
            f"two-diagonal low-order cross to order {r}",
            {(q, q) for q in range(1, r + 1)}
            | {(q, -q) for q in range(1, r + 1)},
        )

    # Primitive reciprocal-space rays provide one common coordinate dictionary
    # for off-axis pixels without inventing a separate arbitrary region per structure.
    primitive = [(0, 1)]
    for m in range(1, 4):
        for n in range(-3, 4):
            if math.gcd(abs(m), abs(n)) == 1:
                primitive.append((m, n))
    for m, n in primitive:
        max_component = max(abs(m), abs(n))
        steps = radius // max_component
        offsets = {(t * m, t * n) for t in range(1, steps + 1)}
        add(
            f"ray_m{m:+d}_n{n:+d}_r{radius}".replace("+", "p").replace("-", "m"),
            f"primitive low-order ray along ({m},{n}) within order {radius}",
            offsets,
        )

    # Raw counterparts of the old region definitions are retained only for a
    # blind comparison; they are not the old delta-FFT C_D/C_Gamma values.
    channels.append(
        Channel(
            "raw_reference_Diagonal_power_r2",
            "raw negative-diagonal modulation-power reference channel",
            symmetric_offsets({(1, -1), (2, -2)}),
            transform="raw_power_sum",
            source="raw_blind_comparison",
        )
    )
    channels.append(
        Channel(
            "raw_reference_Gamma_log_7x7",
            "raw near-Gamma compact log-amplitude reference channel",
            symmetric_offsets(
                {
                    (m, n)
                    for m in range(-3, 4)
                    for n in range(-3, 4)
                    if (m, n) != (0, 0)
                }
            ),
                transform="raw_log_mean",
            source="raw_blind_comparison",
        )
    )

    unique: dict[tuple[str, tuple[tuple[int, int], ...]], Channel] = {}
    for channel in channels:
        unique[(channel.transform, channel.offsets)] = channel
    return list(unique.values())


def center_within_slices(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    Xc = X.astype(np.float32, copy=True)
    yc = y.astype(np.float64, copy=True)
    for group in np.unique(groups):
        mask = groups == group
        Xc[mask] -= Xc[mask].mean(axis=0, keepdims=True)
        yc[mask] -= yc[mask].mean()
    return Xc, yc


def permute_within_groups(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = y.copy()
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        out[idx] = y[rng.permutation(idx)]
    return out


def fit_forest(X: np.ndarray, y: np.ndarray, seed: int) -> ExtraTreesRegressor:
    model = ExtraTreesRegressor(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        bootstrap=True,
        max_samples=0.85,
        oob_score=True,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def analyze_mode(
    target_mode: str,
    scan_axis: str,
    labels: pd.DataFrame,
    fft_log: np.ndarray,
    pair_index: list[dict],
    height: int,
    width: int,
    target_column: str,
    target_name: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, np.ndarray]:
    fixed_axis = "p2" if scan_axis == "p1" else "p1"
    sub = labels[labels["target_mode"] == target_mode].copy()
    counts = sub[f"{fixed_axis}_index"].value_counts()
    valid_groups = counts[counts >= MIN_POINTS_PER_SLICE].index
    sub = sub[sub[f"{fixed_axis}_index"].isin(valid_groups)].copy()
    array_idx = sub["npz_index"].to_numpy(dtype=int)
    X = fft_log[array_idx].reshape(len(sub), -1)
    y_raw = sub[target_column].to_numpy(dtype=float)
    groups = sub[f"{fixed_axis}_index"].to_numpy(dtype=int)
    Xc, yc = center_within_slices(X, y_raw, groups)

    repeat_importance = []
    oob_r2 = []
    for seed in RANDOM_SEEDS:
        model = fit_forest(Xc, yc, seed)
        repeat_importance.append(model.feature_importances_.astype(np.float64))
        oob_r2.append(safe_r2(yc, model.oob_prediction_))
    repeat_importance_arr = np.vstack(repeat_importance)
    mean_imp = repeat_importance_arr.mean(axis=0)
    std_imp = repeat_importance_arr.std(axis=0, ddof=1)

    null_y = permute_within_groups(yc, groups, 99173)
    null_model = fit_forest(Xc, null_y, 99173)
    null_oob_r2 = safe_r2(null_y, null_model.oob_prediction_)

    pair_repeat = np.zeros((len(RANDOM_SEEDS), len(pair_index)), dtype=np.float64)
    for j, pair in enumerate(pair_index):
        pair_repeat[:, j] = repeat_importance_arr[:, pair["flat_indices"]].sum(axis=1)
    pair_mean = pair_repeat.mean(axis=0)
    pair_std = pair_repeat.std(axis=0, ddof=1)
    pair_top_frequency = np.zeros(len(pair_index), dtype=float)
    low_pair_mask = np.array(
        [0 < p["order_inf"] <= LOW_ORDER_RADIUS for p in pair_index], dtype=bool
    )
    for repeat in pair_repeat:
        low_indices = np.flatnonzero(low_pair_mask)
        order = low_indices[np.argsort(repeat[low_indices])[::-1]]
        selected = order[:TOP_PAIR_COUNT_PER_MODE]
        pair_top_frequency[selected] += 1.0 / len(RANDOM_SEEDS)

    pair_rows = []
    low_mass = float(pair_mean[low_pair_mask].sum())
    low_rank_values = pair_mean[low_pair_mask]
    for j, pair in enumerate(pair_index):
        if pair["order_inf"] <= LOW_ORDER_RADIUS and pair["order_inf"] > 0:
            low_percentile = float(
                np.mean(low_rank_values <= pair_mean[j])
            )
        else:
            low_percentile = float("nan")
        pair_rows.append(
            {
                "target_mode": target_mode,
                "target_name": target_name,
                "topology_name": str(sub["topology_name"].iloc[0]),
                "scan_axis": scan_axis,
                "fixed_axis": fixed_axis,
                "mode_id": f"{target_mode}_{scan_axis}",
                "pair_m": pair["pair_m"],
                "pair_n": pair["pair_n"],
                "order_inf": pair["order_inf"],
                "order_l2": pair["order_l2"],
                "pixel_count": pair["pixel_count"],
                "pair_importance": float(pair_mean[j]),
                "pair_importance_std": float(pair_std[j]),
                "importance_fraction_low6": (
                    float(pair_mean[j] / low_mass) if low_mass > 0 else float("nan")
                ),
                "top10_low6_frequency": float(pair_top_frequency[j]),
                "low6_percentile": low_percentile,
            }
        )
    pair_df = pd.DataFrame(pair_rows)

    cy, cx = height // 2, width // 2
    pixel_rows = []
    top_thresholds = np.quantile(repeat_importance_arr, 0.99, axis=1)
    pixel_top_frequency = np.mean(
        repeat_importance_arr >= top_thresholds[:, None], axis=0
    )
    for iy in range(height):
        for ix in range(width):
            flat = iy * width + ix
            m, n = ix - cx, iy - cy
            pixel_rows.append(
                {
                    "target_mode": target_mode,
                    "target_name": target_name,
                    "topology_name": str(sub["topology_name"].iloc[0]),
                    "scan_axis": scan_axis,
                    "fixed_axis": fixed_axis,
                    "mode_id": f"{target_mode}_{scan_axis}",
                    "m": m,
                    "n": n,
                    "order_inf": max(abs(m), abs(n)),
                    "pixel_importance": float(mean_imp[flat]),
                    "pixel_importance_std": float(std_imp[flat]),
                    "top1pct_frequency": float(pixel_top_frequency[flat]),
                }
            )
    pixel_df = pd.DataFrame(pixel_rows)

    low_masses = {}
    for radius in [1, 2, 3, 4, 6, 8, 10]:
        low_masses[f"importance_mass_r{radius}"] = float(
            pair_mean[
                np.array([p["order_inf"] <= radius for p in pair_index], dtype=bool)
            ].sum()
        )
    median_oob = float(np.nanmedian(oob_r2))
    delta_null = median_oob - null_oob_r2
    supported = bool(
        median_oob >= SUPPORT_R2_MIN and delta_null >= SUPPORT_DELTA_NULL_MIN
    )
    summary = {
        "target_mode": target_mode,
        "target_name": target_name,
        "topology_name": str(sub["topology_name"].iloc[0]),
        "scan_axis": scan_axis,
        "fixed_axis": fixed_axis,
        "mode_id": f"{target_mode}_{scan_axis}",
        "n_samples": int(len(sub)),
        "n_slices": int(len(np.unique(groups))),
        "target_range": float(np.ptp(y_raw)),
        "target_residual_std": float(np.std(yc)),
        "oob_r2_median": median_oob,
        "oob_r2_min": float(np.nanmin(oob_r2)),
        "oob_r2_max": float(np.nanmax(oob_r2)),
        "null_oob_r2": float(null_oob_r2),
        "delta_oob_vs_null": float(delta_null),
        "supported_importance_map": supported,
        **low_masses,
    }
    symmetric_map = np.zeros((height, width), dtype=float)
    for value, pair in zip(pair_mean, pair_index):
        share = value / pair["pixel_count"]
        for flat in pair["flat_indices"]:
            iy, ix = divmod(flat, width)
            symmetric_map[iy, ix] = share
    return summary, pixel_df, pair_df, symmetric_map


def plot_mode_importance(
    maps: dict[str, np.ndarray], mode_summary: pd.DataFrame
) -> None:
    targets = sorted({key.rsplit("_", 1)[0] for key in maps})
    summary_idx = mode_summary.set_index("mode_id")
    for target in targets:
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4), constrained_layout=True)
        for col, scan in enumerate(["p1", "p2"]):
            mode_id = f"{target}_{scan}"
            data = maps[mode_id]
            radius = LOW_ORDER_RADIUS
            full_vmax = float(np.quantile(data[data > 0], 0.995))
            axes[0, col].imshow(
                data,
                origin="lower",
                cmap="magma",
                vmin=0,
                vmax=full_vmax,
                extent=(-33.5, 33.5, -33.5, 33.5),
            )
            row = summary_idx.loc[mode_id]
            support = "supported" if bool(row["supported_importance_map"]) else "exploratory"
            axes[0, col].set_title(
                f"{target} {scan}-scan full ({support}; OOB R2={row['oob_r2_median']:.2f})"
            )
            axes[0, col].set_xlabel("m")
            axes[0, col].set_ylabel("n")
            crop = data[
                33 - radius : 33 + radius + 1,
                33 - radius : 33 + radius + 1,
            ]
            crop_vmax = float(np.quantile(crop[crop > 0], 0.98))
            im = axes[1, col].imshow(
                crop,
                origin="lower",
                cmap="magma",
                vmin=0,
                vmax=crop_vmax,
                extent=(-radius - 0.5, radius + 0.5, -radius - 0.5, radius + 0.5),
            )
            axes[1, col].set_title(
                f"low-order |m|,|n|<={radius}; mass={row[f'importance_mass_r{radius}']:.2f}"
            )
            axes[1, col].set_xlabel("m")
            axes[1, col].set_ylabel("n")
            axes[1, col].set_xticks(range(-radius, radius + 1, 2))
            axes[1, col].set_yticks(range(-radius, radius + 1, 2))
            fig.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)
        fig.savefig(FIGURES / f"{target}_ExtraTrees_pixel_importance.png", dpi=220)
        plt.close(fig)


def channel_importance_table(
    pair_df: pd.DataFrame,
    mode_summary: pd.DataFrame,
    candidates: list[Channel],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pair_lookup = {
        mode_id: {
            (int(row.pair_m), int(row.pair_n)): float(row.pair_importance)
            for row in group.itertuples()
        }
        for mode_id, group in pair_df.groupby("mode_id")
    }
    low_mass_by_mode = mode_summary.set_index("mode_id")[
        f"importance_mass_r{LOW_ORDER_RADIUS}"
    ].to_dict()
    n_low_pixels = (2 * LOW_ORDER_RADIUS + 1) ** 2 - 1
    rows = []
    for channel in candidates:
        pair_keys = sorted({canonical_pair(m, n) for m, n in channel.offsets})
        for mode_id, lookup in pair_lookup.items():
            capture = float(sum(lookup.get(key, 0.0) for key in pair_keys))
            pixel_count = len(channel.offsets)
            low_mass = float(low_mass_by_mode[mode_id])
            low_fraction = capture / low_mass if low_mass > 0 else float("nan")
            enrichment = (
                (capture / pixel_count) / (low_mass / n_low_pixels)
                if pixel_count and low_mass > 0
                else float("nan")
            )
            rows.append(
                {
                    "mode_id": mode_id,
                    "channel_name": channel.name,
                    "physical_name": channel.physical_name,
                    "source": channel.source,
                    "transform": channel.transform,
                    "pixel_count": pixel_count,
                    "offsets_m_n": offset_text(channel.offsets),
                    "importance_capture": capture,
                    "importance_fraction_low6": low_fraction,
                    "enrichment_vs_low6_mean": enrichment,
                }
            )
    per_mode = pd.DataFrame(rows).merge(
        mode_summary[["mode_id", "supported_importance_map"]], on="mode_id", how="left"
    )
    supported = per_mode[per_mode["supported_importance_map"]].copy()
    if supported.empty:
        supported = per_mode.copy()
    consensus_rows = []
    for name, group in supported.groupby("channel_name"):
        first = group.iloc[0]
        coverage = float(np.mean(group["enrichment_vs_low6_mean"] >= 1.5))
        median_enrichment = float(np.nanmedian(group["enrichment_vs_low6_mean"]))
        mean_fraction = float(np.nanmean(group["importance_fraction_low6"]))
        pixel_count = int(first["pixel_count"])
        consensus_score = (
            max(median_enrichment, 0.0)
            * (0.25 + 0.75 * coverage)
            * mean_fraction
            / math.sqrt(max(pixel_count, 1))
        )
        consensus_rows.append(
            {
                "channel_name": name,
                "physical_name": first["physical_name"],
                "source": first["source"],
                "transform": first["transform"],
                "pixel_count": pixel_count,
                "offsets_m_n": first["offsets_m_n"],
                "supported_mode_count": int(group["mode_id"].nunique()),
                "mean_importance_fraction_low6": mean_fraction,
                "median_enrichment_vs_low6": median_enrichment,
                "coverage_enrichment_ge_1p5": coverage,
                "consensus_score": consensus_score,
            }
        )
    consensus = pd.DataFrame(consensus_rows).sort_values(
        ["consensus_score", "coverage_enrichment_ge_1p5", "pixel_count"],
        ascending=[False, False, True],
    )

    structured = consensus[consensus["source"] == "discovered_structured_candidate"].copy()
    selected_rows = []
    selected_sets: list[set[tuple[int, int]]] = []
    channel_by_name = {channel.name: channel for channel in candidates}
    for row in structured.itertuples():
        offsets = set(channel_by_name[row.channel_name].offsets)
        if row.coverage_enrichment_ge_1p5 < 0.20:
            continue
        # Treat nested candidates as the same channel family.  This prevents
        # selecting Gamma-shell/Gamma-box or axis-r3/axis-r6 as separate final
        # channels merely because one is a larger version of the other.
        if any(
            len(offsets & prior) / min(len(offsets), len(prior)) >= 0.75
            for prior in selected_sets
        ):
            continue
        selected_row = row._asdict()
        selected_row.pop("Index", None)
        selected_rows.append(selected_row)
        selected_sets.append(offsets)
        if len(selected_rows) == 3:
            break
    selected = pd.DataFrame(selected_rows)
    if not selected.empty:
        selected.insert(0, "channel_id", [f"U{i + 1}" for i in range(len(selected))])
    return per_mode, consensus, selected


def build_pair_consensus(
    pair_df: pd.DataFrame, mode_summary: pd.DataFrame
) -> pd.DataFrame:
    supported_modes = set(
        mode_summary.loc[
            mode_summary["supported_importance_map"], "mode_id"
        ].astype(str)
    )
    low = pair_df[
        (pair_df["order_inf"] > 0)
        & (pair_df["order_inf"] <= LOW_ORDER_RADIUS)
    ].copy()
    if supported_modes:
        low = low[low["mode_id"].isin(supported_modes)]
    rows = []
    for (m, n), group in low.groupby(["pair_m", "pair_n"]):
        coverage = float(np.mean(group["top10_low6_frequency"] >= 0.5))
        mean_fraction = float(np.mean(group["importance_fraction_low6"]))
        stability = float(np.mean(group["top10_low6_frequency"]))
        rows.append(
            {
                "pair_m": int(m),
                "pair_n": int(n),
                "order_inf": int(group["order_inf"].iloc[0]),
                "mode_count": int(group["mode_id"].nunique()),
                "mean_importance_fraction_low6": mean_fraction,
                "median_low6_percentile": float(np.median(group["low6_percentile"])),
                "mean_top10_frequency": stability,
                "coverage_stable_top10": coverage,
                "consensus_score": mean_fraction * (0.5 + 0.5 * coverage) * (0.5 + 0.5 * stability),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["consensus_score", "coverage_stable_top10"], ascending=False
    )


def channel_values(
    channel: Channel,
    fft_log: np.ndarray,
    fft_power: np.ndarray,
) -> np.ndarray:
    cy, cx = fft_log.shape[1] // 2, fft_log.shape[2] // 2
    iy = np.array([cy + n for m, n in channel.offsets], dtype=int)
    ix = np.array([cx + m for m, n in channel.offsets], dtype=int)
    if channel.transform == "raw_power_sum":
        return fft_power[:, iy, ix].sum(axis=1)
    return fft_log[:, iy, ix].mean(axis=1)


def validate_channels(
    labels: pd.DataFrame,
    fft_log: np.ndarray,
    fft_power: np.ndarray,
    selected: pd.DataFrame,
    candidates: list[Channel],
    target_column: str,
    target_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_lookup = {channel.name: channel for channel in candidates}
    selected_names = selected["channel_name"].tolist() if not selected.empty else []
    for legacy in [
        "raw_reference_Diagonal_power_r2",
        "raw_reference_Gamma_log_7x7",
    ]:
        if legacy not in selected_names:
            selected_names.append(legacy)
    values = {
        name: channel_values(candidate_lookup[name], fft_log, fft_power)
        for name in selected_names
    }
    slice_rows = []
    mode_rows = []
    for target_mode in sorted(labels["target_mode"].unique()):
        base = labels[labels["target_mode"] == target_mode].copy()
        for scan_axis, fixed_axis in [("p1", "p2"), ("p2", "p1")]:
            for channel_name in selected_names:
                channel = candidate_lookup[channel_name]
                total_sse = 0.0
                total_sst = 0.0
                total_abs = 0.0
                total_sq = 0.0
                total_n = 0
                r2_values = []
                for fixed_index, group in base.groupby(f"{fixed_axis}_index"):
                    if len(group) < MIN_POINTS_PER_SLICE:
                        continue
                    idx = group["npz_index"].to_numpy(dtype=int)
                    x = values[channel_name][idx]
                    y = group[target_column].to_numpy(dtype=float)
                    if np.nanstd(x) <= 1e-12 or np.nanstd(y) <= 1e-12:
                        continue
                    model = LinearRegression().fit(x.reshape(-1, 1), y)
                    pred = model.predict(x.reshape(-1, 1))
                    sse = float(np.sum((y - pred) ** 2))
                    sst = float(np.sum((y - y.mean()) ** 2))
                    r2_value = 1.0 - sse / sst if sst > 1e-15 else float("nan")
                    mae = float(mean_absolute_error(y, pred))
                    rmse = float(math.sqrt(mean_squared_error(y, pred)))
                    slice_rows.append(
                        {
                            "target_mode": target_mode,
                            "target_name": target_name,
                            "topology_name": str(group["topology_name"].iloc[0]),
                            "scan_axis": scan_axis,
                            "fixed_axis": fixed_axis,
                            "fixed_index": int(fixed_index),
                            "fixed_value": float(group[f"{fixed_axis}_value"].iloc[0]),
                            "channel_name": channel_name,
                            "channel_transform": channel.transform,
                            "n": int(len(group)),
                            "slope_target_per_channel": float(model.coef_[0]),
                            "intercept_target": float(model.intercept_),
                            "r2": r2_value,
                            "mae_target": mae,
                            "rmse_target": rmse,
                        }
                    )
                    total_sse += sse
                    total_sst += sst
                    total_abs += mae * len(group)
                    total_sq += rmse**2 * len(group)
                    total_n += len(group)
                    r2_values.append(r2_value)
                if total_n and total_sst > 1e-15:
                    mode_rows.append(
                        {
                            "target_mode": target_mode,
                            "target_name": target_name,
                            "topology_name": str(base["topology_name"].iloc[0]),
                            "scan_axis": scan_axis,
                            "fixed_axis": fixed_axis,
                            "mode_id": f"{target_mode}_{scan_axis}",
                            "channel_name": channel_name,
                            "channel_transform": channel.transform,
                            "n": total_n,
                            "n_slices": len(r2_values),
                            "within_slice_r2": 1.0 - total_sse / total_sst,
                            "weighted_mae_target": total_abs / total_n,
                            "weighted_rmse_target": math.sqrt(total_sq / total_n),
                            "median_slice_r2": float(np.nanmedian(r2_values)),
                            "min_slice_r2": float(np.nanmin(r2_values)),
                            "slices_r2_ge_0p8": int(np.sum(np.array(r2_values) >= 0.8)),
                        }
                    )
    return pd.DataFrame(mode_rows), pd.DataFrame(slice_rows)


def plot_consensus(
    maps: dict[str, np.ndarray],
    mode_summary: pd.DataFrame,
    pair_consensus: pd.DataFrame,
) -> None:
    supported = mode_summary.loc[
        mode_summary["supported_importance_map"], "mode_id"
    ].tolist()
    used = supported if supported else sorted(maps)
    aggregate = np.mean([maps[mode_id] for mode_id in used], axis=0)
    radius = LOW_ORDER_RADIUS
    crop = aggregate[
        33 - radius : 33 + radius + 1,
        33 - radius : 33 + radius + 1,
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    im0 = axes[0].imshow(
        aggregate,
        origin="lower",
        cmap="magma",
        extent=(-33.5, 33.5, -33.5, 33.5),
        vmax=float(np.quantile(aggregate[aggregate > 0], 0.995)),
    )
    axes[0].set_title(f"Consensus full map ({len(used)} supported modes)")
    axes[0].set_xlabel("m")
    axes[0].set_ylabel("n")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(
        crop,
        origin="lower",
        cmap="magma",
        extent=(-radius - 0.5, radius + 0.5, -radius - 0.5, radius + 0.5),
        vmax=float(np.quantile(crop[crop > 0], 0.98)),
    )
    for row in pair_consensus.head(10).itertuples():
        axes[1].text(row.pair_m, row.pair_n, f"({row.pair_m},{row.pair_n})", fontsize=7, color="cyan")
        if (row.pair_m, row.pair_n) != (0, 0):
            axes[1].text(-row.pair_m, -row.pair_n, "x", fontsize=7, color="cyan")
    axes[1].set_title(f"Unified low-order crop |m|,|n|<={radius}")
    axes[1].set_xlabel("m")
    axes[1].set_ylabel("n")
    axes[1].set_xticks(range(-radius, radius + 1, 2))
    axes[1].set_yticks(range(-radius, radius + 1, 2))
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.savefig(FIGURES / "consensus_ExtraTrees_importance_full_and_low_order.png", dpi=240)
    plt.close(fig)


def plot_channel_heatmaps(
    per_mode_importance: pd.DataFrame,
    selected: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    if selected.empty:
        return
    channels = selected["channel_name"].tolist()
    imp = (
        per_mode_importance[per_mode_importance["channel_name"].isin(channels)]
        .pivot(index="mode_id", columns="channel_name", values="enrichment_vs_low6_mean")
        .sort_index()
        .reindex(columns=channels)
    )
    val = (
        validation[validation["channel_name"].isin(channels)]
        .pivot(index="mode_id", columns="channel_name", values="within_slice_r2")
        .sort_index()
        .reindex(columns=channels)
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.4), constrained_layout=True)
    im0 = axes[0].imshow(imp.to_numpy(), aspect="auto", cmap="viridis")
    axes[0].set_title("ExtraTrees importance enrichment")
    axes[0].set_xticks(range(len(channels)), channels, rotation=55, ha="right")
    axes[0].set_yticks(range(len(imp.index)), imp.index)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(val.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("Retrospective within-slice linear R2")
    axes[1].set_xticks(range(len(channels)), channels, rotation=55, ha="right")
    axes[1].set_yticks(range(len(val.index)), val.index)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.savefig(FIGURES / "selected_unified_channel_importance_and_validation.png", dpi=230)
    plt.close(fig)


def write_report(
    labels: pd.DataFrame,
    mode_summary: pd.DataFrame,
    pair_consensus: pd.DataFrame,
    channel_consensus: pd.DataFrame,
    selected: pd.DataFrame,
    validation: pd.DataFrame,
    target_name: str,
    target_description: str,
) -> None:
    supported = mode_summary[mode_summary["supported_importance_map"]].copy()
    unsupported = mode_summary[~mode_summary["supported_importance_map"]].copy()
    mean_low6 = float(supported[f"importance_mass_r{LOW_ORDER_RADIUS}"].mean()) if len(supported) else float("nan")
    physical_structures = labels["topology_name"].nunique()
    target_modes = labels["target_mode"].nunique()
    selected_lines = []
    for row in selected.itertuples():
        selected_lines.append(
            f"- **{row.channel_id} / `{row.channel_name}`**：{row.physical_name}；"
            f"像素数 {row.pixel_count}；支持模式中的低阶重要性平均占比 "
            f"{row.mean_importance_fraction_low6:.3f}，富集覆盖率 {row.coverage_enrichment_ge_1p5:.3f}。"
        )
    if not selected_lines:
        selected_lines = ["- 没有候选通道通过当前跨模式富集覆盖门槛；像素图仅保留为探索结果。"]

    pair_lines = []
    for row in pair_consensus.head(10).itertuples():
        pair_lines.append(
            f"- `({row.pair_m:+d},{row.pair_n:+d})` 与其反演对称点："
            f"共识分数 {row.consensus_score:.4g}，稳定进入低阶前十的模式覆盖率 "
            f"{row.coverage_stable_top10:.3f}。"
        )

    validation_lines = []
    if not selected.empty:
        selected_names = selected["channel_name"].tolist()
        for name in selected_names:
            group = validation[validation["channel_name"] == name]
            if group.empty:
                continue
            validation_lines.append(
                f"- `{name}`（{target_name}）：14 条目标模式/扫描路径中的中位 within-slice R²="
                f"{group['within_slice_r2'].median():.3f}；R²≥0.8 的路径数="
                f"{int((group['within_slice_r2'] >= 0.8).sum())}/{len(group)}。"
            )

    legacy = channel_consensus[
        channel_consensus["source"] == "raw_blind_comparison"
    ]
    legacy_lines = []
    for row in legacy.itertuples():
        legacy_lines.append(
            f"- `{row.channel_name}`：共识排序分数 {row.consensus_score:.4g}，"
            f"富集覆盖率 {row.coverage_enrichment_ge_1p5:.3f}。"
        )

    selected_names = selected["channel_name"].tolist() if not selected.empty else []
    selected_best = (
        validation[validation["channel_name"].isin(selected_names)]
        .sort_values(["mode_id", "within_slice_r2"], ascending=[True, False])
        .groupby("mode_id", as_index=False)
        .head(1)
    )
    legacy_best = (
        validation[
            validation["channel_name"].isin(
                [
                    "raw_reference_Diagonal_power_r2",
                    "raw_reference_Gamma_log_7x7",
                ]
            )
        ]
        .sort_values(["mode_id", "within_slice_r2"], ascending=[True, False])
        .groupby("mode_id", as_index=False)
        .head(1)
    )
    selected_ge08 = int((selected_best["within_slice_r2"] >= 0.8).sum())
    legacy_ge08 = int((legacy_best["within_slice_r2"] >= 0.8).sum())
    selected_best_median = float(selected_best["within_slice_r2"].median())
    legacy_best_median = float(legacy_best["within_slice_r2"].median())

    weak_modes = ", ".join(unsupported["mode_id"].tolist()) or "无"
    report = f"""# ExtraTrees 像素重要性到统一低阶 (m,n) 通道：{target_name}

日期：2026-09-14

## 结论先行

本次从新数据 529×529 raw FFT 的中心 67×67 裁剪中，使用 `fft_raw_abs_log` 的完整像素特征预测 {target_description}，再按反演对称对 `(m,n)↔(-m,-n)` 合并，并统一投影到 `|m|,|n|≤{LOW_ORDER_RADIUS}` 的低阶通道字典。ExtraTrees 仅用于发现候选区域；自动选出的候选通道随后用逐结构、逐扫描路径、固定另一变量 slice 的 OLS 做验证。

在 {len(mode_summary)} 个“目标模式×扫描轴”任务中，有 {len(supported)} 个通过 OOB 与 slice 内置乱标签对照门槛；这些受支持任务的 `|m|,|n|≤{LOW_ORDER_RADIUS}` 区域平均承载 {mean_low6:.3f} 的总重要性。未通过门槛的任务仍输出重要性图，但只标为探索性结果，不能据此宣称物理通道。

像素共识首先给出的是**低阶通道图谱**，不是一个能替代现有主线的全局标量。自动归并的三个区域族取每条路径中的最佳者时，within-slice R²≥0.8 的路径为 {selected_ge08}/{len(selected_best)}，中位最佳 R²={selected_best_median:.3f}；同一 raw 裁剪构造的两个旧区域定义参考通道对应结果为 {legacy_ge08}/{len(legacy_best)} 和 {legacy_best_median:.3f}。因此本次 ExtraTrees 结果用于定位和整理辐射区域，不把 raw 参考通道当作旧 delta-FFT `C_D/C_Gamma` 主线。

## 数据范围

- 原始数据：七个结构 `AC, AD, CSR, DAN, PX, SR, TY`，最终包 2015 个样本（排除 `DAN231`）；ExtraTrees 使用 529×529 raw FFT 中心裁剪 `[231:298,231:298]` 的 67×67 像素。
- 合法峰位标签：{len(labels)} 条。
- 标签覆盖：{physical_structures} 个物理结构、{target_modes} 个 BIC 目标模式；未解析的 `DAN231` 未进入 ExtraTrees。
- `CSR187, CSR204, CSR221, CSR238, CSR255, CSR272, CSR289` 已按前序决定排除。
- 特征：`fft_raw_abs_log`；功率对照使用同一中心裁剪的 raw real/imag。
- 目标：`{target_name}`（{target_description}），在每个固定变量 slice 内中心化后用于隔离同一路径内的变化。

## ExtraTrees 稳定性与支持门槛

- 每个任务训练 {len(RANDOM_SEEDS)} 个独立随机种子的 ExtraTrees；每个森林 {N_ESTIMATORS} 棵树。
- 采用 bootstrap/OOB 预测，`max_features={MAX_FEATURES}`、`min_samples_leaf={MIN_SAMPLES_LEAF}`。
- 零模型：在每个固定变量 slice 内打乱目标残差。
- 支持门槛：中位 OOB R²≥{SUPPORT_R2_MIN:.2f} 且相对零模型提升≥{SUPPORT_DELTA_NULL_MIN:.2f}。
- 未通过门槛的任务：{weak_modes}。

## 统一低阶像素对

以下坐标来自受支持任务的共识排序；每一项均表示一个反演对称像素对，而不是单独孤立像素：

{chr(10).join(pair_lines)}

完整排序见 `tables/low_order_pair_consensus.csv`。

## 自动归并后的统一结构化通道

候选字典包括近 Γ 紧致区域、kx/ky 轴、正/负对角线，以及由低阶原始整数向量生成的反演对称射线。选择时同时考虑跨任务覆盖、相对低阶背景的富集和像素数，并对高度重叠的候选去重。

{chr(10).join(selected_lines)}

## 自动候选通道的 OLS slice 验证

结构化通道一旦自动选定，就不再为单个结构修改坐标。每个固定变量 slice 独立拟合 `{target_name}=a+bC`，再合并 SSE/SST 得到 within-slice R²：

{chr(10).join(validation_lines) if validation_lines else '- 当前没有通过统一选择门槛的通道可供验证。'}

这一步是同一数据集内的回顾性验证，不是独立外部确认；不能把高 R² 直接解释为因果辐射机制。

## 与旧通道区域定义的 raw 盲对照

旧项目 `C_D` 与 `C_Gamma` 的区域定义没有参与 ExtraTrees 训练或自动选择；本次仅用同一 raw 中心裁剪构造对应的参考区域通道做对照，不把它们当作旧 delta-FFT 数值：

{chr(10).join(legacy_lines)}

从独立发现后的回顾性 slice 拟合看，raw 参考区域通道与自动区域族的差异说明 impurity importance 的“区域重要”不等价于区域内所有像素都应以同权重求和；尤其负对角线核心像素对 `(±1,∓1)` 在共识中排名靠前，仍支持将该区域作为紧凑参考，而不是扩展为整个双对角交叉区域。

## 物理解释边界

1. 高维像素之间存在强共线性，特别是傅里叶幅值的反演对称点；因此必须看成对通道，不应解释单像素的重要性差异。
2. ExtraTrees impurity importance 会在相关像素之间分摊，本次用多随机种子、反演对称合并、OOB 零模型和固定通道验证降低这种不稳定性，但不能完全消除。
3. `|m|,|n|≤{LOW_ORDER_RADIUS}` 之外的重要性不会被强行改写为低阶结论。每个任务的低阶重要性质量见 `tables/mode_model_and_low_order_mass.csv`。
4. 对未通过 OOB 支持门槛的任务，只保留区域线索，不计入统一通道共识。
5. 本版本只分析 `{target_name}`；另一目标另存于对应版本目录。

## 文件索引

- `tables/mode_model_and_low_order_mass.csv`：每个目标模式/扫描轴的 OOB、零模型和低阶重要性质量。
- `tables/pixel_importance_full.csv`：完整 67×67 像素重要性、标准差和 top-1% 稳定频率。
- `tables/inversion_pair_importance_full.csv`：反演对称像素对重要性。
- `tables/low_order_pair_consensus.csv`：统一低阶 `(m,n)` 像素对共识。
- `tables/structured_channel_importance_by_mode.csv`：固定结构化通道在每个任务中的重要性富集。
- `tables/structured_channel_consensus.csv`：跨任务的结构化通道排序。
- `tables/selected_unified_low_order_channels.csv`：最终自动选出的统一通道定义。
- `tables/channel_validation_by_mode.csv`：固定通道的逐路径汇总验证。
- `tables/channel_validation_by_slice.csv`：固定通道的逐 slice 拟合。
- `figures/`：每个目标模式的完整/低阶重要性图、共识图和通道验证热图。
"""
    (OUT / "EXTRATREES_PIXEL_TO_LOW_ORDER_CHANNEL_REPORT_CN.md").write_text(
        report, encoding="utf-8-sig"
    )


def load_discovery_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load raw center-cropped K-space arrays and peak/Q labels from the strict split."""
    label_frames: list[pd.DataFrame] = []
    raw_channels: list[np.ndarray] = []
    for split_name in SPLITS:
        path = DISCOVERY_SPLIT_ROOT / "kspace" / f"{split_name}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=True) as data:
            required = {
                "record_id",
                "sample_id",
                "topology_name",
                "structure_id",
                "p1_index",
                "p2_index",
                "p1_value",
                "p2_value",
                "peak_center_nm",
                "interpolated_q",
                "peak_resolved",
                "full_dataset_index",
                "x_kspace_raw",
                "kspace_channel_order",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(f"{path}: missing required keys {missing}")
            channel_order = tuple(str(value) for value in data["kspace_channel_order"])
            if channel_order != EXPECTED_RAW_CHANNELS:
                raise RuntimeError(f"{path}: unexpected raw K-space channel order {channel_order}")
            channels = np.asarray(data["x_kspace_raw"], dtype=np.float32)
            if channels.ndim != 4 or channels.shape[1:] != (5, 67, 67):
                raise RuntimeError(f"{path}: expected x_kspace_raw (...,5,67,67), found {channels.shape}")
            if not np.isfinite(channels).all():
                raise RuntimeError(f"{path}: non-finite raw K-space values")
            record_ids = data["record_id"].astype(str)
            q_values = data["interpolated_q"].astype(float)
            label_frames.append(
                pd.DataFrame(
                    {
                        "record_id": record_ids,
                        "sample_id": data["sample_id"].astype(str),
                        "topology_name": data["topology_name"].astype(str),
                        "structure_id": data["structure_id"].astype(int),
                        "target_mode": data["topology_name"].astype(str),
                        "p1_index": data["p1_index"].astype(int),
                        "p2_index": data["p2_index"].astype(int),
                        "p1_value": data["p1_value"].astype(float),
                        "p2_value": data["p2_value"].astype(float),
                        "center_nm": data["peak_center_nm"].astype(float),
                        "q_value": q_values,
                        "lnQ": np.log(
                            q_values,
                            out=np.full_like(q_values, np.nan),
                            where=np.isfinite(q_values) & (q_values > 0),
                        ),
                        "invQ": np.divide(
                            1.0,
                            np.sqrt(q_values),
                            out=np.full_like(q_values, np.nan),
                            where=np.isfinite(q_values) & (q_values > 0),
                        ),
                        "peak_resolved": data["peak_resolved"].astype(int),
                        "full_dataset_index": data["full_dataset_index"].astype(int),
                        "source_split": np.asarray([split_name] * len(record_ids)),
                    }
                )
            )
            raw_channels.append(channels)

    all_labels = pd.concat(label_frames, ignore_index=True)
    all_channels = np.concatenate(raw_channels, axis=0)
    if len(all_labels) != 2015 or all_channels.shape[0] != 2015:
        raise RuntimeError(
            f"Expected 2015 rows after recombining strict split, found labels={len(all_labels)}, channels={all_channels.shape[0]}"
        )
    if all_labels["record_id"].duplicated().any() or all_labels["full_dataset_index"].duplicated().any():
        raise RuntimeError("Strict split package contains duplicate record_id/full_dataset_index values")
    order = np.argsort(all_labels["full_dataset_index"].to_numpy(dtype=int))
    all_labels = all_labels.iloc[order].reset_index(drop=True)
    all_channels = all_channels[order]
    if all_labels["full_dataset_index"].tolist() != list(range(2015)):
        raise RuntimeError("full_dataset_index does not cover 0..2014 exactly")

    q_target_column = "lnQ" if TARGET_KIND == "lnQ" else "invQ"
    valid = (
        (all_labels["peak_resolved"].to_numpy(dtype=int) > 0)
        & np.isfinite(all_labels["center_nm"].to_numpy(dtype=float))
        & np.isfinite(all_labels[q_target_column].to_numpy(dtype=float))
    )
    n_raw_samples = len(all_labels)
    labels = all_labels.loc[valid].copy().reset_index(drop=True)
    channels = all_channels[valid]
    labels["npz_index"] = np.arange(len(labels), dtype=int)
    if len(labels) != 2015:
        raise RuntimeError(f"Expected 2015 resolved peak labels, found {len(labels)}")
    fft_log = channels[:, 2].astype(np.float32)
    fft_real = channels[:, 0].astype(np.float32)
    fft_imag = channels[:, 1].astype(np.float32)
    return labels, fft_log, fft_real, fft_imag, n_raw_samples


def main(argv: list[str] | None = None) -> None:
    global TARGET_KIND, OUT, TABLES, FIGURES

    parser = argparse.ArgumentParser(
        description="ExtraTrees discovery and OLS validation on raw 529x529 FFT center crops."
    )
    parser.add_argument(
        "--target",
        choices=("peak_position", "invQ", "lnQ"),
        required=True,
        help="target to analyze: peak center wavelength, 1/sqrt(Q), or ln(Q)",
    )
    args = parser.parse_args(argv)
    TARGET_KIND = args.target
    target_column, target_name, target_description = {
        "peak_position": (
            "center_nm",
            "peak_position_nm",
            "selected qBIC peak center wavelength in nm",
        ),
        "invQ": (
            "invQ",
            "invQ",
            "1/sqrt(Q), with Q equal to the interpolated apparent Q label",
        ),
        "lnQ": (
            "lnQ",
            "lnQ",
            "natural logarithm ln(Q), with Q equal to the interpolated apparent Q label",
        ),
    }[TARGET_KIND]

    OUT = OUT_ROOT / TARGET_KIND
    TABLES = OUT / "tables"
    FIGURES = OUT / "figures"
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    if not SOURCE_SPECTRA.exists():
        raise FileNotFoundError(SOURCE_SPECTRA)
    labels, fft_log, fft_real, fft_imag, n_raw_samples = load_discovery_data()
    fft_power = fft_real.astype(np.float64) ** 2 + fft_imag.astype(np.float64) ** 2

    height, width = fft_log.shape[1:]
    if (height, width) != (67, 67):
        raise RuntimeError(f"Unexpected FFT shape: {(height, width)}")
    pair_index = build_pair_index(height, width)

    summaries = []
    pixel_frames = []
    pair_frames = []
    maps: dict[str, np.ndarray] = {}
    for target_mode in sorted(labels["target_mode"].unique()):
        for scan_axis in ["p1", "p2"]:
            summary, pixels, pairs, symmetric_map = analyze_mode(
                target_mode,
                scan_axis,
                labels,
                fft_log,
                pair_index,
                height,
                width,
                target_column,
                target_name,
            )
            summaries.append(summary)
            pixel_frames.append(pixels)
            pair_frames.append(pairs)
            maps[summary["mode_id"]] = symmetric_map
            print(
                summary["mode_id"],
                "n=", summary["n_samples"],
                "oob=", f"{summary['oob_r2_median']:.3f}",
                "null=", f"{summary['null_oob_r2']:.3f}",
                "low6=", f"{summary['importance_mass_r6']:.3f}",
                "supported=", summary["supported_importance_map"],
                flush=True,
            )

    mode_summary = pd.DataFrame(summaries).sort_values(["target_mode", "scan_axis"])
    pixel_df = pd.concat(pixel_frames, ignore_index=True)
    pair_df = pd.concat(pair_frames, ignore_index=True)
    pair_consensus = build_pair_consensus(pair_df, mode_summary)
    candidates = build_structured_candidates()
    per_mode_channel, channel_consensus, selected = channel_importance_table(
        pair_df, mode_summary, candidates
    )
    validation, validation_slices = validate_channels(
        labels,
        fft_log,
        fft_power,
        selected,
        candidates,
        target_column,
        target_name,
    )

    mode_summary.to_csv(TABLES / "mode_model_and_low_order_mass.csv", index=False)
    pixel_df.to_csv(TABLES / "pixel_importance_full.csv", index=False)
    pair_df.to_csv(TABLES / "inversion_pair_importance_full.csv", index=False)
    pair_consensus.to_csv(TABLES / "low_order_pair_consensus.csv", index=False)
    per_mode_channel.to_csv(TABLES / "structured_channel_importance_by_mode.csv", index=False)
    channel_consensus.to_csv(TABLES / "structured_channel_consensus.csv", index=False)
    selected.to_csv(TABLES / "selected_unified_low_order_channels.csv", index=False)
    validation.to_csv(TABLES / "channel_validation_by_mode.csv", index=False)
    validation_slices.to_csv(TABLES / "channel_validation_by_slice.csv", index=False)

    selected_names = selected["channel_name"].tolist() if not selected.empty else []
    selected_validation = validation[
        validation["channel_name"].isin(selected_names)
    ].copy()
    selected_validation_slices = validation_slices[
        validation_slices["channel_name"].isin(selected_names)
    ].copy()
    selected_validation.to_csv(TABLES / "selected_channel_ols_by_mode.csv", index=False)
    selected_validation_slices.to_csv(
        TABLES / "selected_channel_ols_by_slice.csv", index=False
    )

    target_metadata = {
        "target_kind": TARGET_KIND,
        "target_column": target_column,
        "target_name": target_name,
        "target_description": target_description,
        "q_source_column": "interpolated_q",
        "invQ_definition": "1/sqrt(interpolated_q)" if TARGET_KIND == "invQ" else None,
        "lnQ_definition": "ln(interpolated_q)" if TARGET_KIND == "lnQ" else None,
        "n_raw_samples": int(n_raw_samples),
        "n_usable_samples": int(len(labels)),
        "excluded_record_ids": ["DAN231"],
        "feature_source": "strict_split/kspace/x_kspace_raw; source_spectra is label/provenance only",
        "feature": "x_kspace_raw[:,2] = fft_raw_abs_log",
        "raw_center_crop": {
            "source_shape": [529, 529],
            "row_slice": "[231:298]",
            "col_slice": "[231:298]",
            "output_shape": [67, 67],
        },
        "selected_ols_tables": [
            "tables/selected_channel_ols_by_mode.csv",
            "tables/selected_channel_ols_by_slice.csv",
        ],
    }
    (OUT / "target_metadata.json").write_text(
        json.dumps(target_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_mode_importance(maps, mode_summary)
    plot_consensus(maps, mode_summary, pair_consensus)
    plot_channel_heatmaps(per_mode_channel, selected, validation)
    write_report(
        labels,
        mode_summary,
        pair_consensus,
        channel_consensus,
        selected,
        validation,
        target_name,
        target_description,
    )

    audit = {
        "date": "2026-09-16",
        "target_kind": TARGET_KIND,
        "target_column": target_column,
        "target_name": target_name,
        "target_description": target_description,
        "processed_for_deep_learning_root": str(DL_ROOT),
        "discovery_split_policy": DISCOVERY_SPLIT_POLICY,
        "raw_kspace_source": str(DISCOVERY_SPLIT_ROOT / "kspace"),
        "source_spectra_npz": str(SOURCE_SPECTRA),
        "source_spectra_npz_sha256": sha256_file(SOURCE_SPECTRA),
        "source_spectra_role": "label/provenance only; raw feature arrays are read from strict_split/kspace/x_kspace_raw",
        "n_raw_samples": int(n_raw_samples),
        "n_usable_target_labels": int(len(labels)),
        "physical_topologies_with_labels": sorted(labels["topology_name"].unique().tolist()),
        "target_modes": sorted(labels["target_mode"].unique().tolist()),
        "unresolved_rows_excluded": ["DAN231"],
        "raw_topologies_without_usable_labels": [],
        "feature": "x_kspace_raw[:,2] = fft_raw_abs_log from the raw 529x529 FFT center crop [231:298,231:298]",
        "kspace_channel_order": list(EXPECTED_RAW_CHANNELS),
        "power_reference": "x_kspace_raw[:,0]^2 + x_kspace_raw[:,1]^2 on the same raw 67x67 center crop",
        "coordinate_convention": "array[row,col] -> n=row-33, m=col-33",
        "inverse_symmetry_merge": "(m,n) with (-m,-n)",
        "low_order_radius": LOW_ORDER_RADIUS,
        "seeds": RANDOM_SEEDS,
        "n_estimators_per_seed": N_ESTIMATORS,
        "support_gate": {
            "oob_r2_median_min": SUPPORT_R2_MIN,
            "delta_oob_vs_within_slice_permutation_null_min": SUPPORT_DELTA_NULL_MIN,
        },
        "supported_mode_count": int(mode_summary["supported_importance_map"].sum()),
        "selected_channel_count": int(len(selected)),
        "selected_ols_tables": [
            "tables/selected_channel_ols_by_mode.csv",
            "tables/selected_channel_ols_by_slice.csv",
        ],
        "interpretation": "retrospective discovery and internal validation, not external causal proof",
    }
    (TABLES / "analysis_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("OUTPUT", OUT, flush=True)


if __name__ == "__main__":
    main()
