from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
DL_ROOT = PROJECT_ROOT / "01_Data_and_Processed" / "01_Processed_For_DeepLearning"
STRICT_KSPACE = DL_ROOT / "strict_split" / "kspace"
CD_CGAMMA_NPZ = DL_ROOT / "C_D_C_Gamma_current2015.npz"
OUT_ROOT = (
    PROJECT_ROOT
    / "02_Kspace_Channels"
    / "02_With_Variables"
    / "07_CD_CGamma_OLS_SR_p1_20260915"
)
TABLES = OUT_ROOT / "tables"
FIGURES = OUT_ROOT / "figures"
AUDIT = OUT_ROOT / "audit"

STRUCTURES = ["AC", "AD", "CSR", "DAN", "PX", "SR", "TY"]
SPLITS = ["train", "val", "test"]
TARGET_KINDS = ["peak_position", "lnQ"]
TARGET_LABELS = {
    "peak_position": ("peak_position_nm", "peak_center_nm", "nm"),
    "lnQ": ("lnQ", "lnQ", "natural log of Q"),
}
LEGACY_CHANNELS = ["C_D", "C_Gamma"]
CSR_BRANCH_FIXED_INDEX = 9
# User correction: SR uses the p1 scan direction.  The other structures are
# selected from the current C_D/C_Gamma slice comparison below.
FORCED_DIRECTIONS = {"SR": "p1"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_strict_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    frames: list[pd.DataFrame] = []
    raw_arrays: list[np.ndarray] = []
    spectra: list[np.ndarray] = []
    wavelengths: list[np.ndarray] = []
    for split in SPLITS:
        path = STRICT_KSPACE / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            required = {
                "record_id",
                "sample_id",
                "topology_name",
                "p1_index",
                "p2_index",
                "p1_value",
                "p2_value",
                "peak_center_nm",
                "interpolated_q",
                "peak_resolved",
                "full_dataset_index",
                "x_kspace_raw",
                "bic_wavelength_nm",
                "bic_spectrum",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(f"{path}: missing keys {missing}")
            x = np.asarray(data["x_kspace_raw"], dtype=np.float64)
            if x.ndim != 4 or x.shape[1:] != (5, 67, 67):
                raise RuntimeError(f"{path}: unexpected x_kspace_raw shape {x.shape}")
            frames.append(
                pd.DataFrame(
                    {
                        "record_id": data["record_id"].astype(str),
                        "sample_id": data["sample_id"].astype(str),
                        "topology_name": data["topology_name"].astype(str),
                        "p1_index": data["p1_index"].astype(int),
                        "p2_index": data["p2_index"].astype(int),
                        "p1_value": data["p1_value"].astype(float),
                        "p2_value": data["p2_value"].astype(float),
                        "peak_center_nm": data["peak_center_nm"].astype(float),
                        "interpolated_q": data["interpolated_q"].astype(float),
                        "peak_resolved": data["peak_resolved"].astype(int),
                        "full_dataset_index": data["full_dataset_index"].astype(int),
                        "source_split": split,
                    }
                )
            )
            raw_arrays.append(x)
            spectra.append(np.asarray(data["bic_spectrum"], dtype=np.float64))
            wavelengths.append(np.asarray(data["bic_wavelength_nm"], dtype=np.float64))

    frame = pd.concat(frames, ignore_index=True)
    raw = np.concatenate(raw_arrays, axis=0)
    spec = np.concatenate(spectra, axis=0)
    wave = np.concatenate(wavelengths, axis=0)
    order = np.argsort(frame["full_dataset_index"].to_numpy(dtype=int))
    frame = frame.iloc[order].reset_index(drop=True)
    raw = raw[order]
    spec = spec[order]
    wave = wave[order]
    if len(frame) != 2015 or raw.shape[0] != 2015:
        raise RuntimeError(f"Expected 2015 strict samples, got {len(frame)} and {raw.shape[0]}")
    if frame["record_id"].duplicated().any() or frame["full_dataset_index"].duplicated().any():
        raise RuntimeError("Duplicate record_id or full_dataset_index in strict package")
    if frame["full_dataset_index"].tolist() != list(range(2015)):
        raise RuntimeError("full_dataset_index does not cover 0..2014")
    if not np.isfinite(raw).all() or not np.isfinite(spec).all() or not np.isfinite(wave).all():
        raise RuntimeError("Non-finite strict K-space or spectrum values")
    frame["array_index"] = np.arange(len(frame), dtype=int)
    return frame, raw, spec, wave


def join_cd_cgamma(frame: pd.DataFrame) -> pd.DataFrame:
    if not CD_CGAMMA_NPZ.exists():
        raise FileNotFoundError(CD_CGAMMA_NPZ)
    with np.load(CD_CGAMMA_NPZ, allow_pickle=False) as data:
        order = np.argsort(data["full_dataset_index"].astype(int))
        c = pd.DataFrame(
            {
                "record_id": data["record_id"][order].astype(str),
                "full_dataset_index": data["full_dataset_index"][order].astype(int),
                "p1_index_c": data["p1_index"][order].astype(int),
                "p2_index_c": data["p2_index"][order].astype(int),
                "C_D": data["C_D"][order].astype(float),
                "C_Gamma": data["C_Gamma"][order].astype(float),
            }
        )
        if not bool(np.asarray(data["center_excluded"]).item()):
            raise RuntimeError("C_D/C_Gamma package does not exclude the central point")
        grid_size = int(np.asarray(data["grid_size"]).item())
        if grid_size != 529:
            raise RuntimeError(f"C_D/C_Gamma package must be the supplied 529 grid, got {grid_size}")
        fft_convention = str(np.asarray(data["fft_convention"]).item())
        if "fftshift" not in fft_convention or "mean" not in fft_convention:
            raise RuntimeError(f"Unexpected C_D/C_Gamma convention: {fft_convention}")
    if len(c) != len(frame):
        raise RuntimeError(f"C_D/C_Gamma count mismatch: {len(c)} vs {len(frame)}")
    if not np.array_equal(frame["record_id"].to_numpy(str), c["record_id"].to_numpy(str)):
        raise RuntimeError("C_D/C_Gamma record IDs are not aligned with strict K-space rows")
    if not np.array_equal(frame["full_dataset_index"], c["full_dataset_index"]):
        raise RuntimeError("C_D/C_Gamma full_dataset_index is not aligned")
    if not np.array_equal(frame["p1_index"], c["p1_index_c"]) or not np.array_equal(
        frame["p2_index"], c["p2_index_c"]
    ):
        raise RuntimeError("C_D/C_Gamma p1/p2 coordinates are not aligned")
    out = frame.copy()
    out["C_D"] = c["C_D"].to_numpy()
    out["C_Gamma"] = c["C_Gamma"].to_numpy()
    q = out["interpolated_q"].to_numpy(dtype=float)
    out["lnQ"] = np.log(q, out=np.full(q.shape, np.nan, dtype=float), where=np.isfinite(q) & (q > 0))
    return out


def fit_one(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit one ordinary least-squares line and return auditable metrics."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    result = {
        "n": int(len(x)),
        "valid": False,
        "slope": np.nan,
        "intercept": np.nan,
        "r2": np.nan,
        "mae": np.nan,
        "rmse": np.nan,
        "sse": np.nan,
        "sst": np.nan,
        "x_min": np.nan,
        "x_max": np.nan,
        "y_min": np.nan,
        "y_max": np.nan,
    }
    if len(x) < 4 or np.ptp(x) <= 1e-14 or np.ptp(y) <= 1e-14:
        if len(x):
            result.update(
                {
                    "x_min": float(np.min(x)),
                    "x_max": float(np.max(x)),
                    "y_min": float(np.min(y)),
                    "y_max": float(np.max(y)),
                }
            )
        return result
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    residual = y - pred
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 1e-24 else np.nan
    result.update(
        {
            "valid": bool(np.isfinite(slope) and np.isfinite(intercept)),
            "slope": float(slope),
            "intercept": float(intercept),
            "r2": r2,
            "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "sse": sse,
            "sst": sst,
            "x_min": float(np.min(x)),
            "x_max": float(np.max(x)),
            "y_min": float(np.min(y)),
            "y_max": float(np.max(y)),
        }
    )
    return result


def summarize_direction(
    frame: pd.DataFrame,
    values: np.ndarray,
    structure: str,
    target_kind: str,
    target_name: str,
    scan_axis: str,
    channel_group: str,
    channel_name: str,
    transform: str,
    source: str,
    definition: str,
) -> tuple[dict, list[dict]]:
    """Fit one feature to one target in every fixed-parameter slice."""
    subset = frame.loc[frame["topology_name"] == structure].copy()
    scan_col = f"{scan_axis}_index"
    fixed_axis = "p2" if scan_axis == "p1" else "p1"
    fixed_col = f"{fixed_axis}_index"
    x_all = np.asarray(values[subset["array_index"].to_numpy(dtype=int)], dtype=float)
    y_all = subset[target_name].to_numpy(dtype=float)
    pooled = fit_one(x_all, y_all)

    slice_rows: list[dict] = []
    for fixed_index, group in subset.groupby(fixed_col, sort=True):
        idx = group["array_index"].to_numpy(dtype=int)
        fit = fit_one(values[idx], group[target_name].to_numpy(dtype=float))
        scan_values = group[f"{scan_axis}_value"].to_numpy(dtype=float)
        fixed_values = group[f"{fixed_axis}_value"].to_numpy(dtype=float)
        slice_rows.append(
            {
                "structure": structure,
                "target_kind": target_kind,
                "target_name": target_name,
                "channel_group": channel_group,
                "channel_name": channel_name,
                "transform": transform,
                "source": source,
                "definition": definition,
                "scan_axis": scan_axis,
                "fixed_axis": fixed_axis,
                "fixed_index": int(fixed_index),
                "fixed_value": float(np.nanmedian(fixed_values)),
                "scan_min": float(np.nanmin(scan_values)),
                "scan_max": float(np.nanmax(scan_values)),
                **fit,
            }
        )

    valid_slices = [
        row
        for row in slice_rows
        if bool(row["valid"]) and np.isfinite(row["r2"]) and np.isfinite(row["mae"])
    ]
    r2_values = np.asarray([row["r2"] for row in valid_slices], dtype=float)
    n_valid = int(sum(row["n"] for row in valid_slices))
    if n_valid:
        weighted_mae = float(
            sum(row["mae"] * row["n"] for row in valid_slices) / n_valid
        )
        weighted_rmse = float(
            np.sqrt(sum((row["rmse"] ** 2) * row["n"] for row in valid_slices) / n_valid)
        )
    else:
        weighted_mae = np.nan
        weighted_rmse = np.nan
    target_std = float(np.nanstd(y_all))
    normalized_mae = (
        float(weighted_mae / target_std)
        if np.isfinite(weighted_mae) and target_std > 1e-14
        else np.nan
    )
    summary = {
        "structure": structure,
        "target_kind": target_kind,
        "target_name": target_name,
        "channel_group": channel_group,
        "channel_name": channel_name,
        "transform": transform,
        "source": source,
        "definition": definition,
        "scan_axis": scan_axis,
        "fixed_axis": fixed_axis,
        "n": int(len(subset)),
        "n_slices_total": int(len(slice_rows)),
        "n_slices": int(len(valid_slices)),
        "n_valid_rows_in_slices": n_valid,
        "scan_index_min": int(subset[scan_col].min()),
        "scan_index_max": int(subset[scan_col].max()),
        "scan_value_min": float(subset[f"{scan_axis}_value"].min()),
        "scan_value_max": float(subset[f"{scan_axis}_value"].max()),
        "fixed_index_min": int(subset[fixed_col].min()),
        "fixed_index_max": int(subset[fixed_col].max()),
        "fixed_value_min": float(subset[f"{fixed_axis}_value"].min()),
        "fixed_value_max": float(subset[f"{fixed_axis}_value"].max()),
        "pooled_slope": pooled["slope"],
        "pooled_intercept": pooled["intercept"],
        "pooled_r2": pooled["r2"],
        "pooled_mae": pooled["mae"],
        "pooled_rmse": pooled["rmse"],
        "within_slice_r2_median": float(np.nanmedian(r2_values))
        if len(r2_values)
        else np.nan,
        "within_slice_r2_mean": float(np.nanmean(r2_values))
        if len(r2_values)
        else np.nan,
        "within_slice_r2_min": float(np.nanmin(r2_values))
        if len(r2_values)
        else np.nan,
        "within_slice_r2_max": float(np.nanmax(r2_values))
        if len(r2_values)
        else np.nan,
        "n_slices_r2_ge_0p8": int(np.sum(r2_values >= 0.8)),
        "weighted_slice_mae": weighted_mae,
        "weighted_slice_rmse": weighted_rmse,
        "normalized_weighted_mae": normalized_mae,
        "target_std": target_std,
        "target_min": float(np.nanmin(y_all)),
        "target_max": float(np.nanmax(y_all)),
        "channel_min": float(np.nanmin(x_all)),
        "channel_max": float(np.nanmax(x_all)),
        "slice_r2_values": json.dumps(r2_values.tolist(), ensure_ascii=False),
    }
    return summary, slice_rows


def build_ols_results(
    frame: pd.DataFrame,
    cd_values: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build all p1/p2 OLS summaries for C_D and C_Gamma only."""
    definitions = {
        "C_D": (
            "supplied 529x529 centered delta-FFT power at offsets (1,-1),(-1,1),(2,-2),(-2,2); center excluded"
        ),
        "C_Gamma": (
            "supplied 529x529 mean log(1+abs(centered delta-FFT)) over 48 centered 7x7 offsets; center excluded"
        ),
    }
    result_rows: list[dict] = []
    slice_rows: list[dict] = []
    for structure in STRUCTURES:
        for scan_axis in ("p1", "p2"):
            for target_kind in TARGET_KINDS:
                target_name = TARGET_LABELS[target_kind][1]
                for channel_name in LEGACY_CHANNELS:
                    summary, slices = summarize_direction(
                        frame,
                        cd_values[channel_name],
                        structure,
                        target_kind,
                        target_name,
                        scan_axis,
                        "C_D_C_Gamma",
                        channel_name,
                        "centered_delta_fft",
                        str(CD_CGAMMA_NPZ),
                        definitions[channel_name],
                    )
                    result_rows.append(summary)
                    slice_rows.extend(slices)
    return pd.DataFrame(result_rows), pd.DataFrame(slice_rows)


def select_one_direction_per_structure(
    results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare p1 and p2 from C_D/C_Gamma and select exactly one axis."""
    baseline = results.loc[results["channel_group"] == "C_D_C_Gamma"].copy()
    selection_rows: list[dict] = []
    screening_rows: list[dict] = []
    rule = (
        "For each structure compare p1 and p2 using the four C_D/C_Gamma fits "
        "(peak position and lnQ); rank by median slice R2, mean slice R2, "
        "minimum slice R2, then ascending normalized MAE. SR is fixed to p1 "
        "by user correction; no ExtraTrees channels are fitted."
    )
    for structure in STRUCTURES:
        candidates: list[dict] = []
        for axis in ("p1", "p2"):
            part = baseline.loc[
                (baseline["structure"] == structure) & (baseline["scan_axis"] == axis)
            ]
            if len(part) != 4:
                raise RuntimeError(
                    f"Expected four baseline rows for {structure}/{axis}, got {len(part)}"
                )
            candidates.append(
                {
                    "structure": structure,
                    "scan_axis": axis,
                    "baseline_median_slice_r2": float(part["within_slice_r2_median"].median()),
                    "baseline_mean_slice_r2": float(part["within_slice_r2_mean"].mean()),
                    "baseline_min_slice_r2": float(part["within_slice_r2_min"].min()),
                    "baseline_median_normalized_mae": float(
                        part["normalized_weighted_mae"].median()
                    ),
                    "baseline_mean_normalized_mae": float(
                        part["normalized_weighted_mae"].mean()
                    ),
                    "baseline_rows": 4,
                    "selection_rule": rule,
                }
            )
        for candidate in candidates:
            screening_rows.append({**candidate, "selected": False})
        if structure in FORCED_DIRECTIONS:
            selected = next(
                row for row in candidates if row["scan_axis"] == FORCED_DIRECTIONS[structure]
            )
        else:
            ranked = sorted(
                candidates,
                key=lambda row: (
                    -np.nan_to_num(row["baseline_median_slice_r2"], nan=-np.inf),
                    -np.nan_to_num(row["baseline_mean_slice_r2"], nan=-np.inf),
                    -np.nan_to_num(row["baseline_min_slice_r2"], nan=-np.inf),
                    np.nan_to_num(row["baseline_median_normalized_mae"], nan=np.inf),
                ),
            )
            selected = ranked[0]
        selection_rows.append({**selected, "selected": True})
        for row in screening_rows[-2:]:
            if row["scan_axis"] == selected["scan_axis"]:
                row["selected"] = True
    return pd.DataFrame(selection_rows), pd.DataFrame(screening_rows)


def make_selected_results(
    results: pd.DataFrame,
    selected_directions: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only the selected direction for the two scalar channels."""
    direction_map = dict(
        zip(selected_directions["structure"], selected_directions["scan_axis"])
    )
    out = results.loc[
        results.apply(
            lambda row: direction_map.get(row["structure"]) == row["scan_axis"], axis=1
        )
    ].copy()
    out["selected_direction"] = out["structure"].map(direction_map)
    out = out.sort_values(
        ["structure", "target_kind", "channel_group", "channel_name"]
    ).reset_index(drop=True)
    return out


def make_csr_branch(
    frame: pd.DataFrame,
    spectra: np.ndarray,
    wavelengths: np.ndarray,
    cd_values: dict[str, np.ndarray],
    selected_directions: pd.DataFrame,
    structure: str = "CSR",
    fixed_index: int = CSR_BRANCH_FIXED_INDEX,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """Build one fixed-parameter structure branch using its selected scan direction."""
    selected = selected_directions.loc[
        selected_directions["structure"] == structure
    ]
    if len(selected) != 1:
        raise RuntimeError(f"{structure} must have exactly one selected direction")
    scan_axis = str(selected.iloc[0]["scan_axis"])
    fixed_axis = "p2" if scan_axis == "p1" else "p1"
    fixed_col = f"{fixed_axis}_index"
    mask = (frame["topology_name"] == structure) & (frame[fixed_col] == fixed_index)
    branch = frame.loc[mask].sort_values(f"{scan_axis}_index").copy()
    if len(branch) < 4:
        raise RuntimeError(
            f"{structure} fixed {fixed_axis} index {fixed_index} has only {len(branch)} rows"
        )
    array_index = branch["array_index"].to_numpy(dtype=int)
    branch["C_D"] = cd_values["C_D"][array_index]
    branch["C_Gamma"] = cd_values["C_Gamma"][array_index]
    branch_fit_rows: list[dict] = []
    for target_kind in TARGET_KINDS:
        target_name = TARGET_LABELS[target_kind][1]
        channels = [
            ("C_D_C_Gamma", "C_D"),
            ("C_D_C_Gamma", "C_Gamma"),
        ]
        for channel_group, column in channels:
            fit = fit_one(
                branch[column].to_numpy(dtype=float),
                branch[target_name].to_numpy(dtype=float),
            )
            branch_fit_rows.append(
                {
                    "structure": structure,
                    "target_kind": target_kind,
                    "target_name": target_name,
                    "channel_group": channel_group,
                    "channel_name": column,
                    "scan_axis": scan_axis,
                    "fixed_axis": fixed_axis,
                    "fixed_index": fixed_index,
                    "fixed_value": float(branch[f"{fixed_axis}_value"].iloc[0]),
                    "scan_value_min": float(branch[f"{scan_axis}_value"].min()),
                    "scan_value_max": float(branch[f"{scan_axis}_value"].max()),
                    **fit,
                }
            )
    branch_info = {
        "structure": structure,
        "scan_axis": scan_axis,
        "fixed_axis": fixed_axis,
        "fixed_index": fixed_index,
        "fixed_value": float(branch[f"{fixed_axis}_value"].iloc[0]),
        "n_rows": int(len(branch)),
        "figure_stem": f"{structure}_branch_selected_direction_OLS",
    }
    return (
        branch,
        spectra[array_index],
        wavelengths[array_index],
        pd.DataFrame(branch_fit_rows),
        branch_info,
    )


def make_branch_figure(
    branch: pd.DataFrame,
    branch_spectra: np.ndarray,
    branch_wavelengths: np.ndarray,
    branch_fit: pd.DataFrame,
    branch_info: dict,
) -> list[Path]:
    """Create a spectrum heatmap plus C_D/C_Gamma OLS panels."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    wavelength = np.asarray(branch_wavelengths[0], dtype=float)
    if np.max(np.abs(branch_wavelengths - wavelength[None, :])) > 1e-9:
        raise RuntimeError("CSR branch wavelength grids are not identical")
    scan_axis = branch_info["scan_axis"]
    scan_values = branch[f"{scan_axis}_value"].to_numpy(dtype=float)
    spectra = np.asarray(branch_spectra, dtype=float)
    fig = plt.figure(figsize=(14.0, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.28
    )
    ax_spec = fig.add_subplot(grid[:, 0])
    extent = [
        float(wavelength.min()),
        float(wavelength.max()),
        float(scan_values.min()),
        float(scan_values.max()),
    ]
    image = ax_spec.imshow(
        spectra,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
        cmap="viridis",
    )
    centers = branch["peak_center_nm"].to_numpy(dtype=float)
    ax_spec.plot(centers, scan_values, color="white", linewidth=1.8, marker="o", markersize=3.2)
    ax_spec.set_title(
        f"{branch_info['structure']} spectrum branch: {scan_axis} scan at "
        f"{branch_info['fixed_axis']} index {branch_info['fixed_index']}"
    )
    ax_spec.set_xlabel("Wavelength (nm)")
    ax_spec.set_ylabel(f"{scan_axis} value")
    ax_spec.grid(False)
    cbar = fig.colorbar(image, ax=ax_spec, pad=0.018, fraction=0.045)
    cbar.set_label("T")

    palette = {
        "C_D": "#0072B2",
        "C_Gamma": "#D55E00",
    }
    for row_index, target_kind in enumerate(TARGET_KINDS):
        ax = fig.add_subplot(grid[row_index, 1])
        target_name = TARGET_LABELS[target_kind][1]
        target_rows = branch_fit.loc[branch_fit["target_kind"] == target_kind]
        for fit_row in target_rows.itertuples(index=False):
            channel_name = str(fit_row.channel_name)
            column = channel_name
            label = channel_name
            color = palette[channel_name]
            x_raw = branch[column].to_numpy(dtype=float)
            y = branch[target_name].to_numpy(dtype=float)
            x_min, x_max = float(np.min(x_raw)), float(np.max(x_raw))
            x_norm = (x_raw - x_min) / (x_max - x_min)
            order = np.argsort(x_norm)
            x_line = np.linspace(0.0, 1.0, 120)
            x_line_raw = x_min + x_line * (x_max - x_min)
            y_line = fit_row.slope * x_line_raw + fit_row.intercept
            ax.scatter(
                x_norm,
                y,
                s=25,
                alpha=0.85,
                color=color,
                label=(
                    f"{label}  R2={fit_row.r2:.3f}, MAE={fit_row.mae:.3g}"
                ),
            )
            ax.plot(x_line, y_line, color=color, linewidth=1.3)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xlabel("Channel value (normalized within branch)")
        ax.set_ylabel("Peak position (nm)" if target_kind == "peak_position" else "lnQ = ln(Q)")
        ax.set_title(
            "Peak-position OLS" if target_kind == "peak_position" else "lnQ OLS"
        )
        ax.grid(True, color="#D9D9D9", linewidth=0.55, alpha=0.8)
        ax.legend(loc="best", fontsize=7.2, frameon=False)

    fig.suptitle(
        f"{branch_info['structure']} OLS on current strict K-space data",
        fontsize=13,
    )
    figure_stem = str(
        branch_info.get("figure_stem", f"{branch_info['structure']}_branch_selected_direction_OLS")
    )
    output_paths = [
        FIGURES / f"{figure_stem}.png",
        FIGURES / f"{figure_stem}.svg",
        FIGURES / f"{figure_stem}.pdf",
    ]
    fig.savefig(output_paths[0], dpi=320, facecolor="white")
    fig.savefig(output_paths[1], facecolor="white")
    fig.savefig(output_paths[2], facecolor="white")
    plt.close(fig)
    return output_paths


def branch_spectra_long_table(
    branch: pd.DataFrame,
    branch_spectra: np.ndarray,
    branch_wavelengths: np.ndarray,
    branch_info: dict,
) -> pd.DataFrame:
    rows: list[dict] = []
    structure = str(branch_info["structure"])
    scan_axis = str(branch_info["scan_axis"])
    for row_index, row in branch.reset_index(drop=True).iterrows():
        for point_index, (wavelength, transmission) in enumerate(
            zip(branch_wavelengths[row_index], branch_spectra[row_index])
        ):
            rows.append(
                {
                    "structure": structure,
                    "record_id": row["record_id"],
                    "sample_id": row["sample_id"],
                    "scan_axis": scan_axis,
                    "scan_index": int(row[f"{scan_axis}_index"]),
                    "scan_value": float(row[f"{scan_axis}_value"]),
                    "fixed_axis": branch_info["fixed_axis"],
                    "fixed_index": branch_info["fixed_index"],
                    "fixed_value": branch_info["fixed_value"],
                    "wavelength_nm": float(wavelength),
                    "T": float(transmission),
                    "peak_center_nm": float(row["peak_center_nm"]),
                    "point_index": int(point_index),
                }
            )
    return pd.DataFrame(rows)


def make_branch_overview(
    branch_payloads: list[
        tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, dict]
    ],
) -> list[Path]:
    """Create a contact sheet showing the selected-direction branch of every structure."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    finite_spectra = [
        spectra[np.isfinite(spectra)] for _, spectra, _, _, _ in branch_payloads
    ]
    vmin = float(min(np.min(values) for values in finite_spectra))
    vmax = float(max(np.max(values) for values in finite_spectra))
    fig, axes = plt.subplots(
        4, 2, figsize=(11.0, 15.5), squeeze=False, constrained_layout=True
    )
    flat_axes = axes.ravel()
    image = None
    for ax, (branch, branch_spectra, branch_wavelengths, _, info) in zip(
        flat_axes, branch_payloads
    ):
        wavelength = np.asarray(branch_wavelengths[0], dtype=float)
        scan_axis = str(info["scan_axis"])
        scan_values = branch[f"{scan_axis}_value"].to_numpy(dtype=float)
        image = ax.imshow(
            branch_spectra,
            origin="lower",
            aspect="auto",
            extent=[
                float(wavelength.min()),
                float(wavelength.max()),
                float(scan_values.min()),
                float(scan_values.max()),
            ],
            interpolation="nearest",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.plot(
            branch["peak_center_nm"].to_numpy(dtype=float),
            scan_values,
            color="white",
            linewidth=1.1,
            marker="o",
            markersize=2.0,
        )
        ax.set_title(
            f"{info['structure']}: {scan_axis} scan; "
            f"fixed {info['fixed_axis']} index {info['fixed_index']}"
        )
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(f"{scan_axis} value")
        ax.grid(False)
    for ax in flat_axes[len(branch_payloads) :]:
        ax.axis("off")
    if image is not None:
        cbar = fig.colorbar(image, ax=flat_axes.tolist(), pad=0.012, fraction=0.018)
        cbar.set_label("T")
    output_paths = [
        FIGURES / "all_structures_branch_overview.png",
        FIGURES / "all_structures_branch_overview.svg",
        FIGURES / "all_structures_branch_overview.pdf",
    ]
    fig.savefig(output_paths[0], dpi=320, facecolor="white")
    fig.savefig(output_paths[1], facecolor="white")
    fig.savefig(output_paths[2], facecolor="white")
    plt.close(fig)
    return output_paths


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_manifest() -> Path:
    """Write a hash manifest after all analysis artifacts are present."""
    manifest_path = OUT_ROOT / "manifest.csv"
    rows: list[dict] = []
    for path in sorted(OUT_ROOT.rglob("*")):
        if (
            not path.is_file()
            or path == manifest_path
            or "__pycache__" in path.parts
            or path.suffix.lower() in {".pyc", ".pyo"}
        ):
            continue
        relative = path.relative_to(OUT_ROOT).as_posix()
        if relative.startswith("code/"):
            role = "analysis_script"
        elif relative.startswith("tables/"):
            role = "table"
        elif relative.startswith("figures/"):
            role = "figure"
        elif relative.startswith("audit/"):
            role = "audit"
        elif relative.lower().endswith("readme_cn.md"):
            role = "documentation"
        else:
            role = "other"
        rows.append(
            {
                "relative_path": relative,
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
                "role": role,
            }
        )
    pd.DataFrame(rows).to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return manifest_path


def write_readme(
    selected_directions: pd.DataFrame,
    branch_info: dict,
    output_paths: list[Path],
    branch_infos: list[dict] | None = None,
    overview_paths: list[Path] | None = None,
) -> Path:
    branch_infos = branch_infos or [branch_info]
    overview_paths = overview_paths or []
    branch_lines = [
        (
            f"- {info['structure']}：扫描 {info['scan_axis']}，固定 "
            f"{info['fixed_axis']} index={info['fixed_index']}（值={info['fixed_value']:.6g}），"
            f"{info['n_rows']} 点。"
        )
        for info in branch_infos
    ]
    lines = [
        "# 当前严格划分 K 通道 OLS 结果",
        "",
        "本目录只记录当前数据的 C_D/C_Gamma 正式 OLS 分析结果。",
        "每个结构先独立比较 p1 扫描和 p2 扫描，再用同一条预先写明的规则选出一个方向；",
        "按用户纠正，SR 固定采用 p1 扫描方向；所有拟合只使用 C_D 和 C_Gamma，不拟合 ExtraTrees 通道。",
        "",
        "## 数据和定义",
        "",
        f"- 严格 K 空间数据：{STRICT_KSPACE}",
        f"- C_D/C_Gamma：{CD_CGAMMA_NPZ}",
        "- 样本数：2015；结构：AC、AD、CSR、DAN、PX、SR、TY。",
        "- 已排除：DAN231；CSR187、CSR204、CSR221、CSR238、CSR255、CSR272、CSR289。",
        "- 当前正式包中 peak_resolved 全部为 1，未再纳入未解析峰。",
        "- lnQ 定义为 ln(interpolated_q)，等价于 ln(10)×log10(Q)。",
        "- C_D/C_Gamma 直接来自供给的 529×529 K 空间定义；四点 C_D 和 48 点 C_Gamma 均明确排除中心点。",
        "- ExtraTrees 仅保留为上游候选发现背景，不进入本目录的 OLS、表格或图。",
        "",
        "## 方向选择规则",
        "",
        "对每个结构的 p1 和 p2，各汇总 C_D/C_Gamma 对峰位和 lnQ 的四个拟合。",
        "按四行的切片 R² 中位数、切片 R² 均值、切片 R² 最小值降序排序，",
        "最后以归一化加权 MAE 升序作平手判定；SR 按用户纠正强制选 p1。",
        "",
        "## 输出",
        "",
        "- tables/direction_screening_p1_vs_p2.csv：每个结构 p1/p2 的完整比较。",
        "- tables/OLS_selected_direction.csv：按选定方向保留的全部 C_D/C_Gamma OLS。",
        "- tables/{结构}_branch_source_data.csv：七个结构各自固定一条分支的原始数据。",
        "- tables/{结构}_branch_fit_summary.csv：各分支上的 C_D/C_Gamma OLS 指标。",
        "- figures/{结构}_branch_selected_direction_OLS.png/.svg/.pdf：各结构光谱分支和 OLS 图。",
        "- figures/all_structures_branch_overview.png/.svg/.pdf：七结构分支总览。",
        "",
        "## 七结构图示分支",
        "",
        *branch_lines,
        "",
        "各分支拟合表仅包含 C_D 与 C_Gamma 两个低阶描述符。",
        "",
        "所有表格均为 UTF-8-SIG 编码；manifest.csv 提供本目录文件的 SHA-256。",
    ]
    path = OUT_ROOT / "README_CN.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    for directory in (TABLES, FIGURES, AUDIT):
        directory.mkdir(parents=True, exist_ok=True)

    frame, raw, spectra, wavelengths = load_strict_data()
    frame = join_cd_cgamma(frame)
    if int(frame["peak_resolved"].sum()) != len(frame):
        raise RuntimeError("The formal strict package contains unresolved peak rows")
    if not np.isfinite(frame["lnQ"]).all():
        raise RuntimeError("lnQ contains non-finite values")
    structure_counts = frame["topology_name"].value_counts().reindex(STRUCTURES)
    if structure_counts.isna().any():
        raise RuntimeError("Strict package is missing at least one required structure")

    cd_values = {
        "C_D": frame["C_D"].to_numpy(dtype=float),
        "C_Gamma": frame["C_Gamma"].to_numpy(dtype=float),
    }

    results, slice_results = build_ols_results(frame, cd_values)
    selected_directions, direction_screening = select_one_direction_per_structure(
        results
    )
    selected_results = make_selected_results(results, selected_directions)

    results.to_csv(TABLES / "OLS_all_directions.csv", index=False, encoding="utf-8-sig")
    slice_results.to_csv(
        TABLES / "OLS_all_direction_slices.csv", index=False, encoding="utf-8-sig"
    )
    selected_results.to_csv(
        TABLES / "OLS_selected_direction.csv", index=False, encoding="utf-8-sig"
    )
    selected_directions.to_csv(
        TABLES / "direction_selection.csv", index=False, encoding="utf-8-sig"
    )
    direction_screening.to_csv(
        TABLES / "direction_screening_p1_vs_p2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    branch_payloads: list[
        tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, dict]
    ] = []
    branch_figure_paths: dict[str, list[Path]] = {}
    for structure in STRUCTURES:
        payload = make_csr_branch(
            frame,
            spectra,
            wavelengths,
            cd_values,
            selected_directions,
            structure=structure,
            fixed_index=CSR_BRANCH_FIXED_INDEX,
        )
        branch_payloads.append(payload)
        branch, branch_spectra, branch_wavelengths, branch_fit, branch_info = payload
        branch.to_csv(
            TABLES / f"{structure}_branch_source_data.csv",
            index=False,
            encoding="utf-8-sig",
        )
        branch_fit.to_csv(
            TABLES / f"{structure}_branch_fit_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        branch_spectra_long_table(
            branch, branch_spectra, branch_wavelengths, branch_info
        ).to_csv(
            TABLES / f"{structure}_branch_spectra_long.csv",
            index=False,
            encoding="utf-8-sig",
        )
        branch_figure_paths[structure] = make_branch_figure(
            branch, branch_spectra, branch_wavelengths, branch_fit, branch_info
        )
    branch = branch_payloads[STRUCTURES.index("CSR")][0]
    branch_spectra = branch_payloads[STRUCTURES.index("CSR")][1]
    branch_wavelengths = branch_payloads[STRUCTURES.index("CSR")][2]
    branch_fit = branch_payloads[STRUCTURES.index("CSR")][3]
    branch_info = branch_payloads[STRUCTURES.index("CSR")][4]
    overview_paths = make_branch_overview(branch_payloads)
    figure_paths = branch_figure_paths["CSR"]
    branch_infos = [payload[4] for payload in branch_payloads]
    pd.DataFrame(branch_infos).to_csv(
        TABLES / "all_structures_branch_info.csv",
        index=False,
        encoding="utf-8-sig",
    )
    all_figure_paths = [
        path
        for structure in STRUCTURES
        for path in branch_figure_paths[structure]
    ] + overview_paths

    lnq_from_q = np.log(frame["interpolated_q"].to_numpy(dtype=float))
    relation_error = float(np.max(np.abs(lnq_from_q - frame["lnQ"].to_numpy(dtype=float))))
    source_paths = [
        *(STRICT_KSPACE / f"{split}.npz" for split in SPLITS),
        CD_CGAMMA_NPZ,
    ]
    source_hashes = {
        str(path): sha256_file(path) for path in source_paths if path.exists()
    }
    audit = {
        "analysis_date": "2026-09-15",
        "analysis_script": str(Path(__file__).resolve()),
        "strict_kspace_root": str(STRICT_KSPACE),
        "cd_cgamma_npz": str(CD_CGAMMA_NPZ),
        "cd_cgamma_grid_size": 529,
        "cd_cgamma_source_channel_root": str(CD_CGAMMA_NPZ.parent.parent / "00_New_Original_Data" / "channels_CD_CGamma"),
        "cd_cgamma_replacement_audit": str(OUT_ROOT / "audit" / "C_D_CGamma_replacement_audit.json"),
        "fitted_channel_groups": ["C_D_C_Gamma"],
        "extratrees_fitted": False,
        "output_root": str(OUT_ROOT),
        "n_samples": int(len(frame)),
        "structure_counts": {
            structure: int(structure_counts.loc[structure]) for structure in STRUCTURES
        },
        "source_split_counts": {
            str(k): int(v) for k, v in frame["source_split"].value_counts().items()
        },
        "explicit_exclusions": [
            "DAN231",
            "CSR187",
            "CSR204",
            "CSR221",
            "CSR238",
            "CSR255",
            "CSR272",
            "CSR289",
        ],
        "n_unresolved_in_formal_package": int((frame["peak_resolved"] == 0).sum()),
        "lnQ_definition": "ln(interpolated_q) = ln(10) * log10(Q)",
        "max_lnQ_relation_error": relation_error,
        "cd_cgamma_center_excluded": True,
        "cd_cgamma_fft_convention": "fftshift(fft2(eps2d - mean(eps2d)))",
        "direction_selection_rule": str(selected_directions["selection_rule"].iloc[0]),
        "selected_directions": selected_directions.to_dict(orient="records"),
        "n_ols_all_direction_rows": int(len(results)),
        "n_ols_all_direction_slice_rows": int(len(slice_results)),
        "n_ols_selected_direction_rows": int(len(selected_results)),
        "csr_branch": branch_info,
        "all_structure_branches": branch_infos,
        "figure_outputs": [str(path) for path in all_figure_paths],
        "source_hashes": source_hashes,
    }
    (AUDIT / "analysis_audit.json").write_text(
        json.dumps(json_safe(audit), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_readme(
        selected_directions,
        branch_info,
        figure_paths,
        branch_infos=branch_infos,
        overview_paths=overview_paths,
    )
    manifest_path = write_manifest()

    print("Completed current strict K-space OLS analysis.")
    print(f"Output root: {OUT_ROOT}")
    print("Selected direction per structure:")
    print(
        selected_directions[
            [
                "structure",
                "scan_axis",
                "baseline_median_slice_r2",
                "baseline_mean_slice_r2",
                "baseline_min_slice_r2",
            ]
        ].to_string(index=False)
    )
    print("Fitted channels: C_D and C_Gamma only (ExtraTrees excluded).")
    print(f"CSR branch: {branch_info}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
