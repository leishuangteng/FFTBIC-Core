"""Extract comparable ln(Q) errors for all four strict-split spectral models.

All four variants are evaluated through the same half-depth apparent-Q
estimator applied to their predicted spectra.  A fixed eligibility set is
defined by measured spectra with resolvable half-depth widths.  Each model's
Q-resolution rate is reported on that same set, and conditional ln(Q) errors
are reported only where that model also yields a measurable width.  This
avoids hiding failed peak recovery and avoids comparing expert Q heads with
background-only models that do not have Q heads.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
ROOT = PROJECT / "03_DeepLearning/01_BIC_Window/Four_Model_Strict_Current2015_20260914_seed20260717"
DATA = PROJECT / "01_Data_and_Processed/01_Processed_For_DeepLearning/strict_split/realspace/test.npz"
SEEDS = (20260717, 20260718, 20260719, 20260720, 20260721)
VARIANTS = (
    "real_background_only",
    "k_background_only",
    "real_plus_9x9_k_peak",
    "k_plus_9x9_k_peak",
)
LABELS = {
    "real_background_only": "Real background only",
    "k_background_only": "K background only",
    "real_plus_9x9_k_peak": "Real + 9x9 K peak",
    "k_plus_9x9_k_peak": "K + 9x9 K peak",
}


def apparent_q(spectrum: np.ndarray, wavelength: np.ndarray) -> float:
    """Return half-depth apparent Q without using a true peak label as input."""
    minimum = int(np.argmin(spectrum))
    lo = max(0, minimum - 20)
    hi = min(len(spectrum) - 1, minimum + 20)
    if minimum == lo or minimum == hi:
        return np.nan

    left_edge = spectrum[lo : min(lo + 3, minimum)]
    right_edge = spectrum[max(minimum + 1, hi - 2) : hi + 1]
    if left_edge.size == 0 or right_edge.size == 0:
        return np.nan
    baseline = 0.5 * (np.median(left_edge) + np.median(right_edge))
    if not np.isfinite(baseline) or baseline - spectrum[minimum] < 0.02:
        return np.nan

    half = spectrum[minimum] + 0.5 * (baseline - spectrum[minimum])
    left = right = None
    for j in range(minimum - 1, lo - 1, -1):
        y0, y1 = spectrum[j], spectrum[j + 1]
        if (y0 - half) * (y1 - half) <= 0 and y0 != y1:
            left = wavelength[j] + (half - y0) * (
                wavelength[j + 1] - wavelength[j]
            ) / (y1 - y0)
            break
    for j in range(minimum, hi):
        y0, y1 = spectrum[j], spectrum[j + 1]
        if (y0 - half) * (y1 - half) <= 0 and y0 != y1:
            right = wavelength[j] + (half - y0) * (
                wavelength[j + 1] - wavelength[j]
            ) / (y1 - y0)
            break
    if left is None or right is None or right <= left:
        return np.nan
    return float(wavelength[minimum] / (right - left))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def lnq_metrics(q_pred: np.ndarray, q_true: np.ndarray) -> dict[str, float]:
    ln_pred = np.log(q_pred)
    ln_true = np.log(q_true)
    error = ln_pred - ln_true
    return {
        "lnq_mae": float(np.mean(np.abs(error))),
        "lnq_rmse": float(np.sqrt(np.mean(error**2))),
        "lnq_bias": float(np.mean(error)),
        "lnq_correlation": float(np.corrcoef(ln_pred, ln_true)[0, 1]),
    }


def main() -> None:
    tables = ROOT / "tables"
    audit = ROOT / "audit"
    data = dict(np.load(DATA, allow_pickle=True))
    sample_ids = data["sample_id"].astype(str)
    wavelength = data["bic_wavelength_nm"].astype(float)
    spectrum_true = data["bic_spectrum"].astype(float)
    q_label = data["interpolated_q"].astype(float)
    topology = data["topology_name"].astype(str)
    if len(sample_ids) != 221 or not np.all(np.isfinite(q_label)) or np.any(q_label <= 0):
        raise RuntimeError("Unexpected strict test data or Q labels")

    q_true_spectral = np.asarray(
        [apparent_q(y, wl) for y, wl in zip(spectrum_true, wavelength)], dtype=float
    )
    by_seed: list[dict] = []
    detail: list[dict] = []

    for seed in SEEDS:
        predicted_q: dict[str, np.ndarray] = {}
        for variant in VARIANTS:
            path = audit / f"seed_{seed}_{variant}_test_predictions.npz"
            pred = dict(np.load(path, allow_pickle=True))
            pred_ids = pred["sample_id"].astype(str)
            if not np.array_equal(pred_ids, sample_ids):
                position = {sample: i for i, sample in enumerate(pred_ids)}
                if set(position) != set(sample_ids):
                    raise RuntimeError(f"Sample mismatch in {path}")
                order = np.asarray([position[sample] for sample in sample_ids])
                spectrum = pred["spectrum"][order]
            else:
                spectrum = pred["spectrum"]
            predicted_q[variant] = np.asarray(
                [apparent_q(y, wl) for y, wl in zip(spectrum, wavelength)], dtype=float
            )

        eligible = np.isfinite(q_true_spectral)
        common = eligible.copy()
        for variant in VARIANTS:
            common &= np.isfinite(predicted_q[variant])

        for variant in VARIANTS:
            own_valid = eligible & np.isfinite(predicted_q[variant])
            if int(own_valid.sum()) >= 3:
                label_metrics = lnq_metrics(
                    predicted_q[variant][own_valid], q_label[own_valid]
                )
                spectral_metrics = lnq_metrics(
                    predicted_q[variant][own_valid], q_true_spectral[own_valid]
                )
            else:
                label_metrics = {key: np.nan for key in (
                    "lnq_mae", "lnq_rmse", "lnq_bias", "lnq_correlation"
                )}
                spectral_metrics = dict(label_metrics)
            row = {
                "seed": seed,
                "variant": variant,
                "label": LABELS[variant],
                "n_test": len(sample_ids),
                "n_true_spectrum_q_valid": int(np.isfinite(q_true_spectral).sum()),
                "n_model_own_valid": int(own_valid.sum()),
                "model_q_resolution_rate": float(
                    own_valid.sum() / max(1, eligible.sum())
                ),
                "n_four_model_common_valid": int(common.sum()),
                "four_model_common_valid_fraction": float(common.mean()),
                **{f"vs_q_label_{key}": value for key, value in label_metrics.items()},
                **{
                    f"vs_true_spectrum_{key}": value
                    for key, value in spectral_metrics.items()
                },
                "median_predicted_apparent_q_valid": float(
                    np.median(predicted_q[variant][own_valid])
                ) if own_valid.any() else np.nan,
                "median_q_label_valid": (
                    float(np.median(q_label[own_valid])) if own_valid.any() else np.nan
                ),
                "median_true_spectrum_apparent_q_valid": float(
                    np.median(q_true_spectral[own_valid])
                ) if own_valid.any() else np.nan,
            }
            by_seed.append(row)

        for i, sample_id in enumerate(sample_ids):
            row = {
                "seed": seed,
                "sample_id": sample_id,
                "structure": topology[i],
                "four_model_common_valid": bool(common[i]),
                "q_label": q_label[i],
                "lnq_label": float(np.log(q_label[i])),
                "true_spectrum_apparent_q": q_true_spectral[i],
                "true_spectrum_apparent_lnq": (
                    float(np.log(q_true_spectral[i]))
                    if np.isfinite(q_true_spectral[i])
                    else np.nan
                ),
            }
            for variant in VARIANTS:
                q_value = predicted_q[variant][i]
                row[f"{variant}_apparent_q"] = q_value
                row[f"{variant}_apparent_lnq"] = (
                    float(np.log(q_value)) if np.isfinite(q_value) else np.nan
                )
            detail.append(row)

    summary: list[dict] = []
    metric_names = (
        "n_true_spectrum_q_valid",
        "n_model_own_valid",
        "model_q_resolution_rate",
        "n_four_model_common_valid",
        "four_model_common_valid_fraction",
        "vs_q_label_lnq_mae",
        "vs_q_label_lnq_rmse",
        "vs_q_label_lnq_bias",
        "vs_q_label_lnq_correlation",
        "vs_true_spectrum_lnq_mae",
        "vs_true_spectrum_lnq_rmse",
        "vs_true_spectrum_lnq_bias",
        "vs_true_spectrum_lnq_correlation",
        "median_predicted_apparent_q_valid",
        "median_q_label_valid",
        "median_true_spectrum_apparent_q_valid",
    )
    for variant in VARIANTS:
        group = [row for row in by_seed if row["variant"] == variant]
        out = {
            "variant": variant,
            "label": LABELS[variant],
            "n_seeds": len(group),
            "method": (
                "same 20-index half-depth apparent-Q estimator; fixed true-"
                "spectrum eligibility set; per-model resolution rate and "
                "conditional natural-log error"
            ),
            "split": "train=1556; validation=238; test=221",
        }
        for metric in metric_names:
            values = np.asarray([float(row[metric]) for row in group])
            finite = values[np.isfinite(values)]
            out[f"{metric}_mean"] = float(finite.mean()) if finite.size else np.nan
            out[f"{metric}_std"] = (
                float(finite.std(ddof=1)) if finite.size >= 2 else np.nan
            )
            out[f"{metric}_n_seeds"] = int(finite.size)
        summary.append(out)

    compact = [
        {
            "variant": row["variant"],
            "label": row["label"],
            "n_seeds_total": row["n_seeds"],
            "n_seeds_with_lnq_error": row["vs_q_label_lnq_mae_n_seeds"],
            "q_resolution_rate_mean": row["model_q_resolution_rate_mean"],
            "q_resolution_rate_std": row["model_q_resolution_rate_std"],
            "lnq_mae_vs_q_label_mean": row["vs_q_label_lnq_mae_mean"],
            "lnq_mae_vs_q_label_std": row["vs_q_label_lnq_mae_std"],
            "lnq_rmse_vs_q_label_mean": row["vs_q_label_lnq_rmse_mean"],
            "lnq_rmse_vs_q_label_std": row["vs_q_label_lnq_rmse_std"],
            "lnq_mae_vs_true_spectrum_mean": row[
                "vs_true_spectrum_lnq_mae_mean"
            ],
            "lnq_mae_vs_true_spectrum_std": row[
                "vs_true_spectrum_lnq_mae_std"
            ],
            "eligible_true_spectrum_q_n": int(
                round(row["n_true_spectrum_q_valid_mean"])
            ),
            "test_n": len(sample_ids),
        }
        for row in summary
    ]

    write_csv(tables / "strict_four_model_apparent_lnq_by_seed.csv", by_seed)
    write_csv(tables / "strict_four_model_apparent_lnq_mean_std.csv", summary)
    write_csv(tables / "strict_four_model_lnq_comparison_compact.csv", compact)
    write_csv(tables / "strict_four_model_apparent_lnq_detail.csv", detail)

    metadata = {
        "status": "ok",
        "scope": "strict current-2015 four-model test predictions",
        "split": {"train": 1556, "validation": 238, "test": 221},
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "logarithm": "natural log",
        "q_definition": (
            "apparent Q = wavelength at predicted/true spectral minimum divided "
            "by linearly interpolated half-depth width"
        ),
        "baseline_rule": (
            "mean of the median of the first and last three values in a "
            "+/-20-index neighborhood around each spectrum's own minimum"
        ),
        "minimum_depth": 0.02,
        "comparison_mask": (
            "fixed eligibility: true spectrum has finite apparent Q; each model "
            "reports its resolution rate and conditional errors on its finite subset"
        ),
        "primary_error": (
            "ln(apparent Q from prediction) versus ln(interpolated_q label), "
            "conditional on that model resolving Q"
        ),
        "secondary_error": (
            "ln(apparent Q from prediction) versus ln(apparent Q from true spectrum)"
        ),
        "source_test_data": str(DATA),
        "source_predictions": str(audit / "seed_<seed>_<variant>_test_predictions.npz"),
        "outputs": [
            "tables/strict_four_model_apparent_lnq_by_seed.csv",
            "tables/strict_four_model_apparent_lnq_mean_std.csv",
            "tables/strict_four_model_lnq_comparison_compact.csv",
            "tables/strict_four_model_apparent_lnq_detail.csv",
        ],
    }
    with (tables / "strict_four_model_apparent_lnq_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps({
        "status": "ok",
        "true_spectrum_valid": int(np.isfinite(q_true_spectral).sum()),
        "common_valid_by_seed": {
            str(seed): int(next(
                row["n_four_model_common_valid"]
                for row in by_seed
                if row["seed"] == seed
            ))
            for seed in SEEDS
        },
        "summary": [
            {
                "variant": row["variant"],
                "lnq_mae_vs_label_mean": row["vs_q_label_lnq_mae_mean"],
                "lnq_mae_vs_label_std": row["vs_q_label_lnq_mae_std"],
                "lnq_rmse_vs_label_mean": row["vs_q_label_lnq_rmse_mean"],
                "lnq_rmse_vs_label_std": row["vs_q_label_lnq_rmse_std"],
            }
            for row in summary
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
