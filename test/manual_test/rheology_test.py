import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pytest

from fiber_aggregation.util.constant import DEFAULT_DATA_DIR, RANDOM_SEED
from fiber_aggregation.util.sample_importer import load_sample_from_excel
from fiber_aggregation.rheology.export_rheology import export_models
from fiber_aggregation.rheology.data_fitting import fit_sample
from fiber_aggregation.rheology.stress_shear_rate_solver import (
    calculate_stress_response,
    interpolate_viscosity,
    predict_viscosity,
)


def fmt_wt_pct(phi_v: float, sample) -> str:
    rho_cnt = sample.density_cnt
    rho_mat = sample.density_matrix
    wt_pct = (phi_v * rho_cnt) / (phi_v * rho_cnt + (1.0 - phi_v) * rho_mat) * 100.0
    return f"{wt_pct:.1f}"


def get_sample_output_dir(sample):
    out_dir = DEFAULT_DATA_DIR.parent / "generated_model" / sample.title
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def plot_benchmarks(samples, results):
    n_samples = len(samples)
    if n_samples == 0:
        raise ValueError("No samples available for plotting.")
    fig, axes = plt.subplots(
        1,
        n_samples,
        figsize=(6 * n_samples, 5.2),
        squeeze=False,
    )
    for ax, sample in zip(axes.flat, samples):
        name = sample.title
        if name not in results:
            print(f"Skipping {name}: no fitting results.")
            continue
        result = results[name]
        gamma_dense = np.geomspace(
            sample.shear_rate_min,
            sample.shear_rate_max,
            250,
        )
        # Neat polymer
        if sample.neat_data is not None:
            gamma_neat, eta_neat = sample.neat_data
            ax.loglog(
                gamma_neat,
                eta_neat,
                "ks",
                markersize=5,
                label="Neat polymer",
            )
            if sample.matrix_rheology is not None:
                eta_matrix = sample.matrix_rheology.viscosity_model(gamma_dense)
                ax.loglog(
                    gamma_dense,
                    eta_matrix,
                    "k--",
                    linewidth=1.5,
                    label=f"{type(sample.viscosity_model).__name__}",
                )
        # Filled polymer
        for concentration, (
            gamma_exp,
            eta_exp,
        ) in sample.data.items():
            eta_fit = predict_viscosity(
                gamma_dense,
                concentration,
                sample,
            )
            line, = ax.loglog(
                gamma_dense,
                eta_fit,
                linewidth=1.8,
                label=rf"$\varphi_w = {fmt_wt_pct(concentration, sample)}$ wt%",
            )
            ax.loglog(
                gamma_exp,
                eta_exp,
                "o",
                color=line.get_color(),
                markersize=5,
            )
        # Axis formatting
        ax.set_xlim(
            sample.shear_rate_min,
            sample.shear_rate_max,
        )
        ax.set_xlabel("Shear rate [1/s]")
        ax.set_ylabel("Viscosity [Pa.s]")
        ax.set_title(
            f"{name}\n"
            f"Log RMSE = {result['rmse']:.4f}"
        )
        ax.grid(
            True,
            which="both",
            alpha=0.35,
        )
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, axes


@pytest.fixture(scope="module")
def calibrated_pbsa():
    """
    Load PBSA once and run baseline fit with Ohl-Gleissle shift.
    """
    base_sample = load_sample_from_excel(DEFAULT_DATA_DIR / "PBSA.xlsx")
    if not base_sample.title:
        base_sample.title = "PBSA"

    normal_sample = copy.deepcopy(base_sample)
    normal_res = fit_sample(normal_sample, random_seed=RANDOM_SEED, ohl_gleissle=True)
    return base_sample, normal_sample, normal_res

# ==========================================
# 1. Normal fit, export and matrix table
# ==========================================
@pytest.mark.manual
def test_normal_fit_and_export(calibrated_pbsa):
    base_sample, normal_sample, normal_res = calibrated_pbsa
    output_dir = get_sample_output_dir(normal_sample)
    fit_results = {normal_sample.title: normal_res}
    pct_lo, pct_hi = normal_res["pct_error_bounds"]

    print("\n" + "=" * 75)
    print("1. NORMAL FIT SUMMARY (PBSA.xlsx)")
    print("=" * 75)
    print(f" Attractive force FA : {normal_res['attractive_force'] * 1e12:.2f} pN")
    print(f" Correction factor   : {normal_res['correction_factor']:.4f}")
    print(f" log10 RMSE          : {normal_res['rmse']:.4f}")
    print(f" Percentage error    : {pct_lo:+.1f}% / {pct_hi:+.1f}%")

    print("\n" + "=" * 75)
    print("TABLE 2: CALIBRATED CROSS PARAMETERS (NEAT PBSA)")
    print("=" * 75)
    for k, v in base_sample.matrix_rheology.get_parameters().items():
        print(f"  {k:<25}: {v:.6g}")

    export_models(
        [normal_sample],
        fit_results,
        output_dir=DEFAULT_DATA_DIR.parent / "generated_model",
    )
    fig_bench, _ = plot_benchmarks([normal_sample], fit_results)
    bench_path = output_dir / "benchmark_fit.pdf"
    fig_bench.savefig(bench_path, bbox_inches="tight")
    print(f"[SAVED] {bench_path}")
    plt.show()

    assert np.isfinite(normal_res["rmse"])
    assert normal_res["attractive_force"] > 0


# ==========================================
# Test 2: Ohl-Gleissle Shift Comparison
# ==========================================
@pytest.mark.manual
def test_ohl_gleissle_shift(calibrated_pbsa):
    _, normal_sample, normal_res = calibrated_pbsa
    output_dir = get_sample_output_dir(normal_sample)

    # Evaluate unshifted model at fixed calibrated parameters (B(tau) = 1)
    unshifted_residuals = []
    for conc, (gamma_exp, eta_exp) in normal_sample.data.items():
        gamma_grid_un, stress_grid_un, _ = calculate_stress_response(
            conc, normal_sample, ohl_gleissle=False
        )
        eta_pred_un = interpolate_viscosity(gamma_exp, gamma_grid_un, stress_grid_un)
        unshifted_residuals.append(np.log10(eta_pred_un) - np.log10(eta_exp))

    un_rmse = float(np.sqrt(np.mean(np.concatenate(unshifted_residuals) ** 2)))
    un_pct_lo = float((10.0 ** (-un_rmse) - 1.0) * 100.0)
    un_pct_hi = float((10.0 ** un_rmse - 1.0) * 100.0)
    pct_lo, pct_hi = normal_res["pct_error_bounds"]

    print("\n" + "=" * 75)
    print("2. IMPACT OF OHL-GLEISSLE SHIFT B(tau)")
    print("=" * 75)
    print(
        f"  With B(tau)       : log10 RMSE = {normal_res['rmse']:.4f} | "
        f"Pct = ({pct_lo:+.1f}%, {pct_hi:+.1f}%)"
    )
    print(
        f"  Without B(tau)=1  : log10 RMSE = {un_rmse:.4f} | "
        f"Pct = ({un_pct_lo:+.1f}%, {un_pct_hi:+.1f}%)"
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    x_min, x_max = 1e-2, 4e3
    gamma_dense = np.geomspace(x_min, x_max, 250)
    matrix_model = normal_sample.matrix_rheology.model

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    markers = ["o", "^", "D", "v"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    fig_og, axes = plt.subplots(
        2, 2, figsize=(7.0, 5.6), dpi=300, sharex=True, sharey=True
    )

    for idx, (ax, conc) in enumerate(zip(axes.flat, sorted(normal_sample.data.keys()))):
        gamma_exp, eta_exp = normal_sample.data[conc]
        wt_label = rf"$\varphi_w = {fmt_wt_pct(conc, normal_sample)}$ wt% MWCNT"
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        gamma_grid_sh, stress_grid_sh, _ = calculate_stress_response(
            conc, normal_sample, ohl_gleissle=True
        )
        eta_shifted = interpolate_viscosity(gamma_dense, gamma_grid_sh, stress_grid_sh)

        gamma_grid_un, stress_grid_un, _ = calculate_stress_response(
            conc, normal_sample, ohl_gleissle=False
        )
        eta_unshifted = interpolate_viscosity(gamma_dense, gamma_grid_un, stress_grid_un)

        ax.loglog(
            gamma_dense,
            matrix_model.viscosity_model(gamma_dense),
            color="0.45",
            linestyle="-.",
            linewidth=1.1,
            zorder=1,
        )
        ax.loglog(
            gamma_exp,
            eta_exp,
            linestyle="none",
            marker=marker,
            color=color,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            alpha=0.9,
            zorder=4,
        )
        ax.loglog(
            gamma_dense,
            eta_shifted,
            linestyle="-",
            color=color,
            linewidth=1.6,
            zorder=3,
        )
        ax.loglog(
            gamma_dense,
            eta_unshifted,
            linestyle="--",
            color="black",
            linewidth=1.4,
            zorder=3,
        )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(5e1, 3e5)
        ax.set_title(f"{panel_tags[idx]} {wt_label}")
        ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.5)

    for ax in axes[1, :]:
        ax.set_xlabel(r"Shear rate $\dot{\gamma}_{\mathrm{total}}$ ($\mathrm{s}^{-1}$)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")

    legend_handles = [
        Line2D([0], [0], color="0.25", marker="o", linestyle="none", markersize=4.5, label="Experiment"),
        Line2D([0], [0], color="0.25", linestyle="-", linewidth=1.6, label=r"With shift $B(\tau)=\eta_r$"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.4, label=r"Without shift ($B(\tau)=1$)"),
        Line2D([0], [0], color="0.45", linestyle="-.", linewidth=1.1, label="Neat PBSA"),
    ]
    axes[0, 0].legend(handles=legend_handles, frameon=False, loc="lower left")

    fig_og.suptitle(
        f"With $B(\\tau)$: $\\log_{{10}}$ RMSE = {normal_res['rmse']:.3f} "
        f"({pct_lo:+.1f}% / {pct_hi:+.1f}%)   |   "
        f"Without $B(\\tau)$: $\\log_{{10}}$ RMSE = {un_rmse:.3f} "
        f"({un_pct_lo:+.1f}% / {un_pct_hi:+.1f}%)",
        fontsize=8.8,
        y=0.99,
    )
    fig_og.tight_layout(rect=[0, 0, 1, 0.95], pad=0.6)
    og_path = output_dir / "section_2_5_1_comparison.pdf"
    fig_og.savefig(og_path, bbox_inches="tight")
    print(f"[SAVED] {og_path}")

    # Bar Plot for log10 RMSE and Percentage Error Bounds
    fig_err, (ax_rmse, ax_pct) = plt.subplots(1, 2, figsize=(7.5, 3.6), dpi=300)
    labels_shift = [r"With $B(\tau)=\eta_r$", r"Without $B(\tau)=1$"]
    x_shift = np.arange(len(labels_shift))
    rmses_shift = [normal_res["rmse"], un_rmse]
    pct_his_shift = [pct_hi, un_pct_hi]
    pct_los_shift = [pct_lo, un_pct_lo]

    bars = ax_rmse.bar(x_shift, rmses_shift, color=["#1f77b4", "#555555"], width=0.45)
    ax_rmse.set_xticks(x_shift)
    ax_rmse.set_xticklabels(labels_shift)
    ax_rmse.set_ylabel(r"$\log_{10}$ RMSE (-)")
    ax_rmse.set_title(r"(a) $\log_{10}$ RMSE Comparison")
    ax_rmse.set_ylim(0, max(rmses_shift) * 1.25)
    ax_rmse.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, rmses_shift):
        ax_rmse.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(rmses_shift) * 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax_pct.bar(x_shift, pct_his_shift, color="#ff7f0e", width=0.45, label="Upper bound (+%)")
    ax_pct.bar(x_shift, pct_los_shift, color="#2ca02c", width=0.45, label="Lower bound (-%)")
    ax_pct.axhline(0, color="black", linewidth=0.8)
    ax_pct.set_xticks(x_shift)
    ax_pct.set_xticklabels(labels_shift)
    ax_pct.set_ylabel("Percentage Error Bounds (%)")
    ax_pct.set_title("(b) Equivalent Percentage Error Bounds")
    ax_pct.set_ylim(min(pct_los_shift) * 1.3, max(pct_his_shift) * 1.25)
    ax_pct.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_pct.legend(frameon=False, fontsize=8)
    for i, (hi, lo) in enumerate(zip(pct_his_shift, pct_los_shift)):
        ax_pct.text(i, hi + max(pct_his_shift) * 0.03, f"{hi:+.1f}%", ha="center", va="bottom", fontsize=8)
        ax_pct.text(i, lo - abs(min(pct_los_shift)) * 0.05, f"{lo:+.1f}%", ha="center", va="top", fontsize=8)

    fig_err.tight_layout()
    err_path = output_dir / "section_2_5_1_error_metrics.pdf"
    fig_err.savefig(err_path, bbox_inches="tight")
    print(f"[SAVED] {err_path}")
    plt.show()

    assert normal_res["rmse"] < un_rmse

# ==========================================
# Test 3: Cross-Validation & Identifiability
# ==========================================
@pytest.mark.manual
def test_cross_validation_identifiability(calibrated_pbsa):
    base_sample, _, normal_res = calibrated_pbsa
    output_dir = get_sample_output_dir(base_sample)

    print("\n" + "=" * 75)
    print("3. CROSS-VALIDATION & IDENTIFIABILITY RESULTS (PBSA.xlsx)")
    print("=" * 75)

    sorted_concs = sorted(base_sample.data.keys())
    wt_labels = {c: f"{fmt_wt_pct(c, base_sample)} wt%" for c in sorted_concs}
    experiments = [("Full Dataset", None)] + [
        (f"Subset {chr(65 + idx)}", c_excl) for idx, c_excl in enumerate(sorted_concs)
    ]

    cv_rows = []
    for subset_name, excluded_conc in experiments:
        if excluded_conc is None:
            res = normal_res
            included_str = ", ".join(wt_labels[c] for c in sorted_concs)
            excluded_str = "None"
            short_label = "Full Dataset"
        else:
            sub_sample = copy.deepcopy(base_sample)
            del sub_sample.data[excluded_conc]
            sub_sample.concentrations = [
                c for c in sub_sample.concentrations if not np.isclose(c, excluded_conc)
            ]
            res = fit_sample(
                sub_sample,
                de_max_iter=50,
                de_pop_size=10,
                random_seed=RANDOM_SEED,
                ohl_gleissle=True,
            )
            included_str = ", ".join(wt_labels[c] for c in sorted(sub_sample.data.keys()))
            excluded_str = wt_labels[excluded_conc]
            short_label = f"{subset_name}\n(-$\\varphi_w={fmt_wt_pct(excluded_conc, base_sample)}$ wt%)"

        fa_pn = res["attractive_force"] * 1e12
        se_log10_fa = res["std_err_theta"][0]
        fa_err_pn = fa_pn * np.log(10.0) * se_log10_fa if np.isfinite(se_log10_fa) else np.nan

        kappa = res["correction_factor"]
        kappa_str = f"{kappa:.1e} (bound)" if res["at_lower_bound"][1] else f"{kappa:.4f}"
        cv_pct_lo, cv_pct_hi = res["pct_error_bounds"]

        cv_rows.append({
            "Short Label": short_label,
            "Calibrating Subset": f"{subset_name} (varphi_w: {included_str})",
            "Excluded varphi_w": excluded_str,
            "Fitted FA (pN)": f"{fa_pn:.1f} ± {fa_err_pn:.1f}",
            "Fitted kappa (-)": kappa_str,
            "log10 RMSE": f"{res['rmse']:.3f}",
            "Pct Error Bounds": f"{cv_pct_lo:+.1f}% / {cv_pct_hi:+.1f}%",
            "rmse_val": res["rmse"],
            "pct_lower": cv_pct_lo,
            "pct_upper": cv_pct_hi,
        })

    df_cv = pd.DataFrame(cv_rows)
    display_cols = [
        "Calibrating Subset",
        "Excluded varphi_w",
        "Fitted FA (pN)",
        "Fitted kappa (-)",
        "log10 RMSE",
        "Pct Error Bounds",
    ]
    print(df_cv[display_cols].to_string(index=False))

    fig_cv, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=300)
    labels_cv = df_cv["Short Label"].tolist()
    x_cv = np.arange(len(labels_cv))
    rmse_vals = df_cv["rmse_val"].to_numpy()
    pct_low = df_cv["pct_lower"].to_numpy()
    pct_high = df_cv["pct_upper"].to_numpy()

    bars1 = ax1.bar(x_cv, rmse_vals, color="#1f77b4", width=0.55)
    ax1.set_xticks(x_cv)
    ax1.set_xticklabels(labels_cv, rotation=20, ha="right")
    ax1.set_ylabel(r"$\log_{10}$ RMSE (-)")
    ax1.set_title(r"(a) $\log_{10}$ RMSE by Subset")
    ax1.set_ylim(0, max(rmse_vals) * 1.25)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars1, rmse_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(rmse_vals) * 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax2.bar(x_cv, pct_high, color="#ff7f0e", width=0.55, label="Upper bound (+%)")
    ax2.bar(x_cv, pct_low, color="#2ca02c", width=0.55, label="Lower bound (-%)")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x_cv)
    ax2.set_xticklabels(labels_cv, rotation=20, ha="right")
    ax2.set_ylabel("Percentage Error Bounds (%)")
    ax2.set_title("(b) Equivalent Percentage Error Bounds")
    ax2.set_ylim(min(pct_low) * 1.3, max(pct_high) * 1.25)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, fontsize=8)

    for idx, (hi, lo) in enumerate(zip(pct_high, pct_low)):
        ax2.text(idx, hi + max(pct_high) * 0.03, f"{hi:+.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.text(idx, lo - abs(min(pct_low)) * 0.05, f"{lo:+.1f}%", ha="center", va="top", fontsize=7.5)

    fig_cv.tight_layout()
    cv_path = output_dir / "cross_validation_errors.pdf"
    fig_cv.savefig(cv_path, bbox_inches="tight")
    print(f"[SAVED] {cv_path}")
    plt.show()

    assert len(cv_rows) == len(sorted_concs) + 1
