from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from fiber_aggregation.conductivity.multiscale import (
    run_multiscale_conductivity,
    run_radial_step_profile,
)
from fiber_aggregation.util.constant import (
    DEFAULT_MODEL_DIR,
    INTERPHASE_RESISTIVITY_FITTED,
    RANDOM_SEED,
    MAX_DISCRETE_AGGLOMERATE_VF
)
from fiber_aggregation.util.sample import (
    ConductivitySample,
    OrientationProfileFn,
    linear_orientation_profile,
    step_orientation_profile,
)

__all__ = [
    "MAX_DISCRETE_AGGLOMERATE_VF",
    "ConductivitySample",
    "OrientationProfileFn",
    "step_orientation_profile",
    "linear_orientation_profile",
    "run_multiscale_conductivity",
    "run_radial_step_profile",
    "run_concentration_sweep",
    "rank_parameter_sensitivity",
    "calibrate_interface_resistivity_to_dep",
]

# Experimental Direct Extrusion Printing (DEP) conductivity from Pascal et al., Polymer (2026), Table S2
NEAT_PBSA_DEP_SIGMA_S_CM: float = 8.2e-14
DEP_EXPERIMENTAL_WT_PCT_S_CM: dict[float, float] = {
    0.0: 8.2e-14,
    0.5: 3.1e-13,
    1.0: 3.6e-13,
    2.0: 1.7e-6,
    4.0: 1.4e-5,
}


def get_sample_output_dir(sample_title: str = "PBSA") -> Path:
    """Returns and creates `generated_model/<sample_title>`."""
    out_dir = Path(DEFAULT_MODEL_DIR) / sample_title
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_sweep_dir(sample_title: str, sweep_type: str, condition: str | None = None) -> Path:
    """Returns and creates `generated_model/<sample_title>/sweeps/<sweep_type>[/<condition>]`."""
    path = get_sample_output_dir(sample_title) / "sweeps" / sweep_type
    if condition:
        path = path / condition
    path.mkdir(parents=True, exist_ok=True)
    return path


def _apply_pub_rcparams(font_size: float = 9.5) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": font_size,
        "axes.labelsize": font_size + 0.5,
        "axes.titlesize": font_size + 1.0,
        "legend.fontsize": font_size - 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 1.0,
    })


def _wt_pct_to_vol_frac(wt_pct: float, rho_cnt: float = 1.80, rho_mat: float = 1.24) -> float:
    """Converts CNT weight percentage to volume fraction."""
    if wt_pct <= 0.0:
        return 0.0
    w_f = wt_pct / 100.0
    return (w_f / rho_cnt) / ((w_f / rho_cnt) + ((1.0 - w_f) / rho_mat))


def _vol_frac_to_wt_pct(phi: np.ndarray, rho_cnt: float = 1.80, rho_mat: float = 1.24) -> np.ndarray:
    """Converts CNT volume fraction to weight percentage."""
    num = phi * rho_cnt
    den = num + (1.0 - phi) * rho_mat
    return 100.0 * (num / den)


def _get_percolating_mask(details_df: pd.DataFrame) -> pd.Series:
    for col in ("Percolating", "percolating", "is_percolating"):
        if col in details_df.columns:
            return details_df[col].astype(bool)
    for col in ("Sigma0_S_m", "sigma_S_m", "sigma", "Sigma_S_m"):
        if col in details_df.columns:
            return details_df[col] > 0
    raise KeyError(
        f"Could not find percolation or sigma column in details_df: {list(details_df.columns)}"
    )


def _get_run_id_series(details_df: pd.DataFrame, num_runs: int) -> pd.Series:
    for col in ("Run", "run", "run_id", "realization", "iteration", "seed"):
        if col in details_df.columns:
            return details_df[col]
    shells_per_run = max(1, len(details_df) // num_runs)
    return pd.Series(details_df.index // shells_per_run, index=details_df.index)


def _estimate_percolation_threshold(wt_pct: np.ndarray, perc_pct: np.ndarray, target: float = 50.0) -> float:
    """Linearly interpolates the CNT wt% where percolation probability crosses 50%."""
    above = np.where(perc_pct >= target)[0]
    if len(above) == 0:
        return float(wt_pct[-1])
    idx = int(above[0])
    if idx == 0 or perc_pct[idx] == target:
        return float(wt_pct[idx])
    w0, w1 = float(wt_pct[idx - 1]), float(wt_pct[idx])
    p0, p1 = float(perc_pct[idx - 1]), float(perc_pct[idx])
    return w0 + (target - p0) * (w1 - w0) / (p1 - p0)

def run_concentration_sweep(
    sample: ConductivitySample,
    output_dir: str | Path | None = None,
    num_radial_shells: int = 8,
    num_runs: int = 5,
    orientation_fn: OrientationProfileFn = step_orientation_profile,
    seed: int = 7,
    percolation_cutoff: float = 0.5,
    file_tag: str | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_path = Path(output_dir) if output_dir is not None else get_sample_output_dir(sample.title or "PBSA")
    out_path.mkdir(parents=True, exist_ok=True)

    phi_list = sorted(
        float(v) for v in (sample.concentrations or sample.profile_paths.keys())
    )
    if not phi_list:
        raise ValueError(f"No concentrations or profile JSONs found for sample '{sample.title}'.")

    all_summaries: list[pd.DataFrame] = []
    all_details: list[pd.DataFrame] = []

    for phi_val in phi_list:
        summary_df, details_df = run_radial_step_profile(
            sample=sample,
            phi=phi_val,
            num_radial_shells=num_radial_shells,
            num_runs=num_runs,
            agglomerate_packing_cap=None,
            orientation_fn=orientation_fn,
            seed=seed,
            verbose=verbose,
        )

        is_perc = _get_percolating_mask(details_df)
        run_ids = _get_run_id_series(details_df, num_runs=num_runs)

        total_rves = int(len(details_df))
        conductive_rves = int(is_perc.sum())
        rve_ratio = conductive_rves / total_rves if total_rves > 0 else 0.0

        total_runs = int(run_ids.nunique())
        conductive_runs = int(is_perc.groupby(run_ids).any().sum())
        run_ratio = conductive_runs / total_runs if total_runs > 0 else 0.0

        summary_df.insert(0, "phi_total", phi_val)
        summary_df["Total_Runs"] = total_runs
        summary_df["Conductive_Runs"] = conductive_runs
        summary_df["Conductive_Run_Ratio"] = run_ratio

        summary_df["Total_RVEs"] = total_rves
        summary_df["Conductive_RVEs"] = conductive_rves
        summary_df["Conductive_RVE_Ratio"] = rve_ratio

        summary_df["Is_Conductive_Run_Level"] = run_ratio >= percolation_cutoff
        summary_df["Is_Conductive_RVE_Level"] = rve_ratio >= percolation_cutoff
        summary_df["Sigma_Effective_S_cm"] = (
            summary_df["Sigma_Bulk_Mean_S_cm"] if run_ratio >= percolation_cutoff else 0.0
        )

        details_df.insert(0, "phi_total", phi_val)
        all_summaries.append(summary_df)
        all_details.append(details_df)

    final_summary = pd.concat(all_summaries, ignore_index=True)
    final_details = pd.concat(all_details, ignore_index=True)

    prefix = sample.title or out_path.name
    profile_part = (
        ""
        if orientation_fn is step_orientation_profile
        else f"_{getattr(orientation_fn, '__name__', str(orientation_fn))}"
    )
    tag_part = f"_{file_tag}" if file_tag else ""
    stem = f"{prefix}{profile_part}{tag_part}_concentration_sweep"

    final_summary.to_csv(out_path / f"{stem}_summary.csv", index=False)
    final_details.to_csv(out_path / f"{stem}_details.csv", index=False)
    return final_summary, final_details


def run_sweep_from_profile_dir(
    model_json: Path,
    profile_dir: Path,
    sweep_title: str,
    num_radial_shells: int = 8,
    num_runs: int = 5,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> Path:
    """Loads profile JSONs from `profile_dir`, runs a sweep in `profile_dir`, and returns its summary CSV."""
    json_list = sorted(profile_dir.glob("*.json"))
    if not model_json.is_file() or not json_list:
        pytest.skip(f"Missing model.json or profile JSONs in {profile_dir}")

    sample = ConductivitySample.from_model_json(
        model_json_path=model_json,
        profile_json_paths=json_list,
        title=sweep_title,
        interface_resistivity_ohm_m2=INTERPHASE_RESISTIVITY_FITTED,
        concentrations=[],
    )
    run_concentration_sweep(
        sample=sample,
        output_dir=profile_dir,
        num_radial_shells=num_radial_shells,
        num_runs=num_runs,
        orientation_fn=step_orientation_profile,
        seed=seed,
        percolation_cutoff=0.5,
        verbose=verbose,
    )
    return profile_dir / f"{sweep_title}_concentration_sweep_summary.csv"

def rank_parameter_sensitivity(
    base_sample: ConductivitySample,
    output_dir: str | Path | None = None,
    target_phi: float | None = None,
    perturbation_frac: float = 0.25,
    num_radial_shells: int = 8,
    num_runs: int = 5,
    seed: int = 7,
    save_prefix: str = "section_4_4_sensitivity",
) -> pd.DataFrame:
    if not 0.0 < perturbation_frac < 1.0:
        raise ValueError("perturbation_frac must be strictly between 0 and 1.")

    out_path = Path(output_dir) if output_dir is not None else get_sample_output_dir(base_sample.title or "PBSA")
    out_path.mkdir(parents=True, exist_ok=True)

    available_phis = sorted(base_sample.profile_paths.keys())
    if not available_phis:
        raise ValueError(f"No profile JSONs registered for sample '{base_sample.title}'.")

    desired_phi = 0.013864 if target_phi is None else float(target_phi)
    active_phi = min(available_phis, key=lambda p: abs(p - desired_phi))

    sum_base, _ = run_radial_step_profile(
        sample=base_sample,
        phi=active_phi,
        num_radial_shells=num_radial_shells,
        num_runs=num_runs,
        seed=seed,
        verbose=True,
    )
    sigma_base = float(sum_base["Sigma_Bulk_Mean_S_cm"].iloc[0])

    param_specs = [
        ("interface_resistivity_ohm_m2", r"Interphase resistivity $\rho_{\mathrm{int}}$", base_sample.interface_resistivity_ohm_m2),
        ("polymer_barrier_offset_eV", r"Polymer electron affinity $W_{\mathrm{poly}}$", base_sample.polymer_barrier_offset_eV),
        ("theta_max_aniso_deg", r"Alignment cone $\theta_{\max,\mathrm{aniso}}$", base_sample.theta_max_aniso_deg),
        ("conduction_channels", r"Conduction channels $M$", float(base_sample.conduction_channels)),
    ]

    low_mult = 1.0 - perturbation_frac
    high_mult = 1.0 + perturbation_frac
    pct_label = int(round(perturbation_frac * 100))

    records = []
    for attr, label, base_val in param_specs:
        if base_val <= 0.0:
            continue

        low_val = base_val * low_mult
        high_val = min(base_val * high_mult, 90.0) if attr == "theta_max_aniso_deg" else base_val * high_mult
        if attr == "conduction_channels":
            low_val = max(1, int(round(low_val)))
            high_val = int(round(high_val))

        s_low_df, _ = run_radial_step_profile(
            sample=base_sample.with_updates(**{attr: low_val}),
            phi=active_phi,
            num_radial_shells=num_radial_shells,
            num_runs=num_runs,
            seed=seed,
            verbose=True,
        )
        s_high_df, _ = run_radial_step_profile(
            sample=base_sample.with_updates(**{attr: high_val}),
            phi=active_phi,
            num_radial_shells=num_radial_shells,
            num_runs=num_runs,
            seed=seed,
            verbose=True,
        )

        sig_low = float(s_low_df["Sigma_Bulk_Mean_S_cm"].iloc[0])
        sig_high = float(s_high_df["Sigma_Bulk_Mean_S_cm"].iloc[0])

        floor = 1e-14
        dec_low = np.log10(max(sig_low, floor) / max(sigma_base, floor))
        dec_high = np.log10(max(sig_high, floor) / max(sigma_base, floor))
        total_span_dec = abs(dec_high - dec_low)

        records.append({
            "Parameter": attr,
            "Label": label,
            "Base_Value": base_val,
            "Low_Value": low_val,
            "High_Value": high_val,
            "Sigma_Low_S_cm": sig_low,
            "Sigma_High_S_cm": sig_high,
            "Delta_Log10_Low": dec_low,
            "Delta_Log10_High": dec_high,
            "Total_Swing_Decades": total_span_dec,
        })

    df_rank = pd.DataFrame(records).sort_values("Total_Swing_Decades", ascending=False).reset_index(drop=True)
    df_rank.insert(0, "Rank", np.arange(1, len(df_rank) + 1))

    prefix = base_sample.title or out_path.name
    out_csv = out_path / f"{prefix}_{save_prefix}_ranked.csv"
    df_rank.to_csv(out_csv, index=False)

    _apply_pub_rcparams(font_size=9.0)
    df_plot = df_rank.iloc[::-1]
    y_pos = np.arange(len(df_plot))

    fig, ax = plt.subplots(figsize=(6.0, 2.7), dpi=300)
    ax.axvline(0.0, color="black", linewidth=1.0, zorder=2)

    ax.barh(
        y_pos,
        df_plot["Delta_Log10_Low"],
        height=0.5,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
        label=rf"$-{pct_label}\%$ parameter perturbation",
        zorder=3,
    )
    ax.barh(
        y_pos,
        df_plot["Delta_Log10_High"],
        height=0.5,
        color="#d62728",
        hatch="//",
        edgecolor="black",
        linewidth=0.6,
        label=rf"$+{pct_label}\%$ parameter perturbation",
        zorder=3,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Label"])
    ax.set_xlabel(r"Logarithmic conductivity shift $\Delta \log_{10}(\sigma_{\mathrm{bulk}} / \sigma_{\mathrm{base}})$")
    ax.set_title(rf"Parameter Sensitivity Ranking ({prefix}, $\phi={active_phi:.4f}$)")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(frameon=False, loc="lower right")

    fig_path = out_path / f"{prefix}_{save_prefix}_tornado.pdf"
    fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.1)
    print(f"[SAVED] {fig_path}")
    plt.show()
    plt.close(fig)

    return df_rank


def calibrate_interface_resistivity_to_dep(
    base_sample: ConductivitySample,
    output_dir: str | Path | None = None,
    initial_interface_resistivity_ohm_m2: float = 1.0e-9 / 5.7e-3,
    decade_offsets: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5),
    num_radial_shells: int = 8,
    num_runs: int = 5,
    val_radial_shells: int = 12,
    val_runs: int = 10,
    orientation_fn: OrientationProfileFn = step_orientation_profile,
    seed: int = RANDOM_SEED,
) -> tuple[ConductivitySample, pd.DataFrame]:
    """
    Searches a local logarithmic neighborhood around initial_interface_resistivity_ohm_m2
    against Pascal et al. (2026) DEP conductivity data.
    """
    out_path = Path(output_dir) if output_dir is not None else get_sample_output_dir(base_sample.title or "PBSA")
    out_path.mkdir(parents=True, exist_ok=True)

    available_phis = sorted(float(p) for p in base_sample.profile_paths.keys())
    if not available_phis:
        raise ValueError(f"No profile JSONs registered for sample '{base_sample.title}'.")

    rho_cnt = base_sample.density_cnt if base_sample.density_cnt > 0.0 else 1.80
    rho_mat = base_sample.density_matrix if base_sample.density_matrix > 0.0 else 1.24

    exp_records = []
    for wt_pct, exp_sigma in DEP_EXPERIMENTAL_WT_PCT_S_CM.items():
        if wt_pct <= 0.0:
            continue
        target_phi = _wt_pct_to_vol_frac(wt_pct, rho_cnt=rho_cnt, rho_mat=rho_mat)
        matched_phi = min(available_phis, key=lambda p: abs(p - target_phi))
        exp_records.append({
            "wt_pct": wt_pct,
            "target_phi": target_phi,
            "matched_phi": matched_phi,
            "exp_sigma_S_cm": exp_sigma,
            "is_percolated_exp": exp_sigma > 1.0e-9,
        })
    exp_df = pd.DataFrame(exp_records)
    percolated_targets = exp_df[exp_df["is_percolated_exp"]].copy()

    def _eval_conditional_log_sigma(details_df: pd.DataFrame) -> float:
        sigma_col = next(
            col for col in ("Sigma0_S_m", "sigma_S_m", "sigma", "Sigma_S_m")
            if col in details_df.columns
        )
        rve_sigmas_S_cm = details_df[sigma_col].to_numpy(dtype=float) * 0.01
        conductive = rve_sigmas_S_cm[rve_sigmas_S_cm > 0.0]
        if len(conductive) == 0:
            return float(np.log10(NEAT_PBSA_DEP_SIGMA_S_CM))
        return float(np.mean(np.log10(conductive + NEAT_PBSA_DEP_SIGMA_S_CM)))

    start_rho = (
        base_sample.interface_resistivity_ohm_m2
        if base_sample.interface_resistivity_ohm_m2 > 0.0
        else initial_interface_resistivity_ohm_m2
    )
    base_log10 = float(np.log10(start_rho))
    best_rho = start_rho
    best_rmse = float("inf")

    for offset in decade_offsets:
        rho_int = float(10.0 ** (base_log10 + offset))
        trial_sample = base_sample.with_updates(interface_resistivity_ohm_m2=rho_int)

        sq_errors = []
        for _, row in percolated_targets.iterrows():
            _, details_df = run_radial_step_profile(
                sample=trial_sample,
                phi=float(row["matched_phi"]),
                num_radial_shells=num_radial_shells,
                num_runs=num_runs,
                orientation_fn=orientation_fn,
                seed=seed,
                verbose=False,
            )
            sim_log = _eval_conditional_log_sigma(details_df)
            exp_log = float(np.log10(row["exp_sigma_S_cm"]))
            sq_errors.append((sim_log - exp_log) ** 2)

        rmse = float(np.sqrt(np.mean(sq_errors)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_rho = rho_int

    calibrated_sample = base_sample.with_updates(
        title="PBSA_interphase",
        interface_resistivity_ohm_m2=best_rho,
    )

    val_rows = []
    for _, row in exp_df.iterrows():
        phi_val = float(row["matched_phi"])
        summary_df, details_df = run_radial_step_profile(
            sample=calibrated_sample,
            phi=phi_val,
            num_radial_shells=val_radial_shells,
            num_runs=val_runs,
            orientation_fn=orientation_fn,
            seed=seed,
            verbose=False,
        )

        is_perc = _get_percolating_mask(details_df)
        run_ids = _get_run_id_series(details_df, num_runs=val_runs)
        run_ratio = float(is_perc.groupby(run_ids).any().mean())

        bulk_cnt = float(summary_df["Sigma_Bulk_Mean_S_cm"].iloc[0]) if run_ratio >= 0.5 else 0.0
        sim_effective = bulk_cnt + NEAT_PBSA_DEP_SIGMA_S_CM

        val_rows.append({
            "CNT_wt_pct": row["wt_pct"],
            "phi_matched": phi_val,
            "Exp_DEP_Sigma_S_cm": row["exp_sigma_S_cm"],
            "Sim_Effective_Sigma_S_cm": sim_effective,
            "Conductive_Run_Ratio": run_ratio,
            "Log10_Error_Decades": abs(np.log10(sim_effective) - np.log10(row["exp_sigma_S_cm"])),
            "interface_resistivity_ohm_m2": best_rho,
            "Fit_RMSE_Decades": best_rmse,
        })
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(out_path / "PBSA_DEP_interface_resistivity_calibration.csv", index=False)
    return calibrated_sample, val_df

# ==============================================================================
# Plotting Functions
# ==============================================================================

def plot_conductivity_validation(
    interphase_summary_csv: str | Path,
    no_interphase_summary_csv: str | Path,
    output_path: str | Path,
    rho_int_label: str = r"1.75 \times 10^{-7}\,\Omega\cdot\mathrm{m}^2",
) -> None:
    df_inter = pd.read_csv(interphase_summary_csv).sort_values("phi_total")
    df_bare = pd.read_csv(no_interphase_summary_csv).sort_values("phi_total")

    wt_inter = _vol_frac_to_wt_pct(df_inter["phi_total"].to_numpy(dtype=float))
    wt_bare = _vol_frac_to_wt_pct(df_bare["phi_total"].to_numpy(dtype=float))

    baseline_floor = 1.0e-14
    sig_inter = np.maximum(df_inter["Sigma_Effective_S_cm"].to_numpy(dtype=float), baseline_floor)
    sig_bare = np.maximum(df_bare["Sigma_Effective_S_cm"].to_numpy(dtype=float), baseline_floor)

    _apply_pub_rcparams(font_size=10.5)
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=300)

    ax.axhline(baseline_floor, color="gray", linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)
    ax.text(
        2.15,
        baseline_floor * 1.45,
        r"Matrix baseline ($\sim 10^{-14}\,\mathrm{S/cm}$)",
        color="#666666",
        fontsize=9.5,
        zorder=2,
    )

    ax.plot(
        wt_inter,
        sig_inter,
        color="#1f77b4",
        linestyle="-",
        linewidth=2.0,
        marker="o",
        markersize=5.5,
        label=rf"Model ($\rho_{{\mathrm{{int}}}} = {rho_int_label}$)",
        zorder=4,
    )

    ax.plot(
        wt_bare,
        sig_bare,
        color="black",
        linestyle="--",
        linewidth=1.8,
        marker="s",
        markersize=5.5,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.4,
        label=r"Model bare ($\rho_{\mathrm{int}} = 0$)",
        zorder=3,
    )

    dep_wt = [k for k in sorted(DEP_EXPERIMENTAL_WT_PCT_S_CM) if k > 0.0]
    dep_sig = [DEP_EXPERIMENTAL_WT_PCT_S_CM[k] for k in dep_wt]
    ax.plot(
        dep_wt,
        dep_sig,
        linestyle="None",
        marker="D",
        markersize=6.5,
        markerfacecolor="none",
        markeredgecolor="#d62728",
        markeredgewidth=1.6,
        label="Exp. 3D-printed (DEP)",
        zorder=5,
    )

    ax.set_yscale("log")
    ax.set_xlim(0.3, 4.3)
    ax.set_ylim(3e-15, 5e-1)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1])

    ax.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ (wt%)")
    ax.set_ylabel(r"Axial conductivity $\sigma_{\mathrm{bulk}}$ (S/cm)")
    ax.set_title("Conductivity Validation vs. Pascal et al. (Table S2)")
    ax.grid(True, which="major", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False, loc="upper left")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight", pad_inches=0.08)
    print(f"[SAVED] {out_file}")
    plt.show()
    plt.close(fig)


def _plot_percolation_pair_row(
    ax_p,
    ax_s,
    csv_low: str | Path,
    csv_high: str | Path,
    lbl_low: str,
    lbl_high: str,
    title_p: str,
    title_s: str,
    legend_lbl_low: str | None = None,
    legend_lbl_high: str | None = None,
) -> tuple[float, float]:
    """Populates a (Percolation Probability, Bulk Conductivity) subplot pair."""
    df_l = pd.read_csv(csv_low).sort_values("phi_total")
    df_h = pd.read_csv(csv_high).sort_values("phi_total")

    wt_l = _vol_frac_to_wt_pct(df_l["phi_total"].to_numpy(dtype=float))
    wt_h = _vol_frac_to_wt_pct(df_h["phi_total"].to_numpy(dtype=float))

    perc_l = df_l["Conductive_Run_Ratio"].to_numpy(dtype=float) * 100.0
    perc_h = df_h["Conductive_Run_Ratio"].to_numpy(dtype=float) * 100.0

    phi_c_l = _estimate_percolation_threshold(wt_l, perc_l, target=50.0)
    phi_c_h = _estimate_percolation_threshold(wt_h, perc_h, target=50.0)

    baseline_floor = NEAT_PBSA_DEP_SIGMA_S_CM
    sig_l = np.maximum(df_l["Sigma_Bulk_Mean_S_cm"].to_numpy(dtype=float), baseline_floor)
    sig_h = np.maximum(df_h["Sigma_Bulk_Mean_S_cm"].to_numpy(dtype=float), baseline_floor)

    ax_p.axhline(50.0, color="gray", linestyle=":", linewidth=1.0, zorder=1)
    ax_p.plot(
        wt_l, perc_l, color="#d62728", linestyle="--", linewidth=1.9,
        marker="^", markersize=5.5, markerfacecolor="white", markeredgecolor="#d62728", markeredgewidth=1.4,
        label=rf"{lbl_low} ($\varphi_c \approx {phi_c_l:.2f}\,\mathrm{{wt\%}}$)", zorder=4,
    )
    ax_p.plot(
        wt_h, perc_h, color="#1f77b4", linestyle="-", linewidth=1.9,
        marker="o", markersize=5.0,
        label=rf"{lbl_high} ($\varphi_c \approx {phi_c_h:.2f}\,\mathrm{{wt\%}}$)", zorder=3,
    )
    ax_p.set_xlim(0.35, 4.15)
    ax_p.set_ylim(-5.0, 108.0)
    ax_p.set_ylabel(r"Percolation prob. $P_{\mathrm{perc}}$ (%)")
    ax_p.set_title(title_p)
    ax_p.grid(True, linestyle=":", linewidth=0.55, alpha=0.6)
    ax_p.legend(frameon=False, loc="lower right")

    ax_s.axhline(baseline_floor, color="gray", linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)
    ax_s.plot(
        wt_l, sig_l, color="#d62728", linestyle="--", linewidth=1.9,
        marker="^", markersize=5.5, markerfacecolor="white", markeredgecolor="#d62728", markeredgewidth=1.4,
        label=legend_lbl_low or lbl_low, zorder=4,
    )
    ax_s.plot(
        wt_h, sig_h, color="#1f77b4", linestyle="-", linewidth=1.9,
        marker="o", markersize=5.0,
        label=legend_lbl_high or lbl_high, zorder=3,
    )
    ax_s.set_yscale("log")
    ax_s.set_xlim(0.35, 4.15)
    ax_s.set_ylim(2e-14, 1e-3)
    ax_s.set_ylabel(r"Conductivity $\sigma_{\mathrm{bulk}}$ (S/cm)")
    ax_s.set_title(title_s)
    ax_s.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.6)
    ax_s.legend(frameon=False, loc="upper left")

    return phi_c_l, phi_c_h


def plot_percolation_flow_rate_comparison(
    q_low_summary_csv: str | Path,
    q_high_summary_csv: str | Path,
    output_path: str | Path,
    q_low_label: str = r"$Q = 1.8\ \mathrm{mm^3/s}$",
    q_high_label: str = r"$Q = 7.2\ \mathrm{mm^3/s}$",
    show: bool = True,
) -> tuple[float, float]:
    _apply_pub_rcparams(font_size=10.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    phi_c_low, phi_c_high = _plot_percolation_pair_row(
        ax_p=ax_a,
        ax_s=ax_b,
        csv_low=q_low_summary_csv,
        csv_high=q_high_summary_csv,
        lbl_low=q_low_label,
        lbl_high=q_high_label,
        title_p="(a) Extrusion Percolation Threshold",
        title_s="(b) Flow-Rate-Induced Conductivity Shift",
        legend_lbl_low=rf"{q_low_label} (wider core)",
        legend_lbl_high=rf"{q_high_label} (baseline)",
    )

    for ax in (ax_a, ax_b):
        ax.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ (wt%)")

    fig.tight_layout(pad=0.8)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight", pad_inches=0.08)
    print(f"[SAVED] {out_file}")
    if show:
        plt.show()
    plt.close(fig)
    return phi_c_low, phi_c_high


def plot_percolation_dp_and_q_comparison(
    dp_low_csv: str | Path,
    dp_high_csv: str | Path,
    q_low_csv: str | Path,
    q_high_csv: str | Path,
    output_path: str | Path,
    show: bool = True,
) -> dict[str, float]:
    _apply_pub_rcparams(font_size=9.5)
    fig, axes = plt.subplots(
        2, 2, figsize=(10.2, 7.8), dpi=300, sharex=True,
        gridspec_kw={"hspace": 0.32, "wspace": 0.25},
    )

    phi_c_dp_l, phi_c_dp_h = _plot_percolation_pair_row(
        ax_p=axes[0, 0],
        ax_s=axes[0, 1],
        csv_low=dp_low_csv,
        csv_high=dp_high_csv,
        lbl_low=r"$\Delta p = 200\,\mathrm{kPa}$",
        lbl_high=r"$\Delta p = 600\,\mathrm{kPa}$",
        title_p="(a) Constant Pressure: Percolation",
        title_s="(b) Constant Pressure: Conductivity",
    )
    phi_c_q_l, phi_c_q_h = _plot_percolation_pair_row(
        ax_p=axes[1, 0],
        ax_s=axes[1, 1],
        csv_low=q_low_csv,
        csv_high=q_high_csv,
        lbl_low=r"$Q = 1.8\,\mathrm{mm^3/s}$",
        lbl_high=r"$Q = 7.2\,\mathrm{mm^3/s}$",
        title_p="(c) Constant Flow Rate: Percolation",
        title_s="(d) Constant Flow Rate: Conductivity",
    )

    for ax in axes[1, :]:
        ax.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ (wt%)")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight", pad_inches=0.1)
    print(f"[SAVED] {out_file}")
    if show:
        plt.show()
    plt.close(fig)
    return {
        "dP200": phi_c_dp_l,
        "dP600": phi_c_dp_h,
        "Q1.8": phi_c_q_l,
        "Q7.2": phi_c_q_h,
    }

# ==============================================================================
# Fixtures
# ==============================================================================

def _discover_sample_dirs() -> list[Path]:
    gen_dir = Path(DEFAULT_MODEL_DIR)
    if not gen_dir.is_dir():
        return []
    return sorted(d for d in gen_dir.iterdir() if d.is_dir() and (d / "model.json").is_file())


@pytest.fixture(
    params=_discover_sample_dirs() or [get_sample_output_dir("PBSA")],
    ids=lambda p: p.name,
    scope="module",
)
def sample_and_export_dir(request: pytest.FixtureRequest) -> tuple[ConductivitySample, Path]:
    sample_dir: Path = request.param
    model_json = sample_dir / "model.json"
    if not model_json.is_file():
        pytest.skip(f"model.json not found in {sample_dir}")

    sample = ConductivitySample.from_model_json(model_json)
    sample_dir.mkdir(parents=True, exist_ok=True)
    return sample, sample_dir


def _load_pbsa_variant(title: str, interface_resistivity: float) -> tuple[ConductivitySample, Path]:
    sample_dir = get_sample_output_dir("PBSA")
    model_json = sample_dir / "model.json"
    if not model_json.is_file():
        pytest.skip(f"model.json not found in {sample_dir}")

    base_sample = ConductivitySample.from_model_json(model_json)
    variant = base_sample.with_updates(
        title=title,
        interface_resistivity_ohm_m2=interface_resistivity,
    )
    return variant, sample_dir


@pytest.fixture(scope="module")
def pbsa_interphase_sample_and_dir() -> tuple[ConductivitySample, Path]:
    return _load_pbsa_variant("PBSA_interphase", INTERPHASE_RESISTIVITY_FITTED)


@pytest.fixture(scope="module")
def pbsa_interphase_sample_and_dir_no_interphase() -> tuple[ConductivitySample, Path]:
    return _load_pbsa_variant("PBSA_no_interphase", 0.0)


# ==============================================================================
# Tests
# ==============================================================================

def test_concentration_sweep_and_export(
    sample_and_export_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = sample_and_export_dir
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=8,
        num_runs=5,
        orientation_fn=step_orientation_profile,
        seed=7,
        percolation_cutoff=0.5,
        verbose=True,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert np.all(np.isfinite(summary_df["Sigma_Bulk_Mean_S_cm"]))
    assert np.all(summary_df["Sigma_Bulk_Mean_S_cm"] >= 0.0)
    assert np.all(summary_df["Conductive_Run_Ratio"].between(0.0, 1.0))
    assert np.all(summary_df["Conductive_RVE_Ratio"].between(0.0, 1.0))

    prefix = sample.title or export_dir.name
    assert (export_dir / f"{prefix}_concentration_sweep_summary.csv").stat().st_size > 0
    assert (export_dir / f"{prefix}_concentration_sweep_details.csv").stat().st_size > 0


def test_pbsa_interphase_step_sweep(
    pbsa_interphase_sample_and_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=8,
        num_runs=5,
        orientation_fn=step_orientation_profile,
        seed=7,
        percolation_cutoff=0.5,
        verbose=False,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert (export_dir / "PBSA_interphase_concentration_sweep_summary.csv").stat().st_size > 0
    assert (export_dir / "PBSA_interphase_concentration_sweep_details.csv").stat().st_size > 0


def test_pbsa_interphase_linear_sweep(
    pbsa_interphase_sample_and_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=8,
        num_runs=5,
        orientation_fn=linear_orientation_profile,
        seed=7,
        percolation_cutoff=0.5,
        verbose=False,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert (
        export_dir / "PBSA_interphase_linear_orientation_profile_concentration_sweep_summary.csv"
    ).stat().st_size > 0
    assert (
        export_dir / "PBSA_interphase_linear_orientation_profile_concentration_sweep_details.csv"
    ).stat().st_size > 0


def test_parameter_sensitivity_and_export(
    pbsa_interphase_sample_and_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir
    df_rank = rank_parameter_sensitivity(
        base_sample=sample,
        output_dir=export_dir,
        target_phi=0.013864,
        num_radial_shells=8,
        num_runs=5,
        seed=7,
        save_prefix="section_4_4_sensitivity",
        perturbation_frac=0.25,
    )

    assert not df_rank.empty
    assert np.all(np.isfinite(df_rank["Total_Swing_Decades"]))
    assert df_rank["Total_Swing_Decades"].is_monotonic_decreasing

    prefix = sample.title or export_dir.name
    assert (export_dir / f"{prefix}_section_4_4_sensitivity_ranked.csv").stat().st_size > 0
    assert (export_dir / f"{prefix}_section_4_4_sensitivity_tornado.pdf").stat().st_size > 0


def test_pbsa_interphase_step_sweep_12_shells_10_runs(
    pbsa_interphase_sample_and_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=12,
        num_runs=10,
        orientation_fn=step_orientation_profile,
        seed=RANDOM_SEED,
        percolation_cutoff=0.5,
        file_tag="12s_10r",
        verbose=False,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert (export_dir / "PBSA_interphase_12s_10r_concentration_sweep_summary.csv").stat().st_size > 0
    assert (export_dir / "PBSA_interphase_12s_10r_concentration_sweep_details.csv").stat().st_size > 0


def test_pbsa_interphase_step_sweep_20_shells_20_runs(
    pbsa_interphase_sample_and_dir: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=20,
        num_runs=20,
        orientation_fn=step_orientation_profile,
        seed=RANDOM_SEED,
        percolation_cutoff=0.5,
        file_tag="20s_20r",
        verbose=False,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert (export_dir / "PBSA_interphase_20s_20r_concentration_sweep_summary.csv").stat().st_size > 0
    assert (export_dir / "PBSA_interphase_20s_20r_concentration_sweep_details.csv").stat().st_size > 0


def test_pbsa_dep_interphase_calibration() -> None:
    sample_dir = get_sample_output_dir("PBSA")
    model_json = sample_dir / "model.json"
    if not model_json.is_file():
        pytest.skip(f"model.json not found in {sample_dir}")

    base_sample = ConductivitySample.from_model_json(model_json)
    calibrated_sample, val_df = calibrate_interface_resistivity_to_dep(
        base_sample=base_sample,
        output_dir=sample_dir,
        num_radial_shells=8,
        num_runs=5,
        seed=RANDOM_SEED,
    )

    assert calibrated_sample.interface_resistivity_ohm_m2 > 0.0
    assert not val_df.empty


def test_pbsa_interphase_step_sweep_no_interphase(
    pbsa_interphase_sample_and_dir_no_interphase: tuple[ConductivitySample, Path],
) -> None:
    sample, export_dir = pbsa_interphase_sample_and_dir_no_interphase
    summary_df, details_df = run_concentration_sweep(
        sample=sample,
        output_dir=export_dir,
        num_radial_shells=8,
        num_runs=5,
        orientation_fn=step_orientation_profile,
        seed=7,
        percolation_cutoff=0.5,
        verbose=False,
    )

    assert not summary_df.empty
    assert not details_df.empty
    assert (export_dir / "PBSA_no_interphase_concentration_sweep_summary.csv").stat().st_size > 0
    assert (export_dir / "PBSA_no_interphase_concentration_sweep_details.csv").stat().st_size > 0


def test_plot_conductivity_validation() -> None:
    pbsa_dir = get_sample_output_dir("PBSA")
    inter_csv = pbsa_dir / "PBSA_interphase_20s_20r_concentration_sweep_summary.csv"
    bare_csv = pbsa_dir / "PBSA_no_interphase_concentration_sweep_summary.csv"
    if not inter_csv.is_file() or not bare_csv.is_file():
        pytest.skip("Required sweep CSV files not found; run sweep tests first.")

    out_pdf = pbsa_dir / "conductivity_validation.pdf"
    plot_conductivity_validation(
        interphase_summary_csv=inter_csv,
        no_interphase_summary_csv=bare_csv,
        output_path=out_pdf,
    )
    assert out_pdf.stat().st_size > 0


def test_constant_q_percolation_sweep_and_plot() -> None:
    base_dir = get_sample_output_dir("PBSA")
    model_json = base_dir / "model.json"
    q_sweep_root = get_sweep_dir("PBSA", "constant_Q")

    q_low_csv = run_sweep_from_profile_dir(
        model_json, get_sweep_dir("PBSA", "constant_Q", "Q1.8"), "PBSA_Q1.8", num_radial_shells=12, num_runs=10
    )
    q_high_csv = run_sweep_from_profile_dir(
        model_json, get_sweep_dir("PBSA", "constant_Q", "Q7.2"), "PBSA_Q7.2", num_radial_shells=12, num_runs=10
    )

    out_pdf = q_sweep_root / "percolation_Q.pdf"
    phi_c_low, phi_c_high = plot_percolation_flow_rate_comparison(
        q_low_summary_csv=q_low_csv,
        q_high_summary_csv=q_high_csv,
        output_path=out_pdf,
        show=True,
    )
    print(f"[RESULT] Percolation thresholds: phi_c(Q=1.8) = {phi_c_low:.3f} wt%, phi_c(Q=7.2) = {phi_c_high:.3f} wt%")
    assert out_pdf.stat().st_size > 0

def test_constant_dp_percolation_sweep_and_combined_plot() -> None:
    base_dir = get_sample_output_dir("PBSA")
    model_json = base_dir / "model.json"
    dp_sweep_root = get_sweep_dir("PBSA", "constant_dP")

    q_low_csv = get_sweep_dir("PBSA", "constant_Q", "Q1.8") / "PBSA_Q1.8_concentration_sweep_summary.csv"
    q_high_csv = get_sweep_dir("PBSA", "constant_Q", "Q7.2") / "PBSA_Q7.2_concentration_sweep_summary.csv"
    if not q_low_csv.is_file() or not q_high_csv.is_file():
        pytest.skip("Run test_constant_q_percolation_sweep_and_plot first.")

    dp_low_csv = run_sweep_from_profile_dir(
        model_json, get_sweep_dir("PBSA", "constant_dP", "dP200"), "PBSA_dP200", num_radial_shells=8, num_runs=5
    )
    dp_high_csv = run_sweep_from_profile_dir(
        model_json, get_sweep_dir("PBSA", "constant_dP", "dP600"), "PBSA_dP600", num_radial_shells=8, num_runs=5
    )

    out_pdf = dp_sweep_root / "percolation_combined.pdf"
    thresholds = plot_percolation_dp_and_q_comparison(
        dp_low_csv=dp_low_csv,
        dp_high_csv=dp_high_csv,
        q_low_csv=q_low_csv,
        q_high_csv=q_high_csv,
        output_path=out_pdf,
        show=True,
    )
    print(f"[RESULT] Percolation thresholds (wt%): {thresholds}")
    assert out_pdf.stat().st_size > 0

