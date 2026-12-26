from concurrent.futures import ProcessPoolExecutor
import os
import time
import numpy as np
import pandas as pd

from fiber_aggregation.conductivity.geometry import generate_cnt_network_pbc
from fiber_aggregation.conductivity.network import solve_network_resistance
from fiber_aggregation.util.sample import (
    ConductivitySample,
    OrientationProfileFn,
    step_orientation_profile,
)
from fiber_aggregation.util.constant import (RANDOM_SEED,
                                             MAX_DISCRETE_AGGLOMERATE_VF)


def run_multiscale_conductivity(
    total_cnt_vf: float,
    sample: ConductivitySample,
    agglomerated_cnt_fraction: float = 0.0,
    agglomerate_packing_vf: float | None = None,
    theta_max_deg: float | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> dict:
    """
    Compute RVE axial conductivity using spatially biased Gaussian CNT clustering
    around random cluster centers (fraction `agglomerated_cnt_fraction`) combined
    with uniformly dispersed matrix CNTs.
    """
    sample.validate_conductivity()
    if not 0.0 < total_cnt_vf < 1.0:
        raise ValueError("Total CNT volume fraction must be between 0 and 1.")

    active_xi_agg = float(agglomerated_cnt_fraction)
    active_packing_vf = (
        float(sample.agglomerate_packing_vf)
        if agglomerate_packing_vf is None
        else float(agglomerate_packing_vf)
    )
    active_theta_deg = (
        sample.theta_max_iso_deg if theta_max_deg is None else float(theta_max_deg)
    )

    if not 0.0 <= active_xi_agg <= 1.0:
        raise ValueError("Agglomerated CNT fraction must be between 0 and 1.")
    if not 0.0 < active_packing_vf < 1.0:
        raise ValueError("Internal agglomerate CNT volume fraction must be between 0 and 1.")
    if not 0.0 <= active_theta_deg <= 90.0:
        raise ValueError("theta_max_deg must be between 0 and 90 degrees.")

    rng = np.random.default_rng(seed)
    mean_len_m = sample.effective_mean_length_m
    cluster_std_m = float(sample.agglomerate_radius_m)

    macro_box_length_m = max(6.0 * mean_len_m, 3.0e-6)
    macro_volume_m3 = macro_box_length_m**3
    total_cnt_volume_m3 = macro_volume_m3 * total_cnt_vf
    target_agg_cnt_volume_m3 = active_xi_agg * total_cnt_volume_m3
    single_cluster_volume_m3 = (4.0 / 3.0) * np.pi * (cluster_std_m**3)

    if target_agg_cnt_volume_m3 > 0.0:
        num_clusters = max(
            1,
            int(np.round((target_agg_cnt_volume_m3 / active_packing_vf) / single_cluster_volume_m3)),
        )
    else:
        num_clusters = 0

    t_start = time.perf_counter()
    segments = generate_cnt_network_pbc(
        macro_box_length_m,
        total_cnt_vf,
        sample,
        agglomerated_cnt_fraction=active_xi_agg,
        num_clusters=num_clusters,
        cluster_std_m=cluster_std_m,
        theta_max_deg=active_theta_deg,
        rng=rng,
    )
    composite_resistance_ohm, composite_conductivity_S_m, network_details = solve_network_resistance(
        segments,
        macro_box_length_m,
        sample,
        return_details=True,
        verbose=verbose,
    )

    effective_cluster_vol_frac = (num_clusters * single_cluster_volume_m3) / macro_volume_m3
    matrix_cnt_vf = total_cnt_vf * (1.0 - active_xi_agg)

    if verbose:
        print(
            f"  [RESULT theta_max={active_theta_deg:.1f} deg | xi={active_xi_agg:.3f} | "
            f"clusters={num_clusters}] Percolating={network_details['percolating']} | "
            f"sigma={composite_conductivity_S_m:.4e} S/m ({time.perf_counter() - t_start:.2f}s)"
        )

    return {
        "sigma_composite": composite_conductivity_S_m,
        "sigma_agglomerate": 0.0,
        "R_composite": composite_resistance_ohm,
        "R_agglomerate": np.inf,
        "vf_total": total_cnt_vf,
        "vf_agg_effective": active_packing_vf,
        "phi_a_actual": effective_cluster_vol_frac,
        "vf_matrix": matrix_cnt_vf,
        "xi_actual": active_xi_agg,
        "theta_max_deg": active_theta_deg,
        "n_spheres": num_clusters,
        "n_matrix_segments": len(segments),
        "n_meso_segments": 0,
        "network_details": network_details,
    }


def _run_single_shell_worker(
    task: tuple,
    sample: ConductivitySample,
    total_cnt_vf: float,
    verbose: bool,
) -> tuple[int, int, dict]:
    """Top-level worker function for Windows-safe ProcessPoolExecutor execution."""
    (
        run_idx,
        shell_idx,
        r_norm,
        area_weight,
        theta_deg,
        raw_phi_a,
        regime,
        shell_xi,
        shell_packing_vf,
        shell_seed,
    ) = task

    res = run_multiscale_conductivity(
        total_cnt_vf,
        sample,
        agglomerated_cnt_fraction=shell_xi,
        agglomerate_packing_vf=shell_packing_vf,
        theta_max_deg=float(theta_deg),
        seed=shell_seed,
        verbose=verbose,
    )
    row = {
        "Sample": sample.title,
        "phi": total_cnt_vf,
        "Profile_Case": "",
        "Run": run_idx,
        "r_norm": float(r_norm),
        "Regime": regime,
        "Area_Weight": float(area_weight),
        "theta_max_deg": float(theta_deg),
        "raw_phi_a": float(raw_phi_a),
        "phi_a_actual": res["phi_a_actual"],
        "xi_agg": res["xi_actual"],
        "vf_agg": shell_packing_vf,
        "vf_agg_effective": res["vf_agg_effective"],
        "vf_matrix": res["vf_matrix"],
        "Percolating": res["network_details"]["percolating"],
        "Sigma0_S_m": res["sigma_composite"],
    }
    return run_idx, shell_idx, row

def run_radial_step_profile(
    sample: ConductivitySample,
    phi: float,
    num_radial_shells: int = 8,
    num_runs: int = 5,
    agglomerate_packing_cap: float | None = None,
    max_discrete_agglomerate_vf: float = MAX_DISCRETE_AGGLOMERATE_VF,
    orientation_fn: OrientationProfileFn = step_orientation_profile,
    seed: int = 7,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate area-weighted bulk axial conductivity across concentric radial shells
    using the lazy-loaded flow profile for concentration `phi`.
    """
    profile = sample.get_profile(phi)
    total_cnt_vf = profile.phi

    raw_packing_cap = (
        sample.colloidal_glass_packing_cap
        if agglomerate_packing_cap is None
        else float(agglomerate_packing_cap)
    )
    effective_packing_cap = float(np.clip(raw_packing_cap, total_cnt_vf, 0.99))

    if verbose:
        print(
            f"Sample '{sample.title}': phi={total_cnt_vf:.4f}, "
            f"D={sample.d_mean * 1e9:.1f} nm, "
            f"l_eff={sample.effective_mean_length_m * 1e6:.3f} um "
            f"(AR={sample.aspect_ratio_mean:.1f}, phi_m,i={effective_packing_cap:.4f})"
        )

    radial_edges = np.linspace(0.0, 1.0, num_radial_shells + 1)
    radial_midpoints = 0.5 * (radial_edges[:-1] + radial_edges[1:])
    shell_area_weights = radial_edges[1:] ** 2 - radial_edges[:-1] ** 2
    profile_radii = profile.r_norm

    nearest_indices = [int(np.argmin(np.abs(profile_radii - r))) for r in radial_midpoints]
    agglomerated_fraction_arr = np.array(
        [
            float(np.clip(profile.Phi_1[idx], 0.0, 1.0))
            if np.isfinite(profile.Phi_1[idx])
            else 1.0
            for idx in nearest_indices
        ],
        dtype=float,
    )
    raw_phi_a_arr = np.array(
        [
            float(profile.phi_a[idx])
            if (len(profile.phi_a) > idx and np.isfinite(profile.phi_a[idx]))
            else 0.0
            for idx in nearest_indices
        ],
        dtype=float,
    )

    local_phi_i_arr = np.where(
        raw_phi_a_arr > 0.0,
        (total_cnt_vf * agglomerated_fraction_arr) / np.maximum(raw_phi_a_arr, 1e-30),
        0.0,
    )
    theta_profile_deg = np.asarray(
        orientation_fn(raw_phi_a_arr, max_discrete_agglomerate_vf, sample),
        dtype=float,
    )
    profile_label = getattr(orientation_fn, "__name__", str(orientation_fn))

    tasks: list[tuple] = []
    for run_idx in range(num_runs):
        for shell_idx, (r_norm, theta_deg, xi_val, raw_phi_a, local_phi_i) in enumerate(
            zip(
                radial_midpoints,
                theta_profile_deg,
                agglomerated_fraction_arr,
                raw_phi_a_arr,
                local_phi_i_arr,
            )
        ):
            shell_seed = seed + run_idx * 100 + shell_idx

            if raw_phi_a > max_discrete_agglomerate_vf:
                regime = "dense_fiber_network_jammed"
                shell_xi = 0.0
                shell_packing_vf = effective_packing_cap
            elif xi_val > 0.0 and raw_phi_a > 0.0:
                regime = "clustered_fibers"
                shell_xi = float(xi_val)
                shell_packing_vf = float(np.clip(local_phi_i, total_cnt_vf, effective_packing_cap))
            else:
                regime = "pure_matrix"
                shell_xi = 0.0
                shell_packing_vf = effective_packing_cap

            tasks.append((
                run_idx,
                shell_idx,
                float(r_norm),
                float(shell_area_weights[shell_idx]),
                float(theta_deg),
                float(raw_phi_a),
                regime,
                shell_xi,
                shell_packing_vf,
                shell_seed,
            ))

    n_workers = min(10, os.cpu_count() or 1, len(tasks))
    results_grid: dict[tuple[int, int], dict] = {}

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    _run_single_shell_worker,
                    task,
                    sample,
                    total_cnt_vf,
                    verbose,
                )
                for task in tasks
            ]
            for fut in futures:
                r_idx, s_idx, row = fut.result()
                row["Profile_Case"] = profile_label
                results_grid[(r_idx, s_idx)] = row
    else:
        for task in tasks:
            r_idx, s_idx, row = _run_single_shell_worker(
                task, sample, total_cnt_vf, verbose
            )
            row["Profile_Case"] = profile_label
            results_grid[(r_idx, s_idx)] = row

    run_bulk_conductivities: list[float] = []
    detail_rows: list[dict] = []
    for run_idx in range(num_runs):
        shell_conductivities: list[float] = []
        for shell_idx in range(num_radial_shells):
            row = results_grid[(run_idx, shell_idx)]
            detail_rows.append(row)
            shell_conductivities.append(row["Sigma0_S_m"])
        run_bulk_conductivities.append(
            float(np.sum(shell_area_weights * np.array(shell_conductivities)))
        )

    mean_bulk_S_m = float(np.mean(run_bulk_conductivities))
    std_bulk_S_m = float(np.std(run_bulk_conductivities, ddof=1)) if num_runs > 1 else 0.0

    summary_df = pd.DataFrame([{
        "Sample": sample.title,
        "phi": total_cnt_vf,
        "Profile_Case": profile_label,
        "aspect_ratio": float(sample.aspect_ratio_mean),
        "vf_agg_cap": effective_packing_cap,
        "max_discrete_phi_a": float(max_discrete_agglomerate_vf),
        "Sigma_Bulk_Mean_S_m": mean_bulk_S_m,
        "Sigma_Bulk_Std_S_m": std_bulk_S_m,
        "Sigma_Bulk_Mean_S_cm": mean_bulk_S_m / 100.0,
    }])
    detail_df = pd.DataFrame(detail_rows)
    return summary_df, detail_df
