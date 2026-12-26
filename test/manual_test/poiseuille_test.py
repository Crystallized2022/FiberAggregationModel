from pathlib import Path
import numpy as np
import pytest
import matplotlib.pyplot as plt
from fiber_aggregation.poiseuille.model_loader import load_models, build_matrix_model
from fiber_aggregation.poiseuille.tube_flow_solver import (
    solve_pipe_flow_fvm,
    solve_pipe_flow_by_flow_rate,
    compute_yield_metric,
)
from rheology.base_matrix import ViscosityModel
from fiber_aggregation.util.constant import COLLOIDAL_GLASS_CONSTANT, DEFAULT_MODEL_DIR

# High-contrast, grayscale-safe styles (distinct luminance + dash + marker)
PRINT_STYLES = [
    {"color": "#004488", "ls": "-",  "marker": "o"},  # Dark navy (prints near-black)
    {"color": "#008837", "ls": "--", "marker": "^"},  # Deep green (medium-dark gray)
    {"color": "#EE7733", "ls": "-.", "marker": "D"},  # Bright orange (light-medium gray)
    {"color": "#CC3311", "ls": ":",  "marker": "v"},  # Crimson red (medium gray)
    {"color": "#111111", "ls": (0, (3, 1, 1, 1)), "marker": "s"},  # Black dash-dot-dot
]


def vol_to_wt_pct(phi_v: float, rho_cnt: float, rho_mat: float) -> float:
    return (phi_v * rho_cnt) / (phi_v * rho_cnt + (1.0 - phi_v) * rho_mat) * 100.0


def wt_to_vol_frac(wt_pct: float, rho_cnt: float, rho_mat: float) -> float:
    w = wt_pct / 100.0
    return (w / rho_cnt) / (w / rho_cnt + (1.0 - w) / rho_mat)


def get_sample_output_dir(model_data: dict) -> Path:
    sample_title = model_data.get("title") or model_data.get("name") or "PBSA"
    out_dir = Path(DEFAULT_MODEL_DIR) / sample_title
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@pytest.fixture(scope="module")
def sim_setup():
    models = load_models(sample_names=["PBSA"])
    model_data = models[0]
    matrix_model = build_matrix_model(model_data)

    D = 0.80e-3                         # 0.80 mm nozzle diameter
    R = 0.5 * D                         # 0.40 mm nozzle radius
    L = 2.0 * D                         # 1.60 mm capillary length (L/D = 2)
    h_layer = 0.30e-3                   # 0.30 mm layer height
    v_print = 30.0e-3                   # 30 mm/s print speed
    Q_target = D * h_layer * v_print    # 7.2e-9 m^3/s (7.2 mm^3/s)

    return {
        "model_data": model_data,
        "matrix_model": matrix_model,
        "R": R,
        "L": L,
        "Q_target": Q_target,
        "resolution": 1000,
    }


def _apply_pub_rcparams():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

def plot_velocity_and_microstructure(
        results_list: list[dict],
        model_data: dict,
        R: float,
        Q_target: float,
        save_prefix: str = "section_3_2",
):
    """
    Generates two figures for constant flow-rate (Q) extrusion:
        1. section_3_2_1_velocity.pdf       : Inverted axial velocity u(r) across r/R in [0, 1]
        2. section_3_2_2_microstructure.pdf : Radial Phi_1(r) and phi_a(r) skin-core profiles
    """
    _apply_pub_rcparams()

    out_dir = get_sample_output_dir(model_data)
    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])
    Q_mm3_s = Q_target * 1e9

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    # ==========================================
    # Figure 1. Axial velocity profile u(r) vs r/R (inverted y-axis)
    # ==========================================
    fig_u, ax_u = plt.subplots(figsize=(4.4, 3.3), dpi=300)
    u_max_all = 0.0

    # Zoomed inset placed cleanly in the empty top-left space
    ax_ins = inset_axes(
        ax_u,
        width="48%",
        height="46%",
        loc="upper left",
        bbox_to_anchor=(0.09, -0.10, 1, 1),
        bbox_transform=ax_u.transAxes,
    )

    for idx, res in enumerate(results_list):
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]
        wt = vol_to_wt_pct(res["phi"], rho_cnt, rho_mat)
        r_norm = res["r_norm"]
        u_mm_s = res["u"] * 1e3
        rY_norm = res["r_Y"] / R
        dp_kpa = res["delta_P"] / 1e3

        r_plot = np.concatenate(([0.0], r_norm, [1.0]))
        u_plot = np.concatenate(([u_mm_s[0]], u_mm_s, [0.0]))
        u_max_all = max(u_max_all, float(np.max(u_plot)))

        # Main plot: r/R on x-axis, u(r) on y-axis
        ax_u.plot(
            r_plot,
            u_plot,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=1.7,
            label=rf"{wt:.1f} wt% ($\Delta p={dp_kpa:.0f}\ \mathrm{{kPa}}$)",
            zorder=3,
        )

        # Zoomed inset of the plug-flow plateau
        ax_ins.plot(
            r_plot,
            u_plot,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=1.8,
            zorder=3,
        )

        if 0.0 < rY_norm < 1.0:
            u_yield = float(np.interp(rY_norm, r_plot, u_plot))
            for target_ax, msize in [(ax_u, 4.6), (ax_ins, 5.5)]:
                target_ax.plot(
                    rY_norm,
                    u_yield,
                    marker=st["marker"],
                    color=st["color"],
                    markeredgecolor="black",
                    markeredgewidth=0.7,
                    markersize=msize,
                    zorder=5,
                )

    # Legend entry explaining the yield-surface markers
    ax_u.plot(
        [], [],
        marker="o",
        color="white",
        markeredgecolor="black",
        markeredgewidth=0.7,
        markersize=4.8,
        linestyle="None",
        label=r"Yield surface ($r_Y / R$)",
    )

    # Format zoomed inset (inverted y-axis: 26.5 at bottom, 23.2 at top)
    ax_ins.set_xlim(0.0, 0.22)
    ax_ins.set_ylim(26.5, 23.2)
    ax_ins.tick_params(labelsize=6.5)
    ax_ins.grid(True, linestyle=":", linewidth=0.45, alpha=0.6)
    ax_ins.set_title("Core plug plateau", fontsize=7.0, pad=2.5)
    mark_inset(ax_u, ax_ins, loc1=3, loc2=4, fc="none", ec="0.45", lw=0.75, ls="--")

    # Format main axes (inverted y-axis: u_max at bottom, 0 at top)
    ax_u.set_xlim(0.0, 1.0)
    ax_u.set_ylim(max(28.5, u_max_all * 1.10), 0.0)
    ax_u.set_xlabel(r"Normalized radial coordinate $r / R$ (-)")
    ax_u.set_ylabel(r"Axial velocity $u(r)$ ($\mathrm{mm/s}$)")
    ax_u.set_title(rf"Axial Velocity Profiles ($Q = {Q_mm3_s:.1f}\ \mathrm{{mm^3/s}}$)")
    ax_u.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax_u.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="0.85",
        loc="lower right",
        fontsize=6.7,
        handlelength=1.8,
        labelspacing=0.22,
    )

    fig_u.tight_layout(pad=0.5)
    u_file = out_dir / f"{save_prefix}_1_velocity.pdf"
    fig_u.savefig(u_file, bbox_inches="tight")
    print(f"[SAVED] {u_file}")

    # =========================================================================
    # FIGURE 2: Radial Aggregate Fraction Phi_1(r) & Packing phi_a(r)
    # =========================================================================
    fig_m, (ax_p1, ax_pa) = plt.subplots(
        2, 1,
        figsize=(3.9, 4.7),
        dpi=300,
        sharex=True,
        gridspec_kw={"hspace": 0.22},
    )

    for idx, res in enumerate(results_list):
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]
        wt = vol_to_wt_pct(res["phi"], rho_cnt, rho_mat)
        r_norm = res["r_norm"]
        Phi_1 = res["Phi_1"]
        phi_a = res["phi_a"]
        rY_norm = res["r_Y"] / R

        r_plot = np.concatenate(([0.0], r_norm))
        p1_plot = np.concatenate(([1.0], Phi_1))
        pa_plot = np.concatenate(([phi_a[0]], phi_a))

        ax_p1.plot(
            r_plot, p1_plot,
            color=st["color"], linestyle=st["ls"], linewidth=1.7,
            label=f"{wt:.1f} wt%", zorder=3,
        )
        ax_pa.plot(
            r_plot, pa_plot,
            color=st["color"], linestyle=st["ls"], linewidth=1.7,
            zorder=3,
        )

        if 0.0 < rY_norm < 1.0:
            ax_p1.plot(
                rY_norm, 1.0,
                marker=st["marker"], color=st["color"],
                markeredgecolor="black", markeredgewidth=0.7, markersize=4.8, zorder=5,
            )

    ax_p1.set_ylim(0.55, 1.04)
    ax_p1.set_ylabel(r"Aggregated fraction $\Phi_1(r)$ (-)")
    ax_p1.set_title(
        rf"Radial Skin-Core Microstructure ($Q = {Q_mm3_s:.1f}\ \mathrm{{mm^3/s}}$)",
        pad=24,
    )
    ax_p1.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax_p1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        fontsize=7.2,
        handlelength=1.6,
        columnspacing=0.9,
    )

    ax_pa.set_xlim(0.0, 1.0)
    ax_pa.set_ylim(0.0, 1.05)
    ax_pa.set_xlabel(r"Normalized radial coordinate $r / R$ (-)")
    ax_pa.set_ylabel(r"Particle fraction $\varphi_a(r)$ (-)")
    ax_pa.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)

    fig_m.subplots_adjust(left=0.17, right=0.96, top=0.84, bottom=0.12, hspace=0.22)
    m_file = out_dir / f"{save_prefix}_2_microstructure.pdf"
    fig_m.savefig(m_file, bbox_inches="tight", pad_inches=0.08)
    print(f"[SAVED] {m_file}")

    return fig_u, fig_m


def test_section_3_2_velocity_and_microstructure(sim_setup):
    model_data = sim_setup["model_data"]
    matrix_model = sim_setup["matrix_model"]
    R = sim_setup["R"]
    L = sim_setup["L"]
    Q_target = sim_setup["Q_target"]
    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])

    gamma_app = 4.0 * Q_target / (np.pi * R**3)
    print(f"\nTarget Q = {Q_target * 1e9:.2f} mm^3/s | Apparent wall shear rate = {gamma_app:.1f} 1/s")

    results_list = [
        solve_pipe_flow_by_flow_rate(
            concentration=phi,
            model_data=model_data,
            matrix_model=matrix_model,
            nozzle_radius=R,
            nozzle_length=L,
            target_flow_rate=Q_target,
            resolution=sim_setup["resolution"],
        )
        for phi in model_data["concentrations_vol_frac"]
    ]

    for res in results_list:
        wt = vol_to_wt_pct(res["phi"], rho_cnt, rho_mat)
        print(
            f"  {wt:4.1f} wt% -> dP = {res['delta_P']/1e3:6.1f} kPa "
            f"(dP_min = {res['delta_P_min']/1e3:5.2f} kPa) | "
            f"r_Y/R = {res['r_Y']/R:.4f} | u_max = {np.max(res['u'])*1e3:.2f} mm/s"
        )

    plot_velocity_and_microstructure(
        results_list=results_list,
        model_data=model_data,
        R=R,
        Q_target=Q_target,
        save_prefix="section_3_2",
    )
    plt.show()

def plot_processability_window(
    model_data: dict,
    matrix_model,
    R: float,
    L: float,
    Q_target: float,
    Q_list_mm3s: tuple[float, ...] = (1.8, 3.6, 7.2, 14.4, 28.8),
    resolution: int = 400,
    save_filename: str = "section_3_2_3_processability.pdf",
):
    """
    Generates a 2-panel grayscale-safe processability figure:
      - (a) Operating dP across multiple constant Q values and yield threshold dP_min(phi) vs. CNT loading.
      - (b) Required dP(Q) vs. volumetric flow rate Q with constant-Q operating points marked.
    """
    _apply_pub_rcparams()

    out_dir = get_sample_output_dir(model_data)
    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])
    a_r = float(model_data["aspect_ratio_mean"])
    phi_m_i = COLLOIDAL_GLASS_CONSTANT / a_r
    wt_m_i = vol_to_wt_pct(phi_m_i, rho_cnt, rho_mat)
    Q_mm3_s = Q_target * 1e9

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.6, 3.3), dpi=300)

    # =========================================================================
    # PANEL (a): Operating Pressure & Yield Threshold vs. CNT Loading
    # =========================================================================
    x_max_a = wt_m_i * 1.1
    wt_curve = np.linspace(0.2, wt_m_i * 0.99, 120)
    dp_min_kpa = np.array([
        compute_yield_metric(
            wt_to_vol_frac(w, rho_cnt, rho_mat), model_data, R, L, pressure_drop=1.0
        )[1] / 1e3
        for w in wt_curve
    ])

    # Nozzle blockage: light gray tint + '//' hatch
    ax_a.fill_between(
        wt_curve, 1e-1, dp_min_kpa,
        color="0.88", hatch="//", edgecolor="0.55", linewidth=0.0,
        label=r"Nozzle blockage ($\Delta p < \Delta p_{\min}$)", zorder=1,
    )
    ax_a.semilogy(
        wt_curve, dp_min_kpa,
        color="0.30", linestyle="--", linewidth=1.3,
        label=r"Yield threshold $\Delta p_{\min}(\phi)$", zorder=3,
    )

    bench_wt = [vol_to_wt_pct(phi, rho_cnt, rho_mat) for phi in model_data["concentrations_vol_frac"]]

    # Plot operating pressure curves for each constant Q in Q_list_mm3s
    for idx, q_val in enumerate(Q_list_mm3s):
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]
        q_m3s = q_val * 1e-9
        is_target = np.isclose(q_val, Q_mm3_s)

        dp_op_kpa = np.array([
            solve_pipe_flow_by_flow_rate(
                concentration=wt_to_vol_frac(w, rho_cnt, rho_mat),
                model_data=model_data,
                matrix_model=matrix_model,
                nozzle_radius=R,
                nozzle_length=L,
                target_flow_rate=q_m3s,
                resolution=resolution,
            )["delta_P"] / 1e3
            for w in wt_curve
        ])

        bench_dp = [
            solve_pipe_flow_by_flow_rate(
                concentration=phi,
                model_data=model_data,
                matrix_model=matrix_model,
                nozzle_radius=R,
                nozzle_length=L,
                target_flow_rate=q_m3s,
                resolution=resolution,
            )["delta_P"] / 1e3
            for phi in model_data["concentrations_vol_frac"]
        ]

        q_label = (
            rf"$Q = {q_val:.1f}\ \mathrm{{mm^3/s}}$ (ref.)"
            if is_target
            else rf"$Q = {q_val:.1f}\ \mathrm{{mm^3/s}}$"
        )

        # Keep PRINT_STYLES color & dash; differentiate ref. Q via weight + solid-filled marker
        ax_a.semilogy(
            wt_curve, dp_op_kpa,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=2.3 if is_target else 1.3,
            label=q_label,
            zorder=6 if is_target else 4,
        )
        ax_a.semilogy(
            bench_wt, bench_dp,
            linestyle="None",
            marker=st["marker"],
            color=st["color"],
            markerfacecolor=st["color"] if is_target else "white",
            markeredgecolor="black" if is_target else st["color"],
            markeredgewidth=0.9 if is_target else 1.1,
            markersize=5.4 if is_target else 4.2,
            zorder=7 if is_target else 5,
        )

    ax_a.axvline(
        wt_m_i, color="0.30", linestyle="-.", linewidth=1.2,
        label=rf"Glass limit $\phi_{{m,i}}$ ({wt_m_i:.1f} wt%)", zorder=4,
    )

    ax_a.set_xlim(0.0, x_max_a)
    ax_a.set_ylim(5e-1, 4e4)
    ax_a.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ ($\mathrm{wt\%}$)")
    ax_a.set_ylabel(r"Extrusion pressure drop $\Delta p$ ($\mathrm{kPa}$)")
    ax_a.set_title("(a) Extrusion Pressure & Printability")
    ax_a.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.55)
    ax_a.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.80",
        fontsize=6.2, loc="lower right", bbox_to_anchor=(0.89, 0.02),
        handlelength=1.8, labelspacing=0.15,
    )

    # =========================================================================
    # PANEL (b): Required Extrusion Pressure dP vs. Volumetric Flow Rate Q
    # =========================================================================
    q_max_b = max(25.0, max(Q_list_mm3s) * 1.06)
    Q_sweep_mm3s = np.linspace(1.0, q_max_b, 55)
    y_max_b = 2750.0

    # Emphasize reference Q line with thicker dashed line; keep secondary Q lines faint
    for q_val in Q_list_mm3s:
        is_target = np.isclose(q_val, Q_mm3_s)
        ax_b.axvline(
            q_val,
            color="0.15" if is_target else "0.78",
            linestyle="--" if is_target else ":",
            linewidth=1.5 if is_target else 0.65,
            zorder=2,
        )

    ax_b.text(
        Q_mm3_s + 0.5, 2500.0,
        rf"Ref. $Q={Q_mm3_s:.1f}\ \mathrm{{mm^3/s}}$",
        fontsize=6.7, fontweight="bold", color="0.15", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.95, edgecolor="0.45", lw=0.7),
        zorder=6,
    )

    for idx, phi_v in enumerate(model_data["concentrations_vol_frac"]):
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]
        w = vol_to_wt_pct(phi_v, rho_cnt, rho_mat)
        dp_curve_kpa = np.array([
            solve_pipe_flow_by_flow_rate(
                concentration=phi_v,
                model_data=model_data,
                matrix_model=matrix_model,
                nozzle_radius=R,
                nozzle_length=L,
                target_flow_rate=q_val * 1e-9,
                resolution=resolution,
            )["delta_P"] / 1e3
            for q_val in Q_sweep_mm3s
        ])

        ax_b.plot(
            Q_sweep_mm3s, dp_curve_kpa,
            color=st["color"], linestyle=st["ls"], linewidth=1.7,
            label=f"{w:.1f} wt%", zorder=3,
        )

        # Plot markers at every constant Q in Q_list_mm3s along each concentration curve
        dp_at_q_list = np.interp(Q_list_mm3s, Q_sweep_mm3s, dp_curve_kpa)
        ax_b.plot(
            Q_list_mm3s, dp_at_q_list,
            linestyle="None",
            marker=st["marker"], color=st["color"],
            markeredgecolor="black", markeredgewidth=0.7, markersize=4.6, zorder=5,
        )

    ax_b.set_xlim(1.0, q_max_b)
    ax_b.set_ylim(0.0, y_max_b)
    ax_b.set_xlabel(r"Volumetric flow rate $Q$ ($\mathrm{mm^3/s}$)")
    ax_b.set_ylabel(r"Required pressure drop $\Delta p$ ($\mathrm{kPa}$)")
    ax_b.set_title("(b) Pressure Scaling with Flow Rate")
    ax_b.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax_b.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.80",
        fontsize=6.8, loc="lower right", handlelength=1.9, labelspacing=0.18,
    )

    fig.tight_layout(pad=0.6)
    save_path = out_dir / save_filename
    fig.savefig(save_path, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    return fig


def test_section_3_2_3_processability_window(sim_setup):
    plot_processability_window(
        model_data=sim_setup["model_data"],
        matrix_model=sim_setup["matrix_model"],
        R=sim_setup["R"],
        L=sim_setup["L"],
        Q_target=sim_setup["Q_target"],
        Q_list_mm3s=(1.8, 3.6, 7.2, 14.4, 28.8),
        resolution=400,
        save_filename="section_3_2_3_processability.pdf",
    )
    plt.show()

def simulate_yield_radius_vs_concentration(
        model_data: dict,
        matrix_model: ViscosityModel,
        R: float = 0.0004,
        L: float = 0.0016,
        delta_p_list_kpa: tuple[float, ...] = (100.0, 200.0, 400.0, 600.0, 1000.0),
        Q_list_mm3s: tuple[float, ...] = (1.8, 3.6, 7.2, 14.4, 28.8),
        resolution: int = 400,
        wt_min: float = 0.1,
        wt_max: float = 13.5,
        n_points: int = 50,
        save_filename: str | None = "section_3_2_1_yield_radius_vs_conc.pdf",
):
    """
    Generates a 2-panel grayscale-safe comparison of normalized yield radius r_Y / R vs. CNT wt%:
      - (a) Constant Pressure Drop reference (delta_p in kPa)
      - (b) Constant Volumetric Flow Rate control (Q in mm^3/s)
    """
    _apply_pub_rcparams()

    out_dir = get_sample_output_dir(model_data)
    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])

    wt_grid = np.linspace(wt_min, wt_max, n_points)
    phi_grid = np.array([wt_to_vol_frac(w, rho_cnt, rho_mat) for w in wt_grid])

    all_bench = np.array([
        vol_to_wt_pct(phi, rho_cnt, rho_mat)
        for phi in model_data["concentrations_vol_frac"]
    ])
    bench_wt = all_bench[(all_bench >= wt_min) & (all_bench <= wt_max)]

    fig, (ax_dp, ax_q) = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=300, sharey=True)
    results_by_dp = {}
    results_by_Q = {}

    # =========================================================================
    # PANEL (a): Constant Pressure Drop (Reference Limit)
    # =========================================================================
    ax_dp.axhline(1.0, color="0.45", linestyle=":", linewidth=1.0, zorder=1)
    ax_dp.text(
        wt_max - 0.02 * (wt_max - wt_min), 1.03,
        r"Nozzle blockage ($r_Y / R = 1$)",
        fontsize=6.9, color="0.25", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.88, edgecolor="none"),
    )

    for idx, dp_kpa in enumerate(delta_p_list_kpa):
        dp_pa = dp_kpa * 1e3
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]

        rY_norm_arr = np.array([
            min(
                float(
                    solve_pipe_flow_fvm(
                        concentration=float(phi),
                        model_data=model_data,
                        matrix_model=matrix_model,
                        nozzle_radius=R,
                        nozzle_length=L,
                        pressure_drop=dp_pa,
                        resolution=resolution,
                    )["r_Y"] / R
                ),
                1.0,
            )
            for phi in phi_grid
        ])

        bench_rY = np.array([
            min(
                float(
                    solve_pipe_flow_fvm(
                        concentration=wt_to_vol_frac(w, rho_cnt, rho_mat),
                        model_data=model_data,
                        matrix_model=matrix_model,
                        nozzle_radius=R,
                        nozzle_length=L,
                        pressure_drop=dp_pa,
                        resolution=resolution,
                    )["r_Y"] / R
                ),
                1.0,
            )
            for w in bench_wt
        ])

        results_by_dp[dp_kpa] = rY_norm_arr
        ax_dp.plot(
            wt_grid, rY_norm_arr,
            color=st["color"], linestyle=st["ls"], linewidth=1.7,
            label=rf"$\Delta p = {dp_kpa:.0f}\ \mathrm{{kPa}}$", zorder=3,
        )
        if len(bench_wt) > 0:
            ax_dp.plot(
                bench_wt, bench_rY,
                linestyle="none", marker=st["marker"], color=st["color"],
                markerfacecolor="white", markeredgewidth=1.2, markersize=5.0, zorder=4,
            )

    ax_dp.set_xlim(wt_min, wt_max)
    ax_dp.set_ylim(0.0, 1.18)
    ax_dp.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ ($\mathrm{wt\%}$)")
    ax_dp.set_ylabel(r"Normalized yield radius $r_Y / R$ (-)")
    ax_dp.set_title(r"(a) Constant Pressure Drop ($\Delta p$)")
    ax_dp.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax_dp.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
        loc="upper left", handlelength=1.9, labelspacing=0.18,
    )

    # =========================================================================
    # PANEL (b): Constant Volumetric Flow Rate (Active DEP Control)
    # =========================================================================
    ax_q.axhline(1.0, color="0.45", linestyle=":", linewidth=1.0, zorder=1)
    ax_q.text(
        wt_max - 0.02 * (wt_max - wt_min), 1.03,
        r"Complete plug limit ($r_Y / R \to 1$)",
        fontsize=6.9, color="0.25", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.88, edgecolor="none"),
    )

    for idx, q_mm3s in enumerate(Q_list_mm3s):
        q_m3s = q_mm3s * 1e-9
        st = PRINT_STYLES[idx % len(PRINT_STYLES)]

        rY_norm_arr = np.array([
            min(
                float(
                    solve_pipe_flow_by_flow_rate(
                        concentration=float(phi),
                        model_data=model_data,
                        matrix_model=matrix_model,
                        nozzle_radius=R,
                        nozzle_length=L,
                        target_flow_rate=q_m3s,
                        resolution=resolution,
                    )["r_Y"] / R
                ),
                1.0,
            )
            for phi in phi_grid
        ])

        bench_rY = np.array([
            min(
                float(
                    solve_pipe_flow_by_flow_rate(
                        concentration=wt_to_vol_frac(w, rho_cnt, rho_mat),
                        model_data=model_data,
                        matrix_model=matrix_model,
                        nozzle_radius=R,
                        nozzle_length=L,
                        target_flow_rate=q_m3s,
                        resolution=resolution,
                    )["r_Y"] / R
                ),
                1.0,
            )
            for w in bench_wt
        ])

        results_by_Q[q_mm3s] = rY_norm_arr
        ax_q.plot(
            wt_grid, rY_norm_arr,
            color=st["color"], linestyle=st["ls"], linewidth=1.7,
            label=rf"$Q = {q_mm3s:.1f}\ \mathrm{{mm^3/s}}$", zorder=3,
        )
        if len(bench_wt) > 0:
            ax_q.plot(
                bench_wt, bench_rY,
                linestyle="none", marker=st["marker"], color=st["color"],
                markerfacecolor="white", markeredgewidth=1.2, markersize=5.0, zorder=4,
            )

    ax_q.set_xlim(wt_min, wt_max)
    ax_q.set_xlabel(r"CNT weight fraction $\varphi_{\mathrm{w}}$ ($\mathrm{wt\%}$)")
    ax_q.set_title(r"(b) Constant Flow Rate ($Q$)")
    ax_q.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax_q.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
        loc="upper left", handlelength=1.9, labelspacing=0.18,
    )

    fig.tight_layout(pad=0.5)
    if save_filename:
        save_path = out_dir / save_filename
        fig.savefig(save_path, bbox_inches="tight")
        print(f"[SAVED] {save_path}")

    return {
        "wt_pct": wt_grid,
        "phi": phi_grid,
        "r_Y_norm_by_dp_kpa": results_by_dp,
        "r_Y_norm_by_Q_mm3s": results_by_Q,
        "fig": fig,
    }


def test_section_3_2_1_yield_radius_vs_concentration(sim_setup):
    simulate_yield_radius_vs_concentration(
        model_data=sim_setup["model_data"],
        matrix_model=sim_setup["matrix_model"],
        R=sim_setup["R"],
        L=sim_setup["L"],
        delta_p_list_kpa=(100.0, 200.0, 400.0, 600.0, 1000.0),
        Q_list_mm3s=(1.8, 3.6, 7.2, 14.4, 28.8),
        resolution=400,
        save_filename="section_3_2_1_yield_radius_vs_conc.pdf",
    )
    plt.show()


def test_mesh_convergence_constant_Q(sim_setup):
    """
    Mesh convergence study at constant volumetric flow rate Q = 7.2 mm^3/s
    for the highest benchmark CNT loading (4.0 wt%).
    """
    model_data = sim_setup["model_data"]
    matrix_model = sim_setup["matrix_model"]
    R = sim_setup["R"]
    L = sim_setup["L"]
    Q_target = sim_setup["Q_target"]
    phi_test = model_data["concentrations_vol_frac"][-1]  # 4.0 wt%

    # 1. Compute ultra-fine reference solution (N = 8000)
    ref = solve_pipe_flow_by_flow_rate(
        concentration=phi_test,
        model_data=model_data,
        matrix_model=matrix_model,
        nozzle_radius=R,
        nozzle_length=L,
        target_flow_rate=Q_target,
        resolution=8000,
        xtol=1e-3,
    )
    dp_ref = ref["delta_P"]
    u0_ref = ref["u"][0]

    # 2. Sweep grid resolutions
    N_list = [50, 100, 200, 400, 1000, 2000]
    header = (
        f"{'N':>6} | {'dr (um)':>8} | {'dP (kPa)':>10} | "
        f"{'Err dP (%)':>10} | {'u0 (mm/s)':>10} | {'Err u0 (%)':>10}"
    )
    print(f"\nMesh Convergence at Constant Q = {Q_target * 1e9:.2f} mm^3/s (4.0 wt%):")
    print(header)
    print("-" * len(header))

    for N in N_list:
        res = solve_pipe_flow_by_flow_rate(
            concentration=phi_test,
            model_data=model_data,
            matrix_model=matrix_model,
            nozzle_radius=R,
            nozzle_length=L,
            target_flow_rate=Q_target,
            resolution=N,
            xtol=1e-3,
        )
        dp_kpa = res["delta_P"] / 1e3
        u0_mms = res["u"][0] * 1e3
        err_dp = abs(res["delta_P"] - dp_ref) / dp_ref * 100.0
        err_u0 = abs(res["u"][0] - u0_ref) / u0_ref * 100.0
        dr_um = (R / N) * 1e6

        print(
            f"{N:6d} | {dr_um:8.2f} | {dp_kpa:10.3f} | "
            f"{err_dp:9.4f}% | {u0_mms:10.4f} | {err_u0:9.4f}%"
        )

    # Verify that N = 1000 (used in parametric sweeps) is tightly converged (< 0.1% error)
    res_1000 = solve_pipe_flow_by_flow_rate(
        concentration=phi_test,
        model_data=model_data,
        matrix_model=matrix_model,
        nozzle_radius=R,
        nozzle_length=L,
        target_flow_rate=Q_target,
        resolution=1000,
        xtol=1e-3,
    )
    assert abs(res_1000["delta_P"] - dp_ref) / dp_ref < 1e-3
    assert abs(res_1000["u"][0] - u0_ref) / u0_ref < 1e-3

def get_sweep_dir(model_data: dict, sweep_type: str, condition: str | None = None) -> Path:
    """Returns `generated_model/<sample_title>/sweeps/<sweep_type>[/<condition>]`."""
    path = get_sample_output_dir(model_data) / "sweeps" / sweep_type
    if condition:
        path = path / condition
    path.mkdir(parents=True, exist_ok=True)
    return path

from fiber_aggregation.poiseuille.model_loader import load_flow_results
from fiber_aggregation.poiseuille.tube_flow_solver import export_flow_results

PERCOLATION_SWEEP_WT_PCT: tuple[float, ...] = (
    0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0
)


def test_export_constant_q_results(sim_setup):
    """
    Solves and exports Poiseuille flow initial conditions at constant Q = 7.2 mm^3/s
    across all 4 benchmark PBSA concentrations, then verifies the exported JSON files.
    """
    model_data = sim_setup["model_data"]
    sample_title = model_data.get("title") or model_data.get("name") or "PBSA"
    out_dir = get_sample_output_dir(model_data)

    matrix_model = sim_setup["matrix_model"]
    R = sim_setup["R"]
    L = sim_setup["L"]
    Q_target = sim_setup["Q_target"]  # 7.2e-9 m^3/s
    resolution = sim_setup["resolution"]

    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])
    concentrations = model_data["concentrations_vol_frac"]

    assert len(concentrations) == 4

    for phi in concentrations:
        res = solve_pipe_flow_by_flow_rate(
            concentration=phi,
            model_data=model_data,
            matrix_model=matrix_model,
            nozzle_radius=R,
            nozzle_length=L,
            target_flow_rate=Q_target,
            resolution=resolution,
        )

        wt_pct = vol_to_wt_pct(phi, rho_cnt, rho_mat)
        file_path = out_dir / f"{sample_title}_{wt_pct:.1f}wt_Q7.2.json"
        saved_path = export_flow_results(res, file_path)

        # Verify file creation and reload round-trip
        assert saved_path.is_file()
        loaded = load_flow_results(saved_path)

        assert loaded["extrudable"] is True
        assert np.isclose(loaded["phi"], phi)
        assert np.isclose(loaded["Q"], Q_target, rtol=1e-4)
        assert loaded["u"].shape == (resolution,)
        assert loaded["Phi_1"].shape == (resolution,)
        assert loaded["phi_a"].shape == (resolution,)
        print(f"[EXPORTED] {wt_pct:.1f} wt% -> {saved_path}")


def test_export_constant_q_percolation_sweep(sim_setup):
    """
    Exports 10-point concentration radial profiles for Q = 1.8 mm^3/s and Q = 7.2 mm^3/s
    into generated_model/<sample>/sweeps/constant_Q/Q1.8 and .../Q7.2.
    """
    model_data = sim_setup["model_data"]
    sample_title = model_data.get("title") or model_data.get("name") or "PBSA"
    matrix_model = sim_setup["matrix_model"]
    R = sim_setup["R"]
    L = sim_setup["L"]
    resolution = sim_setup["resolution"]

    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])

    for q_mm3s in (1.8, 7.2):
        q_m3s = q_mm3s * 1e-9
        q_dir = get_sweep_dir(model_data, "constant_Q", f"Q{q_mm3s:.1f}")

        for wt_pct in PERCOLATION_SWEEP_WT_PCT:
            phi = wt_to_vol_frac(wt_pct, rho_cnt, rho_mat)
            res = solve_pipe_flow_by_flow_rate(
                concentration=phi,
                model_data=model_data,
                matrix_model=matrix_model,
                nozzle_radius=R,
                nozzle_length=L,
                target_flow_rate=q_m3s,
                resolution=resolution,
            )
            file_path = q_dir / f"{sample_title}_{wt_pct:.2f}wt_Q{q_mm3s:.1f}.json"
            export_flow_results(res, file_path)
            print(f"[EXPORTED] Q={q_mm3s:.1f} mm^3/s | {wt_pct:4.2f} wt% -> {file_path}")


def test_export_constant_dp_percolation_sweep(sim_setup):
    """
    Exports 10-point concentration radial profiles for dP = 200 kPa and dP = 600 kPa
    into generated_model/<sample>/sweeps/constant_dP/dP200 and .../dP600.
    """
    model_data = sim_setup["model_data"]
    sample_title = model_data.get("title") or model_data.get("name") or "PBSA"
    matrix_model = sim_setup["matrix_model"]
    R = sim_setup["R"]
    L = sim_setup["L"]
    resolution = sim_setup["resolution"]

    rho_cnt = float(model_data["density_cnt"])
    rho_mat = float(model_data["density_matrix"])

    for dp_kpa in (200.0, 600.0):
        dp_pa = dp_kpa * 1e3
        dp_dir = get_sweep_dir(model_data, "constant_dP", f"dP{dp_kpa:.0f}")

        for wt_pct in PERCOLATION_SWEEP_WT_PCT:
            phi = wt_to_vol_frac(wt_pct, rho_cnt, rho_mat)
            res = solve_pipe_flow_fvm(
                concentration=phi,
                model_data=model_data,
                matrix_model=matrix_model,
                nozzle_radius=R,
                nozzle_length=L,
                pressure_drop=dp_pa,
                resolution=resolution,
            )
            file_path = dp_dir / f"{sample_title}_{wt_pct:.2f}wt_dP{dp_kpa:.0f}.json"
            export_flow_results(res, file_path)
            print(f"[EXPORTED] dP={dp_kpa:.0f} kPa | {wt_pct:4.2f} wt% -> {file_path}")
