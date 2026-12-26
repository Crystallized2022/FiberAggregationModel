from pathlib import Path
from types import SimpleNamespace
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from fiber_aggregation.conductivity.geometry import generate_cnt_network_pbc
from fiber_aggregation.util.sample import ConductivitySample


def draw_rve_box(ax, L: float) -> None:
    """Draw the cubic RVE with high-contrast X electrodes and dashed Y/Z periodic faces."""
    for s in (0.0, L):
        for t in (0.0, L):
            ax.plot([0.0, L], [s, s], [t, t], color="#e76f51", lw=0.75, ls="--", alpha=0.65)
            ax.plot([s, s], [0.0, L], [t, t], color="#1d3557", lw=0.95, alpha=0.80)
            ax.plot([s, s], [t, t], [0.0, L], color="#1d3557", lw=0.95, alpha=0.80)

    grid = np.meshgrid([0.0, L], [0.0, L])

    # Electrodes at X = 0 and X = L
    ax.plot_surface(
        np.zeros_like(grid[0]), grid[0], grid[1],
        color="#2a9d8f", alpha=0.20, edgecolor="#1d3557", linewidth=0.55,
    )
    ax.plot_surface(
        np.full_like(grid[0], L), grid[0], grid[1],
        color="#2a9d8f", alpha=0.20, edgecolor="#1d3557", linewidth=0.55,
    )

    # Periodic boundaries at Y = 0, L and Z = 0, L
    for val in (0.0, L):
        ax.plot_surface(
            grid[0], np.full_like(grid[0], val), grid[1],
            color="#f4a261", alpha=0.05, linewidth=0,
        )
        ax.plot_surface(
            grid[0], grid[1], np.full_like(grid[0], val),
            color="#f4a261", alpha=0.05, linewidth=0,
        )

    ax.text(
        -0.03 * L, 0.5 * L, 1.03 * L, r"Electrode ($X=0$)",
        color="#1d3557", fontsize=6.4, fontweight="bold", ha="right", va="bottom",
    )
    ax.text(
        1.03 * L, 0.5 * L, 1.2 * L, r"Electrode ($X=L$)",
        color="#1d3557", fontsize=6.4, fontweight="bold", ha="left", va="bottom",
    )


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
    })

    model_json = Path("generated_model/PBSA/model.json")
    if model_json.is_file():
        sample = ConductivitySample.from_model_json(model_json)
        r_agg = 0.25 * sample.effective_mean_length_m
        sample = sample.with_updates(agglomerate_radius_m=r_agg)
    else:
        l_mean = 1.5e-6
        d_mean = 9.5e-9
        eff = 0.35
        l_eff = l_mean * eff
        r_agg = 0.25 * l_eff
        sample = SimpleNamespace(
            d_mean=d_mean,
            effective_mean_length_m=l_eff,
            weibull_scale_m=l_eff,
            weibull_shape=float("inf"),
            agglomerate_radius_m=r_agg,
            concentrations=[
                0.0034498108168261746,
                0.006910387873383861,
                0.013864042933810378,
                0.027902790279027905,
            ],
        )

    L = 6.0 * sample.effective_mean_length_m

    common_lw = 0.30
    common_alpha = 0.48

    regimes = [
        (
            "(a) Dilute ($\\Phi_1 = 0$)",
            sample.concentrations[0],
            0.0,
            0,
            None,
            45.0,
            7,
        ),
        (
            "(b) Aggregated ($0 < \\Phi_1 < 1,\\ \\varphi_a < \\varphi_{\\mathrm{m,a}}$)",
            sample.concentrations[1],
            0.60,
            3,
            r_agg,
            45.0,
            12,
        ),
        (
            "(c) Concentrated ($\\Phi_1 > 0,\\ \\varphi_a \\to \\varphi_{\\mathrm{m,a}}$)",
            sample.concentrations[2],
            0.0,
            0,
            None,
            90.0,
            7,
        ),
    ]

    # Compact 2-row layout: (a) and (b) on top, (c) centered at the bottom
    fig = plt.figure(figsize=(5.5, 4.1), dpi=160)
    gs = gridspec.GridSpec(2, 4, figure=fig, wspace=0.14, hspace=0.25)

    axes = [
        fig.add_subplot(gs[0, 0:2], projection="3d"),  # (a) top-left
        fig.add_subplot(gs[0, 2:4], projection="3d"),  # (b) top-right
        fig.add_subplot(gs[1, 1:3], projection="3d"),  # (c) bottom-center
    ]

    for ax, (title, varphi, xi, n_clusters, std_m, theta_deg, seed) in zip(axes, regimes):
        rng = np.random.default_rng(seed)

        segs = generate_cnt_network_pbc(
            box_length_m=L,
            target_volume_fraction=varphi,
            sample=sample,
            agglomerated_cnt_fraction=xi,
            num_clusters=n_clusters,
            cluster_std_m=std_m,
            theta_max_deg=theta_deg,
            rng=rng,
        )

        draw_rve_box(ax, L)

        line_segments = [(p0, p1) for p0, p1, _ in segs]
        lc = Line3DCollection(
            line_segments,
            colors="#0077b6",
            linewidths=common_lw,
            alpha=common_alpha,
            capstyle="round",
        )
        lc.set_rasterized(True)
        ax.add_collection3d(lc)

        n_tubes = len({seg[2] for seg in segs})

        # Single compact line for all sampling parameters
        param_text = (
            rf"$\varphi={varphi:.4f}$ | $N_{{\mathrm{{CNT}}}}={n_tubes}$ | "
            rf"$N_{{\mathrm{{cl}}}}={n_clusters}$ | $\theta_{{\max}}={theta_deg:.0f}^\circ$"
        )
        ax.text2D(
            0.5,
            0.015,
            param_text,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.95),
        )

        ax.set(xlim=(0.0, L), ylim=(0.0, L), zlim=(0.0, L))
        ax.set_box_aspect([1, 1, 1])
        ax.set_axis_off()
        ax.set_title(title, fontsize=7.8, pad=-3)
        ax.view_init(elev=22, azim=-58)

    shared_handles = [
        Line2D([0], [0], color="#0077b6", lw=1.4, label=r"CNTs"),
        Patch(facecolor="#2a9d8f", edgecolor="#1d3557", alpha=0.35, label=r"Electrodes ($X=0, L$)"),
        Patch(facecolor="#f4a261", edgecolor="#e76f51", linestyle="--", alpha=0.30, label=r"Periodic ($Y, Z$)"),
    ]
    fig.legend(
        handles=shared_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=3,
        columnspacing=0.8,
        handletextpad=0.35,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=6.4,
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.105)
    fig.savefig("rve_regimes_column.svg", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig("rve_regimes_column.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.show()


if __name__ == "__main__":
    main()
