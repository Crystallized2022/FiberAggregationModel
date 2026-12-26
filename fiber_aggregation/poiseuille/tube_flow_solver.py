import json
import re
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from fiber_aggregation.util.constant import (
    PHI_M_A,
    INTRINSIC_VISCOSITY,
    VISCOSITY_MAX,
)
from fiber_aggregation.rheology.base_matrix import ViscosityModel
from fiber_aggregation.rheology.microstructure import (
    MicrostructureModel,
    relative_viscosity_fibers,
    yield_stress,
)
from fiber_aggregation.rheology.stress_shear_rate_solver import solve_shear_rate_coupled


def compute_yield_metric(
    concentration: float,
    model_data: dict,
    nozzle_radius: float,
    nozzle_length: float,
    pressure_drop: float,
) -> tuple[float, float, float]:
    """
    Computes:
    - _yield_stress: Suspension yield stress [Pa]
    - pressure_drop_min: Minimum pressure drop required to initiate extrusion (r_Y = R) [Pa]
    - _yield_radius: Plug core yield radius at operating delta_P [m]
    """
    _yield_stress = yield_stress(
        concentration=concentration,
        aspect_ratio=model_data["aspect_ratio_mean"],
        diameter=model_data["diameter_mean_m"],
        attractive_force=model_data["F_A_N"],
    )
    _yield_radius = 2.0 * nozzle_length * _yield_stress / pressure_drop
    pressure_drop_min = 2.0 * nozzle_length * _yield_stress / nozzle_radius
    return _yield_stress, pressure_drop_min, _yield_radius


def solve_pipe_flow_fvm(
    concentration: float,
    model_data: dict,
    matrix_model: ViscosityModel,
    nozzle_radius: float,
    nozzle_length: float,
    pressure_drop: float,
    resolution: int = 1000,
) -> dict:
    """
    Solves 1D axisymmetric pipe flow for a given volume fraction.
    """
    dp_dz = -pressure_drop / nozzle_length
    _yield_stress, pressure_drop_min, _yield_radius = compute_yield_metric(
        concentration=concentration,
        model_data=model_data,
        nozzle_radius=nozzle_radius,
        nozzle_length=nozzle_length,
        pressure_drop=pressure_drop,
    )

    micro_model = MicrostructureModel(
        concentration=concentration,
        aspect_ratio=model_data["aspect_ratio_mean"],
        attractive_force=model_data["F_A_N"],
        diameter=model_data["diameter_mean_m"],
        correction_factor=model_data["kappa"],
    )

    # Adaptively mesh the core and skin structure so that the separation is well-defined,
    # and both of them are represented with at least 1 cell.
    if 0.0 < _yield_radius < nozzle_radius:
        n_plug = max(
            1,
            min(
                round(resolution * (_yield_radius / nozzle_radius)),
                resolution - 1,
            ),
        )
        n_yield = resolution - n_plug
        rf = np.concatenate(
            (
                np.linspace(0.0, _yield_radius, n_plug + 1)[:-1],
                np.linspace(_yield_radius, nozzle_radius, n_yield + 1),
            )
        )
    else:
        rf = np.linspace(0.0, nozzle_radius, resolution + 1)

    # Finite volume discretization
    dr = np.diff(rf)
    r = 0.5 * (rf[:-1] + rf[1:])
    tau_exact = pressure_drop * r / (2.0 * nozzle_length)
    yielded_mask = tau_exact > _yield_stress

    if not np.any(yielded_mask):
        eta_blocked = np.full(resolution, VISCOSITY_MAX)
        return {
            "sample_title": model_data.get("sample_title", "unknown_model"),
            "phi": concentration,
            "r": r,
            "r_norm": r / nozzle_radius,
            "u": np.zeros(resolution),
            "gamma": np.zeros(resolution),
            "gamma_exact": tau_exact / eta_blocked,
            "tau": np.zeros(resolution),
            "tau_exact": tau_exact,
            "eta": eta_blocked,
            "Phi_1": np.ones(resolution),
            "phi_a": np.full(resolution, PHI_M_A),
            "sigma_Y": _yield_stress,
            "delta_P": pressure_drop,
            "delta_P_min": pressure_drop_min,
            "r_Y": _yield_radius,
            "Q": 0.0,
            "extrudable": False,
        }

    # Initializing the microstructure variables
    eta_centers = np.full(resolution, VISCOSITY_MAX)
    phi_1_centers = np.ones(resolution)
    phi_a_centers = np.full(resolution, PHI_M_A)

    # Calculating the microstructure variables
    tau_yield = tau_exact[yielded_mask]
    _, _, phi_1_y, phi_a_y = micro_model.evaluate(tau_yield)

    eta_f_r = relative_viscosity_fibers(
        concentration=concentration,
        aspect_ratio=model_data["aspect_ratio_mean"],
        free_fiber_fraction=1.0 - phi_1_y,
    )
    phi_a_safe = np.minimum(phi_a_y, 0.9999 * PHI_M_A)
    eta_a_r = (1.0 - phi_a_safe / PHI_M_A) ** (-INTRINSIC_VISCOSITY * PHI_M_A)

    # Solve for the stress - shear rate relationship
    gamma_total_y = solve_shear_rate_coupled(
        stress=tau_yield,
        relative_viscosity=eta_f_r * eta_a_r,
        matrix_model=matrix_model,
    )
    eta_raw = tau_yield / np.maximum(gamma_total_y, 1e-16)

    eta_centers[yielded_mask] = np.minimum(eta_raw, VISCOSITY_MAX)
    phi_1_centers[yielded_mask] = phi_1_y
    phi_a_centers[yielded_mask] = phi_a_y

    # Harmonic mean-weighted values for viscosity at cell faces
    eta_faces = np.zeros(resolution + 1)
    eta_faces[0] = eta_centers[0]
    eta_faces[-1] = eta_centers[-1]
    eta_faces[1:-1] = (dr[:-1] + dr[1:]) / (
        dr[:-1] / eta_centers[:-1] + dr[1:] / eta_centers[1:]
    )

    # Assemble and solve the 1D Poiseuille equation
    A = np.zeros((resolution, resolution))
    b = np.zeros(resolution)
    for i in range(resolution):
        rw, re = rf[i], rf[i + 1]
        dr_w = r[i] - r[i - 1] if i > 0 else 0.5 * dr[i]
        dr_e = r[i + 1] - r[i] if i < resolution - 1 else 0.5 * dr[i]

        aW = 0.0 if i == 0 else eta_faces[i] * rw / dr_w
        aE = eta_faces[i + 1] * re / dr_e
        source = dp_dz * (re**2 - rw**2) / 2.0

        if i > 0:
            A[i, i - 1] = -aW
        if i < resolution - 1:
            A[i, i + 1] = -aE
        A[i, i] = aW + aE
        b[i] = -source

    u = np.linalg.solve(A, b)

    # Write the stress
    tau_faces_fvm = np.zeros(resolution + 1)
    tau_faces_fvm[1:-1] = eta_faces[1:-1] * np.abs(np.diff(u) / np.diff(r))
    tau_faces_fvm[-1] = eta_faces[-1] * np.abs((0.0 - u[-1]) / (0.5 * dr[-1]))
    tau_fvm = 0.5 * (tau_faces_fvm[:-1] + tau_faces_fvm[1:])

    # Integrate for the volumetric flow rate
    Q = float(2.0 * np.pi * np.sum(u * r * dr))

    return {
        "sample_title": model_data.get("sample_title", "unknown_model"),
        "phi": concentration,
        "r": r,
        "r_norm": r / nozzle_radius,
        "u": u,
        "gamma": tau_fvm / eta_centers,
        "gamma_exact": tau_exact / eta_centers,
        "tau": tau_fvm,
        "tau_exact": tau_exact,
        "eta": eta_centers,
        "Phi_1": phi_1_centers,
        "phi_a": phi_a_centers,
        "sigma_Y": _yield_stress,
        "delta_P": pressure_drop,
        "delta_P_min": pressure_drop_min,
        "r_Y": _yield_radius,
        "Q": Q,
        "extrudable": True,
    }


def solve_pipe_flow_by_flow_rate(
    concentration: float,
    model_data: dict,
    matrix_model: ViscosityModel,
    nozzle_radius: float,
    nozzle_length: float,
    target_flow_rate: float,
    resolution: int = 1000,
    xtol: float = 1.0,
    max_pressure_drop: float = 1e9,
) -> dict:
    """
    Flow-rate-controlled wrapper around `solve_pipe_flow_fvm` using Brent's method.
    """
    if target_flow_rate <= 0.0:
        raise ValueError("target_flow_rate must be strictly positive.")

    _, pressure_drop_min, _ = compute_yield_metric(
        concentration=concentration,
        model_data=model_data,
        nozzle_radius=nozzle_radius,
        nozzle_length=nozzle_length,
        pressure_drop=1.0,
    )

    a = max(pressure_drop_min, 1.0)
    b = max(a * 2.0, 1e4)

    def objective(dP: float) -> float:
        res = solve_pipe_flow_fvm(
            concentration=concentration,
            model_data=model_data,
            matrix_model=matrix_model,
            nozzle_radius=nozzle_radius,
            nozzle_length=nozzle_length,
            pressure_drop=dP,
            resolution=resolution,
        )
        return res["Q"] - target_flow_rate

    while objective(b) < 0.0:
        a = b
        b *= 2.0
        if b > max_pressure_drop:
            raise RuntimeError(
                f"Target flow rate {target_flow_rate:.3e} m^3/s could not be reached "
                f"below max_pressure_drop={max_pressure_drop:.3e} Pa."
            )

    dP_sol = float(brentq(objective, a=a, b=b, xtol=xtol))

    return solve_pipe_flow_fvm(
        concentration=concentration,
        model_data=model_data,
        matrix_model=matrix_model,
        nozzle_radius=nozzle_radius,
        nozzle_length=nozzle_length,
        pressure_drop=dP_sol,
        resolution=resolution,
    )


def export_flow_results(flow_result: dict, output_path: str | Path) -> Path:
    """Export Poiseuille flow initial conditions (including Phi_1 and phi_a) to JSON."""
    out = Path(output_path)

    # If a directory is passed, automatically name the JSON file using sample_title
    if out.suffix.lower() != ".json":
        safe_title = re.sub(
            r'[<>:"/\\|?*\s]+',
            "_",
            flow_result.get("sample_title", "flow_result").strip(),
        ).strip("_")
        out = out / f"{safe_title}.json"

    out.parent.mkdir(parents=True, exist_ok=True)

    export_keys = (
        "sample_title",
        "phi",
        "r",
        "r_norm",
        "u",
        "gamma",
        "tau",
        "eta",
        "Phi_1",
        "phi_a",
        "sigma_Y",
        "delta_P",
        "delta_P_min",
        "r_Y",
        "Q",
        "extrudable",
    )

    payload = {
        k: flow_result[k].tolist()
        if isinstance(flow_result[k], np.ndarray)
        else flow_result[k]
        for k in export_keys
        if k in flow_result
    }

    with open(out, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    return out
