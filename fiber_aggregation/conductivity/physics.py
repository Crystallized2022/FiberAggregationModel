from functools import lru_cache
import warnings
import numpy as np
from scipy.optimize import minimize_scalar
from fiber_aggregation.util.constant import (ELEMENTARY_CHARGE,
                                             ELECTRON_MASS,
                                             EV_TO_JOULES,
                                             PLANCK_CONSTANT)
from fiber_aggregation.util.sample import ConductivitySample
from util.constant import WARNING_ON, error_positive_finite_float

# 5-point Gauss-Legendre quadrature nodes and weights mapped to [0, 1]
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(5)
_QUAD_POINTS_UNIT = 0.5 * (_GAUSS_NODES + 1.0)
_QUAD_WEIGHTS_UNIT = 0.5 * _GAUSS_WEIGHTS

_MIN_CROSSING_SIN_THETA = 1e-3
_MIN_COMPRESSED_DIAMETER_RATIO = 0.2
_MIN_TRANSMISSION_PROB = 1e-30

@lru_cache(maxsize=200000)
def _solve_junction_deformation_cached(
        center_dist_nm: float,
        cnt_diameter_nm: float,
        wall_spring_constant: float,
        lj_well_depth: float,
        lj_zero_crossing_nm: float,
        vdw_equilibrium_gap_nm: float,
        vdw_min_gap_nm: float,
) -> tuple[float, float, float]:
    """
    Minimize total elastic + van der Waals energy to find deformed diameter and gap.
    """
    if center_dist_nm >= cnt_diameter_nm + vdw_equilibrium_gap_nm:
        return cnt_diameter_nm, vdw_equilibrium_gap_nm, 0.0

    def total_junction_energy(surface_gap_nm: float) -> float:
        _compressed_diameter_nm = 0.5 * (center_dist_nm - surface_gap_nm + cnt_diameter_nm)
        elastic_wall_energy = (0.5 * wall_spring_constant
                               * (cnt_diameter_nm - _compressed_diameter_nm) ** 2)
        sigma_over_gap = lj_zero_crossing_nm / surface_gap_nm
        vdw_lj_energy = 4.0 * lj_well_depth * (sigma_over_gap**12 - sigma_over_gap**6)
        return 2.0 * elastic_wall_energy + vdw_lj_energy

    opt_result = minimize_scalar(
        total_junction_energy,
        bounds=(vdw_min_gap_nm, vdw_equilibrium_gap_nm),
        method="bounded",
        options={"xatol": 1e-8}
    )
    if not opt_result.success:
        raise RuntimeError("Junction deformation energy minimization failed to converge.")

    equilibrium_gap_nm = float(opt_result.x)
    raw_compressed_diameter_nm = 0.5 * (center_dist_nm - equilibrium_gap_nm + cnt_diameter_nm)
    min_allowed_diameter_nm = _MIN_COMPRESSED_DIAMETER_RATIO * cnt_diameter_nm

    if raw_compressed_diameter_nm < min_allowed_diameter_nm and WARNING_ON:
        warnings.warn(
            f"Extreme CNT overlap detected (center_dist={center_dist_nm:.4f} nm, "
            f"D={cnt_diameter_nm:.4f} nm); clamping compressed diameter to "
            f"{_MIN_COMPRESSED_DIAMETER_RATIO:.0%} of nominal diameter.",
            RuntimeWarning,
        )
        compressed_diameter_nm = min_allowed_diameter_nm
    else:
        compressed_diameter_nm = raw_compressed_diameter_nm

    radial_strain = 1.0 - (compressed_diameter_nm / cnt_diameter_nm)
    return compressed_diameter_nm, equilibrium_gap_nm, radial_strain

def solve_junction_deformation(center_dist_m: float,
                               sample: ConductivitySample
                               ) -> tuple[float, float, float]:
    """
    Return (compressed_diameter_nm, surface_gap_nm, radial_strain) via quantized cache.
    """
    quantized_dist_nm = round(float(center_dist_m * 1e9), 4)
    return _solve_junction_deformation_cached(
        quantized_dist_nm,
        round(sample.d_mean * 1e9, 6),
        sample.wall_spring_constant,
        sample.lj_well_depth,
        sample.lj_zero_crossing_nm,
        round(sample.vdw_equilibrium_gap_m * 1e9, 6),
        round(sample.vdw_min_gap_m * 1e9, 6),
    )

def _wkb_decay_length_m(barrier_height_eV: float) -> float:
    error_positive_finite_float(barrier_height_eV)
    return PLANCK_CONSTANT / np.sqrt(
        8.0 * ELECTRON_MASS * barrier_height_eV * EV_TO_JOULES)

def compute_junction_resistances(center_dist_m: float,
                                 crossing_angle_rad: float,
                                 sample: ConductivitySample,
                                 ) -> tuple[float, float]:
    """
    Compute (contact_resistance_ohm, single_tube_deformation_resistance_ohm)
    for two CNTs at center-to-center distance `center_dist_m` and crossing angle `crossing_angle_rad`.
    """
    cnt_diameter_m = sample.d_mean
    vdw_gap_m = sample.vdw_equilibrium_gap_m

    if center_dist_m > cnt_diameter_m + sample.tunneling_cutoff_m:
        return np.inf, 0.0

    _, equilibrium_gap_nm, radial_strain = solve_junction_deformation(center_dist_m, sample)
    equilibrium_gap_m = equilibrium_gap_nm * 1e-9

    # 3-regime WKB tunneling transmission probability (Gong et al. 2014)
    if center_dist_m <= cnt_diameter_m + vdw_gap_m:
        effective_cnt_wf_eV = sample.cnt_work_function_eV + sample.work_function_deformation_rate_eV * radial_strain
        if effective_cnt_wf_eV <= 0.0:
            return np.inf, 0.0
        decay_length_m = _wkb_decay_length_m(effective_cnt_wf_eV)
        transmission_prob = np.exp(-equilibrium_gap_m / decay_length_m)
    elif center_dist_m <= cnt_diameter_m + 2.0 * vdw_gap_m:
        decay_length_m = _wkb_decay_length_m(sample.cnt_work_function_eV)
        surface_gap_m = center_dist_m - cnt_diameter_m
        transmission_prob = np.exp(-surface_gap_m / decay_length_m)
    else:
        polymer_barrier_eV = sample.cnt_work_function_eV - sample.polymer_barrier_offset_eV
        if polymer_barrier_eV <= 0.0:
            return np.inf, 0.0
        cnt_decay_length_m = _wkb_decay_length_m(sample.cnt_work_function_eV)
        polymer_decay_length_m = _wkb_decay_length_m(polymer_barrier_eV)
        polymer_thickness_m = center_dist_m - cnt_diameter_m - 2.0 * vdw_gap_m
        transmission_prob = np.exp(
            -(polymer_thickness_m / polymer_decay_length_m)
            - (2.0 * vdw_gap_m / cnt_decay_length_m)
        )

    # Landauer-Buttiker quantum contact resistance
    quantum_conductance_unit = (2.0 * ELEMENTARY_CHARGE ** 2) / PLANCK_CONSTANT
    contact_resistance_ohm = 1.0 / (
            quantum_conductance_unit * sample.conduction_channels * max(float(transmission_prob),
                                                                        _MIN_TRANSMISSION_PROB)
    )

    # Single-parameter polymer-sheath contact resistivity at both contacting CNT surfaces
    if sample.interface_resistivity_ohm_m2 > 0.0:
        cnt_area_m2 = np.pi * (0.5 * cnt_diameter_m) ** 2
        contact_resistance_ohm += (2.0 * sample.interface_resistivity_ohm_m2) / cnt_area_m2

    # Excess intrinsic resistance along a single CNT due to radial flattening
    if radial_strain > 0.0:
        sin_crossing_angle = max(abs(float(np.sin(crossing_angle_rad))), _MIN_CROSSING_SIN_THETA)
        half_deformed_length_m = (
                np.sqrt(max(0.0, (cnt_diameter_m + vdw_gap_m) ** 2 - center_dist_m ** 2))
                / sin_crossing_angle
        )
        axial_resistance_per_length = 4.0 / (
                np.pi * sample.intrinsic_conductivity_S_m * (cnt_diameter_m ** 2)
        )

        quad_integral = 0.0
        for unit_node, unit_weight in zip(_QUAD_POINTS_UNIT, _QUAD_WEIGHTS_UNIT):
            axial_offset_m = unit_node * half_deformed_length_m
            local_center_dist_m = np.sqrt(center_dist_m ** 2 + (axial_offset_m * sin_crossing_angle) ** 2)
            _, _, local_strain = solve_junction_deformation(local_center_dist_m, sample)
            if local_strain > 0.0:
                strain_penalty = np.exp(sample.conductivity_deformation_rate * local_strain) / (
                            (1.0 - local_strain) ** 2) - 1.0
                quad_integral += unit_weight * strain_penalty

        single_tube_deformation_resistance_ohm = 2.0 * axial_resistance_per_length * (
                    quad_integral * half_deformed_length_m)
    else:
        single_tube_deformation_resistance_ohm = 0.0

    if not np.isfinite(contact_resistance_ohm) or contact_resistance_ohm <= 0.0:
        return np.inf, 0.0

    return float(contact_resistance_ohm), float(single_tube_deformation_resistance_ohm)