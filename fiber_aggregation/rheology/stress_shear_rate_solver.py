"""
stress_shear_rate_solver.py
=====


"""
import numpy as np
from fiber_aggregation.util.sample import Sample
from fiber_aggregation.util.constant import (NUM_STRESS_POINTS,
                                             PHI_M_A,
                                             INTRINSIC_VISCOSITY,
                                             EXPONENT_LIMIT,
                                             STRESS_MIN,
                                             HALF_WIDTH,
                                             MAX_ITERATION,
                                             TOL,
                                             error_nonnegative_finite_array,
                                             error_finite_array,
                                             error_finite_float,
                                             error_positive_finite_array)
from fiber_aggregation.rheology.microstructure import (relative_viscosity_fibers,
                                                       yield_stress,
                                                       MicrostructureModel)
from fiber_aggregation.rheology.base_matrix import ViscosityModel
from scipy.optimize import brentq

# ==========================================
# 1. Stress - shear rate coupled equation
# ==========================================


def solve_shear_rate_coupled(stress: np.ndarray,
                             relative_viscosity: np.ndarray,
                             matrix_model: ViscosityModel,
                             ohl_gleissle: bool = True,
                             ) -> np.ndarray:
    r"""
    Solve the constitutive equation for total shear rate:

    - ``ohl_gleissle=True`` (shifted):

      .. math::
          \tau = \eta_{\mathrm{matrix}}(\dot{\gamma}_{\mathrm{matrix}}) \, \dot{\gamma}_{\mathrm{matrix}}, \quad \dot{\gamma}_{\mathrm{total}} = \frac{\dot{\gamma}_{\mathrm{matrix}}}{\eta_r}

    - ``ohl_gleissle=False`` (unshifted):

      .. math::
          \tau = \eta_{\mathrm{matrix}}(\dot{\gamma}_{\mathrm{total}}) \, \eta_r \, \dot{\gamma}_{\mathrm{total}}

    Works with any monotonic generalized Newtonian viscosity model.
    """

    stress, relative_viscosity = np.broadcast_arrays(
        np.asarray(stress, dtype=np.float64),
        np.asarray(relative_viscosity, dtype=np.float64),
    )
    error_nonnegative_finite_array(stress)
    error_positive_finite_array(relative_viscosity)

    shear_rate_total = np.zeros_like(stress)
    mask = stress > 0
    if not np.any(mask):
        return shear_rate_total

    tau = stress[mask]
    eta_r = relative_viscosity[mask]
    log_tau = np.log(tau)
    log_eta_r = np.log(eta_r)

    # Constitutive equation in logarithmic space:
    # - Shifted (x = log(gamma_matrix)):
    #     log(eta_matrix(x)) + x - log(tau) = 0
    # - Unshifted (x = log(gamma_total)):
    #     log(eta_matrix(x)) + log(eta_r) + x - log(tau) = 0
    def residual(log_shear_rate_total, log_stress):
        log_gamma_eval = (
            log_shear_rate_total + log_eta_r
            if ohl_gleissle
            else log_shear_rate_total
        )
        log_viscosity = np.asarray(
            matrix_model.log_viscosity_model(log_gamma_eval),
            dtype=np.float64,
        )
        error_finite_array(log_viscosity)
        return log_viscosity + log_eta_r + log_shear_rate_total - log_stress

    # Initial estimate of total shear rate using the matrix viscosity at 1/s
    log_eta_ref = float(matrix_model.log_viscosity_model(np.array([0.0]))[0])
    error_finite_float(log_eta_ref)
    center = log_tau - log_eta_ref - log_eta_r
    lo = center - HALF_WIDTH
    hi = center + HALF_WIDTH

    # Find brackets
    for _ in range(MAX_ITERATION):
        f_lo = residual(lo, log_tau)
        f_hi = residual(hi, log_tau)
        expand_lo = f_lo > 0
        expand_hi = f_hi < 0
        if not np.any(expand_lo | expand_hi):
            break
        lo = np.where(expand_lo, lo - HALF_WIDTH, lo)
        hi = np.where(expand_hi, hi + HALF_WIDTH, hi)
    else:
        raise RuntimeError("Could not bracket the constitutive equation.")

    # Vectorized bisection
    for _ in range(MAX_ITERATION):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid, log_tau)
        positive = f_mid > 0
        hi = np.where(positive, mid, hi)
        lo = np.where(positive, lo, mid)
        if np.max(np.abs(hi - lo)) < TOL:
            break

    log_shear_rate_total = 0.5 * (lo + hi)
    shear_rate_total[mask] = np.exp(
        np.clip(log_shear_rate_total, -EXPONENT_LIMIT, EXPONENT_LIMIT)
    )
    return shear_rate_total

# ==========================================
# 2. Stress response to microstructure
# ==========================================
def calculate_stress_response(concentration: float,
                              sample: Sample,
                              n_points: int = NUM_STRESS_POINTS,
                              ohl_gleissle: bool = True,
                              ):
    """
    Calculates the microstructure from given stress range
    """
    if sample.matrix_rheology is None:
        raise RuntimeError("Matrix rheology has not been set.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    aspect_ratio = sample.aspect_ratio_mean
    diameter = sample.d_mean
    matrix_model = sample.matrix_rheology.model
    shear_rate_min = sample.shear_rate_min
    shear_rate_max = sample.shear_rate_max
    phi_m_a = PHI_M_A
    shear_rate_low = 0.0
    shear_rate_high = 0.0

    tau_y = yield_stress(
        concentration=concentration,
        aspect_ratio=aspect_ratio,
        diameter=diameter,
        attractive_force=sample.attractive_force,
    )
    model = MicrostructureModel(
        concentration=concentration,
        aspect_ratio=aspect_ratio,
        correction_factor=sample.correction_factor,
        attractive_force=sample.attractive_force,
        diameter=diameter,
    )

    # Jamming stress floor (where phi_a == PHI_M_A)
    def phi_a_scalar(stress: float) -> float:
        return float(model.evaluate(np.array([stress]))[3][0])

    hi_stress = max(tau_y * 10.0, 1e-6)
    for _ in range(MAX_ITERATION):
        if phi_a_scalar(hi_stress) < phi_m_a:
            break
        hi_stress *= 10.0
    else:
        raise RuntimeError("Could not find upper jamming bracket.")

    log_lo = np.log(hi_stress * 1e-12)
    log_hi = np.log(hi_stress)
    stress_floor = 0.0
    if phi_a_scalar(float(np.exp(log_lo))) > phi_m_a:
        log_jam = brentq(
            lambda ls: phi_a_scalar(float(np.exp(ls))) - phi_m_a,
            log_lo,
            log_hi,
            xtol=TOL,
            rtol=TOL,
        )
        stress_floor = float(np.exp(log_jam))

    # Initial stress bounds
    visc_bounds = matrix_model.viscosity_model(np.array([shear_rate_min, shear_rate_max]))
    error_positive_finite_array(visc_bounds)
    min_step = 2.0 * np.spacing(stress_floor)
    delta_min = max(stress_floor * 1e-6, min_step, STRESS_MIN)
    stress_min = max(visc_bounds[0] * shear_rate_min, STRESS_MIN)
    stress_max = max(stress_floor * 10.0, visc_bounds[1] * shear_rate_max * 10.0)

    def calculate_at_stress(_stress_values: np.ndarray):
        _, _, volume_fraction_aggregate, concentration_aggregate = model.evaluate(_stress_values)
        valid = (
            np.isfinite(concentration_aggregate)
            & (concentration_aggregate < phi_m_a)
            & np.isfinite(volume_fraction_aggregate)
        )
        if np.count_nonzero(valid) < 2:
            raise ValueError("Insufficient valid stress points.")

        _stress_valid = _stress_values[valid]
        viscosity_r_f = relative_viscosity_fibers(
            concentration=concentration,
            aspect_ratio=aspect_ratio,
            free_fiber_fraction=1.0 - volume_fraction_aggregate[valid],
        )
        viscosity_r_a = (1.0 - concentration_aggregate[valid] / phi_m_a) ** (-INTRINSIC_VISCOSITY * phi_m_a)
        shear_rate = solve_shear_rate_coupled(
            stress=_stress_valid,
            relative_viscosity=viscosity_r_f * viscosity_r_a,
            matrix_model=matrix_model,
            ohl_gleissle=ohl_gleissle
        )
        return _stress_valid, shear_rate

    # Adaptively expand stress range to cover [shear_rate_min, shear_rate_max]
    for _ in range(MAX_ITERATION):
        if stress_floor > 0:
            delta_max = max(stress_max - stress_floor, delta_min * 10.0)
            stress_values = stress_floor + np.geomspace(delta_min, delta_max, n_points) #???
        else:
            stress_values = np.geomspace(stress_min, stress_max, n_points)

        stress_valid, shear_rate_value = calculate_at_stress(stress_values)
        shear_rate_low, shear_rate_high = np.min(shear_rate_value), np.max(shear_rate_value)

        if shear_rate_low <= shear_rate_min and shear_rate_high >= shear_rate_max:
            break
        if shear_rate_low > shear_rate_min:
            if stress_floor > 0:
                if delta_min <= min_step:
                    raise RuntimeError("Stress floor exceeds minimum shear-rate limit.")
                delta_min = max(delta_min * 0.01, min_step)
            else:
                stress_min = max(stress_min * 0.01, STRESS_MIN)

        if shear_rate_high < shear_rate_max:
            stress_max *= 10.0
    else:
        raise RuntimeError(
            f"Could not construct stress grid covering {shear_rate_min:.4e} - {shear_rate_max:.4e} 1/s. "
            f"Actual range: {shear_rate_low:.4e} - {shear_rate_high:.4e}."
        )

    order = np.argsort(shear_rate_value)
    return shear_rate_value[order], stress_valid[order], tau_y

# ==========================================
# 3. Viscosity interpolation
# ==========================================
def interpolate_viscosity(shear_rate_query: np.ndarray,
                          shear_rate_grid: np.ndarray,
                          stress_grid: np.ndarray,
                          ):
    """
    Interpolate the viscosity from calculated ones.
    """
    query = np.asarray(shear_rate_query, dtype=np.float64)
    if np.any(~np.isfinite(query)) or np.any(query <= 0):
        raise ValueError("Shear rates must be finite and positive.")
    if np.min(query) < shear_rate_grid[0] or np.max(query) > shear_rate_grid[-1]:
        raise RuntimeError(
            "Interpolation outside calculated model domain. "
            f"Query: {query.min():.6e} - "
            f"{query.max():.6e}; "
            f"Grid: {shear_rate_grid[0]:.6e} - "
            f"{shear_rate_grid[-1]:.6e}."
        )
    log_stress = np.interp(
        np.log(query),
        np.log(shear_rate_grid),
        np.log(stress_grid),
    )
    return np.exp(log_stress) / query


# ==========================================
# 4. Return predicted viscosity
# ==========================================

def predict_viscosity(shear_rate: np.ndarray,
                      concentration: float,
                      sample: Sample,
                      ohl_gleissle: bool = True,
                      ) -> np.ndarray:
    gamma_grid, stress_grid, _ = calculate_stress_response(concentration,
                                                           sample,
                                                           ohl_gleissle=ohl_gleissle)
    return interpolate_viscosity(shear_rate, gamma_grid, stress_grid)