import time
import numpy as np
from scipy.optimize import differential_evolution, least_squares
from fiber_aggregation.util.sample import Sample
from fiber_aggregation.rheology.stress_shear_rate_solver import (calculate_stress_response,
                                                                 interpolate_viscosity)
from fiber_aggregation.util.constant import PENALTY, TOL, DEFAULT_BOUNDS

def fit_sample(sample: Sample,
               de_max_iter: int = 50,
               de_pop_size: int = 10,
               random_seed: int = 42,
               ohl_gleissle: bool = True,
               ) -> dict:
    """
    Fit the experimental data using Differential Evolution and Trust Region Reflective
    """
    lower, upper = DEFAULT_BOUNDS[:, 0], DEFAULT_BOUNDS[:, 1]
    n_total_pts = sum(len(shear_rate) for shear_rate, _ in sample.data.values())
    def unpack_params(theta):
        return 10.0 ** theta[0], 10 ** theta[1]
    def residual(theta):
        _attractive_force, _correction_factor = unpack_params(theta)
        sample.attractive_force = _attractive_force
        sample.correction_factor = _correction_factor
        residuals = []
        try:
            for concentration, (shear_rate_exp, viscosity_exp) in sample.data.items():
                shear_rate_grid, stress_grid, _ = calculate_stress_response(
                    concentration,
                    sample,
                    ohl_gleissle=ohl_gleissle,
                )
                viscosity_pred = interpolate_viscosity(shear_rate_exp,
                                                       shear_rate_grid,
                                                       stress_grid)
                if (np.any(~np.isfinite(viscosity_pred))
                    or np.any(viscosity_pred <= 0)
                    or np.any(~np.isfinite(viscosity_exp))
                    or np.any(viscosity_exp <= 0)
                ):
                    return np.full(n_total_pts, PENALTY)
                residuals.append(np.log10(viscosity_pred) - np.log10(viscosity_exp))
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            OverflowError,
        ) as error:
            print(
                f"\nModel failure | "
                f"Sample={sample.title} | "
                f"FA={_attractive_force:.4e} | "
                f"kappa={_correction_factor:.4e}"
            )
            print(f"Reason: {type(error).__name__}: {error}")
            return np.full(n_total_pts, PENALTY)
        return np.concatenate(residuals)

    # Differential evolution
    t0 = time.perf_counter()
    de_res = differential_evolution(
        lambda theta: float(np.dot(r := residual(theta), r)),
        bounds=DEFAULT_BOUNDS,
        strategy="best1bin",
        maxiter=de_max_iter,
        popsize=de_pop_size,
        tol=1e-4,
        seed=random_seed,
        polish=False,
        updating="immediate"
    )
    de_time = time.perf_counter() - t0

    # Least squares refinement
    x0 = np.clip(de_res.x, lower + 1e-7, upper - 1e-7)
    t0 = time.perf_counter()
    opt_res = least_squares(
        residual,
        x0=x0,
        bounds=(lower, upper),
        method="trf",
        diff_step=1e-4,
        x_scale="jac",
        ftol=TOL,
        xtol=TOL,
        gtol=TOL,
        max_nfev=1000,
    )
    ls_time = time.perf_counter() - t0

    # Uncertainty and metrics
    rss = float(np.dot(opt_res.fun, opt_res.fun))
    dof = max(1, len(opt_res.fun) - len(opt_res.x))
    rmse_log10 = float(np.sqrt(rss / len(opt_res.fun)))
    pct_err_upper = float((10.0 ** rmse_log10 - 1.0) * 100.0)
    pct_err_lower = float((10.0 ** (-rmse_log10) - 1.0) * 100.0)
    try:
        jac = opt_res.jac
        covariance = (rss / dof) * np.linalg.inv(jac.T @ jac)
        std_err_theta = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    except np.linalg.LinAlgError:
        std_err_theta = np.full_like(opt_res.x, np.nan)

    # Store optimal parameters
    attractive_force, correction_factor = 10.0 ** opt_res.x
    sample.attractive_force = float(attractive_force)
    sample.correction_factor = float(correction_factor)

    return {
        "attractive_force": sample.attractive_force,
        "correction_factor": sample.correction_factor,
        "de_params": tuple(10.0 ** de_res.x),
        "std_err_theta": std_err_theta,
        "p_names": ["attractive_force", "correction_factor"],
        "rmse": rmse_log10,
        "pct_error_bounds": (pct_err_lower, pct_err_upper),
        "optimizer": opt_res,
        "de_nfev": de_res.nfev,
        "de_time": de_time,
        "ls_time": ls_time,
        "at_lower_bound": np.isclose(opt_res.x, lower, atol=1e-3),
        "at_upper_bound": np.isclose(opt_res.x, upper, atol=1e-3),
    }