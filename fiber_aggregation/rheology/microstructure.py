"""

microstructure.py
=====

Implements the microstructural model detailed in Bounoua et al.

"""

import numpy as np
from fiber_aggregation.util.constant import (C_CONST,
                                             EXPONENT_LIMIT,
                                             LAMBDA_ASYMPTOTIC_LIMIT,
                                             WARNING_ON,
                                             error_positive_finite_array,
                                             COLLOIDAL_GLASS_CONSTANT)
import warnings


# ==========================================
# 1. Fiber relative viscosity
# ==========================================

def relative_viscosity_fibers(concentration: float,
                              aspect_ratio: float,
                              free_fiber_fraction: float | np.ndarray = 1.0
                              ) -> np.ndarray:
    r"""
    Implement the relative viscosity for fibers in a solvent.
    The equation for this is ridiculously long:

    .. math::
        \eta_f^r = 1 + 2(\varphi\Phi_2) + \frac{2}{3}c(\varphi\Phi_2)\frac{r\ln^{1/2}(r)f^{\mathrm{II}}}{\ln(2r)} + \frac{8}{\pi}c(\varphi\Phi_2)^2\left(1 + \frac{d}{h_H}\right)r\ln^{1/2}(r)

    where:

    .. math::
        f^{\mathrm{II}} = \frac{1 + 0.64\varepsilon}{1 - 1.5\varepsilon}, \quad \varepsilon = \frac{1}{\ln(2r)}, \quad c \approx 0.254
    """

    log_r = np.log(aspect_ratio)
    log_r2 = np.log(2.0 * aspect_ratio)

    epsilon = 1.0 / log_r2
    form_factor = (1.0 + 0.64 * epsilon) / (1.0 - 1.5 * epsilon)
    vf_eff = concentration * free_fiber_fraction
    term_1 = 1.0 + 2.0 * vf_eff
    term_2 = (2.0 / 3.0) * C_CONST * vf_eff * aspect_ratio * np.sqrt(log_r) * form_factor / log_r2
    def hydrodynamic_closure():
        return 0.6
    term_3 = (8.0 / np.pi) * C_CONST * vf_eff ** 2 * (1.0 + 1.0 / hydrodynamic_closure()) * aspect_ratio * np.sqrt(log_r)
    return term_1 + term_2 + term_3

# ==========================================
# 2. Yield stress
# ==========================================
def yield_stress(concentration: float,
                 aspect_ratio: float,
                 diameter: float,
                 attractive_force: float
                 ) -> float:
    r"""
    Implement the yield stress for the aggregated fiber suspension.

    .. math::
        \sigma_Y = \frac{\varphi^2}{1 - (\varphi / \varphi_{m,i})^2} \frac{32 F_A r}{5\pi^2 d^2}

    where:
    
    .. math::
        \varphi_{m,i} = \frac{5.4}{r}
    """
    phi_m_i = COLLOIDAL_GLASS_CONSTANT / aspect_ratio        # Maximum internal concentration
    if concentration >= phi_m_i:
        raise ValueError(f"Internal concentration reach maximum value: "
                         f"phi={concentration:.6e} >= "
                         f"phi_m_i={phi_m_i:.6e}.")
    prefactor = (
        32.0 * attractive_force * aspect_ratio
        / (5.0 * np.pi ** 2 * diameter**2)
    )
    denominator = 1.0 - (concentration / phi_m_i)**2
    return float(concentration**2 * prefactor / denominator)

# ==========================================
# 3. Microstructure model
# ==========================================

class MicrostructureModel:
    """
    Precomputes geometric constants and microstructure equations.
    """
    def __init__(self,
                 concentration: float,
                 aspect_ratio: float,
                 attractive_force: float,
                 diameter: float,
                 correction_factor: float):
        self.phi = concentration
        self.r = aspect_ratio
        self.kappa = correction_factor
        self.attractive_force = attractive_force
        self.diameter = diameter

        self.phi_m_i = COLLOIDAL_GLASS_CONSTANT / aspect_ratio
        self.log_r = np.log(aspect_ratio)
        self.log_r2 = np.log(2.0 * aspect_ratio)

        self.inv_log_r2 = 1.0 / self.log_r2

        self.microstructure_constant = 32.0 * aspect_ratio / (5.0 * np.pi**2)
        self.inv_phi_m_i_sq = 1.0 / self.phi_m_i**2

    def evaluate(self,
                 stress: np.ndarray
                 ) -> tuple:
        """
        Evaluates the fiber-aggregate population at steady state.
        """
        stress = np.asarray(stress, dtype=np.float64)
        error_positive_finite_array(stress)
        aggregation_parameter = self.attractive_force / (stress * self.diameter**2)
        exponent = self.inv_log_r2 / aggregation_parameter
        if np.any(exponent > EXPONENT_LIMIT) and WARNING_ON:
            warnings.warn("Clipping applied to prevent numerical underflow "
                          "in the exponential calculation", RuntimeWarning)
        alpha = np.exp(-np.minimum(exponent, EXPONENT_LIMIT))
        inv_phi_i_sq = (
            self.microstructure_constant
            * aggregation_parameter
            + self.inv_phi_m_i_sq
        )
        concentration_internal = 1.0 / np.sqrt(inv_phi_i_sq)
        numerator = self.kappa * np.maximum(0.0, 1.0 - self.phi/concentration_internal)
        denominator = 2.0 * alpha * self.phi * self.log_r
        lam = numerator / denominator
        volume_fraction_aggregate = np.empty_like(lam)
        large = lam > LAMBDA_ASYMPTOTIC_LIMIT
        if np.any(large) and WARNING_ON:
            warnings.warn(f"Asymptotic approximation applied to {np.count_nonzero(large)} "
                          f"values where lambda > {LAMBDA_ASYMPTOTIC_LIMIT:.1e}.",
                          RuntimeWarning)
        volume_fraction_aggregate[large] = 0.5 / lam[large]
        lam_small = lam[~large]
        volume_fraction_aggregate[~large] = 1.0 / (1.0 + lam_small
                                                   + np.sqrt(lam_small * (lam_small + 2.0)))
        concentration_aggregate = self.phi * volume_fraction_aggregate / concentration_internal
        return (
            concentration_internal,
            lam,
            volume_fraction_aggregate,
            concentration_aggregate
        )
