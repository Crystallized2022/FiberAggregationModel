import pytest
import numpy as np
import warnings
from fiber_aggregation.util.constant import *
from fiber_aggregation.rheology.microstructure import (relative_viscosity_fibers,
                                                       yield_stress,
                                                       MicrostructureModel)

# ==========================================
# 1. relative_viscosity_fibers tests
# ==========================================

def test_relative_viscosity_zero_effective_fraction():
    assert relative_viscosity_fibers(0.0, aspect_ratio=300.0) == pytest.approx(1.0)
    assert relative_viscosity_fibers(0.02, aspect_ratio=300.0,
                                     free_fiber_fraction=0.0) == pytest.approx(1.0)

def test_relative_viscosity_scalar_and_array():
    r = 300.0
    phi = 0.015

    # Scalar
    visc_scalar = relative_viscosity_fibers(phi, r, free_fiber_fraction=0.8)
    assert visc_scalar > 1.0

    # Array
    fractions = np.array([0.0, 0.5, 0.8, 1.0])
    visc_array = relative_viscosity_fibers(phi, r, free_fiber_fraction=fractions)

    assert isinstance(visc_array, np.ndarray)
    assert visc_array.shape == (4,)
    assert visc_array[0] == pytest.approx(1.0)
    assert visc_array[2] == pytest.approx(visc_scalar)
    assert np.all(np.diff(visc_array) > 0)

# ==========================================
# 2. yield_stress tests
# ==========================================

def test_yield_stress_valid_and_monotonic():
    r = 300.0
    d = 2e-8
    f_att = 3.6e-12

    tau_low = yield_stress(0.005, r, d, f_att)
    tau_high = yield_stress(0.015, r, d, f_att)

    assert tau_low > 0.0
    assert tau_high > tau_low
    assert yield_stress(0.0, r, d, f_att) == pytest.approx(0.0)

def test_yield_stress_singularity_raises():
    r = 300.0
    phi_m_i = COLLOIDAL_GLASS_CONSTANT / r
    with pytest.raises(ValueError):
        yield_stress(phi_m_i, r, 2e-8, 3.6e-12)

    with pytest.raises(ValueError):
        yield_stress(phi_m_i + 0.1, r, 2e-8, 3.6e-12)

# ==========================================
# 3. MicrostructureModel tests
# ==========================================

@pytest.fixture
def model():
    return MicrostructureModel(
        concentration=0.015,
        aspect_ratio=300.0,
        attractive_force=3.6e-12,
        diameter=2e-8,
        correction_factor=0.05
    )

def test_microstructure_non_positive_stress_raises(model):
    with pytest.raises(ValueError):
        model.evaluate(np.array([0.0, 10.0]))
    with pytest.raises(ValueError):
        model.evaluate(np.array([-5.0, 10.0]))

def test_microstructure_physical_bounds(model):
    stress = np.logspace(-2, 4,num=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        phi_i, lam, vol_frac_agg, phi_agg = model.evaluate(stress)

    # Check for no NaN or Inf across 6 orders of magnitude of stress
    for arr in (phi_i, lam, vol_frac_agg, phi_agg):
        assert np.all(np.isfinite(arr))

    # Internal concentration cannot exceed geometric packing limit phi_m_i
    assert np.all(phi_i <= model.phi_m_i)
    assert np.all(np.isfinite(arr))

    # Aggregate volume fraction must stay strictly between 0 and 1
    assert np.all((vol_frac_agg >= 0.0) & (vol_frac_agg <= 1.0))

    # Higher shear stress breaks down aggregates -> lower aggregate volume fraction
    assert np.all(np.diff(vol_frac_agg) <= 0.0)

def test_microstructure_high_stress_exponent_clipping(model, monkeypatch):
    import fiber_aggregation.rheology.microstructure as ms
    monkeypatch.setattr(ms, "WARNING_ON", True)

    # Calcualte stress that guarantees exponent > EXPONENT_LIMIT
    target_exponent = EXPONENT_LIMIT + 50.0
    stress_clip = (target_exponent * model.attractive_force
                   * model.log_r2 / (model.diameter ** 2))

    with pytest.warns(RuntimeWarning):
        phi_i, lam, vol_frac_agg, phi_agg = model.evaluate(np.array([stress_clip]))

    assert np.all(np.isfinite(vol_frac_agg))
    assert vol_frac_agg[0] == pytest.approx(0.0, abs=1e-12)

def test_microstructure_asymptotic_lambda_continuity(model, monkeypatch):
    import fiber_aggregation.rheology.microstructure as ms
    monkeypatch.setattr(ms, "WARNING_ON", True)

    # Calculate stress where exponent stays safely below EXPONENT_LIMIT
    # while pushing alpha small enough that lam > LAMBDA_ASYMPTOTIC_LIMIT
    target_exponent = min(EXPONENT_LIMIT * 0.5, 50.0)
    stress_asymp = (
        target_exponent
        * model.attractive_force
        * model.log_r2
        / (model.diameter ** 2)
    )

    with pytest.warns(RuntimeWarning):
        _, lam, vol_frac_agg, _ = model.evaluate(np.array([stress_asymp]))

    assert lam[0] > LAMBDA_ASYMPTOTIC_LIMIT
    assert vol_frac_agg[0] == pytest.approx(0.5 / lam[0], rel=1e-6)

