import pytest
import numpy as np
from types import SimpleNamespace

from fiber_aggregation.rheology.base_matrix import NewtonianModel, PowerLawModel
from fiber_aggregation.rheology.stress_shear_rate_solver import (
    solve_shear_rate_coupled,
    calculate_stress_response,
    interpolate_viscosity,
    predict_viscosity,
)


# ==========================================
# Fixtures
# ==========================================

@pytest.fixture
def mock_sample():
    """Minimal Sample-like object with calibrated Newtonian matrix rheology."""
    matrix_model = NewtonianModel(zero_shear_rate=10.0)

    return SimpleNamespace(
        aspect_ratio_mean=300.0,
        d_mean=2e-8,
        attractive_force=3.6e-12,
        correction_factor=0.05,
        shear_rate_min=1e-2,
        shear_rate_max=1e3,
        matrix_rheology=SimpleNamespace(model=matrix_model),
    )


# ==========================================
# 1. solve_shear_rate_coupled tests
# ==========================================

def test_solve_shear_rate_newtonian_analytical():
    eta_0 = 12.5
    model = NewtonianModel(zero_shear_rate=eta_0)

    stress = np.array([0.0, 10.0, 100.0, 1000.0])
    rel_visc = np.array([2.0, 2.0, 5.0, 10.0])

    gamma = solve_shear_rate_coupled(stress, rel_visc, model)
    expected = stress / (eta_0 * rel_visc)
    np.testing.assert_allclose(gamma, expected, rtol=1e-10)


def test_solve_shear_rate_power_law():
    # tau = K * gamma_m^n  =>  gamma_m = (tau / K)^(1/n)
    K, n = 50.0, 0.4
    model = PowerLawModel(consistency=K, shear_thinning_index=n)

    stress = np.array([10.0, 100.0, 500.0])
    rel_visc = np.array([1.5, 2.0, 3.0])

    gamma = solve_shear_rate_coupled(stress, rel_visc, model)
    expected = ((stress / K) ** (1.0 / n)) / rel_visc
    np.testing.assert_allclose(gamma, expected, rtol=1e-9)


def test_solve_shear_rate_invalid_inputs():
    model = NewtonianModel(zero_shear_rate=10.0)
    with pytest.raises(ValueError, match="non-negative"):
        solve_shear_rate_coupled(np.array([-1.0, 10.0]), np.array([1.0, 1.0]), model)

    with pytest.raises(ValueError, match="positive"):
        solve_shear_rate_coupled(np.array([10.0]), np.array([0.0]), model)


# ==========================================
# 2. calculate_stress_response tests
# ==========================================

def test_calculate_stress_response_missing_matrix_raises(mock_sample):
    mock_sample.matrix_rheology = None
    with pytest.raises(RuntimeError, match="Matrix rheology has not been set"):
        calculate_stress_response(0.01, mock_sample)


def test_calculate_stress_response_invalid_n_points(mock_sample):
    with pytest.raises(ValueError, match="n_points must be at least 2"):
        calculate_stress_response(0.01, mock_sample, n_points=1)


def test_calculate_stress_response_dilute_and_jammed(mock_sample):
    # Dilute regime (no jamming floor) vs concentrated regime (jamming floor active)
    for phi in (0.002, 0.014):
        gamma, stress, tau_y = calculate_stress_response(phi, mock_sample, n_points=100)

        assert tau_y > 0.0
        assert len(gamma) == len(stress)
        assert np.all(np.diff(gamma) > 0)  # Strictly sorted
        assert gamma[0] <= mock_sample.shear_rate_min
        assert gamma[-1] >= mock_sample.shear_rate_max
        assert np.all(stress > tau_y)


# ==========================================
# 3. interpolate_viscosity & predict_viscosity
# ==========================================

def test_interpolate_viscosity_exact_power_law():
    # On an exact power-law grid, log-log interpolation has zero error
    gamma_grid = np.geomspace(1e-2, 1e3, 20)
    stress_grid = 25.0 * (gamma_grid ** 0.6)

    query = np.array([0.05, 1.0, 50.0])
    eta = interpolate_viscosity(query, gamma_grid, stress_grid)
    expected = 25.0 * (query ** (0.6 - 1.0))
    np.testing.assert_allclose(eta, expected, rtol=1e-12)


def test_interpolate_viscosity_out_of_bounds_raises():
    gamma_grid = np.array([0.1, 1.0, 10.0])
    stress_grid = np.array([1.0, 10.0, 100.0])

    with pytest.raises(RuntimeError, match="outside calculated model domain"):
        interpolate_viscosity(np.array([0.05, 1.0]), gamma_grid, stress_grid)

    with pytest.raises(RuntimeError, match="outside calculated model domain"):
        interpolate_viscosity(np.array([1.0, 20.0]), gamma_grid, stress_grid)


def test_predict_viscosity_physics(mock_sample):
    shear_rates = np.geomspace(0.01, 1000.0, 30)

    eta_low_phi = predict_viscosity(shear_rates, concentration=0.005, sample=mock_sample)
    eta_high_phi = predict_viscosity(shear_rates, concentration=0.014, sample=mock_sample)

    # Shear-thinning behavior: viscosity decreases as shear rate increases
    assert np.all(np.diff(eta_low_phi) < 0)
    assert np.all(np.diff(eta_high_phi) < 0)

    # Higher CNT loading increases viscosity across all shear rates
    assert np.all(eta_high_phi > eta_low_phi)
