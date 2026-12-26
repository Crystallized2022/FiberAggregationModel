import json
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from fiber_aggregation.poiseuille import tube_flow_solver as solver
from fiber_aggregation.poiseuille.tube_flow_solver import (
    compute_yield_metric,
    export_flow_results,
    solve_pipe_flow_by_flow_rate,
    solve_pipe_flow_fvm,
)
from fiber_aggregation.util.constant import VISCOSITY_MAX


# --- FIXTURES ---
@pytest.fixture
def sample_model_data():
    return {
        "aspect_ratio_mean": 50.0,
        "diameter_mean_m": 1e-5,
        "F_A_N": 1.5e-9,
        "kappa": 0.85,
    }


class DummyNewtonianMatrix:
    """Simple Newtonian matrix model with constant viscosity eta_0."""

    def __init__(self, eta_0: float = 10.0):
        self.eta_0 = eta_0

    def viscosity_model(self, gamma):
        arr = np.asarray(gamma, dtype=np.float64)
        return np.full_like(arr, self.eta_0)

    def log_viscosity_model(self, log_gamma):
        arr = np.asarray(log_gamma, dtype=np.float64)
        return np.full_like(arr, np.log(self.eta_0))


@pytest.fixture
def matrix_model():
    return DummyNewtonianMatrix(eta_0=1.0)


@pytest.fixture
def mock_yield_stress(monkeypatch):
    def set_yield_stress(value):
        monkeypatch.setattr(solver, "yield_stress", lambda **kwargs: value)

    return set_yield_stress


# --- TESTS FOR compute_yield_metric ---
def test_compute_yield_metric(sample_model_data):
    nozzle_radius = 0.001    # 1 mm
    nozzle_length = 0.02     # 20 mm
    pressure_drop = 10000.0  # 10 kPa
    mock_sigma_y = 50.0      # 50 Pa

    with patch(
        "fiber_aggregation.poiseuille.tube_flow_solver.yield_stress",
        return_value=mock_sigma_y,
    ) as mock_ys:
        sigma_y, dp_min, r_y = compute_yield_metric(
            concentration=0.05,
            model_data=sample_model_data,
            nozzle_radius=nozzle_radius,
            nozzle_length=nozzle_length,
            pressure_drop=pressure_drop,
        )

    mock_ys.assert_called_once_with(
        concentration=0.05,
        aspect_ratio=50.0,
        diameter=1e-5,
        attractive_force=1.5e-9,
    )

    assert sigma_y == 50.0
    assert r_y == pytest.approx(0.0002)
    assert dp_min == pytest.approx(2000.0)


def test_compute_yield_metric_zero_yield_stress(sample_model_data, mock_yield_stress):
    mock_yield_stress(0.0)
    sigma_y, dp_min, r_y = compute_yield_metric(
        0.1, sample_model_data, 1e-3, 0.02, 10000.0
    )
    assert sigma_y == 0.0
    assert dp_min == 0.0
    assert r_y == 0.0


def test_compute_yield_metric_pressure_scaling(sample_model_data, mock_yield_stress):
    mock_yield_stress(50.0)
    _, _, r_y1 = compute_yield_metric(0.1, sample_model_data, 1e-3, 0.02, 5000.0)
    _, _, r_y2 = compute_yield_metric(0.1, sample_model_data, 1e-3, 0.02, 10000.0)
    assert r_y2 == pytest.approx(r_y1 / 2.0)

# --- TESTS FOR solve_pipe_flow_fvm ---
def test_solve_pipe_flow_unextrudable(sample_model_data):
    """When delta_P < delta_P_min, flow should be completely blocked (u = 0, Q = 0)."""
    matrix = DummyNewtonianMatrix(eta_0=10.0)
    R = 0.001
    L = 0.02
    dp = 500.0

    with patch(
        "fiber_aggregation.poiseuille.tube_flow_solver.yield_stress",
        return_value=50.0,
    ):
        res = solve_pipe_flow_fvm(
            concentration=0.05,
            model_data=sample_model_data,
            matrix_model=matrix,
            nozzle_radius=R,
            nozzle_length=L,
            pressure_drop=dp,
            resolution=50,
        )

    assert res["extrudable"] is False
    assert res["Q"] == 0.0
    np.testing.assert_array_equal(res["u"], np.zeros(50))
    np.testing.assert_array_equal(res["Phi_1"], np.ones(50))
    np.testing.assert_allclose(res["eta"], np.full(50, VISCOSITY_MAX))


def test_solve_pipe_flow_hagen_poiseuille_analytical(sample_model_data):
    """
    With zero yield stress and unit relative viscosity (pure Newtonian fluid),
    FVM solution must match analytical Hagen-Poiseuille velocity and flow rate.
    """
    eta_0 = 25.0
    matrix = DummyNewtonianMatrix(eta_0=eta_0)
    R = 0.002     # 2 mm
    L = 0.05      # 50 mm
    dp = 10000.0  # 10 kPa
    N = 200

    mock_micro_instance = MagicMock()
    mock_micro_instance.phi = 0.0
    mock_micro_instance.r = 50.0
    mock_micro_instance.evaluate.side_effect = lambda tau: (
        None,
        None,
        np.zeros_like(tau),
        np.zeros_like(tau),
    )

    with (
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.yield_stress",
            return_value=0.0,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.MicrostructureModel",
            return_value=mock_micro_instance,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.relative_viscosity_fibers",
            side_effect=lambda **kwargs: np.ones_like(kwargs["free_fiber_fraction"]),
        ),
    ):
        res = solve_pipe_flow_fvm(
            concentration=0.0,
            model_data=sample_model_data,
            matrix_model=matrix,
            nozzle_radius=R,
            nozzle_length=L,
            pressure_drop=dp,
            resolution=N,
        )

    assert res["extrudable"] is True
    assert res["r_Y"] == 0.0

    r = res["r"]
    u_analytical = (dp / (4.0 * eta_0 * L)) * (R**2 - r**2)
    Q_analytical = (np.pi * R**4 * dp) / (8.0 * eta_0 * L)

    np.testing.assert_allclose(res["u"], u_analytical, atol=1e-6, rtol=1e-3)
    assert res["Q"] == pytest.approx(Q_analytical, rel=1e-3)
    np.testing.assert_allclose(res["tau"], res["tau_exact"], rtol=1e-2)


def test_solve_pipe_flow_plug_annulus_analytical(sample_model_data):
    """For constant viscosity in the yielded annulus (r > r_Y), Q must match (pi R^4 dP / 8 eta L) * (1 - xi^4)."""
    eta_0 = 10.0
    matrix = DummyNewtonianMatrix(eta_0=eta_0)
    R = 0.001
    L = 0.02
    dp = 4000.0
    sigma_y = 50.0  # r_Y = 0.0005 -> xi = r_Y / R = 0.5

    mock_micro = MagicMock()
    mock_micro.evaluate.side_effect = lambda tau: (
        None,
        None,
        np.zeros_like(tau),
        np.zeros_like(tau),
    )

    with (
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.yield_stress",
            return_value=sigma_y,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.MicrostructureModel",
            return_value=mock_micro,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.relative_viscosity_fibers",
            side_effect=lambda **kw: np.ones_like(kw["free_fiber_fraction"]),
        ),
    ):
        res = solve_pipe_flow_fvm(
            concentration=0.05,
            model_data=sample_model_data,
            matrix_model=matrix,
            nozzle_radius=R,
            nozzle_length=L,
            pressure_drop=dp,
            resolution=400,
        )

    xi = res["r_Y"] / R
    Q_analytical = (np.pi * R**4 * dp / (8.0 * eta_0 * L)) * (1.0 - xi**4)
    assert res["Q"] == pytest.approx(Q_analytical, rel=1e-3)



def test_solve_pipe_flow_plug_core_region(sample_model_data):
    """
    When 0 < r_Y < R, verify grid refinement around r_Y and flat plug velocity
    profile inside the unyielded core (r < r_Y).
    """
    matrix = DummyNewtonianMatrix(eta_0=10.0)
    R = 0.001
    L = 0.02
    dp = 4000.0
    sigma_y = 50.0
    N = 100

    mock_micro_instance = MagicMock()
    mock_micro_instance.phi = 0.05
    mock_micro_instance.r = 50.0
    mock_micro_instance.evaluate.side_effect = lambda tau: (
        None,
        None,
        np.full_like(tau, 0.2),
        np.full_like(tau, 0.01),
    )

    with (
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.yield_stress",
            return_value=sigma_y,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.MicrostructureModel",
            return_value=mock_micro_instance,
        ),
        patch(
            "fiber_aggregation.poiseuille.tube_flow_solver.relative_viscosity_fibers",
            side_effect=lambda **kwargs: np.full_like(kwargs["free_fiber_fraction"], 1.5),
        ),
    ):
        res = solve_pipe_flow_fvm(
            concentration=0.05,
            model_data=sample_model_data,
            matrix_model=matrix,
            nozzle_radius=R,
            nozzle_length=L,
            pressure_drop=dp,
            resolution=N,
        )

    assert res["extrudable"] is True
    assert res["r_Y"] == pytest.approx(0.0005)
    assert res["Q"] > 0.0

    plug_mask = res["r"] < res["r_Y"]
    assert np.any(plug_mask)
    np.testing.assert_array_equal(res["Phi_1"][plug_mask], 1.0)
    np.testing.assert_allclose(res["u"][plug_mask], res["u"][0], rtol=1e-4)

    yield_mask = res["r"] > res["r_Y"]
    np.testing.assert_allclose(res["Phi_1"][yield_mask], 0.2)

# --- STRUCTURAL & MONOTONICITY TESTS ---
def test_solver_returns_expected_keys(sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(1.0)
    result = solve_pipe_flow_fvm(
        0.1, sample_model_data, matrix_model, 1e-3, 0.02, 10000.0, resolution=100
    )
    expected_keys = {
        "sample_title", "phi", "r", "r_norm", "u", "gamma",
        "gamma_exact", "tau", "tau_exact", "eta",
        "Phi_1", "phi_a", "sigma_Y", "delta_P", "delta_P_min",
        "r_Y", "Q", "extrudable",
    }
    assert expected_keys.issubset(result.keys())


def test_solver_array_shapes_and_finiteness(sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(1.0)
    N = 100
    result = solve_pipe_flow_fvm(
        0.1, sample_model_data, matrix_model, 1e-3, 0.02, 10000.0, resolution=N
    )
    for key in (
        "r", "r_norm", "u", "gamma", "gamma_exact",
        "tau", "tau_exact", "eta", "Phi_1", "phi_a",
    ):
        assert result[key].shape == (N,)
        assert np.all(np.isfinite(result[key]))
    assert np.isfinite(result["Q"])


def test_solver_velocity_and_pressure_monotonicity(sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(1.0)
    kwargs = dict(
        concentration=0.1,
        model_data=sample_model_data,
        matrix_model=matrix_model,
        nozzle_radius=1e-3,
        nozzle_length=0.02,
        resolution=100,
    )
    low = solve_pipe_flow_fvm(pressure_drop=5000.0, **kwargs)
    high = solve_pipe_flow_fvm(pressure_drop=10000.0, **kwargs)

    assert low["u"][0] > low["u"][-1]
    assert np.all(low["u"] >= 0.0)
    assert high["Q"] > low["Q"]


# --- TESTS FOR solve_pipe_flow_by_flow_rate ---
def test_solve_pipe_flow_by_flow_rate_roundtrip(sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(20.0)
    R, L = 1e-3, 0.02
    Q_target = 5e-8

    res = solve_pipe_flow_by_flow_rate(
        concentration=0.05,
        model_data=sample_model_data,
        matrix_model=matrix_model,
        nozzle_radius=R,
        nozzle_length=L,
        target_flow_rate=Q_target,
        resolution=200,
        xtol=1e-3,
    )

    assert res["extrudable"] is True
    assert res["Q"] == pytest.approx(Q_target, rel=1e-4)
    assert res["delta_P"] > res["delta_P_min"]


def test_solve_pipe_flow_by_flow_rate_invalid_and_bounds(sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(20.0)
    with pytest.raises(ValueError):
        solve_pipe_flow_by_flow_rate(
            0.05, sample_model_data, matrix_model, 1e-3, 0.02, target_flow_rate=0.0
        )

    with pytest.raises(RuntimeError):
        solve_pipe_flow_by_flow_rate(
            0.05, sample_model_data, matrix_model, 1e-3, 0.02,
            target_flow_rate=1.0, max_pressure_drop=500.0,
        )


# --- TESTS FOR export_flow_results ---
def test_export_flow_results(tmp_path, sample_model_data, matrix_model, mock_yield_stress):
    mock_yield_stress(10.0)
    data = {**sample_model_data, "sample_title": "PBSA / 2.0 wt%"}
    res = solve_pipe_flow_fvm(0.05, data, matrix_model, 1e-3, 0.02, 5000.0, resolution=20)

    # Directory export (auto-named from sanitized sample_title)
    out_file = export_flow_results(res, tmp_path)
    assert out_file.exists()
    assert out_file.name == "PBSA_2.0_wt%.json"

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["sample_title"] == "PBSA / 2.0 wt%"
    assert isinstance(loaded["u"], list)
    assert len(loaded["u"]) == 20

    # Explicit JSON file path export
    explicit_file = tmp_path / "nested" / "custom_out.json"
    saved_explicit = export_flow_results(res, explicit_file)
    assert saved_explicit == explicit_file
    assert saved_explicit.exists()
