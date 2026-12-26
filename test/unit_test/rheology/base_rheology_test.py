import warnings
import numpy as np
import pytest

import fiber_aggregation.rheology.base_matrix as bm
from fiber_aggregation.rheology.base_matrix import (
    ViscosityModelType,
    ViscosityModel,
    NewtonianModel,
    CrossModel,
    CarreauModel,
    CarreauYasudaModel,
    PowerLawModel,
    BaseMatrix,
)


@pytest.fixture
def shear_rate():
    return np.logspace(-2, 4, 100)


def make_default_model(model_class):
    """Instantiate any registered model with valid baseline parameters."""
    configs = {
        NewtonianModel: dict(zero_shear_rate=500.0),
        CrossModel: dict(zero_shear_rate=1000.0, relaxation_time=1.0, shear_thinning_index=0.5),
        CarreauModel: dict(zero_shear_rate=1000.0, inf_shear_rate=10.0, relaxation_time=1.0, shear_thinning_index=0.5),
        CarreauYasudaModel: dict(zero_shear_rate=1000.0, inf_shear_rate=10.0, relaxation_time=1.0, shear_thinning_index=0.5, transition_index=2.0),
        PowerLawModel: dict(consistency=100.0, shear_thinning_index=0.5),
    }
    return model_class(**configs[model_class])


# ==========================================
# 1. Base ViscosityModel & Validation Tests
# ==========================================

def test_base_model_interface_and_state():
    class BadModel(ViscosityModel):
        def viscosity_model(self, sr):
            return sr

        def initial_guess(self, sr=None, visc=None):
            return np.array([1.0])

    with pytest.raises(ValueError, match="Parameter names and bound keys must match"):
        BadModel(params={"a": 1.0}, bounds={"b": (0.0, 10.0)})

    model = NewtonianModel(zero_shear_rate=500.0)
    assert model.parameter_names() == ["zero_shear_rate"]
    assert model.bounds() == ([1e-8], [1e12])

    model.set_parameters(np.array([2000.0]))
    np.testing.assert_allclose(model.get_parameters(), [2000.0])

    with pytest.raises(ValueError):
        model.set_parameters(np.array([100.0, 200.0]))

    # _evaluate must temporarily apply candidate parameters without mutating state
    model._evaluate(np.array([1.0, 2.0]), np.array([750.0]))
    np.testing.assert_allclose(model.get_parameters(), [2000.0])


@pytest.mark.parametrize(
    "sr, visc",
    [
        (np.array([1.0, 2.0]), np.array([100.0])),                 # shape mismatch
        (np.array([]), np.array([])),                               # empty
        (np.array([[1.0, 2.0]]), np.array([[100.0, 200.0]])),       # 2D
        (np.array([1.0, np.nan]), np.array([100.0, 200.0])),        # NaN
        (np.array([1.0, 2.0]), np.array([100.0, np.inf])),          # Inf
        (np.array([0.0, 2.0]), np.array([100.0, 200.0])),           # non-positive sr
        (np.array([1.0, 2.0]), np.array([100.0, 0.0])),             # non-positive visc
        (np.array([1.0, 2.0]), np.array([100.0, -5.0])),            # negative visc
    ],
)
def test_fit_rejects_malformed_inputs(sr, visc):
    model = NewtonianModel(zero_shear_rate=500.0)
    with pytest.raises(ValueError):
        model.fit(sr, visc)


# ==========================================
# 2. Constitutive Equations & Parameter Guards
# ==========================================

def test_constitutive_equations_and_asymptotic_limits(shear_rate):
    # Newtonian
    newton = NewtonianModel(zero_shear_rate=500.0)
    np.testing.assert_allclose(newton.viscosity_model(shear_rate), 500.0)

    # Cross (including zero-shear limit)
    cross = CrossModel(zero_shear_rate=1000.0, relaxation_time=2.0, shear_thinning_index=0.5)
    np.testing.assert_allclose(cross.viscosity_model(shear_rate), 1000.0 / (1.0 + (2.0 * shear_rate) ** 0.5))
    np.testing.assert_allclose(cross.viscosity_model(np.array([0.0])), [1000.0])

    # Carreau & Carreau-Yasuda equivalence (when a=2) + asymptotic limits
    carreau = CarreauModel(zero_shear_rate=1000.0, inf_shear_rate=50.0, relaxation_time=2.0, shear_thinning_index=0.5)
    yasuda = CarreauYasudaModel(zero_shear_rate=1000.0, inf_shear_rate=50.0, relaxation_time=2.0, shear_thinning_index=0.5, transition_index=2.0)

    expected_carreau = 50.0 + 950.0 * (1.0 + (2.0 * shear_rate) ** 2) ** (-0.25)
    np.testing.assert_allclose(carreau.viscosity_model(shear_rate), expected_carreau)
    np.testing.assert_allclose(carreau.viscosity_model(shear_rate), yasuda.viscosity_model(shear_rate))

    for m in (carreau, yasuda):
        np.testing.assert_allclose(m.viscosity_model(np.array([0.0, 1e-12])), 1000.0, rtol=1e-8)
        np.testing.assert_allclose(m.viscosity_model(np.array([1e12, 1e15])), 50.0, rtol=1e-4)

    # Power-law & zero/negative shear rate guard
    pl = PowerLawModel(consistency=100.0, shear_thinning_index=0.5)
    np.testing.assert_allclose(pl.viscosity_model(shear_rate), 100.0 * shear_rate ** (-0.5))
    for bad_sr in (0.0, -1.0):
        with pytest.raises(ValueError):
            pl.viscosity_model(np.array([bad_sr]))


@pytest.mark.parametrize(
    "model_cls, base_kwargs, bad_overrides",
    [
        (NewtonianModel, dict(zero_shear_rate=500.0), [{"zero_shear_rate": 0.0}, {"zero_shear_rate": -1.0}, {"zero_shear_rate": np.nan}]),
        (CrossModel, dict(zero_shear_rate=1000.0, relaxation_time=2.0, shear_thinning_index=0.5), [{"zero_shear_rate": 0.0}, {"relaxation_time": 0.0}, {"shear_thinning_index": 0.0}, {"shear_thinning_index": 1.0}]),
        (CarreauModel, dict(zero_shear_rate=1000.0, inf_shear_rate=10.0, relaxation_time=2.0, shear_thinning_index=0.5), [{"zero_shear_rate": 0.0}, {"inf_shear_rate": -1.0}, {"inf_shear_rate": 1000.0}, {"inf_shear_rate": 1500.0}, {"relaxation_time": 0.0}, {"shear_thinning_index": 1.0}]),
        (CarreauYasudaModel, dict(zero_shear_rate=1000.0, inf_shear_rate=10.0, relaxation_time=2.0, shear_thinning_index=0.5, transition_index=2.0), [{"zero_shear_rate": 0.0}, {"inf_shear_rate": -1.0}, {"inf_shear_rate": 1000.0}, {"inf_shear_rate": 1500.0}, {"transition_index": 0.0}, {"transition_index": -1.0}, {"transition_index": np.inf}]),
        (PowerLawModel, dict(consistency=100.0, shear_thinning_index=0.5), [{"consistency": 0.0}, {"consistency": -1.0}, {"shear_thinning_index": 0.0}, {"shear_thinning_index": 1.0}]),
    ],
)
def test_model_invalid_constructor_parameters(model_cls, base_kwargs, bad_overrides):
    for override in bad_overrides:
        params = {**base_kwargs, **override}
        with pytest.raises(ValueError):
            model_cls(**params)


def test_cross_initial_guess():
    sr = np.array([1.0, 10.0, 100.0])
    visc = np.array([1000.0, 500.0, 100.0])

    guess = CrossModel.initial_guess(sr, visc)
    np.testing.assert_allclose(guess, [1000.0, 0.1, 0.5])


# ==========================================
# 3. Log-Viscosity & Numerical Stability
# ==========================================

@pytest.mark.parametrize(
    "model",
    [
        NewtonianModel(zero_shear_rate=500.0),
        CrossModel(zero_shear_rate=1000.0, relaxation_time=1.0, shear_thinning_index=0.5),
        CarreauModel(zero_shear_rate=1000.0, inf_shear_rate=0.0, relaxation_time=1.0, shear_thinning_index=0.5),
        CarreauModel(zero_shear_rate=1000.0, inf_shear_rate=50.0, relaxation_time=1.0, shear_thinning_index=0.5),
        CarreauYasudaModel(zero_shear_rate=1000.0, inf_shear_rate=0.0, relaxation_time=1.0, shear_thinning_index=0.5, transition_index=2.0),
        CarreauYasudaModel(zero_shear_rate=1000.0, inf_shear_rate=50.0, relaxation_time=1.0, shear_thinning_index=0.5, transition_index=2.0),
        PowerLawModel(consistency=100.0, shear_thinning_index=0.5),
    ],
)
def test_log_viscosity_accuracy_and_overflow_protection(model):
    sr = np.logspace(-5, 5, 100)
    np.testing.assert_allclose(model.log_viscosity_model(np.log(sr)), np.log(model.viscosity_model(sr)), rtol=1e-10, atol=1e-10)

    # Extreme shear rates must not overflow
    if not isinstance(model, NewtonianModel):
        extreme = model.log_viscosity_model(np.array([100.0, 200.0, 500.0]))
        assert np.all(np.isfinite(extreme))


@pytest.mark.parametrize("model_cls", [CarreauModel, CarreauYasudaModel])
def test_log_viscosity_tiny_delta_uses_machine_epsilon(model_cls):
    eta_inf = 1e-4
    eta_0 = eta_inf + 1e-18  # Strictly > eta_inf in float64, but difference < MACHINE_EPSILON
    kwargs = dict(zero_shear_rate=eta_0, inf_shear_rate=eta_inf, relaxation_time=1.0, shear_thinning_index=0.5)
    if model_cls is CarreauYasudaModel:
        kwargs["transition_index"] = 2.0

    out = model_cls(**kwargs).log_viscosity_model(np.array([-5.0, 0.0, 5.0]))
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, np.log(eta_inf), rtol=1e-12)


def test_log_viscosity_rejects_nonpositive_output():
    class InvalidModel(ViscosityModel):
        def viscosity_model(self, sr):
            return np.full_like(sr, -1.0)

        def initial_guess(self, sr=None, visc=None):
            return np.array([1.0])

    model = InvalidModel(params={"a": 1.0}, bounds={"a": (0.0, 10.0)})
    with pytest.raises(ValueError, match="Viscosity must be finite and positive."):
        model.log_viscosity_model(np.array([0.0, 1.0]))

# ==========================================
# 4. Curve Fitting & Solver Edge Cases
# ==========================================

@pytest.mark.parametrize(
    "model_factory, parameters",
    [
        (NewtonianModel, [750.0]),
        (CrossModel, [1000.0, 0.5, 0.4]),
        (CarreauModel, [1000.0, 0.0, 0.5, 0.4]),
        (CarreauModel, [1000.0, 50.0, 10.0, 0.5]),
        (CarreauYasudaModel, [1000.0, 0.0, 0.5, 0.4, 2.0]),
        (CarreauYasudaModel, [1000.0, 50.0, 10.0, 0.5, 2.0]),
        (PowerLawModel, [100.0, 0.6]),
    ],
)
def test_fit_recovers_clean_parameters(model_factory, parameters, shear_rate):
    true_model = make_default_model(model_factory)
    true_model.set_parameters(np.array(parameters))
    viscosity = true_model.viscosity_model(shear_rate)

    fitted = make_default_model(model_factory)
    result = fitted.fit(shear_rate, viscosity)

    assert result.success
    assert fitted.fit_result is result
    np.testing.assert_allclose(fitted.viscosity_model(shear_rate), viscosity, rtol=1e-3, atol=1e-6)


def test_fit_recovers_parameters_under_noisy_data():
    rng = np.random.default_rng(42)
    sr = np.logspace(-2, 4, 80)

    true_model = CarreauModel(zero_shear_rate=1200.0, inf_shear_rate=15.0, relaxation_time=0.8, shear_thinning_index=0.45)
    noisy_visc = true_model.viscosity_model(sr) * (10.0 ** rng.normal(0.0, 0.02, size=sr.shape))

    fitted = CarreauModel(zero_shear_rate=100.0, inf_shear_rate=1.0, relaxation_time=1.0, shear_thinning_index=0.5)
    result = fitted.fit(sr, noisy_visc)

    assert result.success
    assert fitted.params["zero_shear_rate"] == pytest.approx(1200.0, rel=0.05)
    assert fitted.params["relaxation_time"] == pytest.approx(0.8, rel=0.10)
    assert fitted.params["shear_thinning_index"] == pytest.approx(0.45, rel=0.05)


def test_fit_clamps_inf_shear_rate_and_recalculates_cost(monkeypatch):
    monkeypatch.setattr(bm, "WARNING_ON", True)
    sr = np.logspace(-1, 3, 30)
    visc = np.linspace(10.0, 50.0, 30)  # Shear-thickening < 100 Pa·s pushes inf_shear_rate > zero_shear_rate

    model = CarreauModel(zero_shear_rate=50.0, inf_shear_rate=10.0, relaxation_time=1.0, shear_thinning_index=0.5)

    with pytest.warns(RuntimeWarning, match="remain strictly less than zero_shear_rate"):
        result = model.fit(sr, visc)

    eta_0, eta_inf = model.params["zero_shear_rate"], model.params["inf_shear_rate"]
    assert eta_inf == pytest.approx(eta_0 * (1.0 - 1e-8), rel=1e-12)

    expected_fun = np.log10(model.viscosity_model(sr)) - np.log10(visc)
    np.testing.assert_allclose(result.fun, expected_fun, rtol=1e-12)
    assert result.cost == pytest.approx(0.5 * np.dot(expected_fun, expected_fun), rel=1e-12)


def test_fit_mid_optimization_penalty_and_solver_failure(monkeypatch):
    monkeypatch.setattr(bm, "WARNING_ON", True)

    class FlakyModel(ViscosityModel):
        def viscosity_model(self, sr):
            return np.full_like(sr, -10.0 if self.params["a"] > 5.0 else self.params["a"])

        def initial_guess(self, sr=None, visc=None):
            return np.array([4.9])

    model = FlakyModel(params={"a": 4.9}, bounds={"a": (0.1, 10.0)})
    sr = np.array([1.0, 10.0, 100.0])
    visc = np.array([8.0, 8.0, 8.0])

    with pytest.warns(UserWarning, match="must be finite and positive"):
        result = model.fit(sr, visc)

    assert result.success
    assert model.params["a"] <= 5.0

    # Simulate convergence failure
    class DummyResult:
        success = False
        message = "Simulated convergence failure"

    monkeypatch.setattr(bm, "least_squares", lambda *args, **kwargs: DummyResult())
    with pytest.raises(RuntimeError, match="Base matrix fitting failed"):
        NewtonianModel(zero_shear_rate=500.0).fit(np.array([1.0, 10.0]), np.array([500.0, 500.0]))


# ==========================================
# 5. BaseMatrix Lifecycle & Registry
# ==========================================

def test_base_matrix_lifecycle_and_delegation(monkeypatch):
    monkeypatch.setattr(bm, "WARNING_ON", False)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        uncalibrated = BaseMatrix(NewtonianModel(zero_shear_rate=500.0))
        assert len(recorded) == 0

    for bad_call in (uncalibrated.calibrate_matrix, uncalibrated.get_parameters, uncalibrated.get_fit_result):
        with pytest.raises(RuntimeError):
            bad_call()

    # Delegation
    sr = np.array([1.0, 10.0])
    cross = make_default_model(CrossModel)
    matrix_cross = BaseMatrix(cross)
    np.testing.assert_allclose(matrix_cross.viscosity_model(sr), cross.viscosity_model(sr))
    np.testing.assert_allclose(matrix_cross.log_viscosity_model(np.log(sr)), cross.log_viscosity_model(np.log(sr)))

    # Calibration & reset
    cal_sr = np.logspace(-2, 3, 50)
    cal_visc = np.full_like(cal_sr, 750.0)
    model = NewtonianModel(zero_shear_rate=1000.0)
    matrix = BaseMatrix(model, neat_data=(cal_sr, cal_visc))

    assert matrix.get_fit_result().success
    assert matrix.get_parameters()["zero_shear_rate"] == pytest.approx(750.0, rel=1e-6)

    matrix.reset()
    assert model.params["zero_shear_rate"] == 1000.0
    assert model.fit_result is None
    assert matrix.fit_result is None


def test_model_registry():
    assert set(ViscosityModelType.keys()) == {"Newtonian", "Cross", "Carreau", "CarreauYasuda", "PowerLaw"}
    for model_class in ViscosityModelType.values():
        model = make_default_model(model_class)
        assert isinstance(model, model_class)
        assert len(model.parameter_names()) > 0
