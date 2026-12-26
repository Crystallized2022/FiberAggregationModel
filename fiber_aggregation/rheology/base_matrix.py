"""
base_matrix.py
=====

Provides the ViscosityModel class for defining the base fluid's viscosity model.
Can be either Newtonian or Non-Newtonian.
The viscosity type is selected by the enum ViscosityModelType,
which stores the subclass.


"""

from abc import ABC, abstractmethod
import numpy as np
from scipy.optimize import least_squares
from fiber_aggregation.util.constant import (VISCOSITY_MAX,
                                             MACHINE_EPSILON)
from fiber_aggregation.util.constant import WARNING_ON, error_positive_finite_float, \
    error_bound_between_float, error_nonnegative_finite_float
import warnings

# ==========================================
# 1. Abstract base viscosity model
# ==========================================

class ViscosityModel(ABC):
    def __init__(self,
                 params: dict[str, float],
                 bounds: dict[str, tuple[float, float]],
                 ):
        if params.keys() != bounds.keys():
            missing = set(bounds.keys()) - set(params.keys())
            extra = set(params.keys()) - set(bounds.keys())
            raise ValueError(
                f"Parameter names and bound keys must match. "
                f"Missing: {missing}. Extra: {extra}."
            )
        self.params = {k: float(v) for k, v in params.items()}
        self._bounds = bounds
        self.fit_result = None

    @abstractmethod
    def viscosity_model(self,
                        shear_rate: np.ndarray
                        ) -> np.ndarray:
        """
        Evaluate a shear rate array to get the viscosity.
        Each class should have its own model.
        """
        pass

    @staticmethod
    @abstractmethod
    def initial_guess(shear_rate: np.ndarray,
                      viscosity: np.ndarray,
                      ) -> np.ndarray:
        """
        Take an initial guess for data fitting the model
        by averaging the shear rate and viscosity range.
        """
        pass

    def parameter_names(self,) -> list[str]:
        return list(self.params.keys())

    def set_parameters(self,
                       parameters: np.ndarray | list[float] | tuple[float],
                       ):
        """
        Set the parameter list from a np.ndarray/list/tuple.
        """
        parameters = np.asarray(parameters, np.float64)
        if len(parameters) != len(self.params):
            raise ValueError(f"Expected {len(self.params)} parameters, "
                             f"got {len(parameters)}.")
        for name, val in zip(self.params.keys(), parameters):
            self.params[name] = float(val)

    def get_parameters(self) -> np.ndarray:
        """
        Get the parameter list as a np.ndarray.
        """
        return np.array(list(self.params.values()), dtype=np.float64)

    def bounds(self) -> tuple[list[float], list[float]]:
        """
        Return the lower and upper bounds for constraining the fitting solution.
        """
        lower = [self._bounds[k][0] for k in self.params]
        upper = [self._bounds[k][1] for k in self.params]
        return lower, upper

    def fit(self,
            shear_rate: np.ndarray,
            viscosity: np.ndarray
            ):
        """
        Fit the shear rate vs. viscosity data to a model.
        """
        shear_rate = np.asarray(shear_rate, dtype=np.float64)
        viscosity = np.asarray(viscosity, dtype=np.float64)
        if shear_rate.shape != viscosity.shape:
            raise ValueError(f"Shear rate and viscosity arrays must have the same shape. "
                             f"Shear rate array's shape: {shear_rate.shape}. "
                             f"Viscosity array's shape: {viscosity.shape}.")
        if shear_rate.ndim != 1 or shear_rate.size == 0:
            raise ValueError(f"Shear rate must be non-empty 1D arrays. "
                             f"Dim: {shear_rate.ndim}. "
                             f"Size: {shear_rate.size}.")
        if (
            not np.all(np.isfinite(shear_rate))
            or not np.all(np.isfinite(viscosity))
            or np.any(shear_rate <= 0)
            or np.any(viscosity <= 0)
        ):
            raise ValueError("Invalid experimental data.")

        # Start fitting
        x0 = self.initial_guess(shear_rate, viscosity)
        def residual(param):
            predicted = self._evaluate(shear_rate, param)
            if not np.all(np.isfinite(predicted)) or np.any(predicted <= 0):
                if WARNING_ON:
                    warnings.warn(
                        message="Predicted viscosity values must be finite and positive.",
                        category=UserWarning,
                    )
                return np.full_like(viscosity, VISCOSITY_MAX)
            return np.log10(predicted) - np.log10(viscosity)

        result = least_squares(
            residual,
            x0=x0,
            bounds=self.bounds(),
            x_scale="jac",
        )
        if not result.success:
            raise RuntimeError("Base matrix fitting failed: \n", result.message)
        parameters = result.x.copy()

        # Enforce inf_shear_rate < zero_shear_rate
        names = self.parameter_names()
        if "zero_shear_rate" in names and "inf_shear_rate" in names:
            eta_0_idx = names.index("zero_shear_rate")
            eta_inf_idx = names.index("inf_shear_rate")
            eta_0 = parameters[eta_0_idx]
            upper_bound = eta_0 * (1.0 - 1e-8)
            if parameters[eta_inf_idx] > upper_bound:
                if WARNING_ON:
                    warnings.warn(
                        f"inf_shear_rate ({parameters[eta_inf_idx]}) "
                        f"was bounded to {upper_bound} "
                        f"to remain strictly less than zero_shear_rate ({eta_0}).",
                        RuntimeWarning,
                    )
                parameters[eta_inf_idx] = upper_bound

        self.set_parameters(parameters)

        # Recalculate fit statistics
        result.x = parameters
        result.fun = residual(parameters)
        result.cost = 0.5 * np.dot(result.fun, result.fun)
        self.fit_result = result
        return result

    def _evaluate(self,
                  shear_rate: np.ndarray,
                  parameters: np.ndarray
                  ) -> np.ndarray:
        """
        Evaluate the viscosity model in a very general way while changing the coefficients.
        """
        current = self.get_parameters()
        try:
            self.set_parameters(parameters)
            return self.viscosity_model(shear_rate)
        finally:
            self.set_parameters(current)

    def log_viscosity_model(self,
                            log_shear_rate: np.ndarray,
                            ) -> np.ndarray:
        """
        Using log values to prevent numerical overflow.
        """
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        viscosity = self.viscosity_model(np.exp(log_shear_rate))
        if np.any(~np.isfinite(viscosity)) or np.any(viscosity <= 0):
            raise ValueError("Viscosity must be finite and positive.")
        return np.log(viscosity)

# ==========================================
# 2. Newtonian model
# ==========================================
class NewtonianModel(ViscosityModel):
    def __init__(self,
                 zero_shear_rate: float
                 ):
        error_positive_finite_float(zero_shear_rate, "Zero shear rate")
        super().__init__(
            params={"zero_shear_rate": zero_shear_rate},
            bounds={"zero_shear_rate": (1e-8, 1e12)},
        )

    def viscosity_model(self,
                        shear_rate: np.ndarray,
                        ) -> np.ndarray:
        return np.full_like(shear_rate, self.params["zero_shear_rate"], dtype=np.float64)

    @staticmethod
    def initial_guess(
        shear_rate: np.ndarray,
        viscosity: np.ndarray,
    ) -> np.ndarray:
        return np.array([float(np.mean(viscosity))], dtype=np.float64)

    def log_viscosity_model(self,
                            log_shear_rate: np.ndarray,
                            ) -> np.ndarray:
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        return np.full_like(log_shear_rate,
                            np.log(self.params["zero_shear_rate"]),
                            dtype=np.float64)

# ==========================================
# 3. Generalized Newtonian model
# ==========================================
class GeneralizedNewtonianModel(ViscosityModel, ABC):
    def __init__(self,
                 params: dict[str, float],
                 bounds: dict[str, tuple[float, float]],
                 ):
        super().__init__(params, bounds)

# ==========================================
# 4. Cross model
# ==========================================
class CrossModel(GeneralizedNewtonianModel):
    def __init__(self,
                 zero_shear_rate: float,
                 relaxation_time: float,
                 shear_thinning_index: float
                 ):
        error_positive_finite_float(zero_shear_rate, "Zero shear rate")
        error_positive_finite_float(relaxation_time, "Relaxation time")
        error_bound_between_float(shear_thinning_index, "Shear thinning index",
                                  lower=0.0, upper=1.0)
        super().__init__(
            params={
                "zero_shear_rate": zero_shear_rate,
                "relaxation_time": relaxation_time,
                "shear_thinning_index": shear_thinning_index,
            },
            bounds={
                "zero_shear_rate": (1e-8, 1e12),
                "relaxation_time": (1e-8, 1e8),
                "shear_thinning_index": (0.001, 0.999),
            },
        )

    def viscosity_model(self,
                        shear_rate: np.ndarray
                        ) -> np.ndarray:
        shear_rate = np.asarray(shear_rate, np.float64)
        return (self.params["zero_shear_rate"]
        / (1.0
           + (self.params["relaxation_time"] * shear_rate)
           ** (1.0 - self.params["shear_thinning_index"])
           )
                )

    @staticmethod
    def initial_guess(
        shear_rate: np.ndarray,
        viscosity: np.ndarray,
    ) -> np.ndarray:
        eta_max = float(np.max(viscosity))
        gamma_mid = float(np.median(shear_rate[shear_rate > 0]))
        return np.array([eta_max, 1.0 / gamma_mid, 0.5], dtype=np.float64)

    def log_viscosity_model(self,
                            log_shear_rate: np.ndarray,
                            ) -> np.ndarray:
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        m = 1.0 - self.params["shear_thinning_index"]
        return np.log(self.params["zero_shear_rate"]) - np.logaddexp(
            0.0,
            m * (np.log(self.params["relaxation_time"]) + log_shear_rate)
        )

# ==========================================
# 5. Carreau model
# ==========================================
class CarreauModel(GeneralizedNewtonianModel):
    def __init__(self,
                 zero_shear_rate: float,
                 inf_shear_rate: float,
                 relaxation_time: float,
                 shear_thinning_index: float
                 ):
        error_positive_finite_float(zero_shear_rate, "Zero shear rate")
        error_nonnegative_finite_float(inf_shear_rate, "Infinite shear rate")
        error_positive_finite_float(relaxation_time, "Relaxation time")
        error_bound_between_float(shear_thinning_index, "Shear thinning index",
                                  lower=0.0, upper=1.0)
        if inf_shear_rate >= zero_shear_rate:
            raise ValueError("inf_shear_rate must be less than zero_shear_rate.")

        super().__init__(
            params={
                "zero_shear_rate": zero_shear_rate,
                "inf_shear_rate": inf_shear_rate,
                "relaxation_time": relaxation_time,
                "shear_thinning_index": shear_thinning_index,
            },
            bounds={
                "zero_shear_rate": (1e-8, 1e12),
                "inf_shear_rate": (0.0, 1e2),
                "relaxation_time": (1e-8, 1e8),
                "shear_thinning_index": (0.001, 0.999),
            },
        )

    def viscosity_model(self, shear_rate: np.ndarray) -> np.ndarray:
        shear_rate = np.asarray(shear_rate, dtype=np.float64)
        return (
            self.params["inf_shear_rate"]
            + (self.params["zero_shear_rate"] - self.params["inf_shear_rate"])
            * (1.0 + (self.params["relaxation_time"] * shear_rate) ** 2)
            ** ((self.params["shear_thinning_index"] - 1.0) / 2.0)
        )

    @staticmethod
    def initial_guess(
        shear_rate: np.ndarray,
        viscosity: np.ndarray,
    ) -> np.ndarray:
        eta_max = float(np.max(viscosity))
        gamma_mid = float(np.median(shear_rate[shear_rate > 0]))
        return np.array([eta_max, 0.0, 1.0 / gamma_mid, 0.5], dtype=np.float64)

    def log_viscosity_model(self, log_shear_rate: np.ndarray) -> np.ndarray:
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        log_term = ((self.params["shear_thinning_index"] - 1.0) / 2.0) * np.logaddexp(
            0.0,
            2.0 * (np.log(self.params["relaxation_time"]) + log_shear_rate),
        )
        if self.params["inf_shear_rate"] > 0.0:
            delta = max(
                self.params["zero_shear_rate"] - self.params["inf_shear_rate"],
                MACHINE_EPSILON,
            )
            return np.logaddexp(
                np.log(self.params["inf_shear_rate"]),
                np.log(delta) + log_term,
            )
        return np.log(self.params["zero_shear_rate"]) + log_term


# ==========================================
# 6. Carreau-Yasuda model
# ==========================================
class CarreauYasudaModel(GeneralizedNewtonianModel):
    def __init__(
        self,
        zero_shear_rate: float,
        inf_shear_rate: float,
        relaxation_time: float,
        shear_thinning_index: float,
        transition_index: float,
    ):
        error_positive_finite_float(zero_shear_rate, "Zero shear rate")
        error_nonnegative_finite_float(inf_shear_rate, "Infinite shear rate")
        error_positive_finite_float(relaxation_time, "Relaxation time")
        error_bound_between_float(shear_thinning_index, "Shear thinning index",
                                  lower=0.0, upper=1.0)
        error_positive_finite_float(transition_index, "Transition index")
        if inf_shear_rate >= zero_shear_rate:
            raise ValueError("inf_shear_rate must be less than zero_shear_rate.")
        super().__init__(
            params={
                "zero_shear_rate": zero_shear_rate,
                "inf_shear_rate": inf_shear_rate,
                "relaxation_time": relaxation_time,
                "shear_thinning_index": shear_thinning_index,
                "transition_index": transition_index,
            },
            bounds={
                "zero_shear_rate": (1e-8, 1e12),
                "inf_shear_rate": (0.0, 1e2),
                "relaxation_time": (1e-8, 1e8),
                "shear_thinning_index": (0.001, 0.999),
                "transition_index": (0.2, 10.0),
            },
        )

    def viscosity_model(self, shear_rate: np.ndarray) -> np.ndarray:
        shear_rate = np.asarray(shear_rate, dtype=np.float64)
        a = self.params["transition_index"]
        n = self.params["shear_thinning_index"]
        return (
            self.params["inf_shear_rate"]
            + (self.params["zero_shear_rate"] - self.params["inf_shear_rate"])
            * (1.0 + (self.params["relaxation_time"] * shear_rate) ** a)
            ** ((n - 1.0) / a)
        )

    @staticmethod
    def initial_guess(
        shear_rate: np.ndarray,
        viscosity: np.ndarray,
    ) -> np.ndarray:
        eta_max = float(np.max(viscosity))
        gamma_mid = float(np.median(shear_rate[shear_rate > 0]))
        return np.array([eta_max, 0.0, 1.0 / gamma_mid, 0.5, 2.0], dtype=np.float64)

    def log_viscosity_model(self, log_shear_rate: np.ndarray) -> np.ndarray:
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        a = self.params["transition_index"]
        n = self.params["shear_thinning_index"]
        log_term = ((n - 1.0) / a) * np.logaddexp(
            0.0,
            a * (np.log(self.params["relaxation_time"]) + log_shear_rate),
        )
        if self.params["inf_shear_rate"] > 0.0:
            delta = max(
                self.params["zero_shear_rate"] - self.params["inf_shear_rate"],
                MACHINE_EPSILON,
            )
            return np.logaddexp(
                np.log(self.params["inf_shear_rate"]),
                np.log(delta) + log_term,
            )
        return np.log(self.params["zero_shear_rate"]) + log_term


# ============================================================
# 7. Power-law model
# ============================================================
class PowerLawModel(GeneralizedNewtonianModel):
    def __init__(
        self,
        consistency: float,
        shear_thinning_index: float,
    ):
        error_positive_finite_float(consistency, "Zero shear rate")
        error_bound_between_float(shear_thinning_index, "Shear thinning index",
                                  lower=0.0, upper=1.0)
        super().__init__(
            params={
                "consistency": consistency,
                "shear_thinning_index": shear_thinning_index,
            },
            bounds={
                "consistency": (1e-8, 1e12),
                "shear_thinning_index": (0.001, 0.9999),
            },
        )

    def viscosity_model(self, shear_rate: np.ndarray) -> np.ndarray:
        shear_rate = np.asarray(shear_rate, dtype=np.float64)
        if np.any(shear_rate <= 0):
            raise ValueError(
                "Power-law viscosity is undefined at zero shear rate for n < 1."
            )
        return self.params["consistency"] * shear_rate ** (
            self.params["shear_thinning_index"] - 1.0
        )

    @staticmethod
    def initial_guess(
        shear_rate: np.ndarray,
        viscosity: np.ndarray,
    ) -> np.ndarray:
        return np.array([float(np.max(viscosity)), 0.5], dtype=np.float64)

    def log_viscosity_model(self, log_shear_rate: np.ndarray) -> np.ndarray:
        log_shear_rate = np.asarray(log_shear_rate, dtype=np.float64)
        return (
            np.log(self.params["consistency"])
            + (self.params["shear_thinning_index"] - 1.0) * log_shear_rate
        )

# ==========================================
# 8. Rheology data manager
# ==========================================
class BaseMatrix:
    def __init__(self,
                 model: ViscosityModel,
                 neat_data=None,
                 ):
        self.model = model
        self._initial_params = model.get_parameters().copy()
        self.neat_data = neat_data
        self.fit_result = None
        if self.neat_data is not None:
            self.calibrate_matrix()
        else:
            if WARNING_ON:
                warnings.warn("Neat data is currently empty. "
                              "Consider adding it for data fitting.",
                              UserWarning)

    def calibrate_matrix(self):
        if self.neat_data is None:
            raise RuntimeError("No neat matrix experimental data provided.")
        shear_rate, viscosity = self.neat_data
        self.fit_result = self.model.fit(
            shear_rate,
            viscosity
        )

    def viscosity_model(self,
                        shear_rate: np.ndarray
                        ) -> np.ndarray:
        return self.model.viscosity_model(shear_rate)

    def get_parameters(self) -> dict[str, float]:
        if self.fit_result is None:
            raise RuntimeError("The matrix model has not been calibrated.")
        return dict(self.model.params)

    def get_fit_result(self):
        if self.fit_result is None:
            raise RuntimeError("The matrix model has not been calibrated.")
        return self.fit_result

    def reset(self):
        self.model.set_parameters(self._initial_params)
        self.model.fit_result = None
        self.fit_result = None

    def log_viscosity_model(self,
                            log_shear_rate: np.ndarray
                            ) -> np.ndarray:
        return self.model.log_viscosity_model(log_shear_rate)

ViscosityModelType = {
    "Newtonian": NewtonianModel,
    "Cross": CrossModel,
    "Carreau": CarreauModel,
    "CarreauYasuda": CarreauYasudaModel,
    "PowerLaw": PowerLawModel,
}


