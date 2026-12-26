"""

constant.py
=====

Provides
    1. Debug and warning
    2. Microstructure constants
    3. Stress-shear rate solver constants
    4. Numerical limits for stability
    5. Directory paths
    6. Conductivity physical constants
    7. Conductivity numerical constants
    8. Error checking functions

"""
import sys
import numpy as np
from numpy.typing import NDArray
import math
from pathlib import Path
from collections.abc import Sequence

# ==========================================
# 1. Debug and warning
# ==========================================
DEBUG_ON = False
WARNING_ON = False
RANDOM_SEED = 42

# ==========================================
# 2. Microstructure constants (Bounoua's model)
# ==========================================
C_CONST = 0.254             # Constant in free fiber viscosity
PHI_M_A = 1.0               # Maximum particle volume fraction
INTRINSIC_VISCOSITY = 2.5   # Intrinsic viscosity for the case of a sphere immersed in a dilute solution
HAMAKER_CONSTANT = 1.0e-20  # Hamaker constant
COLLOIDAL_GLASS_CONSTANT = 5.4

# ==========================================
# 3. Stress root-finding constants
# ==========================================
NUM_STRESS_POINTS = 350
STRESS_MIN = 1e-15
STRESS_MAX = 1e7
HALF_WIDTH = 10.0
MAX_ITERATION = 60
TOL = 1e-12
PENALTY = 10.0
DEFAULT_BOUNDS = np.array([
    [-14.5, -9.5],          # log10(attractive_force)
    [-5.0, 0.7],            # log10(correction_factor)
], dtype=np.float64)

# ==========================================
# 4. Numerical limits
# ==========================================
EXPONENT_LIMIT = 700
LAMBDA_ASYMPTOTIC_LIMIT = 1e8
VISCOSITY_MAX = 1e10
MACHINE_EPSILON = sys.float_info.epsilon

# ==========================================
# 5. Directory paths
# ==========================================
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "experiment_data"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "generated_model"

# ==========================================
# 6. Conductivity physical constants
# ==========================================
PLANCK_CONSTANT = 6.62607015e-34      # J*s
ELEMENTARY_CHARGE = 1.60217663e-19    # C
ELECTRON_MASS = 9.1093837e-31         # kg
EV_TO_JOULES = 1.60217663e-19

# ==========================================
# 7. Conductivity numerical constants
# ==========================================
MAX_DISCRETE_AGGLOMERATE_VF = 0.30    # Estimated from RSA packing limit
MAX_GENERATION_ATTEMPT = 100000
INTERPHASE_RESISTIVITY_FITTED = 1.7543859649122805e-07 # Fitted result, stored as a constant

# ==========================================
# 8. Error functions
# ==========================================
def error_positive_finite_float(value: float, name: str = "Value") -> None:
    """Ensure a float is finite and strictly greater than zero."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {value}.")


def error_positive_finite_array(
    values: NDArray[np.floating] | Sequence[float],
    name: str = "Array",
    ndim: int | None = 1,
    allow_empty: bool = False
) -> None:
    """Ensure a NumPy array contains only finite, strictly positive floats."""
    arr = np.asarray(values, dtype=np.float64)

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D.")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain only finite and strictly positive values.")

def error_nonnegative_finite_float(value: float, name: str = "Value") -> None:
    """Ensure a float is finite and greater than zero."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}.")


def error_nonnegative_finite_array(
    values: NDArray[np.floating] | Sequence[float],
    name: str = "Array",
    ndim: int | None = 1,
    allow_empty: bool = False
) -> None:
    """Ensure a NumPy array contains only finite, strictly positive floats."""
    arr = np.asarray(values, dtype=np.float64)

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D.")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain only finite and non-negative values.")

def error_finite_float(value: float, name: str = "Value") -> None:
    """Ensure a float is finite and greater than zero."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite and non-negative, got {value}.")

def error_finite_array(
    values: NDArray[np.floating] | Sequence[float],
    name: str = "Array",
    ndim: int | None = 1,
    allow_empty: bool = False
) -> None:
    """Ensure a NumPy array contains only finite, strictly positive floats."""
    arr = np.asarray(values, dtype=np.float64)

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D.")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite and non-negative values.")

def error_bound_between_float(value: float, name: str = "Value",
                              lower: float = 0, upper: float = 1) -> None:
    """Ensure a float is strictly bounded between lower and upper."""
    val = float(value)
    if not lower < val < upper:
        raise ValueError(f"{name} must be strictly bounded between {lower} and {upper}.")

def error_bound_between_array(
    values: NDArray[np.floating] | Sequence[float],
    name: str = "Array",
    ndim: int | None = 1,
    allow_empty: bool = False,
    lower: float = 0, upper: float = 1
) -> None:
    """Ensure a NumPy array is strictly bounded between lower and upper."""
    arr = np.asarray(values, dtype=np.float64)

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D.")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if not np.all((lower < arr) & (arr < upper)):
        raise ValueError(f"{name} must be strictly bounded between {lower} and {upper}.")


def error_compare_values_float(
    value1: float,
    value2: float,
    name1: str = "Value 1",
    name2: str = "Value 2",
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> None:
    """Ensure 2 floats are not the same value within a tolerance."""
    val1 = float(value1)
    val2 = float(value2)

    if math.isnan(val1) or math.isnan(val2):
        raise ValueError(f"{name1} or {name2} is NaN.")

    if math.isclose(val1, val2, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(
            f"{name1} ({val1}) and {name2} ({val2}) are within tolerance "
            f"(rel_tol={rel_tol}, abs_tol={abs_tol})."
        )

def error_compare_values_array(
    values1: NDArray[np.floating] | Sequence[float],
    values2: NDArray[np.floating] | Sequence[float],
    name1: str = "Array 1",
    name2: str = "Array 2",
    ndim: int | None = 1,
    allow_empty: bool = False,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> None:
    """Ensure 2 NumPy arrays are finite and not equal within a tolerance."""
    arr1 = np.asarray(values1, dtype=np.float64)
    arr2 = np.asarray(values2, dtype=np.float64)

    if ndim is not None:
        if arr1.ndim != ndim:
            raise ValueError(f"{name1} must be {ndim}D, got {arr1.ndim}D.")
        if arr2.ndim != ndim:
            raise ValueError(f"{name2} must be {ndim}D, got {arr2.ndim}D.")

    if not allow_empty:
        if arr1.size == 0:
            raise ValueError(f"{name1} must not be empty.")
        if arr2.size == 0:
            raise ValueError(f"{name2} must not be empty.")

    if arr1.shape != arr2.shape:
        raise ValueError(
            f"{name1} and {name2} must have the same shape, "
            f"got {arr1.shape} and {arr2.shape}."
        )

    if np.any(np.isnan(arr1)) or np.any(np.isnan(arr2)):
        raise ValueError(f"{name1} or {name2} contains NaN values.")

    if arr1.size > 0 and np.allclose(arr1, arr2, rtol=rel_tol, atol=abs_tol):
        raise ValueError(
            f"{name1} and {name2} are equal within tolerance "
            f"(rtol={rel_tol}, atol={abs_tol})."
        )