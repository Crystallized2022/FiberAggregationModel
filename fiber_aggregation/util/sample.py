"""

sample.py
=====

Stores the Sample and ConductivitySample dataclasses

"""
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional
import json
import math
import numpy as np

from fiber_aggregation.rheology.base_matrix import BaseMatrix, ViscosityModel
from fiber_aggregation.util.constant import (HAMAKER_CONSTANT,
                                             error_positive_finite_float,
                                             error_bound_between_float,
                                             error_nonnegative_finite_float,
                                             error_compare_values_float,
                                             COLLOIDAL_GLASS_CONSTANT,)


class RheometerType(Enum):
    """Currently unused. May be used for Moony correction later."""
    UNKNOWN = 0
    ROTATIONAL_PARALLEL_PLATE = 1
    ROTATIONAL_CONE_PLATE = 2
    CAPILLARY = 3


@dataclass
class Sample:
    """
    Stores the inputs for rheological and flow simulations

    Member variables of Sample include:
        1. Names: sample title, paper, matrix, CNT names.
        2. Dimensions of CNT: length, diameter, aspect ratio, length-retention factor.
        3. Density of CNT and Polymer. Used for wt and vol fraction conversion.
        4. Volume concentrations of CNT
        5. Rheology and experimental data, including raw data.
        6. Bounoua's aggregation model parameters
        7. Shear rate bounds for curve fitting
    """
    # Metadata
    title: str = ""
    paper_name: str = ""
    matrix_name: str = ""
    cnt_name: str = ""

    # CNT dimensions (m); if only 1 value is reported for either l or d, pass to both min and max
    l_max: float = 0.0
    l_min: float = 0.0
    l_mean: float = 0.0

    d_max: float = 0.0
    d_min: float = 0.0
    d_mean: float = 0.0

    # Aspect ratio and preprocessing length retention efficiency
    aspect_ratio_mean: float = 0.0
    pre_processing_efficiency: float = 1.0  # Varies in (0, 1]

    # Densities
    density_cnt: float = 0.0
    density_matrix: float = 0.0
    is_vol_frac: bool = False  # If False, weight fraction is converted to volume fraction

    # Concentrations
    concentrations: list[float] = field(default_factory=list)

    # Rheology and experimental data
    viscosity_model: Optional[ViscosityModel] = None
    neat_data: Optional[tuple[Any, Any]] = None
    visc_rel_to_abs: bool = False
    rheometer_type: RheometerType = RheometerType.UNKNOWN
    data: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    matrix_rheology: Optional[BaseMatrix] = field(
        default=None,
        init=False,
        repr=False,
    )

    # Bounoua's aggregation model parameters
    correction_factor: float = 1.0              # unitless
    attractive_distance: float = 2.2e-9         # m
    hydrodynamic_distance: float = 8.0e-9       # m
    attractive_force: float = 2.5e-12           # N

    # Bounds for curve fitting shear rate (1/s)
    shear_rate_min: float = 1e-2
    shear_rate_max: float = 1e3

    def __post_init__(self):
        """
        Runs every check and pre-processing function after dataclass initialization
        """
        self.check_validity()

        if not self.is_vol_frac and (self.concentrations or self.data):
            self.weight_to_volume_fraction()

        self.calculate_mean_ar()
        self.calculate_attractive_force()
        self.setup_matrix_rheology()

        if self.visc_rel_to_abs:
            self.viscosity_rel_to_abs()

    def check_validity(self) -> None:
        """
        Checks validity of dimensions and shear rate bounds
        """
        error_positive_finite_float(self.l_min)
        error_positive_finite_float(self.l_max)
        error_positive_finite_float(self.d_min)
        error_positive_finite_float(self.d_max)

        if self.l_min > self.l_max:
            self.l_min, self.l_max = self.l_max, self.l_min

        if self.d_min > self.d_max:
            self.d_min, self.d_max = self.d_max, self.d_min

        if self.shear_rate_min > self.shear_rate_max:
            self.shear_rate_min, self.shear_rate_max = self.shear_rate_max, self.shear_rate_min

        if self.shear_rate_min < 0 or math.isclose(self.shear_rate_min, self.shear_rate_max, abs_tol=1e-12):
            raise ValueError("Please pick distinct bounds for shear rate.")

    @staticmethod
    def weibull_params_from_range(
        x_min: float,
        x_max: float,
        p1: float = 0.01,
        p2: float = 0.99,
    ) -> tuple[float, float]:
        r"""
        Returns shape and scale factor (k, lambda) from min/max bounds treated as p1 and p2 percentiles.
        The PDF of a Weibull random variable is (Wikipedia), which looks like a shifted normal distribution:

        .. math::
            f(x; \lambda, k) = (k / \lambda) (x / \lambda)^{k-1} exp(-(x / \lambda)^k)

        with :math:`k > 0` the shape parameter, :math:`\lambda > 0` the scale parameter.

        The mean of the PDF is given as :math:`\lambda\Gamma(1+1/k)`, where :math:`\Gamma` is the Gamma factorial function.
        """
        error_positive_finite_float(x_min)
        error_positive_finite_float(x_max)
        if math.isclose(x_min, x_max, rel_tol=1e-12):
            return float("inf"), x_min

        k = math.log(math.log(1.0 - p2) / math.log(1.0 - p1)) / math.log(x_max / x_min)
        lam = x_min / ((-math.log(1.0 - p1)) ** (1.0 / k))
        return k, lam

    def calculate_mean_ar(self, p1: float = 0.01, p2: float = 0.99) -> float:
        r"""
        Calculates mean aspect ratio :math:`R[r] = E[L/D] = E[L] E[1/D]` assuming independent 2-parameter Weibull distributions for both L and D.

        """
        error_positive_finite_float(self.l_min)
        error_positive_finite_float(self.l_max)
        if math.isclose(self.l_min, self.l_max, rel_tol=1e-12):
            l_mean = self.l_min
        else:
            k_l, lam_l = self.weibull_params_from_range(self.l_min, self.l_max, p1, p2)
            l_mean = lam_l * math.gamma(1.0 + 1.0 / k_l)
        self.l_mean = l_mean

        error_positive_finite_float(self.d_min)
        error_positive_finite_float(self.d_max)
        if math.isclose(self.d_min, self.d_max, rel_tol=1e-12):
            self.d_mean = self.d_min
            d_inv_mean = 1.0 / self.d_mean
        else:
            k_d, lam_d = self.weibull_params_from_range(self.d_min, self.d_max, p1, p2)
            if k_d <= 1.0:
                raise ValueError("Diameter shape parameter k_D <= 1 causes E[1/D] to diverge")
            d_inv_mean = (1.0 / lam_d) * math.gamma(1.0 - 1.0 / k_d)
            self.d_mean = lam_d * math.gamma(1.0 + 1.0 / k_d)

        self.aspect_ratio_mean = self.pre_processing_efficiency * (l_mean * d_inv_mean)
        return self.aspect_ratio_mean

    def weight_to_volume_fraction(self) -> None:
        r"""
        Convert weight fraction to volume fraction for a binary mixture.

        .. math::
            \varphi = \frac{\varphi_w / \rho_c}{\varphi_w / \rho_c + (1 - \varphi_w)/ \rho_m}
        """
        error_positive_finite_float(self.density_cnt)
        error_positive_finite_float(self.density_matrix)

        def convert(w) -> np.ndarray:
            w_arr = np.asarray(w, dtype=float)
            return (w_arr / self.density_cnt) / (
                w_arr / self.density_cnt + (1.0 - w_arr) / self.density_matrix
            )

        if self.concentrations:
            self.concentrations = convert(self.concentrations).tolist()
        if self.data:
            self.data = {float(convert(w)): values for w, values in self.data.items()}
        self.is_vol_frac = True

    def calculate_attractive_force(self) -> None:
        r"""
        The attractive force in Bounoua et al. is given by:

        .. math::
            F_A = \frac{A d}{12 h_A^2}

        Where A is the Hamaker constant (taken to be 1e-20), :math:`h_A` is the attractive distance
        """
        error_positive_finite_float(self.attractive_distance)
        self.attractive_force = HAMAKER_CONSTANT / 12.0 * self.d_mean / (self.attractive_distance ** 2)

    def setup_matrix_rheology(self) -> None:
        """
        Sets up the viscosity model (Newtonian or non-Newtonian)
        """
        if self.viscosity_model is None:
            if self.visc_rel_to_abs:
                raise ValueError("A matrix viscosity model is required to convert relative viscosity.")
            return
        self.matrix_rheology = BaseMatrix(model=self.viscosity_model, neat_data=self.neat_data)

    def viscosity_rel_to_abs(self) -> None:
        """
        Only used for Natale's data, which isn't used here so quite useless.
        """
        if self.matrix_rheology is None:
            raise RuntimeError("Matrix rheology must be initialized before converting relative viscosity.")
        converted_data = {}
        for concentration, (shear_rate, relative_viscosity) in self.data.items():
            sr_arr = np.asarray(shear_rate, np.float64)
            rel_visc_arr = np.asarray(relative_viscosity, dtype=np.float64)
            if sr_arr.shape != rel_visc_arr.shape:
                raise ValueError(
                    f"Invalid data for concentration {concentration}: "
                    "Shear rate and viscosity arrays must have the same shape."
                )
            matrix_viscosity = self.matrix_rheology.viscosity_model(sr_arr)
            converted_data[concentration] = (sr_arr, rel_visc_arr * matrix_viscosity)
        self.data = converted_data

    def print_sample(self) -> None:
        """
        Print all the variables in the dataclass
        """
        print("=" * 50)
        print(f"SAMPLE: {self.title}")
        print("=" * 50)
        for key, value in vars(self).items():
            if key == "matrix_rheology" and value is not None:
                print(f"\n{key}:")
                print(f"  Model: {type(value.model).__name__}")
                if value.fit_result is not None:
                    print("  Fitted parameters:")
                    for name, parameter in value.get_parameters().items():
                        print(f"    {name}: {parameter:.6g}")
                continue
            if key == "viscosity_model" and value is not None:
                print(f"\n{key}: {type(value).__name__}")
                continue
            print(f"\n{key}: {value}")
        print("\n" + "=" * 50)


@dataclass
class RadialFlowProfile:
    """
    Lazy-loaded radial flow and agglomeration profile for a single concentration phi.
    Uses the Poiseuille flow result .json files.

    Member variables of Sample include:
        1. sample_title: The title of the sample.
        2. phi: Volume concentration.
        3. r: Radial distance from the center (:math:`0 \le r \le R`).
        4. r_norm: Normalized radial distance from the center (:math:`0 \le r_{norm} \le 1`).
        5. u: Velocity profile
        6. gamma: Shear rate profile
        7. tau: Shear stress profile
        8. eta: Viscosity profile
        9. Phi_1: Aggregates fraction profile
        10. phi_a: Internal aggregate density profile
        11. sigma_Y: Apparent yield stress
        12. delta_P: Pressure drop
        13. delta_P_min: Apparent pressure drop
        14. r_Y: Plug-core radius
        15. Q: Volumetric flow rate
        16. Extrudable: True if :math:`r_Y < R`


    """
    sample_title: str
    phi: float
    r: np.ndarray
    r_norm: np.ndarray
    u: np.ndarray
    gamma: np.ndarray
    tau: np.ndarray
    eta: np.ndarray
    Phi_1: np.ndarray
    phi_a: np.ndarray
    sigma_Y: float = 0.0
    delta_P: float = 0.0
    delta_P_min: float = 0.0
    r_Y: float = 0.0
    Q: float = 0.0
    extrudable: bool = True

    @classmethod
    def from_json(cls, json_path: str | Path) -> "RadialFlowProfile":
        """
        Imports data from .json file
        """
        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(f"Profile JSON not found: {path.resolve()}")

        data = json.loads(path.read_text(encoding="utf-8"))
        r_arr = np.asarray(data["r"], dtype=float)
        r_norm_arr = (
            np.asarray(data["r_norm"], dtype=float)
            if "r_norm" in data
            else r_arr / max(float(np.max(r_arr)), 1e-12)
        )
        return cls(
            sample_title=str(data.get("sample_title", "")),
            phi=float(data["phi"]),
            r=r_arr,
            r_norm=r_norm_arr,
            u=np.asarray(data.get("u", []), dtype=float),
            gamma=np.asarray(data.get("gamma", []), dtype=float),
            tau=np.asarray(data.get("tau", []), dtype=float),
            eta=np.asarray(data.get("eta", []), dtype=float),
            Phi_1=np.asarray(data.get("Phi_1", []), dtype=float),
            phi_a=np.asarray(data.get("phi_a", []), dtype=float),
            sigma_Y=float(data.get("sigma_Y", 0.0)),
            delta_P=float(data.get("delta_P", 0.0)),
            delta_P_min=float(data.get("delta_P_min", 0.0)),
            r_Y=float(data.get("r_Y", 0.0)),
            Q=float(data.get("Q", 0.0)),
            extrudable=bool(data.get("extrudable", True)),
        )


@dataclass
class ConductivitySample(Sample):
    """
    Stores the inputs for conductivity simulations

    Member variables of ConductivitySample include:
        1. JSON paths for Poiseuille flow results.
        2. Length distribution parameters
        3. Electrical and tunneling properties
        4. Data-fitting polymer interface resistivity.
        5. CNT deformation parameters
        6. Aggregation and orientation parameters
        7. Additional boundary conditions: electrode resistance, voltage difference
    """
    # Registry of profile JSON paths (lazy-loaded on demand)
    profile_paths: dict[float, Path] = field(default_factory=dict)
    _profile_cache: dict[float, RadialFlowProfile] = field(
        default_factory=dict, init=False, repr=False
    )

    # Derived Length Distribution (populated from l_min, l_max, pre_processing_efficiency)
    weibull_scale_m: float = field(default=0.0, init=False)
    weibull_shape: float = field(default=math.inf, init=False)

    # Intrinsic Electrical & Tunneling Properties
    conduction_channels: int = 460              # M (Bao et al. 2012)
    intrinsic_conductivity_S_m: float = 1e4     # sigma_cnt
    conductivity_deformation_rate: float = 5.0  # eta
    work_function_deformation_rate_eV: float = -7.5  # r_wf
    cnt_work_function_eV: float = 4.7           # W_cnt (Gong et al. 2013)
    polymer_barrier_offset_eV: float = 2.4      # W_poly (effective electron affinity)
    vdw_equilibrium_gap_m: float = 0.34e-9      # d_vdw
    vdw_min_gap_m: float = 0.26e-9              # d_vdw_min
    tunneling_cutoff_m: float = 1.4e-9          # d_cutoff

    # Single-parameter Imperfect Polymer-CNT Contact Resistivity (0.0 = bare WKB limit)
    interface_resistivity_ohm_m2: float = 0.0  # rho_int = delta_int / sigma_int^0

    # Mechanical Deformation (Lennard-Jones + Wall Spring)
    wall_spring_constant: float = 1.12e5        # k_s: kcal/(mol * nm^2)
    lj_well_depth: float = 92.0                 # k_v: kcal/mol
    lj_zero_crossing_nm: float = 0.3029         # lj_sigma: nm

    # Multiscale Agglomeration & Orientation
    agglomerate_radius_m: float | None = None   # Bounoua: r = (0.5 - 1) lm.
                                                # In Pascal, defaults to effective_mean_length_m
    agglomerate_packing_vf: float | None = None # Defaults to 5.4 / aspect_ratio_mean
    theta_max_iso_deg: float = 90.0             # Polar cutoff angle for isotropic / jammed RVE
    theta_max_aniso_deg: float = 45.0           # Polar cutoff angle for anisotropic / sheared RVE

    # Boundary Conditions
    electrode_resistance_ohm: float = 100.0
    v_in: float = 1 # V
    v_out: float = 0 # V

    def __post_init__(self) -> None:
        super().__post_init__()

        if not math.isclose(self.l_min, self.l_max, rel_tol=1e-12):
            k_l, lam_l = self.weibull_params_from_range(self.l_min, self.l_max)
            self.weibull_shape = float(k_l)
            self.weibull_scale_m = float(lam_l * self.pre_processing_efficiency)
        else:
            self.weibull_shape = math.inf
            self.weibull_scale_m = float(self.effective_mean_length_m)

        if self.agglomerate_radius_m is None:
            self.agglomerate_radius_m = 0.25*self.effective_mean_length_m # From TEM images
        if self.agglomerate_packing_vf is None:
            self.agglomerate_packing_vf = self.colloidal_glass_packing_cap

        self.validate_conductivity()

    def validate_conductivity(self) -> None:
        error_positive_finite_float(self.d_mean)
        error_positive_finite_float(self.weibull_scale_m)
        if self.weibull_shape <= 0.0 or math.isnan(self.weibull_shape):
            raise ValueError("Weibull shape must be positive (or math.inf for monodisperse).")
        if self.agglomerate_radius_m is not None:
            error_positive_finite_float(self.agglomerate_radius_m)
        error_positive_finite_float(self.intrinsic_conductivity_S_m)
        error_positive_finite_float(self.conduction_channels)
        error_positive_finite_float(self.tunneling_cutoff_m)
        error_nonnegative_finite_float(self.interface_resistivity_ohm_m2)
        if self.vdw_min_gap_m <= 0.0 or self.vdw_min_gap_m >= self.vdw_equilibrium_gap_m:
            raise ValueError("Invalid van der Waals gap bounds.")
        error_positive_finite_float(self.electrode_resistance_ohm)
        if self.agglomerate_packing_vf is not None:
            error_bound_between_float(self.agglomerate_packing_vf, lower=0, upper=1)
        for angle_name, angle_val in (
            ("theta_max_iso_deg", self.theta_max_iso_deg),
            ("theta_max_aniso_deg", self.theta_max_aniso_deg),
        ):
            if not 0.0 <= angle_val <= 90.0:
                raise ValueError(f"{angle_name} must be between 0 and 90 degrees.")
        error_compare_values_float(self.v_in, self.v_out, rel_tol=1e-15)

    @property
    def effective_mean_length_m(self) -> float:
        return self.l_mean * self.pre_processing_efficiency

    @property
    def colloidal_glass_packing_cap(self) -> float:
        return float(np.clip(COLLOIDAL_GLASS_CONSTANT / self.aspect_ratio_mean, 1e-4, 0.99))

    def with_updates(self, **kwargs) -> "ConductivitySample":
        """Return a validated copy with updated fields (e.g., for a radial shell)."""
        updated = replace(self, **kwargs)
        updated._profile_cache = self._profile_cache
        return updated

    @classmethod
    def from_model_json(
            cls,
            model_json_path: str | Path,
            profile_json_paths: list[str | Path] | None = None,
            **conductivity_overrides,
    ) -> "ConductivitySample":
        """
        Load model metadata & geometry immediately, registering profile JSON paths
        without reading their arrays until requested.
        """
        model_path = Path(model_json_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"model.json not found: {model_path.resolve()}")

        model_data = json.loads(model_path.read_text(encoding="utf-8"))
        meta = model_data.get("metadata", {})
        geom = model_data["geometry"]
        conc = model_data.get("concentrations", {})
        rheo = model_data.get("rheometer", {})
        bounoua = model_data.get("bounoua_parameters", {})

        rheo_type_str = str(rheo.get("rheometer_type", "UNKNOWN")).upper()
        rheo_type = (
            RheometerType[rheo_type_str]
            if rheo_type_str in RheometerType.__members__
            else RheometerType.UNKNOWN
        )

        registered_paths: dict[float, Path] = {}
        candidates = (
            [Path(p) for p in profile_json_paths]
            if profile_json_paths is not None
            else sorted(p for p in model_path.parent.glob("*.json") if p.name != "model.json")
        )
        for p in candidates:
            parts = p.stem.split("_phi_")
            if len(parts) == 2:
                try:
                    registered_paths[float(parts[1])] = p
                    continue
                except ValueError:
                    pass
            try:
                raw_phi = json.loads(p.read_text(encoding="utf-8")).get("phi")
                if raw_phi is not None:
                    registered_paths[float(raw_phi)] = p
            except (OSError, ValueError, TypeError):
                pass

        kwargs: dict[str, Any] = {
            "title": meta.get("title", ""),
            "paper_name": meta.get("paper_name", ""),
            "matrix_name": meta.get("matrix_name", ""),
            "cnt_name": meta.get("cnt_name", ""),
            "l_min": float(geom["l_min"]),
            "l_max": float(geom["l_max"]),
            "l_mean": float(geom.get("l_mean", 0.0)),
            "d_min": float(geom["d_min"]),
            "d_max": float(geom["d_max"]),
            "d_mean": float(geom.get("d_mean", 0.0)),
            "pre_processing_efficiency": float(geom.get("pre_processing_efficiency", 1.0)),
            "density_cnt": float(geom.get("density_cnt", 0.0)),
            "density_matrix": float(geom.get("density_matrix", 0.0)),
            "is_vol_frac": bool(conc.get("is_vol_frac", True)),
            "concentrations": list(conc.get("concentrations_vol_frac", [])),
            "visc_rel_to_abs": bool(rheo.get("visc_rel_to_abs", False)),
            "rheometer_type": rheo_type,
            "shear_rate_min": float(rheo.get("shear_rate_min", 1e-2)),
            "shear_rate_max": float(rheo.get("shear_rate_max", 1e3)),
            "correction_factor": float(bounoua.get("correction_factor", 1.0)),
            "attractive_distance": float(bounoua.get("attractive_distance", 2.2e-9)),
            "hydrodynamic_distance": float(bounoua.get("hydrodynamic_distance", 8.0e-9)),
            "attractive_force": float(bounoua.get("attractive_force", 2.5e-12)),
            "profile_paths": registered_paths,
        }
        kwargs.update(model_data.get("conductivity", {}))
        kwargs.update(conductivity_overrides)
        return cls(**kwargs)

    def get_profile(self, phi: float) -> RadialFlowProfile:
        """Lazily load and cache the RadialFlowProfile closest to `phi`."""
        if not self.profile_paths:
            raise FileNotFoundError(f"No profile JSON files registered for sample '{self.title}'.")

        matched_phi = min(self.profile_paths.keys(), key=lambda k: abs(k - phi))
        if not math.isclose(matched_phi, phi, rel_tol=1e-4, abs_tol=1e-8):
            raise KeyError(f"No profile matching phi={phi}; available: {sorted(self.profile_paths)}")

        if matched_phi not in self._profile_cache:
            self._profile_cache[matched_phi] = RadialFlowProfile.from_json(self.profile_paths[matched_phi])
        return self._profile_cache[matched_phi]

    def iter_profiles(self):
        """Yield (phi, RadialFlowProfile) one at a time without loading all files at once."""
        for phi in sorted(self.profile_paths):
            yield phi, self.get_profile(phi)

OrientationProfileFn = Callable[[np.ndarray, float, ConductivitySample], np.ndarray]

def step_orientation_profile(
    agglomerate_vol_frac: np.ndarray,
    critical_agglomerate_vf: float,
    sample: ConductivitySample,
) -> np.ndarray:
    """Return isotropic angle (90 deg) when agglomerates are jammed (phi_a > crit), else anisotropic."""
    return np.where(
        agglomerate_vol_frac > critical_agglomerate_vf,
        sample.theta_max_iso_deg,
        sample.theta_max_aniso_deg,
    )

def linear_orientation_profile(
    agglomerate_vol_frac: np.ndarray,
    critical_agglomerate_vf: float,
    sample: ConductivitySample,
) -> np.ndarray:
    """Linearly interpolate polar cutoff angle from theta_max_aniso_deg (phi_a=0) to theta_max_iso_deg (phi_a>=crit)."""
    crowding_ratio = np.clip(
        agglomerate_vol_frac / max(critical_agglomerate_vf, 1e-12),
        0.0,
        1.0,
    )
    return sample.theta_max_aniso_deg + crowding_ratio * (
        sample.theta_max_iso_deg - sample.theta_max_aniso_deg
    )

