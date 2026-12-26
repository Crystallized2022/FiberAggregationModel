import math
import warnings
import numpy as np
import pytest

from fiber_aggregation.util.constant import (
    ELEMENTARY_CHARGE,
    ELECTRON_MASS,
    EV_TO_JOULES,
    PLANCK_CONSTANT,
)
from fiber_aggregation.util.sample import ConductivitySample
from fiber_aggregation.conductivity.physics import (
    _solve_junction_deformation_cached,
    _wkb_decay_length_m,
    compute_junction_resistances,
    solve_junction_deformation,
)


@pytest.fixture
def base_sample() -> ConductivitySample:
    return ConductivitySample(
        l_min=1.0e-7,
        l_max=1.0e-6,
        d_min=9.5e-9,
        d_max=9.5e-9,
        conduction_channels=10,
        intrinsic_conductivity_S_m=1.0e3,
        conductivity_deformation_rate=5.0,
        work_function_deformation_rate_eV=-7.5,
        cnt_work_function_eV=4.7,
        polymer_barrier_offset_eV=2.4,
        vdw_equilibrium_gap_m=0.34e-9,
        vdw_min_gap_m=0.26e-9,
        tunneling_cutoff_m=1.0e-9,
        interface_resistivity_ohm_m2=0.0,
        wall_spring_constant=1.12e5,
        lj_well_depth=92.0,
        lj_zero_crossing_nm=0.3029,
    )


@pytest.fixture(autouse=True)
def clear_deformation_cache():
    _solve_junction_deformation_cached.cache_clear()
    yield
    _solve_junction_deformation_cached.cache_clear()


# ---------------------------------------------------------------------------
# 1. WKB Decay Length Tests
# ---------------------------------------------------------------------------

class TestWkbDecayLength:
    def test_decay_length_is_positive_and_inversely_proportional_to_sqrt_barrier(self):
        l_1ev = _wkb_decay_length_m(1.0)
        l_4ev = _wkb_decay_length_m(4.0)
        assert l_1ev > 0.0
        assert l_4ev == pytest.approx(0.5 * l_1ev, rel=1e-12)

    def test_nonpositive_barrier_raises_value_error(self):
        with pytest.raises(ValueError):
            _wkb_decay_length_m(0.0)
        with pytest.raises(ValueError):
            _wkb_decay_length_m(-1.5)


# ---------------------------------------------------------------------------
# 2. Mechanical Deformation Solver Tests
# ---------------------------------------------------------------------------

class TestSolveJunctionDeformation:
    def test_no_deformation_at_or_beyond_vdw_threshold(self, base_sample: ConductivitySample):
        d_thresh = base_sample.d_mean + base_sample.vdw_equilibrium_gap_m

        for dist in (d_thresh, d_thresh + 0.1e-9, d_thresh + 2.0e-9):
            diameter_nm, gap_nm, strain = solve_junction_deformation(dist, base_sample)
            assert diameter_nm == pytest.approx(base_sample.d_mean * 1e9)
            assert gap_nm == pytest.approx(base_sample.vdw_equilibrium_gap_m * 1e9)
            assert strain == pytest.approx(0.0)

    def test_compression_monotonically_reduces_gap_toward_floor(
        self, base_sample: ConductivitySample
    ):
        D = base_sample.d_mean
        d_vdw = base_sample.vdw_equilibrium_gap_m

        distances = [D + 0.9 * d_vdw, D + 0.5 * d_vdw, D, D - 0.5e-9]
        gaps = []
        strains = []

        for dist in distances:
            _, gap_nm, strain = solve_junction_deformation(dist, base_sample)
            gaps.append(gap_nm)
            strains.append(strain)

        assert all(0.26 <= g <= 0.34 for g in gaps)
        assert gaps == sorted(gaps, reverse=True)
        assert strains == sorted(strains)
        assert strains[-1] > 0.0

    def test_extreme_overlap_emits_warning_and_clamps_diameter(
        self, base_sample: ConductivitySample, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("fiber_aggregation.conductivity.physics.WARNING_ON", True)
        small_tube_sample = base_sample.with_updates(
            d_min=1.0e-9,
            d_max=1.0e-9,
            vdw_equilibrium_gap_m=0.85e-9,
            vdw_min_gap_m=0.80e-9,
        )

        with pytest.warns(RuntimeWarning, match="Extreme CNT overlap detected"):
            diameter_nm, _, strain = solve_junction_deformation(0.0, small_tube_sample)

        assert diameter_nm == pytest.approx(0.2 * small_tube_sample.d_mean * 1e9)
        assert strain == pytest.approx(0.8)


    def test_quantized_cache_records_hits(self, base_sample: ConductivitySample):
        dist = base_sample.d_mean + base_sample.vdw_equilibrium_gap_m - 0.02e-9
        first = solve_junction_deformation(dist, base_sample)
        second = solve_junction_deformation(dist, base_sample)

        assert first == second
        assert _solve_junction_deformation_cached.cache_info().hits >= 1

# ---------------------------------------------------------------------------
# 3. Three-Regime WKB Tunneling & Contact Resistance Tests
# ---------------------------------------------------------------------------

class TestTunnelingContactResistance:
    def test_beyond_cutoff_returns_infinite_contact_resistance(
        self, base_sample: ConductivitySample
    ):
        d_beyond = base_sample.d_mean + base_sample.tunneling_cutoff_m + 1e-12
        rc, r_def = compute_junction_resistances(d_beyond, math.pi / 2.0, base_sample)
        assert math.isinf(rc)
        assert r_def == pytest.approx(0.0)

    def test_regime_1_deformed_vdw_contact_exact_formula(self, base_sample: ConductivitySample):
        dist = base_sample.d_mean + 0.10e-9  # Inside D + d_vdw
        rc, r_def = compute_junction_resistances(dist, math.pi / 2.0, base_sample)

        _, gap_nm, eps = solve_junction_deformation(dist, base_sample)
        w_prime = base_sample.cnt_work_function_eV + base_sample.work_function_deformation_rate_eV * eps
        decay_len = PLANCK_CONSTANT / math.sqrt(8.0 * ELECTRON_MASS * w_prime * EV_TO_JOULES)
        transmission = math.exp(-(gap_nm * 1e-9) / decay_len)
        expected_rc = (PLANCK_CONSTANT / (2.0 * ELEMENTARY_CHARGE**2)) / (
            base_sample.conduction_channels * transmission
        )

        assert rc == pytest.approx(expected_rc, rel=1e-12)
        assert r_def > 0.0

    def test_regime_2_polymer_excluded_gap_exact_formula(self, base_sample: ConductivitySample):
        # D + d_vdw < dist <= D + 2 * d_vdw
        dist = base_sample.d_mean + 1.5 * base_sample.vdw_equilibrium_gap_m
        rc, r_def = compute_junction_resistances(dist, math.pi / 2.0, base_sample)

        decay_len = PLANCK_CONSTANT / math.sqrt(
            8.0 * ELECTRON_MASS * base_sample.cnt_work_function_eV * EV_TO_JOULES
        )
        surface_gap = dist - base_sample.d_mean
        transmission = math.exp(-surface_gap / decay_len)
        expected_rc = (PLANCK_CONSTANT / (2.0 * ELEMENTARY_CHARGE**2)) / (
            base_sample.conduction_channels * transmission
        )

        assert rc == pytest.approx(expected_rc, rel=1e-12)
        assert r_def == pytest.approx(0.0)

    def test_regime_3_polymer_film_gap_exact_formula(self, base_sample: ConductivitySample):
        # D + 2 * d_vdw < dist <= D + d_cutoff
        dist = base_sample.d_mean + 0.85e-9
        rc, r_def = compute_junction_resistances(dist, math.pi / 2.0, base_sample)

        d_vdw = base_sample.vdw_equilibrium_gap_m
        lambda_cnt = PLANCK_CONSTANT / math.sqrt(
            8.0 * ELECTRON_MASS * base_sample.cnt_work_function_eV * EV_TO_JOULES
        )
        barrier_diff = base_sample.cnt_work_function_eV - base_sample.polymer_barrier_offset_eV
        lambda_diff = PLANCK_CONSTANT / math.sqrt(
            8.0 * ELECTRON_MASS * barrier_diff * EV_TO_JOULES
        )
        poly_thickness = dist - base_sample.d_mean - 2.0 * d_vdw
        transmission = math.exp(-(poly_thickness / lambda_diff) - (2.0 * d_vdw / lambda_cnt))
        expected_rc = (PLANCK_CONSTANT / (2.0 * ELEMENTARY_CHARGE**2)) / (
            base_sample.conduction_channels * transmission
        )

        assert rc == pytest.approx(expected_rc, rel=1e-12)
        assert r_def == pytest.approx(0.0)

    def test_interface_resistivity_adds_series_sheath_resistance(
        self, base_sample: ConductivitySample
    ):
        dist = base_sample.d_mean + 0.5e-9
        rc_bare, _ = compute_junction_resistances(dist, math.pi / 2.0, base_sample)

        rho_int = 1.0e-12  # Ohm * m^2
        sheath_sample = base_sample.with_updates(interface_resistivity_ohm_m2=rho_int)
        rc_sheath, _ = compute_junction_resistances(dist, math.pi / 2.0, sheath_sample)

        cnt_area = math.pi * (0.5 * base_sample.d_mean) ** 2
        expected_addition = (2.0 * rho_int) / cnt_area
        assert rc_sheath == pytest.approx(rc_bare + expected_addition, rel=1e-12)

    def test_more_conduction_channels_reduce_bare_resistance(
        self, base_sample: ConductivitySample
    ):
        dist = base_sample.d_mean + 0.5e-9
        rc_orig, _ = compute_junction_resistances(dist, math.pi / 4.0, base_sample)

        double_channel_sample = base_sample.with_updates(
            conduction_channels=base_sample.conduction_channels * 2
        )
        rc_double, _ = compute_junction_resistances(dist, math.pi / 4.0, double_channel_sample)
        assert rc_double == pytest.approx(rc_orig / 2.0)

    def test_contact_resistance_increases_monotonically_with_distance(
        self, base_sample: ConductivitySample
    ):
        D = base_sample.d_mean
        distances = np.linspace(D - 0.1e-9, D + 0.99e-9, 25)
        rc_values = [
            compute_junction_resistances(float(d), math.pi / 2.0, base_sample)[0]
            for d in distances
        ]
        assert all(np.isfinite(rc) and rc > 0.0 for rc in rc_values)
        assert rc_values == sorted(rc_values)

    def test_nonpositive_barrier_returns_infinite_resistance(
        self, base_sample: ConductivitySample
    ):
        bad_barrier_sample = base_sample.with_updates(polymer_barrier_offset_eV=4.7)
        dist_regime_3 = base_sample.d_mean + 0.85e-9
        rc, r_def = compute_junction_resistances(dist_regime_3, math.pi / 2.0, bad_barrier_sample)
        assert math.isinf(rc)
        assert r_def == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Deformation Resistance & Crossing Angle Tests (Gong et al. Fig. 6)
# ---------------------------------------------------------------------------

class TestDeformationIntrinsicResistance:
    def test_crossing_angle_minimum_at_90_deg_and_symmetry(
        self, base_sample: ConductivitySample
    ):
        dist = base_sample.d_mean + 0.05e-9  # Deformed contact

        rc_90, r_def_90 = compute_junction_resistances(dist, math.radians(90.0), base_sample)
        rc_45, r_def_45 = compute_junction_resistances(dist, math.radians(45.0), base_sample)
        rc_135, r_def_135 = compute_junction_resistances(dist, math.radians(135.0), base_sample)
        rc_15, r_def_15 = compute_junction_resistances(dist, math.radians(15.0), base_sample)

        assert rc_90 == pytest.approx(rc_45) == pytest.approx(rc_15)
        assert 0.0 < r_def_90 < r_def_45 < r_def_15
        assert r_def_45 == pytest.approx(r_def_135)

    def test_parallel_tubes_singularity_is_safely_clamped(
        self, base_sample: ConductivitySample
    ):
        dist = base_sample.d_mean + 0.05e-9
        rc_zero, r_def_zero = compute_junction_resistances(dist, 0.0, base_sample)
        rc_tiny, r_def_tiny = compute_junction_resistances(dist, 1e-6, base_sample)

        assert np.isfinite(rc_zero)
        assert np.isfinite(r_def_zero) and r_def_zero > 0.0
        assert r_def_zero == pytest.approx(r_def_tiny)
