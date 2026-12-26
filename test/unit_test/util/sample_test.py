import numpy as np
import pytest
from fiber_aggregation.util.constant import HAMAKER_CONSTANT
from fiber_aggregation.util.sample import Sample
from unittest.mock import MagicMock, patch
from typing import Any

# Fixture
@pytest.fixture
def base_sample_kwargs() -> dict[str, Any]:
    """Minimal sample"""
    return {
        "title": "Test",
        "l_min": 1e-6,
        "l_max": 1e-6,
        "d_min": 10e-9,
        "d_max": 10e-9,
        "density_cnt": 2.1,
        "density_matrix": 1.15,
    }

@pytest.fixture
def mock_base_matrix():
    """
    Mock for BaseMatrix
    """
    with patch("fiber_aggregation.util.sample.BaseMatrix") as mock_cls:
        instance = MagicMock()
        # Simulate a constant Newtonian matrix of 2.0 Pa.s
        instance.viscosity_model.side_effect = lambda sr: np.full_like(sr,
                                                                       fill_value=2.0,
                                                                       dtype=np.float64)
        instance.fit_result = None
        mock_cls.return_value = instance
        yield mock_cls, instance

# Dimension and validation tests

def test_single_dimension():
    """
    All dimensions should be passed. Single dimension input should raise ValueError.
    """
    with pytest.raises(ValueError):
        Sample(l_min=2e-6, d_max=20e-9)

def test_swapped_bounds_auto_corrected():
    """
    If min > max for length, diameter, or shear rate, they should swap.
    """
    s = Sample(l_min=5e-6,
               l_max=1e-6,
               d_min=50e-9,
               d_max=10e-9,
               shear_rate_min=1e3,
               shear_rate_max=1e-2,)
    assert s.l_min == 1e-6 and s.l_max == 5e-6
    assert s.d_min == 10e-9 and s.d_max == 50e-9
    assert s.shear_rate_min == 1e-2 and s.shear_rate_max == 1e3

@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"l_min": 0.0, "l_max": 0.0, "d_min": 10e-9},
        {"l_min": 1e-6, "d_min": 0.0, "d_max": 0.0},
        {"l_min": -1e-6, "d_min": 10e-9},
        {"l_min": 1e-6, "d_min": 10e-9, "shear_rate_min": -1.0},
        {"l_min": 1e-6, "d_min": 10e-9, "shear_rate_min": 10.0, "shear_rate_max": 10.0},
        {"l_min": 1e-6, "d_min": 10e-9, "attractive_distance": 0.0},
    ],
)
def test_invalid_inputs_raise_value_error(bad_kwargs):
    with pytest.raises(ValueError,):
        Sample(**bad_kwargs)

# Aspect ratio and Weibull tests

def test_monodisperse_aspect_ratio_and_efficiency(base_sample_kwargs):
    base_sample_kwargs["pre_processing_efficiency"] = 0.75
    s = Sample(**base_sample_kwargs)
    assert s.l_mean == pytest.approx(1e-6)
    assert s.d_mean == pytest.approx(10e-9)
    assert s.aspect_ratio_mean == pytest.approx(75)

def test_polydisperse_weibull_aspect_ratio():
    """
    Verify the bounds of Weibull mean L, mean D, and mean aspect ratio.
    """
    s = Sample(l_min=0.5e-6, l_max=5.0e-6, d_min=10e-9, d_max=30e-9)

    assert s.l_min < s.l_mean < s.l_max
    assert s.d_min < s.d_mean < s.d_max
    # Because E[1/D] > 1/E[D] by Jensen's inequality, E[L/D] > l_mean / d_mean
    assert s.aspect_ratio_mean > (s.l_mean / s.d_mean)

def test_weibull_divergent_diameter_raises():
    """
    Very wide diameter bounds yield shape factor k_D <= 1 -> E[1/D] diverges
    """
    with pytest.raises(ValueError,):
        Sample(l_min=1e-6, d_min=1e-9, d_max=1000e-9)

# Concentration and unit conversion tests

def test_weight_to_volume_fraction_conversion(base_sample_kwargs):
    w1, w2 = 0.01, 0.05
    sr = np.array([1.0, 10.0])
    visc = np.array([5.0, 3.0])

    base_sample_kwargs.update(
        is_vol_frac=False,
        concentrations=[w1, w2],
        data={w1: (sr, visc)}
    )

    s = Sample(**base_sample_kwargs)

    rho_c, rho_m = 2.1, 1.15
    expected_vf1 = (w1 / rho_c) / (w1 / rho_c + (1 - w1) / rho_m)
    expected_vf2 = (w2 / rho_c) / (w2 / rho_c + (1 - w2) / rho_m)

    assert s.is_vol_frac is True
    assert s.concentrations == pytest.approx([expected_vf1, expected_vf2])
    assert list(s.data.keys())[0] == pytest.approx(expected_vf1)

def test_volume_fraction_flag_skips_conversion(base_sample_kwargs):
    base_sample_kwargs.update(
        is_vol_frac=True,
        concentrations=[0.01, 0.02],
        density_cnt=0.0,
        density_matrix=0.0,
    )
    s = Sample(**base_sample_kwargs)
    assert s.concentrations == [0.01, 0.02]

def test_missing_density_for_weight_conversion_raises(base_sample_kwargs):
    base_sample_kwargs.update(
        is_vol_frac=False,
        concentrations=[0.01],
        density_cnt=0.0,
    )
    with pytest.raises(ValueError):
        Sample(**base_sample_kwargs)

# Attractive force and rheology tests

def test_attractive_force_calculation(base_sample_kwargs):
    base_sample_kwargs["d_min"] = 20e-9
    base_sample_kwargs["d_max"] = 20e-9
    base_sample_kwargs["attractive_distance"] = 2.0e-9

    s = Sample(**base_sample_kwargs)
    expected_force = HAMAKER_CONSTANT / 12 * 20e-9 / (2.0e-9 ** 2)
    assert s.attractive_force == pytest.approx(expected_force)

def test_viscosity_rel_to_abs_conversion(base_sample_kwargs, mock_base_matrix):
    mock_cls, _ = mock_base_matrix
    dummy_model = MagicMock()

    sr = np.array([0.1, 1.0, 10.0])
    rel_visc = np.array([1.5, 2.0, 3.0])

    base_sample_kwargs.update(
        is_vol_frac=True,
        viscosity_model=dummy_model,
        visc_rel_to_abs=True,
        data={0.01: (sr, rel_visc)},
    )

    s = Sample(**base_sample_kwargs)

    mock_cls.assert_called_once_with(model=dummy_model, neat_data=None)
    out_sr, out_abs_visc = s.data[0.01]
    np.testing.assert_array_equal(out_sr, sr)
    # Mock matrix viscosity is 2.0 -> [1.5, 2.0, 3.0] * 2.0 = [3.0, 4.0, 6.0]
    np.testing.assert_allclose(out_abs_visc, np.array([3.0, 4.0, 6.0]))

def test_visc_rel_to_abs_without_model_raises(base_sample_kwargs):
    base_sample_kwargs.update(
        viscosity_model=None,
        visc_rel_to_abs=True
    )
    with pytest.raises(ValueError):
        Sample(**base_sample_kwargs)

def test_mismatched_data_array_shapes_raises(base_sample_kwargs, mock_base_matrix):
    base_sample_kwargs.update(
        is_vol_frac=True,
        viscosity_model=MagicMock(),
        visc_rel_to_abs=True,
        data={0.01: (np.array([1.0, 2.0]), np.array([1.5]))}
    )
    with pytest.raises(ValueError):
        Sample(**base_sample_kwargs)

def test_print_sample_smoke(base_sample_kwargs, capsys):
    s = Sample(**base_sample_kwargs)
    s.print_sample()
    captured = capsys.readouterr()
    assert "SAMPLE: Test" in captured.out
    assert "aspect_ratio_mean: 100.0" in captured.out