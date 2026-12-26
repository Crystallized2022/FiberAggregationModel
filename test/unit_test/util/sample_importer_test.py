import pytest
import pandas as pd
import numpy as np
from fiber_aggregation.util.sample import RheometerType
from fiber_aggregation.rheology.base_matrix import ViscosityModelType

# Replace 'your_module' with the actual module path where load_sample_from_excel lives
from fiber_aggregation.util.sample_importer import load_sample_from_excel

from pathlib import Path

# Points directly to the Excel file inside test/util/
EXCEL_PATH = Path(__file__).parent / "template.xlsx"


def test_load_sample_from_excel():
    sample = load_sample_from_excel(EXCEL_PATH)

    # 1. Metadata & numerical parameters
    assert sample.title == "template"
    assert sample.paper_name == "template"
    assert sample.matrix_name == "template"
    assert sample.cnt_name == "template"
    assert sample.l_min == pytest.approx(2e-06)
    assert sample.l_max == pytest.approx(1e-05)
    assert sample.d_min == pytest.approx(1e-08)
    assert sample.d_max == pytest.approx(3e-08)
    assert sample.pre_processing_efficiency == 1
    assert sample.density_cnt == pytest.approx(1.8)
    assert sample.density_matrix == pytest.approx(0.95)
    assert sample.shear_rate_min == pytest.approx(0.01)
    assert sample.shear_rate_max == pytest.approx(1000)

    # 2. Booleans & Enums (Sample converts wt% to vol% on init)
    assert sample.is_vol_frac is True
    assert sample.visc_rel_to_abs is False
    assert sample.rheometer_type == RheometerType.ROTATIONAL_PARALLEL_PLATE
    assert isinstance(sample.viscosity_model, ViscosityModelType["Newtonian"])

    # 3. Concentrations (converted from wt frac [0.02, 0.05] to vol frac)
    vol_002 = (0.02 / 1.8) / ((0.02 / 1.8) + (0.98 / 0.95))
    vol_005 = (0.05 / 1.8) / ((0.05 / 1.8) + (0.95 / 0.95))
    assert sample.concentrations == pytest.approx([vol_002, vol_005])

    # 4. Neat matrix data (Newtonian)
    neat_shear, neat_visc = sample.neat_data
    np.testing.assert_allclose(neat_shear, np.array([1.0]))
    np.testing.assert_allclose(neat_visc, np.array([12.33]))

    # 5. CNT experimental data (keys are converted volume fractions)
    keys = sorted(sample.data.keys())
    assert keys == pytest.approx([vol_002, vol_005])

    sr_002, visc_002 = sample.data[keys[0]]
    assert len(sr_002) == 20
    assert sr_002[0] == pytest.approx(0.01)
    assert visc_002[0] == pytest.approx(2123.20376957526)
    assert sr_002[-1] == pytest.approx(98.8721303125242)
    assert visc_002[-1] == pytest.approx(16.5129469336505)
    assert np.all(np.diff(sr_002) >= 0)

    sr_005, visc_005 = sample.data[keys[1]]
    assert len(sr_005) == 20
    assert sr_005[0] == pytest.approx(0.01)
    assert visc_005[0] == pytest.approx(14657.9128877866)
    assert sr_005[-1] == pytest.approx(101.140735699646)
    assert visc_005[-1] == pytest.approx(33.2939761780214)
    assert np.all(np.diff(sr_005) >= 0)