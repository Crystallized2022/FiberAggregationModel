import json
import numpy as np
import pytest

from fiber_aggregation.poiseuille.model_loader import (
    _normalize_model_json,
    build_matrix_model,
    load_flow_results,
    load_models,
)
from fiber_aggregation.rheology.base_matrix import CrossModel, NewtonianModel
from fiber_aggregation.rheology.export_rheology import export_models
from fiber_aggregation.util.sample import Sample


# ==========================================
# Fixtures
# ==========================================
@pytest.fixture
def nested_model_cfg():
    return {
        "metadata": {"title": "Sample Alpha"},
        "geometry": {"aspect_ratio_mean": 50.0, "d_mean": 1e-5},
        "bounoua_parameters": {
            "attractive_force": 1.5e-9,
            "correction_factor": 0.85,
        },
        "matrix_model": {
            "type": "Newtonian",
            "parameters": {"zero_shear_rate": 100.0},
        },
        "concentrations": {"concentrations_vol_frac": [0.01, 0.02, 0.05]},
    }


@pytest.fixture
def flat_model_cfg():
    return {
        "aspect_ratio_mean": 30.0,
        "diameter_mean_m": 2e-5,
        "F_A_N": 2.0e-9,
        "kappa": 0.9,
        "hydrodynamic_distance": 1.2e-5,
        "matrix_model_type": "PowerLaw",
        "matrix_parameters": {"consistency": 50.0, "shear_thinning_index": 0.7},
        "concentrations_vol_frac": [0.01, 0.03],
    }


# ==========================================
# _normalize_model_json tests
# ==========================================
def test_normalize_nested_json_complete(nested_model_cfg):
    result = _normalize_model_json(nested_model_cfg, "fallback_folder")
    assert result["sample_title"] == "Sample Alpha"
    assert result["aspect_ratio_mean"] == 50.0
    assert result["diameter_mean_m"] == 1e-5
    assert result["F_A_N"] == 1.5e-9
    assert result["kappa"] == 0.85
    assert result["hydrodynamic_distance"] == pytest.approx(0.6e-5)
    assert result["matrix_model_type"] == "Newtonian"
    assert result["matrix_parameters"] == {"zero_shear_rate": 100.0}
    assert result["concentrations_vol_frac"] == [0.01, 0.02, 0.05]


def test_normalize_nested_json_fallbacks():
    raw_cfg = {
        "geometry": {"aspect_ratio_mean": 40.0, "d_mean": 1e-5},
        "fitted_parameters": {
            "attractive_force": 1e-9,
            "correction_factor": 0.5,
            "hydrodynamic_distance": 9.9e-6,
        },
        "matrix_model": {"type": "Carreau", "parameters": {}},
        "concentrations_vol_frac": [0.05],
    }
    result = _normalize_model_json(raw_cfg, "folder_name_fallback")

    assert result["sample_title"] == "folder_name_fallback"
    assert result["hydrodynamic_distance"] == 9.9e-6
    assert result["concentrations_vol_frac"] == [0.05]


def test_normalize_flat_json_does_not_mutate_input(flat_model_cfg):
    result = _normalize_model_json(flat_model_cfg, "flat_sample")

    assert result["sample_title"] == "flat_sample"
    assert result["aspect_ratio_mean"] == 30.0
    assert "sample_title" not in flat_model_cfg


# ==========================================
# load_models tests
# ==========================================
def test_load_models_all(tmp_path, nested_model_cfg, flat_model_cfg):
    dir_a = tmp_path / "SampleA"
    dir_b = tmp_path / "SampleB"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "model.json").write_text(json.dumps(nested_model_cfg), encoding="utf-8")
    (dir_b / "model.json").write_text(json.dumps(flat_model_cfg), encoding="utf-8")

    models = load_models(directory=tmp_path, sample_names=None)

    assert len(models) == 2
    assert models[0]["sample_title"] == "Sample Alpha"
    assert models[1]["sample_title"] == "SampleB"


def test_load_models_specific_samples_and_direct_file(tmp_path, nested_model_cfg, flat_model_cfg):
    dir_a = tmp_path / "PBSA-1"
    dir_b = tmp_path / "PBSA-2"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "model.json").write_text(json.dumps(nested_model_cfg), encoding="utf-8")
    file_b = dir_b / "model.json"
    file_b.write_text(json.dumps(flat_model_cfg), encoding="utf-8")

    models_by_name = load_models(directory=tmp_path, sample_names=["PBSA-2"])
    assert len(models_by_name) == 1
    assert models_by_name[0]["sample_title"] == "PBSA-2"

    models_by_file = load_models(directory=tmp_path, sample_names=["PBSA-2/model.json"])
    assert len(models_by_file) == 1
    assert models_by_file[0]["sample_title"] == "PBSA-2"


def test_load_models_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model directory not found"):
        load_models(directory=tmp_path / "non_existent")

    with pytest.raises(FileNotFoundError, match="No model.json files found"):
        load_models(directory=tmp_path)

    with pytest.raises(FileNotFoundError, match="Exported model not found: MISSING"):
        load_models(directory=tmp_path, sample_names=["MISSING"])


# ==========================================
# load_flow_results tests
# ==========================================
def test_load_flow_results_success_and_missing(tmp_path):
    payload = {
        "title": "PBSA-2",
        "pressure_drop_Pa": [100.0, 200.0, 400.0],
        "flow_rate_m3_s": [1e-6, 2e-6, 4e-6],
        "radius_m": 0.005,
    }
    json_path = tmp_path / "flow_results.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_flow_results(json_path)

    assert loaded["title"] == "PBSA-2"
    assert loaded["radius_m"] == 0.005
    assert isinstance(loaded["pressure_drop_Pa"], np.ndarray)
    assert loaded["pressure_drop_Pa"].dtype == np.float64
    np.testing.assert_allclose(loaded["pressure_drop_Pa"], [100.0, 200.0, 400.0])

    with pytest.raises(FileNotFoundError, match="Flow result file not found"):
        load_flow_results(tmp_path / "does_not_exist.json")


# ==========================================
# build_matrix_model & export round-trip tests
# ==========================================
def test_build_matrix_model_real_models():
    newtonian_data = {
        "matrix_model_type": "Newtonian",
        "matrix_parameters": {"zero_shear_rate": 250.0},
    }
    newtonian_model = build_matrix_model(newtonian_data)
    assert isinstance(newtonian_model, NewtonianModel)
    np.testing.assert_allclose(
        newtonian_model.viscosity_model(np.array([0.1, 10.0])),
        [250.0, 250.0],
    )

    cross_data = {
        "matrix_model_type": "Cross",
        "matrix_parameters": {
            "zero_shear_rate": 1200.0,
            "relaxation_time": 0.01,
            "shear_thinning_index": 0.35,
        },
    }
    cross_model = build_matrix_model(cross_data)
    assert isinstance(cross_model, CrossModel)
    assert cross_model.params["zero_shear_rate"] == pytest.approx(1200.0)


def test_build_matrix_model_unknown_type():
    model_data = {
        "matrix_model_type": "INVALID_MODEL",
        "matrix_parameters": {},
    }
    with pytest.raises(ValueError, match="Unknown matrix type: INVALID_MODEL"):
        build_matrix_model(model_data)


def test_export_and_reload_roundtrip(tmp_path):
    neat_gamma = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    neat_eta = np.full_like(neat_gamma, 500.0)
    sample = Sample(
        title="RoundTripSample",
        l_min=1e-6,
        l_max=1e-6,
        d_min=1e-8,
        d_max=1e-8,
        is_vol_frac=True,
        concentrations=[0.005],
        viscosity_model=NewtonianModel(zero_shear_rate=500.0),
        neat_data=(neat_gamma, neat_eta),
        data={},
    )
    results = {
        "RoundTripSample": {
            "attractive_force": 2.5e-11,
            "correction_factor": 0.04,
            "rmse": 0.06,
        }
    }

    export_models([sample], results, output_dir=tmp_path)
    loaded_models = load_models(directory=tmp_path, sample_names=["RoundTripSample"])

    assert len(loaded_models) == 1
    reloaded = loaded_models[0]
    assert reloaded["sample_title"] == "RoundTripSample"
    assert reloaded["F_A_N"] == pytest.approx(2.5e-11)
    assert reloaded["kappa"] == pytest.approx(0.04)

    rebuilt_matrix = build_matrix_model(reloaded)
    assert isinstance(rebuilt_matrix, NewtonianModel)
    assert rebuilt_matrix.params["zero_shear_rate"] == pytest.approx(500.0)
