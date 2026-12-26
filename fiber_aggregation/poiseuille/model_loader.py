import json
from pathlib import Path
from typing import Iterable
import numpy as np
from fiber_aggregation.rheology.base_matrix import ViscosityModelType
from fiber_aggregation.util.constant import DEFAULT_MODEL_DIR


def _normalize_model_json(raw_cfg: dict,
                          folder_name: str
                          ) -> dict:
    """
    Converts JSON file into normalized sample keys without mutating the input dict.
    """
    if "geometry" not in raw_cfg:
        return {
            **raw_cfg,
            "sample_title": raw_cfg.get("sample_title", folder_name),
        }

    meta = raw_cfg.get("metadata", {})
    geom = raw_cfg["geometry"]
    bounoua = raw_cfg.get("bounoua_parameters") or raw_cfg["fitted_parameters"]
    mat = raw_cfg["matrix_model"]
    conc = raw_cfg.get("concentrations", {})

    return {
        "sample_title": meta.get("title", raw_cfg.get("title", folder_name)),
        "aspect_ratio_mean": geom["aspect_ratio_mean"],
        "diameter_mean_m": geom["d_mean"],
        "density_cnt": geom["density_cnt"],
        "density_matrix": geom["density_matrix"],
        "F_A_N": bounoua["attractive_force"],
        "kappa": bounoua["correction_factor"],
        "hydrodynamic_distance": bounoua.get("hydrodynamic_distance", 0.6 * geom["d_mean"]),
        "matrix_model_type": mat["type"],
        "matrix_parameters": mat["parameters"],
        "concentrations_vol_frac": conc.get(
            "concentrations_vol_frac", raw_cfg.get("concentrations_vol_frac", [])
        ),
    }


def load_models(directory: str | Path = DEFAULT_MODEL_DIR,
                sample_names: Iterable[str] | None = None,
                ) -> list[dict]:
    """
    Load selected or all exported <directory>/<sample>/model.json files.
    Pass `sample_names=None` for all models, or `sample_names=["PBSA"]` for specific ones.
    """
    directory_path = Path(directory)
    if not directory_path.exists():
        raise FileNotFoundError(f"Model directory not found: {directory_path.resolve()}")

    if sample_names is None:
        json_files = sorted(directory_path.glob("*/model.json"))
    else:
        json_files = []
        for name in sample_names:
            folder = directory_path / str(name)
            json_file = folder / "model.json" if folder.is_dir() else folder
            if not json_file.is_file():
                raise FileNotFoundError(f"Exported model not found: {name}")
            json_files.append(json_file)

    if not json_files:
        raise FileNotFoundError(f"No model.json files found in {directory_path.resolve()}")

    loaded = []
    for filepath in json_files:
        with open(filepath, "r", encoding="utf-8") as fp:
            raw_cfg = json.load(fp)
        model_data = _normalize_model_json(raw_cfg, filepath.parent.name)
        loaded.append(model_data)
        print(f"[OK] Loaded model: {model_data['sample_title']}")

    return loaded


def load_flow_results(filepath: str | Path) -> dict:
    """
    Load exported Poiseuille flow JSON results back into NumPy arrays.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Flow result file not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    for key, val in data.items():
        if isinstance(val, list):
            data[key] = np.asarray(val, dtype=np.float64)

    return data


def build_matrix_model(model_data: dict):
    """
    Reconstruct the exact fitted matrix rheology model from normalized model data.
    """
    matrix_type = model_data["matrix_model_type"]
    m_params = model_data.get("matrix_parameters", {})

    if matrix_type not in ViscosityModelType:
        raise ValueError(f"Unknown matrix type: {matrix_type}")

    return ViscosityModelType[matrix_type](**m_params)
