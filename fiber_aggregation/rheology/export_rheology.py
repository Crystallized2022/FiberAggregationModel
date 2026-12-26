"""

export_rheology.py
=====

Export the rheological model for other files to use.

"""
import numpy as np
from fiber_aggregation.rheology.stress_shear_rate_solver import predict_viscosity
from fiber_aggregation.rheology.data_fitting import fit_sample
from fiber_aggregation.util.sample_importer import load_sample_from_excel
from fiber_aggregation.util.constant import  DEFAULT_DATA_DIR
from fiber_aggregation.util.sample import Sample, RheometerType
from fiber_aggregation.rheology.base_matrix import ViscosityModelType, BaseMatrix
from fiber_aggregation.rheology.microstructure import MicrostructureModel
from typing import Iterable
from pathlib import Path
import time
import json
import pandas as pd


# ==========================================
# 1. Load benchmark
# ==========================================

def load_all_samples(directory: str | Path = DEFAULT_DATA_DIR,
                     filenames: Iterable[str] | None = None,):
    """
    Load selected / all .xlsx files
    """
    directory_path = Path(directory)
    if not directory_path.exists():
        raise FileNotFoundError(f"Experimental data directory not found: "
                                f"{directory_path.resolve()}")
    # Find Excel files
    if filenames is None:
        excel_files = sorted(directory_path.glob("*.xlsx"))
    else:
        excel_files = []
        for filename in filenames:
            filename = Path(filename)
            if filename.suffix.lower() != ".xlsx":
                filename = filename.with_suffix(".xlsx")
            filepath = directory_path / filename.name
            if not filepath.is_file():
                raise FileNotFoundError(f"Excel file not found: {filename}")
            excel_files.append(filepath)
    # Ignore temporary Excel files
    excel_files = [f for f in excel_files if not f.name.startswith("~$")]
    if not excel_files:
        raise FileNotFoundError(f"No Excel file found in {directory_path.resolve()}")
    # Load samples
    samples = []
    for filepath in excel_files:
        try:
            sample = load_sample_from_excel(filepath)
            if not sample.title:
                sample.title = filepath.stem
            samples.append(sample)
            print(f"[OK] Loaded: {filepath.name}")
        except Exception as error:
            print(
                f"[FAILED] {filepath.name}\n"
                f"Reason: {type(error).__name__}: {error}"
            )
    if not samples:
        raise RuntimeError("No samples could be loaded successfully.")
    print("\n" + "=" * 50)
    print(f"Successfully loaded {len(samples)} samples")
    print("=" * 50)

    return samples

def export_models(samples: list[Sample],
                  results: dict,
                  output_dir: str | Path,
                  ) -> None:
    """
    Export each fitted sample into its own subfolder:
        <output_dir>/<sample.title>/model.json
        <output_dir>/<sample.title>/curves.csv
    """
    base_path = Path(output_dir).resolve()
    base_path.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        name = sample.title
        if name not in results:
            print(f"Skipping {name}:no fitting results.")
            continue

        res = results[name]
        sample_dir = base_path / name
        sample_dir.mkdir(parents=True, exist_ok=True)

        matrix_params = {}
        if sample.matrix_rheology is not None and \
            sample.matrix_rheology.fit_result is not None:
            matrix_params = {
                k: float(v) for k, v in sample.matrix_rheology.get_parameters().items()
            }

        model_param = {
            "metadata": {
                "title": sample.title,
                "paper_name": sample.paper_name,
                "matrix_name": sample.matrix_name,
                "cnt_name": sample.cnt_name,
            },
            "geometry": {
                "l_min": float(sample.l_min),
                "l_max": float(sample.l_max),
                "l_mean": float(sample.l_mean),
                "d_min": float(sample.d_min),
                "d_max": float(sample.d_max),
                "d_mean": float(sample.d_mean),
                "aspect_ratio_mean": float(sample.aspect_ratio_mean),
                "pre_processing_efficiency": float(sample.pre_processing_efficiency),
                "density_cnt": float(sample.density_cnt),
                "density_matrix": float(sample.density_matrix),
            },
            "concentrations": {
                "is_vol_frac": bool(sample.is_vol_frac),
                "concentrations_vol_frac": [float(c) for c in sample.concentrations],
            },
            "rheometer": {
                "rheometer_type": sample.rheometer_type.name,
                "visc_rel_to_abs": bool(sample.visc_rel_to_abs),
                "shear_rate_min": float(sample.shear_rate_min),
                "shear_rate_max": float(sample.shear_rate_max),
            },
            "bounoua_parameters": {
                "attractive_force": float(res["attractive_force"]),
                "correction_factor": float(res["correction_factor"]),
                "attractive_distance": float(sample.attractive_distance),
                "hydrodynamic_distance": float(sample.hydrodynamic_distance),
                "log10_rmse": float(res["rmse"]),
            },
            "matrix_model": {
                "type": next(k for k, cls in ViscosityModelType.items() if isinstance(sample.viscosity_model, cls)),
                "parameters": matrix_params,
            },
        }

        json_file = sample_dir / "model.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(model_param, f, indent=4)

        # Save dense curves (viscosity + aggregate fraction)
        gamma_dense = np.geomspace(sample.shear_rate_min, sample.shear_rate_max, 250)
        curve_dict = {"Shear_rate_1_s": gamma_dense}

        if sample.matrix_rheology is not None:
            curve_dict["Neat_polymer_fit_Pa_s"] = \
                sample.matrix_rheology.viscosity_model(gamma_dense)
        for conc in sample.data.keys():
            eta_pred = predict_viscosity(gamma_dense, conc, sample)
            ms_model = MicrostructureModel(
                concentration=conc,
                aspect_ratio=sample.aspect_ratio_mean,
                attractive_force=res["attractive_force"],
                diameter=sample.d_mean,
                correction_factor=res["correction_factor"],
            )
            _, _, f_agg, phi_agg = ms_model.evaluate(gamma_dense * eta_pred)

            prefix = f"{conc * 100:.2f}_vol_pct"
            curve_dict[f"Viscosity_{prefix}_Pa_s"] = eta_pred
            curve_dict[f"Aggregate_fraction_{prefix}"] = f_agg
            curve_dict[f"Aggregate_vol_frac_{prefix}"] = phi_agg

        csv_file = sample_dir / "curves.csv"
        pd.DataFrame(curve_dict).to_csv(csv_file, index=False)

        print(f"[EXPORTED] {sample_dir}")
