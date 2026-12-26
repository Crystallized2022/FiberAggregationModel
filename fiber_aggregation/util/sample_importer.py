"""

sample_importer.py
=====

Import sample from *.xlsx files stored in experiment_data

"""

import pandas as pd
import numpy as np
from fiber_aggregation.util.sample import Sample, RheometerType
from fiber_aggregation.rheology.base_matrix import ViscosityModelType

def parse_concentration(val) -> float:
    if isinstance(val, str):
        s = val.strip()
        if s.endswith("%"):
            return float(s[:-1]) / 100.0
        return float(s)
    return float(val)

def load_sample_from_excel(filepath):
    # ==========================================
    # 1. Read Excel sheets
    # ==========================================
    sample_df = pd.read_excel(filepath, sheet_name="Sample")
    concentrations_df = pd.read_excel(filepath, sheet_name="Concentrations")
    neat_df = pd.read_excel(filepath, sheet_name="NeatData", header=None)
    cnt_df = pd.read_excel(filepath, sheet_name="CNTData", header=None)

    # ==========================================
    # 2. Read sample parameters
    # ==========================================
    params = dict(zip(sample_df["Parameter"], sample_df["Value"]))
    params = {k: v for k, v in params.items() if pd.notna(v)}

    # Boolean conversion
    for key in ["is_vol_frac", "visc_rel_to_abs"]:
        if key in params:
            value = params[key]
            params[key] = (
                value.strip().lower() in ("true", "1", "yes")
                if isinstance(value, str)
                else bool(value)
            )

    # Rheometer type
    if "rheometer_type" in params:
        params["rheometer_type"] = RheometerType[
            str(params["rheometer_type"]).strip()
        ]

    # ==========================================
    # 3. Read concentrations
    # ==========================================
    concentrations = (
        concentrations_df.iloc[:, 0]
        .dropna()
        .apply(parse_concentration)
        .tolist()
    )

    # ==========================================
    # 4. Read neat matrix data & instantiate model
    # ==========================================
    model_name = params.pop("viscosity_model", None)
    if model_name is None:
        neat_data = None
        viscosity_model = None
    else:
        model_name = str(model_name).strip()
        if model_name not in ViscosityModelType:
            raise ValueError(f"Unknown viscosity model: {model_name}")

        if model_name == "Newtonian":
            values = pd.to_numeric(
                neat_df.iloc[:, -1],
                errors="coerce",
            ).dropna()
            if values.empty:
                raise ValueError("Newtonian matrix viscosity is missing.")
            neat_data = (
                np.array([1.0]),
                np.array([float(values.iloc[0])]),
            )
        else:
            neat = neat_df.iloc[:, :2].copy()
            neat.columns = ["shear_rate", "viscosity"]
            neat = neat.apply(
                pd.to_numeric,
                errors="coerce",
            ).dropna()
            if neat.empty:
                raise ValueError("Non-Newtonian neat matrix data is missing.")
            neat = neat.sort_values("shear_rate")
            neat_data = (
                neat["shear_rate"].to_numpy(dtype=np.float64),
                neat["viscosity"].to_numpy(dtype=np.float64),
            )

        model_cls = ViscosityModelType[model_name]
        viscosity_model = model_cls(*model_cls.initial_guess(*neat_data))

    params["viscosity_model"] = viscosity_model

    # ==========================================
    # 5. Read CNT experimental data
    # ==========================================

    data = {}
    labels = cnt_df.iloc[0]
    measurements = cnt_df.iloc[1:]
    for i in range(0, len(cnt_df.columns), 2):
        label = labels.iloc[i]
        if pd.isna(label):
            continue
        concentration = parse_concentration(label)
        shear_rate = pd.to_numeric(
            measurements.iloc[:, i],
            errors="coerce",
        )
        viscosity = pd.to_numeric(
            measurements.iloc[:, i + 1],
            errors="coerce",
        )
        valid = shear_rate.notna() & viscosity.notna()

        shear_rate = shear_rate[valid].to_numpy(dtype=np.float64)
        viscosity = viscosity[valid].to_numpy(dtype=np.float64)

        order = np.argsort(shear_rate)

        data[concentration] = (
            shear_rate[order],
            viscosity[order],
        )

    # ==========================================
    # 6. Construct sample
    # ==========================================
    params.update({
        "concentrations": concentrations,
        "data": data,
        "neat_data": neat_data,
    })

    return Sample(**params)