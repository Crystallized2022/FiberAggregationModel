# Aggregation-Based Rheological and Conductivity Modeling of CNT Polymer Composites: Application to Poiseuille Flow and 3D Printing

[![DOI](https://zenodo.org/badge/github/1512201659.svg)](https://doi.org/10.5281/zenodo.25649919)

**Authors: Hoang Tran Duy and Truong Do Tho**

This repository contains the numerical implementation, calibration datasets, and verification scripts for a multiphysics framework modeling shear-induced agglomerate breakup, nozzle Poiseuille flow, and RVE resistor network conductivity in carbon nanotube CNT polymer composites during Direct Extrusion Printing (DEP).

## Repository Structure

```text
.
├── experiment_data/          # Experimental rheological datasets (e.g., PBSA.xlsx)
├── fiber_aggregation/        # Core simulation package
│   ├── conductivity/         # 3D resistor network & radial shell Monte Carlo solver
│   ├── poiseuille/           # Finite-volume pipe flow & yield-surface solver
│   ├── rheology/             # Agglomerate breakup, Ohl-Gleissle shift & parameter fitting
│   └── util/                 # Constants, data structures, and Excel sample importers
├── generated_model/          # Calibrated models, sweep CSVs, flow profiles, and output PDFs
├── test/                     # Unit tests and manual reproduction suites
├── pyproject.toml            # Package & pytest configuration
├── requirements.txt          # Pinned Python dependencies
├── LICENSE                   # MIT License
└── README.md
```

## Installation

1. **Create and activate a virtual environment** (Python 3.13+ recommended):

   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install pinned dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## Reproducing Results & Figures

`pyproject.toml` automatically configures `pytest` with the required `pythonpath` (`"."` and `"fiber_aggregation"`). All generated models, sweep CSVs, and publication PDFs are exported to `generated_model/<SampleTitle>/`.

### Unit tests
Additional quick unit tests can also be run to validate the program's core solvers and numerical routines:

```bash
pytest test/unit_test/
```

### Step 1: Rheological Calibration & Ohl–Gleissle Validation
Calibrates the neat matrix Cross parameters and attractive inter-tube force ($F_A$), exports `model.json`, and generates the viscosity benchmark, Ohl–Gleissle shift comparison, and leave-one-concentration-out cross-validation figures:

```bash
pytest -s test/manual_test/rheology_test.py
```

<p align="center">
  <img src="images/rheological_fitting.svg" alt="Rheological fitting" width="750">
</p>

### Step 2: Nozzle Poiseuille Flow & Radial Microstructure
Solves the finite-volume axial velocity $u(r)$, yield radius $r_Y/R$, and skin–core aggregate profiles $\Phi_1(r), \varphi_a(r)$, verifies grid convergence, and exports radial flow profiles into `generated_model/PBSA/sweeps/constant_Q/` and `sweeps/constant_dP/`:

```bash
pytest -s test/manual_test/poiseuille_test.py
```

<p align="center">
  <img src="images/nozzle_flow.svg" alt="DEP nozzle" width="550">
</p>

### Step 3: Resistor network & Sensitivity Analysis
Evaluates 3D CNT resistor networks, calibrates interphase resistivity $\rho_{\mathrm{int}}$, ranks parameter sensitivity, and generates the conductivity validation and percolation threshold plots:

```bash
pytest -s test/manual_test/conductivity_test.py
```

<p align="center">
  <img src="images/rve_regime.svg" alt="RVE regime" width="750">
</p>


## Citation

If you use this code or data in your research, please cite the accompanying manuscript and Zenodo archive:

```bibtex
@software{fiber_aggregation_model_2026,
  author       = {Hoang Tran Duy, Truong Do Tho},
  title        = {Aggregation-Based Rheological and Conductivity Modeling of CNT Polymer Composites: Application to Poiseuille Flow and 3D Printing},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.25649919}
}
```
