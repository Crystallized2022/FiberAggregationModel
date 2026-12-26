import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest

import fiber_aggregation.conductivity.multiscale as multiscale
from fiber_aggregation.util.sample import ConductivitySample


@pytest.fixture
def fast_sample() -> ConductivitySample:
    """Lightweight ConductivitySample so 3D Monte Carlo runs execute quickly in tests."""
    return ConductivitySample(
        title="TestSample",
        l_min=4.0e-7,
        l_max=8.0e-7,
        d_min=50.0e-9,
        d_max=50.0e-9,
        conduction_channels=10,
        intrinsic_conductivity_S_m=1.0e4,
        agglomerate_radius_m=3.0e-7,
        agglomerate_packing_vf=0.15,
        theta_max_iso_deg=90.0,
        theta_max_aniso_deg=45.0,
    )


@pytest.fixture
def fake_network(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace 3D CNT generation and Kirchhoff solving with fast deterministic stubs."""
    calls: dict[str, list] = {"generate": [], "solve": []}

    def fake_generate(box, vf, sample, *args, **kwargs):
        calls["generate"].append({
            "box": box,
            "vf": vf,
            "args": args,
            "kwargs": kwargs,
        })
        return [[np.zeros(3), np.array([box, 0.0, 0.0]), 0]]

    def fake_solve(segments, box, sample, **kwargs):
        calls["solve"].append(kwargs)
        return 100.0, 25.0, {"percolating": True}

    monkeypatch.setattr(multiscale, "generate_cnt_network_pbc", fake_generate)
    monkeypatch.setattr(multiscale, "solve_network_resistance", fake_solve)
    return calls


# ---------------------------------------------------------------------------
# 1. Single-RVE Multiscale Conductivity Tests
# ---------------------------------------------------------------------------

class TestRunMultiscaleConductivity:
    @pytest.mark.parametrize("bad_vf", [0.0, -0.05, 1.0, 1.2])
    def test_invalid_total_volume_fraction_raises(
        self, fast_sample: ConductivitySample, bad_vf: float
    ):
        with pytest.raises(ValueError, match="Total CNT volume fraction must be between 0 and 1"):
            multiscale.run_multiscale_conductivity(bad_vf, fast_sample)

    @pytest.mark.parametrize("bad_xi", [-0.1, 1.1])
    def test_invalid_agglomerated_fraction_raises(
        self, fast_sample: ConductivitySample, bad_xi: float
    ):
        with pytest.raises(ValueError, match="Agglomerated CNT fraction must be between 0 and 1"):
            multiscale.run_multiscale_conductivity(0.02, fast_sample, agglomerated_cnt_fraction=bad_xi)

    @pytest.mark.parametrize("bad_packing", [0.0, -0.2, 1.0, 1.5])
    def test_invalid_packing_vf_raises(
        self, fast_sample: ConductivitySample, bad_packing: float
    ):
        with pytest.raises(ValueError, match="Internal agglomerate CNT volume fraction"):
            multiscale.run_multiscale_conductivity(0.02, fast_sample, agglomerate_packing_vf=bad_packing)

    @pytest.mark.parametrize("bad_theta", [-5.0, 95.0])
    def test_invalid_theta_max_raises(
        self, fast_sample: ConductivitySample, bad_theta: float
    ):
        with pytest.raises(ValueError, match="theta_max_deg must be between 0 and 90 degrees"):
            multiscale.run_multiscale_conductivity(0.02, fast_sample, theta_max_deg=bad_theta)

    def test_pure_matrix_sets_zero_clusters_and_preserves_vf(
        self, fast_sample: ConductivitySample, fake_network: dict
    ):
        res = multiscale.run_multiscale_conductivity(
            total_cnt_vf=0.025,
            sample=fast_sample,
            agglomerated_cnt_fraction=0.0,
            theta_max_deg=45.0,
            seed=10,
        )

        assert res["n_spheres"] == 0
        assert res["n_meso_segments"] == 0
        assert np.isinf(res["R_agglomerate"])
        assert res["sigma_agglomerate"] == pytest.approx(0.0)
        assert res["xi_actual"] == pytest.approx(0.0)
        assert res["phi_a_actual"] == pytest.approx(0.0)
        assert res["vf_total"] == pytest.approx(0.025)
        assert res["vf_matrix"] == pytest.approx(0.025)
        assert res["theta_max_deg"] == pytest.approx(45.0)
        assert res["network_details"]["percolating"] is True
        assert fake_network["generate"][0]["kwargs"]["num_clusters"] == 0
        assert fake_network["generate"][0]["kwargs"]["theta_max_deg"] == pytest.approx(45.0)

    def test_clustered_network_computes_cluster_count_and_forwards_parameters(
        self, fast_sample: ConductivitySample, fake_network: dict
    ):
        total_vf = 0.04
        xi_agg = 0.25
        packing_vf = 0.15

        res = multiscale.run_multiscale_conductivity(
            total_cnt_vf=total_vf,
            sample=fast_sample,
            agglomerated_cnt_fraction=xi_agg,
            agglomerate_packing_vf=packing_vf,
            seed=7,
        )

        gen_kwargs = fake_network["generate"][0]["kwargs"]
        assert res["n_spheres"] >= 1
        assert gen_kwargs["num_clusters"] == res["n_spheres"]
        assert gen_kwargs["agglomerated_cnt_fraction"] == pytest.approx(xi_agg)
        assert gen_kwargs["cluster_std_m"] == pytest.approx(fast_sample.agglomerate_radius_m)
        assert res["vf_matrix"] == pytest.approx(total_vf * (1.0 - xi_agg))
        assert res["phi_a_actual"] > 0.0

    def test_end_to_end_real_network_percolates_and_is_deterministic(
        self, fast_sample: ConductivitySample
    ):
        # Aspect ratio ~11.8 -> percolation threshold ~5.9%, so 0.10 guarantees percolation
        res1 = multiscale.run_multiscale_conductivity(
            total_cnt_vf=0.10,
            sample=fast_sample,
            agglomerated_cnt_fraction=0.20,
            seed=42,
        )
        res2 = multiscale.run_multiscale_conductivity(
            total_cnt_vf=0.10,
            sample=fast_sample,
            agglomerated_cnt_fraction=0.20,
            seed=42,
        )

        assert res1["network_details"]["percolating"] is True
        assert res1["sigma_composite"] > 0.0
        assert res1["sigma_composite"] == pytest.approx(res2["sigma_composite"])
        assert res1["R_composite"] == pytest.approx(res2["R_composite"])

# ---------------------------------------------------------------------------
# 2. Radial Flow Profile Homogenization Tests
# ---------------------------------------------------------------------------

def _write_profile_json(path: Path, phi: float, r_norm: list[float], Phi_1: list[float], phi_a: list[float]) -> Path:
    payload = {
        "sample_title": "TestSample",
        "phi": phi,
        "r": [x * 1e-3 for x in r_norm],
        "r_norm": r_norm,
        "Phi_1": Phi_1,
        "phi_a": phi_a,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestRunRadialStepProfile:
    def test_missing_profile_raises_file_or_key_error(self, fast_sample: ConductivitySample):
        with pytest.raises((FileNotFoundError, KeyError)):
            multiscale.run_radial_step_profile(
                sample=fast_sample,
                phi=0.02,
                num_radial_shells=2,
                num_runs=1,
                verbose=False,
            )

    def test_regimes_orientation_and_area_weighted_bulk_conductivity(
        self, tmp_path: Path, fast_sample: ConductivitySample
    ):
        # 4 shells spanning all 3 regimes:
        # Shell 0 (r=0.125): phi_a = 0.80 (> 0.30) -> dense_fiber_network_jammed, theta = 90 deg
        # Shell 1 (r=0.375): phi_a = 0.20 (<= 0.30) -> clustered_fibers, theta = 45 deg
        # Shell 2 (r=0.625): phi_a = 0.05 (<= 0.30) -> clustered_fibers, theta = 45 deg
        # Shell 3 (r=0.875): phi_a = 0.00 (== 0.0) -> pure_matrix, theta = 45 deg
        phi_val = 0.02
        json_path = _write_profile_json(
            tmp_path / "profile_phi_0.0200.json",
            phi=phi_val,
            r_norm=[0.125, 0.375, 0.625, 0.875],
            Phi_1=[1.0, 0.60, 0.40, 0.0],
            phi_a=[0.80, 0.20, 0.05, 0.0],
        )
        sample = fast_sample.with_updates(profile_paths={phi_val: json_path})

        def fake_multiscale(
            total_cnt_vf: float,
            s: ConductivitySample,
            agglomerated_cnt_fraction: float = 0.0,
            agglomerate_packing_vf: float | None = None,
            theta_max_deg: float | None = None,
            seed: int = 7,
            verbose: bool = False,
        ) -> dict:
            sigma_val = 10.0 if theta_max_deg == 90.0 else 40.0
            return {
                "sigma_composite": sigma_val,
                "sigma_agglomerate": 0.0,
                "R_composite": 1.0,
                "R_agglomerate": np.inf,
                "vf_total": total_cnt_vf,
                "vf_agg_effective": agglomerate_packing_vf or 0.15,
                "phi_a_actual": 0.05,
                "vf_matrix": total_cnt_vf * (1.0 - agglomerated_cnt_fraction),
                "xi_actual": agglomerated_cnt_fraction,
                "theta_max_deg": theta_max_deg,
                "n_spheres": 2,
                "n_matrix_segments": 50,
                "n_meso_segments": 0,
                "network_details": {"percolating": True},
            }

        # Force single-worker execution so unittest.mock.patch intercepts calls cleanly without spawn issues
        with patch("fiber_aggregation.conductivity.multiscale.os.cpu_count", return_value=1), patch(
            "fiber_aggregation.conductivity.multiscale.run_multiscale_conductivity",
            side_effect=fake_multiscale,
        ):
            summary_df, detail_df = multiscale.run_radial_step_profile(
                sample=sample,
                phi=phi_val,
                num_radial_shells=4,
                num_runs=2,
                verbose=False,
            )

        assert len(summary_df) == 1
        assert len(detail_df) == 8  # 4 shells * 2 runs
        assert detail_df[detail_df["Run"] == 0]["Area_Weight"].sum() == pytest.approx(1.0)

        run0 = detail_df[detail_df["Run"] == 0].reset_index(drop=True)
        assert list(run0["Regime"]) == [
            "dense_fiber_network_jammed",
            "clustered_fibers",
            "clustered_fibers",
            "pure_matrix",
        ]
        # Jammed and pure_matrix shells must zero out xi_agg; clustered_fibers retains Phi_1
        np.testing.assert_allclose(run0["xi_agg"].to_numpy(), [0.0, 0.60, 0.40, 0.0])
        np.testing.assert_allclose(run0["theta_max_deg"].to_numpy(), [90.0, 45.0, 45.0, 45.0])

        # Shell 0 area weight = 0.25^2 - 0^2 = 0.0625 (sigma = 10.0)
        # Shells 1..3 combined weight = 0.9375 (sigma = 40.0)
        expected_bulk_sigma = 0.0625 * 10.0 + 0.9375 * 40.0
        assert summary_df["Sigma_Bulk_Mean_S_m"].iloc[0] == pytest.approx(expected_bulk_sigma)
        assert summary_df["Sigma_Bulk_Std_S_m"].iloc[0] == pytest.approx(0.0)
        assert summary_df["Sigma_Bulk_Mean_S_cm"].iloc[0] == pytest.approx(expected_bulk_sigma / 100.0)

    def test_custom_orientation_fn_and_deterministic_seeds(
        self, tmp_path: Path, fast_sample: ConductivitySample
    ):
        phi_val = 0.015
        json_path = _write_profile_json(
            tmp_path / "profile_phi_0.0150.json",
            phi=phi_val,
            r_norm=[0.25, 0.75],
            Phi_1=[0.5, 0.5],
            phi_a=[0.10, 0.10],
        )
        sample = fast_sample.with_updates(profile_paths={phi_val: json_path})

        captured_seeds: list[int] = []
        custom_orientation = lambda phi_a_arr, crit, s: np.full_like(phi_a_arr, 30.0)

        def fake_multiscale(total_cnt_vf, s, agglomerated_cnt_fraction=0.0, agglomerate_packing_vf=None, theta_max_deg=None, seed=7, verbose=False):
            captured_seeds.append(seed)
            return {
                "sigma_composite": 12.5,
                "sigma_agglomerate": 0.0,
                "R_composite": 1.0,
                "R_agglomerate": np.inf,
                "vf_total": total_cnt_vf,
                "vf_agg_effective": 0.15,
                "phi_a_actual": 0.05,
                "vf_matrix": 0.01,
                "xi_actual": agglomerated_cnt_fraction,
                "theta_max_deg": theta_max_deg,
                "n_spheres": 1,
                "n_matrix_segments": 10,
                "n_meso_segments": 0,
                "network_details": {"percolating": True},
            }

        with patch("fiber_aggregation.conductivity.multiscale.os.cpu_count", return_value=1), patch(
            "fiber_aggregation.conductivity.multiscale.run_multiscale_conductivity",
            side_effect=fake_multiscale,
        ):
            summary_df, detail_df = multiscale.run_radial_step_profile(
                sample=sample,
                phi=phi_val,
                num_radial_shells=2,
                num_runs=2,
                orientation_fn=custom_orientation,
                seed=10,
                verbose=False,
            )

        assert summary_df["Profile_Case"].iloc[0] == "<lambda>"
        np.testing.assert_allclose(detail_df["theta_max_deg"].to_numpy(), [30.0, 30.0, 30.0, 30.0])
        assert captured_seeds == [10, 11, 110, 111]

