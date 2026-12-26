import math
import numpy as np
import pytest

from fiber_aggregation.util.sample import ConductivitySample
from fiber_aggregation.conductivity.network import (
    DisjointSet,
    _assemble_resistor_network,
    connect_periodic_tube_endpoints,
    find_spatial_candidate_pairs,
    solve_network_resistance,
)
from fiber_aggregation.conductivity.physics import compute_junction_resistances


@pytest.fixture
def base_sample() -> ConductivitySample:
    return ConductivitySample(
        l_min=1.0e-7,
        l_max=1.0e-6,
        d_min=10.0e-9,
        d_max=10.0e-9,
        intrinsic_conductivity_S_m=1.0e4,
        conduction_channels=10,
        tunneling_cutoff_m=1.0e-9,
        agglomerate_radius_m=2.0e-7,
        electrode_resistance_ohm=100.0,
    )


# ---------------------------------------------------------------------------
# 1. Spatial Candidate Pairs (Uniform Grid Hashing + PBC Shifts)
# ---------------------------------------------------------------------------

class TestFindSpatialCandidatePairs:
    def test_empty_or_single_segment_returns_empty_arrays(self):
        empty_pts = np.empty((0, 3), dtype=np.float64)
        ci, cj, dy, dz = find_spatial_candidate_pairs(empty_pts, empty_pts, 1e-8, 1e-6)
        assert len(ci) == 0 and len(cj) == 0 and len(dy) == 0 and len(dz) == 0

        single_p0 = np.array([[0.1e-6, 0.1e-6, 0.1e-6]])
        single_p1 = np.array([[0.5e-6, 0.1e-6, 0.1e-6]])
        ci, cj, dy, dz = find_spatial_candidate_pairs(single_p0, single_p1, 1e-8, 1e-6)
        assert len(ci) == 0 and len(cj) == 0

    def test_finds_nearby_and_periodic_y_z_wrapped_pairs(self):
        box_len = 1.0e-6
        cutoff = 1.5e-8

        # Seg 0 near y=0.002 um; Seg 1 near y=0.998 um (wraps across Y periodic face: dy = -L)
        # Seg 2 far away at box center (should not pair with 0 or 1)
        p0 = np.array([
            [0.2e-6, 0.002e-6, 0.5e-6],
            [0.2e-6, 0.998e-6, 0.5e-6],
            [0.5e-6, 0.500e-6, 0.5e-6],
        ])
        p1 = np.array([
            [0.4e-6, 0.002e-6, 0.5e-6],
            [0.4e-6, 0.998e-6, 0.5e-6],
            [0.7e-6, 0.500e-6, 0.5e-6],
        ])

        ci, cj, dy, dz = find_spatial_candidate_pairs(p0, p1, cutoff, box_len)
        pairs_list = list(zip(ci.tolist(), cj.tolist()))
        pairs_set = set(pairs_list)

        assert (0, 1) in pairs_set
        assert (0, 2) not in pairs_set
        assert (1, 2) not in pairs_set

        idx_01 = pairs_list.index((0, 1))
        assert dy[idx_01] == pytest.approx(-box_len)
        assert dz[idx_01] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. DisjointSet & Periodic Tube Endpoint Merging
# ---------------------------------------------------------------------------

class TestDisjointSetAndPeriodicEndpoints:
    def test_disjoint_set_union_and_path_compression(self):
        dsu = DisjointSet(6)
        dsu.union(0, 1)
        dsu.union(1, 2)
        dsu.union(3, 4)
        # Repeated union should remain idempotent
        dsu.union(0, 1)

        assert dsu.find(0) == dsu.find(2)
        assert dsu.find(3) == dsu.find(4)
        assert dsu.find(0) != dsu.find(3)
        assert dsu.find(5) == 5

    def test_connect_periodic_tube_endpoints_merges_wrapped_same_tube_only(self):
        box_len = 1.0e-6
        # Tube 0 wraps across Y=L -> Y=0; Tube 1 shares the same spatial point but has a different tube_id
        segments = [
            [np.array([0.2e-6, 0.5e-6, 0.5e-6]), np.array([0.3e-6, 1.0e-6, 0.5e-6]), 0],
            [np.array([0.3e-6, 0.0e-6, 0.5e-6]), np.array([0.4e-6, 0.5e-6, 0.5e-6]), 0],
            [np.array([0.3e-6, 0.0e-6, 0.5e-6]), np.array([0.5e-6, 0.5e-6, 0.5e-6]), 1],
        ]
        # Nodes 0,1 reserved for electrodes; segment endpoints are (2,3), (4,5), (6,7)
        endpoint_nodes = [(2, 3), (4, 5), (6, 7)]
        dsu = DisjointSet(8)

        connect_periodic_tube_endpoints(segments, endpoint_nodes, box_len, dsu, tolerance_m=1e-12)

        # Node 3 (end of seg 0, tube 0) and Node 4 (start of seg 1, tube 0) must merge
        assert dsu.find(3) == dsu.find(4)
        # Node 6 (start of seg 2, tube 1) must NOT merge with tube 0
        assert dsu.find(6) != dsu.find(3)

# ---------------------------------------------------------------------------
# 3. Resistor Network Assembly Tests
# ---------------------------------------------------------------------------

class TestAssembleResistorNetwork:
    def test_assembly_creates_intrinsic_and_electrode_edges(self, base_sample: ConductivitySample):
        box = 1.0e-6
        segments = [
            [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([box, 0.5e-6, 0.5e-6]), 0],
        ]
        starts = np.array([segments[0][0]])
        ends = np.array([segments[0][1]])
        ids = np.array([0])

        edges, _, _, num_junctions = _assemble_resistor_network(
            segments, starts, ends, ids, box, base_sample
        )

        assert num_junctions == 0
        # 2 electrode edges (nodes 0 & 1) + 1 intrinsic segment edge
        assert len(edges) == 3
        assert all(g > 0.0 for _, _, g in edges)
        assert any(u == 0 or v == 0 for u, v, _ in edges)
        assert any(u == 1 or v == 1 for u, v, _ in edges)

    def test_assembly_detects_crossing_tube_junction(self, base_sample: ConductivitySample):
        box = 1.0e-6
        segments = [
            [np.array([0.5e-6, 0.3e-6, 0.5e-6]), np.array([0.5e-6, 0.7e-6, 0.5e-6]), 0],
            [np.array([0.3e-6, 0.5e-6, 0.5e-6]), np.array([0.7e-6, 0.5e-6, 0.5e-6]), 1],
        ]
        starts = np.array([s[0] for s in segments])
        ends = np.array([s[1] for s in segments])
        ids = np.array([0, 1])

        edges, _, _, num_junctions = _assemble_resistor_network(
            segments, starts, ends, ids, box, base_sample
        )

        assert num_junctions == 1
        assert len(edges) > 0


# ---------------------------------------------------------------------------
# 4. Kirchhoff Circuit Solver & Analytical Verification
# ---------------------------------------------------------------------------

class TestSolveNetworkResistance:
    def test_empty_network_is_non_percolating(self, base_sample: ConductivitySample):
        r_tot, sigma, details = solve_network_resistance([], 1.0e-6, base_sample, return_details=True)
        assert math.isinf(r_tot)
        assert sigma == pytest.approx(0.0)
        assert details["percolating"] is False

        r_only, sigma_only = solve_network_resistance([], 1.0e-6, base_sample, return_details=False)
        assert math.isinf(r_only)
        assert sigma_only == pytest.approx(0.0)

    def test_disconnected_segments_do_not_percolate(self, base_sample: ConductivitySample):
        box_len = 1.0e-6
        segments = [
            [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([0.2e-6, 0.5e-6, 0.5e-6]), 0],
            [np.array([0.8e-6, 0.5e-6, 0.5e-6]), np.array([1.0e-6, 0.5e-6, 0.5e-6]), 1],
        ]
        r_tot, sigma, details = solve_network_resistance(
            segments, box_len, base_sample, return_details=True
        )
        assert math.isinf(r_tot)
        assert sigma == pytest.approx(0.0)
        assert details["percolating"] is False

    def test_single_spanning_cnt_matches_exact_analytical_resistance(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        segments = [
            [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([box_len, 0.5e-6, 0.5e-6]), 0],
        ]

        cnt_area = math.pi * (0.5 * base_sample.d_mean) ** 2
        r_intrinsic = box_len / (base_sample.intrinsic_conductivity_S_m * cnt_area)
        expected_r_total = 2.0 * base_sample.electrode_resistance_ohm + r_intrinsic
        expected_sigma = 1.0 / (expected_r_total * box_len)

        r_tot, sigma, details = solve_network_resistance(
            segments, box_len, base_sample, return_details=True
        )
        assert details["percolating"] is True
        assert r_tot == pytest.approx(expected_r_total, rel=1e-12)
        assert sigma == pytest.approx(expected_sigma, rel=1e-12)

    def test_lower_electrode_resistance_reduces_total_resistance(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        segments = [
            [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([box_len, 0.5e-6, 0.5e-6]), 0],
        ]
        high_res = base_sample.with_updates(electrode_resistance_ohm=1000.0)
        low_res = base_sample.with_updates(electrode_resistance_ohm=1.0)

        r_high, _ = solve_network_resistance(segments, box_len, high_res)
        r_low, _ = solve_network_resistance(segments, box_len, low_res)
        assert r_low < r_high

    def test_two_identical_parallel_cnts_halve_total_resistance(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        segments = [
            [np.array([0.0, 0.25e-6, 0.5e-6]), np.array([box_len, 0.25e-6, 0.5e-6]), 0],
            [np.array([0.0, 0.75e-6, 0.5e-6]), np.array([box_len, 0.75e-6, 0.5e-6]), 1],
        ]

        r_single, sigma_single = solve_network_resistance([segments[0]], box_len, base_sample)
        r_parallel, sigma_parallel = solve_network_resistance(segments, box_len, base_sample)

        assert r_parallel == pytest.approx(0.5 * r_single, rel=1e-12)
        assert sigma_parallel == pytest.approx(2.0 * sigma_single, rel=1e-12)

    def test_dangling_branch_is_pruned_without_changing_resistance(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        main_cnt = [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([box_len, 0.5e-6, 0.5e-6]), 0]
        dangling_cnt = [
            np.array([0.5e-6, 0.5e-6, 0.5e-6 + base_sample.d_mean + 0.34e-9]),
            np.array([0.5e-6, 0.8e-6, 0.5e-6 + base_sample.d_mean + 0.34e-9]),
            1,
        ]

        r_clean, _ = solve_network_resistance([main_cnt], box_len, base_sample)
        r_with_dangling, _, details = solve_network_resistance(
            [main_cnt, dangling_cnt], box_len, base_sample, return_details=True
        )

        assert details["valid_junctions"] == 1
        assert r_with_dangling == pytest.approx(r_clean, rel=1e-12)

    def test_two_series_cnts_with_tunneling_junction_match_analytical_sum(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        sep_z = base_sample.d_mean + 0.50e-9
        segments = [
            [np.array([0.0, 0.5e-6, 0.5e-6]), np.array([0.6e-6, 0.5e-6, 0.5e-6]), 0],
            [np.array([0.4e-6, 0.5e-6, 0.5e-6 + sep_z]), np.array([box_len, 0.5e-6, 0.5e-6 + sep_z]), 1],
        ]

        # Active path: Electrode(0) -> 0.5 um of Tube 0 -> Junction -> 0.5 um of Tube 1 -> Electrode(1)
        cnt_area = math.pi * (0.5 * base_sample.d_mean) ** 2
        r_half_tube = 0.5e-6 / (base_sample.intrinsic_conductivity_S_m * cnt_area)
        rc, r_def = compute_junction_resistances(sep_z, math.pi / 2.0, base_sample)
        r_junc = rc + 2.0 * r_def
        expected_r_total = 2.0 * base_sample.electrode_resistance_ohm + 2.0 * r_half_tube + r_junc

        r_tot, _, details = solve_network_resistance(
            segments, box_len, base_sample, return_details=True
        )
        assert details["percolating"] is True
        assert details["valid_junctions"] == 1
        assert r_tot == pytest.approx(expected_r_total, rel=1e-12)

    def test_periodic_y_wrapped_cnt_conducts_across_boundary(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.0e-6
        # Single CNT starts at x=0, y=0.75 um, hits y=L at x=0.5 um, wraps to y=0, and reaches x=L at y=0.25 um
        segments = [
            [np.array([0.0, 0.75e-6, 0.5e-6]), np.array([0.5e-6, box_len, 0.5e-6]), 0],
            [np.array([0.5e-6, 0.0, 0.5e-6]), np.array([box_len, 0.25e-6, 0.5e-6]), 0],
        ]

        total_len = float(
            np.linalg.norm(segments[0][1] - segments[0][0])
            + np.linalg.norm(segments[1][1] - segments[1][0])
        )
        cnt_area = math.pi * (0.5 * base_sample.d_mean) ** 2
        expected_r_total = 2.0 * base_sample.electrode_resistance_ohm + total_len / (
            base_sample.intrinsic_conductivity_S_m * cnt_area
        )

        r_tot, _, details = solve_network_resistance(
            segments, box_len, base_sample, return_details=True
        )
        assert details["percolating"] is True
        assert r_tot == pytest.approx(expected_r_total, rel=1e-12)
