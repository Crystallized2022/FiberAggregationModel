import math
import numpy as np
import pytest

from fiber_aggregation.util.sample import ConductivitySample
from fiber_aggregation.conductivity.geometry import (
    compute_segment_closest_approach,
    generate_cnt_network_pbc,
    sample_unit_vector_in_cone,
)


@pytest.fixture
def base_sample() -> ConductivitySample:
    return ConductivitySample(
        l_min=1.0e-7,
        l_max=1.0e-6,
        d_min=10.0e-9,
        d_max=10.0e-9,
        agglomerate_radius_m=2.0e-7,
    )


# ---------------------------------------------------------------------------
# 1. Segment-to-Segment Closest Approach Tests
# ---------------------------------------------------------------------------

class TestComputeSegmentClosestApproach:
    def test_orthogonal_skew_segments_midpoint_intersection(self):
        p1 = np.array([0.0, 0.5, 0.0])
        q1 = np.array([1.0, 0.5, 0.0])
        p2 = np.array([0.5, 0.0, 0.25])
        q2 = np.array([0.5, 1.0, 0.25])

        dist, sc, tc, theta = compute_segment_closest_approach(p1, q1, p2, q2)
        assert dist == pytest.approx(0.25)
        assert sc == pytest.approx(0.5)
        assert tc == pytest.approx(0.5)
        assert theta == pytest.approx(math.pi / 2.0)

    def test_intersecting_segments_return_zero_distance(self):
        p1 = np.array([0.0, 0.0, 0.0])
        q1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([0.5, -1.0, 0.0])
        q2 = np.array([0.5, 1.0, 0.0])

        dist, sc, tc, theta = compute_segment_closest_approach(p1, q1, p2, q2)
        assert dist == pytest.approx(0.0)
        assert sc == pytest.approx(0.5)
        assert tc == pytest.approx(0.5)
        assert theta == pytest.approx(math.pi / 2.0)

    def test_endpoint_clamping_when_infinite_lines_cross_outside_segments(self):
        p1 = np.array([0.0, 0.0, 0.0])
        q1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([2.0, -1.0, 0.0])
        q2 = np.array([2.0, 1.0, 0.0])

        dist, sc, tc, theta = compute_segment_closest_approach(p1, q1, p2, q2)
        assert dist == pytest.approx(1.0)
        assert sc == pytest.approx(1.0)
        assert tc == pytest.approx(0.5)
        assert theta == pytest.approx(math.pi / 2.0)

    def test_parallel_segments_have_zero_angle_and_exact_separation(self):
        p1 = np.array([0.0, 0.0, 0.0])
        q1 = np.array([2.0, 0.0, 0.0])
        p2 = np.array([0.5, 3.0, 4.0])
        q2 = np.array([2.5, 3.0, 4.0])

        dist, sc, tc, theta = compute_segment_closest_approach(p1, q1, p2, q2)
        assert dist == pytest.approx(5.0)
        assert 0.0 <= sc <= 1.0
        assert 0.0 <= tc <= 1.0
        assert theta == pytest.approx(0.0, abs=1e-7)

    def test_degenerate_zero_length_segments_handled_safely(self):
        pt1 = np.array([1.0, 2.0, 3.0])
        pt2 = np.array([4.0, 2.0, 3.0])

        dist, sc, tc, theta = compute_segment_closest_approach(pt1, pt1, pt2, pt2)
        assert dist == pytest.approx(3.0)
        assert sc == pytest.approx(0.0)
        assert tc == pytest.approx(0.0)
        assert theta == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Orientation Cone Sampling Tests
# ---------------------------------------------------------------------------

class TestSampleUnitVectorInCone:
    @pytest.mark.parametrize("theta_max_deg", [0.0, 30.0, 45.0, 90.0])
    def test_sampled_vectors_are_unit_length_and_within_cone(self, theta_max_deg: float):
        rng = np.random.default_rng(42)
        min_cos_theta = math.cos(math.radians(theta_max_deg))

        for _ in range(200):
            vec = sample_unit_vector_in_cone(rng, theta_max_deg=theta_max_deg)
            assert np.linalg.norm(vec) == pytest.approx(1.0)
            assert vec[0] >= min_cos_theta - 1e-12

    def test_theta_clipping_outside_valid_bounds(self):
        rng = np.random.default_rng(7)
        vec_neg = sample_unit_vector_in_cone(rng, theta_max_deg=-15.0)
        np.testing.assert_allclose(vec_neg, np.array([1.0, 0.0, 0.0]))

        vec_large = sample_unit_vector_in_cone(rng, theta_max_deg=150.0)
        assert np.linalg.norm(vec_large) == pytest.approx(1.0)
        assert vec_large[0] >= -1e-12

    def test_same_seed_produces_identical_vectors(self):
        v1 = sample_unit_vector_in_cone(np.random.default_rng(123), theta_max_deg=45.0)
        v2 = sample_unit_vector_in_cone(np.random.default_rng(123), theta_max_deg=45.0)
        np.testing.assert_allclose(v1, v2)


# ---------------------------------------------------------------------------
# 3. 3D PBC & Agglomerated CNT Network Generation Tests
# ---------------------------------------------------------------------------

class TestGenerateCntNetworkPbc:
    def test_zero_volume_fraction_returns_empty_list(self, base_sample: ConductivitySample):
        segs = generate_cnt_network_pbc(1.0e-6, 0.0, base_sample)
        assert segs == []

    def test_negative_volume_fraction_raises_value_error(self, base_sample: ConductivitySample):
        with pytest.raises(ValueError):
            generate_cnt_network_pbc(1.0e-6, -0.01, base_sample)

    def test_generated_segments_stay_inside_box_and_reach_target_volume(
        self, base_sample: ConductivitySample
    ):
        box_len = 1.5e-6
        target_vf = 0.005
        rng = np.random.default_rng(7)

        segments = generate_cnt_network_pbc(box_len, target_vf, base_sample, rng=rng)
        assert len(segments) > 0

        total_length = 0.0
        for p0, p1, tube_id in segments:
            assert isinstance(tube_id, int)
            assert p0.shape == (3,)
            assert p1.shape == (3,)
            assert np.all(p0 >= -1e-15) and np.all(p0 <= box_len + 1e-15)
            assert np.all(p1 >= -1e-15) and np.all(p1 <= box_len + 1e-15)
            seg_len = float(np.linalg.norm(p1 - p0))
            assert seg_len > 0.0
            total_length += seg_len

        cnt_area = math.pi * (0.5 * base_sample.d_mean) ** 2
        actual_vf = (cnt_area * total_length) / (box_len**3)
        assert actual_vf >= target_vf
        assert actual_vf < target_vf * 1.15

    def test_monodisperse_cnts_generate_without_hanging(self, base_sample: ConductivitySample):
        # Equal l_min and l_max triggers weibull_shape = math.inf in __post_init__
        mono_sample = base_sample.with_updates(
            l_min=3.0e-7,
            l_max=3.0e-7,
        )
        assert math.isinf(mono_sample.weibull_shape)

        segments = generate_cnt_network_pbc(
            1.5e-6, 0.002, mono_sample, rng=np.random.default_rng(99)
        )
        assert len(segments) > 0

    def test_agglomerated_cnts_cluster_around_centers_and_stay_in_box(
        self, base_sample: ConductivitySample
    ):
        box_len = 2.0e-6
        target_vf = 0.003
        rng = np.random.default_rng(11)

        segments = generate_cnt_network_pbc(
            box_length_m=box_len,
            target_volume_fraction=target_vf,
            sample=base_sample,
            agglomerated_cnt_fraction=0.8,
            num_clusters=3,
            cluster_std_m=5.0e-8,
            rng=rng,
        )
        assert len(segments) > 0

        for p0, p1, tube_id in segments:
            assert isinstance(tube_id, int)
            assert np.all(p0 >= -1e-15) and np.all(p0 <= box_len + 1e-15)
            assert np.all(p1 >= -1e-15) and np.all(p1 <= box_len + 1e-15)
