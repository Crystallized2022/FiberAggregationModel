import math
import numpy as np
from numba import njit

from fiber_aggregation.util.sample import ConductivitySample
from fiber_aggregation.util.constant import MAX_GENERATION_ATTEMPT

_EPSILON_ZERO = 1e-30
_MIN_SEGMENT_LENGTH_M = 1e-15
_MAX_PBC_WRAPS_PER_TUBE = 1000


@njit(cache=True)
def compute_segment_closest_approach(
    seg1_start: np.ndarray,
    seg1_end: np.ndarray,
    seg2_start: np.ndarray,
    seg2_end: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute minimum Euclidean distance between two finite 3D line segments."""
    dir1 = seg1_end - seg1_start
    dir2 = seg2_end - seg2_start
    start_offset = seg1_start - seg2_start

    len1_sq = np.dot(dir1, dir1)
    dir_dot = np.dot(dir1, dir2)
    len2_sq = np.dot(dir2, dir2)
    proj1 = np.dot(dir1, start_offset)
    proj2 = np.dot(dir2, start_offset)

    if len1_sq < _EPSILON_ZERO:
        param_s = 0.0
        param_t = 0.0 if len2_sq < _EPSILON_ZERO else min(1.0, max(0.0, proj2 / len2_sq))
    elif len2_sq < _EPSILON_ZERO:
        param_t = 0.0
        param_s = min(1.0, max(0.0, -proj1 / len1_sq))
    else:
        denom = len1_sq * len2_sq - dir_dot * dir_dot
        param_s = (dir_dot * proj2 - len2_sq * proj1) / denom if denom > _EPSILON_ZERO * len1_sq * len2_sq else 0.0
        param_s = min(1.0, max(0.0, param_s))
        param_t = (dir_dot * param_s + proj2) / len2_sq

        if param_t < 0.0:
            param_t = 0.0
            param_s = min(1.0, max(0.0, -proj1 / len1_sq))
        elif param_t > 1.0:
            param_t = 1.0
            param_s = min(1.0, max(0.0, (dir_dot - proj1) / len1_sq))

    closest_delta = start_offset + param_s * dir1 - param_t * dir2
    min_distance = np.sqrt(np.dot(closest_delta, closest_delta))

    norm_product = np.sqrt(len1_sq * len2_sq)
    crossing_angle_rad = np.arccos(min(1.0, abs(dir_dot) / norm_product)) if norm_product > _EPSILON_ZERO else 0.0
    return min_distance, param_s, param_t, crossing_angle_rad


def sample_unit_vector_in_cone(
    rng: np.random.Generator,
    theta_max_deg: float = 90.0,
) -> np.ndarray:
    """Sample a uniformly distributed 3D unit vector within polar angle `theta_max_deg` of the +X flow axis."""
    cos_theta_max = float(np.cos(np.deg2rad(np.clip(theta_max_deg, 0.0, 90.0))))
    azimuth_phi = 2.0 * np.pi * rng.random()
    cos_polar = 1.0 - rng.random() * (1.0 - cos_theta_max)
    sin_polar = np.sqrt(max(0.0, 1.0 - cos_polar * cos_polar))
    return np.array(
        [
            cos_polar,
            sin_polar * np.cos(azimuth_phi),
            sin_polar * np.sin(azimuth_phi),
        ],
        dtype=np.float64,
    )


def generate_cnt_network_pbc(
    box_length_m: float,
    target_volume_fraction: float,
    sample: ConductivitySample,
    agglomerated_cnt_fraction: float = 0.0,
    num_clusters: int = 0,
    cluster_std_m: float | None = None,
    theta_max_deg: float = 90.0,
    rng: np.random.Generator | None = None,
) -> list[list]:
    """
    Generate straight cylindrical CNTs inside a cubic RVE of side `box_length_m`
    with periodic boundary conditions in Y/Z and truncation at X electrodes (0 and L).
    A fraction `agglomerated_cnt_fraction` of CNTs has midpoints spherically biased
    around `num_clusters` random cluster centers; the rest are uniformly distributed.
    """
    if rng is None:
        rng = np.random.default_rng()
    if target_volume_fraction < 0.0:
        raise ValueError("Target CNT volume fraction cannot be negative.")
    if target_volume_fraction == 0.0:
        return []

    active_theta_deg = float(theta_max_deg)
    active_xi = float(np.clip(agglomerated_cnt_fraction, 0.0, 1.0))
    sigma_cluster_m = (
        float(sample.agglomerate_radius_m)
        if cluster_std_m is None
        else float(cluster_std_m)
    )

    # Disable discrete spherical clusters when in dilute (xi == 0) or
    # fully concentrated / percolated (xi >= 1) regimes.
    is_concentrated = math.isclose(active_xi, 1.0, rel_tol=1e-9, abs_tol=1e-9)
    use_clusters = (
        active_xi > 0.0
        and not is_concentrated
        and num_clusters > 0
        and sigma_cluster_m > 0.0
    )
    cluster_centers = (
        rng.random((int(num_clusters), 3)) * box_length_m
        if use_clusters
        else np.empty((0, 3), dtype=np.float64)
    )

    cnt_radius_m = 0.5 * sample.d_mean
    cnt_cross_section_area = np.pi * cnt_radius_m * cnt_radius_m

    target_cnt_volume = (box_length_m**3) * target_volume_fraction
    accumulated_volume = 0.0
    segments: list[list] = []
    tube_id = 0

    mean_single_cnt_volume = cnt_cross_section_area * sample.effective_mean_length_m
    estimated_cnt_count = target_cnt_volume / max(mean_single_cnt_volume, _EPSILON_ZERO)
    max_attempts = max(int(MAX_GENERATION_ATTEMPT), int(estimated_cnt_count) * 10)
    attempts = 0
    is_monodisperse = math.isinf(sample.weibull_shape)

    while accumulated_volume < target_cnt_volume:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"CNT generation exceeded {max_attempts} placement attempts.")

        cnt_length_m = (
            sample.weibull_scale_m
            if is_monodisperse
            else sample.weibull_scale_m * float(rng.weibull(sample.weibull_shape))
        )
        unit_direction = sample_unit_vector_in_cone(rng, theta_max_deg=active_theta_deg)

        if use_clusters and rng.random() < active_xi:
            center = cluster_centers[int(rng.integers(0, len(cluster_centers)))]
            midpoint = center + rng.normal(0.0, sigma_cluster_m, size=3)
            midpoint[0] = float(np.clip(midpoint[0], 0.0, box_length_m))
            midpoint[1] %= box_length_m
            midpoint[2] %= box_length_m
            start_point = midpoint - 0.5 * cnt_length_m * unit_direction
            if start_point[0] < 0.0:
                t_trim = -start_point[0] / max(abs(unit_direction[0]), _EPSILON_ZERO)
                if t_trim >= cnt_length_m:
                    continue
                start_point = start_point + t_trim * unit_direction
                cnt_length_m -= t_trim
            elif start_point[0] > box_length_m:
                continue
            start_point[1] %= box_length_m
            start_point[2] %= box_length_m
        else:
            start_point = rng.random(3) * box_length_m

        remaining_vec = cnt_length_m * unit_direction
        current_pos = start_point.copy()
        tube_segments: list[list] = []
        placed_tube_length = 0.0

        for _ in range(_MAX_PBC_WRAPS_PER_TUBE):
            trial_end = current_pos + remaining_vec
            min_hit_fraction = 1.0
            hit_axis = -1
            hit_direction = 0

            if trial_end[0] > box_length_m and remaining_vec[0] > 0.0:
                t_hit = (box_length_m - current_pos[0]) / remaining_vec[0]
                if t_hit < min_hit_fraction:
                    min_hit_fraction, hit_axis, hit_direction = t_hit, 0, 1
            elif trial_end[0] < 0.0 and remaining_vec[0] < 0.0:
                t_hit = -current_pos[0] / remaining_vec[0]
                if t_hit < min_hit_fraction:
                    min_hit_fraction, hit_axis, hit_direction = t_hit, 0, -1

            for axis in (1, 2):
                if trial_end[axis] > box_length_m and remaining_vec[axis] > 0.0:
                    t_hit = (box_length_m - current_pos[axis]) / remaining_vec[axis]
                    if t_hit < min_hit_fraction:
                        min_hit_fraction, hit_axis, hit_direction = t_hit, axis, 1
                elif trial_end[axis] < 0.0 and remaining_vec[axis] < 0.0:
                    t_hit = -current_pos[axis] / remaining_vec[axis]
                    if t_hit < min_hit_fraction:
                        min_hit_fraction, hit_axis, hit_direction = t_hit, axis, -1

            clipped_end = current_pos + min_hit_fraction * remaining_vec
            subseg_length = float(np.linalg.norm(clipped_end - current_pos))
            if subseg_length > _MIN_SEGMENT_LENGTH_M:
                tube_segments.append([current_pos.copy(), clipped_end.copy(), tube_id])
                placed_tube_length += subseg_length

            if hit_axis == -1:
                break

            remaining_vec *= 1.0 - min_hit_fraction
            current_pos = clipped_end.copy()
            if hit_axis == 0:
                break

            current_pos[hit_axis] = 0.0 if hit_direction == 1 else box_length_m
            if np.linalg.norm(remaining_vec) < _MIN_SEGMENT_LENGTH_M:
                break

        if not tube_segments:
            continue

        segments.extend(tube_segments)
        accumulated_volume += cnt_cross_section_area * placed_tube_length
        tube_id += 1

    return segments
