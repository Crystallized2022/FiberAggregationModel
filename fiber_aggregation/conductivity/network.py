from collections import defaultdict
import time
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from fiber_aggregation.conductivity.geometry import compute_segment_closest_approach
from fiber_aggregation.conductivity.physics import compute_junction_resistances
from fiber_aggregation.util.sample import ConductivitySample
from util.constant import error_positive_finite_float

_NODE_MERGE_PARAM_TOL = 1e-12
_MIN_CONDUCTING_LENGTH_M = 1e-15


@njit(cache=True)
def _find_grid_candidate_pairs_numba(
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    cutoff_m: float,
    box_length_m: float,
    num_cells_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify unique candidate segment pairs sharing overlapping 3D grid cells.

    Builds a compressed sparse row (CSR)-style flat cell list to perform broad-phase
    spatial hashing. The X-axis is clamped to [0, num_cells_per_axis - 1], while
    the Y and Z axes wrap via modulo arithmetic to handle periodic boundaries.
    """
    num_segs = len(seg_starts)
    cell_size = box_length_m / num_cells_per_axis
    half_pad = 0.5 * cutoff_m

    ix_min = np.empty(num_segs, dtype=np.int64)
    ix_max = np.empty(num_segs, dtype=np.int64)
    iy_min = np.empty(num_segs, dtype=np.int64)
    iy_max = np.empty(num_segs, dtype=np.int64)
    iz_min = np.empty(num_segs, dtype=np.int64)
    iz_max = np.empty(num_segs, dtype=np.int64)

    # Pass 1: Compute padded bounding-box cell index ranges for every segment
    total_cell_entries = 0
    for i in range(num_segs):
        ax0 = max(0, min(num_cells_per_axis - 1, int(np.floor((min(seg_starts[i, 0], seg_ends[i, 0]) - half_pad) / cell_size))))
        ax1 = max(0, min(num_cells_per_axis - 1, int(np.floor((max(seg_starts[i, 0], seg_ends[i, 0]) + half_pad) / cell_size))))
        ay0 = int(np.floor((min(seg_starts[i, 1], seg_ends[i, 1]) - half_pad) / cell_size))
        ay1 = int(np.floor((max(seg_starts[i, 1], seg_ends[i, 1]) + half_pad) / cell_size))
        az0 = int(np.floor((min(seg_starts[i, 2], seg_ends[i, 2]) - half_pad) / cell_size))
        az1 = int(np.floor((max(seg_starts[i, 2], seg_ends[i, 2]) + half_pad) / cell_size))

        # Clamp periodic axes to a single full wrap if a segment spans the entire box
        if ay1 - ay0 >= num_cells_per_axis:
            ay0, ay1 = 0, num_cells_per_axis - 1
        if az1 - az0 >= num_cells_per_axis:
            az0, az1 = 0, num_cells_per_axis - 1

        ix_min[i], ix_max[i] = ax0, ax1
        iy_min[i], iy_max[i] = ay0, ay1
        iz_min[i], iz_max[i] = az0, az1
        total_cell_entries += (ax1 - ax0 + 1) * (ay1 - ay0 + 1) * (az1 - az0 + 1)

    # Pass 2: Count how many segments overlap each flattened 3D grid cell
    total_cells_3d = num_cells_per_axis * num_cells_per_axis * num_cells_per_axis
    cell_counts = np.zeros(total_cells_3d, dtype=np.int64)
    for i in range(num_segs):
        for cx in range(ix_min[i], ix_max[i] + 1):
            for cy_raw in range(iy_min[i], iy_max[i] + 1):
                cy = cy_raw % num_cells_per_axis
                for cz_raw in range(iz_min[i], iz_max[i] + 1):
                    cz = cz_raw % num_cells_per_axis
                    cell_counts[(cx * num_cells_per_axis + cy) * num_cells_per_axis + cz] += 1

    # Pass 3: Compute prefix-sum offsets into the flat cell_items buffer
    cell_offsets = np.empty(total_cells_3d + 1, dtype=np.int64)
    cell_offsets[0] = 0
    for c in range(total_cells_3d):
        cell_offsets[c + 1] = cell_offsets[c] + cell_counts[c]

    # Pass 4: Populate cell_items with segment indices grouped by cell
    cell_items = np.empty(total_cell_entries, dtype=np.int64)
    cursor = cell_offsets[:-1].copy()
    for i in range(num_segs):
        for cx in range(ix_min[i], ix_max[i] + 1):
            for cy_raw in range(iy_min[i], iy_max[i] + 1):
                cy = cy_raw % num_cells_per_axis
                for cz_raw in range(iz_min[i], iz_max[i] + 1):
                    cz = cz_raw % num_cells_per_axis
                    cell_id = (cx * num_cells_per_axis + cy) * num_cells_per_axis + cz
                    cell_items[cursor[cell_id]] = i
                    cursor[cell_id] += 1

    # Pass 5: Collect deduplicated candidate pairs (j > i) using a per-segment stamp
    cand_i, cand_j = [], []
    seen_stamp = np.full(num_segs, -1, dtype=np.int64)
    for i in range(num_segs):
        for cx in range(ix_min[i], ix_max[i] + 1):
            for cy_raw in range(iy_min[i], iy_max[i] + 1):
                cy = cy_raw % num_cells_per_axis
                for cz_raw in range(iz_min[i], iz_max[i] + 1):
                    cz = cz_raw % num_cells_per_axis
                    cell_id = (cx * num_cells_per_axis + cy) * num_cells_per_axis + cz
                    for pos in range(cell_offsets[cell_id], cell_offsets[cell_id + 1]):
                        j = cell_items[pos]
                        if j > i and seen_stamp[j] != i:
                            seen_stamp[j] = i
                            cand_i.append(i)
                            cand_j.append(j)

    return np.array(cand_i, dtype=np.int64), np.array(cand_j, dtype=np.int64)


@njit(cache=True)
def _filter_valid_junctions_numba(
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    tube_ids: np.ndarray,
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    shift_y: np.ndarray,
    shift_z: np.ndarray,
    cutoff_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Filter candidate pairs by computing exact 3D segment-to-segment distances.

    Skips intra-tube pairs (`tube_ids[i] == tube_ids[j]`), applies periodic image
    shifts along Y and Z to segment `j`, and evaluates exact closest approach using
    `compute_segment_closest_approach`.
    """
    num_pairs = len(cand_i)
    valid_i = np.empty(num_pairs, dtype=np.int64)
    valid_j = np.empty(num_pairs, dtype=np.int64)
    valid_dist = np.empty(num_pairs, dtype=np.float64)
    valid_s = np.empty(num_pairs, dtype=np.float64)
    valid_t = np.empty(num_pairs, dtype=np.float64)
    valid_theta = np.empty(num_pairs, dtype=np.float64)

    count = 0
    for k in range(num_pairs):
        i = cand_i[k]
        j = cand_j[k]
        # Ignore pairs belonging to the same continuous tube
        if tube_ids[i] == tube_ids[j]:
            continue
        # Translate segment j into the nearest periodic image of segment i
        periodic_shift = np.array([0.0, shift_y[k], shift_z[k]])
        dist, param_s, param_t, theta = compute_segment_closest_approach(
            seg_starts[i], seg_ends[i], seg_starts[j] + periodic_shift, seg_ends[j] + periodic_shift
        )
        if dist <= cutoff_m:
            valid_i[count] = i
            valid_j[count] = j
            valid_dist[count] = dist
            valid_s[count] = param_s
            valid_t[count] = param_t
            valid_theta[count] = theta
            count += 1

    # Return slices trimmed to the actual number of valid pairs found
    return (
        valid_i[:count],
        valid_j[:count],
        valid_dist[:count],
        valid_s[:count],
        valid_t[:count],
        valid_theta[:count],
    )


def find_spatial_candidate_pairs(
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    cutoff_m: float,
    box_length_m: float,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find spatial candidate segment pairs and their minimum-image periodic shifts.

    Dispatches broad-phase grid hashing to `_find_grid_candidate_pairs_numba`
    using an adaptive grid resolution (16 to 48 cells per axis), then computes
    minimum-image convention shifts along the periodic Y and Z axes.
    """
    t0 = time.perf_counter()
    if len(seg_starts) < 2:
        empty_idx = np.empty(0, dtype=np.int64)
        empty_shift = np.empty(0, dtype=np.float64)
        return empty_idx, empty_idx, empty_shift, empty_shift

    # Target ~37 nm cell width, clamped between 16 and 48 cells per axis
    num_cells = max(16, min(48, int(round(box_length_m / 3.7e-8))))
    cand_i, cand_j = _find_grid_candidate_pairs_numba(
        seg_starts, seg_ends, cutoff_m, box_length_m, num_cells
    )

    # Apply minimum-image convention along periodic Y and Z axes using midpoints
    midpoints = 0.5 * (seg_starts + seg_ends)
    delta = midpoints[cand_j] - midpoints[cand_i]

    shift_y = -box_length_m * np.round(delta[:, 1] / box_length_m)
    shift_z = -box_length_m * np.round(delta[:, 2] / box_length_m)
    if verbose:
        print(f"    [DEBUG Grid] Found {len(cand_i)} pairs in {time.perf_counter() - t0:.2f}s")
    return cand_i, cand_j, shift_y, shift_z


class DisjointSet:
    """Union-Find structure for merging zero-resistance equipotential network nodes."""

    def __init__(self, num_nodes: int) -> None:
        self.parent = np.arange(num_nodes, dtype=np.int64)
        self.rank = np.zeros(num_nodes, dtype=np.int8)

    def find(self, node: int) -> int:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return int(node)

    def union(self, node_a: int, node_b: int) -> None:
        root_a, root_b = self.find(node_a), self.find(node_b)
        if root_a != root_b:
            if self.rank[root_a] < self.rank[root_b]:
                root_a, root_b = root_b, root_a
            self.parent[root_b] = root_a
            if self.rank[root_a] == self.rank[root_b]:
                self.rank[root_a] += 1


def connect_periodic_tube_endpoints(
    segments: list[list],
    endpoint_nodes: list[tuple[int, int]],
    box_length_m: float,
    dsu: DisjointSet,
    tolerance_m: float = 1e-12,
) -> None:
    """
    Merge graph nodes of tube segments split across periodic boundaries.

    Buckets segment endpoints by `(tube_id, quantized_x, quantized_y, quantized_z)`
    after wrapping Y and Z coordinates modulo `box_length_m`. Any endpoints sharing
    the same tube ID and spatially quantized coordinate are unioned in `dsu` so
    continuous nanotubes remain electrically unbroken across periodic boundaries.
    """
    endpoint_groups: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for seg_idx, (p0, p1, tube_id) in enumerate(segments):
        for side_idx, point in enumerate((p0, p1)):
            # Quantize coordinates into integer grid bins (wrapping periodic Y and Z)
            key = (
                int(tube_id),
                round(float(point[0]) / tolerance_m),
                round(float(point[1] % box_length_m) / tolerance_m),
                round(float(point[2] % box_length_m) / tolerance_m),
            )
            endpoint_groups[key].append(endpoint_nodes[seg_idx][side_idx])

    # Union all coincident endpoints belonging to the same continuous tube
    for grouped_nodes in endpoint_groups.values():
        for node in grouped_nodes[1:]:
            dsu.union(grouped_nodes[0], node)


def _assemble_resistor_network(
    segments: list[list],
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    tube_ids: np.ndarray,
    box_length_m: float,
    sample: ConductivitySample,
    verbose: bool = False,
) -> tuple[list[tuple[int, int, float]], DisjointSet, int, int]:
    """
    Construct the 3D carbon nanotube (CNT) resistor network graph.

    Builds an electrical conductance graph combining:
    1. Electrode contacts at `x = 0` (node `0`) and `x = box_length_m` (node `1`).
    2. Tunneling + deformation junction resistances between neighboring tubes.
    3. Zero-resistance topological merges across periodic Y/Z boundaries and
       ultra-short subsegments via a DisjointSet (`dsu`).
    4. Intrinsic axial conductances along each CNT subsegment between junctions.
    """
    cutoff_m = sample.d_mean + sample.tunneling_cutoff_m
    num_segs = len(segments)
    # Reserve node 0 for the left (source) electrode and node 1 for the right (drain) electrode
    next_node_id = 2

    # Allocate two terminal nodes per segment (at t=0.0 and t=1.0)
    endpoint_nodes: list[tuple[int, int]] = []
    for _ in range(num_segs):
        endpoint_nodes.append((next_node_id, next_node_id + 1))
        next_node_id += 2

    # Track all (parametric_position, node_id) points along each segment
    seg_nodes = [[(0.0, n0), (1.0, n1)] for (n0, n1) in endpoint_nodes]
    edges: list[tuple[int, int, float]] = []

    # Step 1: Connect segments within cutoff distance of the X=0 and X=L electrodes
    electrode_conductance = 1.0 / sample.electrode_resistance_ohm
    for idx in range(num_segs):
        p0, p1 = seg_starts[idx], seg_ends[idx]
        n0, n1 = endpoint_nodes[idx]
        if min(p0[0], p1[0]) <= cutoff_m:
            edges.append((0, n0 if p0[0] <= p1[0] else n1, electrode_conductance))
        if max(p0[0], p1[0]) >= box_length_m - cutoff_m:
            edges.append((1, n0 if p0[0] >= p1[0] else n1, electrode_conductance))

    # Step 2: Broad-phase spatial search + narrow-phase exact 3D segment distance filter
    cand_i, cand_j, shift_y, shift_z = find_spatial_candidate_pairs(
        seg_starts, seg_ends, cutoff_m, box_length_m, verbose=verbose
    )
    valid_i, valid_j, valid_dist, valid_s, valid_t, valid_theta = _filter_valid_junctions_numba(
        seg_starts, seg_ends, tube_ids, cand_i, cand_j, shift_y, shift_z, cutoff_m
    )

    # Deduplicate candidate pairs, keeping only the closest contact point per pair
    closest_contacts: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for k in range(len(valid_i)):
        pair_key = (int(valid_i[k]), int(valid_j[k]))
        dist_val = float(valid_dist[k])
        if pair_key not in closest_contacts or dist_val < closest_contacts[pair_key][0]:
            closest_contacts[pair_key] = (
                dist_val,
                float(valid_s[k]),
                float(valid_t[k]),
                float(valid_theta[k]),
            )

    # Step 3: Insert inter-tube junction resistors (contact + deformation resistance)
    for (i, j), (dist_m, param_s, param_t, theta_rad) in closest_contacts.items():
        r_contact, r_deform = compute_junction_resistances(dist_m, theta_rad, sample)
        r_junction = r_contact + 2.0 * r_deform
        if np.isfinite(r_junction) and r_junction > 0.0:
            node_i, node_j = next_node_id, next_node_id + 1
            next_node_id += 2
            seg_nodes[i].append((param_s, node_i))
            seg_nodes[j].append((param_t, node_j))
            edges.append((node_i, node_j, 1.0 / r_junction))

    # Step 4: Initialize DisjointSet and stitch split tube endpoints across Y/Z boundaries
    dsu = DisjointSet(next_node_id)
    connect_periodic_tube_endpoints(
        segments, endpoint_nodes, box_length_m, dsu, tolerance_m=max(1e-12, box_length_m * 1e-10)
    )

    # Step 5: Sort nodes along each segment and add intrinsic axial CNT conductances
    cnt_area = np.pi * (0.5 * sample.d_mean) ** 2
    for idx in range(num_segs):
        sorted_nodes = sorted(seg_nodes[idx], key=lambda item: item[0])
        seg_length_m = float(np.linalg.norm(seg_ends[idx] - seg_starts[idx]))
        merged_nodes: list[tuple[float, int]] = []

        # Collapse nearly coincident nodes along the segment parameter t
        for param_t, node in sorted_nodes:
            if merged_nodes and abs(param_t - merged_nodes[-1][0]) < _NODE_MERGE_PARAM_TOL:
                dsu.union(node, merged_nodes[-1][1])
            else:
                merged_nodes.append((param_t, node))

        # Create intrinsic resistor edges between consecutive surviving nodes
        for k in range(len(merged_nodes) - 1):
            t1, u = merged_nodes[k]
            t2, v = merged_nodes[k + 1]
            subseg_length_m = abs(t2 - t1) * seg_length_m
            if subseg_length_m <= _MIN_CONDUCTING_LENGTH_M:
                dsu.union(u, v)
                continue
            r_intrinsic = subseg_length_m / (sample.intrinsic_conductivity_S_m * cnt_area)
            edges.append((u, v, 1.0 / r_intrinsic))

    return edges, dsu, len(cand_i), len(closest_contacts)



def solve_network_resistance(
    segments: list[list],
    box_length_m: float,
    sample: ConductivitySample,
    return_details: bool = False,
    verbose: bool = False,
):
    """
    Compute effective electrical resistance and conductivity of a 3D CNT network.

    Assembles the resistor network graph, collapses merged nodes via Union-Find,
    verifies source-to-drain percolation, iteratively prunes dead-end dangling
    branches to isolate the current-carrying backbone, and solves Kirchhoff's
    current law (nodal Laplacian system) via sparse direct linear algebra.
    """
    num_segs = len(segments)
    if num_segs == 0:
        details = {"percolating": False}
        return (np.inf, 0.0, details) if return_details else (np.inf, 0.0)

    # Unpack segment coordinates and parent tube IDs into contiguous arrays
    seg_starts = np.asarray([s[0] for s in segments], dtype=np.float64)
    seg_ends = np.asarray([s[1] for s in segments], dtype=np.float64)
    tube_ids = np.asarray([s[2] for s in segments], dtype=np.int64)

    # Step 1: Assemble raw conductance edges and zero-resistance node equivalences
    edges, dsu, num_candidates, num_valid_junctions = _assemble_resistor_network(
        segments,
        seg_starts,
        seg_ends,
        tube_ids,
        box_length_m,
        sample,
        verbose=verbose,
    )

    # Step 2: Remap edge endpoints to DisjointSet canonical roots and drop self-loops
    root_edges: list[tuple[int, int, float]] = []
    for u, v, conductance in edges:
        root_u, root_v = dsu.find(u), dsu.find(v)
        if root_u != root_v and np.isfinite(conductance) and conductance > 0.0:
            root_edges.append((root_u, root_v, conductance))

    left_electrode_root, right_electrode_root = dsu.find(0), dsu.find(1)
    if left_electrode_root == right_electrode_root:
        raise RuntimeError("Left and right electrodes unexpectedly merged into one equipotential node.")

    # Step 3: Re-index canonical roots into compact IDs (0 = left, 1 = right, 2+ = interior)
    unique_roots = {left_electrode_root, right_electrode_root}
    for u, v, _ in root_edges:
        unique_roots.add(u)
        unique_roots.add(v)

    root_to_compact = {left_electrode_root: 0, right_electrode_root: 1}
    next_compact_idx = 2
    for root in unique_roots:
        if root not in root_to_compact:
            root_to_compact[root] = next_compact_idx
            next_compact_idx += 1

    edge_u = np.asarray([root_to_compact[u] for u, _, _ in root_edges], dtype=np.int64)
    edge_v = np.asarray([root_to_compact[v] for _, v, _ in root_edges], dtype=np.int64)
    edge_g = np.asarray([g for _, _, g in root_edges], dtype=np.float64)
    num_nodes = next_compact_idx

    # Step 4: Check whether a conducting path spans between left (0) and right (1) electrodes
    adjacency = coo_matrix(
        (np.ones(2 * len(edge_u)), (np.concatenate((edge_u, edge_v)), np.concatenate((edge_v, edge_u)))),
        shape=(num_nodes, num_nodes),
    ).tocsr()

    _, component_labels = connected_components(adjacency, directed=False)
    if component_labels[0] != component_labels[1]:
        details = {
            "percolating": False,
            "segments": num_segs,
            "candidate_pairs": num_candidates,
            "valid_junctions": num_valid_junctions,
            "network_nodes": num_nodes,
        }
        return (np.inf, 0.0, details) if return_details else (np.inf, 0.0)

    # Restrict the graph to the single connected cluster bridging both electrodes
    active_mask = component_labels == component_labels[0]
    old_to_active = np.full(num_nodes, -1, dtype=np.int64)
    old_to_active[active_mask] = np.arange(np.sum(active_mask))

    edge_mask = active_mask[edge_u] & active_mask[edge_v]
    u, v, g = old_to_active[edge_u[edge_mask]], old_to_active[edge_v[edge_mask]], edge_g[edge_mask]
    num_active_nodes = int(np.sum(active_mask))

    # Step 5: Iteratively strip degree-1 dangling dead ends (carrying zero steady-state current)
    keep_edges = np.ones(len(u), dtype=bool)
    while True:
        degrees = np.bincount(np.concatenate((u[keep_edges], v[keep_edges])), minlength=num_active_nodes)
        # Protect electrode nodes from pruning regardless of degree
        degrees[0], degrees[1] = 999999, 999999
        dangling_nodes = degrees == 1
        if not np.any(dangling_nodes):
            break
        keep_edges &= ~(dangling_nodes[u] | dangling_nodes[v])

    # Compact surviving current-carrying backbone nodes
    u, v, g = u[keep_edges], v[keep_edges], g[keep_edges]
    backbone_nodes = np.unique(np.concatenate(([0, 1], u, v)))
    remap_backbone = np.full(num_active_nodes, -1, dtype=np.int64)
    remap_backbone[backbone_nodes] = np.arange(len(backbone_nodes))
    u, v = remap_backbone[u], remap_backbone[v]
    num_backbone_nodes = len(backbone_nodes)

    # Step 6: Assemble the global graph Laplacian (conductance matrix G)
    rows = np.concatenate((u, v, u, v))
    cols = np.concatenate((u, v, v, u))
    data = np.concatenate((g, g, -g, -g))
    conductance_matrix = coo_matrix(
        (data, (rows, cols)), shape=(num_backbone_nodes, num_backbone_nodes)
    ).tocsr()
    conductance_matrix.sum_duplicates()

    # Step 7: Apply Dirichlet boundary conditions (V_0 = v_in, V_1 = v_out) and solve G_int * V_int = rhs
    v_in = float(sample.v_in)
    v_out = float(sample.v_out)
    delta_v = v_in - v_out

    interior_nodes = np.arange(2, num_backbone_nodes)
    rhs = -(
        conductance_matrix[interior_nodes, 0].toarray().ravel() * v_in
        + conductance_matrix[interior_nodes, 1].toarray().ravel() * v_out
    )
    reduced_laplacian = conductance_matrix[interior_nodes, :][:, interior_nodes].tocsr()

    if len(interior_nodes) > 0:
        voltages_interior = spsolve(reduced_laplacian, rhs)

        if not np.all(np.isfinite(voltages_interior)):
            raise RuntimeError("Non-finite Kirchhoff voltage solution.")

        # Compute total current entering the right (drain) electrode via KCL
        total_current_A = float(
            -np.dot(conductance_matrix[1, interior_nodes].toarray().ravel(), voltages_interior)
            - conductance_matrix[1, 0] * v_in
            - conductance_matrix[1, 1] * v_out
        )
    else:
        # Direct edge connection between left and right electrodes with no interior nodes
        total_current_A = float(-conductance_matrix[1, 0] * delta_v)

    error_positive_finite_float(total_current_A)

    # Step 8: Derive macroscopic resistance and cubic bulk conductivity
    total_resistance_ohm = abs(delta_v) / total_current_A
    effective_conductivity_S_m = 1.0 / (total_resistance_ohm * box_length_m)

    details = {
        "percolating": True,
        "segments": num_segs,
        "candidate_pairs": num_candidates,
        "valid_junctions": num_valid_junctions,
        "network_nodes": num_nodes,
        "active_nodes": num_backbone_nodes,
        "total_current": total_current_A,
        "total_resistance": total_resistance_ohm,
        "conductivity": effective_conductivity_S_m,
    }
    return (
        (total_resistance_ohm, effective_conductivity_S_m, details)
        if return_details
        else (total_resistance_ohm, effective_conductivity_S_m)
    )
