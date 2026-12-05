"""1 m XY rasters aligned to Lambert-93 meters, and pixel graphs of linear networks.

Used to rasterize the ground-truth network graphs (rasterize_network.py) and to turn
predicted masks back into graphs (graph_pipeline.py). Coordinates are
EPSG:2154 meters. Pixel (i, j) covers the world cell::

    [origin_x + i * pixel_m, origin_x + (i + 1) * pixel_m)
    × [origin_y + j * pixel_m, origin_y + (j + 1) * pixel_m)

With ``pixel_m=1``, that is the absolute meter square
``[floor(E), floor(E)+1) × [floor(N), floor(N)+1)``. Arrays are ``(height, width)``
with row ``j`` = northing index (south-up).

Depends on numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_PIXEL_M = 1.0
# Default step (m) when sampling points along segments before binning them into cells:
# fine enough that a segment clipping the corner of a cell still marks it
# (rasterize_network.py passes its own --sample_step_m).
DEFAULT_CENTERLINE_SAMPLE_STEP_M = 0.01
DEFAULT_RDP_EPSILON_M = 2.0

# 4-connectivity (von Neumann) and 8-connectivity (Moore), excluding (0, 0).
_NEIGH4_OFFSETS = np.array(
    [(-1, 0), (0, -1), (0, 1), (1, 0)],
    dtype=np.int64,
)
_NEIGH8_OFFSETS = np.array(
    [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ],
    dtype=np.int64,
)


@dataclass(frozen=True)
class GridSpec:
    """Axis-aligned XY grid snapped to absolute metric coordinates.

    ``origin_x`` / ``origin_y`` are the south-west corner of local pixel (0, 0),
    always a multiple of ``pixel_m`` (Lambert meter alignment when CRS is 2154).
    Array layout is ``(height, width)`` with row ``j`` = northing index.
    """

    origin_x: float
    origin_y: float
    width: int
    height: int
    pixel_m: float = DEFAULT_PIXEL_M

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"GridSpec width/height must be positive, got {self.width}x{self.height}"
            )
        if self.pixel_m <= 0:
            raise ValueError(f"pixel_m must be > 0, got {self.pixel_m}")


def _in_grid_mask(
    ix: np.ndarray,
    iy: np.ndarray,
    grid: GridSpec,
) -> np.ndarray:
    return (ix >= 0) & (iy >= 0) & (ix < grid.width) & (iy < grid.height)


def sample_segments_xy(
    segments: np.ndarray,
    sample_step_m: float = DEFAULT_CENTERLINE_SAMPLE_STEP_M,
) -> np.ndarray:
    """Densely sample XY points along line segments (centerline only).

    ``segments`` shape ``(N, 2, >=2)``. Returns ``(K, 2)``.
    """
    if segments.size == 0 or segments.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    segs = np.asarray(segments, dtype=np.float64)
    p0 = segs[:, 0, :2]
    p1 = segs[:, 1, :2]
    step = float(sample_step_m)
    if step <= 0:
        step = DEFAULT_CENTERLINE_SAMPLE_STEP_M
    pieces: list[np.ndarray] = []
    for i in range(segs.shape[0]):
        a = p0[i]
        b = p1[i]
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-9:
            pieces.append(a[None, :])
            continue
        n_steps = max(1, int(np.ceil(dist / step)))
        t = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
        pieces.append(a[None, :] + t[:, None] * (b - a)[None, :])
    if not pieces:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(pieces, axis=0)


def sample_segments_xy_with_width(
    segments: np.ndarray,
    sample_step_m: float = DEFAULT_CENTERLINE_SAMPLE_STEP_M,
    line_width_m: float = 0.0,
) -> np.ndarray:
    """Sample XY along segments, optionally as a thin lateral corridor.

    When ``line_width_m > 0``, each longitudinal sample ``p`` emits only the two
    offset points ``p ± (width/2) * n`` along the unit segment normal (no
    centerline point). When ``line_width_m <= 0``, falls back to centerline-only
    sampling (same as ``sample_segments_xy``).

    ``segments`` shape ``(N, 2, >=2)``. Returns ``(K, 2)``.
    """
    width = float(line_width_m)
    if width <= 0:
        return sample_segments_xy(segments, sample_step_m=sample_step_m)

    if segments.size == 0 or segments.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    segs = np.asarray(segments, dtype=np.float64)
    p0 = segs[:, 0, :2]
    p1 = segs[:, 1, :2]
    step = float(sample_step_m)
    if step <= 0:
        step = DEFAULT_CENTERLINE_SAMPLE_STEP_M
    half = 0.5 * width
    pieces: list[np.ndarray] = []
    for i in range(segs.shape[0]):
        a = p0[i]
        b = p1[i]
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        delta = b - a
        dist = float(np.linalg.norm(delta))
        if dist < 1e-9:
            # Degenerate segment: no well-defined normal → keep the point.
            pieces.append(a[None, :])
            continue
        t_hat = delta / dist
        n_hat = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)
        n_steps = max(1, int(np.ceil(dist / step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
        center = a[None, :] + ts[:, None] * delta[None, :]
        offset = half * n_hat
        pieces.append(center + offset[None, :])
        pieces.append(center - offset[None, :])
    if not pieces:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(pieces, axis=0)


def absolute_meter_cells_from_xy(
    xy: np.ndarray,
    pixel_m: float = DEFAULT_PIXEL_M,
) -> np.ndarray:
    """Unique absolute Lambert cell indices ``(ix, iy)`` for world XY samples.

    Cell ``(ix, iy)`` is the meter square
    ``[ix * pixel_m, (ix + 1) * pixel_m) × [iy * pixel_m, (iy + 1) * pixel_m)``.
    Returns ``(N, 2)`` int64, sorted unique, or empty ``(0, 2)``.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"xy must have shape (N, >=2), got {pts.shape}")
    step = float(pixel_m)
    if step <= 0:
        raise ValueError(f"pixel_m must be > 0, got {pixel_m}")
    finite = np.isfinite(pts[:, :2]).all(axis=1)
    if not np.any(finite):
        return np.empty((0, 2), dtype=np.int64)
    inv = 1.0 / step
    ix = np.floor(pts[finite, 0] * inv).astype(np.int64)
    iy = np.floor(pts[finite, 1] * inv).astype(np.int64)
    stacked = np.stack([ix, iy], axis=1)
    return np.unique(stacked, axis=0)


def densify_segments_to_absolute_cells(
    segments: np.ndarray,
    *,
    pixel_m: float = DEFAULT_PIXEL_M,
    sample_step_m: float = DEFAULT_CENTERLINE_SAMPLE_STEP_M,
    line_width_m: float = 0.0,
) -> np.ndarray:
    """Densify segments once and return unique absolute ``(ix, iy)`` meter cells.

    ``line_width_m > 0`` samples lateral offsets ``± width/2`` (no centerline);
    see ``sample_segments_xy_with_width``.
    """
    samples = sample_segments_xy_with_width(
        segments,
        sample_step_m=sample_step_m,
        line_width_m=line_width_m,
    )
    return absolute_meter_cells_from_xy(samples, pixel_m=pixel_m)


def mask_from_absolute_cells(
    cells: np.ndarray,
    grid: GridSpec,
) -> np.ndarray:
    """Paint a boolean local mask from absolute meter cells ``(N, 2)`` of ``(ix, iy)``."""
    mask = np.zeros((grid.height, grid.width), dtype=bool)
    if cells.size == 0:
        return mask
    arr = np.asarray(cells, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"cells must have shape (N, 2), got {arr.shape}")
    step = float(grid.pixel_m)
    ix0 = int(np.floor(grid.origin_x / step + 1e-9))
    iy0 = int(np.floor(grid.origin_y / step + 1e-9))
    local_ix = arr[:, 0] - ix0
    local_iy = arr[:, 1] - iy0
    inside = _in_grid_mask(local_ix, local_iy, grid)
    if not np.any(inside):
        return mask
    mask[local_iy[inside], local_ix[inside]] = True
    return mask


def _shift_with_false_pad(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift a boolean mask by (dr, dc), padding outside-grid with False."""
    h, w = mask.shape
    out = np.zeros((h, w), dtype=bool)
    if dr >= 0:
        src_r0, src_r1 = 0, h - dr
        dst_r0, dst_r1 = dr, h
    else:
        src_r0, src_r1 = -dr, h
        dst_r0, dst_r1 = 0, h + dr
    if dc >= 0:
        src_c0, src_c1 = 0, w - dc
        dst_c0, dst_c1 = dc, w
    else:
        src_c0, src_c1 = -dc, w
        dst_c0, dst_c1 = 0, w + dc
    if src_r0 < src_r1 and src_c0 < src_c1:
        out[dst_r0:dst_r1, dst_c0:dst_c1] = mask[src_r0:src_r1, src_c0:src_c1]
    return out


def _neighbor_offsets(connectivity: int) -> np.ndarray:
    if connectivity == 4:
        return _NEIGH4_OFFSETS
    if connectivity == 8:
        return _NEIGH8_OFFSETS
    raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")


def morph_dilate_mask(
    mask: np.ndarray,
    iterations: int = 1,
    connectivity: int = 4,
) -> np.ndarray:
    """Binary dilation on a pixel mask over the full grid graph."""
    m = np.asarray(mask, dtype=bool)
    it = int(iterations)
    if it < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    offsets = _neighbor_offsets(int(connectivity))
    out = m.copy()
    for _ in range(it):
        expanded = out.copy()
        for dr, dc in offsets:
            expanded |= _shift_with_false_pad(out, int(dr), int(dc))
        out = expanded
    return out


def morph_erode_mask(
    mask: np.ndarray,
    iterations: int = 1,
    connectivity: int = 4,
) -> np.ndarray:
    """Binary erosion on a pixel mask over the full grid graph."""
    m = np.asarray(mask, dtype=bool)
    it = int(iterations)
    if it < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    offsets = _neighbor_offsets(int(connectivity))
    out = m.copy()
    for _ in range(it):
        contracted = out.copy()
        for dr, dc in offsets:
            contracted &= _shift_with_false_pad(out, int(dr), int(dc))
        out = contracted
    return out


@dataclass(frozen=True)
class PixelGraph:
    """Undirected graph over mask pixels (4- or 8-neighborhood, see ``build_pixel_graph``).

    ``node_rc`` rows are ``(row=iy, col=ix)`` in local grid indices and ``node_xy``
    the pixel centers. ``edges`` stores each undirected edge once with ``u < v``;
    ``edge_weights`` are path lengths in pixel hops (1 for adjacent pixels).
    """

    node_rc: np.ndarray
    node_xy: np.ndarray
    edges: np.ndarray
    grid: GridSpec
    edge_weights: np.ndarray | None = None


def pixel_centers_xy(node_rc: np.ndarray, grid: GridSpec) -> np.ndarray:
    """World XY of pixel centers: ``origin + (index + 0.5) * pixel_m``."""
    rc = np.asarray(node_rc, dtype=np.float64)
    if rc.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if rc.ndim != 2 or rc.shape[1] != 2:
        raise ValueError(f"node_rc must have shape (N, 2), got {rc.shape}")
    step = float(grid.pixel_m)
    # node_rc columns: (row=iy, col=ix) → world (x, y)
    x = grid.origin_x + (rc[:, 1] + 0.5) * step
    y = grid.origin_y + (rc[:, 0] + 0.5) * step
    return np.stack([x, y], axis=1)


def build_pixel_graph(
    mask: np.ndarray,
    grid: GridSpec,
    connectivity: int = 4,
) -> PixelGraph:
    """Build an undirected neighborhood graph from a boolean centerline mask.

    ``connectivity`` is ``4`` (orthogonal) or ``8`` (incl. diagonals).
    Nodes are ``True`` pixels; an edge links two adjacent mask pixels.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    offsets = _NEIGH4_OFFSETS if connectivity == 4 else _NEIGH8_OFFSETS

    m = np.asarray(mask, dtype=bool)
    if m.shape != (grid.height, grid.width):
        raise ValueError(
            f"mask shape {m.shape} != grid (H,W)=({grid.height}, {grid.width})"
        )
    node_rc = np.argwhere(m).astype(np.int64, copy=False)
    n = int(node_rc.shape[0])
    if n == 0:
        return PixelGraph(
            node_rc=node_rc,
            node_xy=np.empty((0, 2), dtype=np.float64),
            edges=np.empty((0, 2), dtype=np.int64),
            edge_weights=np.empty((0,), dtype=np.float64),
            grid=grid,
        )

    id_grid = np.full((grid.height, grid.width), -1, dtype=np.int64)
    id_grid[node_rc[:, 0], node_rc[:, 1]] = np.arange(n, dtype=np.int64)

    rows = node_rc[:, 0]
    cols = node_rc[:, 1]
    edge_u: list[np.ndarray] = []
    edge_v: list[np.ndarray] = []
    src = np.arange(n, dtype=np.int64)
    for dr, dc in offsets:
        nr = rows + int(dr)
        nc = cols + int(dc)
        inside = (nr >= 0) & (nc >= 0) & (nr < grid.height) & (nc < grid.width)
        if not np.any(inside):
            continue
        nbr = np.full(n, -1, dtype=np.int64)
        nbr[inside] = id_grid[nr[inside], nc[inside]]
        valid = nbr >= 0
        # Undirected: keep each edge once with u < v.
        keep = valid & (src < nbr)
        if not np.any(keep):
            continue
        edge_u.append(src[keep])
        edge_v.append(nbr[keep])

    if edge_u:
        edges = np.stack(
            [np.concatenate(edge_u), np.concatenate(edge_v)], axis=1
        ).astype(np.int64, copy=False)
        edge_weights = np.ones((edges.shape[0],), dtype=np.float64)
    else:
        edges = np.empty((0, 2), dtype=np.int64)
        edge_weights = np.empty((0,), dtype=np.float64)

    return PixelGraph(
        node_rc=node_rc,
        node_xy=pixel_centers_xy(node_rc, grid),
        edges=edges,
        edge_weights=edge_weights,
        grid=grid,
    )


def adjacency_list(edges: np.ndarray, n_nodes: int) -> list[list[int]]:
    """Build an undirected adjacency list from ``edges`` shape ``(E, 2)``."""
    adj: list[list[int]] = [[] for _ in range(int(n_nodes))]
    if n_nodes <= 0:
        return adj
    e = np.asarray(edges, dtype=np.int64)
    if e.size == 0:
        return adj
    for u, v in e:
        ui = int(u)
        vi = int(v)
        if ui < 0 or vi < 0 or ui >= n_nodes or vi >= n_nodes or ui == vi:
            continue
        adj[ui].append(vi)
        adj[vi].append(ui)
    return adj


def node_degrees(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    """Per-node undirected degree."""
    deg = np.zeros(int(n_nodes), dtype=np.int64)
    if n_nodes <= 0:
        return deg
    e = np.asarray(edges, dtype=np.int64)
    if e.size == 0:
        return deg
    for u, v in e:
        ui = int(u)
        vi = int(v)
        if ui < 0 or vi < 0 or ui >= n_nodes or vi >= n_nodes or ui == vi:
            continue
        deg[ui] += 1
        deg[vi] += 1
    return deg


def connected_components_from_edges(
    n_nodes: int,
    edges: np.ndarray,
) -> list[np.ndarray]:
    """Connected components from an undirected edge list."""
    n = int(n_nodes)
    if n == 0:
        return []
    adj = adjacency_list(edges, n)
    seen = np.zeros(n, dtype=bool)
    components: list[np.ndarray] = []
    for root in range(n):
        if seen[root]:
            continue
        stack = [root]
        seen[root] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        components.append(np.asarray(comp, dtype=np.int64))
    return components


def connected_components_nodes(graph: PixelGraph) -> list[np.ndarray]:
    """Connected components as arrays of node indices."""
    return connected_components_from_edges(
        int(graph.node_rc.shape[0]),
        graph.edges,
    )


def select_component_medoid_xy(
    graph: PixelGraph,
    component_ids: np.ndarray,
) -> int:
    """Node id in ``component_ids`` closest to component XY barycenter."""
    ids = np.asarray(component_ids, dtype=np.int64)
    if ids.size == 0:
        raise ValueError("component_ids must be non-empty")
    pts = graph.node_xy[ids]
    center = np.mean(pts, axis=0)
    d2 = np.sum((pts - center[None, :]) ** 2, axis=1)
    return int(ids[int(np.argmin(d2))])


def merge_neighbor_nodes(
    graph: PixelGraph,
    *,
    hop_threshold: float = 2.5,
) -> PixelGraph:
    """Merge only tightly-adjacent node groups using hop-count edge weights.

    Steps:
    1) Filter edges with ``w < hop_threshold``.
    2) Compute connected components on this filtered sub-graph.
    3) Replace each component with its XY medoid representative.
    4) Rebuild inter-component edges from the full original graph.
    """
    n = int(graph.node_rc.shape[0])
    if n == 0:
        return graph
    if graph.edge_weights is None:
        weights = np.ones((graph.edges.shape[0],), dtype=np.float64)
    else:
        weights = np.asarray(graph.edge_weights, dtype=np.float64)
    if weights.shape[0] != graph.edges.shape[0]:
        raise ValueError(
            "edge_weights length must match edges rows, got "
            f"{weights.shape[0]} vs {graph.edges.shape[0]}"
        )

    keep_edge = weights < float(hop_threshold)
    filtered_edges = graph.edges[keep_edge]

    components = connected_components_from_edges(n, filtered_edges)
    rep_ids = np.asarray(
        [select_component_medoid_xy(graph, comp) for comp in components],
        dtype=np.int64,
    )
    old_to_comp = np.empty((n,), dtype=np.int64)
    for comp_id, comp in enumerate(components):
        old_to_comp[comp] = int(comp_id)

    node_rc = graph.node_rc[rep_ids]
    node_xy = graph.node_xy[rep_ids]

    merged_weight_map: dict[tuple[int, int], float] = {}
    for edge_idx, (u, v) in enumerate(np.asarray(graph.edges, dtype=np.int64)):
        cu = int(old_to_comp[int(u)])
        cv = int(old_to_comp[int(v)])
        if cu == cv:
            continue
        a, b = (cu, cv) if cu < cv else (cv, cu)
        merged_weight_map[(a, b)] = merged_weight_map.get((a, b), 0.0) + float(
            weights[edge_idx]
        )

    if merged_weight_map:
        pairs = sorted(merged_weight_map.keys())
        edges = np.asarray(pairs, dtype=np.int64)
        edge_weights = np.asarray(
            [merged_weight_map[p] for p in pairs],
            dtype=np.float64,
        )
    else:
        edges = np.empty((0, 2), dtype=np.int64)
        edge_weights = np.empty((0,), dtype=np.float64)

    return PixelGraph(
        node_rc=node_rc,
        node_xy=node_xy,
        edges=edges,
        edge_weights=edge_weights,
        grid=graph.grid,
    )


def drop_small_components(
    graph: PixelGraph,
    *,
    min_nodes: int,
) -> PixelGraph:
    """Drop whole connected components with fewer than ``min_nodes`` nodes.

    Unlike ``merge_neighbor_nodes`` (which contracts a tightly-adjacent component down
    to a single representative node), this removes small fragments entirely -- their
    nodes and incident edges -- since a component this small is more likely a spurious
    prediction artifact than a real, separately-standing piece of network.
    """
    n = int(graph.node_rc.shape[0])
    if n == 0 or min_nodes <= 1:
        return graph

    components = connected_components_nodes(graph)
    kept = [comp for comp in components if comp.shape[0] >= min_nodes]
    keep_ids = np.sort(np.concatenate(kept)) if kept else np.empty((0,), dtype=np.int64)
    if keep_ids.shape[0] == n:
        return graph

    old_to_new = np.full((n,), -1, dtype=np.int64)
    old_to_new[keep_ids] = np.arange(keep_ids.shape[0], dtype=np.int64)

    edges = np.asarray(graph.edges, dtype=np.int64)
    if edges.shape[0] == 0:
        new_edges = np.empty((0, 2), dtype=np.int64)
        new_weights = np.empty((0,), dtype=np.float64)
    else:
        keep_edge = (old_to_new[edges[:, 0]] >= 0) & (old_to_new[edges[:, 1]] >= 0)
        new_edges = old_to_new[edges[keep_edge]]
        weights = (
            np.asarray(graph.edge_weights, dtype=np.float64)
            if graph.edge_weights is not None
            else np.ones((edges.shape[0],), dtype=np.float64)
        )
        new_weights = weights[keep_edge]

    return PixelGraph(
        node_rc=graph.node_rc[keep_ids],
        node_xy=graph.node_xy[keep_ids],
        edges=new_edges,
        edge_weights=new_weights,
        grid=graph.grid,
    )


_ISOLATED_DIAGONAL_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),  # NW
    (-1, 1),  # NE
    (1, -1),  # SW
    (1, 1),  # SE
)


def repair_degree1_endpoints_diagonal_opposed(
    graph: PixelGraph,
    *,
    added_edge_weight: float = 1.0,
    include_isolated_nodes: bool = False,
) -> tuple[PixelGraph, dict[str, int | float | list[int]]]:
    """Reconnect degree-1 endpoints across a one-pixel diagonal gap.

    A 4-connected pixel graph breaks where a skeleton steps diagonally. For each
    endpoint (degree 1) whose single neighbor is axial (N, S, E or W), test only
    the two diagonals opposite to that neighbor (compass names follow image
    convention, row index increasing "south"):

    - neighbor at S -> test NW, NE
    - neighbor at N -> test SW, SE
    - neighbor at E -> test NW, SW
    - neighbor at W -> test NE, SE

    When ``include_isolated_nodes`` is True, also process degree-0 nodes: each
    isolated node looks at all four diagonal neighbors (NW, NE, SW, SE).

    If a node exists exactly at a tested diagonal cell, add an undirected edge
    (deduplicated, ``u < v``). Returns the updated graph plus repair stats.
    """
    empty_stats: dict[str, int | float | list[int]] = {
        "n_endpoints_before": 0,
        "n_endpoints_after": 0,
        "n_isolated_before": 0,
        "n_isolated_after": 0,
        "n_edges_added": 0,
        "added_edge_weight": float(added_edge_weight),
        "corrected_node_ids": [],
        "true_endpoint_node_ids_after": [],
    }
    n_nodes = int(graph.node_rc.shape[0])
    if n_nodes == 0:
        return graph, empty_stats
    weight_new = float(added_edge_weight)
    if weight_new <= 0.0:
        raise ValueError(f"added_edge_weight must be > 0, got {added_edge_weight}")

    edges_in = np.asarray(graph.edges, dtype=np.int64)
    weights_in = (
        np.asarray(graph.edge_weights, dtype=np.float64)
        if graph.edge_weights is not None
        else np.ones((edges_in.shape[0],), dtype=np.float64)
    )
    if weights_in.shape[0] != edges_in.shape[0]:
        raise ValueError(
            "edge_weights length must match edges rows, got "
            f"{weights_in.shape[0]} vs {edges_in.shape[0]}"
        )

    deg_before = node_degrees(edges_in, n_nodes)
    n_endpoints_before = int(np.count_nonzero(deg_before == 1))
    n_isolated_before = int(np.count_nonzero(deg_before == 0))
    process_isolated = bool(include_isolated_nodes) and n_isolated_before > 0
    if n_endpoints_before == 0 and not process_isolated:
        return graph, {
            **empty_stats,
            "n_endpoints_before": n_endpoints_before,
            "n_endpoints_after": n_endpoints_before,
            "n_isolated_before": n_isolated_before,
            "n_isolated_after": n_isolated_before,
            "added_edge_weight": float(weight_new),
        }

    adj = adjacency_list(edges_in, n_nodes)
    rc = np.asarray(graph.node_rc, dtype=np.int64)
    rc_to_id = {(int(r), int(c)): i for i, (r, c) in enumerate(rc.tolist())}

    existing_pairs = {(int(u), int(v)) for u, v in edges_in.tolist()}
    added_pairs: set[tuple[int, int]] = set()

    def _try_add_diagonal_edges(
        u: int, diag_offsets: tuple[tuple[int, int], ...]
    ) -> None:
        ur = int(rc[u, 0])
        uc = int(rc[u, 1])
        for ddr, ddc in diag_offsets:
            candidate = rc_to_id.get((ur + ddr, uc + ddc))
            if candidate is None or int(candidate) == u:
                continue
            a, b = (u, int(candidate)) if u < int(candidate) else (int(candidate), u)
            pair = (a, b)
            if pair in existing_pairs or pair in added_pairs:
                continue
            added_pairs.add(pair)

    # Neighbor direction (dr, dc) from endpoint to its unique direct neighbor
    # maps to diagonal offsets to test around the endpoint.
    diag_lookup: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]] = {
        (1, 0): ((-1, -1), (-1, 1)),  # neighbor at S -> NW, NE
        (-1, 0): ((1, -1), (1, 1)),  # neighbor at N -> SW, SE
        (0, 1): ((-1, -1), (1, -1)),  # neighbor at E -> NW, SW
        (0, -1): ((-1, 1), (1, 1)),  # neighbor at W -> NE, SE
    }

    endpoint_ids = np.flatnonzero(deg_before == 1).astype(np.int64)
    for u in endpoint_ids.tolist():
        nbrs = adj[u]
        if len(nbrs) != 1:
            continue
        v = int(nbrs[0])
        dr = int(rc[v, 0] - rc[u, 0])
        dc = int(rc[v, 1] - rc[u, 1])
        diag_offsets = diag_lookup.get((dr, dc))
        if diag_offsets is None:
            # Strict rule: only axial direct-neighbor directions are handled.
            continue
        _try_add_diagonal_edges(u, diag_offsets)

    if process_isolated:
        isolated_ids = np.flatnonzero(deg_before == 0).astype(np.int64)
        for u in isolated_ids.tolist():
            _try_add_diagonal_edges(u, _ISOLATED_DIAGONAL_OFFSETS)

    if not added_pairs:
        return graph, {
            "n_endpoints_before": n_endpoints_before,
            "n_endpoints_after": n_endpoints_before,
            "n_isolated_before": n_isolated_before,
            "n_isolated_after": n_isolated_before,
            "n_edges_added": 0,
            "added_edge_weight": float(weight_new),
            "corrected_node_ids": [],
            "true_endpoint_node_ids_after": endpoint_ids.astype(int).tolist(),
        }

    pairs_sorted = sorted(added_pairs)
    edges_add = np.asarray(pairs_sorted, dtype=np.int64)
    weights_add = np.full((edges_add.shape[0],), weight_new, dtype=np.float64)
    edges_out = np.concatenate([edges_in, edges_add], axis=0)
    weights_out = np.concatenate([weights_in, weights_add], axis=0)

    deg_after = node_degrees(edges_out, n_nodes)
    n_endpoints_after = int(np.count_nonzero(deg_after == 1))
    n_isolated_after = int(np.count_nonzero(deg_after == 0))
    corrected_nodes = np.unique(edges_add.reshape(-1)).astype(np.int64)
    true_endpoints_after = np.flatnonzero(deg_after == 1).astype(np.int64)
    updated = PixelGraph(
        node_rc=graph.node_rc,
        node_xy=graph.node_xy,
        edges=edges_out,
        edge_weights=weights_out,
        grid=graph.grid,
    )
    return updated, {
        "n_endpoints_before": n_endpoints_before,
        "n_endpoints_after": n_endpoints_after,
        "n_isolated_before": n_isolated_before,
        "n_isolated_after": n_isolated_after,
        "n_edges_added": int(edges_add.shape[0]),
        "added_edge_weight": float(weight_new),
        "corrected_node_ids": corrected_nodes.astype(int).tolist(),
        "true_endpoint_node_ids_after": true_endpoints_after.astype(int).tolist(),
    }


def repair_degree1_endpoints_within_radius(
    graph: PixelGraph,
    *,
    radius_m: float,
    added_edge_weight: float = 1.0,
    include_isolated_nodes: bool = True,
) -> tuple[PixelGraph, dict[str, int | float | list[int]]]:
    """Link every pair of endpoints (and, optionally, isolated nodes) closer than ``radius_m``.

    Radius-based counterpart of ``repair_degree1_endpoints_diagonal_opposed`` (which
    only bridges a one-pixel diagonal gap): it works in XY meters, so it can bridge
    larger prediction gaps, and runs later in the pipeline (after RDP / merge). Every
    candidate pair within ``radius_m`` gets a new edge (unless already present), not
    only each node's nearest candidate. Returns the updated graph plus repair stats.
    """
    empty_stats: dict[str, int | float | list[int]] = {
        "n_endpoints_before": 0,
        "n_endpoints_after": 0,
        "n_isolated_before": 0,
        "n_isolated_after": 0,
        "n_edges_added": 0,
        "added_edge_weight": float(added_edge_weight),
        "radius_m": float(radius_m),
        "corrected_node_ids": [],
    }
    n_nodes = int(graph.node_rc.shape[0])
    if n_nodes == 0:
        return graph, empty_stats
    if radius_m <= 0:
        raise ValueError(f"radius_m must be > 0, got {radius_m}")
    weight_new = float(added_edge_weight)
    if weight_new <= 0.0:
        raise ValueError(f"added_edge_weight must be > 0, got {added_edge_weight}")

    edges_in = np.asarray(graph.edges, dtype=np.int64)
    weights_in = (
        np.asarray(graph.edge_weights, dtype=np.float64)
        if graph.edge_weights is not None
        else np.ones((edges_in.shape[0],), dtype=np.float64)
    )
    if weights_in.shape[0] != edges_in.shape[0]:
        raise ValueError(
            "edge_weights length must match edges rows, got "
            f"{weights_in.shape[0]} vs {edges_in.shape[0]}"
        )

    deg_before = node_degrees(edges_in, n_nodes)
    n_endpoints_before = int(np.count_nonzero(deg_before == 1))
    n_isolated_before = int(np.count_nonzero(deg_before == 0))

    candidate_mask = deg_before == 1
    if include_isolated_nodes:
        candidate_mask = candidate_mask | (deg_before == 0)
    candidate_ids = np.flatnonzero(candidate_mask).astype(np.int64)

    if candidate_ids.shape[0] < 2:
        return graph, {
            **empty_stats,
            "n_endpoints_before": n_endpoints_before,
            "n_endpoints_after": n_endpoints_before,
            "n_isolated_before": n_isolated_before,
            "n_isolated_after": n_isolated_before,
        }

    # Candidates are few (endpoints / isolated nodes after RDP + merge), so a dense
    # all-pairs distance matrix is simple and fast enough (no KD-tree needed).
    xy = graph.node_xy[candidate_ids]  # (C, 2)
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    ci, cj = np.triu_indices(candidate_ids.shape[0], k=1)
    within = dist[ci, cj] <= float(radius_m)

    existing_pairs = {(int(u), int(v)) for u, v in edges_in.tolist()}
    added_pairs: set[tuple[int, int]] = set()
    for li, lj in zip(ci[within].tolist(), cj[within].tolist()):
        u = int(candidate_ids[li])
        v = int(candidate_ids[lj])
        pair = (u, v) if u < v else (v, u)
        if pair in existing_pairs:
            continue
        added_pairs.add(pair)

    if not added_pairs:
        return graph, {
            "n_endpoints_before": n_endpoints_before,
            "n_endpoints_after": n_endpoints_before,
            "n_isolated_before": n_isolated_before,
            "n_isolated_after": n_isolated_before,
            "n_edges_added": 0,
            "added_edge_weight": float(weight_new),
            "radius_m": float(radius_m),
            "corrected_node_ids": [],
        }

    pairs_sorted = sorted(added_pairs)
    edges_add = np.asarray(pairs_sorted, dtype=np.int64)
    weights_add = np.full((edges_add.shape[0],), weight_new, dtype=np.float64)
    edges_out = np.concatenate([edges_in, edges_add], axis=0)
    weights_out = np.concatenate([weights_in, weights_add], axis=0)

    deg_after = node_degrees(edges_out, n_nodes)
    n_endpoints_after = int(np.count_nonzero(deg_after == 1))
    n_isolated_after = int(np.count_nonzero(deg_after == 0))
    corrected_nodes = np.unique(edges_add.reshape(-1)).astype(np.int64)

    updated = PixelGraph(
        node_rc=graph.node_rc,
        node_xy=graph.node_xy,
        edges=edges_out,
        edge_weights=weights_out,
        grid=graph.grid,
    )
    return updated, {
        "n_endpoints_before": n_endpoints_before,
        "n_endpoints_after": n_endpoints_after,
        "n_isolated_before": n_isolated_before,
        "n_isolated_after": n_isolated_after,
        "n_edges_added": int(edges_add.shape[0]),
        "added_edge_weight": float(weight_new),
        "radius_m": float(radius_m),
        "corrected_node_ids": corrected_nodes.astype(int).tolist(),
    }


def _walk_polyline(
    start: int,
    nxt: int,
    adj: list[list[int]],
    degree: np.ndarray,
    used_undirected: set[tuple[int, int]],
) -> list[int]:
    """Walk from ``start`` through ``nxt`` until a critical node (or cycle close)."""
    path = [start, nxt]
    u, v = start, nxt
    used_undirected.add((min(u, v), max(u, v)))
    while True:
        if degree[v] != 2:
            break
        neighbors = adj[v]
        candidates = [w for w in neighbors if w != u]
        if not candidates:
            break
        w = candidates[0]
        key = (min(v, w), max(v, w))
        if key in used_undirected:
            break
        used_undirected.add(key)
        path.append(w)
        u, v = v, w
        if v == start:
            # Closed cycle walked from an arbitrary break point.
            break
    return path


def extract_polylines(graph: PixelGraph) -> list[np.ndarray]:
    """Split the graph into polylines between critical nodes (degree != 2).

    Isolated nodes (degree 0) are returned as length-1 paths. Pure cycles of
    only degree-2 nodes are broken at an arbitrary node and returned as a
    closed path (first == last).
    """
    n = int(graph.node_rc.shape[0])
    if n == 0:
        return []
    adj = adjacency_list(graph.edges, n)
    deg = node_degrees(graph.edges, n)
    used: set[tuple[int, int]] = set()
    polylines: list[np.ndarray] = []

    # Paths starting at critical nodes (degree != 2).
    for s in range(n):
        if deg[s] == 2:
            continue
        if deg[s] == 0:
            polylines.append(np.array([s], dtype=np.int64))
            continue
        for nbr in adj[s]:
            key = (min(s, nbr), max(s, nbr))
            if key in used:
                continue
            path = _walk_polyline(s, nbr, adj, deg, used)
            polylines.append(np.asarray(path, dtype=np.int64))

    # Remaining pure cycles (all degree-2).
    for s in range(n):
        if deg[s] != 2:
            continue
        for nbr in adj[s]:
            key = (min(s, nbr), max(s, nbr))
            if key in used:
                continue
            path = _walk_polyline(s, nbr, adj, deg, used)
            # Ensure closed representation when we returned to start.
            if path[0] != path[-1] and path[-1] in adj[path[0]]:
                close = (min(path[-1], path[0]), max(path[-1], path[0]))
                if close not in used:
                    used.add(close)
                    path = path + [path[0]]
            polylines.append(np.asarray(path, dtype=np.int64))

    return polylines


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance from ``point`` to segment ``a``–``b``."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return float(np.linalg.norm(point - a))
    t = float(np.dot(point - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    proj = a + t * ab
    return float(np.linalg.norm(point - proj))


def ramer_douglas_peucker(
    points_xy: np.ndarray,
    epsilon_m: float,
) -> np.ndarray:
    """Ramer–Douglas–Peucker keep-mask for an open or closed polyline.

    Returns a boolean array of shape ``(M,)``. Endpoints are always kept.
    For a closed ring (``points[0] == points[-1]`` within 1e-9), the first and
    last entries are both kept and correspond to the same vertex.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    m = int(pts.shape[0])
    keep = np.zeros(m, dtype=bool)
    if m == 0:
        return keep
    if m <= 2:
        keep[:] = True
        return keep
    eps = float(epsilon_m)
    if eps < 0:
        raise ValueError(f"epsilon_m must be >= 0, got {epsilon_m}")

    # Iterative stack of (i0, i1) index ranges inclusive.
    stack: list[tuple[int, int]] = [(0, m - 1)]
    keep[0] = True
    keep[m - 1] = True
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a = pts[i0]
        b = pts[i1]
        segment = pts[i0 + 1 : i1]
        if segment.shape[0] == 0:
            continue
        # Distances for interior points.
        dists = np.empty(segment.shape[0], dtype=np.float64)
        for k in range(segment.shape[0]):
            dists[k] = _point_segment_distance(segment[k], a, b)
        k_max = int(np.argmax(dists))
        d_max = float(dists[k_max])
        if d_max > eps:
            i_max = i0 + 1 + k_max
            keep[i_max] = True
            stack.append((i0, i_max))
            stack.append((i_max, i1))
    return keep


def simplify_pixel_graph_rdp(
    graph: PixelGraph,
    epsilon_m: float = DEFAULT_RDP_EPSILON_M,
) -> PixelGraph:
    """Simplify a pixel graph by RDP on each extracted polyline.

    Critical nodes (degree != 2) are always retained. Returns a new
    ``PixelGraph`` with reindexed nodes and undirected deduplicated edges.

    When several polylines collapse onto the same undirected edge, the edge
    weight is the **minimum** hop length among those paths (not the sum).
    """
    n = int(graph.node_rc.shape[0])
    if n == 0:
        return graph

    polylines = extract_polylines(graph)
    keep_nodes = np.zeros(n, dtype=bool)
    new_edge_weight_map: dict[tuple[int, int], float] = {}

    for path in polylines:
        if path.shape[0] == 0:
            continue
        if path.shape[0] == 1:
            keep_nodes[int(path[0])] = True
            continue
        # Drop duplicate closing vertex for RDP coords if present.
        closed = path.shape[0] >= 3 and int(path[0]) == int(path[-1])
        idx = path[:-1] if closed else path
        pts = graph.node_xy[idx]
        mask = ramer_douglas_peucker(pts, epsilon_m=epsilon_m)
        kept_idx = idx[mask]
        for node_id in kept_idx:
            keep_nodes[int(node_id)] = True
        # Chain edges along simplified vertices.
        pos_in_path = {int(node_id): i for i, node_id in enumerate(idx.tolist())}
        for a, b in zip(kept_idx[:-1], kept_idx[1:]):
            ua, ub = int(a), int(b)
            if ua == ub:
                continue
            pa = pos_in_path[ua]
            pb = pos_in_path[ub]
            w = float(abs(pb - pa))
            key = (min(ua, ub), max(ua, ub))
            w_edge = max(w, 1.0)
            prev = new_edge_weight_map.get(key)
            new_edge_weight_map[key] = (
                w_edge if prev is None else min(float(prev), w_edge)
            )
        if closed and kept_idx.shape[0] >= 2:
            ua, ub = int(kept_idx[-1]), int(kept_idx[0])
            if ua != ub:
                m = int(idx.shape[0])
                pa = pos_in_path[ua]
                pb = pos_in_path[ub]
                w_cycle = float((pb - pa) % m)
                if w_cycle <= 0.0:
                    w_cycle = float(m)
                key = (min(ua, ub), max(ua, ub))
                w_edge = max(w_cycle, 1.0)
                prev = new_edge_weight_map.get(key)
                new_edge_weight_map[key] = (
                    w_edge if prev is None else min(float(prev), w_edge)
                )

    # Reindex the kept nodes (critical nodes, RDP vertices and isolated nodes).
    old_ids = np.flatnonzero(keep_nodes).astype(np.int64)
    if old_ids.shape[0] == 0:
        return PixelGraph(
            node_rc=np.empty((0, 2), dtype=np.int64),
            node_xy=np.empty((0, 2), dtype=np.float64),
            edges=np.empty((0, 2), dtype=np.int64),
            edge_weights=np.empty((0,), dtype=np.float64),
            grid=graph.grid,
        )

    remap = np.full(n, -1, dtype=np.int64)
    remap[old_ids] = np.arange(old_ids.shape[0], dtype=np.int64)
    node_rc = graph.node_rc[old_ids]
    node_xy = graph.node_xy[old_ids]
    remapped_weight_map: dict[tuple[int, int], float] = {}
    for (u, v), w in new_edge_weight_map.items():
        ru = int(remap[u])
        rv = int(remap[v])
        if ru < 0 or rv < 0 or ru == rv:
            continue
        a, b = (ru, rv) if ru < rv else (rv, ru)
        remapped_weight_map[(a, b)] = remapped_weight_map.get((a, b), 0.0) + float(w)
    if remapped_weight_map:
        pairs = sorted(remapped_weight_map.keys())
        edges = np.asarray(pairs, dtype=np.int64)
        edge_weights = np.asarray(
            [remapped_weight_map[p] for p in pairs],
            dtype=np.float64,
        )
    else:
        edges = np.empty((0, 2), dtype=np.int64)
        edge_weights = np.empty((0,), dtype=np.float64)

    return PixelGraph(
        node_rc=node_rc,
        node_xy=node_xy,
        edges=edges,
        edge_weights=edge_weights,
        grid=graph.grid,
    )
