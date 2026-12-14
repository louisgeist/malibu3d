"""Predicted mask -> network graph, for the APLS evaluation of the network task.

``build_processed_network_graph_from_mask`` turns an already-thresholded boolean mask
(a predicted probability raster) into a pixel graph comparable to the ground-truth
graphs: morphology -> small-object removal -> skeletonization -> pixel graph ->
endpoint fix -> RDP -> node merge -> optional radius linking -> small-component removal.
The parameters of the reported APLS are the defaults of ``eval_apls.run``.

Depends on numpy and scikit-image (no geopandas / GDAL; GeoPackage output is in
``label_utils``).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from skimage.morphology import remove_small_objects, skeletonize

from pointcept.evaluation.network import xy_raster_utils as xy_rast


class StageTimer:
    """Optional wall-clock timer of the pipeline stages.

    When enabled, each entered stage adds its seconds to ``timings[name]`` (skipped
    stages are absent).
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.timings: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + (
                time.perf_counter() - t0
            )


@dataclass(frozen=True)
class ProcessedNetworkGraph:
    """Result of the pipeline: final graph and per-stage wall-clock timings."""

    graph_final: xy_rast.PixelGraph
    # Wall-clock seconds per executed stage when ``collect_timings=True``; else None.
    stage_timings: dict[str, float] | None = None


def build_processed_network_graph_from_mask(
    mask: np.ndarray,
    grid: xy_rast.GridSpec,
    *,
    connectivity: int = 4,
    morph_connectivity: int = 4,
    open_iterations: int = 1,
    close_iterations: int = 5,
    remove_small_objects_enabled: bool = True,
    remove_small_objects_min_size_px: int = 8,
    skeletonize_enabled: bool = True,
    rdp_epsilon_m: float = 2.0,
    endpoint_fix_enabled: bool = True,
    endpoint_fix_stage: str = "pre_rdp",
    endpoint_fix_added_edge_weight: float = 1.0,
    endpoint_fix_include_isolated_nodes: bool = True,
    merge_enabled: bool = True,
    merge_hop_threshold: float = 2.5,
    radius_fix_enabled: bool = False,
    radius_fix_radius_m: float = 5.0,
    radius_fix_added_edge_weight: float = 1.0,
    radius_fix_include_isolated_nodes: bool = True,
    min_component_nodes: int = 5,
    collect_timings: bool = False,
) -> ProcessedNetworkGraph:
    """Build the final pixel graph from an already-thresholded boolean mask.

    The APLS evaluation calls it with the defaults of ``eval_apls.run`` (8-connectivity,
    no endpoint fix, 5 m radius linking, no opening), not with the defaults below. The
    mask-side steps exist because predictions are noisy, several-pixel-wide blobs:

    - ``open_iterations`` / ``close_iterations``: morphological opening (removes thin
      noise) then closing (bridges small gaps); 0 disables a step.
    - ``remove_small_objects_*``: drop connected blobs smaller than the given size.
    - ``skeletonize_enabled``: Zhang-Suen thinning to a 1 px centerline (a thin mask,
      e.g. a rasterized ground truth, is left unchanged).
    - ``radius_fix_*`` (off by default; changes APLS): after the merge, link every pair
      of endpoints / isolated nodes closer than ``radius_fix_radius_m`` meters.
    - ``min_component_nodes``: finally drop connected components with fewer nodes
      (``0`` or ``1`` disables).

    ``collect_timings`` records the wall-clock time of each stage.
    """
    line_mask = np.asarray(mask, dtype=bool)
    if line_mask.shape != (grid.height, grid.width):
        raise ValueError(
            f"mask shape {line_mask.shape} != grid (H,W)=({grid.height}, {grid.width})"
        )
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    if morph_connectivity not in (4, 8):
        raise ValueError(f"morph_connectivity must be 4 or 8, got {morph_connectivity}")
    endpoint_fix_stage = str(endpoint_fix_stage).strip().lower()
    if endpoint_fix_stage not in ("pre_rdp", "post_rdp"):
        raise ValueError(
            "endpoint_fix_stage must be one of 'pre_rdp'|'post_rdp', got "
            f"{endpoint_fix_stage!r}"
        )

    timer = StageTimer(enabled=collect_timings)

    def _dilate(m: np.ndarray, iterations: int) -> np.ndarray:
        return xy_rast.morph_dilate_mask(
            m, iterations=iterations, connectivity=morph_connectivity
        )

    def _erode(m: np.ndarray, iterations: int) -> np.ndarray:
        return xy_rast.morph_erode_mask(
            m, iterations=iterations, connectivity=morph_connectivity
        )

    # Morphology: opening (if open_iterations > 0), then closing (if close_iterations > 0).
    if open_iterations > 0:
        # Opening (erode n times, then dilate n times) removes protrusions and noise
        # thinner than the structuring element. No border padding: open(A) is a subset
        # of A whatever the boundary convention.
        with timer.stage("open"):
            line_mask = _dilate(_erode(line_mask, open_iterations), open_iterations)
    if close_iterations > 0:
        # Closing (dilate n times, then erode n times) bridges small gaps in the mask.
        # The erosion would treat "outside the array" as background and eat real content
        # near the edges, while closing must never remove pixels. So the *dilated* mask is
        # padded with True before eroding, then cropped back (padding before the dilation
        # would instead spread the artificial border inward).
        with timer.stage("close"):
            dilated = _dilate(line_mask, close_iterations)
            padded = np.pad(
                dilated, close_iterations, mode="constant", constant_values=True
            )
            eroded = _erode(padded, close_iterations)
            line_mask = eroded[
                close_iterations:-close_iterations, close_iterations:-close_iterations
            ]

    if remove_small_objects_enabled and remove_small_objects_min_size_px > 0:
        with timer.stage("remove_small_objects"):
            line_mask = remove_small_objects(
                line_mask, min_size=remove_small_objects_min_size_px
            )

    if skeletonize_enabled:
        # A thresholded prediction is several pixels wide, not the 1 px centerline that
        # build_pixel_graph assumes: without thinning, every mask pixel becomes a node and
        # merge_neighbor_nodes collapses whole blobs into star-shaped hubs.
        with timer.stage("skeletonize"):
            line_mask = skeletonize(line_mask)

    with timer.stage("pixel_graph"):
        graph = xy_rast.build_pixel_graph(line_mask, grid, connectivity=connectivity)

    if endpoint_fix_enabled and endpoint_fix_stage == "pre_rdp":
        with timer.stage("endpoint_fix"):
            graph, _ = xy_rast.repair_degree1_endpoints_diagonal_opposed(
                graph,
                added_edge_weight=endpoint_fix_added_edge_weight,
                include_isolated_nodes=endpoint_fix_include_isolated_nodes,
            )
    with timer.stage("rdp"):
        graph = xy_rast.simplify_pixel_graph_rdp(graph, epsilon_m=rdp_epsilon_m)
    if endpoint_fix_enabled and endpoint_fix_stage == "post_rdp":
        with timer.stage("endpoint_fix"):
            graph, _ = xy_rast.repair_degree1_endpoints_diagonal_opposed(
                graph,
                added_edge_weight=endpoint_fix_added_edge_weight,
                include_isolated_nodes=endpoint_fix_include_isolated_nodes,
            )

    if merge_enabled:
        with timer.stage("merge"):
            graph = xy_rast.merge_neighbor_nodes(
                graph, hop_threshold=merge_hop_threshold
            )

    # Radius linking: bridges larger gaps (in meters) between dangling ends left after
    # RDP + merge.
    if radius_fix_enabled:
        with timer.stage("radius_fix"):
            graph, _ = xy_rast.repair_degree1_endpoints_within_radius(
                graph,
                radius_m=radius_fix_radius_m,
                added_edge_weight=radius_fix_added_edge_weight,
                include_isolated_nodes=radius_fix_include_isolated_nodes,
            )

    # Last, so it removes small fragments whatever stage produced them.
    if min_component_nodes > 1:
        with timer.stage("min_component_nodes"):
            graph = xy_rast.drop_small_components(graph, min_nodes=min_component_nodes)

    return ProcessedNetworkGraph(
        graph_final=graph,
        stage_timings=dict(timer.timings) if collect_timings else None,
    )
