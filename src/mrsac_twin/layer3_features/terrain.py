"""Terrain features from the DEM -- Report Section 4, Layer 3 ("Terrain features:
slope, flow accumulation, drainage network from DEM").

Everything here is computed on the common analysis grid in metres.

Products
--------
``filled``    Depression-filled DEM (hydrologically conditioned).
``slope``     Slope in degrees, and its tangent, from a 3x3 Horn gradient.
``flowdir``   D8 flow direction (index of the steepest downslope neighbour).
``flowacc``   Number of upslope cells draining through each cell.
``twi``       Topographic Wetness Index, ln(a / tan(beta)).
``hand``      Height Above Nearest Drainage, in metres.
``drainage``  Boolean channel network (flowacc above a threshold).

WHY HAND MATTERS: for a fill-based inundation model, HAND is the single most
informative predictor. It answers "how far above the nearest stream is this
cell, following the actual flow path?" -- which is much closer to flood
susceptibility than raw elevation, and it is what makes a simplified model
behave sensibly instead of flooding arbitrary local dips.
"""
from __future__ import annotations

import numpy as np

from ..common.logging_utils import get_logger

log = get_logger("layer3.terrain")

# D8 neighbourhood, in (drow, dcol) order matching the codes below.
_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def fill_depressions(dem: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    """Hydrologically condition the DEM: priority-flood fill with an epsilon slope.

    (Barnes, Lehman & Mulla 2014, "Priority-flood".)

    Starting from the grid boundary, cells are popped from a min-heap in order of
    increasing water level. Each unvisited neighbour is raised to at least
    ``popped_elevation + epsilon``. This does two jobs at once:

      1. **Fills sinks.** A raw SRTM tile is full of small spurious pits; a D8
         flow accumulation run on unfilled data terminates in them and the
         drainage network comes out fragmented.
      2. **Removes flats.** This is the part a plain morphological fill (Wang &
         Liu / ``skimage.reconstruction``) does NOT do. That method fills pits to
         a perfectly level plateau, and on a level plateau every D8 neighbour has
         zero drop, so flow direction is undefined and accumulation dies there.
         An earlier version of this module used that approach and produced a
         maximum flow accumulation of 327 cells over a 120 km2 AOI -- physically
         impossible for a catchment containing the Panchganga. The epsilon term
         imposes a minute but strictly monotonic gradient across every filled
         surface, so a descending path to the boundary always exists.

    ``epsilon`` is 0.1 mm per cell. Even across a flat several hundred cells
    long the accumulated drift stays well under a centimetre -- far below SRTM's
    vertical error, so it cannot distort the terrain.
    """
    import heapq

    work = np.array(dem, dtype="float64")
    nan_mask = ~np.isfinite(work)
    if nan_mask.any():
        work[nan_mask] = np.nanmax(work[~nan_mask])

    rows, cols = work.shape
    filled = np.full(work.shape, np.inf, dtype="float64")
    closed = np.zeros(work.shape, dtype=bool)
    heap: list[tuple[float, int, int]] = []

    # Seed the heap with the entire boundary: these cells drain off-grid.
    for r in range(rows):
        for c in (0, cols - 1):
            heapq.heappush(heap, (work[r, c], r, c))
            closed[r, c] = True
            filled[r, c] = work[r, c]
    for c in range(cols):
        for r in (0, rows - 1):
            if not closed[r, c]:
                heapq.heappush(heap, (work[r, c], r, c))
                closed[r, c] = True
                filled[r, c] = work[r, c]

    while heap:
        z, r, c = heapq.heappop(heap)
        for dr, dc in _D8:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or closed[nr, nc]:
                continue
            closed[nr, nc] = True
            nz = max(work[nr, nc], z + epsilon)
            filled[nr, nc] = nz
            heapq.heappush(heap, (nz, nr, nc))

    out = filled.astype("float32")
    raised = int((filled > work + 0.001).sum())
    log.info(
        "Priority-flood fill: %d cells raised >1mm (%.2f%% of grid), max raise %.2f m",
        raised, 100 * raised / out.size, float((filled - work).max()),
    )
    return out


def slope_aspect(dem: np.ndarray, cell_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Slope (degrees) and aspect (degrees from north) via Horn's 3x3 method."""
    z = np.pad(dem, 1, mode="edge")
    # Horn's weighted finite differences.
    dzdx = (
        (z[:-2, 2:] + 2 * z[1:-1, 2:] + z[2:, 2:])
        - (z[:-2, :-2] + 2 * z[1:-1, :-2] + z[2:, :-2])
    ) / (8 * cell_size)
    dzdy = (
        (z[2:, :-2] + 2 * z[2:, 1:-1] + z[2:, 2:])
        - (z[:-2, :-2] + 2 * z[:-2, 1:-1] + z[:-2, 2:])
    ) / (8 * cell_size)
    slope_rad = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.degrees(np.arctan2(dzdy, -dzdx)) % 360.0
    return np.degrees(slope_rad).astype("float32"), aspect.astype("float32")


def d8_flow(dem: np.ndarray, cell_size: float) -> tuple[np.ndarray, np.ndarray]:
    """D8 flow direction and flow accumulation (in cell counts).

    Returns ``(flowdir, flowacc)`` where ``flowdir`` holds the flat index of the
    receiving cell, or -1 for a cell that drains off the grid edge.

    Implementation note: the accumulation is done by processing cells in order
    of DESCENDING elevation. Because water only ever moves downhill on a
    depression-filled surface, that order guarantees a cell's own accumulation
    is final before it donates to its receiver -- a topological sort for free,
    without building an explicit graph.
    """
    rows, cols = dem.shape
    n = rows * cols
    z = dem.astype("float64")

    receiver = np.full(dem.shape, -1, dtype="int64")
    best_drop = np.zeros(dem.shape, dtype="float64")
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")

    for dr, dc in _D8:
        dist = cell_size * np.hypot(dr, dc)
        # Shift the elevation grid by the neighbour offset. Cells whose
        # neighbour would fall outside the grid stay at +inf, so they never win.
        shifted = np.full_like(z, np.inf)
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), cols - max(0, dc)
        shifted[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]

        drop = (z - shifted) / dist  # slope towards this neighbour
        valid = np.zeros(dem.shape, dtype=bool)
        valid[r0:r1, c0:c1] = True

        upd = valid & (drop > best_drop)
        receiver[upd] = ((rr + dr) * cols + (cc + dc))[upd]
        best_drop[upd] = drop[upd]

    receiver = receiver.ravel()

    # Accumulate: every cell starts with itself, then pushes its total downslope.
    acc = np.ones(n, dtype="float64")
    order = np.argsort(z.ravel())[::-1]  # highest first
    for idx in order:
        rec = receiver[idx]
        if rec >= 0:
            acc[rec] += acc[idx]

    flowdir = receiver.reshape(dem.shape)
    flowacc = acc.reshape(dem.shape).astype("float32")
    log.info("D8 flow accumulation: max %.0f cells (%.2f km2 contributing)",
             flowacc.max(), flowacc.max() * cell_size ** 2 / 1e6)
    return flowdir, flowacc


def topographic_wetness_index(
    flowacc: np.ndarray, slope_deg: np.ndarray, cell_size: float
) -> np.ndarray:
    """TWI = ln(a / tan(beta)), the classic steady-state wetness index.

    ``a`` is upslope contributing area per unit contour width. Slope is floored
    at a small positive value because tan(0) would divide by zero on flat cells
    -- which, on a 30 m DEM of a floodplain, is a great many cells.
    """
    a = (flowacc * cell_size ** 2) / cell_size  # area per unit contour width, m
    tan_beta = np.tan(np.radians(np.maximum(slope_deg, 0.1)))
    twi = np.log(np.maximum(a, cell_size) / tan_beta)
    return twi.astype("float32")


def height_above_drainage(
    dem: np.ndarray,
    flowdir: np.ndarray,
    flowacc: np.ndarray,
    drainage_threshold_cells: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Height Above Nearest Drainage (HAND), following D8 flow paths.

    Returns ``(hand, drainage_mask)``.

    Each cell's HAND is its elevation minus the elevation of the first drainage
    cell reached by travelling downslope. Computed in ascending-elevation order
    so that a receiver's drainage elevation is always resolved before its
    donors need it.
    """
    rows, cols = dem.shape
    n = rows * cols
    z = dem.ravel().astype("float64")
    rec = flowdir.ravel()

    drainage = (flowacc >= drainage_threshold_cells).ravel()
    # Elevation of the drainage cell each cell ultimately routes to.
    drain_z = np.full(n, np.nan, dtype="float64")
    drain_z[drainage] = z[drainage]

    order = np.argsort(z)  # lowest first
    for idx in order:
        if np.isfinite(drain_z[idx]):
            continue
        r = rec[idx]
        if r >= 0 and np.isfinite(drain_z[r]):
            drain_z[idx] = drain_z[r]

    # Anything still unresolved drains off-grid without meeting a channel;
    # fall back to the cell's own elevation, giving HAND = 0 (conservative).
    unresolved = ~np.isfinite(drain_z)
    drain_z[unresolved] = z[unresolved]

    hand = np.maximum(z - drain_z, 0.0).reshape(dem.shape).astype("float32")
    log.info("HAND: drainage network %d cells (%.1f%%), HAND median %.1f m, p95 %.1f m",
             int(drainage.sum()), 100 * drainage.mean(),
             float(np.median(hand)), float(np.percentile(hand, 95)))
    return hand, drainage.reshape(dem.shape)


def compute_all(dem: np.ndarray, cell_size: float, drainage_threshold_cells: int = 200) -> dict:
    """Run the full terrain feature chain and return every product."""
    filled = fill_depressions(dem)
    slope, aspect = slope_aspect(filled, cell_size)
    flowdir, flowacc = d8_flow(filled, cell_size)
    twi = topographic_wetness_index(flowacc, slope, cell_size)
    hand, drainage = height_above_drainage(filled, flowdir, flowacc, drainage_threshold_cells)
    log.info("Terrain: slope median %.2f deg, TWI %.1f..%.1f",
             float(np.median(slope)), float(twi.min()), float(twi.max()))
    return {
        "dem": dem.astype("float32"),
        "filled": filled,
        "slope": slope,
        "aspect": aspect,
        "flowdir": flowdir,
        "flowacc": flowacc,
        "twi": twi,
        "hand": hand,
        "drainage": drainage.astype("float32"),
    }
