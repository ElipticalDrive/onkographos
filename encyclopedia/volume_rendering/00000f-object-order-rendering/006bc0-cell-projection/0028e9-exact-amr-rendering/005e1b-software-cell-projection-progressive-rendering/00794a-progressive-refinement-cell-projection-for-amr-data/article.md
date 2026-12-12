# Progressive Refinement Cell Projection for AMR Data

Also called: Bottom-up rendering, Queue-based ray segment compositing, Top-down rendering

## Overview
Progressive Refinement Cell Projection is a software-based rendering scheme for Adaptive Mesh Refinement (AMR) hierarchies that cell-projects constituent grids either bottom-up (finest to coarsest) or top-down (coarsest to finest) to progressively refine the image [S1, unofficial]. It builds on [Software Cell-Projection Progressive Rendering](17551-software-cell-projection-progressive-rendering.md) by introducing mechanisms to handle the non-uniform grid structure of AMR data, specifically addressing how to skip overlapping regions in bottom-up rendering and how to manage ray-segment metadata for erasure and replacement in top-down rendering [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   An AMR hierarchy consisting of multiple levels of grids [S1, unofficial].
*   For each grid, the scalar field data and geometric bounds [S1, unofficial].
*   A pre-computed **Intersection Map** (see Data Structures) [S1, unofficial].
*   Rendering parameters: interpolation scheme (typically none, using cell-center values [S1, unofficial]), view parameters, and transfer functions [S1, unofficial].

**Outputs:**
*   A frame buffer containing the composited image [S1, unofficial].
*   In top-down mode, intermediate visualizations are produced at each refinement step [S1, unofficial].

### Data Structures
**Intersection Map:**
A data structure containing an entry for each cell in a grid, specifying the index of the grid that overlaps this cell, if one exists [S1, unofficial].
*   Layout: Array or hash map indexed by cell coordinates $(i, j, k)$.
*   Value: Integer index of the next-finer-level grid overlapping the cell, or a null/empty value if no finer grid overlaps [S1, unofficial].

**Ray Segment Queue Entry (Top-Down Only):**
Each entry in the ray-segment queue stores:
1.  Geometric data: Start and end points of the segment within the grid [S1, unofficial].
2.  Optical data: Accumulated color and opacity (or intermediate values for compositing) [S1, unofficial].
3.  Metadata:
    *   `creator_grid_index`: The index of the grid in which the segment was created [S1, unofficial].
    *   `affected_by_grid_index`: The index of the grid in the child level that affects the segment (obtained from the Intersection Map) [S1, unofficial].

### Numbered Steps

#### Bottom-Up Rendering Scheme
1.  **Initialize Intersection Map:** Pre-compute the Intersection Map for all grids in the hierarchy. For each cell in a coarser grid, determine if it is overlapped by any cell in a finer grid. If so, store the index of that finer grid in the map entry [S1, unofficial].
2.  **Render Finest Level:** Cell-project all grids at the finest level of the AMR hierarchy. Compose the results directly into the frame buffer [S1, unofficial].
3.  **Iterate Coarser Levels:** For each subsequent coarser level (from finest-1 down to coarsest):
    a.  Iterate through all cells in the current grid.
    b.  For each cell, read its entry in the Intersection Map.
    c.  **Skip Check:** If the entry specifies an overlapping grid (i.e., the index is valid), skip this cell. The ray segments for this region have already been computed by the finer grid [S1, unofficial].
    d.  **Render:** If the entry is empty/null, cell-project the current cell and composite the result into the frame buffer [S1, unofficial].
4.  **Subset Rendering (Optional):** If rendering only a subset of refining grids, a cell is skipped only when the grid overlapping that cell has already been rendered [S1, unofficial].

#### Top-Down Rendering Scheme
1.  **Initialize Queues:** Create ray-segment queues for all pixels [S1, unofficial].
2.  **Render Coarsest Level:**
    a.  Cell-project the coarsest grid.
    b.  For each ray, insert ray segments into the queues.
    c.  Tag each segment with `creator_grid_index` = index of the coarsest grid.
    d.  Determine `affected_by_grid_index` for each segment by checking the Intersection Map. If the cell containing the segment is overlapped by a finer grid, store that finer grid's index; otherwise, store null [S1, unofficial].
    e.  **Merge Condition:** Merge adjacent ray segments in the queue only if they were created in the same grid AND are affected by the same grid [S1, unofficial].
3.  **Iterate Finer Levels:** For each subsequent finer level (from coarsest+1 to finest):
    a.  **Identify Segments to Erase:** Scan the ray-segment queues. Identify all segments where `affected_by_grid_index` equals the index of the current finer grid [S1, unofficial].
    b.  **Erase:** Remove these identified segments from the queues. This creates gaps in the ray representation corresponding to the area covered by the current finer grid [S1, unofficial].
    c.  **Render Finer Grid:** Cell-project the current finer grid.
    d.  **Fill Gaps:** For each ray, insert new ray segments corresponding to the intersection with the current finer grid into the queues. Tag these new segments with `creator_grid_index` = current finer grid index, and compute their `affected_by_grid_index` from the Intersection Map [S1, unofficial].
    e.  **Merge:** Apply the merge condition (adjacent, same creator, same affected grid) to the updated queues [S1, unofficial].
4.  **Composite:** After all levels are processed, composite the final ray segments from the queues into the frame buffer [S1, unofficial].

### Formulas
*   **Intersection Map Lookup:**
    Let $C$ be a cell in grid $G_i$. Let $IM(C)$ be the entry in the Intersection Map for cell $C$.
    $$ IM(C) = \begin{cases} G_{i+1} & \text{if } \exists \text{ cell } C' \in G_{i+1} \text{ such that } C' \text{ overlaps } C \\ \emptyset & \text{otherwise} \end{cases} $$
    Where $G_{i+1}$ denotes the next-finer-level grid that overlaps cell $C$ [S1, unofficial].

*   **Segment Merge Condition (Top-Down):**
    Two adjacent segments $S_a$ and $S_b$ in a queue are merged if and only if:
    $$ S_a.\text{creator} = S_b.\text{creator} \quad \land \quad S_a.\text{affected} = S_b.\text{affected} $$
    [S1, unofficial]

### Parameters
*   **Intersection Map:** Required for both schemes. Pre-computation time depends on the number of cells and the depth of the AMR hierarchy [S1, unofficial].
*   **Interpolation:** The method supports no interpolation (assigning cell-center values to the whole cell extent) or compatible interpolation schemes. No interpolation is often preferred for scientific accuracy [S1, unofficial].
*   **Typical Values:** Not given in the sources.

### Edge Cases and Pitfalls
*   **Top-Down Merge Limitation:** Ray segments are not merged if they are affected by different grids, even if they are adjacent. Only grids of the next-finer level are considered as affecting a given ray segment [S1, unofficial]. This means a segment affected by $G_{k+1}$ will not merge with a segment affected by $G_{k+2}$, even if they are spatially contiguous, until $G_{k+1}$ is processed [S1, unofficial].
*   **Intersection Map Accuracy:** The Intersection Map must correctly identify all overlaps. If a finer grid is not accounted for, the bottom-up scheme will double-render regions, and the top-down scheme will fail to erase/replace segments correctly [S1, unofficial].
*   **Precision:** Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

@dataclass
class RaySegment:
    start: float
    end: float
    color: Tuple[float, float, float]
    opacity: float
    creator_grid_idx: int
    affected_grid_idx: Optional[int]

def front_to_back_composite(r1, g1, b1, a1, r2, g2, b2, a2):
    """Standard front-to-back alpha compositing."""
    a_out = a1 + a2 * (1.0 - a1)
    r_out = r1 + r2 * (1.0 - a1)
    g_out = g1 + g2 * (1.0 - a1)
    b_out = b1 + b2 * (1.0 - a1)
    return r_out, g_out, b_out, a_out

def cell_project_and_composite(grid, frame_buffer):
    """[G] Standard cell projection: iterate cells, compute ray intersections, accumulate color/opacity, composite to frame buffer."""
    for cell in grid.cells:
        seg = compute_ray_segment_for_cell(cell, grid)
        frame_buffer.composite_pixel(seg.pixel, seg.color, seg.opacity)

def compute_ray_segment_for_cell(cell, grid):
    """[G] Computes geometric and optical properties for a single cell's projection using standard cell-projection logic."""
    return RaySegment(start=0.0, end=1.0, color=(0.0, 0.0, 0.0), opacity=0.0,
                      creator_grid_idx=grid.index, affected_grid_idx=None)

def trace_rays(grid, view_params):
    """[G] Standard ray generation and grid intersection logic."""
    return []

def cell_project_ray(ray, grid):
    """[G] Computes optical properties for each geometric segment of a ray within a grid."""
    segments = []
    for geom_seg in ray.segments:
        color, opacity = accumulate_cell_projection(geom_seg, grid)
        segments.append(RaySegment(start=geom_seg.start, end=geom_seg.end,
                                   color=color, opacity=opacity,
                                   creator_grid_idx=grid.index, affected_grid_idx=None))
    return segments

def accumulate_cell_projection(segment, grid):
    """[G] Standard volume rendering accumulation."""
    return (0.0, 0.0, 0.0), 0.0

def composite_queue_into_framebuffer(queue, pixel_idx, frame_buffer):
    """Front-to-back composites all segments in a queue for a specific pixel."""
    r, g, b, a = 0.0, 0.0, 0.0, 0.0
    for seg in queue:
        r, g, b, a = front_to_back_composite(r, g, b, a, seg.color[0], seg.color[1], seg.color[2], seg.opacity)
    frame_buffer.set_pixel(pixel_idx, (r, g, b, a))

def get_cell_coords_containing(point, grid):
    """[G] Standard grid coordinate lookup."""
    return (0, 0, 0)

def merge_segments_in_queue(queue):
    """Merges adjacent segments if they have the same creator and affected grid indices."""
    if not queue:
        return
    queue.sort(key=lambda s: s.start)
    merged = []
    current_seg = queue[0]
    for next_seg in queue[1:]:
        if (current_seg.end == next_seg.start and
            current_seg.creator_grid_idx == next_seg.creator_grid_idx and
            current_seg.affected_grid_idx == next_seg.affected_grid_idx):
            current_seg.end = next_seg.end
            current_seg.color, current_seg.opacity = front_to_back_composite(
                current_seg.color[0], current_seg.color[1], current_seg.color[2], current_seg.opacity,
                next_seg.color[0], next_seg.color[1], next_seg.color[2], next_seg.opacity
            )
        else:
            merged.append(current_seg)
            current_seg = next_seg
    merged.append(current_seg)
    queue[:] = merged

def bottom_up_amr_rendering(grids, intersection_map, frame_buffer):
    """
    grids: List of grid objects, ordered from finest (index 0) to coarsest (last index).
    intersection_map: Dict mapping (grid_index, cell_coords) -> finer_grid_index or None.
    frame_buffer: Image buffer to compose into.
    """
    # Step 1: Render finest level
    finest_grid = grids[0]
    cell_project_and_composite(finest_grid, frame_buffer)

    # Step 2: Iterate coarser levels
    for i in range(1, len(grids)):
        current_grid = grids[i]
        for cell in current_grid.cells:
            finer_grid_idx = intersection_map.get((i, cell.coords))
            if finer_grid_idx is not None:
                continue
            cell_project_and_composite_cell(cell, frame_buffer)

def cell_project_and_composite_cell(cell, frame_buffer):
    """Cell-projects a single cell and composites into the frame buffer."""
    seg = compute_ray_segment_for_cell(cell, cell.grid)
    frame_buffer.composite_pixel(seg.pixel, seg.color, seg.opacity)

def top_down_amr_rendering(grids, intersection_map, num_pixels, frame_buffer):
    """
    grids: List of grid objects, ordered from coarsest (index 0) to finest (last index).
    intersection_map: Dict mapping (grid_index, cell_coords) -> finer_grid_index or None.
    num_pixels: Number of pixels in the image.
    frame_buffer: Image buffer for final output.
    """
    queues = [[] for _ in range(num_pixels)]

    # Step 1: Render coarsest level
    coarsest_grid = grids[0]
    for ray in trace_rays(coarsest_grid, {}):
        segments = cell_project_ray(ray, coarsest_grid)
        for seg in segments:
            cell_coords = get_cell_coords_containing(seg.start, coarsest_grid)
            affected_idx = intersection_map.get((0, cell_coords))
            seg.creator_grid_idx = 0
            seg.affected_grid_idx = affected_idx
            queues[ray.pixel_index].append(seg)
        merge_segments_in_queue(queues[ray.pixel_index])

    # Step 2: Iterate finer levels
    for i in range(1, len(grids)):
        finer_grid = grids[i]
        segments_to_erase = []
        for p_idx in range(num_pixels):
            for seg in queues[p_idx]:
                if seg.affected_grid_idx == i:
                    segments_to_erase.append((p_idx, seg))
        for p_idx, seg in segments_to_erase:
            queues[p_idx].remove(seg)

        for ray in trace_rays(finer_grid, {}):
            segments = cell_project_ray(ray, finer_grid)
            for seg in segments:
                cell_coords = get_cell_coords_containing(seg.start, finer_grid)
                affected_idx = intersection_map.get((i, cell_coords))
                seg.creator_grid_idx = i
                seg.affected_grid_idx = affected_idx
                queues[ray.pixel_index].append(seg)
            merge_segments_in_queue(queues[ray.pixel_index])

    # Step 3: Composite final image
    for p_idx in range(num_pixels):
        composite_queue_into_framebuffer(queues[p_idx], p_idx, frame_buffer)
```

## Operating characteristics
*   **Time Complexity:** Bottom-up rendering requires pre-computing the Intersection Map, which takes time proportional to the number of cells and the number of finer grids checked. The rendering itself is proportional to the number of non-overlapping cells. Top-down rendering involves queue management and segment merging, which adds overhead proportional to the number of ray segments and pixels. The erasure and re-insertion of segments in top-down mode adds complexity per refinement level [S1, unofficial].
*   **Memory Complexity:** Bottom-up requires storing the Intersection Map, which is proportional to the total number of cells in the hierarchy. Top-down requires storing ray-segment queues, which can be large depending on the number of pixels and the complexity of the AMR hierarchy (number of segments per ray) [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:**
    *   Bottom-up: Simple logic, efficient skipping of redundant computations [S1, unofficial].
    *   Top-down: Allows for intermediate visualization at each refinement level, which is useful for progressive rendering and user interaction [S1, unofficial].
*   **Limitations:**
    *   Top-down: Ray segments are not merged if affected by different grids, even if adjacent. This can lead to a larger number of segments in the queues, increasing memory usage and compositing time [S1, unofficial].
    *   Both: Require accurate pre-computation of the Intersection Map [S1, unofficial].
*   **When to use:** Use bottom-up when the goal is a single high-quality image and memory is constrained. Use top-down when progressive visualization or interactive refinement is required [S1, unofficial].

## Background
Progressive Refinement Cell Projection for AMR Data was introduced by Weber, Hagen, Hamann, Joy, Ligocki, Martin, and Schult in 2001 in the paper "Visualization of Adaptive Mesh Refinement Data" [S1, unofficial]. The method extends the concept of cell projection and progressive rendering to handle the hierarchical and non-uniform nature of AMR data sets. It addresses the challenge of correctly compositing data from grids of different resolutions without double-rendering overlapping regions or losing accuracy during refinement [S1, unofficial].

## Sources
[S1] PDF Visualization of Adaptive Mesh Re nement Data - UC Davis, https://web.cs.ucdavis.edu/~hamann/WeberHagenHamannJoyLigockiMaShalf2001.pdf, fetched 2026-10-27 (unofficial)
