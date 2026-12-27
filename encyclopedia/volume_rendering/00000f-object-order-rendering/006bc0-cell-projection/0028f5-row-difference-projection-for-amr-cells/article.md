# Row-difference projection for AMR cells


## Overview
Row-difference projection is an exact rendering method for Adaptive Mesh Refinement (AMR) cells that projects them along pixel rows using row-difference accumulation, replacing a separate per-pixel exact path [S1]. It solves the problem of efficiently handling cells truncated by depth ranges and unit cubes used for interpolation tables by treating them as large cells within the row-difference framework [S1]. This method is distinct from general projected tetrahedra by leveraging the specific geometry of rotated AMR cells to compute volume integrals via divergence theorem approximations on clipped polytopes, optimized for in-place memory usage [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of AMR cells (rotated or axis-aligned), a z-range defining the projection depth limits, and a 2D image grid [S1].
*   **Output:** A rendered image where pixel values represent the integrated opacity/volume contribution of the cells, computed exactly for truncated cells [S1].

**Data Structures:**
*   **Second-difference buffer:** A 2D array of `float64` values, one per pixel, storing the accumulated row differences. This buffer must remain in double precision to avoid numerical cancellation [S1].
*   **Result buffer:** A 2D array of `float32` values, one per pixel, storing the final accumulated sum [S1].

**Steps:**
1.  **Initialization:** Allocate a `float64` second-difference buffer and a `float32` result buffer for the image dimensions. Initialize both to zero [G].
2.  **Cell Classification:** For each AMR cell: if the cell is a unit cube used for interpolation tables, or is truncated by the z-range, it is processed using the exact row-difference path [S1]. If the cell is a rotated cell that covers its size and lies within the z-range, use a pre-computed table [S1]. Otherwise, project the cell exactly using the row-difference method [S1].
3.  **Row Projection with Z-Range:** Accept the z-range $[z_{min}, z_{max}]$ [S1]. Identify the cross-sections of the cell (or cube) at $z_{min}$ and $z_{max}$. These cross-sections define up to 12 additional lines along which the column's gradient changes [S1]. Limit the integration chords to the specified z-range [S1].
4.  **Volume Calculation via Divergence Theorem:** For a cube within a quadrant and the z-range, calculate the volume using the divergence theorem about a point on three of the four clipping planes [S1]. Only the clipped cube faces and one cross-section contribute to the sum [S1]. This replaces the general clipped-polytope calculation, which is removed [S1].
5.  **Quadrant Limit Clamping:** Clamp quadrant limits to the cube's extent before use [S1]. This avoids numerical cancellation when the method is called with effectively infinite limits [S1].
6.  **In-Place Accumulation:** Perform cumulative sums, clamping, and addition in-place on the buffers [S1]. This reduces peak memory usage from 28 bytes per pixel per thread (three image-sized temporaries) to 12 bytes per pixel (one `float32` result plus one `float64` buffer) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def row_difference_projection(cells, z_min, z_max, width, height):
    # Allocate buffers: float64 for second differences, float32 for final result
    diff_buffer = [[0.0] * width for _ in range(height)]
    result_buffer = [[0.0] * width for _ in range(height)]

    for cell in cells:
        # Classify cell based on z-range and type [S1]
        if cell.is_unit_cube_for_interpolation or cell.is_truncated_by_z_range(z_min, z_max):
            _accumulate_exact_row_diff(cell, z_min, z_max, diff_buffer)
        elif cell.is_rotated and cell.covers_size_and_within_z_range(z_min, z_max):
            _accumulate_table_lookup(cell, diff_buffer)
        else:
            _accumulate_exact_row_diff(cell, z_min, z_max, diff_buffer)

    # In-place cumulative sums over the second-difference buffer [S1]
    # Perform sums, clamping, and addition in place to reduce memory to 12 bytes/pixel
    for y in range(height):
        row_acc = 0.0
        for x in range(width):
            row_acc += diff_buffer[y][x]
            diff_buffer[y][x] = row_acc
    for x in range(width):
        col_acc = 0.0
        for y in range(height):
            col_acc += diff_buffer[y][x]
            result_buffer[y][x] = max(0.0, min(1.0, col_acc)) # Clamp and store in float32

    return result_buffer

def _accumulate_exact_row_diff(cell, z_min, z_max, diff_buffer):
    # Identify gradient change lines from cross-sections at z limits
    # Adds up to 12 further lines where column gradient changes [S1]
    # Note: Geometric intersection logic is implementation-specific [G]
    gradient_lines = [cell.intersect_plane(z) for z in (z_min, z_max)]

    # Limit chords to the z-range [S1]
    chords = [edge.clip(z_min, z_max) for edge in cell.edges]

    # Calculate volume contribution using divergence theorem
    # Point is on three of the four clipping planes [S1]
    # Only clipped faces and one cross-section contribute [S1]
    volume_contribution = cell.volume_via_divergence(z_min, z_max)

    # Clamp quadrant limits to cube extent to avoid cancellation [S1]
    quadrant_limits = [max(min(l, cell.extent.max), cell.extent.min) for l in cell.quadrant_limits]

    # Accumulate into diff_buffer in-place
    for y in range(len(diff_buffer)):
        for x in range(len(diff_buffer[y])):
            diff_buffer[y][x] += volume_contribution

def _accumulate_table_lookup(cell, diff_buffer):
    # Use pre-computed table for large rotated cells [S1]
    table_entry = cell.lookup_table_entry()
    for y in range(len(diff_buffer)):
        for x in range(len(diff_buffer[y])):
            diff_buffer[y][x] += table_entry
```

**Parameters:**
*   `z_min`, `z_max`: The depth range for the projection [S1].
*   `row_threshold`: This parameter was removed. Rotated cells now use a table if they cover their size and lie within the z-range; otherwise, they are projected exactly [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Cancellation:** Quadrant limits must be clamped to the cube's extent before use to avoid cancellation when called with effectively infinite limits [S1].
*   **Precision:** The `float64` buffer must stay in double precision to maintain accuracy during in-place accumulation [S1].
*   **Truncated Cells:** Cells truncated by the depth range of a projection must be handled by the exact row-difference path, not the table lookup [S1].

## Subtopics

### [Adaptive Projection](19525-adaptive-projection.md)
Adaptive Projection is an algorithm for generating line integrals (sums or weighted averages) along a sight-line in adaptive mesh refinement (AMR) data, returning a list of finest-resolution data points rather than a fixed-resolution array. This method solves the storage and flexibility problem inherent in projecting AMR data: instead of filling a fixed-resolution 2D image array with overlapping cells from all levels, it constructs a sparse list of points where each point represents the finest available resolution at that location. This allows images of any field of view to be constructed essentially instantaneously from the pre-computed projection, while requiring less than 1% of the storage of a full high-resolution image.

## Operating characteristics
*   **Performance:** Depth-limited projections are 2-20x faster than the previous method; other projections are unchanged within timing noise [S1].
*   **Memory:** Peak memory usage is reduced to 12 bytes per pixel by performing sums, clamping, and addition in place, keeping the float64 buffer in double precision [S1]. Previously, it peaked at 28 bytes per pixel per thread due to three image-sized temporaries [S1].
*   **Accuracy:** The method provides exact volume calculations for truncated cells and unit cubes, verified against brute-force evaluation of the exact volume at every pixel corner [S1].
*   **Scalability:** Tested on synthetic lattices and Ramses test data [S1].

## Background
This method was introduced in the pynbody library as part of a pull request that added opt-in exact AMR rendering and moved rendering logic to a new `pynbody.imaging` package [S1]. It was developed to replace a separate per-pixel exact path for rotated AMR cells, unit cubes, and depth-truncated cells, integrating them into the row-difference projection framework [S1].

## Sources
[S1] Opt-in exact AMR rendering, new pynbody.imaging package, and SPH perspective fixes, https://github.com/pynbody/pynbody/pull/1048, fetched 2026-10-26
