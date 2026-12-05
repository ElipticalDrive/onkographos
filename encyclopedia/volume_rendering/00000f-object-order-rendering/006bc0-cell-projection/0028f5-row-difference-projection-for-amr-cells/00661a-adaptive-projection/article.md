# Adaptive Projection

Also called: Cascading Refinement Projection, Line Integral Projection

## Overview
Adaptive Projection is an algorithm for generating line integrals (sums or weighted averages) along a sight-line in adaptive mesh refinement (AMR) data, returning a list of finest-resolution data points rather than a fixed-resolution array [S1]. It solves the problem of high storage requirements and redundant computation in AMR volume rendering by ensuring that every returned point contains data from the finest available resolution, excluding any coarser data that is superseded by finer cells [S1]. Unlike simple 2D image arrays of fixed resolution filled by all overlapping cells, this method returns a sparse list of finest-resolution points, requiring less than 1% of the storage for high-resolution projections (e.g., Santa Fe Light Cone dataset) [S1].

## How it works
**Inputs:**
- A hierarchy of AMR grids, each defined by refinement level, spatial extent, and data fields (value $v$ and weight $w$) [S1].
- Projection direction (axis of projection) [S1].
- Refinement factor $r$ (typically integer, e.g., 2) [S1].
- Mode: Weighted average or unweighted integration [S1].

**Outputs:**
- A list of points $(x_p, y_p, v)$, where $(x_p, y_p)$ are the projected coordinates and $v$ is the computed value [S1]. Each point corresponds to the finest resolution available at that location [S1].

**Data Structures:**
- **Grids:** Each grid has a refinement level $L$, and arrays for x/y positions, data values $v_{ijn}$, and weights $w_{ijn}$ [S1].
- **Child Mask:** A boolean mask for the current grid, indicating which cells have finer data available [S1].
- **Accumulators:** $V_{ij}$ and $W_{ij}$ for the current grid being processed [S1].

**Steps:**
1. **Iterate Grids:** Process grids in order of refinement level, starting from the coarsest ($L=0$) to the finest [S1].
2. **Initialize Accumulators:** For the current grid, initialize $V_{ij}$ and $W_{ij}$ for all cells [S1]. If weighted average: Evaluate sums $V_{ij} = \sum_n v_{ijn} w_{ijn} dl$ and $W_{ij} = \sum_n w_{ijn} dl$ [S1]. If unweighted: Set $W_{ij} = 1.0$ and $V_{ij} = \sum_n v_{ijn} dl$ [S1]. Note: $dl$ is the path length through a single cell. Since this is constant within a grid, it can be moved outside the sum [S1].
3. **Identify Finer Data:** Create a mask of cells where finer data exists [S1]. Reduce this mask with a logical 'and' operation along the axis of projection [S1]. Any cell where this mask is 'False' has higher refinement level data available [S1].
4. **Same-Level Comparison:** Compare the current grid against all other grids on the same refinement level that overlap [S1]. Compare flattened x and y position arrays via integer indexing and combine any collisions (e.g., by summing values/weights) [S1].
5. **Coarser-Level Comparison:** Repeat the comparison process with data from coarser grids identified as having subsequent data available [S1]. Add each coarse cell to the $r^2$ cells on the current level, where $r$ is the refinement factor [S1].
6. **Filter Output:** Remove all cells in the current level's data array where the reduced child mask is 'True' (as they are part of the final output and will be handled by finer grids) [S1]. Retain cells where the child mask is 'False' for processing on the next level [S1]. This creates a cascading refinement process where only two levels of refinement are compared at a given time [S1].
7. **Final Division:** After processing the entire hierarchy, divide the accumulated values to construct the output: $v(x, y) = V(x, y)/W(x, y)$ [S1]. For unweighted projection, the denominator reduces to $dl$ (unity) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_projection(grids, projection_axis, refinement_factor, weighted=True):
    """
    grids: List of grid objects, sorted by refinement level ascending.
    Each grid has: level, x_positions, y_positions, data, weights, path_length, has_finer_child
    projection_axis: 'x', 'y', or 'z'. (Evidence assumes projection along z, grouping by x/y)
    refinement_factor: Integer r.
    weighted: Boolean, if False, performs unweighted integration.
    """
    final_accumulators = {}  # Maps (x, y) -> [V, W]

    for grid in grids:
        level = grid.level
        num_cells = grid.num_cells
        x_pos = grid.x_positions
        y_pos = grid.y_positions
        data = grid.data
        weights = grid.weights
        dl = grid.path_length
        has_finer = grid.has_finer_child

        # Step 2: Initialize accumulators
        local_V = [0.0] * num_cells
        local_W = [0.0] * num_cells
        for n in range(num_cells):
            if weighted:
                local_V[n] = data[n] * weights[n] * dl
                local_W[n] = weights[n] * dl
            else:
                local_V[n] = data[n] * dl
                local_W[n] = 1.0

        # Step 3: Reduce finer-data mask along projection axis
        # Group cells by coordinates perpendicular to projection axis (x, y per evidence)
        coord_map = {}
        for i in range(num_cells):
            key = (x_pos[i], y_pos[i])
            coord_map.setdefault(key, []).append(i)
        
        reduced_mask = [False] * num_cells
        for key, indices in coord_map.items():
            # Logical AND along projection axis
            mask_val = all(has_finer[i] for i in indices)
            for i in indices:
                reduced_mask[i] = mask_val

        # Step 4: Same-level comparison
        same_level_grids = [g for g in grids if g.level == level and g is not grid]
        for other in same_level_grids:
            other_map = {}
            for j in range(other.num_cells):
                key = (other.x_positions[j], other.y_positions[j])
                other_map.setdefault(key, []).append(j)
            for i in range(num_cells):
                key = (x_pos[i], y_pos[i])
                if key in other_map:
                    for j in other_map[key]:
                        local_V[i] += other.data[j] * other.weights[j] * other.path_length
                        local_W[i] += other.weights[j] * other.path_length

        # Step 5: Coarser-level comparison
        if level > 0:
            coarser_grids = [g for g in grids if g.level == level - 1]
            for coarser in coarser_grids:
                coarse_map = {}
                for c_idx in range(coarser.num_cells):
                    key = (coarser.x_positions[c_idx], coarser.y_positions[c_idx])
                    coarse_map.setdefault(key, []).append(c_idx)
                for c_idx in range(coarser.num_cells):
                    coarse_val = coarser.data[c_idx]
                    coarse_w = coarser.weights[c_idx]
                    coarse_dl = coarser.path_length
                    coarse_x = coarser.x_positions[c_idx]
                    coarse_y = coarser.y_positions[c_idx]
                    step = 1.0 / refinement_factor
                    for dx in range(refinement_factor):
                        for dy in range(refinement_factor):
                            target_x = coarse_x + dx * step
                            target_y = coarse_y + dy * step
                            # Find matching children in current grid
                            for f_idx in range(num_cells):
                                if abs(x_pos[f_idx] - target_x) < 1e-9 and abs(y_pos[f_idx] - target_y) < 1e-9:
                                    local_V[f_idx] += coarse_val * coarse_w * coarse_dl
                                    local_W[f_idx] += coarse_w * coarse_dl

        # Step 6: Filter output
        for i in range(num_cells):
            if not reduced_mask[i]:
                x, y = x_pos[i], y_pos[i]
                key = (x, y)
                if key not in final_accumulators:
                    final_accumulators[key] = [0.0, 0.0]
                final_accumulators[key][0] += local_V[i]
                final_accumulators[key][1] += local_W[i]

    # Step 7: Final division
    results = []
    for (x, y), (V, W) in final_accumulators.items():
        if W != 0:
            v = V / W
        else:
            v = 0.0
        results.append((x, y, v))
    return results
```

**Parameters:**
- Refinement factor $r$: Typically 2 [S1].
- Weight field: Optional. If not provided, use unweighted integration [S1].

**Edge Cases:**
- **Precision:** Floating-point accumulation order may affect precision. Not given in the sources.
- **Boundaries:** Cells on the edge of the domain may have fewer neighbors. Not given in the sources.
- **Degenerate Input:** Empty grids or grids with no data. Not given in the sources.

## Subtopics

### [Spatial Decomposition for Adaptive Projection](19604-spatial-decomposition-for-adaptive-projection.md)
A parallelization strategy for adaptive projection that decomposes the image plane rather than the data domain, ensuring non-overlapping results and minimizing communication overhead.

## Operating characteristics
- **Time Complexity:** The method iterates over all grids and performs comparisons between overlapping grids [S1]. The source notes that the initial projection process takes longer than simple fixed-resolution methods because it must identify and process the finest points [S1].
- **Memory Complexity:** The output is a list of finest-resolution points, requiring less than 1% of the storage of a full-resolution 2D image array (e.g., $230^2$ pixels) [S1].
- **Performance:** For the Santa Fe Light Cone dataset, this method significantly reduces storage requirements [S1].
- **Strengths:** Efficient storage, instant image construction for any field of view, handles AMR data naturally [S1].
- **Limitations:** Slower initial projection time, complex implementation for overlapping grids at the same level [S1].

## Background
Adaptive Projection was introduced in the context of the `yt` toolkit for astrophysical simulation data analysis [S1]. It is designed to handle the multi-scale nature of AMR calculations, allowing for efficient visualization of large datasets [S1]. The method was developed to address the limitations of fixed-resolution projections, which are inefficient for AMR data [S1]. Future versions of `yt` will migrate to a quad-tree projection mechanism, which will allow grids to be handled in any order and provide an overall speed increase [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
