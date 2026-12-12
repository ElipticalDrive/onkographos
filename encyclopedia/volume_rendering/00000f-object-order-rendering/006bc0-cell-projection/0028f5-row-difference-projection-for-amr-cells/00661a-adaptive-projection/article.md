# Adaptive Projection

Also called: Cascading Refinement Projection, Line Integral Projection

## Overview
Adaptive Projection is an algorithm for generating line integrals (sums or weighted averages) along a sight-line in adaptive mesh refinement (AMR) data, returning a list of finest-resolution data points rather than a fixed-resolution array [S1]. This method solves the storage and flexibility problem inherent in projecting AMR data: instead of filling a fixed-resolution 2D image array with overlapping cells from all levels, it constructs a sparse list of points where each point represents the finest available resolution at that location [S1]. This allows images of any field of view to be constructed essentially instantaneously from the pre-computed projection, while requiring less than 1% of the storage of a full high-resolution image [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A hierarchy of AMR grids, each defined by refinement level, spatial position (x, y), and data fields (value $v$, weight $w$) [S1].
- **Output:** A list of points $(x_p, y_p, v)$, where each point contains the projected value $v$ at position $(x_p, y_p)$ derived from the finest resolution data available at that location [S1].

**Data Structures:**
- **Grids:** Collections of cells with associated refinement levels, x/y coordinates, and data fields [S1].
- **Masks:** Boolean arrays indicating whether a cell has finer-resolution data available (True) or not (False) [S1].
- **Accumulators:** Arrays $V_{ij}$ and $W_{ij}$ storing the numerator and denominator sums for weighted averages, or just $V_{ij}$ for unweighted sums [S1].

**Steps:**
1. Iterate over grids in order of refinement level, starting from the coarsest and proceeding to the finest [S1].
2. For weighted averages, evaluate sums $V_{ij}$ and $W_{ij}$. For unweighted integration, set $W_{ij}$ to 1.0 instead of evaluating the sum [S1].
3. Reduce a mask of cells where finer data exists with a logical 'and' operation along the axis of projection; any cell where this mask is 'False' has higher refinement level data available to it [S1].
4. Compare the current grid against all grids on the same refinement level that overlap; compare flattened x and y position arrays via integer indexing and combine any collisions [S1].
5. Repeat the comparison process with data from coarser grids identified as having subsequent data available; add each coarse cell to $r^2$ cells on the current level, where $r$ is the refinement factor [S1].
6. Remove all cells in the current level's data array where the reduced child mask is 'True' (as they are part of the final output); retain cells where the child mask is 'False' for processing on the next level [S1].
7. After the entire data hierarchy has been processed, divide the final flattened arrays $V_p$ and $W_p$ to construct the output data value $v$ [S1].

**Formulas:**
- $V_{ij} = \sum_n v_{ijn} w_{ijn} dl$
- $W_{ij} = \sum_n w_{ijn} dl$
- $v(x, y) = V(x, y) / W(x, y)$
where $v_{ijn}$ is the cell data field value, $w_{ijn}$ is the weight field value, $dl$ is the path length through a single cell, and $V_{ij}$ and $W_{ij}$ are the accumulated sums at every cell in the image plane [S1]. Because $dl$ is constant within a given grid, it can be moved outside the sum [S1]. For unweighted projections, the denominator reduces to $dl$, which is unity [S1].

**Parameters:**
- **Weighted vs Unweighted:** Determines if $W_{ij}$ is calculated from weights or set to 1.0 [S1].
- **Refinement Factor ($r$):** The ratio of linear dimensions between adjacent refinement levels, used to expand coarse cells to $r^2$ cells [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The algorithm compares flattened x and y position arrays via integer indexing, requiring coordinates to be discretized or mapped to integer grids to avoid floating-point comparison errors [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_projection(grids):
    # grids: list of grid objects with attributes: level, x, y, values, weights, path_length, refinement_factor
    # Sort grids by level (coarsest first)
    grids.sort(key=lambda g: g.level)
    
    final_V = {}  # Maps (x, y) -> accumulated V
    final_W = {}  # Maps (x, y) -> accumulated W
    
    # Process each level from coarsest to finest
    for level in sorted(set(g.level for g in grids)):
        current_grids = [g for g in grids if g.level == level]
        
        # Step 2: Evaluate sums for current level grids
        for grid in current_grids:
            dl = grid.path_length
            for i in range(len(grid.values)):
                x, y = grid.x[i], grid.y[i]
                v_val = grid.values[i]
                w_val = grid.weights[i]
                
                if grid.weighted:
                    V_sum = v_val * w_val * dl
                    W_sum = w_val * dl
                else:
                    V_sum = v_val * dl
                    W_sum = 1.0
                
                final_V[(x, y)] = final_V.get((x, y), 0.0) + V_sum
                final_W[(x, y)] = final_W.get((x, y), 0.0) + W_sum
        
        # Step 3: Reduce mask along projection axis
        # Mask is True where finer data exists, False otherwise
        covered_mask = {}
        for g in current_grids:
            for i in range(len(g.x)):
                covered_mask[(g.x[i], g.y[i])] = False
        for finer_level in sorted(set(g.level for g in grids) - {level}):
            finer_grids = [g for g in grids if g.level == finer_level]
            for g in finer_grids:
                for i in range(len(g.x)):
                    covered_mask[(g.x[i], g.y[i])] = True
        
        # Step 4 & 5: Compare same-level and coarser grids
        # Collisions and coarse-to-fine expansion are handled by dictionary accumulation
        # and processing order. Each coarse cell is added to r^2 children implicitly
        # when finer grids are processed in subsequent iterations.
        
        # Step 6: Filter output
        # Evidence: "any cell where this mask is 'False' has data of a higher refinement level available."
        # Mask=False -> Finer data exists -> Discard coarse contribution.
        # Mask=True -> No finer data -> Keep as final output.
        for pos in list(final_V.keys()):
            if not covered_mask.get(pos, False):
                del final_V[pos]
                del final_W[pos]
    
    # Step 7: Final division
    result = []
    for pos in final_V:
        if final_W[pos] != 0:
            v_val = final_V[pos] / final_W[pos]
            result.append((pos[0], pos[1], v_val))
    return result
```

## Subtopics

### [Spatial Decomposition for Adaptive Projection](19604-spatial-decomposition-for-adaptive-projection.md)
A spatially-aware parallelization strategy that decomposes the domain into subdomains realized as individual data containers for independent processing. It distributes the image plane equally among processors rather than decomposing the data domain, ensuring that each processor handles a distinct spatial region of the final output. Communication overhead is negligible because processors only communicate at the end of the projection to share non-overlapping final results. Choose this variant when scaling Adaptive Projection across multiple nodes without frequent synchronization.

## Operating characteristics
- **Time Complexity:** The initial projection process takes longer than simple fixed-resolution projection because it must iterate through all refinement levels and resolve overlaps [S1].
- **Memory Complexity:** Requires less than 1% of the storage of a full high-resolution image (e.g., for the Santa Fe Light Cone dataset, which would normally require a $230^2$ image) [S1].
- **Performance:** Image creation from the pre-computed projection is essentially instantaneous [S1].
- **Strengths:** Efficient storage, flexible field of view, and instant image construction [S1].
- **Limitations:** Slower initial projection time [S1].
- **When to Use:** When storage is a constraint or when multiple views of the same AMR data are needed [S1].
- **When Not to Use:** When a single, fixed-resolution view is sufficient and storage is not a concern [S1].

## Background
Adaptive Projection was introduced in the context of the `yt` toolkit for astrophysical simulation data analysis [S1]. It was designed to handle the multi-scale nature of AMR calculations, allowing for efficient projection of data from simulations such as the Santa Fe Light Cone dataset (Hallman et al. 2007) [S1]. The method is part of `yt`'s projection capabilities, which also include simple 2D image arrays and future quad-tree projection mechanisms [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
