# Max Compositing

Also called: volume maximum

## Overview
Max Compositing combines two or more sparse volume grids into a single output grid by taking the maximum value at each overlapping spatial coordinate [S1, unofficial][S2]. It solves the problem of merging disjoint or overlapping sparse data structures while preserving the highest intensity value at any given position [S1, unofficial][S2]. It sets itself apart from [Multiply Compositing](8122-multiply-compositing.md) and [Sum Compositing](8123-sum-compositing.md) by selecting the dominant scalar value rather than accumulating density or probability mass [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two or more sparse grids, each containing a set of active voxels where each voxel has a spatial coordinate $(x, y, z)$ and a scalar value $v$ [S1, unofficial][S2].
*   **Outputs:** A new sparse grid containing the union of active voxels from all inputs, with values determined by the maximum operation [S1, unofficial].

**Data Structures:**
The implementation uses a hash map or hash table to store active voxels [S1, unofficial].
*   **Key:** The spatial coordinate, typically represented as a tuple $(x, y, z)$ or a flattened integer index derived from the grid origin and spacing [G].
*   **Value:** The scalar float or integer value associated with that voxel [S1, unofficial].
*   **Layout:** The output grid maintains the same spatial resolution (spacing) and origin as the input grids, or as specified by the `spacing` parameter [S2].

**Parameters:**
*   `scaleFactors` ($f_1, f_2, \dots$): Scaling multipliers applied to input maps before comparison [S2].
*   `onGrid`: Reference to an existing grid map to define the output grid's geometry (origin, spacing, dimensions) [S2].
*   `spacing` ($S$ or $S_x, S_y, S_z$): Physical grid spacing. A single value applies to all axes; three values apply to X, Y, Z respectively [S2].
*   `boundingGrid` (`true`/`false`): If `true`, expands the output grid bounds to contain all input data; if `false`, uses the bounds of the `onGrid` reference [S2].
*   `gridStep` ($N$ or $N_x, N_y, N_z$): Subsampling step for the output grid [S2].
*   `gridSubregion` ($i_1, j_1, k_1, i_2, j_2, k_2$): Defines a 3D subregion to compute; `all` computes the entire grid [S2].
*   `valueType`: Data type of the output map (e.g., float32, int32) [S2].
*   `hideMaps`: If `true`, hides input maps after computation [S2].

**Algorithm Steps:**
1.  **Initialize Output Map:** Create an empty hash map `data` to store the result [S1, unofficial]. Determine the grid geometry (origin, spacing, bounds) based on `onGrid`, `spacing`, and `boundingGrid` parameters [S2].
2.  **Process First Grid:** Iterate through all active voxels in the first input grid [S1, unofficial]. For each voxel at coordinate $c$ with value $v$, insert $(c, v)$ into `data` [S1, unofficial].
3.  **Process Subsequent Grids:** For each subsequent input grid:
    a. Iterate through all active voxels [S1, unofficial].
    b. For each voxel at coordinate $c$ with value $v$:
        i. Check if $c$ exists in `data` [S1, unofficial].
        ii. If $c$ exists, retrieve the existing value $v_{\text{existing}}$. Update `data[c] = max(v_{\text{existing}}, v)` [S1, unofficial].
        iii. If $c$ does not exist, insert $(c, v)$ into `data` [S1, unofficial].
4.  **Apply Scaling (Optional):** If `scaleFactors` are provided, multiply the values of the respective input grids by their factors before the max comparison step [S2].
5.  **Apply Subsampling (Optional):** If `gridStep` is specified, resample the resulting `data` grid by selecting every $N$-th voxel along each axis [S2].
6.  **Apply Subregion (Optional):** If `gridSubregion` is specified, filter the `data` to include only voxels within the specified bounds [S2].
7.  **Finalize:** Assign the resulting `data` structure to the output grid with the specified `valueType` [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def max_compositing(grids, params):
    """
    grids: List of sparse grids. Each grid is an iterable of (coord, value) tuples.
    params: Dictionary containing scaling factors, grid geometry, etc.
    """
    output_map = {}
    scale_factors = params.get('scaleFactors', [1.0] * len(grids))
    
    for i, grid in enumerate(grids):
        scale = scale_factors[i] if i < len(scale_factors) else 1.0
        for coord, value in grid:
            scaled_value = value * scale
            if coord in output_map:
                if scaled_value > output_map[coord]:
                    output_map[coord] = scaled_value
            else:
                output_map[coord] = scaled_value
                
    # Apply subsampling if specified
    if 'gridStep' in params:
        # Implementation of gridStep resampling is not given in the sources.
        pass
        
    # Apply subregion filter if specified
    if 'gridSubregion' in params:
        # Implementation of gridSubregion filtering is not given in the sources.
        pass
        
    return output_map
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point comparison for `max` is generally safe, but if values are very close, precision issues may arise [G]. Use standard `fmax` or equivalent to handle NaNs if present [G].
*   **Boundaries:** If `boundingGrid` is `false` and an input voxel lies outside the `onGrid` bounds, it is typically discarded [G]. Check bounds before insertion if `boundingGrid` is `false` [G].
*   **Degenerate Input:** Empty grids should be handled gracefully, resulting in an empty output grid [G].

## Subtopics

### Min Compositing
Min Compositing is a separate command (`volume minimum`) that computes the minimum value at each spatial position across two or more input maps instead of the maximum [S2]. It shares the same parameters (`scaleFactors`, `onGrid`, `spacing`, `boundingGrid`, `gridStep`, `gridSubregion`, `valueType`, `hideMaps`) and algorithmic structure, differing only in the aggregation function (`min` instead of `max`) [S2]. It is used when the lowest signal intensity is the desired output, such as in certain shadow or occlusion calculations [S2].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the total number of active voxels across all input grids [G]. Each voxel is visited once per grid it belongs to, and hash map lookups/insertions are $O(1)$ on average [G].
*   **Memory Complexity:** $O(U)$, where $U$ is the number of unique active voxel coordinates in the union of all input grids [G].
*   **Performance:** Performance is highly dependent on the hash map implementation and the sparsity of the data [G].
*   **Strengths:** Simple, fast, and preserves the highest intensity feature [G]. Ideal for merging disjoint segmentation masks or creating maximal intensity projections in sparse volumes [G].
*   **Limitations:** Does not preserve volumetric density or probability information [G]. Not suitable for blending continuous scalar fields where additive properties are required [G].
*   **When to Use:** When merging sparse volumes where the presence of any signal is more important than its cumulative strength, or when creating binary masks from multiple sources [G].
*   **When Not to Use:** When blending continuous data, calculating average intensity, or preserving volumetric density [G].

## Background
Max Compositing is a standard operation in volume visualization and image processing, often referred to as Maximum Intensity Projection (MIP) when applied along a ray, but here applied voxel-wise for sparse grid merging [G]. The specific implementation details and command-line interface (`volume maximum`) are documented in the UCSF ChimeraX software suite [S2]. The underlying sparse grid merging techniques are implemented in libraries such as Lyr.jl, which returns a new grid whose active voxels are the union of two grids, taking the maximum value at overlapping coordinates [S1, unofficial].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
