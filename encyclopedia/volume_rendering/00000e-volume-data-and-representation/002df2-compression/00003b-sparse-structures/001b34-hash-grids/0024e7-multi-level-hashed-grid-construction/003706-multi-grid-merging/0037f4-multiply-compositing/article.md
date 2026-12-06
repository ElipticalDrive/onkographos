# Multiply Compositing

Also called: volume multiply

## Overview
Multiply Compositing returns a new grid whose active voxels are the union of two input grids, with overlapping values multiplied pointwise [S1, unofficial]. It is primarily used to apply binary masks (values 0 or 1) to a map or to combine density fields multiplicatively [S2]. Unlike [Max Compositing](8121-max-compositing.md) which selects the highest value, or [Sum Compositing](8123-sum-compositing.md) which adds them, this method preserves the product relationship, making it suitable for attenuation or masking operations.

## How it works
**Inputs:** Two or more input grids (e.g., `grid_a`, `grid_b`).
**Outputs:** A new grid containing the pointwise product of the inputs.

**Data Structures:**
The implementation relies on the sparse grid structure defined in [Multi-Grid Merging](7905-multi-grid-merging.md). The output is a new grid instance. The internal storage uses a hash map or tree structure where active voxels are stored explicitly.

**Steps:**
1.  Initialize an empty output grid `data` with the appropriate metadata (spacing, origin, bounds) derived from the `onGrid` parameter or the first input grid.
2.  Copy all active voxels from the first input grid (`grid_a`) into `data`. For each active voxel at coordinate `c` with value `v`, set `data[c] = v`.
3.  Iterate through all active voxels in the second input grid (`grid_b`). For each active voxel at coordinate `c` with value `v`:
    *   If `c` exists in `data`, update the value: `data[c] = data[c] * v`.
    *   If `c` does not exist in `data`, insert it: `data[c] = v`.
4.  If more than two grids are provided, repeat step 3 for each subsequent grid.
5.  Construct the final grid object using the accumulated `data` and the background value of the first grid (or a specified background) [S1, unofficial].

**Parameters:**
*   `scaleFactors` ($f_1, f_2, \dots$): Scaling multipliers for input maps [S2].
*   `onGrid` (`gridmap`): Specifies the grid structure (model number) for the output map [S2].
*   `spacing` ($S$ or $S_x, S_y, S_z$): Grid spacing in physical units. A single value applies to all axes; three comma-separated values apply to X, Y, Z respectively [S2].
*   `boundingGrid` (`true` | `false`): Controls whether the output grid bounds are expanded to contain all input data [S2].
*   `gridStep` ($N$ or $N_x, N_y, N_z$): Subsampling step for the output grid [S2].
*   `gridSubregion` ($i_1, j_1, k_1, i_2, j_2, k_2$ or `all`): Defines a 3D subregion of the output grid to compute [S2].
*   `valueType` (`value-type`): Data type of the output map [S2].
*   `hideMaps` (`true` | `false`): Hides the input maps after computation [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multiply_compositing(grids, on_grid_spec=None, spacing=None, bounding_grid=True):
    """
    Performs multiply compositing on a list of sparse volume grids.
    
    Args:
        grids: List of Grid objects, each having active_voxels (dict or iterator).
        on_grid_spec: Optional specification for output grid geometry.
        spacing: Optional spacing override.
        bounding_grid: Boolean to expand bounds.
        
    Returns:
        A new Grid object.
    """
    if not grids:
        raise ValueError("At least one grid is required")

    # Determine output grid metadata
    # If on_grid_spec is provided, use its geometry. Otherwise, infer from first grid.
    # [G] In a real implementation, this involves copying origin, spacing, and dimensions.
    output_grid = create_empty_grid(
        origin=grids[0].origin,
        spacing=spacing or grids[0].spacing,
        dimensions=grids[0].dimensions
    )
    
    # Step 1: Copy first grid
    data = {}
    for coord, value in grids[0].active_voxels.items():
        data[coord] = value
        
    # Step 2: Multiply subsequent grids
    for i in range(1, len(grids)):
        current_grid = grids[i]
        for coord, value in current_grid.active_voxels.items():
            if coord in data:
                data[coord] = data[coord] * value
            else:
                data[coord] = value

    # Step 3: Handle bounding grid expansion if requested
    # [G] This step requires calculating the union of all active voxel coordinates
    # and adjusting the grid's bounding box if bounding_grid is true.
    if bounding_grid:
        all_coords = set()
        for g in grids:
            all_coords.update(g.active_voxels.keys())
        # Expand output_grid bounds to cover all_coords
        output_grid.expand_bounds(all_coords)

    # Step 4: Build final grid
    # The background value is typically taken from the first grid or set to 0.
    # [G] The specific background value logic depends on the parent structure's definition.
    final_grid = build_grid(data, background=grids[0].background)
    
    return final_grid
```

## Subtopics

### Replace Compositing
Returns a new grid starting with `a`'s active voxels, then overwriting with `b`'s active voxels. B stamps on top of A [S1, unofficial]. It is chosen when the second grid should completely override the first where they overlap, rather than multiplying values.
**Steps:**
1. Copy all active voxels from grid `a` to `data` [S1, unofficial].
2. Iterate active voxels from grid `b`. Set `data[c] = v` (overwriting if present) [S1, unofficial].
3. Build grid using `build_grid(data, a.tree.background; ...)` [S1, unofficial].

## Operating characteristics
**Time Complexity:** Linear with respect to the total number of active voxels in all input grids, $O(N_a + N_b)$, where $N_a$ and $N_b$ are the counts of active voxels in grid A and B respectively. Hash map lookups are $O(1)$ on average.
**Memory Complexity:** Linear with respect to the number of active voxels in the union of the grids.
**Strengths:** Efficient for applying masks (0/1 values) because multiplying by 0 removes the voxel, and multiplying by 1 preserves it. Suitable for combining independent density fields where multiplicative interaction is physically meaningful.
**Limitations:** Not suitable for alpha compositing in the traditional sense (which requires pre-multiplied alpha blending). Values can become very small (underflow) or very large (overflow) if not clamped, especially with many layers.
**When to use:** Masking, attenuation, or combining multiplicative factors.
**When not to use:** When additive blending or maximum intensity projection is required.

## Background
Multiply compositing is a standard operation in volume data processing, particularly in scientific visualization and medical imaging software such as UCSF ChimeraX [S2]. It is often used in conjunction with segmentation masks or surface-based volume creation (e.g., `volume onesmask`) to restrict data to specific regions [S2]. The operation is part of a broader family of grid combination methods including add, maximum, and replace compositing.

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
