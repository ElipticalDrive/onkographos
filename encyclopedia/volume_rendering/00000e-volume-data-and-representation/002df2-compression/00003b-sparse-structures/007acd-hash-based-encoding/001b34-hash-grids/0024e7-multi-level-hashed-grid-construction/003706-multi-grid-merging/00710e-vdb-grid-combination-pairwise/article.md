# VDB Grid Combination (Pairwise)

Also called: VDB Combine, Pairwise Combine

## Overview
VDB Grid Combination (Pairwise) merges multiple OpenVDB grids into a single output grid by iteratively applying binary operations to pairs of grids [S1, unofficial]. It solves the problem of combining sparse volumetric data from multiple sources into a unified representation [S1, unofficial]. It builds on [Multi-Grid Merging](7905-multi-grid-merging.md) and sets itself apart by explicitly handling transform alignment, background value consistency, and topology-only operations within a single iterative loop [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `aVdbVec`: Vector of input VDB objects (grids) [S1, unofficial].
- `bVdbVec`: Vector of input VDB objects [S1, unofficial].
- `op`: Binary operation to perform (e.g., `OP_BLEND1`, `OP_BLEND2`, `OP_TOPO_UNION`, `OP_TOPO_INTERSECTION`, `OP_TOPO_DIFFERENCE`) [S1, unofficial].
- `resample`: Resampling mode enum (`RESAMPLE_OFF`, `RESAMPLE_LO_RES`, `RESAMPLE_HI_RES`) [S1, unofficial].
- `samplingOrder`: Interpolation order for resampling [S1, unofficial].
- `prune`: Boolean flag to remove empty tiles/branches [S1, unofficial].
- `flood`: Boolean flag to propagate background values [S1, unofficial].
- `deactivate`: Boolean flag to deactivate inactive voxels based on tolerance [S1, unofficial].
- `amult`, `bmult`: Scalar multipliers for grids A and B, respectively [S1, unofficial].
- `deactivate_tolerance`: Float tolerance for deactivation [S1, unofficial].
- `prune_tolerance`: Float tolerance for pruning [S1, unofficial].

**Outputs:**
- A single output VDB grid containing the result of the pairwise combination [S1, unofficial].

### Data Structures
- `GridBase::Ptr`: Pointer to an OpenVDB grid, containing a tree, transform, and metadata [S1, unofficial].
- `CoordBBox`: Bounding box in index space [S1, unofficial].
- `Vec3d`: 3D vector for voxel size and coordinates [S1, unofficial].
- `MetaMap`: Metadata map for grid attributes [S1, unofficial].

### Steps
1. Parse group patterns: split input group strings by whitespace, preserving whitespace inside quotes or braces; if no patterns found, default to empty string (matches everything) [S1, unofficial].
2. Initialize iterators: create `VdbPrimIterator` for A grids and `VdbPrimCIterator` for B grids; handle optional B input and group matching [S1, unofficial].
3. Populate grid vectors based on collation mode: switch on collation to push A and B grids into `aVdbVec` and `bVdbVec` according to pairing or flattening rules (`COLL_PAIRS`, `COLL_A_WITH_1ST_B`, `COLL_FLATTEN_B_TO_A`, `COLL_FLATTEN_A`, `COLL_FLATTEN_A_GROUPS`); handle exhausted iterators gracefully (return `nullptr`, no-op increment) [S1, unofficial].
4. Iterate over paired grids: loop from `i=0` to `min(aVdbVec.size(), bVdbVec.size())`; check progress interruption; retrieve `aVdb` and `bVdb` at index `i` [S1, unofficial].
5. Retrieve grid pointers: `aGrid` from `aVdb->getGridPtr()` and `bGrid` from `bVdb->getConstGridPtr()` [S1, unofficial].
6. Call `combineGrids(op, aGrid, bGrid, aGridName, bGridName, resample)` to produce `outGrid` [S1, unofficial].
7. Name the output grid: if `needA` is true, use `getGridName(aVdb)`, otherwise use `getGridName(bVdb)` [S1, unofficial].
8. Build the output primitive: `GU_PrimVDB::buildFromGrid(*gdp, outGrid, copyAttrsFrom=needA?aVdb:bVdb, outGridName)` [S1, unofficial].
9. Mark the input A grid (`aVdb`) for removal by inserting it into `vdbsToRemove` set [S1, unofficial].
10. For flattening modes: initialize `aGrid` from the first element of `aVdbVec` (`aVdbVec[0]`); iterate over all grids in `bVdbVec`; call `combineGrids`; update `aGrid` to be the result `outGrid` for the next iteration [S1, unofficial].
11. Calculate the voxel volume for each input grid: `aVoxVol = aVoxSize[0] * aVoxSize[1] * aVoxSize[2]` and `bVoxVol = bVoxSize[0] * bVoxSize[1] * bVoxSize[2]` [S1, unofficial].
12. Determine which grid to resample based on the resample mode: if `resample == RESAMPLE_LO_RES` and `aVoxVol > bVoxVol`, or `resample == RESAMPLE_HI_RES` and `aVoxVol < bVoxVol`, set `resampleWhich = RESAMPLE_A`; otherwise set `resampleWhich = RESAMPLE_B` [S1, unofficial].
13. If the constant transforms of the two grids differ and `resample` is not `RESAMPLE_OFF`, resample the selected grid into the other grid's index space using `resampleToMatch(*src, *dst, samplingOrder)` [S1, unofficial].
14. Evaluate scalar multipliers for each grid: `aMult = evalFloat("amult")` and `bMult = evalFloat("bmult")` [S1, unofficial].
15. For binary operations, create a temporary grid to avoid cannibalizing the B grid during computation [S1, unofficial].
16. Apply multipliers to each grid using `MulAdd<GridT>(mult).process(*grid, resultGrid)`, then combine the result and temporary grids using the appropriate OpenVDB tool based on the operation type (`op`) [S1, unofficial].
17. For blending operations (`OP_BLEND1` and `OP_BLEND2`), compute the new background value using the `Blend1`/`Blend2` functor, update the result grid's background via `changeBackground`, and call `combine2` with `prune=false` [S1, unofficial].
18. For topology-only operations (`OP_TOPO_UNION`, `OP_TOPO_INTERSECTION`, `OP_TOPO_DIFFERENCE`), scale only grid A, and call the corresponding topology method on the result grid without scaling grid B [S1, unofficial].

### Formulas
- Blend1 operation computes: $(1 - A) \times B$ [S1, unofficial].
- Blend2 operation computes: $A + (1 - A) \times B$ [S1, unofficial].

### Parameters
- `resampleinterp`: Enum parameter controlling interpolation order when resampling one VDB to match another's transform. Options: "point" (Nearest), "linear" (Linear), "quadratic" (Quadratic). Default: `PRMoneDefaults` [S1, unofficial].
- `deactivate`: Boolean toggle to deactivate output voxels whose values equal the output VDB's background value. `bgtolerance` float slider (range [0, 1]) specifies the tolerance for deactivation. Voxels are considered equal to the background if their absolute difference is less than this value [S1, unofficial].
- `prune`: Boolean toggle to reduce memory footprint by collapsing regions of constant value in the output VDB. Only removes inactive voxels whose value equals the background. `tolerance` float slider (range [0, 1]) specifies the tolerance for pruning [S1, unofficial].
- `flood`: Boolean toggle to reclassify inactive voxels of level set VDBs as either inside or outside based on their signed distance sign, or propagate background values to fill empty regions [S1, unofficial].

### Edge Cases and Pitfalls
- Empty grid vectors: if `needA` is true and `aVdbVec` is empty, or `needB` is true and `bVdbVec` is empty, skip the iteration for that group to avoid null dereference [S1, unofficial].
- If both grids are level sets (`GRID_LEVEL_SET`) and their background values differ, the output grid will not be a valid level set. The algorithm handles this by resampling/rebuilding one grid to match the other's background value, or logging a warning if `resample == RESAMPLE_OFF` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def combine_vdb_grids(a_vdb_vec, b_vdb_vec, op, resample_mode, sampling_order, amult, bmult, prune, flood, deactivate, deactivate_tolerance, prune_tolerance):
    if not a_vdb_vec:
        return None
    a_grid = a_vdb_vec[0].get_grid_ptr()
    a_grid_name = a_vdb_vec[0].get_name()
    need_a = True
    for b_vdb in b_vdb_vec:
        b_grid = b_vdb.get_const_grid_ptr()
        b_grid_name = b_vdb.get_name()
        out_grid = combine_grids(op, a_grid, b_grid, a_grid_name, b_grid_name, resample_mode, sampling_order, amult, bmult, prune, flood, deactivate, deactivate_tolerance, prune_tolerance)
        a_grid = out_grid
        a_grid_name = out_grid.get_name()
        need_a = False
    output_prim = build_output_primitive(a_grid, a_vdb_vec[0] if need_a else b_vdb_vec[-1], a_grid_name)
    return output_prim

def combine_grids(op, a_grid, b_grid, a_grid_name, b_grid_name, resample_mode, sampling_order, amult, bmult, prune, flood, deactivate, deactivate_tolerance, prune_tolerance):
    a_vox_size = a_grid.transform().voxel_size()
    b_vox_size = b_grid.transform().voxel_size()
    a_vox_vol = a_vox_size[0] * a_vox_size[1] * a_vox_size[2]
    b_vox_vol = b_vox_size[0] * b_vox_size[1] * b_vox_size[2]
    resample_which = "RESAMPLE_B"
    if resample_mode == "RESAMPLE_LO_RES" and a_vox_vol > b_vox_vol:
        resample_which = "RESAMPLE_A"
    elif resample_mode == "RESAMPLE_HI_RES" and a_vox_vol < b_vox_vol:
        resample_which = "RESAMPLE_A"
    if a_grid.transform() != b_grid.transform() and resample_mode != "RESAMPLE_OFF":
        if resample_which == "RESAMPLE_A":
            src = a_grid.copy_grid_replacing_transform(b_grid.transform())
            resample_to_match(src, b_grid, sampling_order)
            a_grid = b_grid
        else:
            src = b_grid.copy_grid_replacing_transform(a_grid.transform())
            resample_to_match(src, a_grid, sampling_order)
            b_grid = a_grid
    temp_a = a_grid.deep_copy()
    temp_a *= amult
    temp_b = b_grid.deep_copy()
    temp_b *= bmult
    if op in ["OP_BLEND1", "OP_BLEND2"]:
        if op == "OP_BLEND1":
            new_bg = (1 - a_grid.background()) * b_grid.background()
        else:
            new_bg = a_grid.background() + (1 - a_grid.background()) * b_grid.background()
        result = temp_a.deep_copy()
        result.change_background(new_bg)
        result.combine_with(temp_b, prune=False)
    elif op in ["OP_TOPO_UNION", "OP_TOPO_INTERSECTION", "OP_TOPO_DIFFERENCE"]:
        result = temp_a.deep_copy()
        if op == "OP_TOPO_UNION":
            result.topology_union(temp_b)
        elif op == "OP_TOPO_INTERSECTION":
            result.topology_intersection(temp_b)
        elif op == "OP_TOPO_DIFFERENCE":
            result.topology_difference(temp_b)
    else:
        result = temp_a.combine_with(temp_b, op)
    if prune:
        result.prune(tolerance=prune_tolerance)
    if flood:
        result.flood()
    if deactivate:
        result.deactivate(tolerance=deactivate_tolerance)
    return result
```

## Subtopics

### Probabilistic Data Fusion
Fuses distance and surface properties from the probabilistic L-GPDF into the global VDB using mean and variance instead of constant or drop-off weights [S2]. Access previous distance mean $D^{i-1}(x^*)$ and variance $V^{i-1}(x^*)$ at $x^*$ from the global VDB [S2]. Estimate new $D^i(x^*)$ and $V^i(x^*)$ given queried $\hat{d}_t(x^*)$ and $\hat{v}_t(x^*)$ of L-GPDF using standard weighting average: $D^i(x^*) = \alpha \cdot \hat{d}_t(x^*) + \beta \cdot D^{i-1}(x^*)$, $V^i(x^*) = \gamma$ [S2]. Calculate probabilistic weights: $\alpha = \hat{v}_t(x^*) / (V^{i-1}(x^*) + \hat{v}_t(x^*))$, $\beta = V^{i-1}(x^*) / (V^{i-1}(x^*) + \hat{v}_t(x^*))$, $\gamma = (V^{i-1}(x^*)^{-1} + \hat{v}_t(x^*)^{-1})^{-1}$ [S2]. Alternatively, update weights using: $\alpha = (1 - \hat{v}_t(x^*)) / (V^{i-1}(x^*) + 1 - \hat{v}_t(x^*))$, $\beta = V^{i-1}(x^*) / (V^{i-1}(x^*) + 1 - \hat{v}_t(x^*))$, $\gamma = V^{i-1}(x^*) + 1 - \hat{v}_t(x^*)$ [S2]. Fuse surface properties using the same expressions with respective variance $\hat{w}_t(x^*)$ [S2].

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Explicitly handles transform alignment, background value consistency, and topology-only operations within a single iterative loop [S1, unofficial]. Supports multiple collation modes for flexible grid pairing [S1, unofficial].
- Limitations: Linear reduction pattern may be slow for large grid counts [S1, unofficial]. Resampling adds computational overhead [S1, unofficial]. Level set background mismatches require careful handling or warnings [S1, unofficial].
- When to use: Combining sparse volumetric data from multiple sources into a unified representation in SOP-based workflows [S1, unofficial].
- When not to use: Not specified in the sources.

## Background
Origin: Implemented in the OpenVDB library ecosystem, specifically in the NVIDIA-Omniverse extension for Houdini SOPs [S1, unofficial].
History: Developed to provide flexible volumetric combination in node-based VFX and simulation pipelines [S1, unofficial].
Usage: Used for combining simulation outputs, noise fields, and CSG primitives [S1, unofficial].

## Sources
[S1] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
[S2] VDB-GPDF: Online Gaussian Process Distance Field With VDB Structure, https://doi.org/10.1109/lra.2024.3505814, fetched 2026-10-26
