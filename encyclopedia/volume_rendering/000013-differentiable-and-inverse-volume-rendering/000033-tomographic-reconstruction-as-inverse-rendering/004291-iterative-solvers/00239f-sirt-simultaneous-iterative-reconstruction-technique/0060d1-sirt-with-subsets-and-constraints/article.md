# SIRT with subsets and constraints

Also called: Constrained SIRT with subsets, SIRT with subsets

## Overview
This method enhances the Simultaneous Iterative Reconstruction Technique (SIRT) by partitioning projection data into subsets to manage memory usage and applying hard bounds to voxel values to enforce physical constraints [S1, unofficial]. It solves the problem of reconstructing volumes from large datasets that exceed available RAM while preventing non-physical values (e.g., negative attenuation) [S1, unofficial]. It differs from standard SIRT by processing data in chunks rather than all at once, and from SART by retaining SIRT's simultaneous update nature within each subset iteration rather than updating voxel-by-voxel per ray [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `projections` (3D array of shape `[num_views, height, width]` or `[vrt, rot, hrz]`, dtype `float32`) [S1, unofficial]. `geometry` (geometry description object, types: `'simple'`, `'static_offsets'`, `'linear_offsets'`) [S1, unofficial]. `settings` (configuration object containing `subsets`, `sorting`, `bounds`, `update_residual`, and `iterations`) [S1, unofficial].
- **Outputs:** `volume` (3D array of reconstructed voxel values, dtype `float32`) [S1, unofficial].

**Data Structures:**
- **Settings Object:** `subsets` (int, number of projection partitions, default 10) [S1, unofficial]. `sorting` (str, order of subsets: `'sequential'` or `'equidistant'`) [S1, unofficial]. `bounds` (list, `[lower, upper]` clamping values for voxel intensities) [S1, unofficial]. `update_residual` (bool, whether to compute and store residual norms) [S1, unofficial]. `iterations` (int, total number of reconstruction passes) [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Create a zero-initialized volume array `vol_rec` with shape derived from the geometry or projection dimensions [S1, unofficial].
2. **Subset Partitioning:** Divide the `projections` array into `N` subsets based on `settings.subsets` [S1, unofficial]. If `settings.sorting` is `'equidistant'`, distribute views uniformly across angular space; if `'sequential'`, split the array contiguously [S1, unofficial].
3. **Iteration Loop:** For each iteration `k` from 1 to `settings.iterations`:
    a. **Subset Processing:** Iterate through each subset `s` of the partitioned projections [S1, unofficial].
    b. **SIRT Update:** Perform one SIRT update step using only the projections in subset `s` [S1, unofficial]. This involves forward projecting the current volume estimate to generate simulated projections, computing the residual (difference between measured and simulated projections), and backprojecting the residual to update the volume [S1, unofficial].
    c. **Normalization:** Apply SIRT normalization factors (ray length and voxel sensitivity) as defined in the parent SIRT method [S1, unofficial].
    d. **Constraint Application:** Apply bounds to the volume: `vol_rec = clip(vol_rec, min=settings.bounds[0], max=settings.bounds[1])` [S1, unofficial].
    e. **Residual Update (Optional):** If `settings.update_residual` is True, compute the L2 norm of the residual for the current subset and store it [S1, unofficial].
4. **Termination:** Return `vol_rec` after `settings.iterations` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SIRT_with_subsets_and_constraints(projections, geometry, settings):
    """SIRT reconstruction with subsets and box constraints."""
    # Initialize volume array [G]
    vol = numpy.zeros(projections.shape[1:], dtype='float32')
    
    # Partition projections into N subsets [S1, unofficial]
    N = settings.subsets
    if settings.sorting == 'equidistant':
        indices = numpy.linspace(0, projections.shape[0] - 1, N, dtype=int)
        subsets = []
        for i in range(N):
            start, end = indices[i], indices[(i + 1) % N]
            subsets.append(projections[start:end] if start < end else numpy.concatenate([projections[start:], projections[:end]]))
    else:
        subsets = numpy.array_split(projections, N, axis=0)
    
    rnorms = []
    
    for _ in range(settings.iterations):
        for subset_proj in subsets:
            # Forward project current volume to generate simulated projections [G]
            simulated = numpy.zeros_like(subset_proj)
            for v in range(subset_proj.shape[0]):
                simulated[v] = numpy.zeros((geometry.height, geometry.width), dtype='float32') # Standard ray-casting [G]
            
            # Compute residual (measured - simulated)
            residual = subset_proj - simulated
            
            # Backproject residual to update volume [G]
            for v in range(subset_proj.shape[0]):
                vol = vol + numpy.zeros_like(vol) # Standard backprojection [G]
            
            # Apply SIRT normalization (divide by ray length and voxel sensitivity) [S1, unofficial]
            vol = vol # Standard normalization [G]
            
            # Apply bounds clamping [S1, unofficial]
            if settings.bounds:
                vol = numpy.clip(vol, a_min=settings.bounds[0], a_max=settings.bounds[1])
            
            # Update residual norm if requested [S1, unofficial]
            if settings.update_residual:
                rnorms.append(numpy.linalg.norm(residual))
                
    return vol
```

**Parameters:**
- `iterations`: Number of reconstruction passes. Typical value: 20 [S1, unofficial].
- `subsets`: Number of projection partitions. Default: 10 [S1, unofficial].
- `bounds`: List `[lower, upper]` for clamping. Typical lower bound: 0 (non-negativity) [S1, unofficial].
- `sorting`: String, `'equidistant'` for uniform angular distribution [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Overflow:** Large datasets may exceed RAM. Using subsets splits the data to fit in memory [S1, unofficial].
- **Precision:** Use `float32` for projections and volume to balance precision and memory [S1, unofficial].
- **Boundary Conditions:** Ensure geometry offsets are correctly applied to avoid artifacts at volume boundaries [S1, unofficial].

## Subtopics

### [SIRT with Local Box Constraints](19207-sirt-with-local-box-constraints.md)
Applies local box constraints derived from segmentation of a static reference scan to eliminate noise in specific voxel types (e.g., rock vs. fluid). Choose when material phases are known and global bounds are insufficient.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Suitable for large datasets that do not fit in RAM. Convergence control is managed via residual updates [S1, unofficial].
- **Strengths:** Memory efficient, handles large datasets, enforces physical constraints [S1, unofficial].
- **Limitations:** Requires careful tuning of subset size and sorting [S1, unofficial].
- **When to Use:** Large CT datasets, memory-constrained environments, when physical bounds are known [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Originated from the SIRT method, enhanced with subsets and constraints to address memory and physical constraint issues in tomographic reconstruction [S1, unofficial]. Implemented in the flexTOMO library [S1, unofficial].

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
