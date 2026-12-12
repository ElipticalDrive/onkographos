# Reference Reconstruction


## Overview
Reference Reconstruction assembles a complete volumetric dataset from exported component bricks, resolving spatial overlaps by taking the maximum value of the constituent components [S1, unofficial]. It differs from generative methods by strictly reconstructing an existing discrete grid structure rather than inferring geometry from projections.

## How it works
**Inputs:** A list of component records, each containing a path to a `.raw` file, a spacing factor per axis, an extent (crop region), and an origin (placement offset) [S1, unofficial].
**Outputs:** A 3D array `result` of shape $(N_z, N_y, N_x)$ and a boolean coverage array `coverage` of the same shape [S1, unofficial].

**Data Structures:**
*   `result`: `uint8` array, initialized to zeros.
*   `coverage`: `uint8` array, initialized to zeros, tracking how many bricks contribute to each voxel.
*   `block`: Temporary buffer for the current brick's data.

**Steps:**
1. Initialize `result` and `coverage` arrays with shape `(N_z, N_y, N_x)` (ZYX order) filled with zeros [S1, unofficial].
2. For each component record in the input list:
   a. Read the `.raw` file into `block` [G].
   b. Upsample `block` along each axis by repeating values `spacing` times, where `spacing` is derived from `comp['spacing_xyz'][::-1]` (ZYX order) [S1, unofficial].
   c. Crop the upsampled `block` to the specified `extent_xyz[::-1]` (ZYX order) [S1, unofficial].
   d. Map the cropped `block` to the `result` array at the position defined by `origin_xyz[::-1]` (ZYX order) using the operation:
      $$ \text{result}[target] = \max(\text{result}[target], \text{block}) $$
      This is implemented as `np.maximum(result[target], block, out=result[target])` [S1, unofficial].
   e. Update the coverage map:
      $$ \text{coverage}[target] \leftarrow \text{coverage}[target] + (\text{block} > 0) $$
      where $(\text{block} > 0)$ is a boolean mask converted to integer [S1, unofficial].

**Pitfalls:**
*   **Lossy Merging:** Overlapping bricks are resolved by `np.maximum`, which may cause lossy merging if overlapping regions contain different non-zero values [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def reference_reconstruction(components, shape_zyx):
    """
    Reconstructs a volume from component bricks.
    
    Args:
        components: List of dicts with keys:
            'path': str, path to .raw file
            'spacing_xyz': tuple of int, (x, y, z) spacing factors
            'extent_xyz': tuple of int, (x, y, z) crop extent
            'origin_xyz': tuple of int, (x, y, z) placement origin
        shape_zyx: tuple of int, (N_z, N_y, N_x) corresponding to dimensions_xyz[::-1]
        
    Returns:
        result: np.ndarray, shape (N_z, N_y, N_x)
        coverage: np.ndarray, shape (N_z, N_y, N_x)
    """
    # Initialize result and coverage arrays
    result = np.zeros(shape_zyx, dtype=np.uint8)
    coverage = np.zeros(shape_zyx, dtype=np.uint8)
    
    for comp in components:
        # Read .raw file into block_raw [G]
        block_raw = np.fromfile(comp['path'], dtype=np.uint8).reshape(...) 
        
        # Upsample by repeating values
        spacing_zyx = comp['spacing_xyz'][::-1]
        block = block_raw
        for axis, factor in enumerate(spacing_zyx):
            if factor > 1:
                block = np.repeat(block, factor, axis=axis)
                
        # Crop to extent
        extent_zyx = comp['extent_xyz'][::-1]
        block_cropped = block[:extent_zyx[0], :extent_zyx[1], :extent_zyx[2]]
        
        # Map to result
        origin_zyx = comp['origin_xyz'][::-1]
        z0, y0, x0 = origin_zyx
        z1, y1, x1 = z0 + block_cropped.shape[0], y0 + block_cropped.shape[1], x0 + block_cropped.shape[2]
        
        # Update result with maximum
        np.maximum(result[z0:z1, y0:y1, x0:x1], block_cropped, 
                   out=result[z0:z1, y0:y1, x0:x1])
        
        # Update coverage
        coverage[z0:z1, y0:y1, x0:x1] += (block_cropped > 0).astype(np.uint8)
        
    return result, coverage
```

## Subtopics

### Variable Resolution Reconstruction
Derives reduced-resolution basis matrices $U^{(k)} \in \mathbb{R}^{J_k \times R_k}$ by subsampling the original bases $U^{(k)}$ at a reduced rate $J_k < I_k$ in the corresponding index dimensions, then reconstructs a lower resolution volume $A$ from these bases [S2, book]. Simple regular subsampling achieves very good results, though other re-sampling and interpolation methods can be considered [S2, book]. This allows for multiresolution hierarchies similar to mipmapping [S2, book].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the total number of voxels in the output volume and the number of components, dominated by the upsampling and merging operations [S1, unofficial].
*   **Memory Complexity:** Proportional to the size of the output volume plus the temporary storage for each component brick [S1, unofficial].
*   **Strengths:** Simple, deterministic reconstruction of existing data structures; handles overlapping regions via a clear priority rule (maximum) [S1, unofficial].
*   **Limitations:** Lossy merging if overlapping bricks have conflicting values; requires precise metadata (spacing, origin, extent) for correct alignment [S1, unofficial].

## Background
Reference Reconstruction is a method for assembling volumetric data from component parts, as described in the VolumeSegmenter project [S1, unofficial]. It is designed to handle the reconstruction of voxel grids from exported bricks, particularly in the context of large-scale volumetric datasets [S1, unofficial].

## Sources
[S1] Winson-L/VolumeSegmenter, https://github.com/Winson-L/VolumeSegmenter, fetched 2026-10-27 (unofficial)
[S2] Multiscale Tensor Approximation for Volume Data, https://www.ifi.uzh.ch/dam/jcr:00000000-5bd6-887a-ffff-ffffb737772b/TA_Volumes.pdf, fetched 2026-10-29 (book)
