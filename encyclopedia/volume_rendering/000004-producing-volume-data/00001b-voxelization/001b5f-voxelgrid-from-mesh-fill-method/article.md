# VoxelGrid from Mesh (Fill Method)
## Overview
This method converts a triangular mesh into a solid voxel grid by computing a surface occupancy map and filling enclosed voids using morphological operations [S1, unofficial].
## How it works
**Inputs:**
- `mesh`: A triangular mesh object containing vertices and faces.
- `resolution`: An integer or tuple defining the grid dimensions $(N_x, N_y, N_z)$.
- `bounds`: A bounding box specification, typically normalized to $[-0.5, 0.5]$ per axis.

**Outputs:**
- `occ`: A 3D boolean or integer array of shape $(N_x, N_y, N_z)$ where `True` (or 1) indicates a voxel inside the mesh and `False` (or 0) indicates empty space [G].

**Data Structures:**
- `occ`: 3D array of shape $(N_x, N_y, N_z)$ [G].

**Steps:**
1. **Validate Bounds**: Raise a `ValueError` if any bound coordinate is outside $[-0.5, 0.5]$, checked via `np.abs(bounds) >= 0.5` [S1, unofficial].
2. **Surface Voxelization**: Compute the initial surface occupancy grid by marking voxels that intersect the mesh triangles [G].
3. **Fill Holes**: Apply a binary morphological fill operation to the occupancy grid to close internal voids [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy import ndimage

def voxelize_fill(mesh, resolution, bounds):
    # Step 1: Validate bounds
    if np.any(np.abs(bounds) >= 0.5):
        raise ValueError("Bounds must be within [-0.5, 0.5]")

    # Step 2: Compute surface occupancy
    # Standard routine that marks voxels intersecting mesh triangles [G]
    occ = voxelize_surface(mesh, resolution)

    # Step 3: Fill holes
    occ = ndimage.morphology.binary_fill_holes(occ)

    return occ

def voxelize_surface(mesh, resolution):
    # Standard surface voxelization routine [G]
    # Returns a 3D boolean array of shape resolution
    return np.zeros(resolution, dtype=bool)
```

**Parameters:**
- `resolution`: Typical values depend on the desired detail, e.g., 64, 128, 256 [G].
- `bounds`: Typically normalized to $[-0.5, 0.5]$ for unit cubes [G].

**Edge Cases:**
Not given in the sources.

## Subtopics

### [Morphological Dilation](3346-morphological-dilation.md)
Expands foreground voxels using a connectivity kernel. Often used in conjunction with fill methods to thicken surfaces or close small gaps before filling.

## Operating characteristics
Not given in the sources.

## Background
Originates from the `autonomousvision/differentiable_volumetric_rendering` repository [S1, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
