# Grid Resolution Calculation

Also called: proportional grid, voxel count

## Overview
Grid Resolution Calculation determines the discrete dimensions ($N_x, N_y, N_z$) of a uniform voxel grid by deriving the X and Z axes from a user-specified target voxel count on the Y-axis and the aspect ratio of the scene's bounding box [S1, unofficial]. It solves the problem of mapping continuous spatial extents into a finite, addressable data structure while preserving the scene's aspect ratio [G]. It sets itself apart from [Voxel Grid Resolution Calculation](13832-voxel-grid-resolution-calculation.md) by deriving dimensions from a target count rather than a fixed physical voxel size, and from [Grid Resolution Selection via Lambda](3270-grid-resolution-selection-via-lambda.md) by using a fixed Y-axis anchor rather than a heuristic based on primitive count [G].

## How it works
**Inputs:**
- `voxels_on_y`: Target number of voxels along the Y-axis (integer or float) [S1, unofficial].
- `size`: Bounding box dimensions as a 3D vector $(size.x, size.y, size.z)$ [S1, unofficial].

**Outputs:**
- `Grid`: A 3D vector $(Grid.x, Grid.y, Grid.z)$ representing the number of voxels along each axis [S1, unofficial].

**Data Structures:**
- `size`: `vec3` (float) [S1, unofficial].
- `Grid`: `uvec3` (unsigned integer) [S1, unofficial].

**Steps:**
1. Set the Y-axis resolution to the target value:
   $$Grid.y = \text{voxels\_on\_y}$$
2. Calculate the X-axis resolution by scaling the Y-resolution by the aspect ratio of the bounding box width to height, rounding up to the nearest integer:
   $$Grid.x = \lceil \frac{\text{voxels\_on\_y}}{size.y} \times size.x \rceil$$
3. Calculate the Z-axis resolution by scaling the Y-resolution by the aspect ratio of the bounding box depth to height, rounding up to the nearest integer:
   $$Grid.z = \lceil \frac{\text{voxels\_on\_y}}{size.y} \times size.z \rceil$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_grid_resolution(voxels_on_y: float, size: tuple) -> tuple:
    """
    Calculate grid dimensions based on target Y voxels and bounding box aspect ratio.
    
    Args:
        voxels_on_y: Target number of voxels along the Y-axis.
        size: Tuple (x, y, z) representing the bounding box dimensions.
        
    Returns:
        Tuple (x, y, z) representing the grid dimensions.
    """
    size_x, size_y, size_z = size
    
    # Guard against division by zero
    if size_y == 0:
        raise ValueError("Bounding box Y dimension cannot be zero.")
        
    # Calculate Y resolution
    grid_y = voxels_on_y
    
    # Calculate X and Z resolutions using ceiling to ensure full coverage
    grid_x = int(math.ceil((voxels_on_y / size_y) * size_x))
    grid_z = int(math.ceil((voxels_on_y / size_y) * size_z))
    
    return (grid_x, grid_y, grid_z)
```

**Parameters:**
- `voxels_on_y`: Target number of voxels along the Y-axis [S1, unofficial].
- `size`: Derived from the scene's bounding box [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `size.y` is zero, division by zero occurs [G].
- Non-integer `voxels_on_y` results in non-integer grid dimensions before ceiling; the implementation must handle floating-point inputs correctly [G].

## Subtopics

### [Grid Resolution Selection via Lambda](3270-grid-resolution-selection-via-lambda.md)
Grid Resolution Selection via Lambda is a heuristic method for determining the dimensions of a uniform voxel grid used as a spatial acceleration structure in ray tracing. It calculates the number of cells along each axis based on the scene's bounding box volume and the total number of geometric primitives, scaled by a user-defined constant $\lambda$. It sets itself apart from adaptive methods like Recursive Grid by enforcing a fixed regular topology, and from [Hierarchical Grid Organization with Macrocells](5025-hierarchical-grid-organization-with-macrocells.md) by lacking multi-level subdivision.

### [Voxel Grid Resolution Calculation](13832-voxel-grid-resolution-calculation.md)
Voxel Grid Resolution Calculation determines the discrete dimensions ($N_x, N_y, N_z$) and physical size of a voxel grid required to represent a 3D scene or object within a defined bounding volume. It solves the problem of mapping continuous spatial extents into a finite, addressable data structure for volume rendering or occupancy estimation [G]. Unlike [Grid Resolution Calculation](2908-grid-resolution-calculation.md), which derives resolution from a target voxel count and aspect ratio, this method explicitly calculates the integer grid dimensions based on a fixed physical voxel size and the bounding box extents [G]. It differs from adaptive methods like [Patch-Grid Implementation Details](14432-patch-grid-implementation-details.md) by enforcing a global uniform resolution rather than local patch-specific resolutions [G].

### Adaptive Voxel Spacing
Adaptive Voxel Spacing adjusts voxel grid resolution dynamically using a quality parameter to balance performance and detail [S2, unofficial]. The quality parameter ranges from 0.0f to 3.0f, adjusted by key presses (+/-) [S2, unofficial]. The X and Y voxel sizes are calculated as $(2.0f \times vw.aspx) / vw.xdim \times (1.0f + quality \times 4.0f)$, and the Z voxel size is calculated as $(2.0f \times vw.aspz) / 200.0f \times (1.0f + quality)$ [S2, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources [G].
Measured performance: Not given in the sources [G].
Scaling: Not given in the sources [G].
Strengths and limitations: Preserves aspect ratio relative to the Y-axis; simple to implement [G].
When to use it and when not: Use when a specific Y-resolution is desired for memory budgeting or rendering consistency; not suitable when physical voxel size is the primary constraint [G].

## Background
Origin: Not given in the sources [G].
History and development: Not given in the sources [G].
Where it is used: Used in voxelizer implementations [G].

## Sources
[S1] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
[S2] jtomori/holographic_fractals, https://github.com/jtomori/holographic_fractals, fetched 2026-10-26 (unofficial)
