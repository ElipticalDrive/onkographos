# Voxel-Center Rasterization for Surface Mesh Generation

Also called: Surface.generateTrimesh fix, half-voxel shift rasterization

## Overview
This method corrects the systematic half-voxel overestimation in surface mesh generation by rasterizing trace interiors against voxel centers rather than rounding trace points to voxel centers [S1, unofficial]. It prevents the mesh from growing half a voxel larger than the traced area, a common artifact in previous implementations where outline centers were incorrectly counted as inside [S1, unofficial].

## How it works
The method operates on 2D traces to determine which voxels in a structured 3D grid are filled, subsequently generating a triangle mesh based on these filled voxels [S1, unofficial].

**Inputs and Outputs:**
- **Inputs:** A list of 2D trace points $(x, y)$, the object minimum coordinates $(x_{min}, y_{min})$, the voxel resolution $v_{res}$, and the grid shape $(H, W)$ [S1, unofficial].
- **Outputs:** A boolean mask or list of filled voxel indices $(x_{pos}, y_{pos})$ representing the interior of the trace [S1, unofficial].

**Data Structures:**
- **Voxel Grid:** A 2D boolean array of size $H \times W$ [S1, unofficial].
- **Trace Points:** A list of tuples or arrays containing $(x, y)$ coordinates [S1, unofficial].

**Voxel Definition:**
Voxel $i$ in a given dimension spans the interval $[x_{min} + i \cdot v_{res}, x_{min} + (i+1) \cdot v_{res})$ [S1, unofficial]. A voxel is considered filled if its geometric center lies strictly inside the trace polygon [S1, unofficial].

**Algorithm Steps:**
1. **Shift Coordinates:** Transform the trace points to align with the voxel center grid. For each point $(x, y)$ in the trace:
   $$ x' = \frac{x - x_{min}}{v_{res}} - 0.5 $$
   $$ y' = \frac{y - y_{min}}{v_{res}} - 0.5 $$
   This shift ensures that integer coordinates in the transformed space correspond to voxel centers [S1, unofficial].

2. **Rasterize:** Use a point-in-polygon algorithm (e.g., `skimage.draw.polygon`) on the shifted coordinates $(x', y')$ against the grid shape $(H, W)$ [S1, unofficial]. This returns the indices of voxels whose centers are inside the trace [S1, unofficial].

3. **Fallback for Small Traces:** If the rasterization in Step 2 yields no filled voxels ($x_{pos}$ is empty) but the trace is non-empty ($xs$ is not empty), apply a fallback [S1, unofficial]. The fallback rounds the *shifted* coordinates to the nearest integer and re-runs the polygon fill [S1, unofficial]. [G] *Note: This fallback is known to be imprecise for small traces away from the object minimum, as it may expand the trace into adjacent cells.*

4. **Mesh Generation:** Generate the surface mesh geometry corresponding to the filled voxel centers [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from skimage.draw import polygon

def voxel_center_rasterization(trace, xmin, ymin, vres, shape):
    xs = [p[0] for p in trace]
    ys = [p[1] for p in trace]
    
    xs_shifted = [(x - xmin) / vres - 0.5 for x in xs]
    ys_shifted = [(y - ymin) / vres - 0.5 for y in ys]
    
    x_pos, y_pos = polygon(xs_shifted, ys_shifted, shape=shape)
    
    if len(x_pos) == 0 and len(xs) > 0:
        x_pos, y_pos = polygon(np.rint(xs_shifted), np.rint(ys_shifted), shape=shape)
        
    return x_pos, y_pos
```

**Parameters:**
- $v_{res}$: Voxel resolution. Typical values depend on the specific application, but default resolutions in test cases often use $v_{res}=1$ [S1, unofficial].
- $(x_{min}, y_{min})$: Object minimum coordinates. Must be consistent with the coordinate system of the trace [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Small Traces Away from Minimum:** If a trace is small and located away from $(x_{min}, y_{min})$, it may contain no voxel centers [S1, unofficial]. The fallback logic rounds the *shifted* coordinates [S1, unofficial]. For example, with $x_{min}=y_{min}=0, v_{res}=1$, a square trace from $(1, 1)$ to $(1.25, 1.25)$ shifts to $(0.5, 0.75)$ [S1, unofficial]. Rounding these to $(0, 1)$ causes the polygon algorithm to fill four voxels instead of the expected one, distorting mesh measurements [S1, unofficial].
- **Sharp Corners:** The resulting mesh may read slightly low at sharp corners (e.g., a small triangle measuring 0.90 of its true area) due to artifacts from the underlying marching cubes algorithm used in mesh generation [S1, unofficial].
- **Outline Inclusion:** The previous method failed because `skimage.draw.polygon` counts a center on the outline as inside [S1, unofficial]. By shifting coordinates by -0.5, the method ensures that only centers strictly inside the trace are counted, preventing the half-voxel expansion [S1, unofficial].

## Operating characteristics
- **Accuracy:** On default XY resolution, exported quantitative data volumes drop by 4 to 18% and areas drop by 4 to 17% on test shapes compared to the previous method [S1, unofficial]. For a sphere with a 10-voxel radius, the volume changed from 1.116 to 0.996 of its true volume, and area from 1.086 to 1.006 of its true area [S1, unofficial].
- **Performance:** Not given in the sources.
- **Limitations:** The fallback mechanism for small traces is imprecise and can expand the mesh into adjacent cells [S1, unofficial]. Sharp corners may read slightly low due to artifacts from the marching cubes algorithm [S1, unofficial].

## Background
This method was introduced in the PyReconstruct library to fix issue #617, where surface meshes were growing half a voxel outside the traced area [S1, unofficial]. The fix was implemented by dustenhubbard in October 2026 [S1, unofficial]. It addresses a fundamental flaw in rasterizing traces to voxel grids where the boundary conditions were not correctly aligned with voxel centers [S1, unofficial].

## Sources
[S1] fix(3d): keep surface meshes from growing half a voxel all around, https://github.com/dustenhubbard/pyreconstruct/pull/651, fetched 2026-10-27 (unofficial)
