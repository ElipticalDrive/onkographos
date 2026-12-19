# Procedural Sphere Placement

Also called: Bubble Generation, Voxel Sphere Carving

## Overview
Procedural Sphere Placement populates a 3D voxel grid with spherical voids (density 0) inside a background field (density 255), using random grid traversal for seed points and random radii [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Grid dimensions $(maxX, maxY, maxZ)$, sampling stride $sep$, radius range $[r_{min}, r_{max}]$ [S1, unofficial].
- Output: 3D voxel field `field` of type `uint8` [S1, unofficial].

**Data Structures:**
- `field`: 3D array of shape $(maxZ, maxX, maxY)$ or $(maxX, maxY, maxZ)$, dtype `uint8` [S1, unofficial]. Memory order is row-major (C-style) [S1, unofficial]. Access pattern: `field[z][x][y]` [S1, unofficial]. Initialized to 255 (opaque) [S1, unofficial].

**Parameters:**
- $r$: Sphere radius [S1, unofficial]. Typical values: 1-3 for small bubbles, 7-16 for large ones [S1, unofficial].
- $sep$: Sampling stride for seed points [S1, unofficial]. Typical values: 1, 2, or 10 [S1, unofficial].
- $r_{min}, r_{max}$: Range for random radius selection [S1, unofficial].

**Steps:**
1. Initialize `field` with value 255 for all voxels [S1, unofficial].
2. Generate seed points $(px, py, pz)$ by iterating the grid with stride $sep$ [S1, unofficial].
3. For each seed point:
   a. Pick a random radius $r$ (e.g., `randint(1, 3)`) [S1, unofficial].
   b. Iterate over the bounding box defined by $i \in [px-r-1, px+r+1]$, $j \in [py-r-1, py+r+1]$, $k \in [pz-r-1, pz+r+1]$ [S1, unofficial].
   c. Compute local coordinates: $i_2 = i - px$, $j_2 = j - py$, $k_2 = k - pz$ [S1, unofficial].
   d. Perform sphere inclusion test: if $i_2^2 + j_2^2 + k_2^2 < r^2$, clamp $(i, j, k)$ to grid bounds and set `field[k][i][j] = 0` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import random

def procedural_sphere_placement(maxX, maxY, maxZ, sep=2, r_min=1, r_max=3):
    # Initialize field to 255 (opaque background)
    field = np.full((maxZ, maxX, maxY), 255, dtype=np.uint8)

    # Iterate grid with stride sep to generate seed points
    for pz in range(0, maxZ, sep):
        for px in range(0, maxX, sep):
            for py in range(0, maxY, sep):
                # Pick random radius
                r = random.randint(r_min, r_max)

                # Define bounding box with boundary clamping
                i_start = max(0, px - r - 1)
                i_end = min(maxX - 1, px + r + 1)
                j_start = max(0, py - r - 1)
                j_end = min(maxY - 1, py + r + 1)
                k_start = max(0, pz - r - 1)
                k_end = min(maxZ - 1, pz + r + 1)

                # Iterate bounding box
                for i in range(i_start, i_end + 1):
                    for j in range(j_start, j_end + 1):
                        for k in range(k_start, k_end + 1):
                            # Compute local coordinates relative to center
                            i2 = i - px
                            j2 = j - py
                            k2 = k - pz

                            # Sphere inclusion test
                            if i2**2 + j2**2 + k2**2 < r**2:
                                field[k][i][j] = 0
    return field
```

**Edge Cases and Pitfalls:**
- Boundary clamping is mandatory to prevent out-of-bounds array access when spheres are placed near grid edges [S1, unofficial].
- Precision issues with floating-point radius calculations are avoided by using integer arithmetic for the distance test $i_2^2 + j_2^2 + k_2^2 < r^2$ [S1, unofficial].

## Subtopics

### [Voxel Sphere Generation & Distance Ordering](23522-voxel-sphere-generation-distance-ordering.md)
This method generates a sparse, distance-ordered set of voxels representing a sphere by carving voids into a background field, building on [Procedural Sphere Placement](8171-procedural-sphere-placement.md). It filters generated voxels via raycasting against scene geometry and organizes the remaining voxels into a sorted dictionary keyed by their distance from the center.

### Elliptical Cylinder Cropping
Removes voxels outside a specified elliptical cylinder boundary, effectively cropping the procedural volume to a specific shape [S1, unofficial]. Iterates over all voxels $(i, j, k)$ in the grid [S1, unofficial]. Computes centered coordinates $i_2 = i - maxX/2.0 + randint(0,3)$, $j_2 = j - maxY/2.0 + randint(0,3)$, $k_2 = k - maxZ/2.0 + randint(0,3)$ [S1, unofficial]. Evaluates elliptical condition $j_2^2/A + k_2^2/B > 1$ [S1, unofficial]. If true, sets `field[i][j][k] = 0` [S1, unofficial]. Cropping boundary formula: $j_2^2/A + k_2^2/B > 1$, where $A$ and $B$ are squared semi-axes (e.g., 3000, 3500, 4500) [S1, unofficial]. Voxels satisfying this are cleared [S1, unofficial]. Parameters $A, B$ are squared semi-axes of the elliptical cylinder, typically 3000, 3500, or 4500 [S1, unofficial]. $randint(0,3)$ adds slight jitter to the center offset [S1, unofficial]. The $randint(0,3)$ jitter shifts the cylinder center per-voxel, creating a noisy, irregular boundary rather than a smooth mathematical cylinder [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot R^3)$, where $N$ is the number of seed points and $R$ is the average radius [G]. Each seed point iterates over a bounding box of size $(2R+3)^3$ [S1, unofficial].
- **Memory Complexity:** $O(maxX \cdot maxY \cdot maxZ)$ for the voxel field [G].
- **Performance:** Efficient for small radii (1-3) and sparse seed placement [S1, unofficial]. Performance degrades with large radii or dense seed placement due to overlapping bounding box iterations [S1, unofficial].
- **Strengths:** Simple implementation, binary output, easy to integrate with existing voxel pipelines [G].
- **Limitations:** No continuous density values, only binary occupancy [G]. Jitter in variants like Elliptical Cylinder Cropping can produce artifacts [S1, unofficial].
- **When to Use:** Generating porous materials, bubble effects, or destructible terrain with multiple small voids [G].
- **When Not to Use:** When smooth density gradients or precise geometric boundaries are required [G].

## Background
Not given in the sources.

## Sources
[S1] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
