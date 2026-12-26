# Volumetric Distance Function Computation

Also called: Distance Field Voxelization via Sweeping, Sweeping SDF

## Overview
Volumetric Distance Function Computation populates a voxel grid containing surface-intersecting and empty voxels with distance values, transforming it into a dense Signed Distance Field (SDF) where every voxel stores the distance from its center to the nearest point on the surface [S1, unofficial]. It relies on efficient multi-pass directional sweeping to propagate distance information across the grid [S1, unofficial].

## How it works
**Inputs:** A 3D voxel grid where each voxel is marked as either "empty" or "surface-intersecting" (derived from an initial voxelization step) [S1, unofficial].
**Outputs:** A dense 3D grid where every voxel contains a distance value to the nearest surface point [S1, unofficial].

**Data Structures:**
*   `SDF`: A 3D array of floats with dimensions $W \times H \times D$, initialized to infinity [G].
*   `Mask`: A 3D array of booleans with the same dimensions, indicating surface-intersecting voxels [G].

**Steps:**
1.  **Initialization:** Iterate through the grid [G]. For every voxel $v$ marked as surface-intersecting, set $SDF[v] = 0$ [G]. For all empty voxels, initialize $SDF[v] = \infty$ [G].
2.  **Sweeping Passes:** Perform multiple directional sweeps over the volume to propagate distance values from surface voxels to empty voxels [S1, unofficial]. Standard implementations use forward and backward passes along each axis to approximate distances via a Chamfer recurrence [G]. The exact number of passes and the specific recurrence relation are not provided in the sources [S1, unofficial].
3.  **Sign Assignment:** The sources do not specify how the inside/outside distinction is determined or how signs are assigned to the computed distances [S1, unofficial].

**Parameters:**
*   Number of sweeps: The sources state the algorithm operates by "several sweepings" and is "very efficient", but do not specify an exact number of passes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Sweeping algorithms typically compute approximate distances (Chamfer distances) rather than exact Euclidean distances [G].
*   **Boundary Conditions:** Voxels at the grid boundary must be handled carefully to avoid accessing out-of-bounds memory during neighbor lookups [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_volumetric_sdf(width, height, depth, surface_mask):
    """
    Computes a volumetric SDF using sweeping passes.
    surface_mask: 3D array where True indicates surface-intersecting, False indicates empty.
    Returns: 3D array of distances.
    """
    # Initialize SDF grid with infinity
    sdf = [[[float('inf')] * depth for _ in range(height)] for _ in range(width)]
    # Initialize surface voxels to 0
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                if surface_mask[x][y][z]:
                    sdf[x][y][z] = 0.0

    # Forward sweep: increasing indices along each axis [G]
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                d = sdf[x][y][z]
                if x > 0: d = min(d, sdf[x-1][y][z] + 1.0)
                if y > 0: d = min(d, sdf[x][y-1][z] + 1.0)
                if z > 0: d = min(d, sdf[x][y][z-1] + 1.0)
                sdf[x][y][z] = d

    # Backward sweep: decreasing indices along each axis [G]
    for x in range(width - 1, -1, -1):
        for y in range(height - 1, -1, -1):
            for z in range(depth - 1, -1, -1):
                d = sdf[x][y][z]
                if x < width - 1: d = min(d, sdf[x+1][y][z] + 1.0)
                if y < height - 1: d = min(d, sdf[x][y+1][z] + 1.0)
                if z < depth - 1: d = min(d, sdf[x][y][z+1] + 1.0)
                sdf[x][y][z] = d

    return sdf
```

## Subtopics

### [Euclidean Distance Voxel SDF](21440-euclidean-distance-voxel-sdf.md)
The Euclidean Distance Voxel SDF method computes a proper signed distance field on a voxel grid by calculating the exact Euclidean distance from each voxel center to the nearest surface boundary, rather than relying on binary occupancy or truncated approximations. It sets itself apart from simpler binary voxelization by providing continuous gradient information necessary for high-quality ray marching and normal estimation, though it incurs significantly higher computational cost per voxel.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The sweeping algorithm is described as "very efficient" and "quite easy to implement", making it suitable for large volumes [S1, unofficial].
*   **Strengths:** The method efficiently propagates distance information across the grid using directional sweeps [S1, unofficial].
*   **Limitations:** The algorithm typically yields approximate distances rather than exact Euclidean values [G].
*   **When to use:** Use this method when efficient distance field generation on large voxel grids is required [S1, unofficial].

## Background
The method is used in contexts such as projecting 0-genus mesh models onto a sphere, where a signed distance field is computed from an initial voxelization to guide mesh evolution towards a convex configuration [S1, unofficial]. The sweeping algorithm is referenced as a well-known efficient technique for computing distance functions on voxel grids, with citations to external surveys [S1, unofficial]. GPU acceleration and variants of the Bresenham algorithm are mentioned for the initial triangle rasterization step [S1, unofficial].

## Sources
[S1] How to project a 0 genus mesh model on a sphere?, https://scicomp.stackexchange.com/questions/21048, fetched 2026-10-30 (unofficial)
