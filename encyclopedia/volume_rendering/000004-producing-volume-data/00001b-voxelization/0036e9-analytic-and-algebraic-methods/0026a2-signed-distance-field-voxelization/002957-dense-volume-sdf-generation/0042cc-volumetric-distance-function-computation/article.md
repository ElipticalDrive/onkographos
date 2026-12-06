# Volumetric Distance Function Computation

Also called: Distance Field Voxelization via Sweeping, Sweeping SDF

## Overview
Volumetric Distance Function Computation populates a voxel grid containing surface-intersecting and empty voxels with distance values, transforming it into a dense Signed Distance Field (SDF) where every voxel stores the distance from its center to the nearest point on the surface [S1, unofficial]. It sets itself apart from simpler binary voxelization by providing continuous distance values, and from brute-force nearest-neighbor searches by using efficient multi-pass sweeping algorithms to propagate distance information across the grid [S1, unofficial]. It builds on [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md) and differs from siblings like [Cube SDF Grid Construction](4883-cube-sdf-grid-construction.md) and [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md) by relying on directional propagation sweeps rather than local neighborhood sampling or ray casting [S1, unofficial].

## How it works
**Inputs:** A 3D voxel grid where each voxel is marked as either "empty" or "surface-intersecting" (derived from an initial voxelization step) [S1, unofficial].
**Outputs:** A dense 3D grid where every voxel contains a distance value to the nearest surface point [S1, unofficial].

**Data Structures:**
*   `SDF`: A 3D array of floats with dimensions $W \times H \times D$, initialized to infinity [G].
*   `Mask`: A 3D array of booleans with the same dimensions, indicating surface-intersecting voxels [G].

**Steps:**
1.  **Initialization:** Iterate through the grid [G]. For every voxel $v$ marked as surface-intersecting, set $SDF[v] = 0$ [S1, unofficial]. For all empty voxels, initialize $SDF[v] = \infty$ [G].
2.  **Sweeping Passes:** Perform multiple directional sweeps over the volume to propagate distance values from surface voxels to empty voxels [S1, unofficial].
    *   **Forward Sweep:** Iterate through the grid in increasing index order along each axis (X, Y, Z) [S1, unofficial]. For each voxel $v$, update its distance based on its previously processed neighbors using a standard distance transform recurrence [G].
    *   **Backward Sweep:** Iterate through the grid in decreasing index order along each axis [S1, unofficial]. For each voxel $v$, update its distance based on its previously processed neighbors using the same recurrence [G].
    *   *Note:* The exact update formula depends on the specific sweeping variant (e.g., Chamfer distance approximation vs. exact Euclidean) [G]. The source notes describe the general concept of "sweepings" without providing the specific recurrence relation [S1, unofficial].
3.  **Sign Assignment:** Assign signs to the computed distances [G]. Voxels outside the surface receive positive distances; voxels inside receive negative distances [G]. The sources do not specify how the inside/outside distinction is determined [S1, unofficial].

**Parameters:**
*   Number of sweeps: The sources state the algorithm operates by "several sweepings" and is "very efficient", but do not specify an exact number of passes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Sweeping algorithms typically compute approximate distances (Chamfer distances) rather than exact Euclidean distances [G].
*   **Inside/Outside Ambiguity:** Determining the sign of the distance requires knowing whether a voxel is inside or outside the mesh, which is not provided by the initial voxelization [S1, unofficial].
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

    # Forward sweep: increasing indices
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                d = sdf[x][y][z]
                if x > 0: d = min(d, sdf[x-1][y][z] + 1.0)
                if y > 0: d = min(d, sdf[x][y-1][z] + 1.0)
                if z > 0: d = min(d, sdf[x][y][z-1] + 1.0)
                sdf[x][y][z] = d

    # Backward sweep: decreasing indices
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
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** The sweeping algorithm is described as "very efficient" and "quite easy to implement", making it suitable for large volumes [S1, unofficial].
*   **Strengths:** The method efficiently propagates distance information across the grid using directional sweeps [S1, unofficial].
*   **Limitations:** The algorithm typically yields approximate distances rather than exact Euclidean values [G].
*   **When to use:** Use this method when efficient distance field generation on large voxel grids is required and exact Euclidean precision is not mandatory [S1, unofficial].

## Background
The method originates from techniques for projecting 0-genus mesh models onto a sphere, where a signed distance field is computed from an initial voxelization to guide mesh evolution towards a convex configuration [S1, unofficial]. The sweeping algorithm is described as a well-known efficient technique for computing distance functions on voxel grids, with references to surveys on the topic [S1, unofficial]. The approach can be accelerated using GPUs or variants of the Bresenham algorithm for the initial triangle rasterization step [S1, unofficial].

## Sources
[S1] How to project a 0 genus mesh model on a sphere?, https://scicomp.stackexchange.com/questions/21048, fetched 2026-10-30 (unofficial)
