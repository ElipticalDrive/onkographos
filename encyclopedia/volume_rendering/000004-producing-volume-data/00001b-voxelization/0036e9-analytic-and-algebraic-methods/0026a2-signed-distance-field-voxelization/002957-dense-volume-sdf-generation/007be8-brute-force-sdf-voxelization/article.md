# Brute-Force SDF Voxelization

Also called: 3D Voxel Grid, Brute Force SDF Generation, Distance Field Generation, Naive SDF Voxelization, Naïve Voxel Grid, SDF Generation via Brute-Force Ray Marching, SDF Voxel Grid Generation (Brute Force), Voxel Grid SDF Generation, Voxelization for SDF

## Overview
Brute-Force SDF Voxelization computes the signed distance field (SDF) of an arbitrary triangle mesh by sampling a dense 3D voxel grid [S2, unofficial]. For each voxel, the method casts rays along multiple sample directions and performs ray-mesh intersection tests against all triangles to determine the minimum distance and inside/outside status [S1, unofficial][S2, unofficial]. It differs from algebraic methods (like [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md)) by relying on direct geometric queries rather than propagation, making it intuitive for non-closed meshes but computationally expensive [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A triangle mesh defined by vertex positions and indices [S1, unofficial][S2, unofficial].
*   A target resolution parameter controlling voxel density [S2, unofficial].
*   A set of sample directions for ray casting [S2, unofficial].

**Outputs:**
*   A 3D voxel grid where each cell stores a signed distance value [S1, unofficial].

### Data Structures
*   **Voxel Grid:** A 3D image allocated in device local memory [S1, unofficial].
    *   Format: `VK_FORMAT_R32_SFLOAT` (32-bit floating point) [S1, unofficial].
    *   Initialization: All cells initialized to `F32_MAX` (maximum representable float) [S1, unofficial].
    *   Note: Half precision (`R16_SFLOAT`) is preferable for memory reduction but requires SPIR-V/Vulkan extensions for 16-bit atomics which may not be supported on all drivers [S1, unofficial].
*   **Mesh Buffers:**
    *   Vertex array (Binding 1) [S1, unofficial].
    *   Index array (Binding 2), typically 32-bit integers (16-bit indices can be packed into 32-bit integers) [S1, unofficial].
    *   Mesh info (Binding 0) including transformation data for scaling and offsetting [S1, unofficial].
*   **Sample Directions:** A precomputed set of vectors used for ray casting. The implementation uses 1200 directions [S2, unofficial].

### Parameters
*   **Resolution:** Controls the actual number of voxels. Higher values increase accuracy but significantly increase computation time [S2, unofficial].
*   **DF_MIN_NUM_VOXEL_PER_DIM:** Minimum number of voxels per dimension, set to 8. This defines the base resolution on the shortest axis of the bounding box [S2, unofficial].
*   **SampleDirections:** The set of ray directions. 1200 directions are used in the cited implementation [S2, unofficial].
*   **Voxel Size:** Derived from the bounding box dimensions and the volume grid dimensions [S2, unofficial].

### Steps
1.  **Calculate Bounding Box:** Compute a bounding box for the distance field that is slightly larger than the mesh bounding box to ensure full coverage [S2, unofficial].
    $$ BBox = \text{CalculateDistanceFieldBBox}(mesh.bbox) $$
2.  **Calculate Grid Dimensions:** Determine the volume grid dimensions $(X, Y, Z)$ based on the bounding box and the resolution parameter [S2, unofficial].
    $$ VolumeDimension = \text{CalculateVoxelDimension}(BBox, resolution) $$
3.  **Generate Sample Directions:** Create a set of sample directions for ray casting. The implementation uses 1200 directions [S2, unofficial].
4.  **Transform Mesh:** Transform the mesh triangles by a scaling factor and offset to ensure the SDF grid represents the same size as the original mesh and is centered. This prevents parts of the mesh (e.g., ears, tail) from extending out of grid bounds [S1, unofficial].
5.  **Iterate Voxels:** For each voxel coordinate $(X, Y, Z)$ in the volume grid:
    a. Initialize `minDistance` to the maximum possible volume distance (`VolumeMaxDistance`) and hit counters (`hit`, `hitBack`) to zero [S2, unofficial].
    b. For each `sampleDir` in `SampleDirections`:
        i. Create a ray originating from the voxel position in local space with direction `sampleDir` [S2, unofficial].
        ii. Perform ray-mesh intersection. If a hit occurs:
            *   Increment `hit` counter.
            *   Check if it is a back-face hit using the dot product of `sampleDir` and the hit normal. If `dot(sampleDir, hitNormal) < 0`, increment `hitBack` [S2, unofficial].
            *   Update `minDistance` to the minimum of the current `minDistance` and the absolute hit distance [S1, unofficial].
    c. Determine inside/outside status: If `hitBack` > 50% of total sample directions, negate `minDistance` [S2, unofficial].
    d. Handle non-closed meshes: If `minDistance` < `voxelSize` AND `hitBack` > 95% of total hits, force the distance to be negative (inside) to smooth the border and avoid artifacts [S2, unofficial].
    e. Store `minDistance` in the output data array at $(X, Y, Z)$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def ray_triangle_intersect(origin, direction, v0, v1, v2):
    # Möller–Trumbore intersection [G]
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    h = (direction[1]*e2[2]-direction[2]*e2[1], direction[2]*e2[0]-direction[0]*e2[2], direction[0]*e2[1]-direction[1]*e2[0])
    a = -(direction[0]*e1[0]+direction[1]*e1[1]+direction[2]*e1[2])
    if abs(a) < 1e-8: return False, 0.0, (0,0,0)
    f = 1.0 / a
    u = f * (origin[0]*e2[0]+origin[1]*e2[1]+origin[2]*e2[2] - (v0[0]*e2[0]+v0[1]*e2[1]+v0[2]*e2[2]))
    if u < 0.0 or u > 1.0: return False, 0.0, (0,0,0)
    q = (direction[1]*e1[2]-direction[2]*e1[1], direction[2]*e1[0]-direction[0]*e1[2], direction[0]*e1[1]-direction[1]*e1[0])
    v = f * (origin[0]*q[0]+origin[1]*q[1]+origin[2]*q[2] - (v0[0]*q[0]+v0[1]*q[1]+v0[2]*q[2]))
    if v < 0.0 or u + v > 1.0: return False, 0.0, (0,0,0)
    t = f * (e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2] - (v0[0]*q[0]+v0[1]*q[1]+v0[2]*q[2]))
    if t > 0.0001:
        n = (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])
        l = math.sqrt(n[0]**2+n[1]**2+n[2]**2)
        n = (n[0]/l, n[1]/l, n[2]/l)
        return True, t, n
    return False, 0.0, (0,0,0)

def generate_sample_directions(n):
    # Uniform sphere distribution [G]
    dirs = []
    for i in range(n):
        theta = 2 * math.pi * i / n
        phi = math.acos(1 - 2 * (i + 0.5) / n)
        dirs.append((math.sin(phi)*math.cos(theta), math.sin(phi)*math.sin(theta), math.cos(phi)))
    return dirs

# Parameters
DF_MIN_NUM_VOXEL_PER_DIM = 8
NUM_SAMPLE_DIRECTIONS = 1200

# 1. Calculate Bounding Box (slightly expanded)
bbox_min = mesh.bbox.min
bbox_max = mesh.bbox.max
bbox_size = (bbox_max[0]-bbox_min[0], bbox_max[1]-bbox_min[1], bbox_max[2]-bbox_min[2])
BBox = (bbox_min[0]-0.1, bbox_min[1]-0.1, bbox_min[2]-0.1, bbox_max[0]+0.1, bbox_max[1]+0.1, bbox_max[2]+0.1)

# 2. Calculate Volume Grid Dimensions
dims = [max(DF_MIN_NUM_VOXEL_PER_DIM, int(d * resolution)) for d in bbox_size]
VolumeDimension = (dims[0], dims[1], dims[2])
voxel_size = (bbox_size[0]/dims[0], bbox_size[1]/dims[1], bbox_size[2]/dims[2])
voxel_size_scalar = min(voxel_size)

# 3. Generate Sample Directions
SampleDirections = generate_sample_directions(NUM_SAMPLE_DIRECTIONS)

# 4. Transform Mesh (Scale and Offset to center in grid)
center = (BBox[0] + bbox_size[0]/2, BBox[1] + bbox_size[1]/2, BBox[2] + bbox_size[2]/2)
transformed_verts = [(v[0]-center[0], v[1]-center[1], v[2]-center[2]) for v in mesh.vertices]

# 5. Iterate over each voxel
OutData = [[[float('inf') for _ in range(VolumeDimension[2])] for _ in range(VolumeDimension[1])] for _ in range(VolumeDimension[0])]
for X in range(VolumeDimension[0]):
    for Y in range(VolumeDimension[1]):
        for Z in range(VolumeDimension[2]):
            minDistance = float('inf')
            hit = 0
            hitBack = 0

            voxelPos = (BBox[0] + (X + 0.5) * voxel_size[0], BBox[1] + (Y + 0.5) * voxel_size[1], BBox[2] + (Z + 0.5) * voxel_size[2])

            # 6. Brute-force ray tracing against all triangles
            for sampleDir in SampleDirections:
                for tri_idx in range(0, len(transformed_verts), 3):
                    v0 = transformed_verts[tri_idx]
                    v1 = transformed_verts[tri_idx+1]
                    v2 = transformed_verts[tri_idx+2]
                    boolHit, curDistance, hitNormal = ray_triangle_intersect(voxelPos, sampleDir, v0, v1, v2)
                    if boolHit:
                        hit += 1
                        if dot(sampleDir, hitNormal) < 0:
                            hitBack += 1
                        if abs(curDistance) < minDistance:
                            minDistance = abs(curDistance)

            # 7. Determine Inside/Outside
            if hitBack > NUM_SAMPLE_DIRECTIONS * 0.5:
                minDistance = -minDistance

            # 8. Handle Non-Closed Meshes (Boundary Smoothing)
            if minDistance < voxel_size_scalar and hitBack > 0.95 * hit:
                minDistance = -abs(minDistance)

            # 9. Store Result
            OutData[X][Y][Z] = minDistance
```

### Edge Cases and Pitfalls
*   **Non-Closed Meshes:** Holes in the mesh cause ambiguity in inside/outside detection. The algorithm uses a back-face hit counter ratio to distinguish interior points [S2, unofficial].
*   **Boundary Artifacts:** Points near the surface of non-closed meshes may be incorrectly classified. The condition `minDistance < voxelSize && hitBack > 0.95 * hit` forces these to be inside to smooth the border [S2, unofficial].
*   **Grid Bounds:** Without proper transformation (scaling/offset), the mesh may extend out of the grid bounds, causing parts of the object to be cut off [S1, unofficial].
*   **Precision:** Half precision (16-bit) is preferable for memory but may not be supported due to lack of SPIR-V/Vulkan extensions for 16-bit atomics on some drivers [S1, unofficial].
*   **Performance:** The method has quadratic time complexity with respect to the number of voxels and triangles [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Quadratic $O(V \cdot T)$, where $V$ is the number of voxels and $T$ is the number of triangles. Increasing either results in significantly longer generation times [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of voxels. Each voxel stores one 32-bit float [S1, unofficial].
*   **Measured Performance:**
    *   On CPU: A 4k triangle zipped bunny mesh with 8-voxel resolution (10x10x8 grid) and 1200 rays per voxel takes approximately 30 seconds [S2, unofficial].
    *   On CPU: A higher resolution (41x40x32 grid) takes several hours due to sequential processing [S2, unofficial].
    *   On GPU (with Jump Flooding Algorithm): Rapid generation of under a second on meshes with over 14K triangles [S1, unofficial]. Note: The brute-force method itself is the precursor to the JFA optimization; the brute-force step alone on GPU is still expensive but parallelizable [S1, unofficial].
*   **Strengths:**
    *   Intuitive for non-closed meshes compared to feature-based algorithms [S2, unofficial].
    *   Produces approximate signed distances for dense grids [S1, unofficial].
    *   Embarrassingly parallel, suitable for GPU compute shaders [S1, unofficial].
*   **Limitations:**
    *   Extremely slow for high-resolution grids on CPU [S2, unofficial].
    *   Does not scale well with high triangle counts without acceleration structures (like BVH/KD-Tree) which are not part of the naive brute-force definition [S1, unofficial].
*   **When to Use:** When exact SDF values are needed for a dense grid and the mesh is not too large, or as a preprocessing step for optimization algorithms like Jump Flooding [S1, S2, unofficial].
*   **When Not to Use:** For high-resolution grids on CPU, or when acceleration structures are unavailable [S1, S2, unofficial].

## Background
*   **Origin:** The method is described as a "naïve implementation" by Payne & Toga (1992), who used a 3D voxel grid to store precomputed mesh distances [S1, unofficial].
*   **Development:** The approach has been implemented in various contexts, including Vulkan compute shaders for real-time applications [S1, unofficial] and CPU-based tools for game development [S2, unofficial]. It is often compared to Christer Ericson's point-and-triangle-feature algorithm, with brute-force ray tracing chosen for its robustness with non-closed meshes despite being slower [S2, unofficial].
*   **Usage:** Used in custom C++ engines for distance field rendering, mesh deformation, and as a base for more efficient SDF generation techniques like Jump Flooding [S1, unofficial].

## Sources
[S1] Generating Signed Distance Fields from Triangle Meshes using Vulkan Compute, https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
[S2] 有符号距离场原理及实现 - BimAnt, https://bimant.com/blog/signed-distance-field-implementation/, fetched 2026-11-05 (unofficial)
