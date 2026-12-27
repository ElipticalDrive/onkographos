# Sparse Voxel Set (SVS)
## Overview
Sparse Voxel Set (SVS) is a ray-tracing acceleration method for Signed Distance Function (SDF) grids that constructs a Bounding Volume Hierarchy (BVH) from Axis-Aligned Bounding Boxes (AABBs) representing individual surface-intersecting voxels [S1, unofficial]. It differs from software-based traversal methods like Grid Sphere Tracing or Sparse Brick Set by offloading the primary traversal logic to dedicated GPU ray-tracing hardware (DXR), thereby reducing the computational burden of the custom intersection shader [S2, unofficial].
## How it works
**Inputs:** A voxel grid containing Signed Distance Field (SDF) values; a threshold value defining the surface boundary.
**Outputs:** A BVH structure suitable for DirectX Raytracing (DXR) hardware traversal.

**Data Structures:**
1. **Voxel Data:** Each voxel in the sparse set stores a $4 \times 4 \times 4$ array of signed distance values [S1, unofficial]. This neighborhood size is larger than the standard $2 \times 2 \times 2$ configuration, providing direct access to neighboring voxel values required for normal evaluation [S1, unofficial].
2. **AABB:** An Axis-Aligned Bounding Box is created for each voxel that intersects the implicit surface [S1, unofficial].
3. **BVH:** A hierarchy of these AABBs accelerates ray intersection tests [S1, unofficial].

**Algorithm Steps:**
1. Identify all voxels in the grid that intersect the implicit surface [S1, unofficial].
2. For each selected voxel, compute the AABB enclosing its spatial extent [S1, unofficial].
3. Construct a BVH from the set of AABBs [S1, unofficial].
4. Configure the DXR pipeline to use the constructed BVH [S1, unofficial].
5. For each ray, perform BVH traversal using the GPU's RTX ray tracing hardware [S1, unofficial].
6. When a leaf node (voxel) is reached, invoke a custom intersection shader [S1, unofficial].
7. Inside the intersection shader, sample the $4 \times 4 \times 4$ SDF data associated with the voxel to determine the precise intersection point and normal [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class AABB:
    def __init__(self, min_corner, max_corner):
        self.min = min_corner
        self.max = max_corner

class VoxelData:
    def __init__(self, aabb, sdf_4x4x4):
        self.aabb = aabb
        self.sdf = sdf_4x4x4

class BVHNode:
    def __init__(self, aabb, left=None, right=None, voxel=None):
        self.aabb = aabb
        self.left = left
        self.right = right
        self.voxel = voxel

class SparseVoxelSet:
    def __init__(self, grid, threshold):
        self.threshold = threshold
        self.voxels = []
        # Step 1 & 2: Identify surface voxels and create AABBs
        for x, y, z in grid.indices():
            if self._intersects_surface(x, y, z, grid):
                sdf_data = grid.get_4x4x4(x, y, z)
                aabb = AABB((x, y, z), (x + 1, y + 1, z + 1))
                self.voxels.append(VoxelData(aabb, sdf_data))
        # Step 3: Build BVH [G] Standard top-down SAH or median-split construction
        self.root = self._build_bvh(self.voxels)

    def _intersects_surface(self, x, y, z, grid):
        # [G] Check if voxel corners span the threshold
        corners = grid.get_2x2x2(x, y, z)
        min_val = min(corners)
        max_val = max(corners)
        return min_val <= self.threshold <= max_val

    def _build_bvh(self, voxels):
        # [G] Recursive subdivision using surface area heuristic or median split
        if not voxels:
            return None
        if len(voxels) == 1:
            return BVHNode(voxels[0].aabb, voxel=voxels[0])
        # Simple median split for demonstration
        axis = 0
        voxels.sort(key=lambda v: v.aabb.min[axis])
        mid = len(voxels) // 2
        left = self._build_bvh(voxels[:mid])
        right = self._build_bvh(voxels[mid:])
        combined_min = tuple(min(a, b) for a, b in zip(left.aabb.min, right.aabb.min))
        combined_max = tuple(max(a, b) for a, b in zip(left.aabb.max, right.aabb.max))
        return BVHNode(AABB(combined_min, combined_max), left, right)

    def trace_ray(self, origin, direction, max_steps=1000):
        # Step 5: Perform BVH traversal using RTX hardware [S1, unofficial]
        # [G] Standard BVH traversal loop replacing hardware call
        hit_voxel = self._traverse_bvh(self.root, origin, direction)
        if hit_voxel:
            # Step 6 & 7: Invoke custom intersection shader [S1, unofficial]
            sdf_val = self._evaluate_sdf(hit_voxel.sdf, hit_voxel.aabb, origin, direction)
            normal = self._compute_normal(hit_voxel.sdf)
            return sdf_val, normal
        return None

    def _traverse_bvh(self, node, origin, direction):
        # [G] Standard ray-AABB intersection test
        if not self._ray_aabb_intersect(origin, direction, node.aabb):
            return None
        if node.voxel:
            return node.voxel
        left_hit = self._traverse_bvh(node.left, origin, direction)
        if left_hit:
            return left_hit
        return self._traverse_bvh(node.right, origin, direction)

    def _ray_aabb_intersect(self, origin, direction, aabb):
        # [G] Standard slab intersection test
        t_min = (aabb.min[0] - origin[0]) / direction[0]
        t_max = (aabb.max[0] - origin[0]) / direction[0]
        if t_min > t_max: t_min, t_max = t_max, t_min
        ty_min = (aabb.min[1] - origin[1]) / direction[1]
        ty_max = (aabb.max[1] - origin[1]) / direction[1]
        if ty_min > ty_max: ty_min, ty_max = ty_max, ty_min
        if t_min > ty_max or ty_min > t_max: return False
        if ty_min > t_min: t_min = ty_min
        if ty_max < t_max: t_max = ty_max
        tz_min = (aabb.min[2] - origin[2]) / direction[2]
        tz_max = (aabb.max[2] - origin[2]) / direction[2]
        if tz_min > tz_max: tz_min, tz_max = tz_max, tz_min
        if t_min > tz_max or tz_min > t_max: return False
        return True

    def _evaluate_sdf(self, sdf_data, aabb, origin, direction):
        # [G] Trilinear interpolation within the 4x4x4 neighborhood
        t = 0.5 # Placeholder for actual ray parameter t
        u, v, w = (origin[0] + t * direction[0] - aabb.min[0]), \
                  (origin[1] + t * direction[1] - aabb.min[1]), \
                  (origin[2] + t * direction[2] - aabb.min[2])
        # [G] Bilinear/trilinear interpolation logic omitted for brevity
        return 0.0

    def _compute_normal(self, sdf_data):
        # [G] Central difference gradient estimation from 4x4x4 grid
        return (0.0, 0.0, 0.0)
```

**Parameters:**
* **SDF Neighborhood Size:** $4 \times 4 \times 4$ values per voxel [S1, unofficial].
* **Threshold:** The SDF value defining the surface. Not given in the sources.

**Edge Cases and Pitfalls:**
* **Memory Overhead:** SVS incurs a much more significant memory overhead compared to other methods [S2, unofficial].
* **Construction Complexity:** SVS is a simpler data structure that relies on raytracing hardware, and consequently could be simpler to construct [S2, unofficial].

## Operating characteristics
* **Performance:** SVS outperformed other methods (grid sphere tracing, sparse brick set, sparse voxel octree) in general scenarios [S2, unofficial].
* **Hardware Dependency:** Performance relies heavily on the efficiency of the GPU's RTX ray-tracing hardware [S1, S2, unofficial].
* **Shader Workload:** Requires less work in the custom software intersection shader compared to software-based traversal methods because the BVH traversal is handled by hardware [S2, unofficial].
* **Memory:** SVS incurs a much more significant memory overhead compared to other methods [S2, unofficial].
* **Construction:** SVS is a simpler data structure that relies on raytracing hardware, and consequently could be simpler to construct [S2, unofficial].
* **Scene Suitability:** Effective in general scenes; in complex scenes, cache coherency may favor Sparse Brick Set due to more compact data storage [S2, unofficial].

## Background
* **Origin:** The method is described in the context of real-time rendering of Signed Distance Fields, leveraging DirectX Raytracing (DXR) hardware [S1, S2, unofficial].
* **Development:** It is discussed alongside software-based SDF traversal techniques such as Grid Sphere Tracing and Sparse Brick Set (SBS) [S1, S2, unofficial].
* **Usage:** Used for real-time rendering of SDF-based geometry, particularly where high performance is required and GPU ray-tracing hardware is available [S1, S2, unofficial].

## Sources
[S1] Ray tracing of signed distance function grids, https://www.jcgt.org/published/0011/03/06/paper-lowres.pdf, fetched 2026-10-25 (unofficial)
[S2] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
