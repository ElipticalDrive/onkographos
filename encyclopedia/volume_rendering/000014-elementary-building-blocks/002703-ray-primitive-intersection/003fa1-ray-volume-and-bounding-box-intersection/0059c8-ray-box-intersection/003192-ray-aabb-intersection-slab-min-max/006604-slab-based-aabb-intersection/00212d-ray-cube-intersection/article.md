# Ray-Cube Intersection

Also called: CubeCast, Kay & Kajiya slab method, Ray-Cube Slab Intersection, Ray-Unit Cube Intersection, RayCubeSlabsIntersection, Slab Method for Path Length

## Overview
Ray-Cube Intersection calculates the entry and exit points of a ray against a cube (typically a unit cube or a voxel brick) to determine the path length through the volume or to sample texture coordinates on the cube's surface [S1, S3, S6, unofficial]. It builds on [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md) by applying the slab method specifically to cubes, explicitly resolving the intersection geometry (entry/exit faces and points) required for cube map sampling or in-brick traversal setup [S2, S3, unofficial]. Unlike general AABB intersection which only returns a boolean and interval, this method identifies the specific exit face for texture coordinate generation or precise boundary clamping [S2, S3, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o} = (o_x, o_y, o_z)$, ray direction $\mathbf{d} = (d_x, d_y, d_z)$, cube bounds $b_{min} = (x_{min}, y_{min}, z_{min})$ and $b_{max} = (x_{max}, y_{max}, z_{max})$ [S2, S4, S6, unofficial].
**Outputs:** Entry distance $t_{in}$, exit distance $t_{out}$, entry point $\mathbf{p}_{in}$, exit point $\mathbf{p}_{out}$, and optionally the entry/exit face indices [S2, S4, unofficial].

**Data Structures:**
- Ray: $\mathbf{o}$, $\mathbf{d}$.
- Cube Bounds: $b_{min}$, $b_{max}$.
- Reciprocal Direction: $\mathbf{r} = (1/d_x, 1/d_y, 1/d_z)$, computed with a guard for zero [G].

**Steps:**
1. **Precompute Reciprocals:** Calculate $\mathbf{r}_i = 1/d_i$ for $i \in \{x, y, z\}$. If $d_i = 0$, set $r_i$ to $\pm \infty$ or a sufficiently large value to ensure the subsequent min/max operations correctly ignore the unconstrained axis [G].
2. **Compute Slab Intersections:** For each axis $i$, calculate the intersection parameters with the min and max planes:
   $$ t_{i,1} = (b_{min,i} - o_i) \cdot r_i $$
   $$ t_{i,2} = (b_{max,i} - o_i) \cdot r_i $$
3. **Order Slab Intersections:** Ensure $t_{i,1} \le t_{i,2}$ by swapping if necessary. This standardizes the interval $[t_{i,1}, t_{i,2}]$ for each axis [G].
4. **Determine Global Interval:**
   $$ t_{in} = \max_{i \in \{x,y,z\}} (t_{i,1}) $$
   $$ t_{out} = \min_{i \in \{x,y,z\}} (t_{i,2}) $$
5. **Check Intersection:** If $t_{in} > t_{out}$, the ray misses the cube [S1, S4, unofficial]. If $t_{out} < t_{in} + \epsilon$ (where $\epsilon$ is a small tolerance), the ray is tangent or misses [G].
6. **Resolve Entry/Exit Points:**
   - The entry point $\mathbf{p}_{in}$ lies on the face corresponding to the axis $k$ that produced $t_{in}$ [S2, unofficial].
   - The exit point $\mathbf{p}_{out}$ lies on the face corresponding to the axis $j$ that produced $t_{out}$ [S2, unofficial].
   - To identify the specific face, compare the components of the intersection parameter vector or use the sign of the direction vector to index into a face lookup table [S2, S3, unofficial].
7. **Texture Coordinates (Cube Map Context):** If the cube is a texture cube, compute UVW coordinates on the exit face. For an exit face on axis $i$, the texture coordinates are derived from the other two axes, often involving sign flips based on the direction of travel to maintain consistent orientation [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cube_intersect(o, d, bmin, bmax, epsilon=1e-6):
    inv_d = []
    for i in range(3):
        if abs(d[i]) < epsilon:
            if o[i] < bmin[i] or o[i] > bmax[i]:
                return False, None, None
            inv_d.append(float('inf'))
        else:
            inv_d.append(1.0 / d[i])

    t_min = -float('inf')
    t_max = float('inf')
    entry_axis = -1
    exit_axis = -1

    for i in range(3):
        t1 = (bmin[i] - o[i]) * inv_d[i]
        t2 = (bmax[i] - o[i]) * inv_d[i]
        
        if t1 > t2:
            t1, t2 = t2, t1
            
        if t1 > t_min:
            t_min = t1
            entry_axis = i
            
        if t2 < t_max:
            t_max = t2
            exit_axis = i

    if t_min > t_max:
        return False, None, None
        
    p_in = [o[i] + t_min * d[i] for i in range(3)]
    p_out = [o[i] + t_max * d[i] for i in range(3)]
        
    return True, t_min, t_max, p_in, p_out, entry_axis, exit_axis
```

**Parameters:**
- `epsilon`: Small value for numerical stability used to guard against division by zero and check for tangency [G].
- `padding`: Optional padding added to the cube side length for sampling purposes [S6, unofficial].

**Edge Cases:**
- **Ray Parallel to Axis:** If $d_i = 0$, the ray is parallel to the slabs perpendicular to axis $i$ [G]. The intersection calculation must check if the ray origin is within the slab bounds $[b_{min,i}, b_{max,i}]$ [S4, unofficial]. If outside, it's a miss. If inside, the slab imposes no constraint on $t_{min}$ or $t_{max}$ [G].
- **Ray Origin Inside Cube:** $t_{min}$ will be negative. The entry point is technically behind the ray origin. For volume rendering, the traversal usually starts at $t=0$ or the first positive intersection [G].
- **Tangent Ray:** If $t_{min} = t_{out}$, the ray grazes the cube. Depending on the application, this may be treated as a hit or a miss [G].

## Subtopics

### [Ray-Cube Intersection (Brick/Slab)](3620-ray-cube-intersection-brick-slab.md)
This method performs a Digital Differential Analyzer (DDA) traversal within a single $4 \times 4 \times 4$ voxel brick to locate the first solid voxel intersected by a ray. It solves the problem of primary hit resolution in hardware-accelerated voxel rendering, where a coarse bounding volume intersection identifies a candidate brick, but the exact first solid voxel must be determined to handle transparency and fringe cases correctly. Unlike [In-Brick DDA for Occlusion](3623-in-brick-dda-for-occlusion.md), which visits all solid voxels to determine shadowing, this method stops at the first valid hit. It builds on [Ray-Cube Intersection](2466-ray-cube-intersection.md) by refining the entry point into a specific voxel index and material check.

## Operating characteristics
- **Time Complexity:** $O(1)$, involving a fixed number of arithmetic operations per axis [G].
- **Memory Complexity:** $O(1)$, requiring only a few scalar variables [G].
- **Strengths:** Extremely fast, branchless implementation possible using vector operations (min/max), suitable for GPU acceleration and real-time rendering [G]. Provides exact analytical intersection points [G].
- **Limitations:** Only applies to axis-aligned cubes. Does not handle rotated or non-axis-aligned volumes directly [G].
- **When to Use:** When intersecting rays with voxel bricks, cube maps, or axis-aligned bounding volumes where the geometry is a cube [G].
- **When Not to Use:** For general AABBs that are not cubes (use [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md)), or for rotated volumes [G].

## Background
The slab method for ray-box intersection was introduced by Kay and Kajiya in 1986 [S1, unofficial]. It is a standard technique in ray tracing and volume rendering for efficiently determining ray-primitive intersections.

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
[S2] realazthat/landscapes, https://github.com/realazthat/landscapes, fetched 2026-10-26 (unofficial)
[S3] StarsX/FluidX12, https://github.com/StarsX/FluidX12, fetched 2026-10-26 (unofficial)
[S4] dotcamdev/VolumetricClouds, https://github.com/dotcamdev/VolumetricClouds, fetched 2026-10-26 (unofficial)
[S5] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
[S6] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
