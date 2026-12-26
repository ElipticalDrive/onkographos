# MultiDDA

Also called: 2-Level DDA (Brick Grid), BrickMap traversal, Coarse-to-Fine Traversal, Nested DDA for hierarchical grids, Outer/Inner DDA, Two-Level Sparse Voxel Grid Traversal, Two-level DDA with brickmap

## Overview
MultiDDA traces rays through a hierarchical voxel structure using nested DDA passes to find the nearest intersection [S1, unofficial]. It performs incremental DDA traversal over a 2-level hierarchical grid where the top grid contains bricks, and each brick contains an 8³ voxel sub-grid [S2, unofficial]. The method uses a coarse 'brick' grid (8x8x8 voxels per brick) to skip empty space faster than naive DDA by first traversing the brick grid, and only traversing individual voxels within occupied bricks [S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray origin $O$, ray direction $D$, inverse direction $D^{-1}$, brick grid dimensions $N_b \times N_b \times N_b$, brick size $B$ (typically $8 \times 8 \times 8$ voxels), voxel grid texture $T_v$, brick occupancy texture $T_b$ [S3, unofficial].
- Output: The index of the first occupied voxel along the ray, or 0 if the ray exits the grid without hitting occupied space [S3, unofficial].

**Data Structures:**
1. **Brick Grid ($T_b$):** A 3D texture (`Texture3D<uint> bricks : register(t1, space2)`) where each texel indicates if the corresponding $B \times B \times B$ brick is occupied [S3, unofficial].
2. **Voxel Grid ($T_v$):** A 3D texture storing the actual voxel data [S3, unofficial].

**Parameters:**
- $B$: Brick side length in voxels. Typical value: 8 [S3, unofficial].
- $N_b$: Side length of the brick grid in bricks [S3, unofficial].

**Algorithm Steps:**
1. Nudge the ray origin to the exact brick boundary if needed [S1, unofficial].
2. Set up outer DDA over the brick grid and step through cells [S1, unofficial].
3. Traverse brick grid using DDA similar to voxel grid. Loop $i$ from 0 to $3 \cdot N_b$. Check bounds. Check if brick is occupied: $T_b.Load(brick\_cell) > 0$ [S3, unofficial].
4. If brick is occupied, call `trace_brick(origin, dir, inv_dir, tdelta, brick_cell, voxel_mask)`. If `trace_brick` returns a voxel $> 0$, return it [S3, unofficial].
5. For each occupied cell, run inner DDA to walk the $8 \times 8 \times 8$ voxels [S1, unofficial].
6. Update brick traversal state: $axis\_mask = step(t_{next}, \min(t_{next}.yzx, t_{next}.zxy))$. $t_{next} += axis\_mask \cdot t_{delta}$. $brick\_cell += \text{int3}(axis\_mask) \cdot step\_dir$ [S3, unofficial].
7. Test TLAS instances with a bounding sphere check, then transform ray into local space for BLAS traversal [S1, unofficial].
8. Return the closest hit among all tests [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def __floordiv__(self, s): return Vec3(math.floor(self.x/s), math.floor(self.y/s), math.floor(self.z/s))
    def __getitem__(self, i): return (self.x, self.y, self.z)[i]
    def __setitem__(self, i, v): (self.x, self.y, self.z)[i] = v # Not used, kept for symmetry
    def min_axis(self):
        m = min(self.x, self.y, self.z)
        if self.x == m: return 0
        if self.y == m: return 1
        return 2

def step(a, b):
    """Returns 1.0 where a <= b, else 0.0 (component-wise for Vec3)"""
    return Vec3(1.0 if a.x <= b.x else 0.0, 1.0 if a.y <= b.y else 0.0, 1.0 if a.z <= b.z else 0.0)

def sign3(v):
    return Vec3(1 if v.x > 0 else (-1 if v.x < 0 else 0),
                1 if v.y > 0 else (-1 if v.y < 0 else 0),
                1 if v.z > 0 else (-1 if v.z < 0 else 0))

def multi_dda_traverse(ray_origin, ray_dir, brick_grid_ext, brick_size, voxel_texture, brick_texture):
    # 1. Initialize Outer DDA (Brick Level)
    inv_dir = Vec3(1.0/ray_dir.x, 1.0/ray_dir.y, 1.0/ray_dir.z)
    step_dir = sign3(ray_dir)
    
    # Initial brick cell
    brick_cell = Vec3(ray_origin.x // brick_size, ray_origin.y // brick_size, ray_origin.z // brick_size)
    
    # Distance to next brick boundary (Standard 3D DDA initialization [G])
    t_max = Vec3(brick_size * abs(ray_dir.x), brick_size * abs(ray_dir.y), brick_size * abs(ray_dir.z))
    t_tmax = Vec3(
        (step_dir.x - (ray_origin.x - math.floor(ray_origin.x))) * t_max.x if ray_dir.x != 0 else 0.0,
        (step_dir.y - (ray_origin.y - math.floor(ray_origin.y))) * t_max.y if ray_dir.y != 0 else 0.0,
        (step_dir.z - (ray_origin.z - math.floor(ray_origin.z))) * t_max.z if ray_dir.z != 0 else 0.0
    )
    
    max_iter = 3 * brick_grid_ext
    
    for i in range(max_iter):
        # Boundary check
        if brick_cell.x < 0 or brick_cell.x >= brick_grid_ext or \
           brick_cell.y < 0 or brick_cell.y >= brick_grid_ext or \
           brick_cell.z < 0 or brick_cell.z >= brick_grid_ext:
            return 0
            
        # Check brick occupancy
        brick_occupancy = brick_texture.load(brick_cell.x, brick_cell.y, brick_cell.z)
        
        if brick_occupancy > 0:
            # Inner traversal
            voxel_idx = trace_brick(ray_origin, ray_dir, brick_cell, brick_size, voxel_texture)
            if voxel_idx > 0:
                return voxel_idx
        
        # Advance Outer DDA
        min_t = t_tmax.min_axis()
        axis_mask = step(t_tmax, Vec3(t_tmax[min_t], t_tmax[min_t], t_tmax[min_t]))
        
        t_tmax = t_tmax + axis_mask * t_max
        brick_cell = brick_cell + Vec3(axis_mask.x, axis_mask.y, axis_mask.z) * step_dir
        
    return 0

def trace_brick(ray_origin, ray_dir, brick_cell, brick_size, voxel_texture):
    # Transform ray to local brick space
    origin_local = ray_origin - brick_cell * brick_size
    dir_local = ray_dir
    inv_dir_local = Vec3(1.0/dir_local.x, 1.0/dir_local.y, 1.0/dir_local.z)
    
    # Initial voxel cell within the brick
    voxel_cell = Vec3(origin_local.x // 1.0, origin_local.y // 1.0, origin_local.z // 1.0)
    
    # Clamp to brick bounds [0, brick_size-1]
    voxel_cell.x = max(0, min(voxel_cell.x, brick_size - 1))
    voxel_cell.y = max(0, min(voxel_cell.y, brick_size - 1))
    voxel_cell.z = max(0, min(voxel_cell.z, brick_size - 1))
    
    # Distance to next voxel boundary
    t_max_v = Vec3(abs(dir_local.x), abs(dir_local.y), abs(dir_local.z))
    t_tmax_v = Vec3(
        (sign3(dir_local).x - (origin_local.x - math.floor(origin_local.x))) * t_max_v.x if dir_local.x != 0 else 0.0,
        (sign3(dir_local).y - (origin_local.y - math.floor(origin_local.y))) * t_max_v.y if dir_local.y != 0 else 0.0,
        (sign3(dir_local).z - (origin_local.z - math.floor(origin_local.z))) * t_max_v.z if dir_local.z != 0 else 0.0
    )
    
    max_voxel_iter = 3 * brick_size
    
    for i in range(max_voxel_iter):
        # Boundary check within brick
        if voxel_cell.x < 0 or voxel_cell.x >= brick_size or \
           voxel_cell.y < 0 or voxel_cell.y >= brick_size or \
           voxel_cell.z < 0 or voxel_cell.z >= brick_size:
            return 0
            
        # Check voxel occupancy
        voxel_data = voxel_texture.load(voxel_cell.x, voxel_cell.y, voxel_cell.z)
        if voxel_data != 0:
            # Calculate global voxel index
            global_idx = voxel_cell.x + voxel_cell.y * brick_size + voxel_cell.z * brick_size * brick_size
            return global_idx
            
        # Advance Inner DDA
        min_t_v = t_tmax_v.min_axis()
        axis_mask_v = step(t_tmax_v, Vec3(t_tmax_v[min_t_v], t_tmax_v[min_t_v], t_tmax_v[min_t_v]))
        
        t_tmax_v = t_tmax_v + axis_mask_v * t_max_v
        voxel_cell = voxel_cell + Vec3(axis_mask_v.x, axis_mask_v.y, axis_mask_v.z) * sign3(dir_local)
        
    return 0
```

## Subtopics

### Rasterized Brick AABB Depth Buffer
A hybrid rendering technique where camera-facing brick faces are rasterized into a depth buffer to determine the ray origin for DDA, allowing it to skip empty space much faster than DDA alone [S3, unofficial]. It differs from standard MultiDDA by using rasterization to cull the initial traversal start point rather than relying solely on the brick grid traversal [S3, unofficial]. Choose this when rendering dynamic voxel grids where the overhead of regenerating quads is acceptable for the performance gain [S3, unofficial]. It improves performance in large scenes (e.g., sponza-1024-1 FPS +28.99%, sponza-1024-2 FPS +36.64%) but slows down significantly when looking along a surface inside a brick, as DDA must still perform full brick + voxel traversal [S3, unofficial]. Pitfall: Quads are regenerated every frame to support dynamic voxel grids, adding overhead [S3, unofficial].

### Per-ray hierarchical-DDA
A GPU parallelism strategy where one thread per input point walks the active voxels along its ray and writes via lock-free atomic accumulation [S4, unofficial]. It differs from MultiDDA by focusing on the compute dispatch pattern for updates (e.g., LiDAR-TSDF) rather than just rendering [S4, unofficial]. Choose this for volumetric fusion or update kernels where atomic writes are required [S4, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: Not given in the sources.
- Memory: Requires storage for the brick grid texture ($N_b^3$ texels) and the voxel grid texture ($N_{voxels}$ texels). The brick grid adds a small overhead but enables significant skipping [S2, unofficial].

**Measured Performance:**
- In sparse scenes (e.g., sponza-256-2), MultiDDA provides massive gains: FPS +184.93%, Walltime -82.73% compared to naive DDA [S3, unofficial].
- In dense scenes (e.g., sponza-256-1), the overhead of the two-level traversal results in minimal impact: FPS +0.04% [S3, unofficial].
- With Rasterized Brick AABB Depth Buffer, performance uplifts are observed in large scenes: sponza-1024-1 FPS +28.99%, sponza-1024-2 FPS +36.64% [S3, unofficial].

**Strengths and Limitations:**
- Strengths: Excellent performance in scenes with large empty spaces; simple implementation compared to octrees or BVHs for voxel data [S2, unofficial].
- Limitations: Poor performance with incoherent rays due to control-flow divergence when entering the inner traversal loop, as not all SIMD lanes hit a brick at the same time, causing them to stall for the duration of the inner loop [S2, unofficial]. Overhead may not provide gains if the brick grid is not selective enough (e.g., dense scenes or loose brick sizes when viewing from afar) [S3, unofficial].

**When to Use:**
- Use for real-time rendering of large, sparse voxel scenes where empty space skipping is critical.
- Do not use for dense scenes or when memory bandwidth is the primary bottleneck, as the additional texture lookups for the brick grid may not be justified.

## Background
MultiDDA was developed as part of voxel rendering experiments to improve upon naive DDA traversal [S2, unofficial]. It was implemented in the VoxelRT project [S2, unofficial]. The method gained further attention through devlogs by nelari, who benchmarked it against naive DDA and other acceleration structures [S3, unofficial]. It is a foundational technique for hierarchical voxel traversal, often serving as a precursor to more complex structures like eXtendedBrickMap (3-level grid) [S2, unofficial].

## Sources
[S1] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S2] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S3] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S4] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
