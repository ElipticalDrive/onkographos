# Object-Order Empty Space Skipping

Also called: Block min-max culling, Front-to-back ray-casting with bounding box culling, GPU-based Ray-Casting with Object-Order Empty Space Skipping

## Overview
Object-Order Empty Space Skipping is a volume rendering optimization technique that reduces the number of volume samples by culling transparent or irrelevant regions before raycasting begins [S1][S2, unofficial]. It differs from its siblings by performing culling during the rasterization setup phase using precomputed block statistics and bounding geometry, rather than relying solely on hierarchical tree traversal or dynamic shader termination [S1][S2, unofficial]. Unlike [Early Shader Termination](969-early-shader-termination.md), which stops rays dynamically during compositing, this method computes ray depth ranges per frame via rasterization to skip large inactive regions upfront [S1]. Unlike [Rasterizing Bounding Geometry for Empty Space Skipping](5141-rasterizing-bounding-geometry-for-empty-space-skipping.md), it explicitly maintains min-max values for regular block subdivisions to drive the culling logic [S1].

## How it works
The method combines object-order skipping (via block min-max values) with image-order skipping (per-sample checks) to accelerate front-to-back ray casting [S1].

**Inputs and Outputs:**
- Input: Volume texture $V$, isovalue $T$, camera position $c$, screen coordinates $(x, y)$, block size $B$ (e.g., $4^3$ or $8^3$ voxels) [S1].
- Output: Rendered image with rays skipping inactive regions [S1].

**Data Structures:**
1. **Volume Texture:** 3D texture storing voxel values [S1].
2. **Min-Max Block Structure:** A secondary structure storing the minimum and maximum values for each block in the regular subdivision of the volume [S1].
3. **Bounding Geometry:** Explicit geometry formed by the faces of active blocks that are adjacent to inactive blocks [S1].

**Steps:**
1. **Initialization (Pre-computation):** Subdivide the volume into blocks of size $B \times B \times B$ [S1]. Compute and store the minimum and maximum voxel values for each block in the Min-Max Block Structure [S1]. Identify active blocks where the maximum value meets the isovalue criterion [S1]. Generate the bounding geometry by creating faces for active blocks adjacent to inactive blocks [S1].
2. **Per-Frame Setup (Object-Order Skipping):** Compute ray direction $\mathbf{d}(x, y)$ from camera position $c$:
   $$ \mathbf{p}(t, x, y) = c + t \mathbf{d}(x, y) $$
   Determine the initial ray depth range $[t_{\text{start}}(x, y), t_{\text{exit}}(x, y)]$ by rasterizing the bounding geometry [S1]. Render front faces with a depth test retaining the closest intersection (e.g., `GL_LESS`) to obtain $t_{\text{start}}(x, y)$ [S1]. Render back faces with a depth test retaining the farthest intersection (e.g., `GL_GREATER`) to obtain $t_{\text{exit}}(x, y)$ [S1].
3. **Ray Casting Loop (Image-Order Skipping):** For each pixel, cast a ray in front-to-back order within $[t_{\text{start}}(x, y), t_{\text{exit}}(x, y)]$ [S1]. At each sample, compute the block index using integer division:
   $$ u_{\text{block}} = \lfloor u_{\text{vol}} / B \rfloor $$
   where $u_{\text{vol}}$ is the coordinate in the volume texture and $B$ is the block size [G]. Retrieve the block's min-max values [S1]. If the block is inactive (e.g., max value below isovalue), skip the sample [S1]. If active, perform standard ray casting (texture fetch, compositing) [S1]. Terminate the ray upon isosurface intersection or volume exit [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(x, y, z):
    return (x, y, z)

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0: return vec3(0, 0, 0)
    return vec3(v[0]/mag, v[1]/mag, v[2]/mag)

def compute_ray_direction(camera_pos, screen_x, screen_y, width, height, fov):
    u = (2.0 * screen_x / width - 1.0) * math.tan(fov / 2.0) * (width / height)
    v = (1.0 - 2.0 * screen_y / height) * math.tan(fov / 2.0)
    return normalize(vec3(u, v, -1.0))

def ray_box_intersect(ray_origin, ray_dir, box_min, box_max):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if ray_dir[i] == 0:
            if ray_origin[i] < box_min[i] or ray_origin[i] > box_max[i]:
                return float('inf'), float('-inf')
        else:
            t1 = (box_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (box_max[i] - ray_origin[i]) / ray_dir[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    if t_min > t_max: return float('inf'), float('-inf')
    return t_min, t_max

def sample_volume(volume, pos):
    # Standard 3D texture fetch
    return volume[pos], 0.5

def composite(color, opacity):
    # Front-to-back compositing
    return color, opacity

def object_order_skip(volume, min_max_blocks, camera_pos, width, height, block_size, isovalue, step_size, volume_bounds):
    for y in range(height):
        for x in range(width):
            ray_dir = compute_ray_direction(camera_pos, x, y, width, height, fov=60.0)
            ray_origin = camera_pos
            # Object-order skip: compute depth range via bounding geometry rasterization
            # (In GPU implementation, this is done by rendering active block faces to an offscreen buffer)
            t_start, t_exit = ray_box_intersect(ray_origin, ray_dir, volume_bounds.min, volume_bounds.max)
            t = t_start
            while t < t_exit:
                vol_pos = vec3(ray_origin[0] + t * ray_dir[0],
                               ray_origin[1] + t * ray_dir[1],
                               ray_origin[2] + t * ray_dir[2])
                block_idx = tuple(int(p // block_size) for p in vol_pos)
                block_min, block_max = min_max_blocks.get(block_idx, (0.0, 0.0))
                if block_max < isovalue:
                    # Image-order skip: block is inactive
                    t += step_size
                    continue
                # Sample active block
                color, opacity = sample_volume(volume, vol_pos)
                color, opacity = composite(color, opacity)
                if opacity >= 0.99:
                    break
                t += step_size
```

**Parameters:**
- Block size $B$: Typically $4^3$ or $8^3$ voxels per block [S1].
- Isovalue $T$: Determines active blocks [S1].

**Edge Cases and Pitfalls:**
- **Enclosed Inactive Blocks:** Inactive blocks enclosed by active blocks are not excluded from the search range $[t_{\text{start}}, t_{\text{exit}}]$ by the bounding geometry [S1]. Samples in these blocks are skipped on a per-sample basis early in the ray-casting loop [S1].
- **Isovalue Changes:** When the isovalue changes, the active status of blocks must be recomputed, and the bounding geometry updated [S1].

## Subtopics

### [Early Shader Termination](969-early-shader-termination.md)
Early Shader Termination is an optimization technique that discards the execution of complex decoding shaders for fragments likely to represent empty space by using an early z-test in a two-pass rendering approach. It builds on [Object-Order Empty Space Skipping](865-object-order-empty-space-skipping.md), which stores volume data in a 3D texture and drives a fragment program to cast rays [G]. By pre-testing for empty regions, it avoids the overhead of complex shaders and texture indirections in large empty areas, resulting in a considerable speed-up for numerical simulation results with frequent empty regions.

### [Rasterizing Bounding Geometry for Empty Space Skipping](5141-rasterizing-bounding-geometry-for-empty-space-skipping.md)
Rasterizing Bounding Geometry for Empty Space Skipping is a volume rendering optimization technique that uses hardware-accelerated rasterization to determine the start and end positions for ray marching, thereby skipping empty space. It solves the problem of expensive tree traversal on the GPU by replacing hierarchical data structure lookups with fragment shader depth testing. It sets itself apart from [Min-Max Block Culling](8368-min-max-block-culling.md) by using explicit geometric primitives (quads/boxes) and depth buffers rather than scalar min-max values, and from [Early Shader Termination](969-early-shader-termination.md) by performing culling in a dedicated geometry pass rather than within the ray-marching loop.

### [Min-Max Block Culling](8368-min-max-block-culling.md)
Min-Max Block Culling is an object-order empty space skipping technique that reduces the number of volume samples by culling transparent or irrelevant regions before raycasting begins. It differs from its siblings by performing culling during the rasterization setup phase using precomputed block statistics, rather than during ray traversal or via bounding geometry rasterization. Unlike [Early Shader Termination](969-early-shader-termination.md), which stops rays dynamically during compositing, this method prevents rays from entering empty blocks entirely. Unlike [Rasterizing Bounding Geometry for Empty Space Skipping](5141-rasterizing-bounding-geometry-for-empty-space-skipping.md), it relies on scalar block bounds rather than polygonal approximations.

### Overlapped Min-Max Block
A data structure for empty-space skipping in pre-integrated volume rendering [S3]. It modifies the region covered by each block so that each block covers some region of which thickness is at least the sampling distance [S3]. By overlapping the region of each block, a line segment formed by two sampling points can be tested for transparency using only one block, avoiding the overhead of determining which of multiple intersecting blocks are transparent [S3]. Each block covers a region of thickness at least the sampling distance, creating overlaps between adjacent blocks [S3]. To skip a line segment formed by two sampling points, test only the single block that contains the line segment (or overlaps it sufficiently) to determine if it is transparent [S3]. If the block is transparent, skip the sampling process for that segment [S3]. Unlike previous methods where a line segment may intersect at most three blocks and requires testing all intersecting blocks (creating overhead to determine cases like Fig. 1a vs 1b), this method tests only one block due to the overlapping region design [S3].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The method reduces overhead by skipping most empty space with no cost using modified ray segments $[t_{\text{start}}, t_{\text{exit}}]$ [S1]. Only a small number of samples require per-sample skipping, which is accelerated via an adaptive sampling strategy [S1].
- **Strengths:** Reduces the number of volume samples significantly for sparse volumes [S1].
- **Limitations:** Inactive blocks enclosed by active blocks are not excluded from the search range, leading to per-sample checks [S1].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
Object-Order Empty Space Skipping was introduced in the context of GPU-based ray-casting for real-time volume rendering [S1]. It builds on the idea of using block min-max values to cull inactive regions, reducing the overhead of empty space skipping [S1]. The method has been used in various implementations of real-time volume rendering, particularly for isosurface rendering [S1].

## Sources
[S1] Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S2] implement volume rendering with object order empty space skipping, https://www.stackoverflow.com/questions/12216008, fetched 2026-10-27 (unofficial)
[S3] Efficient Interactive Pre-integrated Volume Rendering, https://doi.org/10.1007/11428862_118, fetched 2026-10-26
