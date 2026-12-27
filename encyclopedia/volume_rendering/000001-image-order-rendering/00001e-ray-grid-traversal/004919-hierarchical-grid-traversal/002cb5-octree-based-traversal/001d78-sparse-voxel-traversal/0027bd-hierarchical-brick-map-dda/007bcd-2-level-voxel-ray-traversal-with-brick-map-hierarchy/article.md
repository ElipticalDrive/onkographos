# 2-Level Voxel Ray Traversal with Brick Map Hierarchy

Also called: Brick Map Hierarchy, Coarse Grid DDA

## Overview
A GPU-accelerated ray traversal technique that uses a two-level sparse hierarchy—a coarse grid of indices pointing to a brick atlas of packed $8^3$ voxel blocks—to enable $O(1)$ empty space skipping at the coarse level and efficient traversal of dense voxel data [S1, unofficial]. It sets itself apart from its parent [Hierarchical Brick-Map DDA](4105-hierarchical-brick-map-dda.md) by fixing the brick size to a constant $8^3$ and using a flat atlas texture for storage, simplifying the traversal logic while maintaining sparsity benefits for sparse volumes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), coarse grid texture `u_coarseGrid` (size $\mathbf{S}_c$), brick atlas texture `u_brickAtlas` (size $\mathbf{S}_a$ in bricks), brick size $B=8$, max coarse steps $N_{max}$ [S1, unofficial].
*   **Outputs:** `HitResult` struct containing `hit` (bool), `pos` (vec3), `normal` (vec3), `color` (vec4), `distance` (float), `steps` (int) [S1, unofficial].

**Data Structures:**
1.  **Coarse Grid (`u_coarseGrid`):** A 3D texture of type `usampler3D` (unsigned integer). Dimensions $\mathbf{S}_c = (S_{cx}, S_{cy}, S_{cz})$. Each texel stores a 1-based brick index. Value `0` indicates an empty brick [S1, unofficial].
2.  **Brick Atlas (`u_brickAtlas`):** A 3D texture of type `sampler3D` (float RGBA). Dimensions $\mathbf{S}_a = (A_x, A_y, A_z)$ in bricks. Each brick contains $B^3 = 512$ voxels. The atlas is laid out such that brick index $k$ (1-based) maps to atlas position $(x, y, z)$ where:
    $$
    \begin{aligned}
    idx &= k - 1 \\
    x &= idx \pmod{A_x} \\
    y &= (idx / A_x) \pmod{A_y} \\
    z &= idx / (A_x A_y)
    \end{aligned}
    $$
    The voxel at local brick coordinates $(u,v,w)$ is located at atlas texel $(x \cdot B + u, y \cdot B + v, z \cdot B + w)$ [S1, unofficial].

**Algorithm Steps:**

1.  **World Bounds Intersection:**
    Compute world size $\mathbf{W} = \mathbf{S}_c \cdot B$. Intersect ray with AABB $[\mathbf{0}, \mathbf{W}]$ [S1, unofficial].
    Define safe direction $\mathbf{d}_{safe}$ to prevent division by zero:
    $$
    d_{safe,i} = \begin{cases} 
    \text{sgn}(d_i) \cdot 10^{-8} & \text{if } |d_i| < 10^{-8} \\
    d_i & \text{otherwise}
    \end{cases}
    $$
    Compute $t_{min} = (\mathbf{W}_{min} - \mathbf{o}) / \mathbf{d}_{safe}$ and $t_{max} = (\mathbf{W}_{max} - \mathbf{o}) / \mathbf{d}_{safe}$ [S1, unofficial].
    $t_{near} = \max(\min(t_{min,x}, t_{max,x}), \min(t_{min,y}, t_{max,y}), \min(t_{min,z}, t_{max,z}))$ [S1, unofficial].
    $t_{far} = \min(\max(t_{min,x}, t_{max,x}), \max(t_{min,y}, t_{max,y}), \max(t_{min,z}, t_{max,z}))$ [S1, unofficial].
    If $t_{near} > t_{far}$ or $t_{far} < 0$, return miss [S1, unofficial].
    Set $t_{start} = \max(0.0, t_{near}) + \epsilon$ (where $\epsilon = 0.001$) [S1, unofficial].
    Set $\mathbf{p}_{start} = \mathbf{o} + \mathbf{d} \cdot t_{start}$ [S1, unofficial].

2.  **Coarse Grid DDA Setup:**
    Compute coarse start position: $\mathbf{c}_{start} = \mathbf{p}_{start} / B$ [S1, unofficial].
    Initial coarse position: $\mathbf{c}_{pos} = \text{clamp}(\lfloor \mathbf{c}_{start} \rfloor, \mathbf{0}, \mathbf{S}_c - \mathbf{1})$ [S1, unofficial].
    Compute coarse step vector $\mathbf{s}_c = \text{sgn}(\mathbf{d}_{safe})$ [S1, unofficial].
    Compute coarse delta distance: $\mathbf{\Delta}_c = B / |\mathbf{d}_{safe}|$ [S1, unofficial].
    Compute coarse side distances:
    $$
    \mathbf{sd}_c = (\mathbf{s}_c \cdot (\mathbf{c}_{pos} - \mathbf{c}_{start}) + \mathbf{s}_c \cdot 0.5 + 0.5) \cdot \mathbf{\Delta}_c
    $$
    [S1, unofficial].

3.  **Coarse Grid Traversal Loop:**
    Iterate $i$ from $0$ to $\min(511, N_{max})$:
    a. Retrieve brick index $k = \text{texelFetch}(u\_coarseGrid, \mathbf{c}_{pos}, 0)$ [S1, unofficial].
    b. If $k > 0$, call `traceBrick(k, \mathbf{o}, \mathbf{d}, \mathbf{c}_{pos})`. If it returns a hit, return result [S1, unofficial].
    c. Determine axis to increment: find minimum component in $\mathbf{sd}_c$ [S1, unofficial].
       - If $sd_{c,x}$ is min: $\mathbf{sd}_c.x += \Delta_{c,x}$, $\mathbf{c}_{pos}.x += s_{c,x}$ [S1, unofficial].
       - Else if $sd_{c,y}$ is min: $\mathbf{sd}_c.y += \Delta_{c,y}$, $\mathbf{c}_{pos}.y += s_{c,y}$ [S1, unofficial].
       - Else: $\mathbf{sd}_c.z += \Delta_{c,z}$, $\mathbf{c}_{pos}.z += s_{c,z}$ [S1, unofficial].
    d. If $\mathbf{c}_{pos}$ is out of bounds $[0, \mathbf{S}_c - \mathbf{1}]$, break loop [S1, unofficial].

4.  **Brick Traversal (`traceBrick`):**
    Given brick index $k$ and coarse position $\mathbf{c}_{pos}$:
    a. Compute brick bounds: $\mathbf{b}_{min} = \mathbf{c}_{pos} \cdot B$, $\mathbf{b}_{max} = \mathbf{b}_{min} + B$.
    b. Intersect ray with brick AABB using $\mathbf{d}_{safe}$.
       $t_{min} = (\mathbf{b}_{min} - \mathbf{o}) / \mathbf{d}_{safe}$, $t_{max} = (\mathbf{b}_{max} - \mathbf{o}) / \mathbf{d}_{safe}$.
       $t_{near} = \max(\min(t_{min,x}, t_{max,x}), \dots)$, $t_{far} = \min(\max(t_{min,x}, t_{max,x}), \dots)$.
       If $t_{near} > t_{far}$ or $t_{far} < 0$, return false [S1, unofficial].
    c. Determine entry face `side` (0=X, 1=Y, 2=Z) by comparing $t_{min}$ components:
       If $t_{min,x} \ge t_{min,y}$ and $t_{min,x} \ge t_{min,z}$, side=0.
       Else if $t_{min,y} \ge t_{min,x}$ and $t_{min,y} \ge t_{min,z}$, side=1.
       Else side=2 [S1, unofficial].
    d. Set $t_{start} = \max(0.0, t_{near}) + \epsilon$.
       $\mathbf{p}_{start} = \mathbf{o} + \mathbf{d}_{safe} \cdot t_{start}$.
       $\mathbf{l}_{start} = \mathbf{p}_{start} - \mathbf{b}_{min}$.
       $\mathbf{m}_{pos} = \text{clamp}(\lfloor \mathbf{l}_{start} \rfloor, \mathbf{0}, B - \mathbf{1})$ [S1, unofficial].
    e. Compute brick DDA parameters:
       $\mathbf{s}_b = \text{sgn}(\mathbf{d}_{safe})$.
       $\mathbf{\Delta}_b = 1.0 / |\mathbf{d}_{safe}|$.
       $\mathbf{sd}_b = (\mathbf{s}_b \cdot (\mathbf{m}_{pos} - \mathbf{l}_{start}) + \mathbf{s}_b \cdot 0.5 + 0.5) \cdot \mathbf{\Delta}_b$ [S1, unofficial].
    f. Iterate $j$ from $0$ to $B \cdot 3 - 1$ (max 24):
       i. Get voxel $\mathbf{v} = \text{getVoxelFromBrick}(k, \mathbf{m}_{pos})$.
       ii. If $\mathbf{v}.a > 0$:
           - Set `result.hit = true`, `result.color = v`, `result.pos = \mathbf{b}_{min} + \mathbf{m}_{pos}`.
           - Compute normal based on `side` and $\mathbf{s}_b$.
           - Compute distance based on entry face and step direction.
           - Return true.
       iii. Perform DDA step on $\mathbf{sd}_b$ to increment $\mathbf{m}_{pos}$ and update `side` [S1, unofficial].
       iv. If $\mathbf{m}_{pos}$ out of bounds, break.
    g. Return false [S1, unofficial].

5.  **Voxel Lookup:**
    $\mathbf{a}_{pos} = \text{brickIndexToAtlasPos}(k)$.
    $\mathbf{t}_{pos} = \mathbf{a}_{pos} \cdot B + \mathbf{m}_{pos}$.
    Return `texelFetch(u_brickAtlas, \mathbf{t}_{pos}, 0)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_ray(origin, direction, coarse_grid, brick_atlas, coarse_size, atlas_size, max_steps):
    brick_size = 8
    epsilon = 0.001
    world_size = coarse_size * brick_size
    
    safe_dir = safe_ray_dir(direction)
    t_box = intersect_aabb(origin, direction, vec3(0.0), world_size, safe_dir)
    
    if t_box.x > t_box.y or t_box.y < 0.0:
        return HitResult(False, vec3(0.0), vec3(0.0), vec4(0.0), 0.0, 0)
        
    t_start = max(0.0, t_box.x) + epsilon
    pos_start = origin + direction * t_start
    
    coarse_start = pos_start / brick_size
    coarse_pos = clamp(floor(coarse_start), vec3(0), coarse_size - 1)
    step_c = sgn(safe_dir)
    delta_c = brick_size / abs(safe_dir)
    side_dist_c = (step_c * (coarse_pos - coarse_start) + step_c * 0.5 + 0.5) * delta_c
    
    for i in range(min(512, max_steps)):
        brick_idx = get_brick_index(coarse_pos, coarse_grid)
        
        if brick_idx > 0:
            hit = trace_brick(brick_idx, origin, direction, coarse_pos, brick_size, brick_atlas, atlas_size)
            if hit.hit:
                hit.steps = i + 1
                return hit
        
        # DDA Step
        if side_dist_c.x < side_dist_c.y:
            if side_dist_c.x < side_dist_c.z:
                side_dist_c.x += delta_c.x
                coarse_pos.x += step_c.x
            else:
                side_dist_c.z += delta_c.z
                coarse_pos.z += step_c.z
        else:
            if side_dist_c.y < side_dist_c.z:
                side_dist_c.y += delta_c.y
                coarse_pos.y += step_c.y
            else:
                side_dist_c.z += delta_c.z
                coarse_pos.z += step_c.z
                
        if not (0 <= coarse_pos.x < coarse_size.x and 0 <= coarse_pos.y < coarse_size.y and 0 <= coarse_pos.z < coarse_size.z):
            break
            
    return HitResult(False, vec3(0.0), vec3(0.0), vec4(0.0), 0.0, 0)

def trace_brick(brick_idx, origin, direction, coarse_pos, brick_size, brick_atlas, atlas_size):
    epsilon = 0.001
    safe_dir = safe_ray_dir(direction)
    
    b_min = coarse_pos * brick_size
    b_max = b_min + brick_size
    
    t_near, t_far = intersect_aabb(origin, direction, b_min, b_max, safe_dir)
    
    if t_near > t_far or t_far < 0.0:
        return HitResult(False, vec3(0.0), vec3(0.0), vec4(0.0), 0.0, 0)
        
    t_min_x = (b_min.x - origin.x) / safe_dir.x
    t_min_y = (b_min.y - origin.y) / safe_dir.y
    t_min_z = (b_min.z - origin.z) / safe_dir.z
    t_max_x = (b_max.x - origin.x) / safe_dir.x
    t_max_y = (b_max.y - origin.y) / safe_dir.y
    t_max_z = (b_max.z - origin.z) / safe_dir.z
    
    t1_x = min(t_min_x, t_max_x)
    t1_y = min(t_min_y, t_max_y)
    t1_z = min(t_min_z, t_max_z)
    
    side = 0
    if t1_x >= t1_y and t1_x >= t1_z:
        side = 0
    elif t1_y >= t1_x and t1_y >= t1_z:
        side = 1
    else:
        side = 2
        
    t_start = max(0.0, t_near) + epsilon
    pos_start = origin + safe_dir * t_start
    local_start = pos_start - b_min
    map_pos = clamp(floor(local_start), vec3(0), brick_size - 1)
    
    step_b = sgn(safe_dir)
    delta_b = 1.0 / abs(safe_dir)
    side_dist_b = (step_b * (map_pos - local_start) + step_b * 0.5 + 0.5) * delta_b
    
    for j in range(brick_size * 3):
        voxel = get_voxel(brick_idx, map_pos, brick_atlas, atlas_size, brick_size)
        
        if voxel.a > 0.0:
            normal = vec3(0.0)
            if side == 0: normal = vec3(-step_b.x, 0.0, 0.0)
            elif side == 1: normal = vec3(0.0, -step_b.y, 0.0)
            else: normal = vec3(0.0, 0.0, -step_b.z)
            
            hit_pos = b_min + map_pos
            dist = length(hit_pos - origin)
            
            return HitResult(True, hit_pos, normal, voxel, dist, 0)
            
        # DDA Step
        if side_dist_b.x < side_dist_b.y:
            if side_dist_b.x < side_dist_b.z:
                side_dist_b.x += delta_b.x
                map_pos.x += step_b.x
                side = 0
            else:
                side_dist_b.z += delta_b.z
                map_pos.z += step_b.z
                side = 2
        else:
            if side_dist_b.y < side_dist_b.z:
                side_dist_b.y += delta_b.y
                map_pos.y += step_b.y
                side = 1
            else:
                side_dist_b.z += delta_b.z
                map_pos.z += step_b.z
                side = 2
                
        if not (0 <= map_pos.x < brick_size and 0 <= map_pos.y < brick_size and 0 <= map_pos.z < brick_size):
            break
            
    return HitResult(False, vec3(0.0), vec3(0.0), vec4(0.0), 0.0, 0)

def safe_ray_dir(dir):
    sx = 1e-8 if dir.x >= 0.0 else -1e-8
    sy = 1e-8 if dir.y >= 0.0 else -1e-8
    sz = 1e-8 if dir.z >= 0.0 else -1e-8
    return vec3(
        sx if abs(dir.x) < 1e-8 else dir.x,
        sy if abs(dir.y) < 1e-8 else dir.y,
        sz if abs(dir.z) < 1e-8 else dir.z
    )

def intersect_aabb(origin, dir, b_min, b_max, safe_dir):
    t_min = (b_min - origin) / safe_dir
    t_max = (b_max - origin) / safe_dir
    t1 = min(t_min, t_max)
    t2 = max(t_min, t_max)
    t_near = max(max(t1.x, t1.y), t1.z)
    t_far = min(min(t2.x, t2.y), t2.z)
    return vec2(t_near, t_far)

def get_brick_index(pos, coarse_grid):
    if not (0 <= pos.x < coarse_grid.size.x and 0 <= pos.y < coarse_grid.size.y and 0 <= pos.z < coarse_grid.size.z):
        return 0
    return coarse_grid.sample(pos).r

def get_voxel(brick_idx, map_pos, brick_atlas, atlas_size, brick_size):
    if brick_idx == 0: return vec4(0.0)
    idx = brick_idx - 1
    ax = idx % atlas_size.x
    ay = (idx // atlas_size.x) % atlas_size.y
    az = idx // (atlas_size.x * atlas_size.y)
    atlas_pos = vec3(ax, ay, az)
    texel_pos = atlas_pos * brick_size + map_pos
    return brick_atlas.sample(texel_pos)
```

**Parameters:**
*   `BRICK_SIZE`: Constant integer value 8. Defines the side length of each brick in voxels [S1, unofficial].
*   `u_coarseGridSize`: vec3 defining the dimensions of the coarse grid in bricks. Typical value example: 64³ [S1, unofficial].
*   `u_atlasSize`: vec3 defining the dimensions of the brick atlas in number of bricks. Typical value example: 32x32x32 bricks [S1, unofficial].
*   `u_maxSteps`: int limiting the maximum number of coarse grid cells traversed in the primary ray trace [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero ray direction components:** Cause division by zero in DDA. Handled by creating `safeDir`: if `abs(dir.axis) < 1e-8`, set `safeDir.axis` to `1e-8` or `-1e-8` based on the sign of the original `dir.axis` [S1, unofficial].
*   **Floating point precision at brick entry:** Can cause re-intersection or missed voxels. Handled by adding epsilon ($\epsilon = 0.001$) to `tStart` when entering a brick or the world [S1, unofficial].
*   **Brick index 0:** Reserved for empty space. Brick indices in the coarse grid are 1-based. When converting to atlas position, subtract 1 from the index [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of coarse cells traversed. Empty bricks are skipped in $O(1)$ [S1, unofficial].
*   **Memory Complexity:** $O(M)$ where $M$ is the number of occupied bricks. The coarse grid is fixed size ($S_c^3$), and the atlas grows with occupied bricks [S1, unofficial].
*   **Performance:** Efficient for sparse volumes (>99% empty) as it skips large empty regions. The fixed $8^3$ brick size balances granularity and overhead [S1, unofficial].
*   **Strengths:** Simple implementation, low memory overhead for sparse data, fast empty space skipping [S1, unofficial].
*   **Limitations:** Fixed brick size may not be optimal for all densities. Atlas management (packing bricks) can be complex if dynamic [S1, unofficial].
*   **When to use:** Sparse voxel volumes, real-time rendering on GPU [S1, unofficial].
*   **When not to use:** Dense volumes where most bricks are occupied (overhead of hierarchy may not pay off), or highly dynamic volumes requiring frequent atlas rebalancing [S1, unofficial].

## Background
Developed for the Voxel Ray Traversal Engine v2.1, a WebGL2 GPU-accelerated voxel renderer [S1, unofficial]. It is a specific implementation of hierarchical brick-map traversal, optimizing for GPU execution by using fixed-size bricks and a flat atlas texture [S1, unofficial].

## Sources
[S1] chris-redfield/voxel-engine-webgl2, https://github.com/chris-redfield/voxel-engine-webgl2, fetched 2026-11-05 (unofficial)
