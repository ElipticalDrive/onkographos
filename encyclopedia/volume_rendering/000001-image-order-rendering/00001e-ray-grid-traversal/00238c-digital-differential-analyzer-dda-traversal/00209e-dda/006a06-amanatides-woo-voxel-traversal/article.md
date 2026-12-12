# Amanatides-Woo Voxel Traversal

Also called: Amanatides-Woo, Amanatides and Woo, Amanatides-Woo traversal, A Fast Voxel Traversal Algorithm for Ray Tracing, AW87, Voxel traversal by Amanatides and Woo

## Overview
The Amanatides-Woo algorithm is a fast, branch-minimal method for traversing a uniform 3D voxel grid along a ray, visiting every intersected cell in front-to-back order [S1, S11, S13, S19, unofficial]. It solves the problem of efficiently locating geometry in a dense grid without performing expensive per-voxel ray-AABB intersection tests, which are prone to missing thin cells or requiring arbitrary step sizes [S1, S37, unofficial]. Unlike naive ray marching, it computes exact boundary crossings using incremental updates, guaranteeing that the ray stops and tests a voxel index at exactly one of the x, y, or z dividing planes [S5, S80, unofficial]. It sets itself apart from its siblings by using a minimal number of floating-point operations (two comparisons and one addition per step) to determine the next cell, avoiding division in the main loop [S25][S45, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Ray origin $\vec{o} = (o_x, o_y, o_z)$, ray direction $\vec{d} = (d_x, d_y, d_z)$ (normalized or unnormalized), grid bounds $[\vec{min}, \vec{max}]$, and grid resolution $(N_x, N_y, N_z)$ or cell size $s$ [S35, S67, unofficial].
*   **Output:** A sequence of voxel indices $(i, j, k)$ visited by the ray, and optionally the parametric distance $t$ or world position of the first hit [S67, unofficial].

**Data Structures**
The algorithm maintains the following state variables for each axis $a \in \{x, y, z\}$:
1.  `voxel`: Integer coordinates $(i, j, k)$ of the current cell [S1, S11, unofficial].
2.  `step`: Direction of traversal along axis $a$, either $+1$ or $-1$ [S1, S13, unofficial].
3.  `tMax`: The parametric distance $t$ from the ray origin to the next grid boundary crossing along axis $a$ [S1, S11, unofficial].
4.  `tDelta`: The parametric distance required to traverse one full voxel cell along axis $a$ [S1, S11, unofficial].

**Numbered Steps**

1.  **Ray-AABB Intersection (Entry Point):**
    Determine if the ray intersects the grid's Axis-Aligned Bounding Box (AABB) [S59, unofficial]. Compute the entry parameter $t_{entry}$ by solving the slab intersection equations [S28, unofficial]. If the computed exit parameter $t_{exit}$ is less than $t_{entry}$, the ray misses the grid [S1, S28, unofficial]. If the ray origin is inside the grid, $t_{entry} = 0$ (or a small epsilon to avoid boundary errors) [S79, S92, unofficial]. Otherwise, $t_{entry} = t_{min}$ [S1, S28, unofficial].
    *Note:* If the ray direction component $d_a$ is zero, the ray is parallel to the axis [S7, unofficial]. In this case, the boundary check is skipped or handled by clamping $t_{exit}$ to infinity for that axis [S37, S95, unofficial].

2.  **Initialization:**
    *   **Voxel Index:** Calculate the starting voxel index containing the entry point. Let $\vec{p}_{entry} = \vec{o} + \vec{d} \cdot (t_{entry} + \epsilon)$, where $\epsilon$ is a small value (e.g., $10^{-9}$) to nudge the point inside the grid [S79, S92, unofficial].
        $$ i = \lfloor \frac{p_{entry,x} - min_x}{s_x} \rfloor, \quad j = \lfloor \frac{p_{entry,y} - min_y}{s_y} \rfloor, \quad k = \lfloor \frac{p_{entry,z} - min_z}{s_z} \rfloor $$
        Clamp indices to $[0, N_a - 1]$ [S79, S92, unofficial].
    *   **Step Direction:** Determine the direction of traversal for each axis based on the ray direction sign:
        $$ step_a = \begin{cases} 1 & \text{if } d_a > 0 \\ -1 & \text{if } d_a < 0 \\ 0 & \text{if } d_a = 0 \end{cases} $$
        [S4, S13, S44, unofficial].
    *   **T-Delta:** Calculate the parametric distance to cross one voxel cell. This is constant for the traversal:
        $$ tDelta_a = \frac{s_a}{|d_a|} $$
        If $d_a = 0$, set $tDelta_a = \infty$ [S37, S95, unofficial].
    *   **T-Max:** Calculate the parametric distance to the *next* grid boundary crossing. The first boundary is at the edge of the current voxel [S91, unofficial].
        $$ tMax_a = \frac{(voxel_a + \frac{1 + step_a}{2}) \cdot s_a + min_a - o_a}{d_a} $$
        This calculates the distance to the face of the current voxel in the direction of `step` [S1, S79, unofficial].

3.  **Traversal Loop:**
    Repeat until a hit is found or the ray exits the grid ($t > t_{exit}$):
    a.  **Check Occupancy:** Query the voxel at $(i, j, k)$ [S24, unofficial]. If occupied, return the hit information (index, normal, distance). The distance to the hit face is $t_{hit} = t_{entry} + tMax_{a_{prev}} - tDelta_{a_{prev}}$, where $a_{prev}$ is the axis stepped on in the previous iteration [S1, unofficial].
    b.  **Find Minimum Axis:** Identify the axis $a_{min}$ with the smallest $tMax$ value:
        $$ a_{min} = \arg \min_a (tMax_a) $$
    c.  **Step:** Increment the voxel index along $a_{min}$:
        $$ voxel_{a_{min}} \leftarrow voxel_{a_{min}} + step_{a_{min}} $$
    d.  **Update T-Max:** Add $tDelta_{a_{min}}$ to $tMax_{a_{min}}$:
        $$ tMax_{a_{min}} \leftarrow tMax_{a_{min}} + tDelta_{a_{min}} $$
    e.  **Boundary Check:** If $voxel_{a_{min}}$ is outside the grid bounds, terminate traversal [S1, S41, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def amanatides_woo_traversal(ray_origin, ray_dir, grid_min, grid_max, grid_res, grid_data):
    """
    ray_origin: (ox, oy, oz)
    ray_dir: (dx, dy, dz)
    grid_min: (xmin, ymin, zmin)
    grid_max: (xmax, ymax, zmax)
    grid_res: (nx, ny, nz)
    grid_data: 3D array or lookup function for voxel occupancy
    """
    # 1. Ray-AABB Intersection
    t_min = -float('inf')
    t_max = float('inf')
    
    for axis in range(3):
        if abs(ray_dir[axis]) < 1e-10: # Parallel to axis
            if ray_origin[axis] < grid_min[axis] or ray_origin[axis] > grid_max[axis]:
                return None # Miss
        else:
            t1 = (grid_min[axis] - ray_origin[axis]) / ray_dir[axis]
            t2 = (grid_max[axis] - ray_origin[axis]) / ray_dir[axis]
            t_entry = min(t1, t2)
            t_exit = max(t1, t2)
            t_min = max(t_min, t_entry)
            t_max = min(t_max, t_exit)
            
    if t_max < t_min:
        return None # Miss
        
    # Nudge entry point to avoid boundary errors
    epsilon = 1e-9
    entry_t = max(t_min, 0.0)
    entry_pos = [ray_origin[i] + ray_dir[i] * (entry_t + epsilon) for i in range(3)]
    
    # 2. Initialization
    # Cell size
    cell_size = [(grid_max[i] - grid_min[i]) / grid_res[i] for i in range(3)]
    
    # Current voxel index
    voxel = [int((entry_pos[i] - grid_min[i]) / cell_size[i]) for i in range(3)]
    
    # Step direction
    step = [1 if ray_dir[i] > 0 else -1 if ray_dir[i] < 0 else 0 for i in range(3)]
    
    # T-Delta (distance to cross one cell)
    t_delta = [cell_size[i] / abs(ray_dir[i]) if abs(ray_dir[i]) > 1e-10 else float('inf') for i in range(3)]
    
    # T-Max (distance to next boundary)
    t_max_val = [0.0, 0.0, 0.0]
    for i in range(3):
        if abs(ray_dir[i]) > 1e-10:
            # Boundary position in world space
            boundary_world = (voxel[i] + (1 if step[i] > 0 else 0)) * cell_size[i] + grid_min[i]
            t_max_val[i] = (boundary_world - entry_pos[i]) / ray_dir[i]
        else:
            t_max_val[i] = float('inf')
            
    # 3. Traversal Loop
    max_steps = grid_res[0] + grid_res[1] + grid_res[2] # Upper bound
    prev_axis = 0
    for _ in range(max_steps):
        # Check bounds
        if any(v < 0 or v >= grid_res[i] for i, v in enumerate(voxel)):
            break
            
        # Check occupancy
        if grid_data[voxel[0], voxel[1], voxel[2]]:
            # Return hit distance using the axis we just stepped on
            return voxel, entry_t + t_max_val[prev_axis] - t_delta[prev_axis]
        
        # Find axis with minimum t_max
        min_t = t_max_val[0]
        min_axis = 0
        if t_max_val[1] < min_t:
            min_t = t_max_val[1]
            min_axis = 1
        if t_max_val[2] < min_t:
            min_t = t_max_val[2]
            min_axis = 2
            
        # Step
        prev_axis = min_axis
        voxel[min_axis] += step[min_axis]
        t_max_val[min_axis] += t_delta[min_axis]
        
    return None # No hit found within grid
```

**Parameters and Edge Cases**
*   **Zero Direction Component:** If $d_a = 0$, the ray is parallel to the grid planes of that axis. $tDelta_a$ and $tMax_a$ should be set to infinity to prevent stepping on that axis [S37, S95, unofficial].
*   **Precision:** Floating-point errors can cause the ray to skip voxels or visit them twice. Using a small epsilon $\epsilon$ when calculating the entry point helps [S79, S92, unofficial]. Some implementations use integer arithmetic for comparisons to avoid precision issues [S50, unofficial].
*   **Degenerate Input:** If the ray origin is exactly on a grid boundary, the floor operation and epsilon nudge ensure consistent voxel selection [S92, unofficial].

## Subtopics

### [Voxel Raycasting with DDA and Vertical Stripe Rendering](2206-voxel-raycasting-with-dda-and-vertical-stripe-rendering.md)
A real-time rendering technique for 3D voxel grids that uses a 2D DDA to cast rays per screen column, determining the first occupied voxel. It renders the voxel as a vertical stripe (line) rather than a full textured quad, handling depth via a per-column depth buffer to support multiple voxels per column (stacking). Unlike standard raycasting which draws a full vertical line for a wall, this method draws vertical stripes for each depth layer within the voxel, allowing for internal structure visibility and stacking via the depth buffer.

### [Wolfenstein 3D Raycasting](2366-wolfenstein-3d-raycasting.md)
Wolfenstein 3D Raycasting is a 2.5D rendering technique that projects a 3D perspective view from a flat 2D grid map by casting one ray per screen column from the player's position, marching it until it hits a wall, and drawing a textured vertical slice scaled inversely to the perpendicular distance to that wall. It solves the problem of rendering pseudo-3D first-person corridors on hardware without GPUs, z-buffers, or polygon support by using a Digital Differential Analyzer (DDA) to step through the grid efficiently. Unlike [Amanatides-Woo Voxel Traversal](3132-amanatides-woo-voxel-traversal.md), which handles 3D sparse voxel grids, this method is restricted to a 2D grid with a camera confined to the grid plane, and it differs from [Voxel Raycasting with DDA and Vertical Stripe Rendering](2206-voxel-raycasting-with-dda-and-vertical-stripe-rendering.md) by rendering full-height textured wall strips rather than just vertical stripes, and from [Siddon's Algorithm](2590-siddon-s-algorithm.md) by its specific application to integer grid maps with texture mapping and sprite support.

### [Voxel Shadow Raycasting with DDA](2410-voxel-shadow-raycasting-with-dda.md)
Voxel Shadow Raycasting with DDA is a technique for computing hard shadows in voxel-based scenes by traversing a 3D voxel grid along rays cast from surface points to light sources. It solves the problem of efficiently determining light attenuation through volumetric or opaque voxel data without resorting to slow, fixed-step ray marching. It sets itself apart from its siblings by focusing specifically on the shadow calculation phase within a rendering pipeline, utilizing the Amanatides–Woo traversal logic to jump between grid cells rather than sampling every unit of distance.

### [Siddon's Algorithm](2590-siddon-s-algorithm.md)
Siddon's Algorithm is a ray-tracing method that analytically computes the exact intersection lengths of a ray with each voxel in a 3D grid by tracking parametric alpha values at which the ray crosses parallel CT planes. It is primarily used to calculate the line-integral of a discrete volume (such as the Beer-Lambert law for X-ray attenuation) by summing the values of intersected voxels weighted by their intersection lengths. Unlike Bresenham's algorithm, which only identifies the voxels on the path, Siddon's algorithm provides the specific geometric intersection lengths required for accurate dose calculation or projection synthesis.

### [Voxel Raycasting with Normal Estimation](3901-voxel-raycasting-with-normal-estimation.md)
Voxel Raycasting with Normal Estimation traces a ray through a voxel grid to find the first solid voxel, simultaneously estimating the surface normal based on the traversal direction relative to the grid axes. It solves the problem of efficiently querying sparse or dense voxel structures for collision, occlusion, or surface detection by walking the grid directly, visiting only intersected cells. It differs from fixed-step raymarching by calculating intersection distances with voxel boundaries along each axis to determine which boundary is crossed next, ensuring exactly one voxel is processed per step. It builds on [Amanatides-Woo Voxel Traversal](3132-amanatides-woo-voxel-traversal.md) by providing the core traversal mechanism that identifies the hit voxel and entry face, which are then used for normal estimation.

### [3D Bresenham Voxel Tracing](3949-3d-bresenham-voxel-tracing.md)
3D Bresenham Voxel Tracing is a discrete ray traversal algorithm that approximates a continuous ray as a sequence of adjacent voxels in a uniform 3D grid using integer arithmetic. It solves the problem of efficiently identifying which voxels a ray intersects without computing floating-point ray-AABB intersections at every step. It is distinct from analytical slab-intersection methods by relying on integer error accumulation to step through adjacent voxels.

### [Restartable DDA for Voxel Traversal](5187-restartable-dda-for-voxel-traversal.md)
Restartable DDA is a variant of the Amanatides-Woo algorithm that maintains a persistent state structure (`DdaState`) allowing a ray traversal to be paused, modified (e.g., via refraction), and resumed without restarting from the original origin. It sets itself apart from standard DDA implementations by decoupling the traversal logic from the ray's initial parameters, enabling multi-phase rendering where the ray direction changes mid-volume.

### [Naive Voxel Ray Traversal](5192-naive-voxel-ray-traversal.md)
Naive Voxel Ray Traversal is a brute-force rendering technique that steps a ray forward in fixed increments along the direction vector, checking for occupied voxels at each step. It solves the problem of determining ray-voxel intersections without converting volumetric data to triangle meshes, preserving high fidelity at smaller voxel sizes without the triangle count explosion. Unlike [Amanatides-Woo Voxel Traversal](3132-amanatides-woo-voxel-traversal.md), which computes exact boundary crossings, this method uses a constant step size, prioritizing implementation simplicity over traversal accuracy.

### [DDA Skip](5260-dda-skip.md)
DDA Skip is a ray-sampling kernel that bypasses all leading empty voxels in a sparse grid before initiating the standard marching process through occupied regions. It is distinguished from its sibling [DDA Branch](3132-amanatides-woo-voxel-traversal.md) by deferring occupancy checks until an occupied voxel is guaranteed to be found, rather than branching per voxel. This method is adopted by Instant-NGP.

### [Occupancy-aware DDA Traversal](5261-occupancy-aware-dda-traversal.md)
Occupancy-aware DDA Traversal is a ray-sampling kernel variant that traverses a voxel grid using standard Digital Differential Analyzer (DDA) logic but branches execution based on the occupancy status of each visited voxel. Unlike sibling methods that skip empty space entirely (e.g., DDA Skip), this method synchronizes traversal across all workers and processes every voxel, conditionally recording samples only for active voxels while advancing time for inactive ones. It is primarily adopted in the NerfAcc library for accelerating occupancy grid-based NeRF rendering.

### [Voxel Raymarching with DDA and Bounding Box Culling](16664-voxel-raymarching-with-dda-and-bounding-box-culling.md)
Voxel Raymarching with DDA and Bounding Box Culling is an image-order rendering technique for sparse, segmented voxel models. It solves the problem of efficiently rendering large voxel volumes by treating the model as a bounding-box mesh where the fragment shader ignores the geometry and instead casts a ray from the eye through the pixel. The ray intersects the box analytically to find the entry point, then steps through the voxel grid using Digital Differential Analyzer (DDA) traversal until it finds a non-empty voxel or leaves the box. It sets itself apart from sibling methods by explicitly decoupling the ray origin from the box surface intersection to avoid floating-point boundary errors, and by using a segment directory to manage sparse 3D texture arrays.

## Operating characteristics
*   **Time Complexity:** $O(n_x + n_y + n_z)$ per ray, where $n_x, n_y, n_z$ are the number of voxels crossed along each axis [S11, S13, unofficial]. This is optimal for uniform grids as every intersected voxel is visited exactly once [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space per ray, storing only a few floating-point variables (`tMax`, `tDelta`, `step`, `voxel`) [S1, S11, unofficial].
*   **Performance:** The algorithm is extremely fast due to the minimal number of floating-point operations per step (two comparisons and one addition) [S45, unofficial][S25].
*   **Strengths:** No missed voxels (unlike naive marching), no redundant visits, branch-minimal structure suitable for SIMD/GPU execution [S11, S19, unofficial].
*   **Limitations:** Performance degrades if the ray traverses a large empty volume (though this is unavoidable without hierarchical acceleration structures like [Hierarchical DDA Traversal](17026-hierarchical-dda-traversal.md)) [S24, unofficial]. Precision issues can arise with very large grids or small voxel sizes if not handled with epsilon nudging or integer arithmetic [S50, S92, unofficial].
*   **When to Use:** Ideal for uniform voxel grids and real-time rendering where performance is critical [S1, S3, unofficial].
*   **When Not to Use:** For highly non-uniform grids, other acceleration structures (like BVH) may be more efficient.

## Background
The algorithm was introduced by Jan Amanatides and Andrew Woo in their 1987 paper "A Fast Voxel Traversal Algorithm for Ray Tracing" [S13, S43, S45, unofficial]. It is an extension of the 2D Digital Differential Analyzer (DDA) line drawing algorithm (Bresenham's algorithm) to 3D [S59, S60, unofficial]. The paper addressed the inefficiency of naive ray marching and the computational cost of per-voxel intersection tests [S28, unofficial]. It has become a standard technique in voxel ray tracing, used in various applications including medical imaging, game engines, and volume rendering [S1, S3, S28, S57, unofficial]. Variants and optimizations have been developed for GPU implementation, hierarchical grids, and differentiable rendering [S1, S8, S23, unofficial].

## Sources
[S1] MΛX - Amanatides and Woo's fast Voxel Traversal, https://m4xc.dev/articles/amanatides-and-woo/, fetched 2026-10-24 (unofficial)
[S2] sebbooth/vkEngine, https://github.com/sebbooth/vkEngine, fetched 2026-10-24 (unofficial)
[S3] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S4] Raytracing Intersections: Voxel Traversal | GelamiSalami, https://gelamisalami.github.io/blog/posts/voxel-traversal/, fetched 2026-10-24 (unofficial)
[S5] Casting Rays: Voxel Rendering Using Discrete Ray Tracing, https://castingrays.blogspot.com/2014/01/voxel-rendering-using-discrete-ray.html, fetched 2026-10-24 (unofficial)
[S6] knosvoxel/voxel_algorithm, https://github.com/knosvoxel/voxel_algorithm, fetched 2026-10-24 (unofficial)
[S7] AThilenius/fast-voxel-traversal-rs, https://github.com/AThilenius/fast-voxel-traversal-rs, fetched 2026-10-24 (unofficial)
[S8] junpei-kariyazono/gpu-voxel-tracer, https://github.com/junpei-kariyazono/gpu-voxel-tracer, fetched 2026-10-24 (unofficial)
[S9] Bálint's blog, https://blog.balintcsala.com/posts/voxel-tracing/, fetched 2026-10-24 (unofficial)
[S10] JackEvans24/voxel-traversal, https://github.com/JackEvans24/voxel-traversal, fetched 2026-10-24 (unofficial)
[S11] Noah-Everett/Fast-Voxel-Traversal-Python, https://github.com/Noah-Everett/Fast-Voxel-Traversal-Python, fetched 2026-10-24 (unofficial)
[S12] 3D Raycasting - Voxel.Wiki, https://voxel.wiki/wiki/raycasting/, fetched 2026-11-01
[S13] A Fast Voxel Traversal Algorithm, http://cse.yorku.ca/~amana/research/grid.pdf, fetched 2026-10-24 (unofficial)
[S14] cgyurgyik/fast-voxel-traversal-algorithm, https://github.com/cgyurgyik/fast-voxel-traversal-algorithm, fetched 2026-10-24 (unofficial)
[S15] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S16] feelinfine/tracer, https://github.com/feelinfine/tracer, fetched 2026-10-24 (unofficial)
[S17] DJayalath/RayTracingEngine, https://github.com/DJayalath/RayTracingEngine, fetched 2026-10-24 (unofficial)
[S18] Voxel Renderer: Parallellism is key - Jeroen Baert's Blog, https://forceflow.be/2012/03/26/voxel-renderer-parallelism-is-key/, fetched 2026-10-24 (unofficial)
[S19] Traversing the grid - Jeroen Baert's Blog, https://forceflow.be/2012/03/15/traversing-the-grid/, fetched 2026-10-24 (unofficial)
[S20] SirJonthe/VoxelRayTrace, https://github.com/SirJonthe/VoxelRayTrace, fetched 2026-10-24 (unofficial)
[S21] Implementation of voxel traversal algorithm from "A Fast Voxel Traversal Algorithm for Ray Tracing" (Amanatides and Woo) · GitHub, https://gist.github.com/garymacindoe/895430c1e53a6e50cb35, fetched 2026-10-24 (unofficial)
[S22] bonsairobo/grid-ray-rs, https://github.com/bonsairobo/grid-ray-rs, fetched 2026-10-24 (unofficial)
[S23] Cast ray to select block in voxel game, https://gamedev.stackexchange.com/questions/47362, fetched 2026-10-25 (unofficial)
[S24] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S25] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S26] Using ray-traversal for 3D particle matching in the context of particle tracking velocimetry, https://arxiv.org/pdf/2003.12135v1, fetched 2026-10-24 (unofficial)
[S27] A Comparison of Optimal Scanline Voxelization Algorithms, http://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-168331, fetched 2026-10-24 (unofficial)
[S28] tacf/cpu-voxel-raytracer-raylib, https://github.com/tacf/cpu-voxel-raytracer-raylib, fetched 2026-10-24 (unofficial)
[S29] jason-s-yu/fast-voxel-traversal, https://github.com/jason-s-yu/fast-voxel-traversal, fetched 2026-10-24 (unofficial)
[S30] Fredrik2002/2D-Fast-Voxel-Traversal-Algorithm, https://github.com/Fredrik2002/2D-Fast-Voxel-Traversal-Algorithm, fetched 2026-10-24 (unofficial)
[S31] Musta-Kissa/quadtree-raycast, https://github.com/Musta-Kissa/quadtree-raycast, fetched 2026-10-24 (unofficial)
[S32] Line / cube intersection= - The Rust Programming Language Forum, https://users.rust-lang.org/t/line-cube-intersection/96714, fetched 2026-10-24 (unofficial)
[S33] A Voxel Renderer for Learning C/C++ – Jacco's Blog, https://jacco.ompf2.com/2021/02/01/a-voxel-renderer-for-learning-c-c/, fetched 2026-10-24 (unofficial)
[S34] This Tiny Algorithm Can Render BILLIONS of Voxels in Real Time, https://www.youtube.com/watch?v=ztkh1r1ioZo, fetched 2026-10-25 (unofficial)
[S35] Fast grid-based ray tracing in C++ and Python - GitHub, https://github.com/acschaefer/ray_tracing, fetched 2026-10-25 (unofficial)
[S36] fast-voxel-traversal-algorithm /overview - GitHub, https://github.com/cgyurgyik/fast-voxel-traversal-algorithm/blob/master/overview/FastVoxelTraversalOverview.md, fetched 2026-10-25
[S37] Amanatides-Woo Voxel Traversal | 3D DDA Learning Guide, https://edukatesengkang.com/2026/08/30/how-to-learn-amanatides-woo-fast-voxel-traversal-3d-dda-tmax-tdelta-grid-crossings-and-robust-ray-marching/, fetched 2026-10-25 (unofficial)
[S38] Fast Voxel Traversal Algorithm - GitHub, https://github.com/taigama/Fast-Voxel-Traversal-Algorithm, fetched 2026-10-25 (unofficial)
[S39] Fast Voxel Traversal Algorithm for Ray Tracing, https://fpwrasmussen.github.io/DTU-Special-Course/src/shadow/fast_voxel_traversal.html, fetched 2026-10-25 (unofficial)
[S40] GPU Accelerated Voxel Traversal using the Prediction Buffer, https://people.cs.vt.edu/yongcao/publication/pdf/Braley10.pdf, fetched 2026-10-25 (unofficial)
[S41] versal algorithm for ray tracing Hur man gör en hierarkisk ..., https://kth.diva-portal.org/smash/get/diva2:2069409/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S42] Line Rasterization and Grid Traversal, https://trzy.org/line_rasterization/, fetched 2026-10-25 (unofficial)
[S43] Fast Voxel Traversal for Ray Tracing | PDF, https://www.scribd.com/document/6913705/A-faster-voxel-traversal-algorithm-for-ray-tracing, fetched 2026-10-25 (unofficial)
[S44] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S45] Fast Voxel Traversal for Ray Tracing, https://www.scribd.com/document/841721013/Voxel-Traversal-Paper, fetched 2026-10-25 (unofficial)
[S46] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
[S47] A Fast Voxel Traversal Algorithm for Ray Tracing · GitHub, https://gist.github.com/Nik--/0beb2f5f2b93182e467db86223f6e1d2, fetched 2026-10-25 (unofficial)
[S48] GitHub - DeadlockCode/voxel_ray_traversal, https://github.com/DeadlockCode/voxel_ray_traversal, fetched 2026-10-25 (unofficial)
[S49] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S50] kit: ray traversal, graph analysis, bin packing, hex A* — round 7, https://github.com/shizukutanaka/IZANAGI/pull/23, fetched 2026-10-25 (unofficial)
[S51] DEV-015: 3-D voxel grid with ray/voxel DDA traversal (Stage 3), https://github.com/e0404/autonomous-ion-mc/pull/45, fetched 2026-10-25 (unofficial)
[S52] 【Ray tracing】Voxelを作ってみる, https://qiita.com/misaki_mofu/items/026cd353054856921995, fetched 2026-10-25 (unofficial)
[S53] 体渲染中的体素遍历技术:从理论到实践-百度开发者中心, https://developer.baidu.com/article/detail.html?id=6975905, fetched 2026-10-25 (unofficial)
[S54] render: 픽킹 DDA 정밀화 — Amanatides–Woo 그리드 DDA, https://github.com/dkwkekzz/HktFramework/pull/312, fetched 2026-10-25 (unofficial)
[S55] feat(terrain): DDA voxel raycast + editing brushes with undo/redo, https://github.com/drsnuggles8/OloEngineBase/pull/973, fetched 2026-10-25 (unofficial)
[S56] [3D TUI] DDA voxel raycaster core, https://github.com/cybrid-systems/aura/issues/1983, fetched 2026-10-25 (unofficial)
[S57] feat(raytrace): parallel-beam voxel ray tracer for transmission imaging, https://github.com/ornlneutronimaging/NEREIDS/issues/456, fetched 2026-10-25 (unofficial)
[S58] Digital Differential Analyzer (DDA) Algorithm for 3D Grid/Voxels, https://github.com/bitshifter/glam-rs/issues/563, fetched 2026-10-25 (unofficial)
[S59] 光线追踪小记:空间加速结构Regular Grid与3DDDA, https://zhuanlan.zhihu.com/p/415869768, fetched 2026-10-25 (unofficial)
[S60] 在glam-rs中实现3D网格的DDA算法 - AtomGit | GitCode博客, https://blog.gitcode.com/8503a870cc78647d71b758940e1d905c.html, fetched 2026-10-25 (unofficial)
[S61] [Audit][High] DDA voxel traversal face selection bug in castThroughVoxels, https://github.com/OpenStaticFish/ZigCraft/issues/501, fetched 2026-10-25 (unofficial)
[S62] Voxel DDA Traversal Diagram, https://www.shadertoy.com/view/MXfGRj, fetched 2026-10-26 (unofficial)
[S63] feat(renderer): Amanatides–Woo DDA voxel raycast ( #1983 / #1979 ), https://github.com/cybrid-systems/aura/commit/885aac266adebc723b418803faa697415185b1eb, fetched 2026-10-25 (unofficial)
[S64] Tracé des voxels sur le passage d'un rayon, http://raphaello.univ-fcomte.fr/ig/raytracing/ExemplesGLUt/LigneVoxels.htm, fetched 2026-10-25 (unofficial)
[S65] Tracé des voxels sur le passage d'un rayon, http://nicolas.janey.free.fr/RayTracing/Exemples/LigneVoxels.htm, fetched 2026-10-25 (unofficial)
[S66] Voxel Traversal Algorithm (Ray Casting) - GameDev.net, https://gamedev.net/blogs/entry/2265248-voxel-traversal-algorithm-ray-casting/, fetched 2026-10-25 (unofficial)
[S67] Artifacts in "Fast Voxel Traversal Algorithm" (Metal compute ... - Reddit, https://www.reddit.com/r/GraphicsProgramming/comments/1dm3w8j/artifacts_in_fast_voxel_traversal_algorithm_metal/, fetched 2026-10-25 (unofficial)
[S68] DDA Algorithm Missing Intersections - GameDev.net, https://gamedev.net/forums/topic/712163-dda-algorithm-missing-intersections/5447231/, fetched 2026-10-26 (unofficial)
[S69] A Fast Voxel Traversal AlgorithmforRay Tracing, https://devpress.csdn.net/v1/article/detail/102420463, fetched 2026-10-26 (unofficial)
[S70] java3d dda算法,A Fast Voxel Traversal Algorithm for Ray Tracing, https://blog.csdn.net/weixin_29013129/article/details/116040448, fetched 2026-10-26 (unofficial)
[S71] 快速实现射线投射:fast-voxel-raycast算法详解 - CSDN文库, https://wenku.csdn.net/doc/7ah3b8fmcz, fetched 2026-10-26 (unofficial)
[S72] 医疗影像开发实战:如何用光线投射算法快速生成DRR图像(附Python代码), https://un.csdn.net/98nhkcg5t04h, fetched 2026-10-26 (unofficial)
[S73] joschout/4D-Sparse-Voxel-Octree-Renderer, https://github.com/joschout/4D-Sparse-Voxel-Octree-Renderer, fetched 2026-10-26 (unofficial)
[S74] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
[S75] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S76] dotcamdev/VolumetricClouds, https://github.com/dotcamdev/VolumetricClouds, fetched 2026-10-26 (unofficial)
[S77] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S78] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S79] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S80] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S81] michschw/GpuPro3Vox, https://github.com/michschw/GpuPro3Vox, fetched 2026-10-26 (unofficial)
[S82] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S83] urielfederez/Volume-Data-Visualization, https://github.com/urielfederez/Volume-Data-Visualization, fetched 2026-10-27 (unofficial)
[S84] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S85] lolleko/voxelscape, https://github.com/lolleko/voxelscape, fetched 2026-10-27 (unofficial)
[S86] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
[S87] GitHub - Arlorean/RaymarchVoxels: Render a voxel model in Unity by ..., https://github.com/Arlorean/RaymarchVoxels, fetched 2026-10-27 (unofficial)
[S88] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S89] stevekwon211/splatcarve, https://github.com/stevekwon211/splatcarve, fetched 2026-10-27 (unofficial)
[S90] d3x0r/DualMarchingTetrahedra, https://github.com/d3x0r/DualMarchingTetrahedra, fetched 2026-10-27 (unofficial)
[S91] feat(#40): Find the voxel at the screen center with a voxel ray, https://github.com/nicolas-goyon/Elysian-Outpost/pull/113, fetched 2026-10-27 (unofficial)
[S92] wlim33/vox-ocean, https://github.com/wlim33/vox-ocean, fetched 2026-10-27 (unofficial)
[S93] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S94] elyssov/prometheus-engine, https://github.com/elyssov/prometheus-engine, fetched 2026-10-28 (unofficial)
[S95] nilspin/VoxelHashing_demo, https://github.com/nilspin/VoxelHashing_demo, fetched 2026-10-28 (unofficial)
[S96] GitHub - ernerdgn/voxel-engine: A voxel engine written from scratch in ..., https://github.com/ernerdgn/voxel-engine, fetched 2026-10-29 (unofficial)
[S97] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S98] An Algorithm for Fast Voxel Scene Traversal, https://openalex.org/W2624099183, fetched 2026-10-24 (abstract only, unofficial)
