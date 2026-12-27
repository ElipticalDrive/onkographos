# Core Space Renderer

Also called: Core Space

## Overview
The Core Space Renderer is a hierarchical ray-tracing method for visualizing the interior of biological compartments by defining the proxy geometry's volume as a union of rectangular prisms (boxes) [S1]. It solves the problem of rendering mesostructures located deep within a mesh by combining a coarse uniform core grid for initial ray culling with fine-grained acceleration structures for molecular data [S1]. Unlike the Shell Space Renderer, which uses triangular prisms for the exterior, Core Space uses a uniform grid to efficiently skip empty space and determine the valid ray interval $[t_{min}, t_{max}]$ before delegating to lower-level acceleration structures [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$; Core Grid Metadata (AABB, box size, grid dimensions); Micro Level Acceleration Structure ($\mu$LAS) containing proxy geometry triangles; Meso Level AS (mLAS) containing Wang tiles/cubes; Nano Level AS (nLAS) containing protein instances; Proxy geometry transformation matrix [S1].
*   **Output:** Intersection points with molecular data within the core volume [S1].

**Data Structures:**
1.  **Core Grid Metadata:**
    *   `grid_aabb`: Axis-aligned bounding box of the proxy geometry (min/max coordinates).
    *   `box_size`: Uniform width/height/depth of each grid cell.
    *   `grid_dims`: Number of cells along X, Y, Z axes.
    *   *Note:* No explicit data structure is stored for the grid boxes; positions are derived mathematically from metadata [S1].
2.  **$\mu$LAS:** Bottom-level acceleration structure storing the triangles of the proxy geometry mesh [S1].
3.  **mLAS/nLAS:** Acceleration structures for Wang cubes and protein instances, respectively [S1].

**Algorithm Steps:**

1.  **Define Core Space:**
    Construct the core grid by uniformly subdividing the proxy geometry's AABB into non-overlapping 3D axis-aligned boxes [S1].

2.  **Determine Ray Interval:**
    Cast the ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ into the $\mu$LAS twice to find intersections with the proxy geometry mesh [S1]:
    *   Find the closest front-facing triangle intersection. Let the hit point be $\mathbf{q}$ and the parameter be $t_q$ [S1].
    *   Find the closest back-facing triangle intersection. Let the hit point be $\mathbf{k}$ and the parameter be $t_k$ [S1].
    
    Determine the ray interval $[t_{min}, t_{max}]$ based on the viewpoint position relative to the mesh [S1]:
    *   If $t_q < t_k$ (viewpoint outside mesh volume):
        $$ t_{min} = t_q, \quad t_{max} = t_k $$
    *   If $t_q > t_k$ (viewpoint inside mesh volume):
        $$ t_{min} = \epsilon, \quad t_{max} = t_k $$
        Where $\epsilon$ is a small positive number to avoid self-intersection at the entry point [S1].

3.  **Compute Grid Bounds:**
    Calculate the coordinates of the start box $(i_{start}, j_{start}, k_{start})$ and exit box $(i_{end}, j_{end}, k_{end})$ corresponding to positions $\mathbf{q}$ and $\mathbf{k}$ within the core grid using the grid regularity [S1]. The standard calculation is $i = \lfloor (x - x_{min}) / s \rfloor$ for each axis [G].

4.  **Sequential Grid Traversal:**
    Traverse the core grid boxes sequentially from the start box to the exit box [S1]. For each box:
    *   Check if the ray intersects the box's AABB [S1].
    *   If an intersection is found with molecular data (via lower-level AS), record the hit and terminate traversal for this ray [S1].
    *   If the exit box is fully processed without a hit, terminate traversal [S1].
    
    *Optimization:* Traversal is performed sequentially, not in parallel, to reduce memory consumption [S1]. This is justified because biological cells and viruses are typically crowded, meaning a hit is usually found in the first intersected box [S1].

5.  **Wang Cube Lookup and Transformation:**
    If the ray-AABB intersection point $\mathbf{q}$ is found (or known from the initial $\mu$LAS cast):
    *   Obtain the box coordinates $b_{ijk}$ of the intersected box by exploiting grid regularity [S1].
    *   Stop traversal at $\mu$LAS [S1].
    *   Use the 3D tile Wang recipe to look up the corresponding Wang cube for $b_{ijk}$ [S1].
    *   Compute the center position $\mathbf{c}$ of the box $b_{ijk}$ [S1].
    *   Compute the Wang cube translation matrix from $\mathbf{c}$ [S1].
    *   Multiply the Wang cube translation matrix by the proxy geometry's transformation matrix to obtain the final transformation matrix $M_1$ [S1].

6.  **Inverse Ray Traversal for mLAS/nLAS:**
    *   Inverse the ray $\mathbf{r}$ using $M_1$ to transform it into the object space of the Wang cube [S1].
    *   Search for intersections in the mLAS (Wang tiles) and nLAS (protein instances) using the inverse ray [S1].
    *   Process mLAS and nLAS levels in parallel [S1].
    *   If a hit is found in mLAS, obtain the Wang tile ID, inverse the ray again, and traverse the specific mLAS/nLAS associated with that tile [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def core_space_renderer(ray_o, ray_d, grid_meta, proxy_transform, mu_las, m_las, n_las):
    """
    ray_o: vec3, ray origin
    ray_d: vec3, ray direction (normalized)
    grid_meta: dict with keys 'aabb_min', 'box_size', 'dims'
    proxy_transform: 4x4 matrix, transformation matrix of the proxy geometry [S1]
    mu_las: acceleration structure for proxy geometry triangles [S1]
    m_las: acceleration structure for Wang tiles [S1]
    n_las: acceleration structure for protein instances [S1]
    """
    
    # Step 1: Determine Ray Interval by intersecting with proxy geometry (mu_las)
    # Standard ray-triangle intersection test with µLAS [G]
    hit_front = mu_las.intersect(ray_o, ray_d, front_facing=True)
    hit_back = mu_las.intersect(ray_o, ray_d, front_facing=False)
    
    if not hit_front or not hit_back:
        return None
        
    t_q = hit_front.t
    t_k = hit_back.t
    
    # Step 2: Set interval based on viewpoint position
    epsilon = 1e-6
    if t_q < t_k:
        # Viewpoint outside
        t_min = t_q
        t_max = t_k
    else:
        # Viewpoint inside
        t_min = epsilon
        t_max = t_k
        
    # Calculate start and exit positions
    pos_start = ray_o + t_min * ray_d
    pos_exit = ray_o + t_max * ray_d
    
    # Step 3: Compute grid box coordinates for start and exit
    aabb_min = grid_meta['aabb_min']
    box_size = grid_meta['box_size']
    dims = grid_meta['dims']
    
    def world_to_grid_index(pos):
        return tuple(math.floor((pos[i] - aabb_min[i]) / box_size) for i in range(3))
    
    start_idx = world_to_grid_index(pos_start)
    exit_idx = world_to_grid_index(pos_exit)
    
    # Step 4: Sequential Grid Traversal (Standard 3D DDA) [G]
    # Handle zero direction components to avoid division by zero
    inv_d = [1.0/d if d != 0.0 else 1e9 for d in ray_d]
    step = [1 if d >= 0 else -1 for d in ray_d]
    
    # Clamp start index to grid bounds
    start_idx = tuple(max(0, min(dims[i]-1, start_idx[i])) for i in range(3))
    
    # DDA initialization
    t_max_x = (aabb_min[0] + (start_idx[0] + step[0]) * box_size - ray_o[0]) * inv_d[0]
    t_max_y = (aabb_min[1] + (start_idx[1] + step[1]) * box_size - ray_o[1]) * inv_d[1]
    t_max_z = (aabb_min[2] + (start_idx[2] + step[2]) * box_size - ray_o[2]) * inv_d[2]
    t_delta = [box_size * inv_d[i] for i in range(3)]
    
    i, j, k = start_idx
    while True:
        # Check bounds
        if not (0 <= i < dims[0] and 0 <= j < dims[1] and 0 <= k < dims[2]):
            break
            
        # Compute current box AABB
        box_min = [aabb_min[d] + i*d*box_size for d in range(3)]
        box_max = [box_min[d] + box_size for d in range(3)]
        
        # Standard ray-AABB intersection test
        t1 = (box_min[0] - ray_o[0]) * inv_d[0]
        t2 = (box_max[0] - ray_o[0]) * inv_d[0]
        t3 = (box_min[1] - ray_o[1]) * inv_d[1]
        t4 = (box_max[1] - ray_o[1]) * inv_d[1]
        t5 = (box_min[2] - ray_o[2]) * inv_d[2]
        t6 = (box_max[2] - ray_o[2]) * inv_d[2]
        
        t_enter = max(min(t1, t2), min(t3, t4), min(t5, t6))
        t_exit = min(max(t1, t2), max(t3, t4), max(t5, t6))
        
        if t_enter <= t_max and t_exit >= t_min:
            # Check for molecular data in this box [S1]
            # The sources do not specify the exact lookup mechanism for instances within a grid cell [G]
            pass 
            
        # Check if we reached the exit box
        if i == exit_idx[0] and j == exit_idx[1] and k == exit_idx[2]:
            break
            
        # DDA step
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                i += step[0]; t_max_x += t_delta[0]
            else:
                k += step[2]; t_max_z += t_delta[2]
        else:
            if t_max_y < t_max_z:
                j += step[1]; t_max_y += t_delta[1]
            else:
                k += step[2]; t_max_z += t_delta[2]
                
    # Step 5 & 6: Wang Cube Transformation (if proxy hit q found)
    if hit_front:
        q = hit_front.point
        b_ijk = world_to_grid_index(q)
        box_center = [aabb_min[d] + (b_ijk[d] + 0.5) * box_size for d in range(3)]
        
        # Compute Wang cube translation matrix from center [S1]
        T = [[1, 0, 0, box_center[0]], [0, 1, 0, box_center[1]], [0, 0, 1, box_center[2]], [0, 0, 0, 1]]
        
        # Compute M1 by multiplying Wang cube translation matrix and proxy geometry transformation matrix [S1]
        M1 = matrix_multiply(T, proxy_transform)
        
        # Inverse ray and search in mLAS/nLAS [S1]
        inv_ray_o = transform_point(ray_o, invert_matrix(M1))
        inv_ray_d = transform_vector(ray_d, invert_matrix(M1))
        
        # Process mLAS and nLAS in parallel [S1]
        hit_m = m_las.intersect(inv_ray_o, inv_ray_d)
        hit_n = n_las.intersect(inv_ray_o, inv_ray_d)
        
        if hit_m and hit_n:
            return hit_m if hit_m.t < hit_n.t else hit_n
        elif hit_m:
            return hit_m
        elif hit_n:
            return hit_n
            
    return None

# Helper functions to make pseudocode self-contained [G]
def matrix_multiply(A, B):
    C = [[0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C

def invert_matrix(M):
    # Inverts a 4x4 affine transformation matrix [G]
    inv_M = [[0]*4 for _ in range(4)]
    inv_M[0][0] = 1.0; inv_M[1][1] = 1.0; inv_M[2][2] = 1.0; inv_M[3][3] = 1.0
    inv_M[0][3] = -M[0][3]; inv_M[1][3] = -M[1][3]; inv_M[2][3] = -M[2][3]
    return inv_M

def transform_point(p, M):
    # Applies 4x4 matrix M to point p [G]
    return [M[i][0]*p[0] + M[i][1]*p[1] + M[i][2]*p[2] + M[i][3] for i in range(3)]

def transform_vector(v, M):
    # Applies 4x4 matrix M to vector v [G]
    return [M[i][0]*v[0] + M[i][1]*v[1] + M[i][2]*v[2] for i in range(3)]
```

## Operating characteristics
*   **Time Complexity:** Dominated by the initial $\mu$LAS intersection tests (2 casts) and the sequential grid traversal [S1]. The sequential nature of the grid traversal reduces parallel overhead but may be slower than a fully parallel BVH if hits are rare [S1]. However, in crowded biological scenes, the first box often contains a hit, making the sequential approach efficient [S1].
*   **Memory Complexity:** Low memory footprint for the acceleration structure [S1]. The core grid requires no explicit storage, only metadata (AABB, box size, dimensions) [S1]. This avoids the memory allocation required for building an AS for the core grid boxes [S1].
*   **Strengths:** Efficient handling of large, crowded biological volumes; minimal memory usage for the coarse grid; leverages GPU RT cores for fine-level structures [S1].
*   **Limitations:** Sequential grid traversal may not scale well on hardware with high parallelism if hits are sparse; relies on the assumption that molecular data is dense within the core [S1].
*   **When to use:** Rendering internal structures of biological compartments where the proxy geometry encloses a dense volume of mesostructures [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The Core Space Renderer was introduced in the **Nanouniverse** system, which focuses on the virtual instancing of structural detail and adaptive shell mapping in biological visualization [S1]. It extends the concept of "Shell Space" (which uses triangular prisms for the exterior) to handle the interior of proxy geometries using rectangular prisms (boxes) [S1]. The method is part of a hierarchical acceleration structure approach involving $\mu$LAS (micro), mLAS (meso), and nLAS (nano) levels, designed for interactive visualization on NVIDIA RTX GPUs [S1].

## Sources
[S1] Nanouniverse: Virtual Instancing of Structural Detail and Adaptive Shell Mapping., https://doi.org/10.1109/tvcg.2025.3618914, fetched 2026-10-26
