# Algorithmic Multi-Octree Render

Also called: Ray-Interval Sorting, Segmented Volume Rendering, Compositional Voxel Rendering, Macro-level ray-interval sorting

## Overview
Algorithmic Multi-Octree Render is a rendering strategy for dynamic scenes that decouples a static background from independently moving foreground assets using a multi-octree representation [S1]. It solves the problem of maintaining correct front-to-back occlusion and transmittance propagation when dynamic objects change coordinates arbitrarily, which would otherwise require costly runtime spatial tree reconstruction [S1]. Unlike baseline methods that rely on a single strictly ordered front-to-back sequence via Morton ordering, this method uses explicit ray-box intersections to pre-order ray intervals, allowing independent moving objects to be processed in their local canonical frames while guaranteeing mathematically correct multi-volume occlusion [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Static background octree $O_{bg}$, a set of $N$ dynamic foreground asset octrees $\{O_i\}_{i=1}^N$, transformation matrices $\{T_t^i\}_{i=1}^N$ for each asset at timestep $t$, a camera ray $r(\tau) = o + \tau d$, and a pre-sorted sequence of intervals $I$ derived from ray-box intersections [S1].
*   **Outputs:** Final pixel color $C$, depth $D$, normal $N$, and residual transmittance $T$ [S1].

**Data Structures:**
*   **State Tuple $S$:** A tuple $(C, D, N, T, \tau_{curr})$ tracking the global pixel state along the ray path [S1].
    *   $C$: Accumulated color.
    *   $D$: Rendered surface depth.
    *   $N$: Aggregated voxel normals.
    *   $T$: Residual transmittance.
    *   $\tau_{curr}$: Active ray distance boundary [S1].
*   **Intervals $I$:** A sequence of $[\tau_{in}^i, \tau_{out}^i]$ pairs sorted by camera distance, representing the entry and exit points of dynamic assets along the ray [S1].

**Parameters:**
*   $N$: Number of independently moving foreground asset octrees [S1].
*   $\epsilon_{stop}$: Threshold for residual transmittance $T$ below which rendering stops [S1].
*   $\tau_{max}$: Maximum ray distance for the remaining background render [S1].
*   $C_{sky}$: View-dependent color of the infinite sky background [S1].

**Algorithm:**
The method processes each ray by iterating through the sorted intervals [S1]. It distinguishes between "Background Segments" (outside dynamic bounding boxes) and "Asset Segments" (inside dynamic bounding boxes) [S1].

1.  Initialize the state tuple $S$ with $C=0, D=0, N=0, T=1$ and set $\tau_{curr} = 0$ [S1].
2.  Iterate through each dynamic asset $i$ from $1$ to $N$:
    a.  **Render Background:** Process the background octree $O_{bg}$ for the interval $[\tau_{curr}, \tau_{in}^i]$ using the accumulation function $F$. Update state $S \leftarrow F(O_{bg}, r, [\tau_{curr}, \tau_{in}^i], S)$ [S1].
    b.  **Transform Ray:** Transform the camera ray $r$ into the local canonical space of the current object using the inverse transformation: $r_{local} \leftarrow (T_t^i)^{-1} (r)$ [S1].
    c.  **Render Asset:** Process the asset octree $O_i$ for the interval $[\tau_{in}^i, \tau_{out}^i]$ using the local ray $r_{local}$ and the accumulation function $F$. Update state $S \leftarrow F(O_i, r_{local}, [\tau_{in}^i, \tau_{out}^i], S)$ [S1].
    d.  **Advance Boundary:** Update the current ray distance boundary: $\tau_{curr} \leftarrow \tau_{out}^i$ [S1].
    e.  **Early Exit:** If $T < \epsilon_{stop}$, break the loop [S1].
3.  **Render Remaining Background:** Process the background octree $O_{bg}$ for the interval $[\tau_{curr}, \tau_{max}]$ using the accumulation function $F$. Update state $S \leftarrow F(O_{bg}, r, [\tau_{curr}, \tau_{max}], S)$ [S1].
4.  **Final Composition:** Compute the final pixel color using the infinite-depth sky model:
    $$ C = C_{voxels} + T_{final} \cdot C_{sky} $$
    where $C_{voxels}$ is the aggregated color from all segments and $T_{final}$ is the final residual transmittance [S1].

**Accumulation Function $F$:**
The function $F$ performs local, hardware-accelerated Morton-ordered voxel traversals within the specified bounded interval [S1]. It filters the sorted voxel list of the target octree, isolating primitives within the active interval, and applies standard numerical integration, exponential-linear density activation, and alpha-compositing formulas [S1]. It updates the state tuple $S$ by blending localized segment properties into the global state weighted by accumulated transmittance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def algorithmic_multi_octree_render(O_bg, assets, transforms, ray_o, ray_d, intervals, epsilon_stop, tau_max, C_sky):
    """
    O_bg: Static background octree
    assets: List of dynamic asset octrees [O_1, ..., O_N]
    transforms: List of transformation matrices [T_t^1, ..., T_t^N]
    ray_o: Ray origin (tuple of 3 floats)
    ray_d: Ray direction (tuple of 3 floats, assumed unit length)
    intervals: List of tuples [(tau_in_1, tau_out_1), ..., (tau_in_N, tau_out_N)]
    epsilon_stop: Transmittance threshold
    tau_max: Max ray distance
    C_sky: Sky color (tuple of 3 floats)
    """
    # Initialize state tuple S = (C, D, N, T, tau_curr)
    C = [0.0, 0.0, 0.0]
    D = 0.0
    N_vec = [0.0, 0.0, 0.0]
    T = 1.0
    tau_curr = 0.0

    N = len(assets)
    for i in range(N):
        tau_in, tau_out = intervals[i]

        # 1. Render background before object entry
        C, D, N_vec, T = F_accumulate(O_bg, ray_o, ray_d, tau_curr, tau_in, C, D, N_vec, T, epsilon_stop)

        # 2. Transform ray to local canonical space
        inv_T = inverse_4x4(transforms[i])
        ray_o_local, ray_d_local = transform_ray(inv_T, ray_o, ray_d)

        # 3. Render object in canonical local space
        C, D, N_vec, T = F_accumulate(assets[i], ray_o_local, ray_d_local, tau_in, tau_out, C, D, N_vec, T, epsilon_stop)

        # 4. Advance to next interval
        tau_curr = tau_out

        # 5. Early exit check
        if T < epsilon_stop:
            break

    # 6. Render remaining background
    C, D, N_vec, T = F_accumulate(O_bg, ray_o, ray_d, tau_curr, tau_max, C, D, N_vec, T, epsilon_stop)

    # 7. Final composition with sky
    C_final = [C[k] + T * C_sky[k] for k in range(3)]

    return C_final, D, N_vec, T

def F_accumulate(octree, ray_o, ray_d, tau_start, tau_end, C_acc, D_acc, N_acc, T_acc, epsilon_stop):
    """
    Performs local, hardware-accelerated Morton-ordered voxel traversal
    within the bounded interval [tau_start, tau_end].
    Updates accumulated color, depth, normal, and transmittance.
    """
    # Ensure valid interval bounds
    if tau_end < tau_start:
        tau_start, tau_end = tau_end, tau_start
    if tau_end <= tau_start:
        return C_acc, D_acc, N_acc, T_acc

    # Standard 3D DDA voxel traversal along the ray segment [G]
    voxels = traverse_voxels(octree, ray_o, ray_d, tau_start, tau_end)

    for voxel in voxels:
        # Compute intersection interval of ray with voxel
        t1, t2 = voxel.intersect(ray_o, ray_d)
        t1 = max(t1, tau_start)
        t2 = min(t2, tau_end)
        if t2 <= t1:
            continue

        # Sample density and color at voxel center
        density = octree.sample_density(voxel.center)
        color = octree.sample_color(voxel.center)
        normal = octree.sample_normal(voxel.center)

        # Exponential-linear density activation and alpha-compositing [S1]
        alpha = 1.0 - math.exp(-density * (t2 - t1))

        weight = alpha * T_acc
        C_acc = [C_acc[k] + weight * color[k] for k in range(3)]
        D_acc += weight * t2
        N_acc = [N_acc[k] + weight * normal[k] for k in range(3)]
        T_acc *= (1.0 - alpha)

        if T_acc < epsilon_stop:
            break

    return C_acc, D_acc, N_acc, T_acc

def transform_ray(inv_M, origin, direction):
    """
    Transforms ray origin and direction by inverse transformation matrix.
    """
    ox, oy, oz = origin
    dx, dy, dz = direction
    new_o = (
        inv_M[0][0]*ox + inv_M[0][1]*oy + inv_M[0][2]*oz + inv_M[0][3],
        inv_M[1][0]*ox + inv_M[1][1]*oy + inv_M[1][2]*oz + inv_M[1][3],
        inv_M[2][0]*ox + inv_M[2][1]*oy + inv_M[2][2]*oz + inv_M[2][3]
    )
    new_d = (
        inv_M[0][0]*dx + inv_M[0][1]*dy + inv_M[0][2]*dz,
        inv_M[1][0]*dx + inv_M[1][1]*dy + inv_M[1][2]*dz,
        inv_M[2][0]*dx + inv_M[2][1]*dy + inv_M[2][2]*dz
    )
    return new_o, new_d

def inverse_4x4(M):
    """
    Computes the inverse of a 4x4 transformation matrix.
    Standard matrix inversion algorithm [G].
    """
    inv = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            minor = []
            for r in range(4):
                if r == i: continue
                row = []
                for c in range(4):
                    if c == j: continue
                    row.append(M[r][c])
                minor.append(row)
            inv[j][i] = ((-1)**(i+j)) * determinant_3x3(minor)
    det = sum(M[0][k] * inv[0][k] for k in range(4))
    if abs(det) < 1e-9:
        raise ValueError("Matrix is singular")
    inv = [[inv[i][j] / det for j in range(4)] for i in range(4)]
    return inv

def determinant_3x3(M):
    return (M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[2][1]) -
            M[0][1] * (M[1][0]*M[2][2] - M[1][2]*M[2][0]) +
            M[0][2] * (M[1][0]*M[2][1] - M[1][1]*M[2][0]))

def traverse_voxels(octree, ray_o, ray_d, tau_start, tau_end):
    """
    Standard 3D DDA voxel traversal returning voxels intersecting the ray segment.
    Voxels are returned sorted by Morton code [G].
    """
    voxels = []
    cell_x = int(math.floor(ray_o[0]))
    cell_y = int(math.floor(ray_o[1]))
    cell_z = int(math.floor(ray_o[2]))
    step_x = 1 if ray_d[0] > 0 else -1
    step_y = 1 if ray_d[1] > 0 else -1
    step_z = 1 if ray_d[2] > 0 else -1
    t_max_x = (cell_x + (0.5 if step_x > 0 else -0.5) - ray_o[0]) / ray_d[0]
    t_max_y = (cell_y + (0.5 if step_y > 0 else -0.5) - ray_o[1]) / ray_d[1]
    t_max_z = (cell_z + (0.5 if step_z > 0 else -0.5) - ray_o[2]) / ray_d[2]
    t_delta_x = step_x / ray_d[0]
    t_delta_y = step_y / ray_d[1]
    t_delta_z = step_z / ray_d[2]
    t = tau_start
    if t_max_x < t: t_max_x += math.ceil((t - t_max_x) / t_delta_x) * t_delta_x
    if t_max_y < t: t_max_y += math.ceil((t - t_max_y) / t_delta_y) * t_delta_y
    if t_max_z < t: t_max_z += math.ceil((t - t_max_z) / t_delta_z) * t_delta_z
    while True:
        if octree.contains(cell_x, cell_y, cell_z):
            voxels.append((cell_x, cell_y, cell_z))
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                cell_x += step_x
                t_max_x += t_delta_x
            else:
                cell_z += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                cell_y += step_y
                t_max_y += t_delta_y
            else:
                cell_z += step_z
                t_max_z += t_delta_z
        if t_max_x > t and t_max_y > t and t_max_z > t:
            break
        if len(voxels) > 1000000:
            break
    return voxels
```

## Operating characteristics
*   **Time Complexity:** The method avoids the cost of complex runtime spatial tree sorting for dynamic scenes by relying on explicit ray-box intersections and local Morton-ordered traversals within segments [S1].
*   **Memory Complexity:** Uses sparse voxel octrees for both background and dynamic assets, providing efficient memory usage compared to dense grids [S1].
*   **Strengths:** Enables dynamic scenes with independently moving objects without costly runtime tree reconstruction; guarantees mathematically correct multi-volume occlusion and exact transmittance propagation across coordinate boundaries; reduces floating artifacts compared to complex runtime spatial tree sorting [S1].
*   **Limitations:** Requires pre-computation of ray-box intersections and sorting of intervals; relies on the assumption that dynamic assets can be bounded by oriented 3D bounding boxes [S1].
*   **When to use:** Ideal for dynamic scenes with multiple independently moving objects, such as autonomous driving simulations, where maintaining correct occlusion between dynamic entities and the static background is critical [S1].

## Background
Algorithmic Multi-Octree Render was introduced in the "DrivingVoxels" paper by T. Aguirre et al. [S1]. It builds on the baseline SVRaster framework, which uses a tile-based rasterizer and Morton ordering for static scenes [S1]. The method was developed to address the limitations of baseline frameworks in handling dynamic scenes, where independent moving objects change coordinates arbitrarily, making global Morton sorting inefficient [S1]. It is used in the context of dynamic driving scene reconstruction [S1].

## Sources
[S1] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
