# Grid Sphere Traversal
Also called: GST

## Overview
Grid Sphere Traversal (GST) is a ray-grid traversal method that performs sphere tracing through a dense grid of Signed Distance Function (SDF) values [S1, unofficial]. It solves the problem of efficiently traversing empty regions in SDF-based rendering by using a hierarchy of SDF grids where lower-resolution levels encode larger SDF values to accelerate step sizes [S1, unofficial]. The method is evaluated alongside [Sparse Voxel Set](3116-sparse-voxel-set.md), [Sparse Brick Set](3408-sparse-brick-set.md), and [Sparse Voxel Octree](4134-sparse-voxel-octree.md), with a closely related implementation (grid sphere-tracing used in Claybook) performing best in open and simple scenes due to cache coherency, while sparse methods leveraged hardware acceleration or complex structures [S2, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, SDF grid hierarchy (mipmap levels), grid bounds, base voxel size $v$, maximum steps [S1, unofficial].
**Outputs:** Intersection distance or null [G].

**Data Structures:**
*   **SDF Grid:** A 3D texture or array storing SDF values [S1, unofficial].
*   **Value Encoding:** SDF values are clamped to $[-1, 1]$ [S1, unofficial]. A value of $1$ encodes a distance of $2.5$ interior voxel diagonals [S1, unofficial]. This allows storage as 8-bit signed normalized (snorm) integers [S1, unofficial].
*   **Hierarchy:** A set of grid levels where lower-resolution levels encode larger SDF values to represent empty space more coarsely [S1, unofficial].

**Steps:**
1.  **Initialize Traversal State:** Compute step direction $\text{step}_i$, distance delta $\Delta t_i$, and initial boundary distance $t_{\max, i}$ for each axis $i \in \{x, y, z\}$ following the parent's DDA principles [G].
    $$
    \text{step}_i = \begin{cases} 
    +1 & \text{if } d_i > 0 \\
    -1 & \text{if } d_i < 0 \\
    0 & \text{if } d_i = 0 
    \end{cases}
    $$
    $$
    \Delta t_i = \frac{v}{|d_i|}
    $$
    $$
    t_{\max, i} = \frac{\text{boundary}_i - o_i}{d_i}
    $$
    If $d_i = 0$, set $\text{step}_i = 0$ and $t_{\max, i} = \infty$ [G].
2.  **Determine Grid Level & Voxel Size:** Select the current hierarchy level and compute the physical voxel size $v_{\text{phys}}$ based on the level's scale [S1, unofficial].
3.  **Sample & Decode SDF:** Sample the SDF value at the current ray position and decode from 8-bit snorm to physical distance $s = \text{decode}(\text{sample}) \times 2.5 \sqrt{3} v_{\text{phys}}$ [S1, unofficial].
4.  **Compute Sphere Step:** Calculate the safe sphere tracing step $\tau = \max(\epsilon, s)$ [G].
5.  **Advance Ray:** Determine the distance to the next grid boundary $\Delta t_{\text{bound}} = \min_i(t_{\max, i})$. Advance the ray parameter $t \leftarrow t + \min(\tau, \Delta t_{\text{bound}})$ [G].
6.  **Update State & Precision:** If the ray crosses a boundary, update the voxel index and recompute $t_{\max}$ from the new boundary coordinate to preserve exact ties and avoid precision drift [G].
7.  **Adaptive Resolution:** If $s$ indicates large empty space, switch to a lower-resolution level to maximize step size; if close to the surface, switch to a higher-resolution level [S1, unofficial].
8.  **Termination:** Repeat until $s < \epsilon$ (intersection), the ray exits grid bounds, or max steps are reached [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_sphere_traversal(origin, direction, grid_bounds, voxel_size_base, sdf_grids, max_steps, epsilon):
    # grid_bounds: (min_corner, max_corner)
    # sdf_grids: list of 3D arrays/textures, index 0 is coarsest level
    # voxel_size_base: voxel size at the coarsest level
    pos = list(origin)
    current_level = 0
    t = 0.0

    def update_dda_state(level):
        nonlocal step, t_delta, t_max
        voxel_size = voxel_size_base * (2 ** level)
        step = []
        t_delta = []
        t_max = []
        for i in range(3):
            d = direction[i]
            if d > 0:
                step.append(1)
                t_delta.append(voxel_size / d)
                voxel_idx = int((pos[i] - grid_bounds[0][i]) // voxel_size)
                boundary = grid_bounds[0][i] + (voxel_idx + 1) * voxel_size
                t_max.append((boundary - pos[i]) / d)
            elif d < 0:
                step.append(-1)
                t_delta.append(-voxel_size / d)
                voxel_idx = int((pos[i] - grid_bounds[0][i]) // voxel_size)
                boundary = grid_bounds[0][i] + voxel_idx * voxel_size
                t_max.append((boundary - pos[i]) / d)
            else:
                step.append(0)
                t_delta.append(float('inf'))
                t_max.append(float('inf'))

    update_dda_state(current_level)

    for _ in range(max_steps):
        # Check bounds
        if not all(grid_bounds[0][i] <= pos[i] <= grid_bounds[1][i] for i in range(3)):
            return None

        # Compute physical voxel size for current level
        voxel_size = voxel_size_base * (2 ** current_level)

        # Sample and decode SDF (standard trilinear interpolation) [G]
        uv = [(pos[i] - grid_bounds[0][i]) / (grid_bounds[1][i] - grid_bounds[0][i]) for i in range(3)]
        uv = [max(0.0, min(1.0, u)) for u in uv]
        sdf_snorm = sdf_grids[current_level][uv[0], uv[1], uv[2]]
        physical_dist = sdf_snorm * 2.5 * (3**0.5) * voxel_size

        if physical_dist < epsilon:
            return t

        step_size = max(epsilon, physical_dist)
        dist_to_boundary = min(t_max)
        advance = min(step_size, dist_to_boundary)

        t += advance
        for i in range(3):
            pos[i] += advance * direction[i]

        # Update grid traversal state if boundary crossed
        for i in range(3):
            if step[i] != 0 and t >= t_max[i] - 1e-9:
                # Recompute t_max from new boundary coordinate to avoid precision drift
                new_voxel = int((pos[i] - grid_bounds[0][i]) // voxel_size)
                new_voxel = max(0, min(new_voxel, int((grid_bounds[1][i] - grid_bounds[0][i]) / voxel_size) - 1))
                boundary = grid_bounds[0][i] + (new_voxel + step[i]) * voxel_size
                t_max[i] = (boundary - pos[i]) / direction[i]

        # Adaptive resolution selection [S1, unofficial]
        if physical_dist > 2.0 * voxel_size and current_level < len(sdf_grids) - 1:
            current_level += 1
            update_dda_state(current_level)
        elif physical_dist < 0.5 * voxel_size and current_level > 0:
            current_level -= 1
            update_dda_state(current_level)

    return None
```

**Parameters:**
*   **SDF Encoding:** 8-bit snorm, range $[-1, 1]$, mapping $1.0$ to $2.5$ interior voxel diagonals [S1, unofficial].
*   **Max Steps:** Not given in the sources [G].
*   **Epsilon:** Not given in the sources [G].
*   **Level Switch Threshold:** Not given in the sources [G].

**Edge Cases:**
*   **Precision:** The mapping of $1.0$ to $2.5$ diagonals is a specific design choice to maximize the range of representable distances [S1, unofficial]. Recomputing $t_{\max}$ from the new boundary coordinate preserves exact ties and prevents precision drift [G]. The tie tolerance is $\varepsilon_{\mathrm{DDA}} = 64 \varepsilon_{\mathrm{machine}} \max(1\ \mathrm{cm}, L_{\mathrm{grid}})$, where $L_{\mathrm{grid}}$ is the largest grid extent [G].
*   **Boundaries:** Ray must be clamped to the grid bounds [G].
*   **Degenerate Input:** Empty space far from surface may require many steps if the hierarchy is not deep enough or if the adaptive resolution selection is not optimal [G].

## Subtopics

### Grid Sphere-Tracing
A grid traversal algorithm used in Claybook (Aaltonen, 2018) where every voxel is uniquely associated with a raytracing bounding box [S2, unofficial]. It performed best in open and simple scenes compared to sparse brick set and sparse voxel octree [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of sphere tracing steps and the depth of the hierarchy [S1, unofficial]. Adaptive resolution selection aims to reduce steps in empty space [S1, unofficial].
*   **Memory Complexity:** Dense grid storage [S1, unofficial]. All voxels are stored, including those without SDF surface [S1, unofficial].
*   **Performance:** Performed best in open and simple scenes [S2, unofficial]. Outperformed by sparse voxel set in general due to DXR hardware acceleration, but GST has better cache coherency due to compact data storage [S2, unofficial].
*   **Strengths:** Simple implementation in shader code, good cache coherency, effective in open scenes [S1, unofficial][S2, unofficial].
*   **Limitations:** Dense storage is memory-intensive [S1, unofficial]. Less effective in complex scenes compared to sparse methods [S2, unofficial].

## Background
Grid Sphere Traversal was evaluated in the context of ray tracing signed distance function grids [S1, unofficial]. It is similar to the technique used in Claybook by Aaltonen (2018) [S1, unofficial][S2, unofficial]. The method was compared against sparse voxel set, sparse brick set, and sparse voxel octree [S1, unofficial].

## Sources
[S1] Ray tracing of signed distance function grids, https://www.jcgt.org/published/0011/03/06/paper-lowres.pdf, fetched 2026-10-25 (unofficial)
[S2] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
