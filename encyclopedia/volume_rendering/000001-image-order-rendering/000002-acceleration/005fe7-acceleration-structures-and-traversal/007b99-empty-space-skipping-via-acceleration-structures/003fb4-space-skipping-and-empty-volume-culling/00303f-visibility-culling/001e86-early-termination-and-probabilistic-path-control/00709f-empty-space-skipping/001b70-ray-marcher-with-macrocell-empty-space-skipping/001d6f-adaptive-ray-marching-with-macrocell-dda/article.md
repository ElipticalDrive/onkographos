# Adaptive Ray Marching with Macrocell DDA

Also called: Adaptive Macrocell Ray Marching, Macrocell solution

## Overview
Adaptive Ray Marching with Macrocell DDA is an empty-space skipping technique that divides volumes into a coarse grid of macrocells (bricks) and traverses them using a 3D Digital Differential Analyzer (DDA) [S1][S2, unofficial]. It solves the performance bottleneck of rendering large, sparse volumes by skipping entire macrocells that contain no visible opacity, thereby reducing the number of expensive density samples [S1]. Unlike standard ray marching which samples at fixed intervals, this method adapts the sampling step size within occupied macrocells based on an opacity upper bound estimate, allowing larger steps in low-opacity regions [S2, unofficial]. It sets itself apart from siblings like [Macro-Cell Trimming](1023-macro-cell-trimming.md) by using a uniform grid with min-max density bounds rather than explicit boundary meshes, and from [Triangulated Active Brick Boundary Mesh for Space Skipping](1426-triangulated-active-brick-boundary-mesh-for-space-skipping.md) by avoiding the overhead of mesh generation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (scalar field), a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, and viewing frustum bounds $t_{min}, t_{max}$ [S2, unofficial].
*   **Output:** Accumulated color and opacity values for the ray [S2, unofficial].
*   **Auxiliary Data:** A macrocell grid storing the minimum and maximum scalar values for each brick [S1].

**Data Structures:**
The implementation relies on a `DeviceVolume` structure containing:
1.  `macrocell_dims`: A 3D vector defining the number of macrocells in the X, Y, and Z dimensions [S2, unofficial].
2.  `macrocell_spacings_rcp`: A 3D vector containing the reciprocal of the macrocell spacing in world units, used to transform ray parameters into macrocell space [S2, unofficial].
3.  `macrocell_bounds`: A data structure (e.g., a 3D texture or flattened array) storing the minimum and maximum density values for each macrocell [S1].

**Parameters:**
*   **Brick Size:** The macrocell dimensions are defined as $d_x^n \times d_y^n \times d_z^n$, where $d_x, d_y, d_z$ are the volume dimensions in voxels, and $n$ is a scaling exponent [S1]. The optimal value for $n$ was found to be 0.3 through benchmarking [S1].
*   **Float Epsilon:** A small constant (e.g., $10^{-6}$) used to determine if a macrocell is effectively empty [S2, unofficial].
*   **Adaptive Sampling:** Controlled by a preprocessor macro `ADAPTIVE_SAMPLING`. If defined, the adaptive path is taken; otherwise, fixed-step marching is used [S2, unofficial].
*   **Base Step:** The base sampling step size `step` passed to the iterator, modified by `adaptiveSamplingRate` to produce the adaptive step size `ss` [S2, unofficial].

**Algorithm Steps:**
1.  **Transform Ray to Macrocell Space:** Calculate the ray origin and direction in macrocell coordinates: $\mathbf{m}_{org} = \mathbf{o} \cdot \mathbf{S}_{rcp}$ and $\mathbf{m}_{dir} = \mathbf{d} \cdot \mathbf{S}_{rcp}$, where $\mathbf{S}_{rcp}$ is `macrocell_spacings_rcp` [S2, unofficial].
2.  **Initialize 3D DDA:** Initialize a 3D DDA state with $\mathbf{m}_{org}$, $\mathbf{m}_{dir}$, the ray entry/exit distances ($t_{min}, t_{max}$), the macrocell dimensions, and a lambda function to process each visited cell [S2, unofficial].
3.  **Traverse Macrocells:** Iterate through the macrocells intersected by the ray using the DDA. For each cell, the DDA provides the cell index and the entry/exit distances ($t_0, t_1$) in world space [S2, unofficial].
4.  **Check Opacity Upper Bound:** Retrieve the minimum ($\rho_{min}$) and maximum ($\rho_{max}$) density values for the current macrocell from the auxiliary structure [S1]. Calculate the opacity upper bound $r$ for the macrocell. If the transfer function maps densities to opacity, $r$ represents the maximum possible opacity accumulated through the cell [S2, unofficial]. A common approximation is $r = \min(1.0, \rho_{max} \cdot (t_1 - t_0))$ [G]. If $|r| \le \epsilon$ (where $\epsilon$ is `float_epsilon`), the macrocell is considered empty. Return `true` to skip this cell and continue to the next DDA step [S2, unofficial].
5.  **Adaptive Step Sizing (if occupied):** If the cell is not empty, determine the adaptive step size $ss$: $ss = \text{sample\_size\_scaler}(\text{adaptiveSamplingRate}(\text{step}, r), t_0, t_1)$ [S2, unofficial]. Here, `step` is the base sampling step size, and `adaptive_sampling_rate` increases the step size as opacity $r$ decreases, allowing larger jumps in transparent regions [S2, unofficial].
6.  **March Within Macrocell:** Initialize an interval $t = (t_0, \min(t_1, t_0 + ss))$ [S2, unofficial]. Loop while $t.y > t.x$: evaluate the volume rendering body (sample density, accumulate color/opacity) at the current position $t.x$ [S2, unofficial]. Update $t.x = t.y$. Update $t.y = \min(t.x + ss, t_1)$ [S2, unofficial]. If the body function returns `true` (e.g., opacity threshold reached), terminate the ray [S2, unofficial].
7.  **Fallback:** If `ADAPTIVE_SAMPLING` is not defined, use a fixed step size `step` instead of calculating $ss$ [S2, unofficial]. Initialize $t = (t_{min}, \min(t_{max}, t_{min} + \text{step}))$. Loop while $(t.y > t.x) \land \text{body}(t)$: update $t.x = t.y$, $t.y = \min(t.x + \text{step}, t_{max})$ [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Using `float_epsilon` prevents division by zero or infinite loops when $r$ is extremely small but not exactly zero [S2, unofficial].
*   **Dynamic Volumes:** For dynamic volumes, the macrocell structure must be updated every frame, which can be costly, especially when the volume image ratio is large [S1]. Construction of the extra structure may become the major performance bottleneck [S1].
*   **Boundary Conditions:** The DDA must correctly handle rays with zero direction components or negative directions by computing appropriate step sizes and initial cell indices [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_ray_marching_with_macrocell_dda(ray_o, ray_d, t_min, t_max, volume):
    # 1. Transform to macrocell space
    m_org = ray_o * volume.macrocell_spacings_rcp
    m_dir = ray_d * volume.macrocell_spacings_rcp
    
    # 2. Standard 3D DDA initialization
    cell = [int(floor(m_org.x)), int(floor(m_org.y)), int(floor(m_org.z))]
    step = [0.0, 0.0, 0.0]
    t_max_dda = [0.0, 0.0, 0.0]
    for i in range(3):
        if m_dir[i] > 0:
            step[i] = 1.0 / m_dir[i]
            t_max_dda[i] = (cell[i] + 1.0 - m_org[i]) * step[i]
        else:
            step[i] = -1.0 / m_dir[i]
            t_max_dda[i] = (cell[i] - m_org[i]) * step[i]
            
    # DDA iterator state
    t_curr = max(t_min, min(t_max_dda))
    t_next = t_curr + min(t_max_dda)
    dir_sign = [1 if m_dir[i] > 0 else -1 for i in range(3)]
    
    while t_curr <= t_max:
        # 3. Get bounds for the macrocell
        rho_min, rho_max = volume.get_macrocell_bounds(cell)
        
        # 4. Calculate opacity upper bound
        r = min(1.0, rho_max * (t_next - t_curr))
        
        # 5. Skip empty cells
        if abs(r) > 1e-6: # float_epsilon
            # 6. Adaptive step size
            rate = 1.0 / (r + 1e-6)
            ss = min(volume.base_step * rate, t_next - t_curr)
            
            # 7. March within macrocell using interval logic
            t_march = t_curr
            t_end = min(t_next, t_curr + ss)
            while t_end > t_march:
                density = volume.sample(ray_o + ray_d * t_march)
                color, opacity = accumulate(density)
                if opacity >= 1.0:
                    return color, opacity
                t_march = t_end
                t_end = min(t_march + ss, t_next)
                
        # Advance DDA
        t_curr = t_next
        idx = argmin(t_max_dda)
        t_max_dda[idx] += step[idx]
        cell[idx] += dir_sign[idx]
        t_next = min(t_max_dda)
        
    return 0.0, 0.0

def accumulate(density):
    # Standard volume rendering accumulation
    alpha = 1.0 - exp(-density)
    return alpha, alpha

def argmin(arr):
    return arr.index(min(arr))
```

## Subtopics

### [Resumable Ray Marching Iterator](1505-resumable-ray-marching-iterator.md)
The Resumable Ray Marching Iterator extends Adaptive Ray Marching with Macrocell DDA by maintaining traversal state variables (current cell, current $t$, accumulated opacity) that allow the march to be paused and resumed. This enables CPU-GPU data streaming for large volumes that do not fit in memory, as the renderer can process chunks of the ray over multiple frames or kernel launches. It is chosen when memory bandwidth or capacity is a bottleneck for large-scale dynamic volumes.

### [Network Ray Marching Iterator](1510-network-ray-marching-iterator.md)
The Network Ray Marching Iterator extends the parent method for distributed rendering environments, typically using GPU ray tracing APIs like NVIDIA OptiX. It introduces block-level divergence control via `block_any` to manage thread synchronization across macrocell boundaries, ensuring that inactive threads do not waste computation while maintaining adaptive sampling rates. It is distinct from siblings because it explicitly tracks the "alive" status of rays in a distributed context, making it suitable for cluster-based rendering.

### [Macrocell Grid Traversal with Majorant Densities](1528-macrocell-grid-traversal-with-majorant-densities.md)
This method accelerates volumetric path tracing by combining a coarse spatial partition (macrocells) with Delta Tracking (Woodcock tracking). It sets itself apart from the parent by explicitly using the alpha component of the transfer function as a majorant extinction coefficient to determine probabilistic free-flight distances, allowing larger steps in homogeneous cells while maintaining unbiased Monte Carlo estimation. It is chosen for unbiased path tracing where variance reduction is critical.

### [Voxel Ray Marching with Cube-Level DDA](3069-voxel-ray-marching-with-cube-level-dda.md)
Voxel Ray Marching with Cube-Level DDA is a GPU-based fragment shader technique that uses a two-level DDA: an outer level traverses 16×16×16 macro-cubes, and an inner level traverses individual voxels. It is distinct from the parent by using a fixed hierarchical grid structure with explicit DDA state management rather than opacity-based adaptive step sizing, and from siblings by relying on a strict two-level traversal loop with fixed step limits. It is chosen for voxel-based rendering pipelines where hardware DDA units can be leveraged efficiently.

### Space Skipping with 3DDDA
A mechanism to skip empty regions in sparse volume data using a uniform grid and 3DDDA algorithm [S3]. It traverses the macrocell grid in an outer loop; if a macrocell is nonempty, it enters a volume rendering loop with peak finding tests [S3]. To begin sampling, it solves for the first $t$ to sample when entering a macrocell using differential sampling: $x_{tenter} = (-b + \sqrt{b^2 + 2aT_{enter}})/a$ [S3]. It computes floor values and increments samples as in Equation 17 of the source [S3]. Coarse grids (64³ cells) work best on the GPU [S3].

### Adaptive Ray Marching with Occupancy Grid
This variant iterates through spatial steps, checking occupancy using a bitfield (`sity_bitfield[ti.u32(idx//8)] & (1 << ti.u32(idx%8))`) [S4, unofficial]. If occupied, it stores position, direction, time, and delta into buffers for network evaluation [S4, unofficial]. If not occupied, it calculates the distance to the next grid boundary and advances time to skip empty space until the boundary is reached [S4, unofficial]. It marks rays as dead if no samples are collected [S4, unofficial]. It is used in neural implicit volume rendering contexts [S4, unofficial].

### RayGaussX
An extension of RayGauss with optimizations for accelerating ray marching [S5]. It implements empty-space skipping and adaptive sampling, improves ray coherence through Morton-order sorting, and introduces a regularizer to limit anisotropic Gaussians [S5]. It reduces training time to be comparable with 3DGRT, though frame rates remain ~2.5× slower [S5]. It is chosen for high-quality 3D Gaussian splatting rendering [S5].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Requires additional memory for the macrocell structure (min-max bounds). The size is proportional to the number of macrocells, which is $(D_x/d_x^n) \times (D_y/d_y^n) \times (D_z/d_z^n)$ [S1].
*   **Time:** Rendering time is reduced by skipping empty macrocells. The cost of updating the macrocell structure for dynamic volumes is $O(N_{macrocells})$ per frame [S1].

**Measured Performance:**
*   On the Jet-Flame dataset (1024×1024×512, ~512 MB per step), the Macrocell solution achieved best performance with $n=0.3$ [S1].
*   For static volumes, Macrocell DDA outperforms structure-free methods like Warp Marching [S1].
*   For dynamic volumes with large image ratios (e.g., rendering 256×256 or 512×512 images from 1024³ volumes), Warp Marching outperforms Macrocell DDA because the overhead of updating the macrocell structure every frame becomes a bottleneck [S1].
*   At high resolutions (1024×1024), Macrocell DDA performs better than Warp Marching even for dynamic volumes, as the rendering cost dominates the structure update cost [S1].

**Strengths and Limitations:**
*   **Strengths:** Significant speedup for sparse volumes; simple to implement with standard DDA; effective for static volumes [S1].
*   **Limitations:** Construction and update of the macrocell structure can be costly for dynamic volumes, especially at low rendering resolutions [S1]. The method assumes that min-max bounds are sufficient to cull empty space, which may not hold for complex transfer functions with narrow peaks [S3].

**When to Use:**
*   Use for static volumes or dynamic volumes rendered at high resolutions where the structure update cost is amortized [S1].
*   Avoid for dynamic volumes rendered at low resolutions where the update overhead dominates [S1].

## Background
The Macrocell solution was introduced by Parker et al. (2005, 1998) as an empty-space skipping technique for volume rendering [S1]. It relies on dividing the volume into bricks and maintaining min-max density values for each brick [S1]. The 3DDDA algorithm for traversal was proposed by Amanatides and Woo (1987) [S1].

## Sources
[S1] A cache-friendly sampling strategy for texture-based volume rendering on GPU, https://doi.org/10.1016/j.visinf.2017.08.001, fetched 2026-10-26
[S2] VIDILabs/instantvnr, https://github.com/VIDILabs/instantvnr, fetched 2026-10-26 (unofficial)
[S3] Volume Ray Casting with Peak Finding and Differential ..., https://www.sci.utah.edu/~knolla/avrc.pdf, fetched 2026-10-27
[S4] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S5] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
