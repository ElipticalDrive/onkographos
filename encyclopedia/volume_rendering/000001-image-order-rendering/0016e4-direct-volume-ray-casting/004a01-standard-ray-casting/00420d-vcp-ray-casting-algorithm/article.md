# VCP Ray-Casting Algorithm
Also called: Vector-to-Closest-Point Ray Casting

## Overview
The VCP Ray-Casting Algorithm renders a surface representation defined by a Vector-to-Closest-Point (VCP) grid, where each voxel stores a vector pointing to the nearest surface point and a scalar distance to that surface [S1, unofficial]. It renders a smooth surface that is a constant distance away from the exact surface by using varying step-sizes during ray traversal [S1, unofficial]. It differs from standard [Volume Ray Casting](2350-volume-ray-casting.md) by using a vector field to encode surface proximity rather than a scalar density field, and from [Hardware-Based Volume Ray Casting with Early Termination and Z-Updates](22987-hardware-based-volume-ray-casting-with-early-termination-and.md) by employing a software-style varying step-size traversal logic adapted for GPU parallelism [S1, unofficial].

## How it works
**Inputs and Outputs**:
- Input: A VCP grid (octree or regular grid) where each cell contains a 3D vector $\mathbf{v}$ and a scalar distance $d$. A camera ray $r(t) = \mathbf{o} + t\mathbf{d}$ for each pixel [S1, unofficial].
- Output: A rendered image with surface color and shading [S1, unofficial].

**Data Structures**:
- **VCP Grid Cell**:
  - `vec`: `float3` $(v_x, v_y, v_z)$, the vector pointing from the cell center to the closest surface point.
  - `dist`: `float`, the scalar distance value stored in empty blocks, or the length of `vec` in non-empty blocks [S1, unofficial].
- **Ray State**:
  - `t_current`: Current ray parameter.
  - `t_prev`: Previous ray parameter (for interpolation).
  - `step`: Current step size.

**Algorithm Steps**:
1. **Ray-Bounding Box Intersection**: Compute the entry ($t_{near}$) and exit ($t_{far}$) parameters of the ray with the object's bounding box [S1, unofficial].
2. **Initialization**: Set $t_{current} = t_{near}$, $t_{prev} = t_{near}$ [S1, unofficial].
3. **Traversal Loop**: While $t_{current} < t_{far}$:
   a. **Sample VCP Grid**: Determine the grid cell intersected by the ray at $t_{current}$ [S1, unofficial].
   b. **Determine Step Size**:
      - If the cell is **empty**: Read the scalar distance value $d_{empty}$ from the cell. Set $step = d_{empty}$ [S1, unofficial].
      - If the cell is **non-empty**: Interpolate the VCP vectors from the surrounding voxels to get $\mathbf{v}_{interp}$. Set $step = \|\mathbf{v}_{interp}\|$ [S1, unofficial].
   c. **Intersection Check**: Let $\epsilon$ be a small threshold [S1, unofficial].
      - If $step < \epsilon$: Assume a ray-surface intersection [S1, unofficial].
      - Else: Update $t_{prev} = t_{current}$, $t_{current} = t_{current} + step$. Continue loop [S1, unofficial].
4. **Exact Intersection Interpolation**: If intersection is detected at step $k$ (where $step_k < \epsilon$):
   - The intersection occurred between $t_{prev}$ and $t_{current}$ [S1, unofficial].
   - Interpolate linearly to find $t_{hit}$ where the distance is exactly $\epsilon$ [S1, unofficial].
   - Let $d_{prev}$ be the distance (step size) at $t_{prev}$ and $d_{curr} = step_k$ at $t_{current}$ [S1, unofficial].
   - $t_{hit} = t_{prev} + (t_{current} - t_{prev}) \cdot \frac{\epsilon - d_{prev}}{d_{curr} - d_{prev}}$ [S1, unofficial].
   - Compute position $\mathbf{p}_{hit} = r(t_{hit})$ [S1, unofficial].
5. **Shading**:
   - Compute the surface normal $\mathbf{n}$ by normalizing the interpolated VCP vector $\mathbf{v}_{interp}$ at $\mathbf{p}_{hit}$: $\mathbf{n} = \frac{\mathbf{v}_{interp}}{\|\mathbf{v}_{interp}\|}$ [S1, unofficial].
   - Evaluate a local lighting model using the surface normal vector at the intersection point [S1, unofficial].
6. **Output**: Return the computed color for the pixel [S1, unofficial].

**Parameters**:
- $\epsilon$: Threshold for surface intersection [S1, unofficial].

**Edge Cases and Pitfalls**:
- **Precision**: Interpolation of $t_{hit}$ requires careful handling of floating-point precision near $\epsilon$ [G].
- **Empty Blocks**: If the grid has large empty regions, the step size may be large, potentially skipping over thin features if $\epsilon$ is not adjusted [S1, unofficial].
- **Degenerate Vectors**: If $\|\mathbf{v}_{interp}\| \approx 0$, the normal is undefined [G]. Handle by using a fallback normal or skipping shading [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vcp_ray_casting(ray_o, ray_d, vcp_grid, epsilon=1e-4, light_sources=None, background_color=[0.0, 0.0, 0.0]):
    # 1. Ray-Bounding Box Intersection [G]
    t_min = (vcp_grid.bbox_min - ray_o) / ray_d
    t_max = (vcp_grid.bbox_max - ray_o) / ray_d
    t_near = max(min(t_min), min(t_max))
    t_far = min(max(t_min), max(t_max))
    if t_near > t_far:
        return background_color

    t_current = t_near
    t_prev = t_near

    while t_current < t_far:
        # 2. Determine Step Size at current sampling point [S1, unofficial]
        cell = get_cell_at_t(ray_o, ray_d, t_current, vcp_grid)

        if cell.is_empty:
            step = cell.dist_scalar
        else:
            v_interp = trilinear_interpolate(cell.vectors, ray_o, ray_d, t_current)
            step = math.sqrt(v_interp[0]**2 + v_interp[1]**2 + v_interp[2]**2)

        # 3. Intersection Check [S1, unofficial]
        if step < epsilon:
            # 4. Exact Intersection Interpolation [S1, unofficial]
            prev_cell = get_cell_at_t(ray_o, ray_d, t_prev, vcp_grid)
            if prev_cell.is_empty:
                d_prev = prev_cell.dist_scalar
            else:
                v_prev = trilinear_interpolate(prev_cell.vectors, ray_o, ray_d, t_prev)
                d_prev = math.sqrt(v_prev[0]**2 + v_prev[1]**2 + v_prev[2]**2)

            if abs(step - d_prev) < 1e-9:
                t_hit = t_current
            else:
                t_hit = t_prev + (t_current - t_prev) * (epsilon - d_prev) / (step - d_prev)

            p_hit = ray_o + ray_d * t_hit

            # 5. Shading [S1, unofficial]
            hit_cell = get_cell_at_t(ray_o, ray_d, t_hit, vcp_grid)
            v_hit = trilinear_interpolate(hit_cell.vectors, ray_o, ray_d, t_hit)
            norm_len = math.sqrt(v_hit[0]**2 + v_hit[1]**2 + v_hit[2]**2)
            if norm_len < 1e-9:
                n = [0.0, 0.0, 1.0] # Fallback normal [G]
            else:
                n = [v_hit[0]/norm_len, v_hit[1]/norm_len, v_hit[2]/norm_len]

            color = standard_diffuse_shading(p_hit, n, ray_d, light_sources) # Standard local lighting model [G]
            return color

        # Update positions for next step
        t_prev = t_current
        t_current = t_current + step

    return background_color

def get_cell_at_t(ray_o, ray_d, t, grid):
    # Standard grid traversal to find the cell containing ray_o + ray_d * t [G]
    pos = ray_o + ray_d * t
    gx = int((pos[0] - grid.origin[0]) / grid.spacing[0])
    gy = int((pos[1] - grid.origin[1]) / grid.spacing[1])
    gz = int((pos[2] - grid.origin[2]) / grid.spacing[2])
    gx = max(0, min(gx, grid.dim[0] - 1))
    gy = max(0, min(gy, grid.dim[1] - 1))
    gz = max(0, min(gz, grid.dim[2] - 1))
    return grid.cells[gx, gy, gz]

def trilinear_interpolate(vectors, ray_o, ray_d, t):
    # Standard trilinear interpolation of 8 surrounding voxels [G]
    # Implementation computes fractional coordinates and blends 8 voxel vectors
    pass # Standard trilinear interpolation, not given in sources.

def standard_diffuse_shading(p_hit, n, ray_d, light_sources):
    # Standard local lighting model evaluation [G]
    color = [0.0, 0.0, 0.0]
    if light_sources:
        for light in light_sources:
            l_dir = normalize(light.position - p_hit)
            diff = max(dot(n, l_dir), 0.0)
            color = [color[i] + diff * light.color[i] for i in range(3)]
    return color
```

## Subtopics

### [Hardware-Based Volume Ray Casting with Early Termination and Z-Updates](22987-hardware-based-volume-ray-casting-with-early-termination-and.md)
This method is a hardware-accelerated technique for volume rendering that exploits programmable graphics features, specifically early z-tests and occlusion queries, to manage ray traversal and termination efficiently. It differs from software ray casting by leveraging rasterization hardware to reduce fragment operations, though it introduces more complex rasterization logic.

### First Peak Averaging (FPA) Raycasting
Standard closest-point (CP) ray-casting selects the point with the smallest measured distance (z-buffer) [S2]. FPA raycasting, proposed by PCGen, averages the points within a certain threshold near the closest point, weighting them by their inverse distance [S2]. This mitigates noise from sensor synchronization and calibration errors where points do not strictly lie on the scene surface [S2].

### Ray-Drop MLP
A neural network surrogate used to model the ray's return probability $p = \text{MLP}(\theta', d, i)$, where $\theta'$ is the viewing direction in the local coordinate system, $d$ is the distance, and $i$ is the intensity of the ray [S2]. The MLP has 4 layers with a width of 128 [S2]. It is trained with Adam optimizer (learning rate $5 \times 10^{-3}$), MSE loss, for 10k iterations with a batch size of 2048 [S2].

## Operating characteristics
- **Time Complexity**: Depends on the number of steps per ray [G]. Varying step sizes allow larger steps in empty space, potentially reducing samples near the surface [S1, unofficial]. However, interpolation and vector normalization add per-step cost [G].
- **Memory Complexity**: Proportional to the size of the VCP grid [G]. Octree structures can reduce memory usage for sparse data [G].
- **Strengths**: Produces smooth surfaces from noisy point clouds; handles varying density well; supports standard shading models [G].
- **Limitations**: Requires careful tuning of $\epsilon$; interpolation artifacts may occur if the VCP grid is too coarse; not directly compatible with standard scalar volume rendering pipelines [G].
- **When to Use**: Rendering surfaces from LiDAR or structured light point clouds where noise is present and smoothness is desired [G].
- **When Not to Use**: When high-frequency details are critical and the point cloud is sparse; when hardware acceleration via early z-test is preferred over software traversal [G].

## Background
The VCP Ray-Casting Algorithm was introduced in the paper "Vector-to-Closest-Point Octree for Surface Ray-Casting" [S1, unofficial]. It provides a better approximation quality than representing each closest point as an exact surface position by using a vector field to encode surface proximity, allowing for continuous interpolation and smooth rendering [S1, unofficial]. The method is particularly relevant in computer vision and graphics for rendering 3D reconstructions from sparse sensor data [S2].

## Sources
[S1] Vector-to-Closest-Point Octree for Surface Ray-Casting, https://doi.org/10.2312/vmv.20151259, fetched 2026-10-26 (unofficial)
[S2] LiDAR-NeRF: Novel LiDAR View Synthesis via Neural Radiance Fields, https://arxiv.org/abs/2304.10406v2, fetched 2026-10-26
