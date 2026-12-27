# Single-pass WebGPU volume raymarching

Also called: raymarchScene, volume raymarcher

## Overview
A single-pass volume raymarcher that renders plasma simulation data (e.g., magnetic field magnitude $|B|$) using WebGPU [S1, unofficial]. It performs analytic ray-box intersection, early-alpha termination, and optional central-difference Phong shading [S1, unofficial]. It builds on the shared principles of volumetric rendering [4968-volumetric-and-atmospheric-rendering.md] by discretizing the Radiative Transfer Equation along camera rays and accumulating color and opacity in a single compute pass.

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D texture containing the scalar field (e.g., density or field magnitude), a transfer function mapping scalar values to color and opacity, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), and rendering parameters (`steps`, `density`, `shaded`, `EARLY_ALPHA`, `SHADE_T_FLOOR`) [S1, unofficial].
*   **Output:** A 2D color buffer (image) where each pixel corresponds to a ray from the camera [G].

**Data Structures:**
*   **Volume Texture:** A 3D texture (e.g., `texture_3d<f32>` in WGSL) representing the scalar field [S1, unofficial]. The object space is defined as the unit box $[-0.5, 0.5]^3$ [S1, unofficial]. Texture coordinates are computed as $\mathbf{pos} + 0.5$ to map the box to $[0, 1]^3$ [S1, unofficial].
*   **Ray Parameters:** Defined per-pixel or per-ray in a compute shader input buffer [G].

**Numbered Steps:**
1.  **Ray Generation:** For each pixel, generate a ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [G].
2.  **Ray-Box Intersection:** Compute the intersection of the ray with the unit box $[-0.5, 0.5]^3$ using the slab method [S1, unofficial].
    *   Calculate inverse direction components: $inv\_dir_i = 1.0 / d_i$.
    *   **Pitfall Guard:** If $|d_i| < 1.0 \times 10^{-8}$, set $inv\_dir_i = 1.0 \times 10^{30}$ to avoid NaN results from $0 \times \infty$ [S1, unofficial].
    *   Calculate $t_{min}$ and $t_{max}$ for each axis:
        $$ t_{min, i} = (\text{box\_min}_i - o_i) \cdot inv\_dir_i $$
        $$ t_{max, i} = (\text{box\_max}_i - o_i) \cdot inv\_dir_i $$
    *   Determine entry ($t_0$) and exit ($t_1$) distances by taking the minimum and maximum of each axis pair to correctly handle negative direction components:
        $$ t_0 = \max_{i \in \{x,y,z\}} (\min(t_{min, i}, t_{max, i})) $$
        $$ t_1 = \min_{i \in \{x,y,z\}} (\max(t_{min, i}, t_{max, i})) $$
    *   If $t_0 > t_1$, the ray misses the volume [G].
3.  **Ray Marching:** Iterate from $t = t_0$ to $t = t_1$ in discrete steps [S1, unofficial].
    *   Calculate step size: $\Delta t = (t_1 - t_0) / \text{steps}$.
    *   For each step $i$:
        *   Compute position: $\mathbf{p} = \mathbf{o} + (t_0 + i \cdot \Delta t) \mathbf{d}$.
        *   Sample the volume texture at $\mathbf{p}$ to get scalar value $s$ [S1, unofficial].
        *   Apply transfer function to get color $C_i$ and opacity $\alpha_i$ [G].
        *   Accumulate color and opacity using front-to-back blending:
            $$ C_{out} = C_{out} + T \cdot \alpha_i \cdot C_i $$
            $$ T = T \cdot (1 - \alpha_i) $$
        *   **Early Termination:** If accumulated opacity $1 - T > \text{EARLY\_ALPHA}$ (default 0.98), break the loop [S1, unofficial].
        *   **Shading (Optional):** If `shaded` is true and current sample opacity $\alpha_i \ge \text{SHADE\_T\_FLOOR}$ (default $1/255$):
            *   Compute gradient using central differences (6 gradient taps per step) to generate a Phong lighting normal $\mathbf{n}$ [S1, unofficial].
            *   Compute Phong lighting contribution and add to $C_i$ [G].
4.  **Final Output:** Write $C_{out}$ to the pixel buffer [G].

**Parameters:**
*   `steps`: Number of samples per ray across the clipped segment. Default: 256 [S1, unofficial].
*   `density`: Opacity scale for the emission-absorption transfer function [S1, unofficial].
*   `shaded`: Boolean flag to opt in to Phong shading. Default: false [S1, unofficial].
*   `EARLY_ALPHA`: Threshold for early ray termination. Default: 0.98 [S1, unofficial].
*   `SHADE_T_FLOOR`: Minimum sample opacity threshold to enable Phong shading. Default: $1/255$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def raymarch_ray(origin, direction, steps, density, shaded):
    # 1. Ray-Box Intersection
    box_min = [-0.5, -0.5, -0.5]
    box_max = [0.5, 0.5, 0.5]

    # Guard against division by zero
    inv_dir = [1e30, 1e30, 1e30]
    for i in range(3):
        if abs(direction[i]) >= 1e-8:
            inv_dir[i] = 1.0 / direction[i]

    t_min = [(box_min[i] - origin[i]) * inv_dir[i] for i in range(3)]
    t_max = [(box_max[i] - origin[i]) * inv_dir[i] for i in range(3)]

    # Correctly handle negative inv_dir by taking min/max of each axis pair
    t0 = max(min(t_min[i], t_max[i]) for i in range(3))
    t1 = min(max(t_min[i], t_max[i]) for i in range(3))

    if t0 > t1:
        return [0.0, 0.0, 0.0, 0.0]  # Missed volume

    step_size = (t1 - t0) / steps
    T = 1.0  # Transmittance
    color = [0.0, 0.0, 0.0]

    # 2. Ray Marching
    for i in range(steps):
        t = t0 + i * step_size
        pos = [origin[j] + t * direction[j] for j in range(3)]

        # Sample volume (pos is in object space [-0.5, 0.5], texture coords are pos + 0.5)
        tex_pos = [pos[j] + 0.5 for j in range(3)]
        scalar = sample_volume(tex_pos)  # [G] Standard 3D texture lookup

        # Transfer function
        alpha = min(max(scalar * density, 0.0), 1.0)
        c_sample = transfer_function(scalar)  # [G] Emission-absorption mapping

        # Early termination
        if 1.0 - T >= 0.98:
            break

        # Shading (Optional)
        if shaded and alpha >= 1.0/255.0:
            normal = compute_gradient(tex_pos)  # [G] Central differences (6 taps)
            light_color = phong_lighting(normal)  # [G] Standard Phong model
            c_sample = [c_sample[j] + light_color[j] for j in range(3)]

        # Composite
        color = [color[j] + T * alpha * c_sample[j] for j in range(3)]
        T *= (1.0 - alpha)

    return color + [1.0]
```

## Subtopics

### [WebGPU Ray Marching for 4D Volumes](16928-webgpu-ray-marching-for-4d-volumes.md)
Extends this method by adding temporal filtering and explicit 4D data handling, allowing for the visualization of time-varying volumetric fields such as plasma simulations.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of steps per ray. Early termination reduces the average number of steps [G].
*   **Memory Complexity:** $O(V)$ for the volume texture, where $V$ is the volume of the 3D texture [G].
*   **Performance:** The method is designed to run within an 8 ms budget on typical hardware by using early termination and skipping gradient computation for low-opacity samples [S1, unofficial].
*   **Strengths:** Real-time performance on WebGPU-capable devices, flexible shading, and efficient early termination [S1, unofficial].
*   **Limitations:** Performance degrades with high step counts or complex transfer functions. Axis-parallel rays require special handling to avoid NaNs [S1, unofficial].

## Background
This method is part of the `webpic` project, a WebGPU-based visualization tool for scientific data [S1, unofficial]. It was developed by rusaitis and is documented in the `webpic` repository [S1, unofficial]. It is used for visualizing plasma simulation data, such as magnetic field magnitude [S1, unofficial].

## Sources
[S1] rusaitis/webpic, https://github.com/rusaitis/webpic, fetched 2026-10-27 (unofficial)
