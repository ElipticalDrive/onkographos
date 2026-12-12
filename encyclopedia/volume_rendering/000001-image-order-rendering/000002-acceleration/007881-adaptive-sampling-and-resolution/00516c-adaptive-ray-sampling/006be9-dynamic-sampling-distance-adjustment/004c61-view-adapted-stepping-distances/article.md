# View Adapted Stepping Distances

Also called: Adaptive Stepping Distances, Adaptive Termination with Bilinear Interpolation, Jump Bilinear, View Adapted Stepping

## Overview
View Adapted Stepping Distances is a volume rendering acceleration technique that modulates the ray stepping distance to align sample points with voxel cube faces, thereby enabling bilinear interpolation instead of trilinear interpolation [S1]. It builds on [Dynamic Sampling Distance Adjustment](20978-dynamic-sampling-distance-adjustment.md) by using the view direction to determine the step size, ensuring samples occur only on faces perpendicular to the fastest ray axis [S1]. This reduces the computational cost per sample by approximately 50% due to fewer operations and neighbor lookups, while maintaining high image quality [S1].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, volume data grid $V$, and grid dimensions $N_x, N_y, N_z$ [S1].
**Outputs:** Final color and opacity for the pixel [G].

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o} = (o_x, o_y, o_z)$ and direction $\mathbf{d} = (d_x, d_y, d_z)$ [S1].
*   **Voxel Data:** Scalar field $f(x, y, z)$ representing the volume [S1].
*   **Traversal State:** Current voxel coordinates $(i, j, k)$, fractional offsets $(r_x, r_y, r_z)$, and stepping distance $\Delta t$ [S1].

**Algorithm Steps:**

1.  **Determine Fastest Axis:** Identify the axis along which the ray travels the furthest for a given length. This is the axis with the largest absolute component in the direction vector $\mathbf{d}$ [S1].
2.  **Calculate Stepping Distance ($\Delta t$):** The stepping distance is scaled so that the step along the fastest axis is exactly 1 unit in voxel coordinates [S1].
3.  **Initialize Ray Position:** Adjust the ray start position to lie on the closest cube face perpendicular to the fastest axis [S1]. Set the fractional coordinate of the fastest axis to 0, while retaining the fractional placement in the other two axes [S1].
4.  **Fast Voxel Traversal Loop:** Iterate through the volume along the ray using the Amanatides and Woo fast voxel traversal algorithm with the calculated $\Delta t$ [S1]. After each step, ensure the fractional coordinate of the fastest axis remains 0 to maintain face alignment [S1].
5.  **Bilinear Interpolation:** At each sample point, perform bilinear interpolation using the 4 neighboring voxels on the face perpendicular to the fastest axis [S1]. Let the two axes on the face be $A_i$ and $A_j$, with offsets $r_i$ and $r_j$, and corner voxel values $v_0, v_1, v_2, v_3$. Compute:
    $$t_0 = (v_1 - v_0)r_i + v_0$$
    $$t_1 = (v_3 - v_2)r_i + v_2$$
    $$v_{sample} = (t_1 - t_0)r_j + t_0$$
    This requires 3 subtractions, 3 additions, and 3 multiplications, plus 4 voxel lookups [S1].
6.  **Gradient Calculation (Optional for Shading):** If lighting is used, calculate the normal vector using central differences on the 4 face-neighboring voxels, halving the operations compared to 8 neighbors [S1].
    $$G = (g_x, g_y, g_z), \quad l = \sqrt{g_x^2 + g_y^2 + g_z^2}$$
    $$g'_x = g_x/l, \quad g'_y = g_y/l, \quad g'_z = g_z/l$$
7.  **Compositing:** Accumulate color and opacity using front-to-back alpha compositing [S1]. Update opacity:
    $$o_{out} = (1 - o_i)o_{in} + o_i$$
    where $o_i$ is the opacity at the current sample, and $o_{in}, o_{out}$ are the incoming and outgoing accumulated opacities [S1]. The interval length $\Delta t$ does not appear in this formula [S1].
8.  **Adaptive Termination:** Skip empty space by terminating the ray early if the accumulated opacity exceeds a threshold or if the remaining transmittance is negligible. A typical epsilon $\epsilon$ for the threshold is 0.1 [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def view_adapted_stepping(ray_origin, ray_direction, volume, grid_size):
    # 1. Determine fastest axis
    abs_d = [abs(ray_direction[0]), abs(ray_direction[1]), abs(ray_direction[2])]
    fast_axis = 0
    if abs_d[1] >= abs_d[0] and abs_d[1] >= abs_d[2]:
        fast_axis = 1
    elif abs_d[2] >= abs_d[0] and abs_d[2] >= abs_d[1]:
        fast_axis = 2

    # 2. Calculate stepping distance
    delta_t = 1.0 / abs_d[fast_axis]

    # 3. Initialize ray position and traversal state
    # Ray-box intersection to find entry point
    t_min = 0.0
    for axis in range(3):
        if abs(ray_direction[axis]) > 1e-8:
            t1 = (0.0 - ray_origin[axis]) / ray_direction[axis]
            t2 = (grid_size[axis] - ray_origin[axis]) / ray_direction[axis]
            t_entry = min(t1, t2)
            t_exit = max(t1, t2)
            if t_entry > t_min:
                t_min = t_entry
        else:
            if ray_origin[axis] < 0.0 or ray_origin[axis] >= grid_size[axis]:
                return (0.0, 0.0, 0.0, 0.0)

    pos = [ray_origin[i] + ray_direction[i] * t_min for i in range(3)]
    voxel = [int(pos[i]) for i in range(3)]
    frac = [pos[i] - voxel[i] for i in range(3)]
    frac[fast_axis] = 0.0  # Align to face

    step = [1 if ray_direction[i] > 0 else -1 for i in range(3)]

    accumulated_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    epsilon = 0.1

    while 0 <= voxel[0] < grid_size[0] and 0 <= voxel[1] < grid_size[1] and 0 <= voxel[2] < grid_size[2]:
        # Bilinear interpolation on face perpendicular to fast_axis
        other_axes = [i for i in range(3) if i != fast_axis]
        i1, i2 = other_axes[0], other_axes[1]
        
        # Get 4 face neighbors
        v0 = volume[voxel[0], voxel[1], voxel[2]]
        v1 = volume[voxel[0] + step[0], voxel[1], voxel[2]]
        v2 = volume[voxel[0], voxel[1] + step[1], voxel[2]]
        v3 = volume[voxel[0] + step[0], voxel[1] + step[1], voxel[2]]
        
        r_i = frac[i1]
        r_j = frac[i2]
        
        t0 = (v1 - v0) * r_i + v0
        t1 = (v3 - v2) * r_i + v2
        sample_val = (t1 - t0) * r_j + t0
        
        opacity = max(0.0, min(1.0, sample_val))
        
        # Compositing
        accumulated_color[0] += transmittance * opacity * 0.5
        accumulated_color[1] += transmittance * opacity * 0.3
        accumulated_color[2] += transmittance * opacity * 0.2
        transmittance *= (1.0 - opacity)
        
        if transmittance < epsilon:
            break
            
        # Advance ray
        pos = [pos[i] + ray_direction[i] * delta_t for i in range(3)]
        frac = [pos[i] - int(pos[i]) for i in range(3)]
        frac[fast_axis] = 0.0
        voxel = [int(pos[i]) for i in range(3)]

    return accumulated_color, 1.0 - transmittance
```

## Subtopics

### Adaptive Perspective Volume Rendering
A technique to adaptively modify slab thickness along the viewing direction with constant error bounds, relieving geometry processor work for perspective viewing with a large field of view [S2, unofficial]. If a slab in the back is twice as far from the viewpoint as a slab in the front, it projects to half the size; thus, it can be twice as thick and still have the same amount of error [S2, unofficial]. While this optimization relieves the geometry processor, the volume processor must still process the same amount of data [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces computational cost by approximately 50% per sample compared to standard trilinear interpolation [S1]. This is due to fewer operations (bilinear vs. trilinear) and fewer neighbor lookups (4 vs. 8) [S1]. Normal calculation operations are also reduced by 50% [S1].
*   **Measured Performance:** On a 133MHz Dec Alpha with the Hydrogen dataset at angle (45,45,45), Jump Bilinear achieved 39.10s vs 113.16s for Standard Ray Termination (26.6% gain) [S1]. With the CThead dataset at the same angle, it achieved 141.71s vs 365.85s (36.9% gain) [S1]. Overall computation time reduction is about 30%-40% [S1]. On the CThead dataset, the method was over 7 times faster than the method without optimizations [S1].
*   **Scaling:** The method is scalable; computation time increases with image size, unlike template methods which are constant time but produce coarse images [S1].
*   **Strengths:** Excellent balance between image quality and computation time; very little extra computation to initiate; works for arbitrary viewing directions [S1]. Avoids the large storage requirements of precomputing normals (e.g., 200MB for a 256^3 dataset) by calculating them on the fly [S1].
*   **Limitations:** The interval size varies with viewing angle (1 to $\sqrt{3}$), which affects the number of samples taken [S1]. Using larger interval sizes makes the volume appear more transparent because the compositing formula depends on sample count $n$, not interval length [S1]. This opacity shift is subjective and generally acceptable [S1].

## Background
The method was presented by Mark W. Jones from the Department of Computer Science, University of Wales Swansea [S1]. It addresses the high computational cost of volume rendering, particularly the dominance of normal calculations and trilinear interpolation [S1]. The technique leverages the fast voxel traversal algorithm of Amanatides and Woo [S1].

## Sources
[S1] Volume Rendering Using View Adapted Stepping Distances, https://zenodo.org/records/14186166, fetched 2026-10-26
[S2] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
