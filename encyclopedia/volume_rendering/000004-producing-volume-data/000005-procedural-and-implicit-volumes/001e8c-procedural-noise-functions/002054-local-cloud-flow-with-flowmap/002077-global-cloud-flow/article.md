# Global Cloud Flow

Also called: Advection of Texture Coordinates, Backwards Euler Integration for Texture Advection, Global Wind Speed Noise Offset, Max et al. 3D Texture Advection, Max et al. method, Two-Tier Cloud Flow

## Overview
Global Cloud Flow simulates the large-scale movement of volumetric clouds by advecting 3D texture coordinates along a wind flow field [S1][S2, unofficial]. It solves the problem of coherent cloud animation by ensuring that the texture pattern moves with the geometry, preventing the "boiling" appearance that occurs when texture remains static while the cloud volume deforms [S2, unofficial]. It employs a rigorous backwards integration of streamlines to maintain grid coherence over long durations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D wind velocity field $\vec{V}(x,y,z,t)$; initial grid dimensions; simulation time step $\Delta t$; two wind speed vectors: $\vec{W}_{shape}$ for overall shape/cloud map and $\vec{W}_{detail}$ for detail noise [S3, unofficial].
*   **Outputs:** Updated 3D texture coordinates for sampling Cloud Map, Shape Noise, and Detail Noise textures at each frame [S2, unofficial][S3, unofficial].

**Data Structures:**
*   **Grid Vertices:** A 3D lattice of points $P_{i,j,k}$ representing the cloud volume [S2, unofficial].
*   **Texture Coordinates:** A 3D array $T_{i,j,k}$ storing $(u,v,w)$ coordinates proportional to longitude, latitude, and altitude [S2, unofficial].
*   **Velocity Field:** Stored at grid vertices or interpolated from surrounding vertices [S2, unofficial].

**Steps:**

1.  **Initialization (Frame 1):**
    Initialize texture coordinates for each grid vertex $P$ proportional to its spatial indices [S2, unofficial]. If the grid spans $[0,1]$ in longitude, latitude, and altitude, then:
    $$ T_{initial}(P) = P $$
    where $P$ is normalized to $[0,1]$ [S2, unofficial].

2.  **Backwards Integration (Inverse Advection Mapping):**
    Forward advection distorts the grid, potentially causing self-intersection and making it difficult to map distorted cells back to the standard grid [S2, unofficial]. To avoid storing velocities for all time steps (which requires ~380 MB per 24-time-step day) [S2, unofficial], compute the inverse mapping [S2, unofficial]. For a grid vertex $P$ in frame $n$, find the point $Q$ in frame 1 that would end up at $P$ by integrating backwards along the streamline through $P$:
    $$ \frac{dQ}{dt} = -\vec{V}(Q, t) $$
    Integrate from $t=n$ to $t=1$ using the Euler method:
    $$ Q_{k+1} = Q_k - \vec{V}(Q_k, t_k) \cdot \Delta t $$
    The texture coordinates at $P$ in frame $n$ are set to the initial coordinates of $Q$:
    $$ T_n(P) = T_{initial}(Q) $$
    [S2, unofficial]

3.  **Velocity Interpolation:**
    In frames after the first, grid vertices move into the interiors of grid cells [S2, unofficial]. The velocity $\vec{V}$ at an arbitrary point must be interpolated from the eight surrounding grid vertices using trilinear interpolation [S2, unofficial].

4.  **Two-Tier Wind Application:**
    Apply two distinct wind speeds to different noise layers [S3, unofficial]:
    *   **Shape Flow:** Use $\vec{W}_{shape}$ to offset sampling coordinates for the Cloud Map and Shape Noise [S3, unofficial].
    *   **Detail Flow:** Use $\vec{W}_{detail}$ to offset sampling coordinates for Detail Noise [S3, unofficial].
    *   **Vertical Rolling:** The Y-component of the wind speed rolls the shape noise texture along the Y-axis, changing the cloud distribution over time [S3, unofficial].

5.  **Two-Set Blending for Continuity:**
    To prevent the texture from twisting into high-frequency noise and to maintain visual continuity, use two sets of texture coordinates, Set A and Set B [S2, unofficial].
    *   Each set is valid for 24 hours of simulation time [S2, unofficial].
    *   A new set replaces an old one every 12 hours [S2, unofficial].
    *   The weight of each set increases from 0 to 1 over 12 hours, then decreases from 1 to 0 over the next 12 hours [S2, unofficial].
    *   For hour $n$ of a 12-hour cycle:
        *   Set A is obtained by integrating backwards for $n-1$ steps [S2, unofficial].
        *   Set B is obtained by integrating backwards for $n-1+12$ steps [S2, unofficial].
    *   Coordinates between integration steps are interpolated [S2, unofficial].
    *   Combine the two 3D textures *before* applying the non-linear transparency threshold to avoid obvious overlap of cloud patterns [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lerp(a, b, t):
    return a + t * (b - a)

def trilinear_interpolate(grid, pos):
    # Standard trilinear interpolation from 8 surrounding grid vertices [G]
    ix, iy, iz = int(pos.x), int(pos.y), int(pos.z)
    fx, fy, fz = pos.x - ix, pos.y - iy, pos.z - iz
    # Boundary clamping
    ix = max(0, min(ix, grid.shape[0] - 2))
    iy = max(0, min(iy, grid.shape[1] - 2))
    iz = max(0, min(iz, grid.shape[2] - 2))
    v000 = grid[ix, iy, iz]
    v100 = grid[ix+1, iy, iz]
    v010 = grid[ix, iy+1, iz]
    v110 = grid[ix+1, iy+1, iz]
    v001 = grid[ix, iy, iz+1]
    v101 = grid[ix+1, iy, iz+1]
    v011 = grid[ix, iy+1, iz+1]
    v111 = grid[ix+1, iy+1, iz+1]
    c00 = lerp(v000, v100, fx)
    c10 = lerp(v010, v110, fx)
    c01 = lerp(v001, v101, fx)
    c11 = lerp(v011, v111, fx)
    c0 = lerp(c00, c10, fy)
    c1 = lerp(c01, c11, fy)
    return lerp(c0, c1, fz)

def get_initial_texture_coordinates(point, grid_dimensions):
    # Texture coordinates proportional to longitude, latitude, altitude indices normalized to [0, 1]
    return point / grid_dimensions

def integrate_backwards(start_pos, start_time, end_time, dt, grid):
    pos = start_pos
    t = start_time
    steps = int((start_time - end_time) / dt)
    for _ in range(steps):
        vel = trilinear_interpolate(grid, pos)
        pos = pos - vel * dt
        t = t - dt
    return pos

def update_texture_coordinates(grid, dt, current_frame, grid_dimensions):
    # current_frame represents hours in a 24-hour cycle
    hour_in_cycle = current_frame % 24
    # Weight ramps from 0 to 1 in first 12 hours, then 1 to 0 in next 12 hours [S2, unofficial]
    weight_a = hour_in_cycle / 12.0 if hour_in_cycle < 12 else (24.0 - hour_in_cycle) / 12.0
    weight_b = 1.0 - weight_a

    n = (hour_in_cycle % 12) + 1
    steps_a = n - 1
    steps_b = n - 1 + 12

    new_coords = {}
    for P in grid:
        Q_a = integrate_backwards(P, current_frame, current_frame - steps_a * dt, dt, grid)
        Q_b = integrate_backwards(P, current_frame, current_frame - steps_b * dt, dt, grid)

        T_a = get_initial_texture_coordinates(Q_a, grid_dimensions)
        T_b = get_initial_texture_coordinates(Q_b, grid_dimensions)

        new_coords[P] = lerp(T_a, T_b, weight_a)
    return new_coords
```

**Edge Cases and Pitfalls:**
*   **Grid Distortion:** Forward advection causes grid cells to distort and potentially self-intersect, making it hard to determine which distorted cell contains a given vertex [S2, unofficial].
*   **Memory Constraints:** Storing velocities for all time steps for backwards integration is impractical [S2, unofficial]. For a 24-time-step day, this requires 380 MB of memory [S2, unofficial].
*   **High-Frequency Noise:** Over time, wind twists and stretches the cloud texture until it contains only high spatial frequencies, spoiling the visual effect [S2, unofficial]. Limiting texture coordinate sets to 24 hours mitigates this [S2, unofficial].
*   **Overlap Artifacts:** Combining two shaded cloud images linearly results in obvious overlap of cloud patterns [S2, unofficial]. Combining the 3D textures before applying the non-linear transparency threshold avoids this [S2, unofficial].

## Subtopics

### Wind Skewing
Skews the sample point in the wind direction based on height fraction to simulate vertical wind shear [S4, unofficial]. The sample point is modified as `point += height_fraction * WIND_DIRECTION * CLOUD_TOP_OFFSET * 0.009` [S4, unofficial]. Cloud movement is animated by adding wind direction with an upward bias: `point += (WIND_DIRECTION + vec3(0.0, 0.1, 0.0)) * CLOUD_SPEED * time.y` [S4, unofficial].

### CloudPlane Wind Animation
Modifies texture coordinates at runtime using a `mWind` parameter (an `osg::Vec2`) to simulate wind movement [S5, unofficial]. The wind effect is scaled based on the cloud layer's height (`mHeight`), where lower layers move faster to simulate real-life low-height fast-moving clouds [S5, unofficial]. Updates are triggered by subscribing to `dtCore::System` messages ('pre frame' and 'postframe') to receive `deltaFrameTime` and update texture coordinates every frame [S5, unofficial]. Using `EnvEffect::Repaint()` for updates causes a choppy appearance because it is called only every second, not every frame [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** The number of Euler integration steps is quadratic in the number of frames if forward advection is used [S2, unofficial]. With backwards integration, each frame requires a separate integration for each vertex, making it $O(N \cdot F)$ where $N$ is the number of vertices and $F$ is the number of frames [S2, unofficial].
*   **Memory Complexity:** Storing velocities for all time steps for backwards integration requires significant memory (380 MB per 24-time-step day) [S2, unofficial]. The two-set blending approach reduces this by only needing velocities for the current and previous 12-hour windows [S2, unofficial].
*   **Performance:** In the original implementation, each frame took 45 minutes, including texture advection integration, rendering, and data I/O [S2, unofficial].
*   **Strengths:** Ensures coherent movement of texture and geometry; avoids the "boiling" appearance of static textures [S2, unofficial].
*   **Limitations:** Computationally expensive; prone to high-frequency noise if not limited in time; requires careful blending to avoid artifacts [S2, unofficial].
*   **When to Use:** For large-scale, global cloud movement where coherence with wind fields is critical [S2, unofficial].
*   **When Not to Use:** For real-time applications with strict performance constraints without optimization; for local, small-scale turbulence where [Local Cloud Flow with FlowMap](2258-local-cloud-flow-with-flowmap.md) is more appropriate [S2, unofficial].

## Background
The method was introduced by Max et al. [60] in the context of 3D texture advection for cloud rendering [S1][S2, unofficial]. It is based on the idea of advecting texture coordinates along streamlines of a wind flow field to simulate the motion of clouds [S1][S2, unofficial]. The technique is part of the broader field of procedural and implicit volumes, specifically procedural noise functions [Parent]. It builds on the concept of using 3D textures to render clouds and animating them by moving points along paths [S1].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S2] New techniques in 3D scalar and vector field visualization, https://digital.library.unt.edu/ark:/67531/metadc1384657/?q=volume splatting, fetched 2026-10-28 (unofficial)
[S3] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S4] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S5] DTIC ADA427539: Simulating Clouds with Procedural Texturing Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
