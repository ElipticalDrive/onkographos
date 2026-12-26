# Ray-Stabbing Voxelization

Also called: Nooruddin and Turk's ray-stabbing method, Ray Stabbing, Volumetric Model Repair, Volumetric Model Repair via Ray Stabbing and Distance Map

## Overview
Ray-stabbing voxelization converts a polygonal model into a volume model by computing a signed distance map, which is then used to reconstruct a closed, watertight polygonal surface, effectively repairing holes, nested geometries, and overlapping surfaces [S1]. It explicitly targets topological repair of CAD/VR models through hardware-accelerated orthographic projection depth maps rather than sampling for antialiasing purposes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A polygonal model $G$ (the implementation assumes proper orientation of all polygonal faces can be guaranteed) [S1].
*   **Output:** An oriented distance map $d_G$ defined on a regular voxel grid, where $d_G(\mathbf{P}) > 0$ if $\mathbf{P}$ is exterior to $G$, $d_G(\mathbf{P}) < 0$ if $\mathbf{P}$ is interior to $G$, and $d_G(\mathbf{P})$ is near zero near the surface [S1].

**Data Structures:**
*   **Voxel Grid:** A regular $N \times N \times N$ grid centered on the object's bounding sphere $S^1$ [S1].
*   **Distance Map:** A 3D array of floats, initialized to $-\text{LARGE}$ (representing interior) [S1].
*   **Depth Maps:** Two 2D arrays (`dm_min`, `dm_max`) storing normalized depth values in $[0, 1]$ for minimum and maximum z-depths per pixel [S1]. The resolution is typically 5 times the voxel grid resolution [S1].
*   **Stencil Buffer:** A 2D array of bits used to validate pixel visibility during depth map extraction [S1].

**Parameters:**
*   **Projection Directions:** 7 directions: the three major axes and the four cube diagonals [S1].
*   **Render Resolution Ratio:** The depth map resolution is typically 5 times the voxel grid resolution [S1].
*   **MAX_GRADIENT:** Threshold for rejecting votes due to steep depth variation, calculated as $5 / \text{RENDER\_RESOLUTION}$ [S1].
*   **LARGE:** A sufficiently large negative constant representing the interior state [S1].

**Steps:**

1.  **Initialization:** Compute the bounding sphere $S^1$ of geometry $G$ [S1]. Define the $N \times N \times N$ voxel grid around $S^1$ [S1]. Initialize the distance map $d_G$ such that every voxel $V$ has $d_G(V) = -\text{LARGE}$ [S1]. Define an outer bounding sphere $S^2$ around the voxel grid [S1].
2.  **Projection Loop:** For each of the 7 projection directions:
    a.  Define the viewing area for orthographic projection as a cube around $S^2$ [S1].
    b.  Extract minimum and maximum depth maps using OpenGL hardware (culling and stencil buffers) [S1].
    c.  Update the distance map using the extracted depth maps [S1].
3.  **Depth Map Extraction (for a single direction):**
    a.  Clear color, depth, and stencil buffers.
    b.  Render the scene with back-face culling enabled (`GL_BACK`) and stencil operation set to `GL_REPLACE` with value `0x1` [S1]. This marks pixels where front-facing polygons are visible [S1].
    c.  Read the depth buffer into `dm_min` and stencil buffer into `stencil_front` [S1].
    d.  Switch culling to front-face (`GL_FRONT`) and stencil function to `GL_ALWAYS` with value `0x0`. Render again [S1].
    e.  Switch depth function to `GL_GREATER` to capture maximum depth [S1]. Read depth into `dm_max` and stencil into `stencil_back` [S1].
    f.  A pixel $(x,y)$ is considered valid if the stencil buffers indicate coverage by both front-facing and back-facing polygons [S1].
4.  **Distance Map Update:** For each voxel $V$ in the grid:
    a.  Transform voxel coordinates to raster coordinates $(v_x, v_y, v_z)$ using the affine transformation:
        $$T_{voxel \rightarrow rast} = T_{unit \rightarrow rast} \cdot R \cdot T_{voxel \rightarrow unit}$$
        where $R$ is the rotation matrix for the current projection direction, and $T$ terms handle scaling and translation from voxel space to unit cube $[-1, 1]^3$ and then to raster space [S1].
    b.  Let $x = \lfloor v_x \rfloor$ and $y = \lfloor v_y \rfloor$ [S1].
    c.  Check validity of the four surrounding raster pixels: $(x,y), (x+1,y), (x,y+1), (x+1,y+1)$ [S1].
    d.  If any of these pixels are invalid (not covered by both front and back faces), set `depth_min = 0.0` and `depth_max = 1.0` [S1].
    e.  Otherwise, retrieve minimum depth values $f_1, f_2, f_3, f_4$ from `dm_min` and maximum depth values $b_1, b_2, b_3, b_4$ from `dm_max` for the four pixels [S1].
    f.  Compute bounds:
        $$min\_low = \min(f_1, f_2, f_3, f_4)$$
        $$min\_high = \max(f_1, f_2, f_3, f_4)$$
        $$max\_low = \min(b_1, b_2, b_3, b_4)$$
        $$max\_high = \max(b_1, b_2, b_3, b_4)$$
    g.  If the gradient exceeds the threshold:
        $$min\_high - min\_low > \text{MAX\_GRADIENT} \quad \text{OR} \quad max\_high - max\_low > \text{MAX\_GRADIENT}$$
        Set `depth_min = 0.0` and `depth_max = 1.0` [S1].
    h.  Otherwise, bilinearly interpolate the depth values:
        $$depth\_min = \text{interpolate}(v_x, v_y, f_1, f_2, f_3, f_4)$$
        $$depth\_max = \text{interpolate}(v_x, v_y, b_1, b_2, b_3, b_4)$$
    i.  Compute the distance for this projection:
        $$midpoint = \frac{depth\_min + depth\_max}{2.0}$$
        If $v_z < midpoint$:
        $$dist = depth\_min - v_z$$
        Else:
        $$dist = v_z - depth\_max$$
    j.  Update the global distance map $d_G(V)$:
        If $(d_G(V) < 0 \text{ AND } dist > d_G(V)) \text{ OR } (dist > 0 \text{ AND } d_G(V) > dist)$:
        $$d_G(V) = dist$$
        This logic ensures that voxels classified as exterior (positive distance) by any direction remain exterior, while interior voxels are updated to the closest surface distance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_stabbing_voxelization(geometry, N, render_ratio=5):
    LARGE = 1e9
    RENDER_RESOLUTION = int(N * render_ratio)
    MAX_GRADIENT = 5.0 / RENDER_RESOLUTION

    # Initialize distance map: N x N x N, filled with -LARGE
    dist_map = [[[-LARGE for _ in range(N)] for _ in range(N)] for _ in range(N)]

    # 7 projection directions: 3 major axes and 4 cube diagonals [S1]
    directions = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)
    ]

    for dir_vec in directions:
        # 1. Extract depth maps and stencil buffers for this direction [S1]
        dm_min = [[0.0] * RENDER_RESOLUTION for _ in range(RENDER_RESOLUTION)]
        dm_max = [[0.0] * RENDER_RESOLUTION for _ in range(RENDER_RESOLUTION)]
        stencil_front = [[0] * RENDER_RESOLUTION for _ in range(RENDER_RESOLUTION)]
        stencil_back = [[0] * RENDER_RESOLUTION for _ in range(RENDER_RESOLUTION)]

        # OpenGL Pass 1: Back-face culling, stencil replace with 1
        # renderScene() with GL_BACK culling
        # glStencilFunc(GL_ALWAYS, 0x1, 0x1)
        # glReadPixels(GL_DEPTH_COMPONENT) -> dm_min
        # glReadPixels(GL_STENCIL_INDEX) -> stencil_front

        # OpenGL Pass 2: Front-face culling, stencil replace with 0
        # glCullFace(GL_FRONT)
        # glStencilFunc(GL_ALWAYS, 0x0, 0x0)
        # glDepthFunc(GL_GREATER) # Capture max depth [S1]
        # renderScene()
        # glReadPixels(GL_DEPTH_COMPONENT) -> dm_max
        # glReadPixels(GL_STENCIL_INDEX) -> stencil_back

        # 2. Iterate over all voxels [S1]
        for v_x in range(N):
            for v_y in range(N):
                for v_z in range(N):
                    # Transform voxel to unit cube [-1, 1]^3
                    unit_x = (v_x / (N - 1)) * 2.0 - 1.0
                    unit_y = (v_y / (N - 1)) * 2.0 - 1.0
                    unit_z = (v_z / (N - 1)) * 2.0 - 1.0

                    # Rotate to align projection direction with view axis (Z) [G]
                    dx, dy, dz = dir_vec
                    norm = math.sqrt(dx*dx + dy*dy + dz*dz)
                    dx, dy, dz = dx/norm, dy/norm, dz/norm
                    if abs(dz) < 0.9999:
                        u = (dy, -dx, 0)
                        u_norm = math.sqrt(u[0]**2 + u[1]**2)
                        u = (u[0]/u_norm, u[1]/u_norm, 0)
                    else:
                        u = (1, 0, 0)
                    v = (dy*u[2] - dz*u[1], dz*u[0] - dx*u[2], dx*u[1] - dy*u[0])
                    v_norm = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
                    v = (v[0]/v_norm, v[1]/v_norm, v[2]/v_norm)
                    px, py, pz = unit_x, unit_y, unit_z
                    rot_x = px*u[0] + py*u[1] + pz*u[2]
                    rot_y = px*v[0] + py*v[1] + pz*v[2]
                    rot_z = px*dx + py*dy + pz*dz

                    # Transform unit cube to raster coordinates [S1]
                    rast_x = (rot_x + 1.0) / 2.0 * RENDER_RESOLUTION
                    rast_y = (rot_y + 1.0) / 2.0 * RENDER_RESOLUTION
                    rast_z = rot_z

                    x = math.floor(rast_x)
                    y = math.floor(rast_y)

                    # Check validity of 4 surrounding raster pixels [S1]
                    valid = True
                    if x < 0 or x >= RENDER_RESOLUTION - 1 or y < 0 or y >= RENDER_RESOLUTION - 1:
                        valid = False
                    else:
                        for dx_idx in range(2):
                            for dy_idx in range(2):
                                if stencil_front[x + dx_idx][y + dy_idx] != 1 or stencil_back[x + dx_idx][y + dy_idx] != 1:
                                    valid = False
                                    break
                            if not valid:
                                break

                    if not valid:
                        depth_min = 0.0
                        depth_max = 1.0
                    else:
                        f1 = dm_min[x][y]
                        f2 = dm_min[x+1][y]
                        f3 = dm_min[x][y+1]
                        f4 = dm_min[x+1][y+1]

                        b1 = dm_max[x][y]
                        b2 = dm_max[x+1][y]
                        b3 = dm_max[x][y+1]
                        b4 = dm_max[x+1][y+1]

                        min_low = min(f1, f2, f3, f4)
                        min_high = max(f1, f2, f3, f4)
                        max_low = min(b1, b2, b3, b4)
                        max_high = max(b1, b2, b3, b4)

                        if (min_high - min_low > MAX_GRADIENT) or (max_high - max_low > MAX_GRADIENT):
                            depth_min = 0.0
                            depth_max = 1.0
                        else:
                            fx = rast_x - math.floor(rast_x)
                            fy = rast_y - math.floor(rast_y)
                            top = f1 * (1 - fx) + f2 * fx
                            bottom = f3 * (1 - fx) + f4 * fx
                            depth_min = top * (1 - fy) + bottom * fy

                            top = b1 * (1 - fx) + b2 * fx
                            bottom = b3 * (1 - fx) + b4 * fx
                            depth_max = top * (1 - fy) + bottom * fy

                    # Compute distance for current projection [S1]
                    midpoint = (depth_min + depth_max) / 2.0
                    if rast_z < midpoint:
                        dist = depth_min - rast_z
                    else:
                        dist = rast_z - depth_max

                    # Update distance map [S1]
                    current_dist = dist_map[v_x][v_y][v_z]
                    if (current_dist < 0 and dist > current_dist) or (dist > 0 and current_dist > dist):
                        dist_map[v_x][v_y][v_z] = dist

    return dist_map
```

**Edge Cases and Pitfalls:**
*   **Holes:** Rays passing through holes cause an odd number of intersections, leading to invalid votes. The method uses multiple projection directions to ensure that at least one direction classifies the voxel correctly as exterior if it is truly outside [S1].
*   **Double Holes:** In very rare cases, a ray passing through two holes may be incorrectly marked as valid. This has not been observed in realistic scenarios [S1].
*   **Thin Geometry:** Tee-like geometries or thin sheets cannot be reconstructed properly with uniform voxel resolution [S1]. High resolution leads to fragmentary models or unacceptable runtime [S1]. Using an iso-value $> 0$ reduces accuracy and shape quality [S1].
*   **Steep Gradients:** Large depth variations between adjacent pixels indicate the ray is near the object's boundary [S1]. These are treated as invalid to prevent interior voxels from receiving incorrect positive distance values [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On an SGI O2 with R12K, 300 MHz Processor and 512 MB RAM, the method reduces calculation time from several minutes (CPU-based scan-conversion) to less than a minute [S1]. For a $200^3$ voxel grid with 10% reduction: depth-map 1'35", dist-map 5'05", MC 2'15", QSlim 57" [S1].
*   **Strengths:** Fast hardware-accelerated implementation; robust repair of holes, nesting, and overlapping geometries [S1].
*   **Limitations:** Uniform resolution struggles with thin features; Marching Cubes generates excessive triangles requiring reduction (QSlim) [S1].

## Background
The method is a hardware-accelerated implementation of Nooruddin and Turk's ray-stabbing technique [S1]. Nooruddin and Turk originally described the method using a polygon scan-conversion algorithm [S1]. The implementation described in the source was developed at EADS Airbus for Virtual Reality model repair workflows [S1]. It uses QSlim for polygon reduction, chosen based on Cignoni et al's comparison showing QSlim offers a good trade-off between speed and accuracy [S1].

## Sources
[S1] Volumetric Model Repair for Virtual Reality Applications, https://doi.org/10.2312/egs.20011019, fetched 2026-10-26
