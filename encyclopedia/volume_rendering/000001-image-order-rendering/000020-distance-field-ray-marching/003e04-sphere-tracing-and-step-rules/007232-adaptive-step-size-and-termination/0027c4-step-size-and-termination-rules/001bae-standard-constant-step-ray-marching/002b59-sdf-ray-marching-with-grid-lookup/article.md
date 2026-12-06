# SDF Ray Marching with Grid Lookup

Also called: Camera ray intersection via ray marching, GPU Raytracing of SDF via 3D Texture, Intersect kernel, Raymarching with Pre-sampled SDF, Voxel-based SDF Rendering, camera ray marching

## Overview
This method renders a Signed Distance Field (SDF) by sampling a pre-computed 3D grid along camera rays to find the first intersection with the zero-level set [S2, unofficial][S3, unofficial]. It builds on [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by replacing the implicit function evaluation with a discrete grid lookup and trilinear interpolation [S2, unofficial]. It sets itself apart from sibling methods like [Iteration-Based Coloring](1244-iteration-based-coloring.md) by explicitly solving for the geometric intersection point rather than coloring based on iteration counts, and from [Step Size Selection](2331-step-size-selection.md) by using the SDF value itself as the step size heuristic within a fixed-step loop [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `grid`: A 3D tensor or texture of resolution `grid_res_x` $\times$ `grid_res_y` $\times$ `grid_res_z`. Each voxel stores the SDF distance (float) and optionally material properties (color, roughness) [S2, unofficial][S3, unofficial].
    *   `origins`: Array of ray origins, shape $(N, 3)$ [S2, unofficial].
    *   `directions`: Array of ray directions, shape $(N, 3)$ [S2, unofficial].
    *   `origin_image_distances`: Array of distances from camera origin to the near clipping plane or bounding box entry, shape $(N)$ [S2, unofficial].
    *   `pixel_distances`: Array of distances from camera origin to the far clipping plane or bounding box exit, shape $(N)$ [S2, unofficial].
    *   `bounding_box_min`, `bounding_box_max`: Axis-aligned bounding box (AABB) coordinates defining the spatial extent of the SDF grid [S2, unofficial].
*   **Outputs:**
    *   `voxel_position`: The integer voxel coordinates of the intersection, shape $(N, 3)$ [S2, unofficial].
    *   `intersection_pos`: The continuous 3D coordinates of the intersection, shape $(N, 3)$ [S2, unofficial].
    *   `gotten_result`: Boolean flag indicating if an intersection was found [S2, unofficial].

**Data Structures:**
The SDF is stored in a 3D grid. In GPU implementations, this is typically a `3D Texture` or `image3D` [S3, unofficial][S4, unofficial]. Each sample contains the distance value and material properties [S3, unofficial]. The grid is indexed by integer voxel coordinates, clamped to `[0, grid_res - 1]` [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** For each ray $i$, initialize `depth = 0`, `gotten_result = 0`, and `first_time = true` [S2, unofficial].
2.  **Marching Loop:** Iterate up to `max_steps` (typically 1000) [S2, unofficial]:
    a.  **Ray Position:** Calculate the current 3D point $P$ along the ray:
        $$P = \text{origins}[i] + \text{depth} \times \text{directions}[i]$$
        [S2, unofficial]
    b.  **Grid Lookup (ValueAt):** Evaluate the SDF distance $d$ at $P$ using trilinear interpolation [S2, unofficial][S3, unofficial].
        i.  Transform $P$ into the local space of the voxel grid if necessary [S4, unofficial].
        ii. Compute fractional coordinates $(tx, ty, tz)$ relative to the grid bounds [S2, unofficial].
        iii. Perform trilinear interpolation:
        1.  Interpolate along X to get intermediate values $c_{01}, c_{23}, c_{45}, c_{67}$ [S2, unofficial].
        2.  Interpolate along Y to get $c_0, c_1$ [S2, unofficial].
        3.  Interpolate along Z for the final distance $d$ [S2, unofficial].
    c.  **Exit Check:** If the point is outside the grid bounds (indicated by $d = -1$ or explicit boundary check), set `voxel_position` and `intersection_pos` to -1, set `gotten_result = 1`, and break [S2, unofficial].
    d.  **Intersection Check:** If $d < \text{pixel\_distances}[i] / \text{origin\_image\_distances}[i] \times \text{depth}$ AND $d \neq 0$ (truthy), an intersection is detected [S2, unofficial].
        i.  Set `voxel_position` to $\lfloor P \rfloor$ clamped to `grid_res - 1` [S2, unofficial].
        ii. Set `intersection_pos` to $P$ [S2, unofficial].
        iii. Set `gotten_result = 1` and break [S2, unofficial].
    e.  **Step Advance:** If no intersection, advance `depth` by the SDF distance value $d$ (assuming $d > 0$) [S3, unofficial]. Note: [S1] uses a fixed step count of 256 steps for the entire ray, implying a fixed step size derived from the bounding box or max distance, whereas [S2, unofficial] uses the SDF value as the step size [S1][S2, unofficial].
3.  **Normal and Lighting:** If `gotten_result` is true, compute the surface normal using the gradient of the SDF (or from the voxel neighbors) and apply lighting using the material properties stored in the closest voxel [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_ray_march_grid_lookup(origins, directions, grid, grid_res, bounding_box_min, bounding_box_max, origin_image_distances, pixel_distances, max_steps=1000):
    """
    Ray march through a 3D SDF grid to find intersections.
    """
    N = len(origins)
    voxel_positions = [[-1.0, -1.0, -1.0] for _ in range(N)]
    intersection_positions = [[-1.0, -1.0, -1.0] for _ in range(N)]
    gotten_results = [False] * N

    for i in range(N):
        origin = origins[i]
        direction = directions[i]
        depth = 0.0
        gotten_results[i] = False
        
        for step in range(max_steps):
            # 1. Calculate current point
            current_point = [origin[0] + depth * direction[0], 
                             origin[1] + depth * direction[1], 
                             origin[2] + depth * direction[2]]
            
            # 2. Check bounds / Exit
            if not is_inside_bounding_box(current_point, bounding_box_min, bounding_box_max):
                voxel_positions[i] = [-1.0, -1.0, -1.0]
                intersection_positions[i] = [-1.0, -1.0, -1.0]
                gotten_results[i] = True
                break
            
            # 3. Evaluate SDF via Trilinear Interpolation
            # Transform to grid local space if needed [S4, unofficial]
            # Compute fractional coordinates tx, ty, tz
            tx = (current_point[0] - bounding_box_min[0]) / (bounding_box_max[0] - bounding_box_min[0]) * (grid_res[0] - 1)
            ty = (current_point[1] - bounding_box_min[1]) / (bounding_box_max[1] - bounding_box_min[1]) * (grid_res[1] - 1)
            tz = (current_point[2] - bounding_box_min[2]) / (bounding_box_max[2] - bounding_box_min[2]) * (grid_res[2] - 1)
            
            # Trilinear Interpolation [S2, unofficial]
            # Get 8 corner values from grid
            ix, iy, iz = int(tx), int(ty), int(tz)
            fx, fy, fz = tx - ix, ty - iy, tz - iz
            
            # Clamp indices to grid bounds
            ix = clamp(ix, 0, grid_res[0] - 1)
            iy = clamp(iy, 0, grid_res[1] - 1)
            iz = clamp(iz, 0, grid_res[2] - 1)
            
            # Helper to get grid value with clamping
            def get_voxel(x, y, z):
                x = clamp(x, 0, grid_res[0] - 1)
                y = clamp(y, 0, grid_res[1] - 1)
                z = clamp(z, 0, grid_res[2] - 1)
                return grid[x][y][z]
                
            v000 = get_voxel(ix, iy, iz)
            v100 = get_voxel(ix + 1, iy, iz)
            v010 = get_voxel(ix, iy + 1, iz)
            v110 = get_voxel(ix + 1, iy + 1, iz)
            v001 = get_voxel(ix, iy, iz + 1)
            v101 = get_voxel(ix + 1, iy, iz + 1)
            v011 = get_voxel(ix, iy + 1, iz + 1)
            v111 = get_voxel(ix + 1, iy + 1, iz + 1)
            
            # Interpolate along X
            c01 = lerp(v000, v100, fx)
            c23 = lerp(v010, v110, fx)
            c45 = lerp(v001, v101, fx)
            c67 = lerp(v011, v111, fx)
            
            # Interpolate along Y
            c0 = lerp(c01, c23, fy)
            c1 = lerp(c45, c67, fy)
            
            # Interpolate along Z
            distance = lerp(c0, c1, fz)
            
            # 4. Check for Exit (distance == -1) [S2, unofficial]
            if distance == -1.0:
                voxel_positions[i] = [-1.0, -1.0, -1.0]
                intersection_positions[i] = [-1.0, -1.0, -1.0]
                gotten_results[i] = True
                break
                
            # 5. Check for Intersection [S2, unofficial]
            threshold = pixel_distances[i] / origin_image_distances[i] * depth
            if distance < threshold and distance != 0.0:
                voxel_positions[i] = [clamp(int(current_point[0]), 0, grid_res[0]-1), 
                                      clamp(int(current_point[1]), 0, grid_res[1]-1), 
                                      clamp(int(current_point[2]), 0, grid_res[2]-1)]
                intersection_positions[i] = current_point
                gotten_results[i] = True
                break
            
            # 6. Step Advance [S3, unofficial]
            if distance > 0:
                depth += distance
            else:
                depth += abs(distance) # [G] Guard against infinite loop if inside object

    return voxel_positions, intersection_positions, gotten_results

def is_inside_bounding_box(point, min_b, max_b):
    return (point[0] >= min_b[0] and point[0] <= max_b[0] and
            point[1] >= min_b[1] and point[1] <= max_b[1] and
            point[2] >= min_b[2] and point[2] <= max_b[2])

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def lerp(a, b, t):
    return a + t * (b - a)
```

**Parameters:**
*   `max_steps`: Maximum number of marching steps per ray. Default: 1000 [S2, unofficial].
*   `grid_res_x, grid_res_y, grid_res_z`: Resolution of the SDF grid [S2, unofficial].
*   `bounding_box_min/max`: Coordinates defining the AABB of the SDF grid [S2, unofficial].
*   `VK_FILTER_LINEAR`: Sampler filter setting for interpolation in Vulkan implementations [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Underestimation:** If the SDF underestimates the distance to the surface, "stairs" artifacts appear on flat surfaces viewed at an angle. The SDF must always equal or underestimate the true distance [S3, unofficial].
*   **Insufficient LOD:** Trilinear interpolation on a coarse grid leads to rounded corners [S3, unofficial].
*   **Boundary Conditions:** Points outside the grid must be handled explicitly to avoid out-of-bounds memory access [S2, unofficial].

## Subtopics

### [Raycasting with Irregular Grid Interpolation](12445-raycasting-with-irregular-grid-interpolation.md)
This method extends SDF ray marching to handle hierarchical voxel grids with varying resolutions. It solves the problem of evaluating the SDF at arbitrary points near boundaries between different resolution levels, where standard tri-linear interpolation is invalid. It sets itself apart from its parent by replacing the uniform interpolation kernel with a local polynomial fit derived from a linear system, ensuring continuity across resolution boundaries.

### SDF Voxel Grid Rendering
This variant renders the SDF voxel grid by looking up the value stored in the cell the ray is currently positioned in, after transforming the ray position into the local space of the voxel grid [S4, unofficial]. It transforms the ray position to calculate the correct voxel index and samples the grid as a texture using `VK_FILTER_LINEAR` to automatically interpolate distance values between voxels, resulting in a smooth SDF [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of rays (pixels) and $S$ is the number of steps per ray (typically 1000 or 256) [S1][S2, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the volume of the SDF grid ($grid\_res_x \times grid\_res_y \times grid\_res_z$) [S2, unofficial][S3, unofficial].
*   **Performance:** GPU-accelerated using 3D textures allows for parallel ray processing [S3, unofficial]. It is faster than building detailed meshes for real-time preview during SDF loading [S3, unofficial].
*   **Strengths:** Real-time rendering capability; simple implementation; smooth surfaces via interpolation [S3, unofficial][S4, unofficial].
*   **Limitations:** Resolution-dependent artifacts (stairs, rounded corners) if grid is coarse [S3, unofficial]; requires pre-computation of the SDF grid [S4, unofficial]; fixed step count or SDF-dependent step size may lead to inefficiency in empty space [S1][S3, unofficial].
*   **When to use:** Real-time visualization of SDFs; scenes with smooth, implicit surfaces; when meshing is too slow [S3, unofficial].
*   **When not to use:** Not given in the sources.

## Background
This method is a standard technique in GPU ray tracing for implicit surfaces. It is widely used in real-time SDF viewers and neural SDF reconstruction pipelines [S2, unofficial][S3, unofficial]. It is implemented in GLSL shaders and Vulkan compute shaders [S3, unofficial][S4, unofficial].

## Sources
[S1] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26
[S2] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
[S3] yeicor/sdf-viewer, https://github.com/yeicor/sdf-viewer, fetched 2026-10-27 (unofficial)
[S4] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
