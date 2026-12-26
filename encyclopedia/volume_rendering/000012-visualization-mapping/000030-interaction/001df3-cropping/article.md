# Cropping
Also called: Axis-Aligned Bounding Box Cropping, Axis-Aligned Cropping, SetCroppingRegionPlanes, Slab Cropping, Slab-based cropping

## Overview
Cropping is a volume rendering interaction technique that restricts visualization to a specific region of interest by defining axis-aligned cut-planes along the three spatial dimensions [S1][S3, S4, unofficial]. It solves the problem of visual clutter and occlusion in dense volumetric datasets by allowing users to slice away outer layers to reveal internal structures [S1]. Unlike [Clipping](1444-clipping.md), which often implies arbitrary plane orientations or geometric masks, cropping is strictly axis-aligned relative to the volume's object coordinates, defining a rectilinear bounding box or a union/intersection of slabs [S3, S4, unofficial]. It builds on [Interaction](41-interaction.md) by exposing geometric parameters that modify the rendering pipeline's visibility logic [G].

## How it works
**Inputs and Outputs:**
*   **Input:** The volume dataset $V$ with dimensions $(N_x, N_y, N_z)$ and origin $O$ [S3, unofficial]. User-defined parameters: six coordinates $(x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max})$ defining the cropping region [S2, S3, unofficial].
*   **Output:** A rendered image where samples outside the defined region are excluded or assigned zero opacity [S3, S4, unofficial].

**Data Structures:**
The cropping region is stored as six scalar values representing the bounds along each axis [S3, unofficial]. In implementations like VTK, this is managed via a flag (e.g., `VTK_CROP_SUBVOLUME`) and coordinate registers [S2, unofficial].

**Steps:**
1.  **Define Slabs:** Define three axis-aligned slabs $S_x, S_y, S_z$ based on the user-provided bounds [S3, unofficial]:
    $$ S_x = \{ (x, y, z) \mid x_{min} \le x \le x_{max} \} $$
    $$ S_y = \{ (x, y, z) \mid y_{min} \le y \le y_{max} \} $$
    $$ S_z = \{ (x, y, z) \mid z_{min} \le z \le z_{max} \} $$
    [S3, unofficial]
2.  **Combine Slabs:** Determine the region of visibility $R$ by combining the slabs using logical operations (typically intersection, but unions and inverses are supported) [S3, unofficial]. For standard cropping, the visible region is the intersection:
    $$ R = S_x \cap S_y \cap S_z $$
    [S3, unofficial]
3.  **Visibility Test:** For each sample point $P=(x,y,z)$ along a ray, determine if $P \in R$ [S3, unofficial]. If $P \notin R$, the sample is excluded from visibility or assigned zero opacity [S3, S4, unofficial].
4.  **Render:** Render only the axis-aligned sets of voxels that fall within the defined region of visibility [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_box_intersection(ray_origin, ray_direction, x_min, x_max, y_min, y_max, z_min, z_max):
    t_min = -float('inf')
    t_max = float('inf')
    bounds = [(x_min, x_max), (y_min, y_max), (z_min, z_max)]
    for i in range(3):
        if abs(ray_direction[i]) < 1e-8:
            if ray_origin[i] < bounds[i][0] or ray_origin[i] > bounds[i][1]:
                return None, None
        else:
            t1 = (bounds[i][0] - ray_origin[i]) / ray_direction[i]
            t2 = (bounds[i][1] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max or t_max < 0:
        return None, None
    return t_min, t_max

def apply_transfer_function(value):
    return (0.5, 0.5, 0.5), 0.1

def render_cropped_volume(volume_data, camera, x_min, x_max, y_min, y_max, z_min, z_max):
    width, height = camera.screen_width, camera.screen_height
    image = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    for u in range(width):
        for v in range(height):
            ray_origin, ray_direction = camera.generate_ray(u, v)
            t_min, t_max = compute_box_intersection(ray_origin, ray_direction, x_min, x_max, y_min, y_max, z_min, z_max)
            if t_min is None or t_max is None:
                continue
            color = (0.0, 0.0, 0.0)
            alpha = 0.0
            t = t_min
            step = camera.step_size
            while t <= t_max:
                pos_x = ray_origin[0] + ray_direction[0] * t
                pos_y = ray_origin[1] + ray_direction[1] * t
                pos_z = ray_origin[2] + ray_direction[2] * t
                if not (x_min <= pos_x <= x_max and y_min <= pos_y <= y_max and z_min <= pos_z <= z_max):
                    t += step
                    continue
                value = volume_data.sample(pos_x, pos_y, pos_z)
                c, a = apply_transfer_function(value)
                color = (color[0] + c[0] * a * (1.0 - alpha), color[1] + c[1] * a * (1.0 - alpha), color[2] + c[2] * a * (1.0 - alpha))
                alpha = alpha + a * (1.0 - alpha)
                if alpha >= 1.0:
                    break
                t += step
            image[v][u] = color
    return image
```
[G] The pseudocode assumes standard front-to-back compositing. If cropping removes the front-most layers of the volume, the depth buffer from a pre-pass may be required to maintain correct depth ordering for subsequent rendering passes or transparency blending [S1].

**Parameters:**
*   $x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max}$: The six coordinates defining the cropping region. These may fall at arbitrary voxel positions [S3, unofficial].
*   **Cropping Flag:** A boolean or enum (e.g., `VTK_CROP_SUBVOLUME`) to enable/disable the feature [S2, unofficial].
*   **Partitioned Rendering Offset:** For partitioned volumes, the slab location is transformed relative to axis-aligned voxel sets using $D_{subj} = (D - OriginSub) \cdot N$, where $D$ is the cut-plane position, $OriginSub = (i(N_x-overlap), j(N_y-overlap), k(N_z-overlap))$ is the subvolume origin, and $N$ is the cut-plane normal [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Order:** When using cutting planes or cropping that removes front geometry, the depth texture from a pre-pass (e.g., front-face depth) is often required to maintain correct depth order during raycasting [S1].
*   **Arbitrary Positions:** Cropping planes may fall at arbitrary voxel positions, not just integer grid indices, requiring interpolation or careful boundary handling [S3, unofficial].

## Subtopics

### [Variance Clipping](1970-variance-clipping.md)
A history rectification technique for temporal anti-aliasing that constructs a tight bounding box based on color variance. It differs from standard cropping by using statistical distribution rather than fixed geometric bounds to discard ghosting artifacts.

### [Clipped Cropping Region Planes](2931-clipped-cropping-region-planes.md)
A preprocessing step that constrains user-defined cropping planes to the physical bounds of the volume dataset. It ensures geometric validity by intersecting user input with the volume's bounding box before rendering.

### [Clipping Geometry Illumination](6620-clipping-geometry-illumination.md)
A shading technique that replaces the volume gradient with the surface normal of the clipping geometry at the boundary. It solves lighting discontinuities at crop edges.

### [Clipping Cube and Cutting Plane Interaction](7062-clipping-cube-and-cutting-plane-interaction.md)
An interactive method using an axis-aligned Clipping Cube and arbitrary Cutting Plane, implemented via client-side widgets. It supports non-uniform resizing and renders context as contours.

### [Depth-based Clipping for Focus and Context Volume Rendering](7485-depth-based-clipping-for-focus-and-context-volume-rendering.md)
Decomposes rendering into high-quality focus and low-quality context regions using depth-based clipping and early-z rejection. It supports arbitrary convex clip objects.

### [Pre-integrated Clipping Boundary Handling](7867-pre-integrated-clipping-boundary-handling.md)
Handles artifacts at clip boundaries in pre-integrated rendering by mapping an opaque texture onto the clip geometry. It computes the optical contribution of the gap between the surface and first slice.

### [Camera and Clipping Setup](14782-camera-and-clipping-setup.md)
Defines initial camera parameters and clipping boundaries for focus+context rendering. It computes the view reference point as the center of focus clusters.

### [Plane-based Clipping](22849-plane-based-clipping.md)
A cropping technique using one or more arbitrary planes for cutaway views [G]. It differs from axis-aligned cropping by supporting arbitrary orientations [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of samples within the cropped region [G]. Cropping reduces the number of processed samples by excluding those outside the bounding box [S3, S4, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory for storing the six bounding coordinates [S3, unofficial].
*   **Strengths:** Simple to implement; allows users to see inside the volume [S3, unofficial].
*   **Limitations:** Cannot reveal structures hidden behind non-axis-aligned obstacles; may require multiple cropping operations or unions to select complex regions [S3, unofficial].
*   **When to Use:** When the user needs to inspect the interior of a volume or isolate a rectilinear region of interest [S1][S3, unofficial].
*   **When Not to Use:** When the region of interest has a complex, non-rectilinear shape; use [Plane-based Clipping](22849-plane-based-clipping.md) or [Clipping Geometry Illumination](6620-clipping-geometry-illumination.md) instead [G].

## Background
Cropping was introduced as a fundamental feature in real-time volume rendering systems such as VolumePro [S3, unofficial]. It is widely supported in visualization toolkits like VTK (via `SetCroppingRegionPlanes` and `SetCropping`) [S2, unofficial]. The technique is also described in patent literature for partitioned volume rendering, where it is used to define regions of interest in axis-aligned subvolumes [S4, unofficial].

## Sources
[S1] VolumeVisual: Design and Evaluation of an Educational Software Tool for Teaching and Learning Volume Visualization, https://doi.org/10.18260/1-2--38034, fetched 2026-10-26
[S2] kpengk/VolumeClipping, https://github.com/kpengk/VolumeClipping, fetched 2026-10-26 (unofficial)
[S3] [PDF] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S4] (12) United States Patent (10) Patent N0.: US 6,407,737 B1, https://vcg.seas.harvard.edu/publications/rendering-a-shear-warped-partitioned-volume-data-set/paper, fetched 2026-10-29 (unofficial)
