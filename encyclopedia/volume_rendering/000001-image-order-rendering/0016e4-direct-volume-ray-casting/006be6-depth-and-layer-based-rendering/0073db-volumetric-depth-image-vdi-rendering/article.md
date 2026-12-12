# Volumetric Depth Image (VDI) Rendering

Also called: Raycasting of Volumetric Depth Images, VDI raycasting

## Overview
Volumetric Depth Image (VDI) rendering is a method for interactive visualization of large volumetric datasets by decoupling viewpoint changes from expensive volume rendering calculations [S1]. It achieves this by compositing pre-computed, view-dependent segments (supersegments) stored in a VDI structure, rather than integrating the volume rendering equation directly from raw data [S1]. Unlike standard ray casting which samples the volume grid, VDI rendering operates on a compressed representation where each ray is decomposed into opaque or semi-opaque intervals, enabling frame rates an order of magnitude higher than previous object-order VDI methods near the generation viewpoint [S1].

## How it works
**Inputs:**
- A Volumetric Depth Image (VDI) generated from a source viewpoint $V_0$ [S1].
- A target viewpoint $V_N$ and camera projection matrix [G].
- A transfer function (implicitly applied during VDI generation) [S1].

**Outputs:**
- A 2D image where each pixel $(u, v)$ contains the accumulated color and opacity from the VDI supersegments intersected by the ray corresponding to that pixel [S1].

**Data Structures:**
The VDI is structured as an array of lists, one per pixel in the generation viewport [S1].
- **VDI Structure**: An array of $N_L$ lists, where $N_L$ is the number of rays (viewport resolution) [S1].
- **Ray List ($L_i$)**: The list of supersegments for ray $i$ [S1].
- **Supersegment ($S_j^i$)**: Each element in $L_i$ represents a segment of the ray [S1]. It stores:
  - $f(S_j^i)$: Distance from the near-plane to the front face of the segment [S1].
  - $b(S_j^i)$: Distance from the near-plane to the back face of the segment [S1].
  - Accumulated color ($C$) and accumulated opacity ($\alpha$) between $f(S_j^i)$ and $b(S_j^i)$ [S1].
- **Constraints**:
  - $N_S$: The maximum number of supersegments allowed in each list $L_i$. This is a pre-set limit during VDI generation [S1].
  - Fully transparent regions are excluded from the VDI [S1].
  - Typically $N_L \gg N_S$ [S1].

**Algorithm Steps:**
The rendering process involves transforming the ray and VDI geometry into Normalized Device Coordinate (NDC) space to simplify intersection calculations, as supersegments form irregular pyramidal frustums in world space [S1].

1.  **Ray Initialization**: For each pixel $(u, v)$ in the target viewport, construct the ray origin $O$ and direction $D$ in world space [G].
2.  **NDC Transformation**: Convert the ray's start point (origin) and end point (a point far along the direction, or the near/far plane bounds) from world space to the NDC space of the generation viewpoint $V_0$ [S1].
3.  **Intersection Determination**: Step through the list $L_i$ (associated with the pixel's corresponding ray in the VDI) in NDC space. Determine the intersection points $S$ between the ray segment and the supersegments $S_j^i$ defined by their NDC depths [S1].
4.  **World Space Conversion**: Convert the determined intersection points $S$ back to world space coordinates [S1].
5.  **Length Calculation**: Determine the length of the intersection in world space using the converted points. This length corresponds to the physical distance along the ray covered by the supersegment [S1].
6.  **Compositing**: Composite the accumulated color and opacity of the intersecting supersegments into the final pixel color. Since the VDI stores pre-accumulated values, this step is a standard alpha compositing operation over the valid segments [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_vdi(vdi_lists, target_camera, gen_viewpoint):
    """
    Renders the scene using the Volumetric Depth Image.
    
    Args:
        vdi_lists: List of lists. vdi_lists[i] contains tuples (f, b, color, alpha).
        target_camera: Object with .get_ray(x, y), .near, .far, .resolution.
        gen_viewpoint: Object with .world_to_ndc(point) and .ndc_to_world_depth(ndc_z, origin, direction).
    
    Returns:
        image: 2D list of RGB pixel values.
    """
    height, width = target_camera.resolution
    image = [[0.0, 0.0, 0.0] for _ in range(height)]

    for y in range(height):
        for x in range(width):
            # 1. Ray Initialization & NDC Transformation
            origin, direction = target_camera.get_ray(x, y)
            near_world = origin + direction * target_camera.near
            far_world = origin + direction * target_camera.far
            near_ndc = gen_viewpoint.world_to_ndc(near_world)
            far_ndc = gen_viewpoint.world_to_ndc(far_world)

            # Map pixel to VDI ray index (assuming 1:1 mapping for simplicity)
            ray_idx = y * width + x
            segments = vdi_lists[ray_idx]

            # 2. Intersection Determination in NDC space
            intersecting = []
            for f, b, color, alpha in segments:
                # Check overlap between ray NDC interval [near_ndc.z, far_ndc.z] and segment [f, b]
                if b > near_ndc.z and f < far_ndc.z:
                    t_start_ndc = max(near_ndc.z, f)
                    t_end_ndc = min(far_ndc.z, b)
                    intersecting.append((t_start_ndc, t_end_ndc, color, alpha))

            # 3. & 4. World Space Conversion, Length Calculation & Compositing
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0

            for t_start_ndc, t_end_ndc, color, alpha in intersecting:
                # Convert NDC depths back to world space distances along the ray
                dist_start = gen_viewpoint.ndc_to_world_depth(t_start_ndc, origin, direction)
                dist_end = gen_viewpoint.ndc_to_world_depth(t_end_ndc, origin, direction)
                segment_length = dist_end - dist_start

                # Standard front-to-back compositing
                if alpha > 0.0:
                    acc_color[0] += color[0] * (1.0 - acc_alpha)
                    acc_color[1] += color[1] * (1.0 - acc_alpha)
                    acc_color[2] += color[2] * (1.0 - acc_alpha)
                    acc_alpha += alpha * (1.0 - acc_alpha)
                    if acc_alpha >= 1.0:
                        break

            image[y][x] = acc_color
    return image
```

**Parameters:**
- $N_S$: Maximum number of supersegments per ray. Pre-set during generation [S1].
- $N_L$: Number of lists (rays), determined by viewport resolution [S1].
- Sensitivity parameter: Controls the partitioning of rays into segments during VDI generation [S1].

**Edge Cases and Pitfalls:**
- **Irregular Geometry**: VDI segments are irregular pyramidal frustums in world space due to perspective projection, making direct intersection calculations complex. This is mitigated by performing intersections in NDC space [S1].
- **Viewpoint Dependency**: VDI quality degrades as the target viewpoint moves further from the generation viewpoint $V_0$ because the segments are optimized for $V_0$ [S1].
- **Transparent Regions**: Fully transparent regions are excluded from the VDI. The renderer must handle gaps between supersegments (empty space) appropriately, typically by skipping them or using a background color [S1].

## Operating characteristics
- **Performance**: Achieves frame rates an order of magnitude higher than previous object-order VDI rendering methods near the generation viewpoint [S1]. Reduces calculations and memory accesses compared to previous raycasting approaches [S1].
- **Scalability**: Designed to scale to large volumes and high-resolution (Full HD) displays [S1].
- **Memory**: The size of the VDI is determined by $N_L$ (viewport resolution) and $N_S$ (max supersegments per ray). Since $N_L \gg N_S$, the memory footprint is significantly smaller than storing the full volume grid for ray casting [S1].
- **Limitations**: Interactive frame rates at high resolutions were previously a struggle for VDI methods, though this algorithm addresses that [S1]. Quality is view-dependent; it is best suited for remote visualization where the client viewpoint is close to the server's generation viewpoint [S1].

## Background
VDI rendering was introduced by Frey et al. as a compact, view-dependent piecewise constant explorable representation of volumetric data [S1]. The method was developed to enable interactive visualization of large volumes at high frame rates by streaming pre-computed segments from a remote server [S1]. Previous works included equal-sized supersegments and opacity-equalized supersegments [S1]. The method described in this article improves upon these by simplifying intersection calculations via NDC space [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
