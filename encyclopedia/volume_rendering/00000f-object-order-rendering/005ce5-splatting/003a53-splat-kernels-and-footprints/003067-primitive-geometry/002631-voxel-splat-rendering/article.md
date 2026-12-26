# Voxel Splat Rendering

Also called: Interactive Splat Rendering with Alpha/Gamma Control, Interactive value selection rendering, Splatting (Object Order), Voxel splatting

## Overview
Voxel Splat Rendering is an object-order volume rendering technique where each voxel is projected onto the 2D image plane as a multipixel footprint (splat) and composited into the final image [S4, S5, unofficial]. It solves the problem of rendering large volumetric datasets interactively by replacing per-pixel ray traversal with per-voxel rasterization, allowing only relevant voxels to be processed [S3, unofficial]. Unlike ray casting, which samples along rays, splatting distributes voxel energy across multiple pixels using a footprint function, countering aliasing and holes inherent in discrete processing [S5, unofficial]. It differs from [Circle Splat Rendering](2981-circle-splat-rendering.md) primarily in the primitive shape (square/rectangular vs. circular) and from [Orthographic Voxel Sprite Rendering](16665-orthographic-voxel-sprite-rendering.md) by supporting perspective projection and explicit depth sorting [S1][S3, unofficial].

## How it works
**Inputs:**
*   3D volume dataset $V$ (voxel positions, values, opacities, normals) [S2, S3, unofficial].
*   Camera parameters (Model-View-Projection matrix, view vector) [G].
*   Rendering parameters: splat radius/size, alpha value, gamma value, anti-aliasing settings [S2, unofficial].

**Outputs:**
*   2D color image buffer $C_{out}$ and opacity buffer $\alpha_{out}$ [G].

**Data Structures:**
*   **Voxel:** Position $\mathbf{p}_i$, value $v_i$, opacity $\alpha_i$, normal $\mathbf{n}_i$ (optional, for shading/culling) [S2, S3, unofficial]. Normals can be quantized to 240 points stored in 1 byte [S2, unofficial].
*   **Footprint Table:** A 2D lookup table storing precomputed kernel weights or analytically integrated kernel values for rasterization [S3, unofficial].
*   **Image Buffer:** Accumulates color and opacity [G].

**Steps:**

1.  **Voxel Traversal and Culling:**
    Traverse the 3D dataset front to back [S6, unofficial]. Optionally cull voxels based on surface normals pointing away from the observer to reduce processing load by up to half [S3, unofficial]. For interactive selection, retrieve and decode only voxelsets within a pre-defined bounding box or matching selected color values [S2, unofficial].

2.  **Projection to Screen Space:**
    Transform each voxel's position $\mathbf{p}_i$ from object space to screen space using the Model-View-Projection (MVP) matrix and perspective division [G].
    *   For parallel projection, the footprint size is constant [S5, unofficial].
    *   For perspective projection, the footprint size varies with depth [S5, unofficial].

3.  **Footprint Evaluation:**
    Determine the axis-aligned bounding rectangle (AABB) of the projected voxel in screen space [S1].
    For each pixel $(u,v)$ within the AABB, evaluate the footprint function $F(u,v)$ [G]. This function represents the spatial weight of the voxel at that pixel [G].
    *   Commonly, a Gaussian kernel or similar radial decay is used [S5, unofficial].
    *   Alternatively, use a precomputed 2D lookup table where each entry stores the analytically integrated kernel function along a traversing ray [S3, unofficial].
    *   The contribution is highest at the center and drops off away from it [S6, unofficial].

4.  **Shading and Weighting (Optional):**
    If normals are available, compute shading weights to improve 3D perception [S2, unofficial] or handle multi-camera setups [S1].
    For multi-camera weighting (e.g., light fields), compute weights based on view and normal angles:
    $$ \text{dotV} = \mathbf{V}_{\text{toEye}} \cdot \mathbf{V}_{\text{toCamera}[i]} $$
    $$ \text{dotN} = \mathbf{n} \cdot \mathbf{V}_{\text{toCamera}[i]} $$
    $$ w_V = \begin{cases} \text{dotV}^4 & \text{if } \text{dotV} > 0.0 \\ 0.0 & \text{otherwise} \end{cases} $$
    $$ w_N = \begin{cases} \text{dotN}^4 & \text{if } \text{dotN} > 0.0 \\ 0.0 & \text{otherwise} \end{cases} $$
    $$ w_i = w_V \cdot w_N $$
    Normalize weights by dividing by the sum of all weights [S1].

5.  **Rasterization:**
    Render the voxel's footprint as a primitive (e.g., a quad split into two triangles) covering the AABB [S1]. Apply the footprint weights to the voxel's color and opacity.
    *   $C_{splat} = C_i \cdot F(u,v)$
    *   $\alpha_{splat} = \alpha_i \cdot F(u,v)$
    *   Apply gamma correction to reduce contribution from tissues with differing color densities [S2, unofficial].

6.  **Compositing:**
    Accumulate the splatted contribution into the image buffer using front-to-back alpha blending [S5, unofficial].
    $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
    $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
    Splatting can be performed front-to-back or back-to-front, though front-to-back is standard for correct transparency handling [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_splat_rendering(volume_data, camera_matrix, image_width, image_height):
    # Initialize buffers
    color_buffer = [[[0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    alpha_buffer = [[0.0 for _ in range(image_width)] for _ in range(image_height)]

    # Project voxels to screen space and sort by depth (back-to-front for front-to-back compositing) [G]
    projected_voxels = []
    for voxel in volume_data:
        # MVP transform and perspective division [G]
        x = camera_matrix[0][0]*voxel.pos.x + camera_matrix[0][1]*voxel.pos.y + camera_matrix[0][2]*voxel.pos.z + camera_matrix[0][3]
        y = camera_matrix[1][0]*voxel.pos.x + camera_matrix[1][1]*voxel.pos.y + camera_matrix[1][2]*voxel.pos.z + camera_matrix[1][3]
        z = camera_matrix[2][0]*voxel.pos.x + camera_matrix[2][1]*voxel.pos.y + camera_matrix[2][2]*voxel.pos.z + camera_matrix[2][3]
        w = camera_matrix[3][0]*voxel.pos.x + camera_matrix[3][1]*voxel.pos.y + camera_matrix[3][2]*voxel.pos.z + camera_matrix[3][3]
        if w <= 0.0: continue
        screen_u = (x / w) * 0.5 + 0.5
        screen_v = (y / w) * 0.5 + 0.5
        depth = z / w
        projected_voxels.append((screen_u, screen_v, depth, voxel))

    projected_voxels.sort(key=lambda p: p[2])

    for screen_u, screen_v, depth, voxel in projected_voxels:
        # Footprint radius scales with depth for perspective projection [S5, unofficial]
        radius = voxel.radius * (1.0 / depth) if depth > 0 else voxel.radius

        # Compute AABB
        min_u = max(0, int(screen_u - radius))
        max_u = min(image_width - 1, int(screen_u + radius))
        min_v = max(0, int(screen_v - radius))
        max_v = min(image_height - 1, int(screen_v + radius))

        if min_u > max_u or min_v > max_v:
            continue

        # Evaluate footprint and composite
        for v in range(min_v, max_v + 1):
            for u in range(min_u, max_u + 1):
                dist = ((u - screen_u)**2 + (v - screen_v)**2)**0.5
                # Gaussian footprint kernel [S5, unofficial]
                weight = max(0.0, 1.0 - dist / radius)
                if weight <= 0.0: continue

                splat_alpha = voxel.opacity * weight
                splat_color = [c * weight for c in voxel.color]

                current_alpha = alpha_buffer[v][u]
                # Front-to-back alpha blending [S5, unofficial]
                alpha_buffer[v][u] = current_alpha * (1.0 - splat_alpha) + splat_alpha
                color_buffer[v][u] = [
                    color_buffer[v][u][0] * (1.0 - splat_alpha) + splat_color[0] * splat_alpha,
                    color_buffer[v][u][1] * (1.0 - splat_alpha) + splat_color[1] * splat_alpha,
                    color_buffer[v][u][2] * (1.0 - splat_alpha) + splat_color[2] * splat_alpha
                ]

    return color_buffer
```

## Subtopics

### [Image-Space Sheet-Buffered Splatting Pipeline](8961-image-space-sheet-buffered-splatting-pipeline.md)
A GPU-based optimization that processes voxels in slabs parallel to the image plane, using sheet buffers to manage depth sorting and compositing entirely on the GPU, avoiding CPU-GPU bottlenecks.

### [Orthographic Voxel Sprite Rendering](16665-orthographic-voxel-sprite-rendering.md)
Projects voxels using parallel rays to create a flat billboard appearance, solving per-eye pixel shimmer in VR by rendering a single static image identical for both eyes.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot A)$, where $N$ is the number of voxels and $A$ is the average area (in pixels) covered by a splat [S3, unofficial]. Performance is acceptable even for single-pixel quads, though GPU rasterization is not always optimized for such small primitives [S1].
*   **Memory Complexity:** Image buffer requires $O(W \cdot H)$ memory for compositing, with optional sheet buffers for slab-based approaches [S3, unofficial].
*   **Performance:** Achieves interactive frame rates (e.g., 1.1 Hz on a 150MHz R4400 for a $256^3$ volume) with pre-processing [S3, unofficial]. Modern GPU implementations can handle giga-voxel resolutions with acceptable performance [S1].
*   **Strengths:** Only relevant voxels are projected, reducing data processing and storage needs [S3, unofficial]. Suitable for parallelization based on object-space subdivision [S3, unofficial]. Interactive value selection is efficient [S2, unofficial].
*   **Limitations:** Tends to blur object edges and reduce image contrast [S3, unofficial]. Discrete processing can produce holes on periphery or during extreme perspective projection, countered by footprint distribution [S5, unofficial]. Close-range views show rectangular block artifacts and pixelation [S1]. Requires extensive filtering, making it time-consuming for high-quality results [S3, unofficial].
*   **When to use:** Interactive visualization of large datasets and real-time applications where speed is prioritized over sharp edge fidelity [S3, unofficial].
*   **When not to use:** Applications requiring sharp, high-contrast edges or precise ray-cast accuracy [S3, unofficial].

## Background
Voxel Splat Rendering was first published by Westover in 1989 [S6, S3, unofficial]. It was introduced as an alternative to ray casting to achieve interactive frame rates by representing the volume as an array of overlapping basis functions (commonly Gaussian kernels) scaled by voxel values [S3, unofficial]. Westover's preferred approach summed voxel kernels within volume slices most parallel to the image plane, which was prone to brightness variations in animation [S3, unofficial]. Mueller later improved this with "image-aligned splatting," processing kernels within slabs aligned parallel to the image plane to eliminate brightness variations and allow variable DVRI interval distance [S3, unofficial]. The technique has been extended for interactive value selection, allowing users to click pixels to select/unselect colors and render corresponding voxelsets with alpha/gamma control [S2, unofficial].

## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01
[S2] Interactive Visualization of Very Large Datasets Using an Out-of-Core Point-based Approach, https://core.ac.uk/download/484268453.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] Volume Rendering concepts for 3D GEEKs., https://www.jch.com/jch/volurend.html, fetched 2026-10-27 (unofficial)
[S5] Indirect volume rendering, https://slidetodoc.com/direct-volume-rendering-what-is-volume-rendering-accumulate/, fetched 2026-10-29 (unofficial)
[S6] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
