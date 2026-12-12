# Voxel Splat Rendering

Also called: Interactive Splat Rendering with Alpha/Gamma Control, Interactive value selection rendering, Splatting (Object Order), Voxel splatting

## Overview
Voxel Splat Rendering is an object-order volume rendering technique where each voxel is projected into screen space and blurred into a 2D footprint to spread its energy across multiple pixels, mitigating aliasing and sampling holes [S3, S4, S5, unofficial]. It differs from ray casting by processing data elements individually rather than per-pixel, and from [Circle Splat Rendering](2981-circle-splat-rendering.md) by using volumetric voxel primitives rather than point samples [S4, S5, unofficial].

## How it works
**Inputs:** 3D voxel grid (position, value, opacity, optional normal) [S1][S2, unofficial]; Camera parameters (Model-View-Projection matrix) [G].
**Outputs:** 2D image buffer (Color $C$, Opacity $\alpha$) [G].

**Data Structures:**
*   **Voxel:** Struct containing 3D position $\mathbf{p}$, scalar value $v$, opacity $\alpha$, and optional normal $\mathbf{n}$ [G].
*   **Footprint Table:** 2D array mapping radial distance to kernel weight values; entries store the analytically integrated kernel function along a traversing ray [S3, unofficial].
*   **Image Buffer:** Array of $(C, \alpha)$ pairs for each pixel [G].

**Steps:**
1.  **Traversal:** Traverse the 3D dataset front-to-back to ensure correct compositing order or enable early termination [S5, S6, unofficial].
2.  **Culling:** Cull voxels outside the view frustum [G]. Optionally cull voxels with normals pointing away from the observer to reduce processing by up to half [S3, unofficial].
3.  **Projection:** Transform voxel center $\mathbf{p}_{obj}$ to screen space $\mathbf{p}_{screen}$ using the MVP matrix and perspective division [G].
4.  **Footprint Determination:** Determine the 2D footprint area. For parallel projection, the footprint is constant per voxel [S5, unofficial]. For perspective, it varies. The footprint is defined as an axis-aligned bounding rectangle [S1] or ellipse [S4, unofficial] covering the splat's influence.
5.  **Shading & Weighting:** Calculate the voxel's color and opacity contribution. If normals are available, shade the voxel using view and normal angles [S1]:
    $$ w_V = \max(0, \mathbf{V}_{toEye} \cdot \mathbf{V}_{toCamera})^4 $$
    $$ w_N = \max(0, \mathbf{Normal} \cdot \mathbf{V}_{toCamera})^4 $$
    $$ weight = w_V \cdot w_N $$
    Normalize weights by dividing by the sum of all weights [S1]. Apply alpha/gamma correction to reduce contributions from tissues with differing densities [S2, unofficial].
6.  **Rasterization (Splatting):** For each pixel $(u,v)$ within the footprint bounds:
    Retrieve the footprint weight $F(u,v)$ from the lookup table based on the analytically integrated kernel function along the traversing ray [S3, unofficial].
    Calculate splat opacity: $\alpha_{splat} = \alpha_{voxel} \cdot F(u,v)$ [G].
    Calculate splat color: $C_{splat} = C_{voxel} \cdot F(u,v)$ [G].
7.  **Compositing:** Accumulate the splat into the image buffer using front-to-back alpha blending [S5, unofficial]:
    $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
    $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
    where $C_{in}, \alpha_{in}$ are the current buffer values [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2): return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
def normalize(v):
    l = math.sqrt(dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0,0,0)
def distance(p1, p2): return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

GAMMA = 2.2
EPSILON = 1e-6

def project_to_screen(p, mvp):
    # MVP transform and perspective division [G]
    p_h = (
        mvp[0][0]*p[0] + mvp[0][1]*p[1] + mvp[0][2]*p[2] + mvp[0][3],
        mvp[1][0]*p[0] + mvp[1][1]*p[1] + mvp[1][2]*p[2] + mvp[1][3],
        mvp[2][0]*p[0] + mvp[2][1]*p[1] + mvp[2][2]*p[2] + mvp[2][3],
        mvp[3][0]*p[0] + mvp[3][1]*p[1] + mvp[3][2]*p[2] + mvp[3][3]
    )
    return (p_h[0]/p_h[3], p_h[1]/p_h[3])

def get_footprint_radius(voxel, cam):
    return voxel.radius if cam.orthographic else voxel.radius * cam.focal_length / cam.z_depth

def get_axis_aligned_bbox(center, radius):
    return (center[0]-radius, center[1]-radius, center[0]+radius, center[1]+radius)

def in_frustum(pos, cam):
    return -1.0 <= pos[0] <= 1.0 and -1.0 <= pos[1] <= 1.0 and 0.0 <= pos[2] <= 1.0

def voxel_splat_render(voxels, camera, footprint_table, image_buffer):
    # Sort voxels front-to-back based on camera depth [S5, S6, unofficial]
    sorted_voxels = sorted(voxels, key=lambda v: dot(v.position, camera.eye_position))

    for voxel in sorted_voxels:
        # 1. Culling
        if not in_frustum(voxel.position, camera):
            continue
        if voxel.has_normal and dot(voxel.normal, camera.view_direction) < 0:
            continue # Back-face culling [S3, unofficial]

        # 2. Projection
        screen_pos = project_to_screen(voxel.position, camera.mvp_matrix)

        # 3. Determine Footprint Bounds
        footprint_radius = get_footprint_radius(voxel, camera)
        bbox = get_axis_aligned_bbox(screen_pos, footprint_radius)

        # 4. Shading & Weighting
        color = voxel.value
        opacity = voxel.opacity

        # Optional normal-based weighting [S1]
        if voxel.has_normal:
            v_to_eye = normalize((camera.eye_position[0]-voxel.position[0], camera.eye_position[1]-voxel.position[1], camera.eye_position[2]-voxel.position[2]))
            v_to_camera = v_to_eye
            dot_v = max(0.0, dot(v_to_eye, v_to_camera))
            dot_n = max(0.0, dot(voxel.normal, v_to_camera))
            weight = pow(dot_v, 4) * pow(dot_n, 4)
            color = color * weight
            opacity = opacity * weight

        # Gamma correction [S2, unofficial]
        color = pow(color, 1.0 / GAMMA)

        # 5. Rasterize Footprint
        for y in range(int(bbox[1]), int(bbox[3]) + 1):
            for x in range(int(bbox[0]), int(bbox[2]) + 1):
                # Get footprint weight from table based on analytically integrated kernel [S3, unofficial]
                dist = distance(screen_pos, (x, y))
                footprint_weight = footprint_table.sample(dist)

                if footprint_weight < EPSILON:
                    continue

                # Calculate splat contribution
                splat_alpha = opacity * footprint_weight
                splat_color = color * footprint_weight

                # 6. Composite (Front-to-back alpha blending [G])
                current_alpha = image_buffer[y, x].alpha
                current_color = image_buffer[y, x].color

                new_alpha = current_alpha * (1.0 - splat_alpha) + splat_alpha
                new_color = current_color * (1.0 - splat_alpha) + splat_color * splat_alpha

                image_buffer[y, x] = (new_color, new_alpha)
```

**Parameters:**
*   **Footprint Kernel:** Typically Gaussian [S3, S5, unofficial].
*   **Power Exponent:** 4 for normal/view weighting [S1].
*   **Gamma:** Interactive parameter [S2, unofficial].
*   **Point Size:** Interactive parameter, fixed or distance-dependent [S2, unofficial].

**Edge Cases:**
*   **Holes:** Discrete processing causes holes on periphery or in extreme perspective [S5, unofficial]. Countered by distributing energy across multiple pixels via footprint table [S5, unofficial].
*   **Aliasing:** Minor aliasing artifacts similar to non-anti-aliased triangles [S1].
*   **Block Artifacts:** Close-range views show rectangular block artifacts and pixelation from finite RGB resolution [S1].

## Subtopics

### [Image-Space Sheet-Buffered Splatting Pipeline](8961-image-space-sheet-buffered-splatting-pipeline.md)
A GPU-based variant that processes voxels in slabs parallel to the image plane, using sheet buffers to avoid CPU-GPU bottlenecks and supporting perspective projection with explicit depth sorting.

### [Orthographic Voxel Sprite Rendering](16665-orthographic-voxel-sprite-rendering.md)
Projects voxels onto a 2D sprite plane using parallel rays to create a static billboard, solving per-eye pixel shimmer in VR by rendering a single image for both eyes.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of voxels projected onto the screen. Performance is acceptable for typical views, but close-range views or high zoom factors can cause each splat to cover hundreds of pixels, increasing processing load [S1][S3, unofficial].
*   **Memory Complexity:** Requires storage for the voxel grid and the footprint lookup table [S3, unofficial].
*   **Performance:** Achieves interactive rates (e.g., 1.1 Hz on a 150MHz R4400 for 256^3 volume) with pre-processing [S3, unofficial]. GPU rasterization of single-pixel quads is not always optimized but performance remains acceptable [S1].
*   **Strengths:** Only relevant voxels are projected, reducing data processing/storage needs [S3, unofficial]. Suitable for parallelization based on object-space subdivision [S3, unofficial]. Allows interactive selection of voxelsets and fine-tuning via alpha/gamma [S2, unofficial].
*   **Limitations:** Tends to blur object edges and reduce image contrast [S3, unofficial]. Requires extensive filtering, making it time-consuming [S3, unofficial]. Prone to brightness variations in animation if not using image-aligned splatting [S3, unofficial].
*   **When to use:** Interactive visualization, large datasets where only parts are relevant, VR applications requiring stable stereo images (via Orthographic variant) [S1][S2, unofficial].

## Background
First published by Westover [S3, S6, unofficial]. It was introduced as an alternative to ray casting to improve performance by representing the volume as an array of overlapping basis functions (Gaussian kernels) [S3, S4, unofficial]. Mueller later improved the technique with "image-aligned splatting" to eliminate brightness variations in animation [S3, unofficial]. It is widely used in interactive volume visualization systems [S2, S3, unofficial].

## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01
[S2] Interactive Visualization of Very Large Datasets Using an Out-of-Core Point-based Approach, https://core.ac.uk/download/484268453.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] Volume Rendering concepts for 3D GEEKs., https://www.jch.com/jch/volurend.html, fetched 2026-10-27 (unofficial)
[S5] Indirect volume rendering, https://slidetodoc.com/direct-volume-rendering-what-is-volume-rendering-accumulate/, fetched 2026-10-29 (unofficial)
[S6] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
