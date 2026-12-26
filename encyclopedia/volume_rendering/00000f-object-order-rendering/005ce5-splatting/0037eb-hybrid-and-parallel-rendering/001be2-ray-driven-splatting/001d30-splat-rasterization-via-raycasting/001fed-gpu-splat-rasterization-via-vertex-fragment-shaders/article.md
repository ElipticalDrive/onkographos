# GPU Splat Rasterization via Vertex/Fragment Shaders

Also called: Point Primitive Splatting, Shader-based Splatting, Splat Rendering via OpenGL ES 2.0

## Overview
This method implements splat rasterization on GPUs by simulating a dedicated rasterization unit using standard graphics pipeline stages: vertex shaders for transformation and bounding box calculation, point primitives for fragment generation, and fragment shaders for kernel evaluation and depth computation [S2]. It solves the problem of efficiently rendering textured splats using standard hardware primitives [S2]. It differs from standard splatting by computing the inverse mapping matrix and conservative bounding box in the vertex shader, and differs from the fragment-based approach [Single-pass vertex-based multi-view PBR](23102-single-pass-vertex-based-multi-view-pbr.md) by shifting the ray-splat intersection calculation to the vertex stage, resulting in a conceptually elegant but performance-limited implementation due to hardware architecture constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of splats, each defined by its 3D center, major axis, minor axis, and texture coordinates for the center and axis endpoints [S1].
*   **Output:** A rasterized image with correct depth and color, where splats are blended according to their projected 2D ellipses [S2].

**Data Structures:**
Each textured splat carries 15 floating-point values [S1]:
1.  Center: 3 floats ($x, y, z$).
2.  Major axis: 3 floats ($u_x, u_y, u_z$).
3.  Minor axis: 3 floats ($v_x, v_y, v_z$).
4.  Texture coordinates of center: 2 floats ($tc_{cx}, tc_{cy}$).
5.  Texture coordinates of major axis endpoint: 2 floats ($tc_{ux}, tc_{uy}$).
6.  Texture coordinates of minor axis endpoint: 2 floats ($tc_{vx}, tc_{vy}$).

**Steps:**

1.  **Vertex Shader: Transformation and Bounding Box**
    *   Translate the center and endpoints of the axes from 3D to window coordinates [S1].
    *   Compute the projected axes $\text{projU}$ and $\text{projV}$ [S1]. Note that these may be conjugated radii rather than the main axes of the ellipse [S1].
    *   Build the matrix $M = [\text{projU} \quad \text{projV}]$ [S1].
    *   Compute the Singular Value Decomposition (SVD) $U \Sigma V^T$ of $M$ [S1].
    *   Obtain the ellipse axes as the columns of $U \Sigma$ [S1].
    *   Compute the length of the major semiaxis $k_{u0i} = \sqrt{P_u^2 + P_v^2} / (1 - \epsilon_i^2)$, where $\epsilon_i$ is the averaged eccentricity [S1].
    *   Derive the length of the minor semiaxis $k_{v0i} = \sqrt{1 - \epsilon_i^2} \cdot k_{u0i}$ [S1].
    *   Compute the size of the splat-allocated screen area, ensuring it can be displayed inside the viewport [S1].
    *   Compute the inverse mapping matrix $\mathbf{N}_k$ defining the inverse mapping $M_k^{-1}$ [S2].
    *   Compute a conservative 2D axis-aligned bounding box (AABB) of the projected splat [S2].
    *   Set the position of the point primitive to the center of the bounding box and the size to the largest dimension of the box [S2].
    *   Compute scaling factors for translating screen coordinates into texture coordinates [S1].

2.  **Fragment Shader: Kernel Evaluation and Depth**
    *   Transmit the matrix $\mathbf{N}_k$ to the fragment shader as three column vectors [S2].
    *   Determine if the current fragment belongs to the interior of the ellipse [S1]. Discard if not [S1].
    *   For interior fragments, calculate texture coordinates using the pre-computed window-to-texture scaling factors [S1].
    *   Fetch color from the texture atlas [S1].
    *   Precompute the 2D reconstruction kernel in a 2D texture [S2].
    *   Retrieve the weight $r_0(x)$ via a single projective texture fetch [S2].
    *   Extract the accurate window-space depth value from the fourth component of the matrix product result [S2].
    *   Discard fragments outside the splat using the alpha test unit [S2].
    *   Multiply attributes by the weight and accumulate them using the blending unit [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard linear algebra and vector operations assumed [G]
def mad(a, b, c):
    return a * b + c

def vertex_shader(splat_data):
    # splat_data: center(3), major_axis(3), minor_axis(3),
    #             tc_center(2), tc_major_end(2), tc_minor_end(2)
    # 1. Transform to window coordinates (standard MVP transform) [G]
    center_w = mvp_transform(splat_data.center)
    major_end_w = mvp_transform(splat_data.center + splat_data.major_axis)
    minor_end_w = mvp_transform(splat_data.center + splat_data.minor_axis)

    # 2. Compute projected axes (conjugated radii) [S1]
    projU = major_end_w - center_w
    projV = minor_end_w - center_w

    # 3. SVD to find ellipse axes [S1]
    U, Sigma, Vt = svd([projU, projV])
    ellipse_axes = U * Sigma

    # 4. Conservative 2D AABB [S2]
    min_x = min(center_w.x, major_end_w.x, minor_end_w.x)
    max_x = max(center_w.x, major_end_w.x, minor_end_w.x)
    min_y = min(center_w.y, major_end_w.y, minor_end_w.y)
    max_y = max(center_w.y, major_end_w.y, minor_end_w.y)

    bbox_center = vec2((min_x + max_x) / 2, (min_y + max_y) / 2)
    bbox_size = max(max_x - min_x, max_y - min_y)

    # 5. Compute inverse mapping matrix N_k [S2]
    N_k = compute_inverse_mapping_matrix(projU, projV, center_w)

    # 6. Compute scaling factors for texture coordinates [S1]
    scale_x = (max_x - min_x) / texture_width
    scale_y = (max_y - min_y) / texture_height

    return bbox_center, bbox_size, N_k, scale_x, scale_y, splat_data.tc_center

def fragment_shader(v_out, frag_pos):
    bbox_center, bbox_size, N_k, scale_x, scale_y, tc_center = v_out

    # 1. Bounding box check [S2]
    if not is_inside_bbox(frag_pos, bbox_center, bbox_size):
        discard()

    # 2. Ellipse check & depth using N_k [S2]
    # N_k is transmitted as three column vectors
    p = frag_pos - bbox_center
    # Matrix multiplication using two MAD instructions [S2]
    res = mad(N_k.col1, p.x) + mad(N_k.col2, p.y)
    depth = res.w  # Fourth component of the matrix product [S2]

    # Check if fragment is inside the ellipse [S1]
    if res.x**2 + res.y**2 > 1.0:
        discard()

    # 3. Calculate texture coordinates [S1]
    tex_u = tc_center.x + (frag_pos.x - bbox_center.x) * scale_x
    tex_v = tc_center.y + (frag_pos.y - bbox_center.y) * scale_y

    # 4. Fetch weight and color [S1, S2]
    weight = texture_fetch(kernel_texture, vec2(tex_u, tex_v))
    color = texture_fetch(color_atlas, vec2(tex_u, tex_v))

    # 5. Alpha test & blending [S2]
    if weight == 0.0:
        discard()

    return color * weight, depth, weight
```

**Parameters:**
*   **Kernel Texture Size:** Not given in the sources.
*   **Eccentricity ($\epsilon_i$):** Averaged eccentricity of the splat [S1].
*   **Tile Size:** 128x128, 256x256, 512x512, 1024x512, 1024x1024 [S3].

**Edge Cases and Pitfalls:**
*   **Aliasing:** In case of minification and high frequencies, resampling filters may miss pixels leading to aliasing artifacts [S2]. This can be overcome by band-limiting reconstruction kernels by convolution with a screen-space pre-filter [S2].
*   **CUDA Atomics:** CUDA does not expose atomics on textures directly; they are accessible via the 'sured' instruction using inline PTX code [S3].
*   **Performance:** On GTX 970, pure OpenGL-based rendering is always faster than CUDA splatting [S3].

## Subtopics

### [Single-Stage Splat Vertex Shader](18795-single-stage-splat-vertex-shader.md)
This method implements a single-stage vertex shader for splat rasterization that integrates deferred indirect lighting (IBL) and depth-based occlusion directly into the vertex processing stage. It solves the problem of efficiently rendering large-scale Gaussian splats with physically-based relighting and AR scene occlusion on Metal GPUs. It differs from standard splatting by performing lighting and occlusion checks per-vertex to modulate coverage and color before fragment generation, reducing fragment shader workload and enabling early discard of occluded primitives.

### [Single-pass vertex-based multi-view PBR](23102-single-pass-vertex-based-multi-view-pbr.md)
A single-pass implementation that calculates parametric coordinates for all target views in the vertex shader and performs a simple test in the fragment shader to achieve ray-splat intersection. It generates multiple spatial views (e.g., eight views for auto-stereoscopic displays) in a single geometry pass, avoiding the overhead of multiple render-to-texture cycles. It differs from the fragment-based approach [GPU Splat Rasterization via Vertex/Fragment Shaders](2152-gpu-splat-rasterization-via-vertex-fragment-shaders.md) by shifting the ray-splat intersection calculation to the vertex stage, resulting in a conceptually elegant but performance-limited implementation due to hardware architecture constraints.

### GPU Splatting and Voxelization
Render screen-aligned bounding quads using an OpenGL geometry shader to project particle spheres onto the screen [S3]. For each generated fragment, intersect the particle sphere with the corresponding camera ray [S3]. Mark all overlapped voxels in the corresponding column using atomic bitwise operations [S3]. For particles with radius < 7 pixels on NVIDIA GTX Titan, use a simple splatting CUDA kernel for parallel processing [S3]. In the CUDA kernel, project particles onto the screen and loop over all pixels in an axis-aligned bounding quad sequentially [S3]. CUDA does not expose atomics on textures directly; they are accessible via the 'sured' instruction using inline PTX code [S3]. On GTX 970, pure OpenGL-based rendering is always faster than CUDA splatting [S3].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time Complexity:** The fragment shader requires only three computational instructions (two MADs and one texture fetch), making it significantly more efficient than previous approaches [S2].
*   **Memory Complexity:** Each textured splat carries 15 floating-point values [S1]. However, the number of primitives is much lower in splat models, so their final size is in fact 4-5 times smaller than ordinary point clouds [S1].

**Measured Performance:**
*   On NVIDIA GTX 970, splatting performance for 1024x1024 tile size is 76 ms, compression is 28 ms [S3].
*   On NVIDIA GTX 970, splatting performance for 512x512 tile size is 80 ms, compression is 28 ms [S3].
*   On NVIDIA GTX 970, splatting performance for 256x256 tile size is 182 ms, compression is 32 ms [S3].
*   On NVIDIA GTX 970, splatting performance for 128x128 tile size is 546 ms, compression is 47 ms [S3].
*   On NVIDIA GTX 970, splatting performance for 1024x512 tile size is 58 ms, compression is 28 ms [S3].

**Scaling:**
*   Pure OpenGL-based rendering is always faster than CUDA splatting on GTX 970 [S3].
*   Speedups can be achieved by rendering smaller particles (radius < 7 pixels) using a simple splatting CUDA kernel for all particles in parallel on NVIDIA GTX Titan [S3].

**Strengths and Limitations:**
*   **Strengths:** Efficient fragment shader (only three instructions) [S2]. Conservative 2D AABB reduces unnecessary fragment processing [S2]. Precomputed kernel in texture reduces computational load [S2].
*   **Limitations:** Aliasing artifacts in minification/high frequencies [S2]. CUDA atomics on textures require inline PTX [S3].

**When to Use:**
*   Use when efficient GPU-based splat rasterization is required with standard graphics pipeline stages [S2].

**When Not to Use:**
*   Do not use when CUDA splatting is preferred on GTX Titan for small particles (radius < 7 pixels) [S3].
*   Do not use when high-quality filtering is required without aliasing artifacts, unless screen-space pre-filtering is applied [S2].

## Background
This method was developed as an implementation of splat rasterization on GPUs, simulating a dedicated rasterization unit using standard graphics pipeline stages [S2]. It builds on previous GPU-based splatting implementations [GP03, BK03, ZRB*04, BSK04, BHZK05] [S2]. The approach was partly supported by the European Commission under grant 610691 (project BRIDGET), and by the Spanish Government under grants FPU-2013 of the Ministerio de Educación, Cultura y Deporte, and TEC2010-20412 and TEC2013-48453 (projects Enhanced 3DTV and MR-UHDTV) of the Ministerio de Economía y Competitividad [S1].

## Sources
[S1] Textured splat-based point clouds for rendering in handheld devices, https://doi.org/10.1145/2775292.2782779, fetched 2026-11-03
[S2] Splat/Mesh Blending, Perspective Rasterization and Transparency for Point-Based Rendering, https://doi.org/10.2312/spbg/spbg06/049-057, fetched 2026-10-26
[S3] Memory-Efficient On-The-Fly Voxelization of Particle Data, https://doi.org/10.2312/pgv.20151150, fetched 2026-10-26
