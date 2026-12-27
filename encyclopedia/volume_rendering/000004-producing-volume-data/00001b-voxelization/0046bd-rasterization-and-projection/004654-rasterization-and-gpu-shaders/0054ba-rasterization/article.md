# Rasterization

Also called: ラスタライズ

## Overview
Rasterization is an object-order rendering technique that projects 3D geometric primitives (typically triangles) onto a 2D image plane to determine pixel coverage, then writes color and depth to those pixels [S1, S3, unofficial]. It is distinguished from image-order methods like ray tracing by its bounded work per primitive and high parallelizability on GPUs, making it the dominant method for real-time rendering, though it lacks native global scene knowledge for effects like reflections and shadows [S2][S3, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of vertices $V$ defining geometry (e.g., triangles), a view matrix $E$ (extrinsic), a projection matrix $K$ (intrinsic), and a target image buffer (color and depth) [S1, S3, unofficial].
*   **Outputs:** A 2D image buffer containing color values and a z-buffer (depth buffer) storing the nearest depth for each pixel [S1, S3, unofficial].

**Data Structures:**
*   **Vertex Buffer:** Array of 3D positions and attributes (normals, UVs) [G].
*   **Index Buffer:** Array of integers referencing vertices to form triangles [G].
*   **Z-Buffer:** A per-pixel depth store used to resolve which surface is nearest without sorting geometry first [S3, unofficial].
*   **Frame Buffer:** A 2D array of color values (e.g., RGB/RGBA) [G].
*   Exact field sizes, bit packing, and memory layouts are Not given in the sources.

**Numbered Steps:**
1.  **Transformation:** Transform vertices from world to camera coordinate system using the extrinsic matrix $E$ [S1, S3, unofficial].
2.  **Culling:** Discard primitives that are outside the view frustum or have wrong normal orientation to reduce processing load [S1, S3, unofficial].
3.  **Projection:** Project the remaining 3D vertices onto the 2D image plane using the intrinsic matrix $K$ [S1, S3, unofficial]. This converts 3D coordinates into 2D clip space or normalized device coordinates (NDC) [G].
4.  **Rasterization (Coverage):** For each triangle, determine which pixels (fragments) it covers [S3, unofficial]. This is typically done by computing an edge function for each of the three sides [S3, unofficial]. A pixel is covered if it lies inside all three edges [S3, unofficial].
5.  **Depth Interpolation:** Interpolate the depth ($z$) value across the covered pixels or fragments based on the interpolated barycentric coordinates [S1, unofficial].
6.  **Depth Test:** For each covered fragment, compare its interpolated depth against the value stored in the z-buffer at that pixel location [S3, unofficial]. If the fragment's depth is less than (nearer than) the stored depth, the test passes [G]. If the test passes, update the z-buffer with the new depth [S3, unofficial].
7.  **Fragment Shader:** If the depth test passes, execute the fragment shader to compute the final color (handling lighting, textures, etc.) [S3, unofficial].
8.  **Color Write:** Write the computed color to the frame buffer at the corresponding pixel location [S3, unofficial].

**Formulas:**
*   View transformation: $v_{\text{view}} = E \cdot v_{\text{world}}$, where $v_{\text{world}}$ is a vertex in world space and $v_{\text{view}}$ is its position in camera space [S1, S3, unofficial].
*   Projection: $p_{2\text{D}} = K \cdot v_{\text{view}}$, where $K$ is the intrinsic matrix and $p_{2\text{D}}$ represents the projected 2D coordinates (followed by perspective division to NDC) [S1, S3, unofficial].
*   Edge function: For an edge from vertex $A$ to $B$, the edge function $E_{AB}(x, y)$ for a point $P(x,y)$ is the signed area of the triangle $ABP$ [G]. A pixel is inside the triangle if it is on the same side of all three edges (signs are consistent) [S3, G, unofficial].

**Parameters:**
*   **Z-Buffer:** Per-pixel depth store used to resolve which surface is nearest without sorting geometry first [S3, unofficial].
*   **Soft Rasterization:** For differentiable rendering, hard edges are replaced with smooth gradients (e.g., using a soft edge function), allowing gradients to flow through the rasterization step [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Z-Fighting:** Precision issues in the z-buffer can cause flickering when two surfaces are at nearly the same depth [G].
*   **Aliasing:** Hard edges can cause jagged artifacts (jaggies) without anti-aliasing techniques [G].
*   **Limited Global Knowledge:** Rasterization does not natively handle shadows, reflections, or global illumination, requiring additional passes or approximations [S1, S4, unofficial].
*   **PBR Implementation:** Implementing physically-based rendering numerical methods atop rasterization is markedly harder or impossible compared to ray-tracing [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterize_triangles(vertices, indices, E, K, width, height, z_buffer, frame_buffer):
    # 1. Transform & 2. Cull
    view_vertices = [E @ v for v in vertices]
    visible_indices = [i for i in indices if is_in_frustum(view_vertices[i]) and correct_normal(view_vertices[i])]
    
    # 3. Project
    clip_vertices = [K @ v for v in view_vertices]
    ndc_vertices = [(v[0]/v[3], v[1]/v[3], v[2]/v[3]) for v in clip_vertices]
    
    # 4. Rasterize & 5. Interpolate & 6. Depth Test & 7. Shader & 8. Write
    for tri_idx in visible_indices:
        v0, v1, v2 = ndc_vertices[tri_idx[0]], ndc_vertices[tri_idx[1]], ndc_vertices[tri_idx[2]]
        bbox = compute_bounding_box(v0, v1, v2)
        for y in range(bbox.min_y, bbox.max_y + 1):
            for x in range(bbox.min_x, bbox.max_x + 1):
                if is_inside_triangle(x, y, v0, v1, v2):
                    z_interp = interpolate_depth(x, y, v0, v1, v2)
                    if z_interp < z_buffer[y, x]:
                        z_buffer[y, x] = z_interp
                        color = fragment_shader(x, y, v0, v1, v2)
                        frame_buffer[y, x] = color
```

## Operating characteristics
*   **Time Complexity:** Scales with the number of visible vertices and primitives, not the number of pixels, because work per triangle is bounded and predictable [S1, S3, unofficial].
*   **Memory Complexity:** Requires storage for the z-buffer and frame buffer, proportional to the image resolution [S3, unofficial].
*   **Performance:** Highly parallelizable on GPUs, making it extremely fast for real-time applications like video games [S2][S4, unofficial].
*   **Strengths:** High speed [S4, unofficial], efficient hardware support, and predictable performance [S3, unofficial].
*   **Limitations:** Difficult to implement physically-based rendering (PBR) effects like accurate shadows, reflections, and refraction natively, requiring complex workarounds [S2][S4, unofficial].
*   **When to Use:** Real-time rendering and video games where high frame rates are required [S4, unofficial].
*   **When Not to Use:** Offline rendering requiring high-fidelity global illumination, reflections, and physically accurate light transport, where ray-tracing is preferred because implementing PBR numerical methods atop rasterization is markedly harder or impossible [S2][S4, unofficial].

## Background
*   **Origin:** Developed in the 1960s and 1970s based on research by Ivan Sutherland and Jim Blinn [S4, unofficial].
*   **Key Milestones:** Jack Bresenham published an integer-only algorithm for line drawing in 1965, establishing the incremental arithmetic spirit of rasterization [S3, unofficial]. In 1974, Jim Blinn published "Parallel Pipeline for Polygon Processing" [S4, unofficial], and Edwin Catmull's PhD thesis introduced the z-buffer and texture mapping [S3, unofficial].
*   **History:** Became the standard for real-time rendering with the rise of Silicon Graphics (SGI) and OpenGL, and remains the most widely used technique in real-time graphics today [S4, unofficial].
*   **Usage:** Dominates video games and real-time 3D applications [S4, unofficial].

## Subtopics

### Rasterization-based Voxelization
Extends standard rasterization to generate 3D voxel grids from 2D projections [G]. It sets itself apart by using multiple passes or conservative rasterization to ensure depth coverage across the volume [G]. Choose it when GPU fragment shaders are insufficient for direct voxel generation [G]. [Link](908-rasterization-based-voxelization.md)

### Mesh-to-Voxel Geometry Shader
Uses GPU geometry shaders to generate voxels directly from mesh primitives during the rasterization pipeline [G]. It sets itself apart by bypassing traditional fragment stages to emit voxels as geometry [G]. Choose it when direct GPU-side voxel emission is required without CPU intervention [G]. [Link](2800-mesh-to-voxel-geometry-shader.md)

### Scanline and Geometric Primitives
Uses scanline algorithms to rasterize geometric primitives [G]. It sets itself apart by relying on incremental edge walking rather than fixed-function GPU rasterizers [G]. Choose it for software rendering or specific voxelization tasks where GPU hardware is unavailable [G]. [Link](10941-scanline-and-geometric-primitives.md)

### Mesh Rasterization and Triangle Intersection
Focuses on the precise intersection of triangles with voxel grids or pixel grids [G]. It sets itself apart by prioritizing exact geometric overlap over hardware speed [G]. Choose it when voxelization accuracy is critical and performance constraints are relaxed [G]. [Link](11783-mesh-rasterization-and-triangle-intersection.md)

### Rasterization-based Voxelization Shader
Implements voxelization directly within fragment or geometry shaders using rasterization outputs [G]. It sets itself apart by keeping the entire pipeline on the GPU [G]. Choose it when minimizing CPU-GPU data transfer is a priority [G]. [Link](13854-rasterization-based-voxelization-shader.md)

### LPV Voxelization Sampling
Uses rasterization to sample light probes into a voxel grid for local illumination [G]. It sets itself apart by treating light probes as geometry to be projected [G]. Choose it when dynamic global illumination approximation is needed in real-time scenes [G]. [Link](15815-lpv-voxelization-sampling.md)

### Proxy-GS Cluster Rasterizer
Uses proxy geometry and geometry shaders to rasterize clusters of primitives for efficient voxelization [G]. It sets itself apart by reducing primitive count before rasterization [G]. Choose it for highly complex scenes where overdraw and primitive processing bottlenecks are critical [G]. [Link](19873-proxy-gs-cluster-rasterizer.md)

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S3] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
[S4] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
