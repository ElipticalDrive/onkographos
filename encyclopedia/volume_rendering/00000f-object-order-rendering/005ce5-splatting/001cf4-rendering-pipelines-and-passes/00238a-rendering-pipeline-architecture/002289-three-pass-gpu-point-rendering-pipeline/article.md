# Three-Pass GPU Point Rendering Pipeline

Also called: Hardware Accelerated Point Splatting Pipeline

## Overview
The Three-Pass GPU Point Rendering Pipeline is a method for rendering large point clouds by projecting points to screen space and accumulating their contributions in screen-space buffers using hardware acceleration [S1, unofficial][S3, unofficial]. It solves the problem of rendering points with correct occlusion by leveraging standard GPU depth buffers and blending hardware [S1, unofficial]. It differs from the [Single-Pass Splat Rendering Pipeline](1254-single-pass-splat-rendering-pipeline.md) by separating depth testing, color accumulation, and normalization into distinct passes [S1, unofficial].

## How it works
The pipeline consists of three sequential rendering passes [S1, unofficial]. The input is a set of 3D points with associated position $(x, y, z)$ and color $(r, g, b)$ information [S1, unofficial][S3, unofficial]. The output is a 2D image where each pixel contains the accumulated color of the visible points [S1, unofficial].

### Data Structures
*   **Framebuffer**: Standard color buffer and depth buffer allocated per screen pixel [S1, unofficial][S3, unofficial].
*   **Point Data**: Array of points, each containing 3D position $(x, y, z)$ and color $(r, g, b)$ [S1, unofficial].

### Steps
1.  **Pass 1: Depth Offset Rendering**. Render a depth image of the scene with depth values slightly offset along the viewing rays [S1, unofficial]. This establishes the depth buffer with the closest point's depth at each pixel, handling occlusion [S1, unofficial][S3, unofficial].
2.  **Pass 2: Splat Accumulation**. Draw splats using only depth tests (no depth buffer updates) with color blending enabled [S1, unofficial]. Color values are accumulated in the framebuffer to compute the weighted sum [S1, unofficial]. Splats are rendered using OpenGL points instead of quads or triangles [S1, unofficial]. The depth test ensures that only splats closer than the previously recorded depth contribute to the color buffer [S1, unofficial].
3.  **Pass 3: Normalization**. Normalize the accumulated color values by dividing through the accumulated filter weights [S1, unofficial]. This step converts the weighted sum into the final color value for each pixel [S1, unofficial].

### Formulas
The accumulation in Pass 2 computes the weighted color sum $C_{accum} = \sum C_i \cdot w_i$ and the accumulated weight $W_{accum} = \sum w_i$ [S1, unofficial]. Pass 3 normalizes the result as $C_{final} = C_{accum} / W_{accum}$ [S1, unofficial]. Here, $C_i$ is the color of point $i$, $w_i$ is its filter weight, and $C_{final}$ is the output pixel color.

### Parameters
*   **Epsilon**: Small offset magnitude for depth in Pass 1. Not given in the sources. [S1, unofficial][S3, unofficial]
*   **Splat Radius**: Radius of the splat in screen space. Not given in the sources. [S1, unofficial][S3, unofficial]

### Edge Cases and Pitfalls
*   **Numerical Ill-conditioning**: Computing the variance matrix for splats may be numerically ill-conditioned if a splat degenerates into a line segment [S1, unofficial].
*   **Aliasing and Gaps**: Infinitesimally small points can cause aliasing and gaps between points, requiring point rejection and hole-filling techniques [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_three_pass(points, camera, viewport, depth_buffer, color_buffer, weight_buffer, epsilon):
    # Helper: Perspective projection to screen coordinates
    def project_to_screen(pos):
        clip = camera.projection_matrix @ pos
        ndc = clip[:3] / clip[3]
        return (ndc[0] * viewport.width / 2 + viewport.width / 2,
                ndc[1] * viewport.height / 2 + viewport.height / 2)

    # Helper: Depth offset along viewing ray
    def project_depth_along_ray(pos):
        # Returns depth value projected along the camera viewing direction
        return pos.z  # Simplified; actual implementation uses camera ray direction

    # Pass 1: Depth Offset Rendering
    # GPU state: enable_depth_write(), set_depth_offset(epsilon)
    for point in points:
        uv = project_to_screen(point.position)
        offset_depth = project_depth_along_ray(point.position) + epsilon
        depth_buffer[uv] = min(depth_buffer[uv], offset_depth)

    # Pass 2: Splat Accumulation
    # GPU state: disable_depth_write(), enable_depth_test(), enable_color_blend()
    for point in points:
        uv = project_to_screen(point.position)
        if point.position.z < depth_buffer[uv]:
            # Color blending accumulates weighted sum
            color_buffer[uv] += point.color * point.weight
            weight_buffer[uv] += point.weight

    # Pass 3: Normalization
    # GPU state: disable_color_blend()
    for y in range(viewport.height):
        for x in range(viewport.width):
            uv = (x, y)
            if weight_buffer[uv] > 0:
                color_buffer[uv] /= weight_buffer[uv]
            else:
                color_buffer[uv] = (0.0, 0.0, 0.0, 0.0)
```

## Subtopics

### Standard Point Splatting Assembly
The core assembly step for standard point splatting, writing point colors to a canvas based on depth sorting and a fixed or implicit radius [S2, unofficial]. It initializes canvases for depth, color, label, and index, sorts points by depth, and iterates to write colors where the point's depth is less than the current depth at that pixel [S2, unofficial].

### Compute Shader Point Rendering with Atomic Shading
A multi-pass rendering technique using compute shaders and atomic operations to render points to screen buffers, solving aliasing and avoiding graphics pipeline inefficiencies [S3, unofficial]. It uses a depth buffer (32-bit unsigned integers) and color buffers (two 64-bit unsigned integers per pixel) to store depth and color data [S3, unofficial]. Pass 1 projects points and stores the closest depth using atomic operations [S3, unofficial]. Pass 2 re-projects points and uses atomic add to accumulate color data for points within an epsilon of the stored depth [S3, unofficial]. Pass 3 normalizes the color by dividing by the point counter [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. [S1, unofficial][S3, unofficial]
*   **Memory Complexity**: Not given in the sources. [S1, unofficial][S3, unofficial]
*   **Strengths**: Hardware accelerated [S1, unofficial], efficient for large point clouds [S3, unofficial], handles occlusion correctly via depth buffer [S1, unofficial][S3, unofficial].
*   **Limitations**: Numerical instability in variance matrix computation when splats degenerate [S1, unofficial]. Infinitesimally small points require additional hole-filling passes [S3, unofficial].
*   **When to Use**: When rendering large point clouds with hardware acceleration is required [S1, unofficial][S3, unofficial].
*   **When Not to Use**: Not given in the sources. [S1, unofficial][S3, unofficial]

## Background
The method was described in "Perspective Accurate Splatting" [S1, unofficial]. It builds on previous methods for hardware accelerated point splatting [S1, unofficial]. The approach using compute shaders and atomic operations was described in "How we render extremely large point clouds — Magnopus" [S3, unofficial].

## Sources
[S1] Perspective Accurate Splatting, http://infoscience.epfl.ch/record/149345, fetched 2026-10-26 (unofficial)
[S2] Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, https://github.com/Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, fetched 2026-10-28 (unofficial)
[S3] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
