# Point-Based Rendering

Also called: Lines and points, Particle systems / Point-based rendering, Point Cloud Surfel Estimation, QSplat, Surface elements, Surfel Rendering (Splatting), ポイントベースレンダリング

## Overview
Point-Based Rendering (PBR) approximates continuous surfaces using a dense set of non-polygonal proxy geometry, typically points or disks known as surfels, which are rasterized directly [S5, unofficial]. It solves the problem of rendering high-density point clouds obtained from range scanners or implicit surfaces without the computational overhead of mesh generation or the topological complexity of isosurface extraction [S3, unofficial][S4, book][S6, unofficial]. Unlike its siblings, it bypasses explicit connectivity, relying on spatial locality and splatting to reconstruct the visual appearance, making it particularly suitable for data where meshing is difficult or undesirable [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A point cloud dataset where each point $i$ stores position $\mathbf{p}_i$, normal $\mathbf{n}_i$, radius $r_i$, and color or appearance attributes $\mathbf{c}_i$ [S1, unofficial]. The points may be static or dynamically advected [S7].
*   **Output:** A 2D image (framebuffer) representing the rendered surface [S5, unofficial].

**Data Structures:**
*   **Point Cloud:** A list or array of points [G]. For efficient rendering, points are often stored in structures supporting spatial queries or screen-space sorting, though simple linear arrays are used in basic implementations [S2][S5, unofficial].
*   **Surfel Attributes:** Each point stores a radius $r_i$ defining the extent of the splat on the tangent plane [S1, unofficial].

**Steps:**
1.  **Sampling (Offline/Preprocessing):** The surface (implicit or explicit) is sampled into a dense point cloud as an offline process to ensure sufficient density [S5, unofficial]. Adaptive sampling or curvature-guided energy redistribution may be used to concentrate points in high-curvature areas [S5, unofficial].
2.  **Projection:** In object-order rendering, points are projected to screen space [S2]. The world-space radius $r_i$ is transformed to screen space, typically scaled by the camera's focal length divided by the depth distance [G].
3.  **Rasterization (Splatting):** Each point is rendered as a 2D disk (splat) on the tangent plane defined by its normal [S1, unofficial]. The splat covers a region in screen space [G].
4.  **Blending/Shading:** The splats are blended into the framebuffer [G]. Ray casting techniques may be employed to blend between splats or compute shading values based on the underlying implicit function or point attributes [S5, unofficial].
5.  **Differentiable Rendering (Optional/Advanced):** In modern variants, the splatting process is made differentiable, allowing gradients to be back-propagated from the image to the point cloud locations and features (radius, color) for optimization or learning [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_point_cloud(points, camera, framebuffer):
    # 1. Project points to screen space and compute screen-space radius
    screen_points = []
    for point in points:
        # Perspective projection: x_s = f * x_w / z_w, y_s = f * y_w / z_w
        p_rel = point.position - camera.position
        z_w = p_rel.z
        if z_w <= 0:
            continue  # Behind camera
        scale = camera.focal_length / z_w
        screen_x = camera.center_x + p_rel.x * scale
        screen_y = camera.center_y + p_rel.y * scale

        # Screen-space radius approximation
        r_screen = point.radius * scale

        screen_points.append({
            'x': screen_x,
            'y': screen_y,
            'radius': r_screen,
            'color': point.color
        })

    # 2. Rasterize splats (opaque accumulation to avoid sorting costs [S2])
    for sp in screen_points:
        x_min = int(sp['x'] - sp['radius'])
        x_max = int(sp['x'] + sp['radius'])
        y_min = int(sp['y'] - sp['radius'])
        y_max = int(sp['y'] + sp['radius'])

        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                # Check if pixel is inside the disk
                dx = x - sp['x']
                dy = y - sp['y']
                if dx*dx + dy*dy <= sp['radius']**2:
                    # Accumulate color (opaque blend)
                    framebuffer[x, y] = sp['color']
```

**Parameters:**
*   **Point Density:** Must be high enough to avoid holes, especially at close range [S6, unofficial].
*   **Radius:** Determines the extent of the splat on the tangent plane [S1, unofficial]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Popping:** Distance adaptation by suppressing points can cause visual popping artifacts [S2].
*   **Performance:** Vertex transform costs are significant because sparse geometry behaves like a transparent volume with many projections per pixel [S2].
*   **Antialiasing:** Primitives are often made opaque to avoid sorting and blending costs, which prevents proper antialiasing [S2].
*   **Holes/Noise:** At close range, insufficient point density leads to holes and noise [S6, unofficial].

## Subtopics

### [Iso-splatting](12054-iso-splatting.md)
Iso-splatting is a point-based alternative to isosurface visualization that generates point samples per cell instead of triangles, projecting them onto the isosurface using function values and gradients. It splits extraction into two independent steps: generating point samples throughout the volumetric domain, and projecting these points onto the isosurface of interest, followed by rendering using a surface splatting algorithm. Unlike standard polygon-based methods where geometry is discarded and recomputed for each new isovalue, iso-splatting uses point geometry that can represent a range of isosurfaces, requiring only small adjustments for slightly different isovalue, thereby decreasing computation time and storage. It builds on [Point-Based Rendering](2827-point-based-rendering.md) by utilizing surface splatting kernels to render the projected points.

### GPU Point-Based Stream Surface
A point-based algorithm that does not compute an explicit mesh representation but uses a very dense set of particles advected at interactive speeds, combined with point-based rendering [S7]. It involves advecting a very dense set of particles at interactive speeds and rendering the particles using point-based rendering techniques [S7]. Presented by Schafhitzel et al. using a GPU-based approach [S7].

## Operating characteristics
*   **Time Complexity:** The rendering cost is dominated by the number of points and the cost of projecting and rasterizing them [S2].
*   **Memory Complexity:** $O(N)$ to store the point cloud attributes [S5, unofficial].
*   **Performance:** On recent graphics boards, the vertex transform rate is about 20 times slower than the fill rate [S2]. At 60Hz target frame rate and 1280x1024 resolution, textured polygons allow redrawing each pixel 20 times, while points allow only once [S2]. Sparse geometry behaves like a globally transparent volume, making occlusion culling difficult [S2].
*   **Strengths:** Can handle high-density point clouds from range scanners directly without meshing [S3, unofficial][S4, book]. Suitable for scientific and cultural heritage visualization where meshing is difficult [S6, unofficial].
*   **Limitations:** Dependent on point density; prone to holes and noise at close range [S6, unofficial]. Shading stability is lacking compared to path tracing for cinematic quality [S6, unofficial]. Popping artifacts can occur with distance-based LOD [S2].
*   **When to Use:** Real-time visualization of large point clouds, isosurface exploration with varying isovalue, or when mesh generation is prohibitive [S1, unofficial][S6, unofficial].
*   **When Not to Use:** When cinematic-level shading quality is required, as it lacks shading stability compared to path tracing [S6, unofficial].

## Background
Point-based rendering was conceived by Levoy and Whitted and proven for large point-set data by Rusinkiewicz and Levoy with their QSplat software [S5, unofficial]. It emerged in the late 1990s, initially theorized by Levoy, Grossman, and others [S6, unofficial]. It was developed primarily to visualize high-density scan data (e.g., 3D scanners, cultural heritage digitization) where mesh reconstruction is difficult [S6, unofficial]. Pixar's Point-Based GI (2008) brought attention to it as an alternative for global illumination calculations, but its influence waned with the rise of path tracing and improved GPU performance [S6, unofficial]. Reeves introduced particle systems in 1983, laying the groundwork for procedural primitive drawing [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S5] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S6] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
[S7] IRIS: Illustrative Rendering for Integral Surfaces, https://doi.org/10.1109/tvcg.2010.173, fetched 2026-10-27
