# Rasterization

Also called: ラスタライズ

## Overview
Rasterization is an object-order rendering technique that projects 3D geometric primitives (typically triangles) onto a 2D image plane to determine pixel coverage, then writes color and depth to the corresponding pixels [S1, unofficial][S3, unofficial]. It is distinguished from image-order methods like ray tracing by its bounded, predictable work per primitive and high parallelizability on GPUs, making it the dominant method for real-time rendering, though it lacks native global scene knowledge for effects like shadows and reflections [S2][S3, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of geometric primitives (usually triangles defined by vertices $v$ and faces $f$), a view matrix (extrinsic) $E$, and a projection matrix (intrinsic) $K$ [S1, unofficial][S3, unofficial].
*   **Outputs:** A 2D image buffer (color) and a z-buffer (depth) [S1, unofficial][S3, unofficial].

**Data Structures:**
*   **Z-buffer:** A per-pixel depth store, typically an array of floats or fixed-point values, indexed by screen coordinates $(x, y)$ [S3, unofficial].
*   **Image Buffer:** An array of color values (e.g., RGBA) indexed by screen coordinates [S3, unofficial].

**Steps:**
1.  **Transform:** Transform vertices from model space to world space, then to camera view space using the extrinsic matrix $E$ [S1, unofficial][S3, unofficial].
2.  **Cull:** Remove vertices and primitives outside the view frustum or with incorrect normal orientation (back-face culling) [S1, unofficial][S3, unofficial].
3.  **Project:** Project remaining vertices from 3D view space to 2D image coordinates using the intrinsic matrix $K$ [S1, unofficial][S3, unofficial].
4.  **Rasterize (Coverage):** For each triangle, compute an edge function for each of its three sides. Test candidate pixels against these functions; a pixel is covered if it lies inside all three edges [S3, unofficial].
5.  **Depth Test:** For every covered pixel (fragment), compare its interpolated depth against the value in the z-buffer [S3, unofficial].
6.  **Shade and Write:** If the fragment is nearer than the existing depth, run a shader to compute color, then write both the color and the new depth to the image and z-buffers respectively [S3, unofficial].

**Formulas:**
*   **View Transformation:** $v_{\text{view}} = E \cdot v_{\text{world}}$ [S1, unofficial][S3, unofficial].
*   **Projection:** $p_{\text{2D}} = K \cdot v_{\text{view}}$ (with perspective division) [S1, unofficial][S3, unofficial].
*   **Edge Function:** For an edge from vertex $A$ to $B$, the edge function $E_{AB}(x, y)$ for a point $P(x,y)$ is typically the 2D cross product: $E_{AB}(P) = (B_x - A_x)(P_y - A_y) - (B_y - A_y)(P_x - A_x)$ [S3, unofficial]. A pixel is inside if it satisfies the sign constraints for all three edges [S3, unofficial].

**Parameters:**
*   **Z-buffer precision:** Not given in the sources. [G]
*   **Edge function type:** Integer arithmetic is favored for performance, though modern GPUs may use other methods [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Global Effects:** Rasterization does not naturally capture lighting, shadows, reflections, or refraction, requiring approximation techniques or additional passes [S1, unofficial][S2][S4, unofficial].
*   **Differentiability:** Standard rasterization is not differentiable; 'soft' rasterization techniques are required for differentiable rendering applications [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterize(triangles, view_matrix, proj_matrix, width, height):
    # Initialize buffers
    z_buffer = [[float('inf') for _ in range(width)] for _ in range(height)]
    color_buffer = [[(0.0, 0.0, 0.0, 1.0) for _ in range(width)] for _ in range(height)]

    for tri in triangles:
        # 1. Transform vertices to view space
        v_view = [view_matrix @ v for v in tri.vertices]

        # 2. Cull: skip if all vertices are behind the camera plane
        # Assumes view space Z < 0 is in front of camera
        if all(v_view[i].z > 0 for i in range(3)):
            continue

        # 3. Project to 2D screen coordinates
        v_2d = []
        for v in v_view:
            w = v.w if hasattr(v, 'w') else 1.0
            if w == 0: continue
            x_ndc = v.x / w
            y_ndc = v.y / w
            z_ndc = v.z / w
            # Map NDC [-1, 1] to screen [0, width/height]
            sx = int((x_ndc + 1.0) * width / 2.0)
            sy = int((1.0 - y_ndc) * height / 2.0)
            v_2d.append((sx, sy, z_ndc))

        # 4. Rasterize: Determine covered pixels
        min_x = max(0, min(v[0] for v in v_2d))
        max_x = min(width - 1, max(v[0] for v in v_2d))
        min_y = max(0, min(v[1] for v in v_2d))
        max_y = min(height - 1, max(v[1] for v in v_2d))

        if min_x > max_x or min_y > max_y:
            continue

        # Precompute edge function coefficients
        edges = []
        for i in range(3):
            A = v_2d[i]
            B = v_2d[(i + 1) % 3]
            # E_AB(P) = (Bx - Ax)(Py - Ay) - (By - Ay)(Px - Ax)
            edges.append((B[0] - A[0], B[1] - A[1], A[0], A[1]))

        # Precompute triangle area for barycentric normalization
        # Area = 0.5 * |cross|, but we use the raw edge function value at a vertex
        area = edges[0][0] * (v_2d[1][1] - edges[0][3]) - edges[0][1] * (v_2d[1][0] - edges[0][2])
        if area == 0: continue

        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                # Check coverage
                inside = True
                for (dx, dy, ax, ay) in edges:
                    if dx * (y - ay) - dy * (x - ax) < 0:
                        inside = False
                        break
                if not inside: continue

                # Compute barycentric coordinates for interpolation
                w0 = (edges[1][0] * (y - edges[1][3]) - edges[1][1] * (x - edges[1][2])) / area
                w1 = (edges[2][0] * (y - edges[2][3]) - edges[2][1] * (x - edges[2][2])) / area
                w2 = 1.0 - w0 - w1

                # 5. Depth Test
                z_frag = w0 * v_2d[0][2] + w1 * v_2d[1][2] + w2 * v_2d[2][2]
                if z_frag < z_buffer[y][x]:
                    # 6. Shade and Write
                    # Interpolate vertex colors (assuming tri.colors exists)
                    c0, c1, c2 = tri.colors[0], tri.colors[1], tri.colors[2]
                    color = (
                        w0 * c0[0] + w1 * c1[0] + w2 * c2[0],
                        w0 * c0[1] + w1 * c1[1] + w2 * c2[1],
                        w0 * c0[2] + w1 * c1[2] + w2 * c2[2],
                        1.0
                    )
                    z_buffer[y][x] = z_frag
                    color_buffer[y][x] = color

    return color_buffer
```

## Operating characteristics
*   **Time Complexity:** Scales with the number of visible vertices and primitives, not the number of pixels [S1, unofficial]. Work per triangle is bounded and predictable [S3, unofficial].
*   **Memory Complexity:** Requires storage for the z-buffer and image buffer, proportional to screen resolution [S3, unofficial].
*   **Performance:** Highly parallelizable on GPUs, favored for high-performance applications like video games [S2].
*   **Strengths:** Fast, efficient for real-time rendering, easy to parallelize [S2][S3, unofficial][S4, unofficial].
*   **Limitations:** Lacks global scene knowledge; shadows, reflections, and indirect lighting require approximations or additional passes, making physically-based rendering (PBR) harder to implement natively compared to ray tracing [S1, unofficial][S2][S3, unofficial][S4, unofficial].
*   **When to Use:** Real-time rendering, games, applications requiring high frame rates [S2][S4, unofficial].
*   **When Not to Use:** Applications requiring physically accurate global illumination, complex reflections, or differentiable rendering (without soft rasterization extensions) [S1, unofficial][S2][S4, unofficial].

## Background
Rasterization was developed in the 1960s and 1970s, building on research by Ivan Sutherland and Jim Blinn [S4, unofficial]. Key milestones include Jack Bresenham's 1965 integer-only line algorithm and Edwin Catmull's 1974 PhD thesis, which introduced the z-buffer and texture mapping [S3, unofficial]. The technique was popularized by Silicon Graphics (SGI) and OpenGL, becoming the standard for real-time rendering [S4, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S3] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
[S4] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
