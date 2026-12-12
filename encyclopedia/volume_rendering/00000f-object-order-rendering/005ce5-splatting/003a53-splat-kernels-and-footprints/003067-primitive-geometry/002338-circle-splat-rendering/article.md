# Circle Splat Rendering

## Overview
Circle Splat Rendering is a volume rendering technique where volumetric data elements (voxels) are projected into screen space as 2D quads, referred to as "splats," which are then rasterized and composited [S1, unofficial]. It differs from other splatting primitives by using a fixed-size quad geometry in view space, scaled by a global parameter, rather than adapting the primitive shape to the local voxel geometry or using complex analytic footprints [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of voxels, each defined by position $\mathbf{p}_i$, color $C_i$, and normal $\mathbf{n}_i$.
*   **Uniforms:** Model-View matrix $M_V$, Projection matrix $P$, entity scale $s$, grid length $L$, splat size parameter $k$, and culling flags.
*   **Output:** A 2D image buffer with accumulated color and opacity.

**Data Structures**
The implementation relies on a vertex shader input stream and a geometry shader that expands points into triangle strips.
*   **Vertex Input:** Position $\mathbf{p}$, color $C$, normal $\mathbf{n}$.
*   **Geometry Shader Output:** A triangle strip of 4 vertices forming a quad.

**Steps**
1.  **Transform to View Space:** The voxel position $\mathbf{p}_{view}$ is computed by applying the Model-View matrix $M_V$ to the input position.
    $$ \mathbf{p}_{view} = M_V \cdot \mathbf{p}_{input} $$
2.  **Transform to Clip Space:** The view-space position is projected to clip space $\mathbf{p}_{clip}$ using the Projection matrix $P$, followed by perspective division to obtain normalized device coordinates (NDC) $\mathbf{p}_{ndc}$.
    $$ \mathbf{p}_{clip} = P \cdot \mathbf{p}_{view} $$
    $$ \mathbf{p}_{ndc} = \frac{\mathbf{p}_{clip}}{\mathbf{p}_{clip}.w} $$
3.  **Compute Splat Offset:** The physical size of the splat in view space, $d_{offset}$, is calculated based on the splat size parameter $k$, the entity scale $s$, and the grid length $L$. The factor $\sqrt{2}$ ensures the quad diagonal aligns with the voxel diagonal.
    $$ d_{offset} = k \cdot \frac{s}{L} \cdot \sqrt{2} $$
4.  **Compute Frustum Culling Border:** To ensure the entire quad is considered for culling, the half-edge length in clip space is estimated. A reference point for the right edge midpoint is projected:
    $$ \mathbf{p}_{right\_mid\_view} = \mathbf{p}_{view}.xy + (0.5 \cdot d_{offset}, 0) $$
    $$ \mathbf{p}_{right\_mid\_clip} = P \cdot \begin{bmatrix} \mathbf{p}_{right\_mid\_view}.x \\ \mathbf{p}_{right\_mid\_view}.y \\ \mathbf{p}_{view}.z \\ \mathbf{p}_{view}.w \end{bmatrix} $$
    $$ \mathbf{p}_{right\_mid\_ndc} = \frac{\mathbf{p}_{right\_mid\_clip}}{\mathbf{p}_{right\_mid\_clip}.w} $$
    The half-edge length in NDC is:
    $$ h_{clip} = \text{distance}(\mathbf{p}_{ndc}, \mathbf{p}_{right\_mid\_ndc}) $$
    The culling border $B$ is set to:
    $$ B = 1 + h_{clip} $$
5.  **Frustum Culling:** If any component of $\mathbf{p}_{ndc}$ exceeds the border $B$ in magnitude, the primitive is discarded.
    $$ \text{if } |x| > B \lor |y| > B \lor |z| > B \text{ then discard} $$
    *(Note: The source implementation checks only x and y for the border, but standard frustum culling implies z-checks or depth range checks. The source code explicitly checks x and y against `voxelFrustumCullingBorder`)* [S1, unofficial].
6.  **Back-Face Culling:** The view-space normal $\mathbf{n}_{view}$ is computed:
    $$ \mathbf{n}_{view} = M_V \cdot \begin{bmatrix} \mathbf{n} \\ 0 \end{bmatrix} $$
    If back-face culling is enabled, the primitive is discarded if the normal points away from the camera:
    $$ \text{if } \mathbf{n}_{view} \cdot (\mathbf{0} - \mathbf{p}_{view}) < 0 \text{ then discard} $$
7.  **Emit Quad Vertices:** Four vertices are emitted forming a triangle strip. The vertices are defined in view space by offsetting the center $\mathbf{p}_{view}$ by $\pm 0.5 \cdot d_{offset}$ in x and y, then projected to clip space.
    *   Bottom-Left: $\mathbf{v}_{bl} = \mathbf{p}_{view} + (-0.5 d_{offset}, -0.5 d_{offset}, 0, 0)$
    *   Bottom-Right: $\mathbf{v}_{br} = \mathbf{p}_{view} + (0.5 d_{offset}, -0.5 d_{offset}, 0, 0)$
    *   Top-Left: $\mathbf{v}_{tl} = \mathbf{p}_{view} + (-0.5 d_{offset}, 0.5 d_{offset}, 0, 0)$
    *   Top-Right: $\mathbf{v}_{tr} = \mathbf{p}_{view} + (0.5 d_{offset}, 0.5 d_{offset}, 0, 0)$
    Each vertex is transformed to clip space via $P$ and emitted with texture coordinates $(0,0), (1,0), (0,1), (1,1)$ respectively.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def circle_splat_render(voxels, MV, P, scale, grid_length, splat_size, cull_invisible_faces):
    """
    Renders voxels as circle splats (quads).
    :param voxels: List of dicts with keys 'pos', 'color', 'normal'
    :param MV: 4x4 Model-View matrix
    :param P: 4x4 Projection matrix
    :param scale: Entity scale factor
    :param grid_length: Grid length
    :param splat_size: Uniform splat size parameter
    :param cull_invisible_faces: Boolean for back-face culling
    :return: List of quads (each quad is a list of 4 vertices)
    """
    import math
    from typing import List, Dict, Tuple

    # Helper for matrix-vector multiplication
    def mat_mul_vec(M, v):
        # v is (x, y, z, w)
        x = M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2] + M[0][3]*v[3]
        y = M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2] + M[1][3]*v[3]
        z = M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2] + M[2][3]*v[3]
        w = M[3][0]*v[0] + M[3][1]*v[1] + M[3][2]*v[2] + M[3][3]*v[3]
        return (x, y, z, w)

    def ndc(v_clip):
        return (v_clip[0]/v_clip[3], v_clip[1]/v_clip[3], v_clip[2]/v_clip[3])

    def distance_2d(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    sqrt2 = 1.414213
    quads = []

    for voxel in voxels:
        # 1. Transform to View Space
        p_view = mat_mul_vec(MV, (*voxel['pos'], 1.0))
        
        # 2. Transform to Clip Space and NDC
        p_clip = mat_mul_vec(P, p_view)
        p_ndc = ndc(p_clip)

        # 3. Compute Splat Offset
        voxel_offset = splat_size * (scale / grid_length) * sqrt2

        # 4. Compute Frustum Culling Border
        # Right edge midpoint in view space
        right_mid_view = (p_view[0] + 0.5 * voxel_offset, p_view[1], p_view[2], p_view[3])
        right_mid_clip = mat_mul_vec(P, right_mid_view)
        right_mid_ndc = ndc(right_mid_clip)

        half_edge_length = distance_2d(p_ndc, right_mid_ndc)
        frustum_border = 1.0 + half_edge_length

        # 5. Frustum Culling (X and Y check as per source)
        if (abs(p_ndc[0]) > frustum_border or 
            abs(p_ndc[1]) > frustum_border):
            continue

        # 6. Back-Face Culling
        if cull_invisible_faces:
            # Normal is treated as a direction vector (w=0)
            n_view = mat_mul_vec(MV, (*voxel['normal'], 0.0))
            # Vector from camera (0,0,0 in view space) to voxel
            cam_to_voxel = (-p_view[0], -p_view[1], -p_view[2])
            dot_product = n_view[0]*cam_to_voxel[0] + n_view[1]*cam_to_voxel[1] + n_view[2]*cam_to_voxel[2]
            if dot_product < 0:
                continue

        # 7. Emit Quad Vertices
        # Offsets in view space
        offset = 0.5 * voxel_offset
        vertices = [
            (p_view[0] - offset, p_view[1] - offset, p_view[2], p_view[3]), # BL
            (p_view[0] + offset, p_view[1] - offset, p_view[2], p_view[3]), # BR
            (p_view[0] - offset, p_view[1] + offset, p_view[2], p_view[3]), # TL
            (p_view[0] + offset, p_view[1] + offset, p_view[2], p_view[3])  # TR
        ]
        
        quad_vertices = []
        tex_coords = [(0,0), (1,0), (0,1), (1,1)]
        
        for i, v_view in enumerate(vertices):
            v_clip = mat_mul_vec(P, v_view)
            quad_vertices.append({
                'ndc': ndc(v_clip),
                'clip': v_clip,
                'tex_coord': tex_coords[i],
                'color': voxel['color']
            })
        
        quads.append(quad_vertices)

    return quads
```

**Parameters**
*   `splatSize`: Uniform scaling factor for the quad size.
*   `scale`: Entity scale.
*   `gridLength`: Grid length.
*   `cullInvisibleFaces`: Boolean enabling back-face culling.

**Edge Cases and Pitfalls**
*   **Precision:** Perspective division must be handled carefully to avoid division by zero if a voxel is behind the camera plane ($w \le 0$). The source code does not explicitly show a $w \le 0$ check, but standard graphics pipelines discard such primitives.
*   **Boundaries:** The frustum culling border is calculated based on the right edge midpoint. If the quad is large, this approximation might be slightly inaccurate for corners, but it provides a conservative bounding box for culling.
*   **Degenerate Input:** If `gridLength` is zero, the offset calculation will result in infinity or NaN. This must be guarded against in implementation.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed independently in the geometry shader.
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel, as the geometry shader generates vertices on the fly.
*   **Performance:** The method is efficient for hardware rasterization because it uses simple triangle strips. However, overdraw can be significant if splats overlap heavily.
*   **Strengths:** Simple implementation, compatible with standard graphics pipelines, fast culling.
*   **Limitations:** Fixed quad size may not adapt well to varying voxel densities or anisotropic scaling. The "circle" name is misleading as the primitive is a square quad.

## Background
Circle Splat Rendering, also known as square_splat, is a technique used in voxel-based rendering systems. It is implemented in the `svo_renderer` project by mmalesadev [S1, unofficial]. The method leverages the geometry shader to expand point primitives into quads, allowing for efficient frustum and back-face culling in clip space.

## Sources
[S1] mmalesadev/svo_renderer, https://github.com/mmalesadev/svo_renderer, fetched 2026-10-26 (unofficial)
