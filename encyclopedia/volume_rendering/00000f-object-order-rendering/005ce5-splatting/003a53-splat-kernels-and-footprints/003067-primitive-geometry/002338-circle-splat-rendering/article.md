# Circle Splat Rendering

## Overview
Circle Splat Rendering is a volume rendering technique where volumetric data elements (voxels) are projected into screen space as 2D quads, referred to as "splats," which are then rasterized and composited [S1, unofficial]. It differs from other splatting primitives by using a fixed-size quad geometry in view space, scaled by a global parameter, rather than adapting the primitive shape to the local voxel geometry or using complex analytic footprints [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of voxels, each defined by position $\mathbf{p}_i$, color $C_i$, and normal $\mathbf{n}_i$ [S1, unofficial].
*   **Uniforms:** Model-View matrix $M_V$, Projection matrix $P$, entity scale $s$, grid length $L$, splat size parameter $k$, and a back-face culling flag [S1, unofficial].
*   **Output:** A rasterized image buffer with accumulated color and opacity [S1, unofficial].

**Data Structures**
The pipeline uses a vertex shader input stream containing position, color, and normal attributes [S1, unofficial]. A geometry shader expands each point primitive into a triangle strip of four vertices forming a quad [S1, unofficial].

**Steps**
1.  **Transform to View Space:** The voxel position $\mathbf{p}_{view}$ is computed by applying the Model-View matrix $M_V$ to the input position [S1, unofficial].
    $$ \mathbf{p}_{view} = M_V \cdot \mathbf{p}_{input} $$
2.  **Transform to Clip Space:** The view-space position is projected to clip space $\mathbf{p}_{clip}$ using the Projection matrix $P$, followed by perspective division to obtain normalized device coordinates (NDC) $\mathbf{p}_{ndc}$ [S1, unofficial].
    $$ \mathbf{p}_{clip} = P \cdot \mathbf{p}_{view} $$
    $$ \mathbf{p}_{ndc} = \frac{\mathbf{p}_{clip}}{\mathbf{p}_{clip}.w} $$
3.  **Compute Splat Offset:** The physical size of the splat in view space, $d_{offset}$, is calculated based on the splat size parameter $k$, the entity scale $s$, and the grid length $L$ [S1, unofficial]. The factor $\sqrt{2}$ ensures the quad diagonal aligns with the voxel diagonal [S1, unofficial].
    $$ d_{offset} = k \cdot \frac{s}{L} \cdot \sqrt{2} $$
4.  **Compute Frustum Culling Border:** To ensure the entire quad is considered for culling, the half-edge length in clip space is estimated by projecting a reference point for the right edge midpoint [S1, unofficial]. The half-edge length in NDC is $h_{clip} = \text{distance}(\mathbf{p}_{ndc}, \mathbf{p}_{right\_mid\_ndc})$ [S1, unofficial]. The culling border $B$ is set to $B = 1 + h_{clip}$ [S1, unofficial].
5.  **Frustum Culling:** If the absolute value of the $x$ or $y$ component of $\mathbf{p}_{ndc}$ exceeds the border $B$, the primitive is discarded [S1, unofficial]. The source implementation checks only $x$ and $y$ against the border [S1, unofficial].
6.  **Back-Face Culling:** The view-space normal $\mathbf{n}_{view}$ is computed by transforming the input normal with $M_V$ [S1, unofficial]. If back-face culling is enabled, the primitive is discarded if the dot product between the view-space normal and the vector from the camera to the voxel is negative [S1, unofficial].
7.  **Emit Quad Vertices:** Four vertices are emitted forming a triangle strip [S1, unofficial]. The vertices are defined in view space by offsetting the center $\mathbf{p}_{view}$ by $\pm 0.5 \cdot d_{offset}$ in $x$ and $y$, then projected to clip space [S1, unofficial]. Each vertex is emitted with texture coordinates $(0,0), (1,0), (0,1), (1,1)$ respectively [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def circle_splat_render(voxels, MV, P, scale, grid_length, splat_size, cull_invisible_faces):
    """
    Renders voxels as circle splats (quads) following the geometry shader pipeline.
    :param voxels: List of dicts with keys 'pos' (x,y,z), 'color' (r,g,b,a), 'normal' (x,y,z)
    :param MV: 4x4 Model-View matrix (list of lists)
    :param P: 4x4 Projection matrix (list of lists)
    :param scale: Entity scale factor
    :param grid_length: Grid length
    :param splat_size: Uniform splat size parameter
    :param cull_invisible_faces: Boolean for back-face culling
    :return: List of emitted quads (each quad is a list of 4 vertex dicts)
    """
    import math

    def mat_mul_vec(M, v):
        # Standard column-major matrix-vector multiplication
        return (
            M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2] + M[0][3]*v[3],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2] + M[1][3]*v[3],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2] + M[2][3]*v[3],
            M[3][0]*v[0] + M[3][1]*v[1] + M[3][2]*v[2] + M[3][3]*v[3]
        )

    def ndc(v_clip):
        return (v_clip[0]/v_clip[3], v_clip[1]/v_clip[3], v_clip[2]/v_clip[3])

    def dist_2d(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    sqrt2 = 1.414213
    emitted_quads = []

    for voxel in voxels:
        # 1. Transform to View Space
        p_view = mat_mul_vec(MV, (*voxel['pos'], 1.0))
        
        # 2. Transform to Clip Space and NDC
        p_clip = mat_mul_vec(P, p_view)
        if p_clip[3] <= 0.0:
            continue  # Guard against division by zero [G]
        p_ndc = ndc(p_clip)

        # 3. Compute Splat Offset
        voxel_offset = splat_size * (scale / grid_length) * sqrt2

        # 4. Compute Frustum Culling Border
        right_mid_view = (p_view[0] + 0.5 * voxel_offset, p_view[1], p_view[2], p_view[3])
        right_mid_clip = mat_mul_vec(P, right_mid_view)
        if right_mid_clip[3] <= 0.0:
            continue
        right_mid_ndc = ndc(right_mid_clip)

        half_edge_length = dist_2d(p_ndc, right_mid_ndc)
        frustum_border = 1.0 + half_edge_length

        # 5. Frustum Culling (X and Y check as per source)
        if abs(p_ndc[0]) > frustum_border or abs(p_ndc[1]) > frustum_border:
            continue

        # 6. Back-Face Culling
        if cull_invisible_faces:
            n_view = mat_mul_vec(MV, (*voxel['normal'], 0.0))
            cam_to_voxel = (-p_view[0], -p_view[1], -p_view[2])
            dot_product = n_view[0]*cam_to_voxel[0] + n_view[1]*cam_to_voxel[1] + n_view[2]*cam_to_voxel[2]
            if dot_product < 0:
                continue

        # 7. Emit Quad Vertices
        offset = 0.5 * voxel_offset
        view_offsets = [
            (p_view[0] - offset, p_view[1] - offset, p_view[2], p_view[3]), # BL
            (p_view[0] + offset, p_view[1] - offset, p_view[2], p_view[3]), # BR
            (p_view[0] - offset, p_view[1] + offset, p_view[2], p_view[3]), # TL
            (p_view[0] + offset, p_view[1] + offset, p_view[2], p_view[3])  # TR
        ]
        
        quad_vertices = []
        tex_coords = [(0,0), (1,0), (0,1), (1,1)]
        
        for i, v_view in enumerate(view_offsets):
            v_clip = mat_mul_vec(P, v_view)
            if v_clip[3] <= 0.0:
                continue
            quad_vertices.append({
                'ndc': ndc(v_clip),
                'clip': v_clip,
                'tex_coord': tex_coords[i],
                'color': voxel['color']
            })
        
        emitted_quads.append(quad_vertices)

    return emitted_quads
```

**Parameters**
*   `splatSize`: Uniform scaling factor for the quad size [S1, unofficial].
*   `scale`: Entity scale [S1, unofficial].
*   `gridLength`: Grid length [S1, unofficial].
*   `cullInvisibleFaces`: Boolean enabling back-face culling [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Precision:** Perspective division requires a guard for $w \le 0$ to avoid division by zero if a voxel is behind the camera plane [G].
*   **Boundaries:** The frustum culling border is calculated based on the right edge midpoint; this provides a conservative bounding check for the quad in the source implementation [S1, unofficial].
*   **Degenerate Input:** A zero `gridLength` causes division by zero in the offset calculation; implementation must guard against this [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed independently in the geometry shader [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel, as the geometry shader generates vertices on the fly [S1, unofficial].
*   **Performance:** The method is efficient for hardware rasterization because it uses simple triangle strips, though overdraw can be significant if splats overlap heavily [S1, unofficial].
*   **Strengths:** Simple implementation, compatible with standard graphics pipelines, and fast culling [S1, unofficial].
*   **Limitations:** Fixed quad size may not adapt well to varying voxel densities or anisotropic scaling, and the "circle" name is misleading as the primitive is a square quad [S1, unofficial].

## Background
Circle Splat Rendering, also known as square_splat, is a technique used in voxel-based rendering systems [S1, unofficial]. It leverages the geometry shader to expand point primitives into quads, allowing for efficient frustum and back-face culling in clip space [S1, unofficial].

## Sources
[S1] mmalesadev/svo_renderer, https://github.com/mmalesadev/svo_renderer, fetched 2026-10-26 (unofficial)
