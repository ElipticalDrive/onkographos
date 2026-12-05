# Circle Splat Rendering
## Overview
Circle Splat Rendering is a volume rendering technique where volumetric entities (voxels) are projected as 2D quads in screen space [S1, unofficial]. It solves the problem of efficiently rasterizing large datasets by mapping object-space coordinates to screen-space footprints via projection matrices [G]. It is distinguished from sibling methods like [Line Capsule Primitive](3131-line-capsule-primitive.md) and [Tetrahedral Splatting](3181-tetrahedral-splatting.md) by its use of fixed-offset square quads rather than parametric or complex geometric primitives [S1, unofficial].

## How it works
**Inputs:**
*   Model-View matrix ($MV$) and Projection matrix ($P$) [S1, unofficial].
*   Voxel position in clip space ($gl\_in[0].gl\_Position$) [S1, unofficial].
*   Voxel color and normal attributes [S1, unofficial].
*   Uniforms: `splatSize` (scalar), `scale` (entity scale), `gridLength` (grid scale), `cullInvisibleFaces` (boolean) [S1, unofficial].

**Outputs:**
*   Triangle strip of 4 vertices representing the splat quad [S1, unofficial].
*   Interpolated color and normal for fragment shading [S1, unofficial].

**Data Structures:**
The implementation uses a geometry shader stage [S1, unofficial]. Input is a single point (representing a voxel center) [S1, unofficial]. Output is a `triangle_strip` with `max_vertices = 4` [S1, unofficial].

**Steps:**
1.  **Transform to View Space:** Multiply the input clip-space position by the Model-View matrix to get view-space coordinates [S1, unofficial].
    $$ \mathbf{p}_{view} = MV \cdot \mathbf{p}_{clip\_input} $$
2.  **Transform to Normalized Device Coordinates (NDC):** Multiply by the Projection matrix and perform perspective division [S1, unofficial].
    $$ \mathbf{p}_{ndc} = \frac{P \cdot \mathbf{p}_{view}}{w} $$
3.  **Calculate Voxel Offset:** Compute the physical size of the splat in view space [S1, unofficial].
    $$ \text{voxelOffset} = \text{splatSize} \times \frac{\text{scale}}{\text{gridLength}} \times \sqrt{2} $$
    Where $\sqrt{2} \approx 1.414213$ [S1, unofficial].
4.  **Compute Clip-Space Half-Edge:** Determine the distance in NDC from the center to the right edge midpoint to establish the splat's screen-space extent [S1, unofficial].
    $$ \mathbf{p}_{right\_mid} = \frac{P \cdot [\mathbf{p}_{view}.xy + \text{voxelOffset} \cdot [0.5, 0], \mathbf{p}_{view}.zw]}{w} $$
    $$ \text{halfEdge} = \text{distance}(\mathbf{p}_{ndc}, \mathbf{p}_{right\_mid}) $$
5.  **Frustum Culling:** Define a culling border slightly larger than the half-edge to prevent gaps [S1, unofficial]. Discard the primitive if the NDC center exceeds this border [S1, unofficial].
    $$ \text{border} = 1 + \text{halfEdge} $$
    If $|\mathbf{p}_{ndc}.x| > \text{border}$ or $|\mathbf{p}_{ndc}.y| > \text{border}$, discard [S1, unofficial].
6.  **Back-Face Culling (Optional):** If `cullInvisibleFaces` is true, compute the view-space normal and discard if facing away from the camera [S1, unofficial].
    $$ \mathbf{n}_{view} = MV \cdot [\mathbf{n}, 0] $$
    If $\mathbf{n}_{view} \cdot (\mathbf{0} - \mathbf{p}_{view}) < 0$, discard [S1, unofficial].
7.  **Emit Vertices:** Generate four vertices for a triangle strip [S1, unofficial]. The vertices are defined in view space using the offset, then transformed to clip space [S1, unofficial].
    *   Bottom-Left: $\mathbf{p}_{view} + [-0.5, -0.5] \cdot \text{voxelOffset}$ [S1, unofficial].
    *   Bottom-Right: $\mathbf{p}_{view} + [0.5, -0.5] \cdot \text{voxelOffset}$ [S1, unofficial].
    *   Top-Left: $\mathbf{p}_{view} + [-0.5, 0.5] \cdot \text{voxelOffset}$ [S1, unofficial].
    *   Top-Right: $\mathbf{p}_{view} + [0.5, 0.5] \cdot \text{voxelOffset}$ [S1, unofficial].
    Each vertex is transformed by $P$ for `gl_Position` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec4:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w
    def __add__(self, o): return Vec4(self.x+o.x, self.y+o.y, self.z+o.z, self.w+o.w)
    def __sub__(self, o): return Vec4(self.x-o.x, self.y-o.y, self.z-o.z, self.w-o.w)
    def __mul__(self, s): return Vec4(self.x*s, self.y*s, self.z*s, self.w*s)
    def __truediv__(self, s): return Vec4(self.x/s, self.y/s, self.z/s, self.w/s)
    def __matmul__(self, M):
        return Vec4(
            M[0][0]*self.x + M[1][0]*self.y + M[2][0]*self.z + M[3][0]*self.w,
            M[0][1]*self.x + M[1][1]*self.y + M[2][1]*self.z + M[3][1]*self.w,
            M[0][2]*self.x + M[1][2]*self.y + M[2][2]*self.z + M[3][2]*self.w,
            M[0][3]*self.x + M[1][3]*self.y + M[2][3]*self.z + M[3][3]*self.w
        )

def distance(v1, v2):
    return math.sqrt((v1.x-v2.x)**2 + (v1.y-v2.y)**2 + (v1.z-v2.z)**2 + (v1.w-v2.w)**2)

def dot(v1, v2):
    return v1.x*v2.x + v1.y*v2.y + v1.z*v2.z

def process_splat(voxel_pos_clip_input, voxel_color, voxel_normal, MV, P, splat_size, scale, grid_length, cull_invisible_faces):
    # 1. Transform to View Space
    voxel_pos_view = voxel_pos_clip_input @ MV

    # 2. Transform to Normalized Device Coordinates (NDC)
    voxel_pos_ndc = (voxel_pos_view @ P) / voxel_pos_view.w

    # 3. Calculate Voxel Offset
    voxel_offset = splat_size * (scale / grid_length) * math.sqrt(2)

    # 4. Compute Clip-Space Half-Edge for Culling
    right_edge_mid_view = Vec4(voxel_pos_view.x + 0.5 * voxel_offset, voxel_pos_view.y, voxel_pos_view.z, voxel_pos_view.w)
    right_edge_mid_ndc = (right_edge_mid_view @ P) / right_edge_mid_view.w
    half_edge = distance(voxel_pos_ndc, right_edge_mid_ndc)
    frustum_border = 1.0 + half_edge

    # 5. Frustum Culling
    if abs(voxel_pos_ndc.x) > frustum_border or abs(voxel_pos_ndc.y) > frustum_border:
        return None

    # 6. Back-Face Culling
    if cull_invisible_faces:
        normal_view = Vec4(voxel_normal[0], voxel_normal[1], voxel_normal[2], 0.0) @ MV
        view_to_origin = Vec4(-voxel_pos_view.x, -voxel_pos_view.y, -voxel_pos_view.z, 0.0)
        if dot(view_to_origin, Vec4(normal_view.x, normal_view.y, normal_view.z, 0.0)) < 0:
            return None

    # 7. Emit Vertices
    vertices = []
    offsets = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
    tex_coords = [(0, 0), (1, 0), (0, 1), (1, 1)]

    for i in range(4):
        ox, oy = offsets[i]
        v_view = Vec4(voxel_pos_view.x + ox * voxel_offset,
                      voxel_pos_view.y + oy * voxel_offset,
                      voxel_pos_view.z,
                      voxel_pos_view.w)
        v_clip = v_view @ P
        vertices.append((v_clip, tex_coords[i], voxel_color, voxel_normal))

    return vertices
```

## Operating characteristics
*   **Complexity:** $O(1)$ per voxel for geometry generation [G].
*   **Memory:** Minimal overhead; requires storage for MV/P matrices and uniform parameters [G].
*   **Strengths:** Simple implementation; efficient rasterization via standard triangle strips; effective frustum culling [S1, unofficial].
*   **Limitations:** Square footprints may alias or leave gaps between adjacent splats if not properly blended or if `splatSize` is not tuned to the grid resolution [G].

## Background
This method is implemented in the `svo_renderer` project, which uses a geometry shader to expand point primitives into square quads for volume visualization [S1, unofficial].

## Sources
[S1] mmalesadev/svo_renderer, https://github.com/mmalesadev/svo_renderer, fetched 2026-10-26 (unofficial)
