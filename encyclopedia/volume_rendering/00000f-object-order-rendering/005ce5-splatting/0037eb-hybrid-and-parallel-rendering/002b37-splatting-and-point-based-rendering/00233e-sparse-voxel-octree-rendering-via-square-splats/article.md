# Sparse Voxel Octree Rendering via Square Splats

Also called: SVO Renderer, Square Splat Rendering

## Overview
Sparse Voxel Octree Rendering via Square Splats visualizes sparse voxel octrees by converting leaf voxels into square billboards using a geometry shader within a programmable OpenGL graphics pipeline [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse voxel octree where leaf voxels provide position, color, and normal data [S1, unofficial].
*   **Output:** A 2D image rendered via OpenGL rasterization [S1, unofficial].

**Data Structures:**
The input data is passed to the vertex shader as attributes:
*   `voxelPosition`: `vec3` (world-space position of the voxel center) [S1, unofficial].
*   `voxelColor`: `vec3` (RGB color) [S1, unofficial].
*   `voxelNormal`: `vec3` (surface normal) [S1, unofficial].
Uniforms include:
*   `MV`: Model-View matrix (`mat4`) [S1, unofficial].
*   `P`: Projection matrix (`mat4`) [S1, unofficial].
*   `voxelOffset`: `vec2` (full side length of the splat in view space) [S1, unofficial].
*   `cullInvisibleFaces`: `bool` (flag for back-face culling) [S1, unofficial].

**Algorithm Steps:**
1.  **Vertex Shader Processing:** For each leaf voxel, the vertex shader transforms the world-space position and normal to view space using the Model-View matrix [S1, unofficial].
2.  **Geometry Shader Invocation:** The vertex shader emits a point primitive containing the view-space position, color, and normal [S1, unofficial].
3.  **Clip-Space Transformation:** The geometry shader transforms the voxel position to clip space using the Projection matrix [S1, unofficial].
4.  **Splat Size Calculation:** The half-edge length in clip space is computed by projecting a right-edge midpoint to clip space, performing perspective division, and calculating the Euclidean distance to the center [S1, unofficial].
5.  **Frustum Culling:** The splat is discarded if the clip-space center coordinates exceed the frustum bounds adjusted by the half-edge length [S1, unofficial].
6.  **Back-Face Culling (Optional):** If `cullInvisibleFaces` is enabled, the dot product between the view direction (camera to voxel) and the view-space normal is checked; if negative, the face is invisible and the splat is skipped [S1, unofficial].
7.  **Square Generation:** A triangle strip of four vertices is generated. The corners are defined in view space relative to the voxel center and `voxelOffset`, then transformed to clip space via the Projection matrix [S1, unofficial].
8.  **Final Projection:** Texture coordinates $(0,0)$ to $(1,1)$ are assigned to the four vertices for potential texturing [S1, unofficial].

**Formulas:**
*   View-space position: $P_{view} = MV \times [P_{world}, 1.0]^T$ [S1, unofficial].
*   View-space normal: $N_{view} = MV \times [N_{world}, 0.0]^T$ (treated as a vector, translation ignored) [S1, unofficial].
*   Clip-space position: $P_{clip} = P \times [P_{view}, 1.0]^T$, followed by perspective division $P_{clip} \leftarrow P_{clip} / P_{clip}.w$ [S1, unofficial].
*   Half-edge length in clip space: $L_{clip} = \text{distance}(P_{clip}.xy, P_{right\_mid\_clip}.xy)$, where $P_{right\_mid\_clip}$ is the projected midpoint of the voxel's right edge [S1, unofficial].
*   Frustum culling condition: $|P_{clip}.x| > 1 + L_{clip} \lor |P_{clip}.y| > 1 + L_{clip}$ [S1, unofficial].
*   Back-face culling condition: $\text{dot}(-P_{view}, N_{view}) < 0$ [S1, unofficial].
*   Corner positions in view space: $C_{view}.xy = P_{view}.xy + (c_x, c_y) \times \text{voxelOffset}$, where $(c_x, c_y) \in \{(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)\}$ [S1, unofficial].

**Parameters:**
*   `voxelOffset`: Controls the physical size of the square splat in view space [S1, unofficial].
*   `cullInvisibleFaces`: Boolean flag that toggles back-face culling [S1, unofficial].

**Edge Cases:**
*   **Precision:** Clip-space size calculation requires explicit perspective division to account for depth-dependent scaling [S1, unofficial].
*   **Boundaries:** Frustum culling uses a border of $1 + L_{clip}$ to prevent clipping artifacts at the edge of the view volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vertex_shader(voxel_position_world, voxel_color, voxel_normal, MV):
    pos_view = MV * vec4(voxel_position_world, 1.0)
    pos_view = pos_view.xyz
    normal_view = MV * vec4(voxel_normal, 0.0)
    normal_view = normal_view.xyz
    return {'pos_view': pos_view, 'color': voxel_color, 'normal_view': normal_view}

def geometry_shader(point, MV, P, voxel_offset, cull_invisible_faces):
    pos_view = point['pos_view']
    normal_view = point['normal_view']

    pos_clip = P * vec4(pos_view, 1.0)
    pos_clip /= pos_clip.w

    # Calculate half-edge length in clip space by projecting a right-edge midpoint
    right_mid_view = vec3(pos_view.x + voxel_offset.x * 0.5, pos_view.y, pos_view.z)
    right_mid_clip = P * vec4(right_mid_view, 1.0)
    right_mid_clip /= right_mid_clip.w
    half_edge_clip = distance(pos_clip.xy, right_mid_clip.xy)
    frustum_border = 1.0 + half_edge_clip

    if abs(pos_clip.x) > frustum_border or abs(pos_clip.y) > frustum_border:
        return []

    # Back-face culling: dot product of view direction and normal
    if cull_invisible_faces and dot(-pos_view, normal_view) < 0:
        return []

    corners_view_xy = [
        pos_view.xy + vec2(-0.5, -0.5) * voxel_offset,
        pos_view.xy + vec2(0.5, -0.5) * voxel_offset,
        pos_view.xy + vec2(-0.5, 0.5) * voxel_offset,
        pos_view.xy + vec2(0.5, 0.5) * voxel_offset
    ]

    vertices = []
    for i, corner_xy in enumerate(corners_view_xy):
        # The source code uses voxelPosViewSpace.zw for the z and w components.
        # Standard interpretation passes z and 1.0 for a point primitive.
        corner_view = vec4(corner_xy, pos_view.z, 1.0)
        corner_clip = P * corner_view
        corner_clip /= corner_clip.w
        texcoord = vec2(i % 2, i // 2)
        vertices.append({'position': corner_clip, 'texcoord': texcoord})
    return vertices
```

## Subtopics

### [Voxel Splatting to Pixel Footprints](3613-voxel-splatting-to-pixel-footprints.md)
A rasterization technique where each voxel in a cluster is processed by a single invocation, projecting its footprint box to the pixel centers it covers, replacing the previous method of walking every pixel of a brick's rectangle through its cells. It solves the inefficiency of processing pixels that no voxel footprint covers, particularly at shallow voxel levels where footprints are small fractions of cell sizes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
The method was developed as part of the `svo_renderer` project to render sparse voxel octrees generated by `ooc_svo_builder` [S1, unofficial]. It leverages the programmable graphics pipeline in OpenGL to handle the rendering workload [S1, unofficial].

## Sources
[S1] mmalesadev/svo_renderer, https://github.com/mmalesadev/svo_renderer, fetched 2026-10-26 (unofficial)
