# ClearView (Unified) Renderer

Also called: ClearView (Unified), ClearView Unified Buffer, ClearView WebGL2 Spike

## Overview
ClearView (Unified) is a 3-pass WebGL2 renderer for unstructured hexahedral meshes that replaces Shader Storage Buffer Objects (SSBOs) with `image2D` textures to enable pure client-side rendering in browsers [S1, unofficial]. It uses a Parallel Prefix List (PPLL) structure to gather, sort, and alpha-blend face fragments, supporting both wireframe and scalar field visualization [S1, unofficial]. Unlike [WebSplatter](1741-websplatter.md) which uses splatting, ClearView renders explicit geometry faces, and unlike [Web-Based Volume Rendering](5039-web-based-volume-rendering.md) which may use ray marching, it relies on rasterization with atomic insertion into a texture-based linked list [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Hexahedral mesh data (positions, connectivity, scalars) encoded into four `image2D` textures: `faceTex` (RG32UI), `vertexTex` (RGBA32F), `edgeTex` (RG32F), `cellScalarTex` (R32F) [S1, unofficial].
*   **Output:** Final composited image on the screen [S1, unofficial].

**Data Structures:**
1.  **Start Offset Texture (`startOffsetTex`):** `uimage2D`, format `R32UI`, dimensions matching the viewport [S1, unofficial].
2.  **Fragment Buffer Texture (`fragmentBufferTex`):** `uimage2D`, format `RGBA32UI`, fixed dimensions $2048 \times 2048$ (4 million entries) [S1, unofficial].
3.  **Atomic Counter Buffer:** `ATOMIC_COUNTER_BUFFER`, single `Uint32` value, tracks the total number of fragments inserted into the buffer [S1, unofficial].
4.  **Mesh Data Textures:**
    *   `faceTex`: `RG32UI`, 2 texels per face. Layout: 6 faces per cell.
    *   `vertexTex`: `RGBA32F`, 1 texel per vertex slot. Layout: 8 vertices per cell.
    *   `edgeTex`: `RG32F`, 1 texel per edge. Layout: 12 edges per cell.
    *   `cellScalarTex`: `R32F`, 1 texel per face. Layout: 6 scalars per cell.
    *   All data textures use a fixed row width `TEX_WIDTH = 4096` to ensure compatibility across WebGL2 drivers [S1, unofficial].

**Hexahedral Indexing (STD):**
Vertices are indexed in Standard (STD) order:
*   0=c000, 1=c100, 2=c010, 3=c110, 4=c001, 5=c101, 6=c011, 7=c111 [S1, unofficial].
*   Edges (12 per cell) are defined as pairs of STD indices:
    *   Bottom (z=0): [0,1], [1,3], [2,3], [0,2]
    *   Top (z=1): [4,5], [5,7], [6,7], [4,6]
    *   Vertical: [0,4], [1,5], [3,7], [2,6] [S1, unofficial]
*   Faces (6 per cell) are defined by 4 corners in face-local CCW order (viewed from outside) and 4 edge indices [S1, unofficial]:
    *   -z (bottom): corners [0,2,3,1], edges [3,2,1,0]
    *   +z (top): corners [4,5,7,6], edges [4,5,6,7]
    *   -y: corners [0,1,5,4], edges [0,9,4,8]
    *   +y: corners [2,6,7,3], edges [11,6,10,2]
    *   -x: corners [0,4,6,2], edges [8,7,11,3]
    *   +x: corners [1,3,7,5], edges [1,10,5,9] [S1, unofficial]
*   VTK to STD vertex mapping: `[0, 1, 3, 2, 4, 5, 7, 6]` [S1, unofficial].

**Parameters:**
*   `FRAG_BUFFER_W = 2048`, `FRAG_BUFFER_H = 2048` [S1, unofficial].
*   `LINKED_LIST_SIZE = FRAG_BUFFER_W \times FRAG_BUFFER_H = 4,194,304` [S1, unofficial].
*   `TEX_WIDTH = 4096` [S1, unofficial].
*   LOD/Coloring uniforms: `uMaxLodValue=1.0`, `uSelectedLodValueFocus=0.4`, `uSelectedLodValueContext=0.7`, `uImportantLineBoostFactor=0.5` [S1, unofficial].
*   Resolve cutoff: 32 fragments per pixel for insertion sort [S1, unofficial].

**Steps:**

1.  **Clear Pass:**
    *   Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` (units 0 and 1) [S1, unofficial].
    *   Bind atomic counter buffer [S1, unofficial].
    *   Render a fullscreen triangle (3 vertices) to initialize `startOffsetTex` values to -1 [S1, unofficial].

2.  **Gather Pass:**
    *   Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` (units 0 and 1) [S1, unofficial].
    *   Bind atomic counter buffer [S1, unofficial].
    *   Bind data textures: `faceTex` (unit 0), `vertexTex` (unit 1), `edgeTex` (unit 2), `cellScalarTex` (unit 3) [S1, unofficial].
    *   Set uniforms: MVP matrix, ModelViewInverse, camera position, look direction, sphere parameters, LOD values, colors, scalar range, FOV, viewport dimensions, linked list size [S1, unofficial].
    *   Render `faceCount * 6` triangles (one per face of each hexahedron) [S1, unofficial].
    *   In the fragment shader, use atomic operations to insert fragments into the PPLL structure in `fragmentBufferTex` and update `startOffsetTex` [S1, unofficial].

3.  **Resolve Pass:**
    *   Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` (READ_ONLY) [S1, unofficial].
    *   Set viewport and linked list size [S1, unofficial].
    *   Render a fullscreen triangle [S1, unofficial].
    *   In the fragment shader:
        *   Walk the PPLL for the current pixel's start offset [S1, unofficial].
        *   Sort fragments (insertion sort if count $\le$ 32) [S1, unofficial].
        *   Perform alpha blending to produce the final color [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import re

def resolve_shader_source(src, sources, depth=0):
    if depth > 10:
        raise ValueError("Include depth exceeded")
    lines = src.split('\n')
    changed = False
    for i in range(len(lines)):
        line = lines[i]
        match = re.match(r'^\s*#include\s+"([^"]+)"\s*$', line)
        if match:
            name = match.group(1)
            if name not in sources:
                raise ValueError(f"Unknown shader include: {name}")
            lines[i] = resolve_shader_source(sources[name], sources, depth + 1)
            changed = True
    return '\n'.join(lines) if changed else src

def ray_sphere_intersection(ray_origin, ray_direction, sphere_center, sphere_radius):
    A = ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2
    B = 2.0 * (ray_direction.x * (ray_origin.x - sphere_center.x) +
               ray_direction.y * (ray_origin.y - sphere_center.y) +
               ray_direction.z * (ray_origin.z - sphere_center.z))
    C = (ray_origin.x - sphere_center.x)**2 + (ray_origin.y - sphere_center.y)**2 + \
        (ray_origin.z - sphere_center.z)**2 - sphere_radius**2
    discriminant = B**2 - 4.0 * A * C
    if discriminant < 0.0:
        return False, None, None, None
    discriminant_sqrt = math.sqrt(discriminant)
    t0 = (-B - discriminant_sqrt) / (2.0 * A)
    t1 = (-B + discriminant_sqrt) / (2.0 * A)
    intersection_position = ray_origin + t0 * ray_direction
    return True, t0, t1, intersection_position

def ray_plane_intersection(ray_origin, ray_direction, plane_point, plane_normal):
    ln = plane_normal.x * ray_direction.x + plane_normal.y * ray_direction.y + plane_normal.z * ray_direction.z
    if abs(ln) < 1e-4:
        return False, None
    pos = (plane_normal.x * ray_origin.x + plane_normal.y * ray_origin.y + plane_normal.z * ray_origin.z) - \
          (plane_normal.x * plane_point.x + plane_normal.y * plane_point.y + plane_normal.z * plane_point.z)
    t = -pos / ln
    intersection_position = ray_origin + t * ray_direction
    return True, intersection_position

def build_clearview_buffers(mesh):
    n_cells = mesh.n_cells
    face_count = 6 * n_cells
    vertex_count = 8 * n_cells
    edge_count = 12 * n_cells
    tex_width = 4096
    vtk_to_std = [0, 1, 3, 2, 4, 5, 7, 6]

    # Vertex buffer: RGBA32F, 1 texel = 4 floats (x, y, z, attr)
    vertex_height = math.ceil(vertex_count / tex_width)
    vertices_tex = [0.0] * (tex_width * vertex_height * 4)
    for c in range(n_cells):
        for k in range(8):
            std_corner = k
            vtk_corner = vtk_to_std[std_corner]
            pi = mesh.cell_conn[c * 8 + vtk_corner]
            linear = c * 8 + std_corner
            col = linear % tex_width
            row = math.floor(linear / tex_width)
            ti = (row * tex_width + col) * 4
            vertices_tex[ti] = mesh.positions[pi * 3]
            vertices_tex[ti + 1] = mesh.positions[pi * 3 + 1]
            vertices_tex[ti + 2] = mesh.positions[pi * 3 + 2]
            vertices_tex[ti + 3] = mesh.scalars[pi]

    # Face buffer: RG32UI, 2 texels/face (corner indices)
    face_height = math.ceil(face_count / tex_width)
    faces_tex = [0] * (tex_width * face_height * 2)
    for c in range(n_cells):
        for f in range(6):
            face_idx = c * 6 + f
            linear = face_idx
            col = linear % tex_width
            row = math.floor(linear / tex_width)
            ti = (row * tex_width + col) * 2
            faces_tex[ti] = HEX_FACES[f].corners[0]
            faces_tex[ti + 1] = HEX_FACES[f].corners[1]

    # Edge buffer: RG32F, 1 texel/edge
    edge_height = math.ceil(edge_count / tex_width)
    edges_tex = [0.0] * (tex_width * edge_height * 2)
    for c in range(n_cells):
        for e in range(12):
            edge_idx = c * 12 + e
            linear = edge_idx
            col = linear % tex_width
            row = math.floor(linear / tex_width)
            ti = (row * tex_width + col) * 2
            edges_tex[ti] = HEX_EDGES[e][0]
            edges_tex[ti + 1] = HEX_EDGES[e][1]

    # Cell scalar buffer: R32F, 1 texel/face
    scalar_height = math.ceil(face_count / tex_width)
    scalars_tex = [0.0] * (tex_width * scalar_height)
    for c in range(n_cells):
        for f in range(6):
            scalar_idx = c * 6 + f
            linear = scalar_idx
            col = linear % tex_width
            row = math.floor(linear / tex_width)
            ti = row * tex_width + col
            scalars_tex[ti] = mesh.scalars[mesh.cell_conn[c * 8]]

    return {
        'faces': {'texels': faces_tex, 'width': tex_width, 'height': face_height},
        'vertices': {'texels': vertices_tex, 'width': tex_width, 'height': vertex_height},
        'edges': {'texels': edges_tex, 'width': tex_width, 'height': edge_height},
        'cell_scalar': {'texels': scalars_tex, 'width': tex_width, 'height': scalar_height},
        'face_count': face_count,
        'vertex_count': vertex_count,
        'edge_count': edge_count
    }

def run_clearview_renderer(mesh_data, viewport_w, viewport_h):
    buffers = build_clearview_buffers(mesh_data)
    start_offset_tex = create_image2D(viewport_w, viewport_h, format='R32UI')
    fragment_buffer_tex = create_image2D(2048, 2048, format='RGBA32UI')
    atomic_counter = [0]

    # Pass 1: Clear
    for y in range(viewport_h):
        for x in range(viewport_w):
            start_offset_tex[y][x] = -1

    # Pass 2: Gather
    for face_idx in range(buffers['face_count']):
        # Compute screen-space triangles for the face
        # For each fragment generated:
        #   atomic_add(fragment_buffer_tex, atomic_counter)
        #   write fragment data to fragment_buffer_tex
        #   update start_offset_tex for the pixel

    # Pass 3: Resolve
    for y in range(viewport_h):
        for x in range(viewport_w):
            offset = start_offset_tex[y][x]
            fragments = gather_fragments(fragment_buffer_tex, offset)
            if len(fragments) <= 32:
                fragments = insertion_sort(fragments)
            color = alpha_blend(fragments)
            write_to_screen(x, y, color)
```

## Operating characteristics
*   **Time Complexity:** The Gather pass is $O(F)$ where $F$ is the number of faces, as each face generates a draw call for its triangles and performs atomic operations [S1, unofficial]. The Resolve pass is $O(P \cdot K)$ where $P$ is the number of pixels and $K$ is the number of fragments per pixel (up to 32 for insertion sort) [S1, unofficial].
*   **Memory Complexity:** $O(V + E + F)$ for mesh data textures, plus $O(W \cdot H)$ for `startOffsetTex` and $O(4 \text{ MB})$ for `fragmentBufferTex` (fixed 2048x2048) [S1, unofficial].
*   **Measured Performance:** Tuned for SPE-9 mesh (54,000 faces, ~30-60 depth) [S1, unofficial]. The 2048x2048 fragment buffer holds ~4 million fragments, consuming ~64 MB at RGBA32UI [S1, unofficial].
*   **Strengths:** Pure client-side, no server-side SSBO support needed, works in WebGL2 browsers [S1, unofficial].
*   **Limitations:** Fixed fragment buffer size limits maximum depth/complexity [S1, unofficial]. SwiftShader does not support `image2D` or `atomic_uint` [S1, unofficial].
*   **When to use:** WebGL2 environments requiring unstructured mesh visualization without server-side processing [S1, unofficial].
*   **When not to use:** When SSBOs are available (use native PPLL), or when mesh complexity exceeds 4 million fragments per pixel [S1, unofficial].

## Background
ClearView (Unified) adapts a C++ renderer for Three.js + WebGL2 [S1, unofficial]. It addresses the limitation of WebGL2 lacking Shader Storage Buffer Objects (SSBOs) by mapping data to `image2D` textures [S1, unofficial]. The method is based on the Parallel Prefix List (PPLL) algorithm for unstructured mesh rendering [S1, unofficial].

## Sources
[S1] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
