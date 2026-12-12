# ClearView (Unified) Renderer

Also called: ClearView (Unified), ClearView Unified Buffer, ClearView WebGL2 Spike

## Overview
ClearView (Unified) is a 3-pass WebGL2 renderer for unstructured hexahedral meshes that uses a Parallel Prefix List (PPLL) to render wireframes and scalar fields entirely on the GPU [S1, unofficial]. It solves the problem of rendering complex unstructured grids in the browser by replacing CPU-side sorting and buffer management with GPU atomic operations and texture-based data storage, adapting a desktop C++ architecture for WebGL2 constraints [S1, unofficial]. It differs from [WebSplatter](1741-websplatter.md) by using explicit geometry (faces/edges) rather than splatting, and from [Web-Based Volume Rendering](5039-web-based-volume-rendering.md) by focusing on mesh wireframe/scalar visualization rather than ray-casted volumetric integration [S1, unofficial].

## How it works
The renderer executes a 3-pass fragment shader pipeline: Clear, Gather, and Resolve [S1, unofficial]. It encodes mesh data in `image2D` textures because WebGL2 lacks Shader Storage Buffer Objects (SSBOs) [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Hexahedral mesh data: positions, connectivity (cell-to-corner indices), and per-cell scalar values [S1, unofficial].
- Camera matrices: Model-View-Projection (MVP), Model-View-Inverse, camera position, look direction [S1, unofficial].
- Rendering parameters: Field of View (FOV), LOD values, colors, scalar range, sphere parameters for clipping [S1, unofficial].

**Outputs:**
- Final composited image with alpha-blended wireframes and scalar field overlays [S1, unofficial].

### Data Structures
**1. Mesh Data Textures**
Data is mapped to 2D textures with a fixed row width `TEX_WIDTH = 4096` to ensure compatibility with WebGL2 drivers that may have lower max texture sizes or SSBO limitations [S1, unofficial]. The height is `ceil(linearCount / 4096)` [S1, unofficial].

*   **Vertex Texture (`vertexTex`)**: Format `RGBA32F`. 1 texel per vertex slot. Stores `(x, y, z, scalar_attribute)` [S1, unofficial].
    *   Layout: `Float32Array`.
    *   Indexing: Per-cell corner `k` (0-7) maps to VTK corner `VTK_TO_STD[k]` [S1, unofficial].
    *   `VTK_TO_STD = [0, 1, 3, 2, 4, 5, 7, 6]` [S1, unofficial].
*   **Face Texture (`faceTex`)**: Format `RG32UI`. 2 texels per face. Stores face corner indices and edge indices [S1, unofficial].
    *   Layout: `Uint32Array`.
    *   Count: `6 * nCells` [S1, unofficial].
*   **Edge Texture (`edgeTex`)**: Format `RG32F`. 1 texel per edge. Stores edge corner indices [S1, unofficial].
    *   Layout: `Float32Array`.
    *   Count: `12 * nCells` [S1, unofficial].
*   **Cell Scalar Texture (`cellScalarTex`)**: Format `R32F`. 1 texel per face. Stores the scalar value for the cell associated with the face [S1, unofficial].
    *   Layout: `Float32Array`.

**2. PPLL Structures**
*   **Start Offset Texture (`startOffsetTex`)**: Format `R32UI`. Size matches viewport (`width x height`). Stores the starting index in the fragment buffer for each pixel [S1, unofficial].
*   **Fragment Buffer Texture (`fragmentBufferTex`)**: Format `RGBA32UI`. Fixed size `2048 x 2048` (4 million entries) [S1, unofficial]. Stores fragment data (position, color, depth, etc.) [S1, unofficial].
*   **Atomic Counter Buffer**: Single `Uint32` value. Tracks the total number of fragments written to the buffer [S1, unofficial].

**3. Hexahedral Topology (STD Layout)**
Corners are indexed in Standard (STD) order:
*   0=c000, 1=c100, 2=c010, 3=c110, 4=c001, 5=c101, 6=c011, 7=c111 [S1, unofficial].
*   **Edges**: 12 per cell, defined as pairs of STD indices [S1, unofficial]:
    *   Bottom (z=0): `[0,1], [1,3], [2,3], [0,2]`
    *   Top (z=1): `[4,5], [5,7], [6,7], [4,6]`
    *   Vertical: `[0,4], [1,5], [3,7], [2,6]` [S1, unofficial].
*   **Faces**: 6 per cell. Each face lists 4 STD corner indices in face-local CCW order (viewed from outside) and 4 edge indices [S1, unofficial]:
    *   -z (bottom): Corners `[0,2,3,1]`, Edges `[3,2,1,0]`
    *   +z (top): Corners `[4,5,7,6]`, Edges `[4,5,6,7]`
    *   -y: Corners `[0,1,5,4]`, Edges `[0,9,4,8]`
    *   +y: Corners `[2,6,7,3]`, Edges `[11,6,10,2]`
    *   -x: Corners `[0,4,6,2]`, Edges `[8,7,11,3]`
    *   +x: Corners `[1,3,7,5]`, Edges `[1,10,5,9]` [S1, unofficial].

### Parameters
*   `FRAG_BUFFER_W = 2048`, `FRAG_BUFFER_H = 2048` [S1, unofficial].
*   `LINKED_LIST_SIZE = FRAG_BUFFER_W * FRAG_BUFFER_H = 4,194,304` [S1, unofficial].
*   `TEX_WIDTH = 4096` [S1, unofficial].
*   Resolve cutoff: 32 fragments per pixel for insertion sort [S1, unofficial].
*   LOD/Coloring uniforms: `uMaxLodValue=1.0`, `uSelectedLodValueFocus=0.4`, `uSelectedLodValueContext=0.7`, `uImportantLineBoostFactor=0.5` [S1, unofficial].

### Steps

**Pass 1: Clear**
1.  Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` (units 0 and 1) with `READ_WRITE` access [S1, unofficial].
2.  Bind atomic counter buffer to binding point 0 [S1, unofficial].
3.  Set viewport to resolution. Disable depth test and culling [S1, unofficial].
4.  Draw 3 triangles (fullscreen quad) to reset all `startOffsetTex` values to -1 [S1, unofficial].

**Pass 2: Gather**
1.  Bind data textures (`faceTex`, `vertexTex`, `edgeTex`, `cellScalarTex`) to texture units 0-3 [S1, unofficial].
2.  Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` (units 0 and 1) with `READ_WRITE` access [S1, unofficial].
3.  Bind atomic counter buffer to binding point 0 [S1, unofficial].
4.  Set uniforms: MVP, Model-View-Inverse, camera position, look direction, sphere parameters, LOD values, colors, scalar range, FOV, viewport dimensions, linked list size [S1, unofficial].
5.  Render `faceCount * 6` triangles (one per face corner, or equivalent primitive setup) [S1, unofficial].
6.  In the fragment shader:
    *   Intersect ray with sphere/plane to determine visibility [S1, unofficial].
    *   Use `atomicAdd` on the counter to get a unique fragment index [S1, unofficial].
    *   Write fragment data to `fragmentBufferTex` at the calculated index [S1, unofficial].
    *   Update `startOffsetTex` for the corresponding pixel to maintain the linked list head [S1, unofficial].

**Pass 3: Resolve**
1.  Bind `startOffsetTex` and `fragmentBufferTex` as `image2D` with `READ_ONLY` access [S1, unofficial].
2.  Set viewport and linked list size [S1, unofficial].
3.  Draw 3 triangles (fullscreen quad) [S1, unofficial].
4.  In the fragment shader:
    *   Walk the linked list starting from `startOffsetTex[gl_FragCoord.xy]` [S1, unofficial].
    *   Collect up to 32 fragments [S1, unofficial].
    *   Sort fragments by depth [S1, unofficial].
    *   Perform alpha blending to produce the final color [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Shader loader for resolving #include directives
def resolve_shader_source(src, sources, depth=0):
    if depth > 10:
        raise Error("Include depth exceeded (recursive include?)")
    lines = src.split('\n')
    changed = False
    for i in range(len(lines)):
        line = lines[i]
        match = re.match(r'^\s*#include\s+"([^"]+)"\s*$', line)
        if match:
            name = match.group(1)
            if name not in sources:
                raise Error(f"Unknown shader include: {name}")
            lines[i] = resolve_shader_source(sources[name], sources, depth + 1)
            changed = True
    return '\n'.join(lines) if changed else src

# Ray-Sphere Intersection
def ray_sphere_intersection(ray_origin, ray_direction, sphere_center, sphere_radius):
    A = ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2
    B = 2.0 * (ray_direction.x * (ray_origin.x - sphere_center.x) +
               ray_direction.y * (ray_origin.y - sphere_center.y) +
               ray_direction.z * (ray_origin.z - sphere_center.z))
    C = (ray_origin.x - sphere_center.x)**2 + (ray_origin.y - sphere_center.y)**2 +
        (ray_origin.z - sphere_center.z)**2 - sphere_radius**2
    
    discriminant = B**2 - 4.0 * A * C
    if discriminant < 0.0:
        return False, None, None, None
    
    discriminant_sqrt = math.sqrt(discriminant)
    t0 = (-B - discriminant_sqrt) / (2.0 * A)
    t1 = (-B + discriminant_sqrt) / (2.0 * A)
    intersection_position = ray_origin + t0 * ray_direction
    return True, t0, t1, intersection_position

# Ray-Plane Intersection
def ray_plane_intersection(ray_origin, ray_direction, plane_point, plane_normal):
    ln = dot(plane_normal, ray_direction)
    if abs(ln) < 1e-4:
        return False, None
    
    pos = dot(plane_normal, ray_origin) - dot(plane_normal, plane_point)
    t = -pos / ln
    intersection_position = ray_origin + t * ray_direction
    return True, intersection_position

# Buffer Building
def build_clearview_buffers(mesh):
    n_cells = mesh.n_cells
    face_count = 6 * n_cells
    vertex_count = 8 * n_cells
    edge_count = 12 * n_cells
    TEX_WIDTH = 4096
    VTK_TO_STD = [0, 1, 3, 2, 4, 5, 7, 6]
    
    def tex_dims(linear_count):
        return {
            'width': TEX_WIDTH,
            'height': math.ceil(linear_count / TEX_WIDTH)
        }
    
    # Vertex Buffer (RGBA32F)
    vertex_dims = tex_dims(vertex_count)
    vertices_tex = np.zeros(vertex_dims['width'] * vertex_dims['height'] * 4, dtype=np.float32)
    for c in range(n_cells):
        for k in range(8):
            std_corner = k
            vtk_corner = VTK_TO_STD[std_corner]
            pi = mesh.cell_conn[c * 8 + vtk_corner]
            linear = c * 8 + std_corner
            col = linear % vertex_dims['width']
            row = linear // vertex_dims['width']
            ti = (row * vertex_dims['width'] + col) * 4
            vertices_tex[ti] = mesh.positions[pi * 3]
            vertices_tex[ti + 1] = mesh.positions[pi * 3 + 1]
            vertices_tex[ti + 2] = mesh.positions[pi * 3 + 2]
            vertices_tex[ti + 3] = mesh.scalars[pi]
            
    # Face Buffer (RG32UI)
    face_dims = tex_dims(face_count)
    faces_tex = np.zeros(face_dims['width'] * face_dims['height'] * 2, dtype=np.uint32)
    # ... (populate faces_tex with corner/edge indices based on HEX_FACES)
    
    # Edge Buffer (RG32F)
    edge_dims = tex_dims(edge_count)
    edges_tex = np.zeros(edge_dims['width'] * edge_dims['height'] * 2, dtype=np.float32)
    # ... (populate edges_tex with corner indices based on HEX_EDGES)
    
    # Cell Scalar Buffer (R32F)
    scalar_dims = tex_dims(face_count)
    cell_scalar_tex = np.zeros(scalar_dims['width'] * scalar_dims['height'], dtype=np.float32)
    # ... (populate cell_scalar_tex)
    
    return {
        'faces': {'texels': faces_tex, 'width': face_dims['width'], 'height': face_dims['height']},
        'vertices': {'texels': vertices_tex, 'width': vertex_dims['width'], 'height': vertex_dims['height']},
        'edges': {'texels': edges_tex, 'width': edge_dims['width'], 'height': edge_dims['height']},
        'cell_scalar': {'texels': cell_scalar_tex, 'width': scalar_dims['width'], 'height': scalar_dims['height']},
        'face_count': face_count,
        'vertex_count': vertex_count,
        'edge_count': edge_count
    }
```

### Edge Cases and Pitfalls
*   **SwiftShader Compatibility**: SwiftShader's WebGL2 implementation does not support `image2D` or `atomic_uint`, returning `null`/`undefined` for `MAX_IMAGE_UNITS` [S1, unofficial].
*   **WebGL2 SSBO Limitation**: WebGL2 lacks SSBOs, requiring all mesh data to be encoded in `image2D` textures with explicit format bindings (`gl.bindImageTexture`) [S1, unofficial].
*   **Shader Recursion**: Shader include resolution must prevent infinite recursion. The loader enforces a maximum depth of 10 [S1, unofficial].
*   **Precision**: Floating point precision in ray intersection calculations should be monitored, especially for small features or large coordinate values [G].

## Operating characteristics
*   **Time Complexity**: O(N) for Gather (N = number of faces) and O(P * K log K) for Resolve (P = pixels, K = fragments per pixel, capped at 32) [S1, unofficial].
*   **Memory Complexity**: O(N) for mesh data textures and O(P * K) for fragment buffer (fixed 4M entries) [S1, unofficial].
*   **Performance**: Tuned for SPE-9 mesh (54,000 faces) with ~30-60 depth [S1, unofficial].
*   **Strengths**: Pure client-side, no server-side processing, leverages GPU parallelism for sorting and blending [S1, unofficial].
*   **Limitations**: WebGL2 constraints (no SSBOs), limited by fragment buffer size (4M entries), potential precision issues in ray casting [S1, unofficial].
*   **When to use**: Browser-based visualization of unstructured hexahedral meshes where interactivity is key [S1, unofficial].
*   **When not to use**: Scenes exceeding 4M fragments per pixel, or when running on hardware/drivers lacking WebGL2 `image2D` support (e.g., SwiftShader) [S1, unofficial].

## Background
ClearView (Unified) is a WebGL2 adaptation of a C++ renderer architecture, originally designed for desktop visualization [S1, unofficial]. It was developed as part of the "geresim-spike" project to enable high-performance volume and mesh rendering in web browsers [S1, unofficial]. The method addresses the specific constraints of WebGL2, such as the absence of SSBOs, by mapping buffer data to textures [S1, unofficial].

## Sources
[S1] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
