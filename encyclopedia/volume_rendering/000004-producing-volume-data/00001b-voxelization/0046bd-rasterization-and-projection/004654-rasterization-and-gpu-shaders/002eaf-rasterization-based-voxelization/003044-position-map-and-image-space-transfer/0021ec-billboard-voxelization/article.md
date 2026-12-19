# Billboard Voxelization
Also called: firstVoxelize, instanced billboard voxelization

## Overview
Billboard Voxelization is a two-pass rasterization-based technique that converts 3D geometry into a voxel grid by rendering instanced quads (billboards) into a high-precision position map [S1, unofficial]. It differs from [Position Map Voxelization](2604-position-map-voxelization.md) and [Hardware-accelerated surface voxelization via 2D textures](4042-hardware-accelerated-surface-voxelization-via-2d-textures.md) by explicitly replacing standard triangle rasterization with instanced billboard rendering in the first pass [G].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D mesh geometry (vertices, normals), volume bounds, voxel resolution (`voxelDim`), camera matrices (Projection $P$, View $V$), and per-voxel instance data (`voxelPosition`, `voxelSize`, `voxelData`) [S1, unofficial].
*   **Output:** A 3D voxel grid populated with attributes, initialized via a 2D `positionMap` texture [S1, unofficial].

**Data Structures:**
1.  **Position Map:** A 2D texture (e.g., `GL_RGBA32F`) storing world-space positions $(pos.x, pos.y, pos.z)$ for each fragment [G].
2.  **Voxel Grid:** A 3D texture or buffer storing voxel attributes (e.g., density, color) [G].
3.  **Billboard Geometry:** Instanced quads defined by a base vertex buffer (4 vertices, 2 triangles) and an instance buffer containing per-voxel data: `voxelPosition` (world center), `voxelSize` (dimensions), and `voxelData` (attributes) [S1, unofficial].
*   **Bit Packing:** Not given in the sources [S1, unofficial].

**Numbered Steps:**
1.  Bind the position map Framebuffer Object (FBO) and clear color and depth buffers to zero [S1, unofficial].
2.  Load the projection matrix $P$, view matrix $V$, and a modified inverse view matrix $V_i$ where translation components are zeroed out before transposing [S1, unofficial].
3.  Upload uniforms for light near plane, clip distance, volume position bounds, and voxel size [S1, unofficial].
4.  Render the instanced quads using the billboard vertex and fragment shaders [S1, unofficial]. The vertex shader constructs a model matrix $M$ from `voxelSize` and `voxelPosition`, transforms the quad to clip space via $P \times V \times M$, and outputs instance data [S1, unofficial]. The fragment shader writes the world-space fragment position to the `positionMap` texture [S1, unofficial].
5.  Unbind the geometry VAO, volume, shader, and framebuffer [S1, unofficial].
6.  Render a full-screen quad. Sample the `positionMap` to retrieve world-space positions, convert them to voxel indices using the volume bounds and resolution, and write the corresponding `voxelData` to the 3D voxel grid [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def billboard_voxelization(mesh, volume_bounds, voxel_dim, P, V, instances):
    # instances: list of dicts with 'position', 'size', 'data'
    
    # 1. Setup FBO
    bind_fbo(position_map_fbo)
    clear_buffers(color=0.0, depth=0.0)

    # 2. Prepare matrices
    Vi = zero_translation(V)
    Vi = transpose(Vi)

    # 3. Upload uniforms
    set_uniform('P', P)
    set_uniform('V', V)
    set_uniform('voxelSize', voxel_dim)
    set_uniform('volumeBounds', volume_bounds)

    # 4. Pass 1: Billboard Rasterization
    bind_shader(billboard_vertex_shader, billboard_fragment_shader)
    bind_buffers(mesh.base_vertices, mesh.base_normals, instances)
    draw_instanced_quad(instance_count=len(instances))
    # Fragment shader writes world-space position to positionMap

    # 5. Unbind
    unbind_vao()
    unbind_volume()
    unbind_shader()
    unbind_fbo()

    # 6. Pass 2: Volume Population
    bind_shader(volume_populate_shader)
    draw_fullscreen_quad()
    # Fragment shader:
    # pos = sample(positionMap, tex_coord)
    # x = voxel_dim * (pos.x - bounds.x_min) / (bounds.x_max - bounds.x_min)
    # y = voxel_dim * (pos.y - bounds.y_min) / (bounds.y_max - bounds.y_min)
    # z = voxel_dim * (pos.z - bounds.z_min) / (bounds.z_max - bounds.z_min)
    # write voxelData to voxel_grid[ivec3(x, y, z)]
```

**Index Conversion Formula:**
Given volume bounds $[x_{min}, x_{max}]$, $[y_{min}, y_{max}]$, $[z_{min}, z_{max}]$ and resolution `voxelDim` (assumed uniform), the voxel indices are calculated as:
$$
x = \text{voxelDim} \times \frac{pos.x - x_{min}}{x_{max} - x_{min}}
$$
$$
y = \text{voxelDim} \times \frac{pos.y - y_{min}}{y_{max} - y_{min}}
$$
$$
z = \text{voxelDim} \times \frac{pos.z - z_{min}}{z_{max} - z_{min}}
$$
Standard integer truncation or floor is implied by the return type `ivec3` in typical GLSL implementations [G].

**Parameters:**
*   `voxelSize`: Uniform vector $(s_x, s_y, s_z)$ defining the scale of each billboard [S1, unofficial].
*   `voxelPosition`: Instance attribute defining the center of each billboard in world space [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Insufficient precision in the position map leads to incorrect voxel indexing [G].
*   **Boundary Conditions:** Positions outside the volume bounds result in negative or out-of-bounds indices [G].
*   **Aliasing:** Solid voxelization of closed polygonal models may exhibit aliasing effects, appearing as prolonged lines where some voxels are missing at the rasterization stage [G].

## Subtopics

### [Position Map FBO Setup](2749-position-map-fbo-setup.md)
Configures the framebuffer targets required for the first pass of billboard voxelization. It differs from standard rendering setups by using `GL_RGBA32F` to store precise world-space coordinates rather than color values, enabling accurate nearest-voxel determination. Choose this setup when high-precision world-space position storage is required for subsequent volume population passes [G].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
