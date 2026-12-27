# Axis-Aligned Bounding Box Geometry

Also called: AABB Geometry, Mesh Bounding Box Visualization, RenderClippedBoundingBox, Volume Extent Bounding Box

## Overview
Renders the clipped bounding box geometry to the framebuffer, optionally including texture coordinates [S1, unofficial]. It defines the geometry for a bounding box using 36 vertices (12 triangles) to render the volume extent [S2, unofficial]. It is distinct from [Bounding Box Drawing](2733-bounding-box-drawing.md) which may use simpler line primitives, and [Debug Voxel Visualization](7095-debug-voxel-visualization.md) which visualizes individual voxels rather than the aggregate extent [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `minB` (minimum corner) [S2, unofficial], `maxB` (maximum corner) [S2, unofficial], `tcoordFlag` (boolean/int flag indicating whether to render texture coordinates) [S1, unofficial], `currentBlock` (size_t index of the current rendering block) [S1, unofficial], `numberOfBlocks` (size_t total number of blocks to process) [S1, unofficial], `renWin` (vtkRenderWindow pointer for context and framebuffer access) [S1, unofficial].
*   **Outputs:** Rendered bounding box geometry in the framebuffer [S1, unofficial].

**Data Structures:**
*   **Vertices Array:** Flat array of 36 floats (12 triangles $\times$ 3 vertices $\times$ 3 components) defining 6 faces [S2, unofficial]. Alternatively stored as `std::vector<glm::vec3>` [S3, unofficial].

**Steps:**
1.  **Validation:** Check if `currentBlock` is within $[0, \text{numberOfBlocks})$ [S1, unofficial]. Return `true` if rendering should abort, `false` otherwise [S1, unofficial].
2.  **Geometry Generation:** Define 12 triangles (6 faces) using `minB` and `maxB` [S2, unofficial][S3, unofficial].
    *   Front Face (max.z): $(min.x, max.y, max.z) \to (min.x, min.y, max.z) \to (max.x, max.y, max.z)$ and $(max.x, max.y, max.z) \to (min.x, min.y, max.z) \to (max.x, min.y, max.z)$ [S3, unofficial].
    *   Back Face (min.z): $(max.x, max.y, min.z) \to (max.x, min.y, min.z) \to (min.x, max.y, min.z)$ and $(min.x, max.y, min.z) \to (max.x, min.y, min.z) \to (min.x, min.y, min.z)$ [S3, unofficial].
    *   Left Face (min.x): $(min.x, max.y, min.z) \to (min.x, min.y, min.z) \to (min.x, min.y, max.z)$ and $(min.x, min.y, max.z) \to (min.x, max.y, max.z) \to (min.x, max.y, min.z)$ [S3, unofficial].
    *   Right Face (max.x): $(max.x, max.y, max.z) \to (max.x, min.y, max.z) \to (max.x, max.y, min.z)$ and $(max.x, max.y, min.z) \to (max.x, min.y, max.z) \to (max.x, min.y, min.z)$ [S3, unofficial].
    *   Bottom Face (min.y): $(min.x, min.y, max.z) \to (min.x, min.y, min.z) \to (max.x, min.y, max.z)$ and $(max.x, min.y, max.z) \to (min.x, min.y, min.z) \to (max.x, min.y, min.z)$ [S3, unofficial].
    *   Top Face (max.y): $(min.x, max.y, min.z) \to (min.x, max.y, max.z) \to (max.x, max.y, min.z)$ and $(max.x, max.y, min.z) \to (min.x, max.y, max.z) \to (max.x, max.y, max.z)$ [S3, unofficial].
3.  **Buffer Setup:** Generate Vertex Array Object (VAO) and Vertex Buffer Object (VBO) [S2, unofficial]. Bind VBO and upload vertex data using `glBufferData` with `GL_STATIC_DRAW` [S2, unofficial]. Set vertex attribute pointer with stride $3 \times \text{sizeof(float)}$ and offset $0$ [S2, unofficial]. Enable vertex attribute array [S2, unofficial].
4.  **Rendering:** Draw the lines using `GL_TRIANGLES` with `GL_LINE` rasterization mode [S3, unofficial]. If `tcoordFlag` is true, include texture coordinates in the vertex data or shader input [S1, unofficial].
5.  **Completion:** Return `true` if rendering should abort, `false` otherwise [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_aabb_geometry(minB, maxB, tcoordFlag):
    # Step 1: Geometry Generation
    vertices = []
    # Front Face (max.z)
    vertices.extend([minB.x, maxB.y, maxB.z, minB.x, minB.y, maxB.z, maxB.x, maxB.y, maxB.z])
    vertices.extend([maxB.x, maxB.y, maxB.z, minB.x, minB.y, maxB.z, maxB.x, minB.y, maxB.z])
    # Back Face (min.z)
    vertices.extend([maxB.x, maxB.y, minB.z, maxB.x, minB.y, minB.z, minB.x, maxB.y, minB.z])
    vertices.extend([minB.x, maxB.y, minB.z, maxB.x, minB.y, minB.z, minB.x, minB.y, minB.z])
    # Left Face (min.x)
    vertices.extend([minB.x, maxB.y, minB.z, minB.x, minB.y, minB.z, minB.x, minB.y, maxB.z])
    vertices.extend([minB.x, minB.y, maxB.z, minB.x, maxB.y, maxB.z, minB.x, maxB.y, minB.z])
    # Right Face (max.x)
    vertices.extend([maxB.x, maxB.y, maxB.z, maxB.x, minB.y, maxB.z, maxB.x, maxB.y, minB.z])
    vertices.extend([maxB.x, maxB.y, minB.z, maxB.x, minB.y, maxB.z, maxB.x, minB.y, minB.z])
    # Bottom Face (min.y)
    vertices.extend([minB.x, minB.y, maxB.z, minB.x, minB.y, minB.z, maxB.x, minB.y, maxB.z])
    vertices.extend([maxB.x, minB.y, maxB.z, minB.x, minB.y, minB.z, maxB.x, minB.y, minB.z])
    # Top Face (max.y)
    vertices.extend([minB.x, maxB.y, minB.z, minB.x, maxB.y, maxB.z, maxB.x, maxB.y, minB.z])
    vertices.extend([maxB.x, maxB.y, minB.z, minB.x, maxB.y, maxB.z, maxB.x, maxB.y, maxB.z])

    # Step 2: Buffer Setup
    # Allocate GPU memory for vertices and configure vertex attributes
    vbo = allocate_buffer(vertices, usage="STATIC_DRAW")
    vao = allocate_vao()
    bind_vao(vao)
    bind_buffer(vbo)
    set_vertex_attribute(index=0, size=3, type="FLOAT", stride=12, offset=0)
    enable_vertex_attribute(index=0)

    # Step 3: Rendering
    # Draw 12 triangles (36 vertices) using line rasterization for wireframe
    draw_array(mode="TRIANGLES", first=0, count=36)
    if tcoordFlag:
        # Generate and bind texture coordinates matching vertex order
        tex_coords = generate_texture_coordinates(minB, maxB)
        bind_texture_coordinates(tex_coords)

    # Cleanup resources
    unbind_vao()
    free_buffer(vbo)
    free_vao(vao)
    return False

# Helper definitions representing standard graphics API operations
def allocate_buffer(data, usage):
    # Allocates GPU memory and copies data
    return {"data": data, "usage": usage}
def allocate_vao():
    # Creates a Vertex Array Object
    return {"id": 1}
def bind_vao(vao):
    # Binds the VAO
    pass
def bind_buffer(vbo):
    # Binds the VBO to GL_ARRAY_BUFFER
    pass
def set_vertex_attribute(index, size, type, stride, offset):
    # Configures vertex attribute pointer
    pass
def enable_vertex_attribute(index):
    # Enables the vertex attribute array
    pass
def draw_array(mode, first, count):
    # Issues draw call for count vertices
    pass
def unbind_vao():
    # Unbinds VAO
    pass
def free_buffer(vbo):
    # Frees GPU memory
    pass
def free_vao(vao):
    # Frees VAO
    pass
def generate_texture_coordinates(minB, maxB):
    # Generates texture coordinates for the vertices
    # Not given in the sources.
    return [0.0] * 36
def bind_texture_coordinates(tex_coords):
    # Binds texture coordinate buffer
    pass
```

**Parameters:**
*   `minB`: Minimum corner coordinates. Default example: $(-1.0, -1.0, -0.42578125)$ [S2, unofficial].
*   `maxB`: Maximum corner coordinates. Default example: $(1.0, 1.0, 0.42578125)$ [S2, unofficial].
*   `tcoordFlag`: Boolean/Int flag for texture coordinate rendering [S1, unofficial].
*   `currentBlock`: Current block index [S1, unofficial].
*   `numberOfBlocks`: Total blocks [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision may cause gaps in wireframe rendering if vertices are not perfectly aligned [G]. Ensure consistent vertex generation to avoid z-fighting or gaps [G].
*   **Boundaries:** If `minB` and `maxB` are identical, the box has zero volume and will not render [G]. Check for degenerate boxes [G].
*   **Texture Coordinates:** If `tcoordFlag` is true, texture coordinates must be correctly mapped to the vertices [S4, unofficial]. The order of vertices in the texture coordinate array must match the position array [S4, unofficial].

## Subtopics

### AABB Geometry Update
Updates the vertex positions of the volume box based on a new Axis-Aligned Bounding Box (AABB) [S4, unofficial]. It extracts the min and max corners from the new box, assigns vertex positions in the order: $(x_0,y_0,z_1)$, $(x_1,y_0,z_1)$, $(x_1,y_1,z_1)$, $(x_0,y_1,z_1)$, $(x_0,y_0,z_0)$, $(x_1,y_0,z_0)$, $(x_1,y_1,z_0)$, $(x_0,y_1,z_0)$, copies the vertices to the coordinate buffer, and marks the bounds as dirty to trigger a redraw [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ for geometry generation and upload, as the number of vertices is fixed (36) [G].
*   **Memory Complexity:** $O(1)$, requiring a fixed amount of memory for the vertex buffer (36 floats) [G].
*   **Performance:** Very fast, suitable for real-time debugging and visualization [G]. Performance may degrade if the bounding box is updated frequently, as it requires buffer uploads [G].
*   **Strengths:** Simple to implement, low overhead, provides clear spatial context for volume data [G].
*   **Limitations:** Only visualizes the extent, not the internal structure [G]. Does not provide information about the data distribution within the box [G].
*   **When to use:** Debugging, visualization of volume extent, UI elements indicating data bounds [G].
*   **When not to use:** When detailed internal structure visualization is required (use [Debug Voxel Visualization](7095-debug-voxel-visualization.md) instead) [G].

## Background
This method is commonly used in volume rendering systems to visualize the spatial domain of the volume data [G]. It is often implemented using OpenGL or similar graphics APIs [G]. The specific implementation details (such as vertex order and buffer management) may vary depending on the rendering framework (e.g., VTK, custom engines) [G]. The method is part of the broader family of debug and visualization techniques in volume rendering [G].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S3] Lensimax/VoxelEngine: Voxel Engine is game ..., https://github.com/Lensimax/VoxelEngine, fetched 2026-10-27 (unofficial)
[S4] RaycastVolume.cpp, https://visualizationlibrary.org/documentation/_raycast_volume_8cpp_source.html, fetched 2026-10-27 (unofficial)
