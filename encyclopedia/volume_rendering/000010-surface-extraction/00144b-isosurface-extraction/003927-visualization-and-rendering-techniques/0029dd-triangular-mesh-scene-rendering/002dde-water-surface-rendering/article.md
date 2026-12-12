# Water Surface Rendering
Also called: Triangle fan water rendering
## Overview
A rendering technique for water surfaces using a triangle fan geometry with vertex positions in 3D space $(x, 0, y)$, rendered with various shader uniforms for visual effects [S1, unofficial]. It sets itself apart from sibling methods like [Stream Surface Rendering](7716-stream-surface-rendering.md) and [Mesh Rendering (Solid vs Wireframe)](12917-mesh-rendering-solid-vs-wireframe.md) by specifically targeting the visual representation of planar water bodies using a single primitive type (triangle fan) rather than general mesh topology or flow-based surfaces [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** 2D vertex coordinates $(x, y)$ representing the water plane; camera view-projection matrix; scene position; shader uniforms [S1, unofficial].
*   **Output:** Rasterized water surface on the screen [S1, unofficial].

**Data Structures:**
*   **Vertices:** A list of 2D points $(x, y)$ [S1, unofficial].
*   **VBO (Vertex Buffer Object):** Stores 3D vertices $(x, 0, y)$ [S1, unofficial].
*   **VAO (Vertex Array Object):** Links the VBO to vertex attribute $0$ [S1, unofficial].

**Steps:**
1.  **Constructor Initialization:**
    *   Convert the input 2D vertices $(x, y)$ to 3D by setting the $y$-coordinate to $0$, resulting in $(x, 0, y)$ [S1, unofficial].
    *   Create a VBO containing these 3D vertices [S1, unofficial].
    *   Link the vertex position attribute to attribute index $0$ [S1, unofficial].
2.  **Draw Execution:**
    *   Compute the Model-View-Projection (MVP) matrix:
        $$ M_{MVP} = M_{VP} \times T_{pos} $$
        where $M_{VP}$ is the camera's view-projection matrix and $T_{pos}$ is the translation matrix for the water's position [S1, unofficial].
    *   Push the following uniforms to the shader:
        *   `uFar`: Far plane distance.
        *   `uFoam`: Default $0.5$ [S1, unofficial].
        *   `uInvFar`: Inverse of far plane distance.
        *   `uMotion`: Default $0.5$ [S1, unofficial].
        *   `uNear`: Near plane distance.
        *   `uRipple`: Default $0.5$ [S1, unofficial].
        *   `uRndFrame`: Random frame number.
        *   `uVisibility`: Default $3.6$ [S1, unofficial].
        *   `uWave`: Default $0.5$ [S1, unofficial].
        *   `uRingCount`: Default $0$ [S1, unofficial].
        *   `uMvpMatrix`: The computed MVP matrix.
        *   `uOldStableVpMatrix`: Previous stable view-projection matrix.
        *   `uStableVpMatrix`: Current stable view-projection matrix.
        *   `uFoamTexture`: Bound to texture unit $5$ [S1, unofficial].
        *   `uPixelSize`: Pixel size vector.
        *   `uCameraPos`: Camera position vector.
        *   `uRings`: Vector $vec4(0, 0, 0, 0)$ [S1, unofficial].
        *   `uWaterColor`: Default $vec4(0.025, 0.125, 0.15, 1.0)$ [S1, unofficial].
    *   Bind the VAO [S1, unofficial].
    *   Call `glDrawArrays` with primitive type `GL_TRIANGLE_FAN` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class WaterRender:
    def __init__(self, vertices_2d):
        # Convert 2D vertices to 3D by setting y=0
        self.vertices_3d = [(v.x, 0.0, v.y) for v in vertices_2d]
        
        # Create VBO with 3D vertices
        self.vbo = self.allocate_buffer(self.vertices_3d)
        
        # Link vertex position attribute at attrib 0
        self.vao = self.create_vertex_array()
        self.bind_vertex_array(self.vao)
        self.bind_buffer(self.vbo)
        self.enable_vertex_attribute(0, self.vbo)
        self.unbind_vertex_array()

    def draw(self, camera, position):
        # Compute MVP matrix
        mvp_matrix = self.matmul(camera.vp_matrix, self.translation_matrix(position))
        
        # Push uniforms to shader
        self.set_shader_uniform("uFar", camera.far_plane)
        self.set_shader_uniform("uFoam", 0.5)
        self.set_shader_uniform("uInvFar", 1.0 / camera.far_plane)
        self.set_shader_uniform("uMotion", 0.5)
        self.set_shader_uniform("uNear", camera.near_plane)
        self.set_shader_uniform("uRipple", 0.5)
        self.set_shader_uniform("uRndFrame", self.get_frame_count())
        self.set_shader_uniform("uVisibility", 3.6)
        self.set_shader_uniform("uWave", 0.5)
        self.set_shader_uniform("uRingCount", 0)
        self.set_shader_uniform("uMvpMatrix", mvp_matrix)
        self.set_shader_uniform("uOldStableVpMatrix", camera.old_stable_vp_matrix)
        self.set_shader_uniform("uStableVpMatrix", camera.stable_vp_matrix)
        
        self.bind_shader_texture("uFoamTexture", self.foam_texture, unit=5)
        self.set_shader_uniform("uPixelSize", self.pixel_size)
        self.set_shader_uniform("uCameraPos", camera.position)
        self.set_shader_uniform("uRings", (0.0, 0.0, 0.0, 0.0))
        self.set_shader_uniform("uWaterColor", (0.025, 0.125, 0.15, 1.0))
        
        # Bind VAO and draw
        self.bind_vertex_array(self.vao)
        self.draw_arrays(GL_TRIANGLE_FAN, 0, len(self.vertices_3d))
        self.unbind_vertex_array()

    # Standard operations defined for self-containment
    def allocate_buffer(self, data): return data  # GPU buffer allocation
    def create_vertex_array(self): return {}  # VAO state initialization
    def bind_vertex_array(self, vao): pass  # Set active VAO
    def bind_buffer(self, vbo): pass  # Bind VBO to target
    def enable_vertex_attribute(self, index, vbo): pass  # Enable attribute at index
    def unbind_vertex_array(self): pass  # Reset active VAO
    def matmul(self, a, b): return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]  # 4x4 matrix multiplication
    def translation_matrix(self, pos): return [[1,0,0,pos.x], [0,1,0,pos.y], [0,0,1,pos.z], [0,0,0,1]]  # 4x4 translation matrix
    def set_shader_uniform(self, name, value): pass  # Upload uniform to shader program
    def get_frame_count(self): return 0  # Current frame counter
    def bind_shader_texture(self, name, tex, unit): pass  # Bind texture to unit and assign to uniform
    def draw_arrays(self, mode, first, count): pass  # Issue draw call
```

**Parameters:**
*   Default water color: $vec4(0.025, 0.125, 0.15, 1.0)$ [S1, unofficial].
*   Default visibility: $3.6$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The method relies on specific shader uniforms being present; missing uniforms may cause rendering failure [G].
*   The use of `GL_TRIANGLE_FAN` requires the vertex list to be ordered correctly around a central vertex to form a valid polygon [G].
*   Precision issues may arise if the camera position or water position is extremely large, affecting the MVP matrix calculation [G].

## Subtopics

### [Planar Water Reflection and Refraction](10908-planar-water-reflection-and-refraction.md)
A technique to render transparent water without Order Independent Transparency (OIT) by rendering the scene twice into separate Framebuffer Objects (FBOs)—one for reflection and one for refraction—and blending them on the water surface using Fresnel equations. It avoids the heavy performance cost of OIT by using two render targets and a single draw call for water, trading off potential artifacts in the refraction buffer if the back buffer is not updated. It handles both planar ocean water and placed water blocks.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Simple geometry (single triangle fan) allows for efficient rendering of planar water surfaces [S1, unofficial].
*   **Limitations:** Limited to planar water; may not handle complex water geometries or non-planar surfaces effectively [S1, unofficial].
*   **When to use:** When rendering simple, planar water surfaces in a voxel-based or similar environment [S1, unofficial].
*   **When not to use:** When rendering complex, non-planar water bodies or when high-fidelity fluid simulation is required [S1, unofficial].

## Background
Origin: This technique is described in the unofficial source [S1, unofficial].

## Sources
[S1] TTFH/Voxel-Render, https://github.com/TTFH/Voxel-Render, fetched 2026-10-27 (unofficial)
