# OpenGL Display List Voxel Rendering

Also called: Display Lists, Fixed-pipeline Display Lists

## Overview
OpenGL Display List Voxel Rendering is a technique that pre-compiles voxel geometry into OpenGL 1.0 fixed-pipeline display lists to optimize rendering performance for static or semi-static voxel objects [S2, S3, unofficial]. It eliminates CPU overhead and state-change penalties when rendering auxiliary static geometry by allowing the graphics driver to optimize the stored vertex and color streams for the hardware [S1, unofficial]. Unlike modern dynamic approaches like Geometry Shaders or Vertex Array Objects (VAOs), this method trades high memory consumption and immutability for the fastest possible render times, as the driver caches the compiled representation [S2, S3, unofficial].

## How it works
The method stores a sequence of rendering commands in a compiled list, relying on the OpenGL 1.0 fixed-pipeline state machine [S2, S3, unofficial]. The core principle is that the geometry (vertices and colors) is static relative to the viewpoint, allowing the driver to cache the compiled representation [S1, unofficial].

### Inputs and Outputs
*   **Input**: A set of visible voxel faces. Each face is defined by four 3D vertices and a single color value [S3, unofficial]. Interior voxels and occluded faces must be culled prior to list creation to optimize geometry [S2, S3, unofficial].
*   **Output**: An OpenGL display list ID that, when executed, renders the voxel object [S2, S3, unofficial].

### Data Structures
The input face structure contains a 3D color vector and an array of four 3D vertex positions [S3, unofficial]. The display list itself is managed internally by the OpenGL driver [G].

### Steps
1.  **Culling**: Remove interior voxels and faces that are not visible from the outside of the voxel object [S2, S3, unofficial].
2.  **List Creation**: Initiate a new display list compilation with a unique ID using `glNewList` [S2, S3, unofficial].
3.  **Primitive Start**: Set the primitive mode to quads using `glBegin` [S2, S3, unofficial].
4.  **Iteration**: For each face in the culled set: set the current color using `glColor3fv` once per face, then emit the four vertices of the quad using `glVertex3fv` [S3, unofficial].
5.  **Primitive End**: Close the quad stream using `glEnd` [S2, S3, unofficial].
6.  **List Finalization**: Close the display list compilation using `glEndList` [S2, S3, unofficial].
7.  **Rendering**: Execute the compiled list during the render loop using `glCallList` [S2, S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fixed-pipeline state machine simulation
class GLState:
    def __init__(self):
        self.compiled_lists = {}
        self.current_list_id = None
        self.primitive_mode = None
        self.current_color = None
        self.vertex_buffer = []

    def glNewList(self, list_id, mode):
        self.current_list_id = list_id
        self.compiled_lists[list_id] = []

    def glBegin(self, mode):
        self.primitive_mode = mode

    def glColor3fv(self, color):
        self.current_color = color

    def glVertex3fv(self, vertex):
        self.vertex_buffer.append({"pos": vertex, "color": self.current_color})
        if len(self.vertex_buffer) == 4:
            self.compiled_lists[self.current_list_id].append({
                "mode": self.primitive_mode,
                "vertices": self.vertex_buffer
            })
            self.vertex_buffer = []

    def glEnd(self):
        self.primitive_mode = None

    def glEndList(self):
        self.current_list_id = None

    def glCallList(self, list_id):
        for primitive in self.compiled_lists[list_id]:
            # Rasterize primitive: transform to clip space, apply depth test, write to framebuffer
            pass

def create_voxel_display_list(faces, list_id, gl_state):
    gl_state.glNewList(list_id, "GL_COMPILE")
    gl_state.glBegin("GL_QUADS")
    for face in faces:
        gl_state.glColor3fv(face.color)
        for point in face.points:
            gl_state.glVertex3fv(point)
    gl_state.glEnd()
    gl_state.glEndList()

def render_voxel_object(list_id, gl_state):
    gl_state.glCallList(list_id)
```

### Parameters and Typical Values
*   **Primitive Type**: `GL_QUADS` is used [S2, S3, unofficial].
*   **Color Specification**: `glColor3fv` is used to set the color once per face, which reduces state changes compared to per-vertex specification [S2, S3, unofficial].

### Edge Cases and Pitfalls
*   **Immutability**: Display lists cannot be modified after creation. Any change to the voxel geometry requires deleting the old list and creating a new one [S2, S3, unofficial].
*   **Memory Usage**: Display lists consume significantly more main memory and VRAM than modern alternatives like Geometry Shaders (order of magnitude greater) [S2, S3, unofficial].
*   **Setup Time**: The creation of display lists is slow, though it does not affect per-frame render time in tests [S3, unofficial].
*   **Dynamic Data Limitation**: Volume data where vertices are recomputed per viewpoint (e.g., projected tetrahedra in unstructured volume rendering) cannot be placed in display lists because the geometry changes with every frame [S1, unofficial]. Similarly, vertex arrays are unsuitable for such dynamic data [S1, unofficial].
*   **Deprecated API**: This technique relies on OpenGL 1.0 fixed-pipeline features that have been deprecated in modern OpenGL versions [S2, S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Render time is minimal as the driver handles optimization, while setup time (list creation) is high [S2, S3, unofficial].
*   **Memory Complexity**: High. The technique uses an order of magnitude more memory than geometry shader-based approaches [S2, S3, unofficial].
*   **Performance**: In tests involving 32x32x32 voxel spheres, display lists demonstrated the fastest average frame time compared to VAOs and Geometry Shaders [S2, S3, unofficial].
*   **Strengths**: Fastest render time; driver-optimized; simple implementation for static geometry [S2, S3, unofficial].
*   **Limitations**: High memory footprint; slow setup; immutable; deprecated API; unsuitable for dynamic geometry [S1, S2, S3, unofficial].
*   **When to use**: Legacy systems or applications requiring maximum render performance for static voxel objects where memory is not a constraint [S2, S3, unofficial].
*   **When not to use**: Dynamic voxel data, memory-constrained environments, or modern OpenGL Core Profile applications [S1, S2, S3, unofficial].

## Background
The technique originates from early OpenGL implementations (OpenGL 1.0/1.1) where display lists were the primary mechanism for optimizing static geometry rendering [S1, S2, unofficial]. It was notably used in volume visualization research, such as in the work by Meissner et al., to render auxiliary data like points, surfaces, and background meshes efficiently by eliminating CPU bottlenecks [S1, unofficial]. The specific application to voxel rendering as a comparison point for modern techniques was highlighted in later analyses by Caleb Leak, who benchmarked it against VAOs and Geometry Shaders [S2, S3, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Quads All the Way Down: Simple Voxel Rendering - Medium, https://medium.com/@calebleak/quads-all-the-way-down-simple-voxel-rendering-fea1e4488e26, fetched 2026-10-27 (unofficial)
[S3] Quads All the Way Down: Simple Voxel Rendering, https://www.calebleak.com/posts/quads-all-the-way-down-voxel-rendering/, fetched 2026-10-27 (unofficial)
