# Fragment List-Based Rendering Pipeline

Also called: 4-Stage Rendering Pipeline, Smoker Rendering Pipeline

## Overview
The Fragment List-Based Rendering Pipeline is a multi-pass architecture for real-time smoke volume rendering that processes geometry through four distinct stages to store and evaluate per-pixel fragment data [S1, unofficial]. It is chosen specifically to maintain high accuracy and circumvent the self-intersection and global intersection problems inherent in raytracing approaches [S1, unofficial]. The pipeline explicitly manages fragment accumulation in shared memory structures during the Insertion stage, requiring strict compatibility between the insertion logic and the final Evaluation pass [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** Smoke volume geometry (vertices with attributes like density and flow tangents) and OpenGL buffer objects for storage [S1, unofficial].
*   **Outputs:** Final rendered image on the screen buffer [S1, unofficial].

### Data Structures
The pipeline relies on OpenGL buffer objects to store intermediate per-pixel state [S1, unofficial]. The specific layout of these buffers depends on the visualization method (e.g., simple counters versus complex fragment lists) but must support concurrent read and write access during the Insertion stage [S1, unofficial].

### Steps
1.  **Clear:** Reset all OpenGL buffer objects used for the current frame to prepare for the next frame [S1, unofficial]. This is executed by rendering a single screen-filling quad using the **Clear** shader program [S1, unofficial].
2.  **Construction:** The **Render** shader program begins [S1, unofficial]. The vertex shader performs perspective transformation and assigns additional vertex data (e.g., density, flow tangents) [S1, unofficial]. The geometry shader assembles primitives, processes triangle-related data (orientation, topology, volume information), and forwards results to the Insertion stage [S1, unofficial].
3.  **Insertion:** Primitives are rasterized and forwarded to the fragment shader [S1, unofficial]. Incoming fragments are processed according to the specific visualization method, ranging from a simple pixel counter to insertion into a complicated storage data structure (fragment list) [S1, unofficial]. This stage must be compatible with the Evaluation step [S1, unofficial]. It is the primary bottleneck due to concurrent access to shared indexing mechanisms [S1, unofficial].
4.  **Evaluation:** The **Display** shader program is executed [S1, unofficial]. A single screen-filling quad is rendered to initiate fragment evaluation [S1, unofficial]. The shader interprets and visualizes the per-pixel information prepared by the Insertion stage [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Stage 1: Clear
# Executed by rendering a single screen-filling quad with the Clear shader
def clear_buffers(framebuffer, storage_buffers):
    for y in range(framebuffer.height):
        for x in range(framebuffer.width):
            framebuffer[y][x] = 0.0
    for buf in storage_buffers:
        buf.reset()

# Stage 2 & 3: Construction and Insertion
# Executed by rendering smoke volume geometry with the Render shader
def render_smoke_volume(geometry, framebuffer, storage_buffers):
    # Vertex Shader: perspective transformation and attribute assignment
    transformed_vertices = []
    for vertex in geometry.vertices:
        pos = apply_projection(vertex.position)
        transformed_vertices.append({
            'position': pos,
            'density': vertex.attributes.density,
            'flow_tangent': vertex.attributes.flow_tangent
        })

    # Geometry Shader: primitive assembly and triangle data processing
    primitives = []
    for i in range(0, len(transformed_vertices), 3):
        tri = transformed_vertices[i:i+3]
        orientation = compute_normal(tri)
        topology = analyze_topology(tri)
        volume_info = get_volume_data(tri)
        primitives.append({'vertices': tri, 'orientation': orientation, 'topology': topology, 'volume_info': volume_info})

    # Rasterization and Fragment Shader execution (Insertion stage)
    for prim in primitives:
        fragments = rasterize(prim.vertices)
        for frag in fragments:
            # Process fragment based on visualization method
            # Source does not specify exact insertion logic; depends on visualization method [S1, unofficial]
            # Standard fragment processing [G]
            idx = frag.screen_x + frag.screen_y * framebuffer.width
            storage_buffers[0].append(frag)

# Stage 4: Evaluation
# Executed by rendering a single screen-filling quad with the Display shader
def evaluate_fragments(framebuffer, storage_buffers, screen_width, screen_height):
    for y in range(screen_height):
        for x in range(screen_width):
            pixel_data = storage_buffers[0].get_pixel_data(x, y)
            # Interpret and visualize per-pixel information from Insertion stage [S1, unofficial]
            pixel_color = visualize_data(pixel_data)
            framebuffer[y][x] = pixel_color

# Standard helper operations
def apply_projection(pos): return pos  # Standard perspective projection [G]
def compute_normal(tri): return cross(tri[1].position - tri[0].position, tri[2].position - tri[0].position)  # [G]
def analyze_topology(tri): return len(tri)  # [G]
def get_volume_data(tri): return tri[0].density  # [G]
def rasterize(vertices):
    # Standard GPU rasterization [G]
    return []
def visualize_data(data): return [0.0, 0.0, 0.0, 1.0]  # Standard color mapping [G]
```

### Formulas
Not given in the sources. [S1, unofficial]

### Parameters
*   **Pipeline Stages:** Clear, Construction, Insertion, Evaluation [S1, unofficial].
*   **Shader Programs:** Clear, Render (Construction + Insertion), Display (Evaluation) [S1, unofficial].
*   **Typical Values:** Not given in the sources. [S1, unofficial]

### Edge Cases and Pitfalls
*   **Concurrent Modification:** The Insertion step is the greatest bottleneck. Concurrent modification of shared memory causes bottlenecks and inconsistent states if unmanaged, as shader threads cannot check whether a shared address is currently being modified [S1, unofficial].
*   **Compatibility:** The type of fragment processing in the Insertion stage must be strictly compatible with the Evaluation step [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Depends on the storage data structure used in the Insertion stage (e.g., simple counters vs. complex lists). Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Implemented in the Smoker application for real-time smoke volume rendering [S1, unofficial].
*   **Scaling:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Maintains high accuracy; circumvents raytracing and self/global intersection problems [S1, unofficial].
*   **Limitations:** The Insertion step is a significant bottleneck due to concurrent access to shared memory; requires careful management of shared indexing mechanisms [S1, unofficial].
*   **When to use:** Real-time smoke volume rendering where accuracy is prioritized over the speed of raytracing methods [S1, unofficial].
*   **When not to use:** Scenes where concurrent memory access in OpenGL cannot be managed effectively, as unmanaged access may leave shared memory in an inconsistent state [S1, unofficial].

## Background
The method was developed for the Smoker application, a real-time smoke volume rendering system [S1, unofficial]. The pipeline was designed to allow runtime switching between different rendering strategies without re-initializing the smoke volume, facilitating comparison of approaches under identical configurations [S1, unofficial]. It addresses limitations of raytracing in dynamic volume rendering by using a fragment list-based technique [S1, unofficial].

## Sources
[S1] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
