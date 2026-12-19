# Vertex Array Object Voxel Rendering

Also called: Interleaved VBO Voxel Rendering, VAO technique, Vertex Array Objects (VAOs), Vertex Array Objects (VAOs) with per-vertex color

## Overview
Vertex Array Object (VAO) Voxel Rendering is a method that converts voxel data into explicit geometric primitives (quads) stored in GPU memory, leveraging OpenGL's VAO and VBO mechanisms for efficient rasterization [S1, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of occupied voxels, each defined by its 3D index $(i, j, k)$, world position $P_{world}$, and color $C$ [S1, unofficial][S3, unofficial].
- Output: A rendered image of voxel quads [S1, unofficial][S3, unofficial].

**Data Structures:**
The method uses an interleaved vertex structure stored in a Vertex Buffer Object (VBO) [S1, unofficial]. The layout is defined as [S1, unofficial][S3, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Vertex {
    vec3 position;      // 3 floats (x, y, z)
    uint32_t packedColor; // 4 bytes (e.g., RGBA)
};
```
Each occupied voxel generates one or more quads (typically 6 for a full cube, or fewer if culling is applied) [S1, unofficial][S3, unofficial]. Each quad consists of 4 vertices. Since indexing is not used, each vertex is stored explicitly [S1, unofficial][S3, unofficial].

**Numbered Steps:**
1. **Buffer Generation:** Generate a vertex VBO and upload the interleaved vertex data using the `GL_STATIC_DRAW` usage hint [S2, unofficial][S3, unofficial].
2. **VAO Setup:** Generate a VAO and bind it. Bind the vertex VBO to `GL_ARRAY_BUFFER` [S2, unofficial].
3. **Attribute Configuration:** Enable the vertex attribute array for position. Configure the attribute pointer to read 3 floats from the start of the buffer with a stride of 0 [S2, unofficial]. Enable and configure the color attribute pointer similarly [S2, unofficial][S3, unofficial]. Unbind the VAO [S2, unofficial].
4. **Rendering:** For each frame, bind the VAO. Issue a draw call using `glDrawArrays(GL_QUADS, ...)` for each voxel object or batch of voxels [S1, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard OpenGL constants and operations defined for self-containment
GL_ARRAY_BUFFER_TARGET = 0x8892
GL_ELEMENT_ARRAY_BUFFER_TARGET = 0x8893
GL_STATIC_DRAW_HINT = 0x88E4
GL_QUADS_MODE = 0x0007
GL_FLOAT_TYPE = 0x1406
GL_UNSIGNED_INT_TYPE = 0x1405
GL_FALSE_BOOL = 0
GL_TRUE_BOOL = 1

def glGenBuffers(n, out): out[0] = next_buffer_id()
def glBindBuffer(target, buffer): active_buffer[target] = buffer
def glBufferData(target, size, data, usage): gpu_memory[target] = allocate(size); copy(data, gpu_memory[target])
def glGenVertexArrays(n, out): out[0] = next_vao_id()
def glBindVertexArray(vao): active_vao = vao
def glEnableVertexAttribArray(index): active_vao.attributes[index].enabled = True
def glVertexAttribPointer(index, size, type, normalized, stride, pointer): active_vao.attributes[index] = (size, type, normalized, stride, pointer)
def glDrawArrays(mode, first, count): rasterize(mode, active_vao, first, count)
def glDisableVertexAttribArray(index): active_vao.attributes[index].enabled = False

# Step 1: Create and upload vertex buffer
vertex_vbo = [0]
glGenBuffers(1, vertex_vbo)
glBindBuffer(GL_ARRAY_BUFFER_TARGET, vertex_vbo[0])
# Vertex size = 16 bytes (3 floats + 1 uint32)
glBufferData(GL_ARRAY_BUFFER_TARGET, num_vertices * 16, interleaved_vertex_data, GL_STATIC_DRAW_HINT)

# Step 2: Create and configure VAO
vao = [0]
glGenVertexArrays(1, vao)
glBindVertexArray(vao[0])
glBindBuffer(GL_ARRAY_BUFFER_TARGET, vertex_vbo[0])

# Enable and configure Position attribute (location 0)
glEnableVertexAttribArray(0)
# S2 explicitly uses stride 0 [S2, unofficial]
glVertexAttribPointer(0, 3, GL_FLOAT_TYPE, GL_FALSE_BOOL, 0, 0)

# Unbind VAO
glBindVertexArray(0)

# Step 3: Render loop
for voxel_batch in voxel_batches:
    glBindVertexArray(vao[0])
    # Draw quads without indexing
    glDrawArrays(GL_QUADS_MODE, voxel_batch.start_index, voxel_batch.vertex_count)
    glBindVertexArray(0)
```

**Parameters:**
- `GL_STATIC_DRAW`: Usage hint for buffer allocation, indicating data is set once and used many times [S2, unofficial].
- `GL_QUADS`: Primitive type for draw arrays [S1, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Usage:** This method stores explicit vertices for all faces, leading to higher video memory usage compared to geometry shader approaches [S1, unofficial][S3, unofficial].
- **No Indexing:** The method typically avoids indexing to simplify the pipeline, resulting in duplicate vertex data for shared edges [S1, unofficial][S3, unofficial].
- **Main Memory:** Main memory overhead is negligible compared to older techniques like Display Lists [S1, unofficial][S3, unofficial].

## Subtopics

### Multi-Draw Indirect VAO Setup
A variant that uses a separate VAO configured for multi-draw indirect operations [S4, unofficial]. It enables vertex attribute at index 4, configures it as a 3-component float vector with normalized false and offset 0, and sets the divisor to 1, indicating it is an instance attribute [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Setup time is straightforward but not benchmarked against geometry shader methods [S1, unofficial][S3, unofficial]. Render time is efficient as it relies on standard rasterization [S1, unofficial][S3, unofficial].
- **Memory Complexity:** Video memory usage is high due to explicit vertex storage, while main memory usage is negligible [S1, unofficial][S3, unofficial].
- **Performance:** In benchmarks, VAO techniques show significantly higher video memory usage than geometry shaders (order of magnitude difference) but lower main memory usage than display lists [S1, unofficial][S3, unofficial]. Render time is competitive but not the fastest among all methods [S1, unofficial][S3, unofficial].
- **Strengths:** Simple implementation, no complex shader logic for geometry generation, low main memory overhead [S1, unofficial][S3, unofficial].
- **Limitations:** High video memory consumption compared to geometry shader approaches [S1, unofficial][S3, unofficial].
- **When to Use:** When video memory is abundant and simplicity of implementation is prioritized [G]. When main memory bandwidth is a bottleneck [G].
- **When Not to Use:** When video memory is constrained or when the number of voxels is very large, making explicit vertex storage prohibitive [G].

## Background
This technique is part of the evolution of voxel rendering in OpenGL, moving from fixed-function pipeline methods (Display Lists) to more flexible buffer-based approaches [S1, unofficial][S3, unofficial]. It was discussed in the context of comparing various voxel rendering techniques, highlighting its simplicity and directness [S1, unofficial][S3, unofficial]. The method relies on standard OpenGL 3.0+ features (VAOs, VBOs) [S2, unofficial][S3, unofficial].

## Sources
[S1] Quads All the Way Down: Simple Voxel Rendering - Medium, https://medium.com/@calebleak/quads-all-the-way-down-simple-voxel-rendering-fea1e4488e26, fetched 2026-10-27 (unofficial)
[S2] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S3] here, https://www.calebleak.com/posts/quads-all-the-way-down-voxel-rendering/, fetched 2026-10-27 (unofficial)
[S4] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
