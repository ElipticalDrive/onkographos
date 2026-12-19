# GPU Instancing with Texture Buffer Objects

Also called: TBO Instancing

## Overview
GPU Instancing with Texture Buffer Objects is a technique for rendering many instances of a single mesh, such as voxels, by storing instance-specific data (position, scale) in a Texture Buffer Object (TBO) and reading it in a vertex shader [S1, unofficial]. It reduces transmission overhead by sending base mesh data only once via a Vertex Buffer Object (VBO), while the TBO holds the variable instance parameters [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A base mesh definition (vertices, normals, colors) and a list of instance attributes (e.g., voxel positions) [S1, unofficial].
*   **Output:** Rasterized voxels on the screen [S1, unofficial].

**Data Structures:**
1.  **Base VBO:** Contains the geometry for a single voxel [S1, unofficial].
    *   **Layout:** Vertices (8 vertices, each 3 floats), Normals (8 normals, each 3 floats), and floats for color/texture [S1, unofficial].
    *   **Size Calculation:** $3 \times \text{sizeof(float)} \times 8$ (vertices) $+ 3 \times \text{sizeof(float)} \times 8$ (normals) $+ \text{floats for color/texture}$ [S1, unofficial].
2.  **Texture Buffer Object (TBO):** Stores instance data for all voxels [S1, unofficial].
    *   **Layout:** A contiguous array of instance attributes [S1, unofficial].
    *   **Content:** Typically 3 floats per voxel for position ($x, y, z$), plus scale and other parameters if necessary [S1, unofficial].
    *   **Size:** $3 \times \text{sizeof(float)} \times \text{number of voxels}$ [S1, unofficial].

**Steps:**
1.  **Create Base VBO:** Upload the base voxel geometry (vertices, normals, colors) to the GPU once [S1, unofficial].
2.  **Create TBO:** Store instance attributes (position, scale, etc.) for all voxels in a Texture Buffer Object [S1, unofficial].
3.  **Vertex Shader Execution:** In the vertex shader, read the instance data from the TBO to determine the transformation/position for each instance [S1, unofficial].
4.  **Rendering:** Render the instances, sending only the instance count or TBO references, not individual vertex data for each cube [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# 1. Setup Base VBO (Cube Geometry)
# 8 vertices, 8 normals, plus optional colors/textures
base_vbo_data = []
# Vertices (8 * 3 floats)
base_vbo_data.extend([-0.5, -0.5,  0.5,  0.5, -0.5,  0.5,  0.5,  0.5,  0.5, -0.5,  0.5,  0.5,
                      -0.5, -0.5, -0.5,  0.5, -0.5, -0.5,  0.5,  0.5, -0.5, -0.5,  0.5, -0.5])
# Normals (8 * 3 floats) - exact values not specified in sources [G]
base_vbo_data.extend([0.0, 0.0, 1.0] * 8)
# Colors/Textures (if any) - exact format not specified in sources [G]

# 2. Setup TBO with Instance Data
num_voxels = 1000
instance_data = []
for i in range(num_voxels):
    # Position x, y, z for each voxel
    instance_data.extend([0.0, 0.0, 0.0])

# 3. Vertex Shader Logic (Conceptual)
# In the vertex shader:
# position = instance_data[gl_InstanceID * 3 : gl_InstanceID * 3 + 3]
# gl_Position = projection_matrix @ view_matrix @ model_matrix @ vec4(position, 1.0)

# 4. Render
# Upload base_vbo_data to GPU memory once
# Upload instance_data to GPU texture buffer memory
# Issue draw call for base_mesh with instance_count = num_voxels
```

**Parameters:**
*   **Base VBO Size:** $3 \times \text{sizeof(float)} \times 8$ (vertices) $+ 3 \times \text{sizeof(float)} \times 8$ (normals) $+ \text{floats for color/texture}$ [S1, unofficial].
*   **Instance Data Size:** $3 \times \text{sizeof(float)} \times \text{number of voxels}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### CPU-GPU Parallelization with Double Buffering
A parallelization strategy using two threads (CPU and GPU) and two TBOs to overlap geometry generation with rendering, switching buffers between frames [S1, unofficial]. The CPU thread checks the octree PVS and updates a TBO for instancing for the next frame, while the GPU thread renders the 2 passes (Depth-only and Color) using the TBO created by the CPU thread in the previous step [S1, unofficial]. After rendering, the system switches TBOs [S1, unofficial]. If the camera has not moved, CPU calculations can be skipped entirely, reusing the previous TBO [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of instances, but the overhead per instance is minimal since the base geometry is sent once [S1, unofficial].
*   **Memory Complexity:** Memory usage is dominated by the TBO size, which scales linearly with the number of voxels ($3 \times \text{sizeof(float)} \times \text{number of voxels}$) [S1, unofficial].
*   **Performance:** Significantly faster than sending individual vertex data for each voxel [S1, unofficial]. Avoids expensive shader computations which are later overwritten by a new fragment which is closer to the viewer [S1, unofficial].
*   **Strengths:** Efficient for rendering large numbers of identical objects [S1, unofficial]. Allows for CPU-GPU parallelization [S1, unofficial].
*   **Limitations:** Requires careful management of TBO updates [S1, unofficial].
*   **When to Use:** Ideal for voxel engines or any scenario with many identical primitives where instance data (position, scale) is the primary variable [S1, unofficial].
*   **When Not to Use:** When the geometry of each instance varies significantly, or when the number of instances is small enough that the overhead of TBO management outweighs the benefits [S1, unofficial].

## Background
This technique was discussed in the context of optimizing OpenGL voxel engines, where performance bottlenecks were identified in rendering large numbers of voxels [S1, unofficial]. The approach leverages existing OpenGL features (TBOs and Instancing) to achieve efficient rendering [S1, unofficial].

## Sources
[S1] OpenGL voxel engine slow, https://stackoverflow.com/questions/4563693/opengl-voxel-engine-slow, fetched 2026-10-26 (unofficial)
