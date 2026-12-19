# Legolizer Subdivision

Also called: Subdivision Technique

## Overview
Legolizer Subdivision is a GPU-based iterative refinement strategy that subdivides a triangular mesh until all edge lengths are smaller than or equal to a user-defined cube size $r$ [S1]. It solves the problem of preparing boundary models for LEGOr (LEGO representation) voxelization by ensuring uniform sampling density required for watertight surface generation [S1]. It differs from fixed-resolution subdivision methods like Triangle Subdivision Voxelization by using adaptive refinement driven by edge length thresholds rather than a static subdivision factor, making it suitable for GPU-accelerated workflows where mesh topology must be resolved dynamically to meet geometric precision constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh $M$ consisting of vertices and triangles, and a scalar parameter $r$ representing the maximum allowed edge length (cube edge size) [S1].
*   **Output:** A refined triangle mesh where every edge length $|e| \le r$ [S1].

**Data Structures:**
*   **VBOs:** Two Vertex Buffer Objects, `vbo1` and `vbo2`, are used to store vertex data (position and color) on the GPU [S1].

**Algorithm Steps:**
1.  Initialize two VBOs: `vbo1` and `vbo2` [S1].
2.  Upload the input mesh $M$ to `vbo1` [S1].
3.  Configure the graphics pipeline: set `vbo1` as the shader input and `vbo2` as the output target [S1].
4.  Enable the subdivision shader program [S1].
5.  Enter an iterative loop:
    a.  Draw the current input VBO, triggering the geometry shader to process triangles [S1].
    b.  Swap the roles of `vbo1` and `vbo2` (the output becomes the new input) [S1].
    c.  Check if the vertex count of the mesh changed during the draw call. If the vertex count remains constant, the subdivision is complete [S1].
    d.  If the vertex count changed, repeat the loop [S1].
6.  Disable the subdivision shader [S1].
7.  Return the pointer to the VBO containing the final refined mesh (the last output buffer) [S1].

**Geometry Shader Logic:**
For each input triangle with vertices $v_1, v_2, v_3$ and edge set $E$, the geometry shader performs the following [S1]:

1.  Identify the set of edges $e \in E$ where the length $|e| > r$ [S1].
2.  If $e = \emptyset$ (no edges exceed $r$):
    *   Emit the original triangle $v_1, v_2, v_3$ [S1].
3.  If $|e| = 1$ (one long edge $e_1$):
    *   Let $v_4, v_5$ be the endpoints of $e_1$ [S1].
    *   Compute $v_6$ as the midpoint of $e_1$ [S1].
    *   Let $v_7$ be the vertex opposite to $e_1$ [S1].
    *   Emit triangles $(v_4, v_6, v_7)$ and $(v_5, v_7, v_6)$ [S1].
4.  If $|e| = 2$ (two long edges $e_1, e_2$):
    *   Let $v_4$ be the vertex shared by $e_1$ and $e_2$ [S1].
    *   Let $v_5$ be the vertex of $e_1$ distinct from $v_4$ [S1].
    *   Let $v_6$ be the vertex of $e_2$ distinct from $v_4$ [S1].
    *   Compute $v_7$ as a new vertex on one half of $e_1$ [S1].
    *   Compute $v_8$ as a new vertex on one half of $e_2$ [S1].
    *   Emit triangles $(v_4, v_7, v_8)$, $(v_7, v_6, v_8)$, and $(v_5, v_6, v_7)$ [S1].
5.  If $|e| = 3$ (three long edges $e_1, e_2, e_3$):
    *   Compute $v_4, v_5, v_6$ as new vertices on halves of $e_1, e_2, e_3$ respectively [S1].
    *   Let $v_7$ be the vertex shared by $e_1$ and $e_2$ [S1].
    *   Let $v_8$ be the vertex shared by $e_2$ and $e_3$ [S1].
    *   Let $v_9$ be the vertex shared by $e_3$ and $e_1$ [S1].
    *   Emit triangles $(v_4, v_5, v_6)$, $(v_7, v_4, v_5)$, $(v_9, v_5, v_6)$, and $(v_8, v_6, v_4)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def legolizer_subdivision(mesh: Mesh, r: float) -> Mesh:
    # 1. Create two VBOs on GPU
    vbo1 = create_vbo()
    vbo2 = create_vbo()
    
    # 2. Send input mesh to vbo1
    upload_to_gpu(vbo1, mesh.vertices, mesh.indices)
    
    # 3. Setup shader program
    shader = load_subdivision_shader(r)
    set_shader_input(shader, vbo1)
    set_shader_output(shader, vbo2)
    enable_shader(shader)
    
    current_input = vbo1
    current_output = vbo2
    prev_vertex_count = vbo1.vertex_count
    
    # 5. Iterative loop
    while True:
        # Draw current input, triggering geometry shader
        draw_vbo(current_input, shader)
        
        # Check if vertex count changed
        curr_vertex_count = current_output.vertex_count
        if curr_vertex_count == prev_vertex_count:
            break
        prev_vertex_count = curr_vertex_count
        
        # Swap input and output VBOs
        current_input, current_output = current_output, current_input
        
    # 9. Disable shader
    disable_shader(shader)
    
    # 10. Return result from the last output buffer
    return download_from_gpu(current_input)

def geometry_shader_subdivision(v1: Vec3, v2: Vec3, v3: Vec3, r: float):
    edges = [
        (v1, v2),
        (v2, v3),
        (v3, v1)
    ]
    
    # Identify edges longer than r
    long_edges = []
    for i, (start, end) in enumerate(edges):
        if length(end - start) > r:
            long_edges.append((i, start, end))
            
    count = len(long_edges)
    
    if count == 0:
        emit_triangle(v1, v2, v3)
        
    elif count == 1:
        idx, e_start, e_end = long_edges[0]
        if idx == 0:
            v_opposite = v3
        elif idx == 1:
            v_opposite = v1
        else:
            v_opposite = v2
            
        v6 = (e_start + e_end) / 2.0
        v4, v5 = e_start, e_end
        v7 = v_opposite
        
        emit_triangle(v4, v6, v7)
        emit_triangle(v5, v7, v6)
        
    elif count == 2:
        edge_indices = [e[0] for e in long_edges]
        
        if 0 in edge_indices and 1 in edge_indices:
            v4 = v2
            v5 = v1
            v6 = v3
            e1_start, e1_end = v1, v2
            e2_start, e2_end = v2, v3
        elif 1 in edge_indices and 2 in edge_indices:
            v4 = v3
            v5 = v2
            v6 = v1
            e1_start, e1_end = v2, v3
            e2_start, e2_end = v3, v1
        else:
            v4 = v1
            v5 = v2
            v6 = v3
            e1_start, e1_end = v1, v2
            e2_start, e2_end = v3, v1
            
        v7 = (e1_start + e1_end) / 2.0
        v8 = (e2_start + e2_end) / 2.0
        
        emit_triangle(v4, v7, v8)
        emit_triangle(v7, v6, v8)
        emit_triangle(v5, v6, v7)
        
    elif count == 3:
        v4 = (v1 + v2) / 2.0
        v5 = (v2 + v3) / 2.0
        v6 = (v3 + v1) / 2.0
        
        v7 = v2
        v8 = v3
        v9 = v1
        
        emit_triangle(v4, v5, v6)
        emit_triangle(v7, v4, v5)
        emit_triangle(v9, v5, v6)
        emit_triangle(v8, v6, v4)
```

**Parameters:**
*   $r$: The cube edge size (resolution), determining the maximum allowed triangle edge length [S1].

**Edge Cases and Pitfalls:**
*   **GPU Read-Write Limitation:** GPUs cannot read from and write to the same texture/buffer simultaneously in this context. This necessitates the use of two VBOs and swapping them between passes [S1].
*   **Watertightness:** The subdivision must ensure that at least one vertex of the input mesh lies inside each brick of the resulting LEGOr surface to guarantee a watertight model without holes [S1].
*   **Infinite Loops:** The loop condition relies on the vertex count changing. If the shader logic is flawed or $r$ is too small relative to floating-point precision, the loop may not terminate correctly or may produce degenerate geometry [G].

## Subtopics

### [Triangle Subdivision Voxelization](21090-triangle-subdivision-voxelization.md)
A rasterization technique that subdivides triangle edges based on grid resolution and accuracy, sampling points and interpolated normals across the triangle surface to populate a 3D voxel grid. It differs from GPU-based iterative subdivision strategies like Legolizer Subdivision by using a fixed, resolution-dependent subdivision factor rather than refining until edge lengths meet a specific threshold, making it suitable for direct CPU-side or simple shader-based voxel generation where uniform sampling density is prioritized over adaptive mesh refinement.

## Operating characteristics
*   **Time Complexity:** The number of passes depends on the initial edge lengths and the target resolution $r$. Each pass halves the longest edges (in the worst case of 3 long edges), leading to logarithmic convergence with respect to the initial edge length relative to $r$ [G].
*   **Memory Complexity:** Requires storage for two full copies of the vertex buffer on the GPU [S1].
*   **Strengths:** Fully GPU-accelerated; adaptive refinement ensures no unnecessary subdivision for small triangles; guarantees edge length constraints for uniform voxelization [S1].
*   **Limitations:** Requires multiple draw calls and buffer swaps; dependent on GPU geometry shader support; cannot easily be implemented on CPU without significant performance penalty due to lack of parallelism [S1].
*   **When to use:** When generating LEGOr representations or other voxel-based models from boundary meshes where strict edge length constraints are required for watertightness and uniform sampling [S1].
*   **When not to use:** When CPU-only processing is required or when fixed-resolution sampling is sufficient and adaptive refinement overhead is unjustified [G].

## Background
The Legolizer Subdivision technique was introduced as part of the Legolizer system, a real-time system for modeling and rendering LEGO representations of boundary models [S1]. The method was developed to address the specific geometric requirements of creating watertight LEGO structures from 3D meshes, requiring a subdivision process that respects a discrete cube size parameter [S1].

## Sources
[S1] Legolizer: A Real-Time System for Modeling and Rendering LEGO Representations of Boundary Models, https://doi.org/10.1109/sibgrapi.2009.18, fetched 2026-11-02
