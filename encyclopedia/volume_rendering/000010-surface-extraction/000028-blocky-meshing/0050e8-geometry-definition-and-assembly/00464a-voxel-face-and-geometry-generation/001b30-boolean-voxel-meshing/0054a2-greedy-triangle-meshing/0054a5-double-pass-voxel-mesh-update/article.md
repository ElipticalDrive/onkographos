# Double-Pass Voxel Mesh Update

Also called: CEWBS VoxelMesh update, transparent mesh pass

## Overview
This method updates a BabylonJS mesh by extracting geometry from a greedy voxel mesher and distributing it into two separate meshes: an opaque main mesh and a transparent secondary mesh [S1, unofficial]. It solves the problem of rendering volumetric data with mixed opacity levels by separating faces based on their alpha values, ensuring correct depth sorting and blending for transparent surfaces while maintaining performance for opaque ones [S1, unofficial]. It differs from single-pass meshing by explicitly handling transparency segregation during the geometry assembly phase [S1, unofficial]. The method builds on [Greedy Triangle Meshing](15263-greedy-triangle-meshing.md).

## How it works
### Inputs and Outputs
**Inputs:**
*   `voxelData`: An object containing `dimensions` (`[x, y, z]`) and `voxels` (flat array of length $x \times y \times z$, where each element is `null` or `[id, meta]`) [S1, unofficial].
*   `evaluateFunction`: A function used by the greedy mesher to determine voxel occupancy or properties [S1, unofficial].
*   `coloringFunction`: A function `coloringFunction(faceIndex, meta)` that returns a color [S1, unofficial].
*   `passID`: An integer (0 or 1) indicating which mesh pass is being processed [S1, unofficial].
*   `rawMesh`: The output from the greedy mesher containing `faces`, where each face `q` is an array `[v0, v1, v2, faceIndex, meta]` with `v0, v1, v2` as vertex indices [S1, unofficial].

**Outputs:**
*   Updates `this.mesh` (opaque) if `passID == 0` [S1, unofficial].
*   Updates `this.transparentMesh` (transparent) if `passID == 1` [S1, unofficial].
*   Sets `noVoxels` and `isVisible` flags on the respective meshes [S1, unofficial].

### Data Structures
*   **Voxel Indexing**: The index of a voxel at position `pos = [x, y, z]` is calculated as:
    $$ index = x + y \cdot dimensions[0] + z \cdot dimensions[0] \cdot dimensions[1] $$
    [S1, unofficial]
*   **Colors Array**: A flat array of floats in `[r, g, b, a, r, g, b, a, ...]` order, where each component is normalized to $[0, 1]$ [S1, unofficial].

### Algorithm Steps
1.  **Generate Raw Geometry**: Call the greedy mesher to obtain `rawMesh` [S1, unofficial].
    ```python
    rawMesh = this.mesher(this.voxelData.voxels, this.voxelData.dimensions, this.evaluateFunction, passID)
    ```
2.  **Initialize Arrays**: Create an empty `indices` array and pre-allocate a `colors` array of length $4V$, where $V$ is the number of vertices in `rawMesh.positions` [S1, unofficial].
3.  **Process Faces**: Iterate over each face `q` in `rawMesh.faces` [S1, unofficial].
    a.  **Indices**: Push vertex indices in reverse winding order to `indices`: `indices.push(q[2], q[1], q[0])` [S1, unofficial].
    b.  **Color Retrieval**: Get the color for the face using `this.coloringFunction(q[3], q[4])` [S1, unofficial].
    c.  **Color Validation**: If the result is `null` or has fewer than 3 components, set color to `[300, 75, 300, 255]` [S1, unofficial]. If the result has exactly 3 components, append alpha `255` [S1, unofficial]. Normalize RGB components by dividing by 255 [S1, unofficial].
    d.  **Populate Colors**: For each of the three vertex indices `i2` in `q[0], q[1], q[2]`, calculate offset `i2 * 4` and set `colors[offset]` to `colors[offset+3]` to the RGBA components [S1, unofficial].
4.  **Construct Vertex Data**: Create a `VertexData` object with `positions`, `indices`, `normals`, and `colors` from the raw mesh and processed arrays [S1, unofficial].
5.  **Apply to Mesh**: If `passID == 0`, apply the vertex data to the main mesh [S1, unofficial]. If `vertexData.positions.length > 0`, set `noVoxels = false` and restore `isVisible` from `oldVisibility` [S1, unofficial]. If `hasTransparency` is true, recursively call `updateMesh(1)` [S1, unofficial]. If `passID == 1`, apply the vertex data to `this.transparentMesh` and mirror the visibility toggling logic [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VertexData:
    def __init__(self):
        self.positions = []
        self.indices = []
        self.normals = []
        self.colors = []

def update_mesh(voxel_data, mesher, evaluate_function, coloring_function, pass_id, has_transparency, old_visibility, mesh, transparent_mesh):
    # Step 1: Generate raw mesh
    raw_mesh = mesher(voxel_data.voxels, voxel_data.dimensions, evaluate_function, pass_id)
    
    indices = []
    # Step 2: Initialize colors array
    num_vertices = len(raw_mesh.positions)
    colors = [0.0] * (num_vertices * 4)
    
    # Step 3: Process faces
    for q in raw_mesh.faces:
        # 3a: Indices in reverse winding
        indices.extend([q[2], q[1], q[0]])
        
        # 3b: Get color
        color = coloring_function(q[3], q[4])
        
        # 3c: Validate color
        if color is None or len(color) < 3:
            color = [300, 75, 300, 255]
        elif len(color) == 3:
            color.append(255)
        
        # Normalize RGB
        r = color[0] / 255.0
        g = color[1] / 255.0
        b = color[2] / 255.0
        a = color[3] / 255.0
        
        # 3d: Populate colors for the three vertices of the face
        for i2 in [q[0], q[1], q[2]]:
            offset = i2 * 4
            colors[offset] = r
            colors[offset + 1] = g
            colors[offset + 2] = b
            colors[offset + 3] = a
            
    # Step 4: Construct VertexData
    vertex_data = VertexData()
    vertex_data.positions = raw_mesh.positions
    vertex_data.indices = indices
    vertex_data.normals = raw_mesh.normals
    vertex_data.colors = colors
    
    # Step 5: Apply to specific mesh
    if pass_id == 0:
        mesh.set_vertex_data(vertex_data)
        if len(vertex_data.positions) > 0:
            mesh.noVoxels = False
            mesh.isVisible = old_visibility
        if has_transparency:
            update_mesh(voxel_data, mesher, evaluate_function, coloring_function, 1, has_transparency, old_visibility, mesh, transparent_mesh)
    elif pass_id == 1:
        transparent_mesh.set_vertex_data(vertex_data)
        if len(vertex_data.positions) > 0:
            transparent_mesh.noVoxels = False
            transparent_mesh.isVisible = old_visibility
```

### Edge Cases and Pitfalls
*   **Color Defaulting**: If `coloringFunction` returns `null` or an incomplete array, the method defaults to magenta `[300, 75, 300, 255]` [S1, unofficial].
*   **Transparency Handling**: The method relies on an external `hasTransparency` flag to decide whether to run the second pass [S1, unofficial].
*   **Winding Order**: Vertices are pushed in reverse order (`q[2], q[1], q[0]`) to ensure correct face culling [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of faces in the raw mesh, $O(F)$, where $F$ is the number of triangles generated by the greedy mesher [S1, unofficial]. The second pass is only executed if `hasTransparency` is true, effectively doubling the work in the worst case [S1, unofficial].
*   **Memory Complexity**: Linear with respect to the number of vertices, $O(V)$, for storing the `colors` array [S1, unofficial]. The `indices` array also scales with $O(F)$ [S1, unofficial].
*   **Strengths**: Separates opaque and transparent geometry, allowing for correct rendering of semi-transparent voxel data in BabylonJS [S1, unofficial]. Simple to implement if the greedy mesher is already available [S1, unofficial].
*   **Limitations**: Tightly coupled to BabylonJS (`BABYLON.VertexData`) [S1, unofficial]. The color defaulting logic is arbitrary [S1, unofficial]. Performance depends heavily on the efficiency of the underlying greedy mesher [S1, unofficial].
*   **When to use**: When rendering voxel data with transparency in BabylonJS and using the CEWBS library's greedy mesher [S1, unofficial].
*   **When not to use**: For opaque-only data (single pass is sufficient), or when using a different rendering engine [S1, unofficial].

## Background
This method is part of the CEWBS (C++/JS Voxel Engine) library, specifically designed for integration with BabylonJS [S1, unofficial]. It was developed to handle the visualization of voxel data with varying opacity levels by splitting the mesh generation into two passes [S1, unofficial]. The approach leverages the greedy meshing algorithm to optimize geometry and then post-processes the output to separate transparent faces [S1, unofficial].

## Sources
[S1] wwwredfish/CEWBS, https://github.com/wwwredfish/CEWBS, fetched 2026-10-26 (unofficial)
