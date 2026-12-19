# Quad-to-Geometry Assembly

Also called: Quad BufferGeometry Conversion, quadsToGeometry

## Overview
Quad-to-Geometry Assembly converts a list of abstract quad primitives into contiguous vertex and index buffers suitable for submission to the graphics pipeline [S1, unofficial]. It solves the problem of translating high-level voxel face descriptions (axis, slice, UV coordinates) into low-level GPU memory layouts (positions, normals, colors, indices) [S1, unofficial]. It differs from sibling methods like [Geometry Shader Processing](2524-geometry-shader-processing.md) by performing this assembly on the CPU prior to rendering, and from [GPU-Side Dynamic Vertex Assembly](#gpu-side-dynamic-vertex-assembly) by avoiding compute shader overhead in favor of direct array manipulation [G].

## How it works
**Inputs:**
- `quads`: An array of quad objects. Each quad object contains:
  - `axis`: The axis of the face normal (e.g., 0 for X, 1 for Y, 2 for Z) [S1, unofficial].
  - `slice`: The integer coordinate along the axis [S1, unofficial].
  - `u`, `v`: The local UV coordinates within the voxel face (typically 0.0 to 1.0) [S1, unofficial].
  - `w`, `h`: The width and height of the quad in voxel units (typically 1.0 for single voxels) [S1, unofficial].
  - `dir`: The direction sign (e.g., +1 or -1) determining winding order [S1, unofficial].
  - `material`: An integer index identifying the material type [S1, unofficial].
- `scale`: A global multiplier for position coordinates (default 1.0) [S1, unofficial].

**Outputs:**
- `positions`: A `Float32Array` of size `quads.length * 12` [S1, unofficial].
- `normals`: A `Float32Array` of size `quads.length * 12` [S1, unofficial].
- `colors`: A `Float32Array` of size `quads.length * 12` [S1, unofficial].
- `indices`: A `Uint16Array` or `Uint32Array` of size `quads.length * 6` [S1, unofficial].

**Data Structures:**
The output arrays are laid out as separate typed arrays [S1, unofficial].
- `MATERIAL_COLORS`: A constant lookup table mapping material indices to RGB values:
  - Index 0: `[0.0, 0.0, 0.0]` (air/unused) [S1, unofficial].
  - Index 1: `[0.24, 0.72, 0.48]` (1-surface) [S1, unofficial].
  - Index 2: `[0.46, 0.33, 0.23]` (2-dirt) [S1, unofficial].
  - Index 3: `[0.44, 0.47, 0.55]` (3-stone) [S1, unofficial].
  - Index 4: `[0.13, 0.83, 0.93]` (4-crystal) [S1, unofficial].

**Steps:**
1. Determine the index array type. If the total index count exceeds 65,535, allocate a `Uint32Array`; otherwise, allocate a `Uint16Array` [S1, unofficial].
2. Initialize `positions`, `normals`, `colors`, and `indices` arrays with the calculated sizes [S1, unofficial].
3. Iterate through each quad in the `quads` array [S1, unofficial]. For each quad `q`:
   a. Calculate the base position `p` using the quad's axis, slice, and UV coordinates [S1, unofficial].
   b. Calculate direction vectors `du` and `dv` based on `q.w`, `q.h`, and the axis [S1, unofficial].
   c. Write 4 vertex positions to the `positions` array [S1, unofficial]. The vertices are ordered to form two triangles [S1, unofficial]. The positions are: `p`, `p + du`, `p + du + dv`, `p + dv` [S1, unofficial]. Each position is scaled by `scale` [S1, unofficial].
   d. Set the normal for all 4 vertices of the quad to the axis-aligned unit vector corresponding to `q.axis` and `q.dir` [S1, unofficial].
   e. Set the color for all 4 vertices by looking up `q.material` in `MATERIAL_COLORS` [S1, unofficial].
   f. Generate 6 indices for the two triangles forming the quad [S1, unofficial]. The winding order is determined by `q.dir` [S1, unofficial]. The indices are offset by the current base vertex index (`quad_index * 4`) [S1, unofficial].
   g. Increment the base vertex index by 4, the position/normal/color offset by 12, and the index offset by 6 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quad_to_geometry(quads, scale=1.0):
    num_quads = len(quads)
    num_vertices = num_quads * 4
    num_indices = num_quads * 6
    
    # Allocate index array; switch to 32-bit if exceeding 65,535 indices to prevent overflow
    if num_indices > 65535:
        indices = [0] * num_indices  # In JS: new Uint32Array(num_indices)
    else:
        indices = [0] * num_indices  # In JS: new Uint16Array(num_indices)
        
    positions = [0.0] * (num_vertices * 3)
    normals = [0.0] * (num_vertices * 3)
    colors = [0.0] * (num_vertices * 3)
    
    # Material color lookup table
    material_colors = [
        [0.0, 0.0, 0.0],       # 0: air/unused
        [0.24, 0.72, 0.48],    # 1: surface
        [0.46, 0.33, 0.23],    # 2: dirt
        [0.44, 0.47, 0.55],    # 3: stone
        [0.13, 0.83, 0.93]     # 4: crystal
    ]
    
    def get_normal(axis, dir):
        n = [0.0, 0.0, 0.0]
        n[axis] = dir
        return n

    def get_quad_vertices(axis, slice, u, v, w, h):
        # axis 0: X, 1: Y, 2: Z
        # u and v map to the two dimensions orthogonal to axis
        if axis == 0:
            p = [slice, u, v]
            du = [0.0, w, 0.0]
            dv = [0.0, 0.0, h]
        elif axis == 1:
            p = [u, slice, v]
            du = [w, 0.0, 0.0]
            dv = [0.0, 0.0, h]
        else:
            p = [u, v, slice]
            du = [w, 0.0, 0.0]
            dv = [0.0, h, 0.0]
        return [p, [p[i]+du[i] for i in range(3)], [p[i]+du[i]+dv[i] for i in range(3)], [p[i]+dv[i] for i in range(3)]]

    def get_quad_indices(dir, base_vertex):
        if dir > 0:
            return [base_vertex, base_vertex+1, base_vertex+2, base_vertex, base_vertex+2, base_vertex+3]
        else:
            return [base_vertex, base_vertex+2, base_vertex+1, base_vertex, base_vertex+3, base_vertex+2]

    po = 0
    no = 0
    co = 0
    io = 0
    base_vertex = 0
    
    for q in quads:
        verts = get_quad_vertices(q.axis, q.slice, q.u, q.v, q.w, q.h)
        normal = get_normal(q.axis, q.dir)
        mat_idx = q.material
        if mat_idx < 0 or mat_idx >= len(material_colors):
            mat_idx = 3
        color = material_colors[mat_idx]
        
        for i in range(4):
            positions[po] = verts[i][0] * scale
            positions[po+1] = verts[i][1] * scale
            positions[po+2] = verts[i][2] * scale
            po += 3
            
        for i in range(4):
            normals[no] = normal[0]
            normals[no+1] = normal[1]
            normals[no+2] = normal[2]
            no += 3
            
        for i in range(4):
            colors[co] = color[0]
            colors[co+1] = color[1]
            colors[co+2] = color[2]
            co += 3
            
        idx_list = get_quad_indices(q.dir, base_vertex)
        for i in range(6):
            indices[io] = idx_list[i]
            io += 1
            
        base_vertex += 4
        
    return positions, normals, colors, indices
```

**Edge Cases and Pitfalls:**
- **Index Overflow:** If the number of indices exceeds 65,535, using a `Uint16Array` for indices will cause silent wrapping, resulting in visual artifacts (giant triangle spikes) [S1, unofficial]. The implementation must check `num_indices > 65535` and switch to `Uint32Array` [S1, unofficial].
- **Material Index Bounds:** If a quad's material index is outside the range of `MATERIAL_COLORS`, it should default to index 3 (stone) to prevent out-of-bounds access [S1, unofficial].

## Subtopics

### BuildRasterize
A function that transforms vertices, computes normals, looks up triangle attributes, and prepares data for rasterization [S2]. It casts vertex positions to homogeneous coordinates, applies model/view/projection matrices, computes normals, and looks up per-triangle attributes (projected positions, world positions, normals) using a face lookup table [S2].

### GPU-Side Dynamic Vertex Assembly
A technique leveraging WebGPU storage buffers and compute shader random write capabilities to dynamically assemble vertex data on the GPU [S3]. The compute shader reads raw elevation data, calculates world coordinates, and writes directly to the target vertex buffer, eliminating per-frame CPU-GPU transfers [S3]. It is chosen for large-scale terrain rendering where LOD switching and frequent updates occur, as it eliminates the memory allocation and data copying bottleneck of CPU-side assembly [S3].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of quads [S1, unofficial].
- **Memory Complexity:** $O(N)$ for position, normal, color, and index arrays [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Linear with the number of quads [S1, unofficial].
- **Strengths:** Simple implementation, low overhead for static or infrequently updated geometry, easy to debug on CPU [G].
- **Limitations:** CPU-GPU transfer bottleneck for large dynamic scenes, index overflow risk if not handled, fixed material color lookup [G].
- **When to use:** Static or semi-static voxel geometry, small to medium scenes, debugging, or when GPU compute shaders are not available [G].
- **When not to use:** Large-scale dynamic terrain with frequent updates, scenes with millions of quads where CPU-GPU transfer time dominates [G].

## Background
Quad-to-Geometry Assembly is a standard technique in voxel rendering, particularly within greedy meshing pipelines where contiguous voxel faces are collapsed into quads [G]. The specific array layouts, material color table, and index overflow handling are documented in an unofficial TypeScript implementation [S1, unofficial].

## Sources
[S1] m2-md/voxel-greedy-meshing-typescript, https://github.com/m2-md/voxel-greedy-meshing-typescript, fetched 2026-10-26 (unofficial)
[S2] Dressi: A Hardware‐Agnostic Differentiable Renderer with Reactive Shader Packing and Soft Rasterization, https://doi.org/10.1111/cgf.14455, fetched 2026-10-29
[S3] Efficient Parsing and Rendering of Large-Scale Terrain Data Based on WebGPU, https://doi.org/10.1145/3844212.3844228, fetched 2026-11-02
