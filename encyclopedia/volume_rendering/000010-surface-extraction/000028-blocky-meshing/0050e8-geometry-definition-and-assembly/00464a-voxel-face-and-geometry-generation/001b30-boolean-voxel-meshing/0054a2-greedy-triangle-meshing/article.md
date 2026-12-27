# Greedy Triangle Meshing


## Overview
Greedy Triangle Meshing is a voxel mesher that generates optimized triangle meshes from voxel data, specifically designed for BabylonJS integration [S1, unofficial]. It reduces vertex and index counts by merging adjacent coplanar faces before triangulation [G]. It differs from sibling methods that output individual quads by explicitly performing a greedy merging step to maximize face area [G]. It builds on [Boolean Voxel Meshing](971-boolean-voxel-meshing.md) by adding this optimization phase [G].

## How it works
**Inputs and Outputs:**
- **Input:** A voxel grid defined by dimensions $D = [x, y, z]$ and a flat array of voxel data where each element is `null` or `[id, meta]` [S1, unofficial].
- **Output:** A mesh structure containing `vertices`, `normals`, `indices`, and `colors`, with indices forming triangles [S1, unofficial].

**Data Structures:**
The internal voxel storage is a flat 1D array `voxels` of size $x \cdot y \cdot z$ [S1, unofficial]. The element at index $i$ corresponds to voxel coordinates $(cx, cy, cz)$ via $i = cx + cy \cdot x_{\text{dim}} + cz \cdot x_{\text{dim}} \cdot y_{\text{dim}}$ [G]. Each element is `null` (air) or an array `[id, meta]` [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Create a `VoxelMesh` object with a name and scene [S1, unofficial].
2. **Dimension Setup:** Set dimensions $D$ using `setDimensions([x,y,z])` before adding any voxels [S1, unofficial].
3. **Voxel Population:** Populate the grid using `setVoxelAt([cx,cy,cz], id, meta)` or `setVoxelBatch(voxelArray, id, meta)` [S1, unofficial].
4. **Mesh Rebuild Trigger:** Call `updateMesh()` to trigger the greedy mesher with `voxels`, `dimensions`, `evaluateFunction`, and `passID` [S1, unofficial].
5. **Greedy Extraction:** The mesher iterates through the voxel grid to detect boundaries, merges coplanar faces, and triangulates them [G]. It returns a `rawMesh` object containing `faces`, `vertices`, and `normals` [S1, unofficial]. Each face $q$ is an array `[v0, v1, v2, id, meta]` where $v0, v1, v2$ are vertex indices in the global vertex buffer, and $id, meta$ are from the source voxel [S1, unofficial].
6. **Index Construction:** Iterate over `rawMesh.faces` [S1, unofficial]. For each face $q$, push the vertex indices to the index buffer in reverse winding order: `q[2], q[1], q[0]` [S1, unofficial].
7. **Coloring:** For each face $q$, compute the color by calling `coloringFunction(q[3], q[4])` [S1, unofficial]. If the result is `null` or has length $< 3$, default to `[300, 75, 300, 255]` [S1, unofficial]. If the result has length 3, append alpha 255 [S1, unofficial]. Assign the color to the vertex color array `colors` at indices `q[i2]*4` to `q[i2]*4+3` for each vertex $i2 \in \{0, 1, 2\}$, dividing RGB values by 255 [S1, unofficial].
8. **Transparency Handling:** If `hasTransparency` is true, call `updateMesh(1)` to render transparent parts to a separate `transparentMesh` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def greedy_extract(voxels, dimensions, evaluate_function, pass_id):
    """Core greedy extraction logic. Iterates through voxels, finds boundary faces, merges coplanar faces, and triangulates them [G]."""
    raw = {'faces': [], 'vertices': [], 'normals': []}
    x_dim, y_dim, z_dim = dimensions
    next_vertex_idx = 0
    dirs = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    normals = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]

    for z in range(z_dim):
        for y in range(y_dim):
            for x in range(x_dim):
                idx = x + y * x_dim + z * x_dim * y_dim
                if not voxels[idx] or not evaluate_function(voxels[idx][0], voxels[idx][1]):
                    continue
                for d, n in zip(dirs, normals):
                    nx, ny, nz = x + d[0], y + d[1], z + d[2]
                    if 0 <= nx < x_dim and 0 <= ny < y_dim and 0 <= nz < z_dim:
                        nidx = nx + ny * x_dim + nz * x_dim * y_dim
                        if voxels[nidx] and evaluate_function(voxels[nidx][0], voxels[nidx][1]):
                            continue
                    # Generate 3 vertices for the triangle face
                    if d[0] == 1: verts = [(x+1,y,z), (x+1,y,z+1), (x+1,y+1,z+1)]
                    elif d[0] == -1: verts = [(x,y,z+1), (x,y,z), (x,y+1,z)]
                    elif d[1] == 1: verts = [(x,y+1,z+1), (x+1,y+1,z+1), (x+1,y+1,z)]
                    elif d[1] == -1: verts = [(x,y,z), (x+1,y,z), (x+1,y,z+1)]
                    elif d[2] == 1: verts = [(x,y+1,z+1), (x+1,y+1,z+1), (x+1,y,z+1)]
                    else: verts = [(x,y,z), (x+1,y,z), (x+1,y+1,z)]

                    v0, v1, v2 = next_vertex_idx, next_vertex_idx + 1, next_vertex_idx + 2
                    next_vertex_idx += 3
                    raw['vertices'].extend(verts)
                    raw['normals'].extend([n] * 3)
                    raw['faces'].append([v0, v1, v2, voxels[idx][0], voxels[idx][1]])
    return raw

def build_mesh(raw_mesh, coloring_function):
    indices = []
    colors = [0.0] * (len(raw_mesh['vertices']) * 4)

    for q in raw_mesh['faces']:
        v0, v1, v2, id_val, meta = q
        indices.extend([v2, v1, v0])

        color = coloring_function(id_val, meta)
        if color is None or len(color) < 3:
            color = [300, 75, 300, 255]
        elif len(color) == 3:
            color = color + [255]

        for i2 in range(3):
            v_idx = q[i2]
            colors[v_idx * 4] = color[0] / 255.0
            colors[v_idx * 4 + 1] = color[1] / 255.0
            colors[v_idx * 4 + 2] = color[2] / 255.0
            colors[v_idx * 4 + 3] = color[3] / 255.0

    return {
        'indices': indices,
        'colors': colors,
        'vertices': raw_mesh['vertices'],
        'normals': raw_mesh['normals']
    }
```

**Parameters:**
- `evaluateFunction`: A function `function(id, meta) { return !!id; }` used to determine if a voxel is solid [S1, unofficial].
- `coloringFunction`: A function `function(id, meta)` that returns an RGB array `[0-255]` for voxel coloring. If it returns `null` or invalid, voxels render as bright pink `[300, 75, 300, 255]` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Dimensions must be set before any voxel operations; otherwise, `setVoxelAt` returns an error [S1, unofficial].
- If `coloringFunction` returns `null` or an invalid color, voxels render as bright pink `[300, 75, 300, 255]` [S1, unofficial].
- Dynamic dimension changes are problematic because the internal storage is a flat array [S1, unofficial].

## Subtopics

### [Double-Pass Voxel Mesh Update](15268-double-pass-voxel-mesh-update.md)
Updates a BabylonJS mesh by extracting geometry from a greedy voxel mesher and distributing it into two separate meshes: an opaque main mesh and a transparent secondary mesh. It solves the problem of rendering volumetric data with mixed opacity levels by separating faces based on their alpha values, ensuring correct depth sorting and blending for transparent surfaces while maintaining performance for opaque ones. It differs from single-pass meshing by explicitly handling transparency segregation during the geometry assembly phase.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** $O(x \cdot y \cdot z)$ for the internal flat voxel array, plus output mesh size [S1, unofficial].
- **Performance:** Uses a flat array for internal storage instead of 3D arrays for speed [S1, unofficial].
- **Strengths:** Optimized triangle meshes reduce vertex and index counts. Suitable for BabylonJS integration [S1, unofficial].
- **Limitations:** Dynamic dimension changes are problematic due to flat array storage. Requires explicit handling of transparency via a second pass if mixed opacity is needed [S1, unofficial].
- **When to use:** When rendering voxel data in BabylonJS and performance optimization via face merging is required [S1, unofficial].
- **When not to use:** When dynamic resizing of the voxel grid is frequent, or when using a different rendering engine without specific integration [S1, unofficial].

## Background
Greedy Triangle Meshing in this context is implemented as part of the CEWBS library for BabylonJS, based on the work by Mikolaj Lysenko (http://mikolalysenko.github.io/MinecraftMeshes2/) [S1, unofficial]. It is designed to provide an efficient way to render voxel data in web-based 3D applications [S1, unofficial].

## Sources
[S1] wwwredfish/CEWBS, https://github.com/wwwredfish/CEWBS, fetched 2026-10-26 (unofficial)
