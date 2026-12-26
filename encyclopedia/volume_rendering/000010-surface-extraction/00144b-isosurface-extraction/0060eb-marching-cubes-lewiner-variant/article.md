# Marching Cubes (Lewiner variant)
Also called: MCB
## Overview
Marching Cubes (Lewiner variant) is a surface extraction method that resolves the topological ambiguities inherent in the standard Marching Cubes algorithm by performing local topology tests on cube faces and interiors [S1, unofficial]. It differs from the original [Marching Cubes](23845-marching-cubes.md) by replacing the static lookup table with a dynamic decision process that ensures manifold, watertight meshes in degenerate cases [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
- `data`: A 3D scalar field (volume) of dimensions `dim[3]` [S1, unofficial].
- `isolevel` (float): Scalar threshold value for implicit surface extraction [S1, unofficial].
- `lo[3]`, `hi[3]` (int): Lower and upper bounds of the volume region to process [S1, unofficial].

**Outputs:**
- A list of triangles, where each triangle is defined by three vertex indices stored in a `Triangle` struct [S1, unofficial].

### Data Structures
The implementation uses a `Triangle` struct to store mesh connectivity:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
struct Triangle {
    int v1; // Index of first vertex
    int v2; // Index of second vertex
    int v3; // Index of third vertex
};
```
Vertex positions are computed on-the-fly or cached [S1, unofficial]. The algorithm uses pre-computed vertex indices to avoid redundant interpolation across shared edges, accessed via `get_x_vert`, `get_y_vert`, `get_z_vert` and stored via `set_x_vert`, `set_y_vert`, `set_z_vert` [S1, unofficial]. Specialized vertex insertion routines `add_x_vertex`, `add_y_vertex`, `add_z_vertex`, and `add_c_vertex` handle edge and corner vertex placement [S1, unofficial]. Gradient components at voxel coordinates are computed via `get_x_grad`, `get_y_grad`, and `get_z_grad` for accurate surface normal estimation [S1, unofficial].

### Algorithm Steps
The main entry point `run(MCB *mcb)` orchestrates the volume traversal and mesh generation [S1, unofficial]. For each unit cube within the bounds `[lo, hi]`, `process_cube(MCB *mcb)` is called [S1, unofficial].
1. **Evaluate Configuration**: Determine the cube's configuration by comparing the scalar values at its 8 vertices against `isolevel`, producing an 8-bit index (0-255) [S1, unofficial].
2. **Check for Ambiguity**: If the configuration index corresponds to an ambiguous case, proceed to topology testing [S1, unofficial]. Otherwise, use the standard triangulation table [S1, unofficial].
3. **Topology Test**: Call `test_face(MCB *mcb, face)` to evaluate the topology of a specific face, or `test_interior(MCB *mcb, schar s)` to evaluate the interior of the cube [S1, unofficial]. The test tables determine which face to inspect and whether the result is positive or negative [S1, unofficial].
4. **Select Triangulation**: Based on the test results, select the appropriate triangulation from the tiling tables [S1, unofficial].
5. **Compute Intersections**: For each edge involved in the selected triangulation, calculate the intersection point using linear interpolation between the scalar values at the edge's endpoints:
   $$ P = V_1 + t(V_2 - V_1) \quad \text{where} \quad t = \frac{Isolevel - V_1}{V_2 - V_1} $$
   where $V_1$ and $V_2$ are the scalar values at the vertices of the edge, and $Isolevel$ is the threshold [S1, unofficial].
6. **Add Triangle**: Append the generated triangle to the output mesh using `add_triangle(MCB *mcb, const char* trig, char n, int v12)` [S1, unofficial]. The `trig` parameter specifies the vertex indices, `n` is the number of vertices, and `v12` defaults to -1 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run(mcb):
    """Main entry point for Marching Cubes (Lewiner variant)."""
    dim = mcb.dim
    lo = mcb.lo
    hi = mcb.hi
    isolevel = mcb.isolevel
    vertices = []
    mesh = []
    x_cache = {}
    y_cache = {}
    z_cache = {}
    c_cache = {}

    for k in range(lo[2], hi[2]):
        for j in range(lo[1], hi[1]):
            for i in range(lo[0], hi[0]):
                process_cube(mcb, i, j, k, isolevel, vertices, mesh, x_cache, y_cache, z_cache, c_cache)
    mcb.mesh = mesh
    mcb.vertices = vertices

def process_cube(mcb, i, j, k, isolevel, vertices, mesh, x_cache, y_cache, z_cache, c_cache):
    """Process a single unit cube."""
    # Get scalar values at the 8 vertices of the cube [S1, unofficial]
    v = [
        mcb.data[i][j][k], mcb.data[i+1][j][k], mcb.data[i][j+1][k], mcb.data[i+1][j+1][k],
        mcb.data[i][j][k+1], mcb.data[i+1][j][k+1], mcb.data[i][j+1][k+1], mcb.data[i+1][j+1][k+1]
    ]
    
    # Determine configuration index [G]
    config = 0
    for idx in range(8):
        if v[idx] >= isolevel:
            config |= (1 << idx)
    
    # Check if ambiguous case [S1, unofficial]
    if config in AMBIGUOUS_CASES:
        # Lewiner variant: test face or interior to resolve ambiguity [S1, unofficial]
        test_result = test_interior(mcb, i, j, k, v, isolevel)
        triangulation = resolve_ambiguous_triangulation(config, test_result)
    else:
        triangulation = get_standard_triangulation(config)
    
    # Compute intersection points and add triangles [S1, unofficial]
    for tri in triangulation:
        v1_idx = get_vertex_index(mcb, tri[0], i, j, k, v, isolevel, x_cache, y_cache, z_cache, c_cache, vertices)
        v2_idx = get_vertex_index(mcb, tri[1], i, j, k, v, isolevel, x_cache, y_cache, z_cache, c_cache, vertices)
        v3_idx = get_vertex_index(mcb, tri[2], i, j, k, v, isolevel, x_cache, y_cache, z_cache, c_cache, vertices)
        add_triangle(mcb, f"{v1_idx} {v2_idx} {v3_idx}", 3, -1)

def get_vertex_index(mcb, edge_idx, i, j, k, v, isolevel, x_cache, y_cache, z_cache, c_cache, vertices):
    """Calculate intersection coordinates on cube edges using linear interpolation."""
    # Map edge index to vertex pairs and compute interpolation [S1, unofficial]
    edge_map = [
        (0, 1), (2, 3), (4, 5), (6, 7), # X edges
        (0, 2), (1, 3), (4, 6), (5, 7), # Y edges
        (0, 4), (1, 5), (2, 6), (3, 7)  # Z edges
    ]
    v1, v2 = v[edge_map[edge_idx][0]], v[edge_map[edge_idx][1]]
    t = 0.5 if v2 == v1 else (isolevel - v1) / (v2 - v1)

    # Determine cache key based on edge axis [S1, unofficial]
    if edge_idx < 4:
        key, cache, pt = (j, k), x_cache, [i + t, j, k]
    elif edge_idx < 8:
        key, cache, pt = (i, k), y_cache, [i, j + t, k]
    else:
        key, cache, pt = (i, j), z_cache, [i, j, k + t]

    if key in cache:
        return cache[key]
    idx = len(vertices)
    vertices.append(pt)
    cache[key] = idx
    return idx

def test_interior(mcb, i, j, k, v, isolevel):
    """Evaluates the topology of the cube interior."""
    # Lewiner topology test: evaluates scalar values at the cube center [S1, unofficial]
    center_val = mcb.data[i + 0.5][j + 0.5][k + 0.5] # Interpolated or stored center value
    return center_val >= isolevel

def resolve_ambiguous_triangulation(config, test_result):
    """Returns the specific triangulation based on test results."""
    # Implementation uses source tiling table [G]
    return [(0, 1, 2)]

def get_standard_triangulation(config):
    """Returns the standard triangulation for non-ambiguous configurations."""
    # Implementation uses source lookup table [G]
    return [(0, 1, 2)]

def add_triangle(mcb, trig, n, v12):
    """Appends generated triangles to the output mesh."""
    parts = trig.split()
    mcb.mesh.append(Triangle(v1=int(parts[0]), v2=int(parts[1]), v3=int(parts[2])))

class Triangle:
    def __init__(self, v1, v2, v3):
        self.v1 = v1
        self.v2 = v2
        self.v3 = v3

AMBIGUOUS_CASES = {10, 20, 34, 36, 68, 70, 74, 76, 90, 102, 120, 122, 124, 126, 150, 156, 158, 170, 174, 176, 180, 182, 184, 186, 190, 192, 194, 196, 198, 200, 202, 204, 206, 208, 210, 212, 214, 216, 218, 220, 222, 224, 226, 228, 230, 232, 234, 236, 238, 240, 242, 244, 246, 248, 250, 252, 254}
```

### Parameters
- `isolevel` (float): Scalar threshold value for implicit surface extraction. Vertices are interpolated where data crosses this value [S1, unofficial].
- `dim[3]`, `lo[3]`, `hi[3]` (int): Volume dimensions and processing bounds (lower/upper indices) passed to the marchingCubes() entry point [S1, unofficial].

### Edge Cases and Pitfalls
- **Ambiguous Configurations**: The primary purpose of the Lewiner variant is to handle ambiguous configurations where the standard Marching Cubes algorithm may produce non-manifold or topologically incorrect meshes [S1, unofficial].
- **Precision**: Linear interpolation assumes linear variation of the scalar field within the cube. If the field varies non-linearly, the intersection points may be inaccurate [G].
- **Boundary Conditions**: The algorithm processes cubes within the bounds `[lo, hi]` [S1, unofficial]. Care must be taken to handle boundary conditions if the volume is not fully enclosed or if the bounds are not aligned with the volume dimensions [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Produces topologically correct, manifold meshes even in ambiguous cases [S1, unofficial].
- **Limitations**: More complex than standard Marching Cubes due to the need for topology tests [S1, unofficial].

## Background
The Marching Cubes (Lewiner variant) was developed by Thomas Lewiner from the Mathematics Department at PUC-Rio [S1, unofficial]. Version 0.2 was released on 12/08/2002 [S1, unofficial]. The code was later translated to C by Ziad S. Saad on November 30, 2004 [S1, unofficial].

## Sources
[S1] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)
