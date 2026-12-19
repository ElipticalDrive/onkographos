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
    
    # Initialize vertex cache to avoid redundant interpolation across shared edges [S1, unofficial]
    x_vert_cache = [[None] * (dim[1] + 1) for _ in range(dim[2] + 1)]
    y_vert_cache = [[None] * (dim[0] + 1) for _ in range(dim[2] + 1)]
    z_vert_cache = [[None] * (dim[0] + 1) for _ in range(dim[1] + 1)]
    c_vert_cache = [[None] * (dim[0] + 1) for _ in range(dim[1] + 1)]

    for k in range(lo[2], hi[2] + 1):
        for j in range(lo[1], hi[1] + 1):
            for i in range(lo[0], hi[0] + 1):
                process_cube(mcb, i, j, k, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache)

def process_cube(mcb, i, j, k, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache):
    """Process a single unit cube."""
    # Get scalar values at the 8 vertices of the cube
    v = [mcb.data[i][j][k], mcb.data[i+1][j][k], mcb.data[i][j+1][k], mcb.data[i+1][j+1][k],
         mcb.data[i][j][k+1], mcb.data[i+1][j][k+1], mcb.data[i][j+1][k+1], mcb.data[i+1][j+1][k+1]]
    
    # Determine configuration index
    config = 0
    for idx, val in enumerate(v):
        if val < isolevel:
            config |= (1 << idx)
    
    # Check if ambiguous case
    if config in AMBIGUOUS_CASES:
        # Not given in the sources: specific logic for test_face and test_interior
        # Based on test3 table, determine which face to test and the expected result [S1, unofficial]
        face_to_test = get_face_from_test_table(config)
        test_result = test_face(mcb, face_to_test, v, isolevel)
        triangulation = get_triangation_from_tiling_table(config, test_result)
    else:
        triangulation = get_standard_triangulation(config)
    
    # Compute intersection points and add triangles
    for tri in triangulation:
        p1 = compute_intersection(mcb, tri.edge1, v, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache, i, j, k)
        p2 = compute_intersection(mcb, tri.edge2, v, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache, i, j, k)
        p3 = compute_intersection(mcb, tri.edge3, v, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache, i, j, k)
        add_triangle(mcb, [p1, p2, p3])

def compute_intersection(mcb, edge, v, isolevel, x_vert_cache, y_vert_cache, z_vert_cache, c_vert_cache, i, j, k):
    """Calculate intersection coordinates on cube edges using linear interpolation."""
    # Map edge index to vertex pairs and compute interpolation [S1, unofficial]
    if edge == 0:
        v1, v2 = v[0], v[1]
        if x_vert_cache[j][k] is not None: return x_vert_cache[j][k]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i + t, j, k]
        x_vert_cache[j][k] = pt
        return pt
    elif edge == 1:
        v1, v2 = v[2], v[3]
        if x_vert_cache[j+1][k] is not None: return x_vert_cache[j+1][k]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i + t, j+1, k]
        x_vert_cache[j+1][k] = pt
        return pt
    elif edge == 2:
        v1, v2 = v[4], v[5]
        if x_vert_cache[j][k+1] is not None: return x_vert_cache[j][k+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i + t, j, k+1]
        x_vert_cache[j][k+1] = pt
        return pt
    elif edge == 3:
        v1, v2 = v[6], v[7]
        if x_vert_cache[j+1][k+1] is not None: return x_vert_cache[j+1][k+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i + t, j+1, k+1]
        x_vert_cache[j+1][k+1] = pt
        return pt
    elif edge == 4:
        v1, v2 = v[0], v[2]
        if y_vert_cache[i][k] is not None: return y_vert_cache[i][k]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i, j + t, k]
        y_vert_cache[i][k] = pt
        return pt
    elif edge == 5:
        v1, v2 = v[1], v[3]
        if y_vert_cache[i+1][k] is not None: return y_vert_cache[i+1][k]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i+1, j + t, k]
        y_vert_cache[i+1][k] = pt
        return pt
    elif edge == 6:
        v1, v2 = v[4], v[6]
        if y_vert_cache[i][k+1] is not None: return y_vert_cache[i][k+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i, j + t, k+1]
        y_vert_cache[i][k+1] = pt
        return pt
    elif edge == 7:
        v1, v2 = v[5], v[7]
        if y_vert_cache[i+1][k+1] is not None: return y_vert_cache[i+1][k+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i+1, j + t, k+1]
        y_vert_cache[i+1][k+1] = pt
        return pt
    elif edge == 8:
        v1, v2 = v[0], v[4]
        if z_vert_cache[i][j] is not None: return z_vert_cache[i][j]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i, j, k + t]
        z_vert_cache[i][j] = pt
        return pt
    elif edge == 9:
        v1, v2 = v[1], v[5]
        if z_vert_cache[i+1][j] is not None: return z_vert_cache[i+1][j]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i+1, j, k + t]
        z_vert_cache[i+1][j] = pt
        return pt
    elif edge == 10:
        v1, v2 = v[2], v[6]
        if z_vert_cache[i][j+1] is not None: return z_vert_cache[i][j+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i, j+1, k + t]
        z_vert_cache[i][j+1] = pt
        return pt
    elif edge == 11:
        v1, v2 = v[3], v[7]
        if z_vert_cache[i+1][j+1] is not None: return z_vert_cache[i+1][j+1]
        t = (isolevel - v1) / (v2 - v1) if v2 != v1 else 0.0
        pt = [i+1, j+1, k + t]
        z_vert_cache[i+1][j+1] = pt
        return pt
    return [0.0, 0.0, 0.0]

def add_triangle(mcb, indices, n=3, v12=-1):
    """Appends generated triangles to the output mesh."""
    mcb.mesh.append(Triangle(v1=indices[0], v2=indices[1], v3=indices[2]))

def get_face_from_test_table(config):
    """Returns the face index to test for ambiguous configurations."""
    # Not given in the sources: Logic maps config to face index based on test3 table
    return 0

def test_face(mcb, face, v, isolevel):
    """Evaluates the topology of a specific face."""
    # Not given in the sources: Logic checks scalar values on the face against isolevel
    return True

def get_triangulation_from_tiling_table(config, test_result):
    """Returns the specific triangulation based on test results."""
    # Not given in the sources: Logic maps config and test_result to tiling table entry
    return []

def get_standard_triangulation(config):
    """Returns the standard triangulation for non-ambiguous configurations."""
    # Not given in the sources: Logic maps config to standard lookup table entry
    return []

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
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Strengths**: Produces topologically correct, manifold meshes even in ambiguous cases [S1, unofficial].
- **Limitations**: More complex than standard Marching Cubes due to the need for topology tests [S1, unofficial].
- **When to Use**: Not given in the sources [S1, unofficial].
- **When Not to Use**: Not given in the sources [S1, unofficial].

## Background
The Marching Cubes (Lewiner variant) was developed by Thomas Lewiner from the Mathematics Department at PUC-Rio [S1, unofficial]. Version 0.2 was released on 12/08/2002 [S1, unofficial]. The code was later translated to C by Ziad S. Saad on November 30, 2004 [S1, unofficial].

## Sources
[S1] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)
