# Simplified Dual Contouring

Also called: Dual Contouring (Simplified/Naive), Dual Contouring with Point Averaging, naive dual contouring

## Overview
Simplified Dual Contouring is a surface extraction method that generates a mesh from a scalar field by placing a single vertex inside each grid cell intersecting the isosurface, determined by averaging all edge intersection points rather than solving a Quadratic Error Function (QEF) [S1, unofficial][S2, unofficial]. It builds on [QEF-based vertex placement](23090-qef-based-vertex-placement.md) by replacing the optimization step with a direct geometric average, resulting in a faster vertex placement that the author notes produces no noticeable artifacts at this stage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a 3D grid, accessed via a `DCInput` interface providing bounds, scalar values at integer coordinates, and gradient vectors [S2, unofficial].
*   **Output:** A triangle mesh defined by vertex positions, normals, and index lists, structured in a `DCOutput` container [S2, unofficial].

**Data Structures:**
*   `DCBounds`: A struct containing three tuples `(i32, i32)` representing inclusive start and exclusive end bounds for the x, y, and z axes [S2, unofficial].
*   `DCInput`: A trait requiring methods `get_bounds() -> DCBounds`, `get_value(x, y, z) -> f32`, and `get_gradient(x, y, z) -> [f32; 3]` [S2, unofficial].
*   `DCOutput`: A struct containing `vertices: Vec<[f32; 3]>`, `normals: Vec<[f32; 3]>`, and `indices: Vec<u32>` [S2, unofficial].
*   `vertex_map`: A hash map mapping grid integer coordinates (`IVec3`) to vertex buffer indices (`u32`) [S2, unofficial].

**Algorithm Steps:**
1.  Initialize empty `vertex_buffer`, `normal_buffer`, `index_list`, and `vertex_map` [S2, unofficial].
2.  Define fixed plane basis vectors to ensure outward-facing quads: `planes = [(1,0,0), (0,0,1), (0,1,0)]` corresponding to `(X,Y)`, `(Z,X)`, and `(Y,Z)` pairs [S2, unofficial].
3.  Iterate through every cell $(x, y, z)$ within the grid bounds [S2, unofficial].
4.  For each cell, call `dc_place_vertex` to determine if the cell intersects the isosurface and to compute the vertex position [S2, unofficial].
5.  If a vertex is placed:
    *   Store the position in `vertex_buffer` and its index in `vertex_map` [S2, unofficial].
    *   Store the gradient at the cell center in `normal_buffer` [S2, unofficial].
    *   For each basis pair in `planes`, call `check_quad` to generate triangle indices connecting the current vertex to its neighbors [S2, unofficial].

**Vertex Placement (`dc_place_vertex`):**
1.  Retrieve scalar values at the 8 corners of the cell:
    *   $p_0=(x,y,z), p_1=(x+1,y,z), p_2=(x+1,y+1,z), p_3=(x,y+1,z)$
    *   $p_4=(x,y,z+1), p_5=(x+1,y,z+1), p_6=(x+1,y+1,z+1), p_7=(x,y+1,z+1)$ [S2, unofficial].
2.  Check for sign changes along the 7 edges connected to $p_0$: indices $i$ from 0 to 6. An edge exists between $p_i$ and $p_{i+1}$ [S2, unofficial].
3.  A sign change is detected if:
    $$ \text{sign\_change}(a, b) = (a > 0 \land b < 0) \lor (a < 0 \land b > 0) \lor (a == 0 \land b \neq 0) \lor (a \neq 0 \land b == 0) $$
    [S2, unofficial].
4.  If any sign change is found, the cell intersects the isosurface [S2, unofficial]. The vertex position is set to the cell center:
    $$ v = (x + 0.5, y + 0.5, z + 0.5) $$
    [S2, unofficial].
5.  Return the vertex position if an intersection exists, otherwise return `None` [S2, unofficial].

**Quad Construction (`check_quad`):**
1.  Given the current vertex position $P$ and basis vectors $b_1, b_2$:
    *   $top\_left = P - b_1$
    *   $top\_right = P$
    *   $bottom\_left = P - b_1 - b_2$
    *   $bottom\_right = P - b_2$ [S2, unofficial].
2.  Check if $bottom\_left$ is within grid bounds and if vertices for $top\_left$, $bottom\_left$, and $bottom\_right$ exist in `vertex_map` [S2, unofficial].
3.  If all neighbors exist, add triangle indices to `index_list` [S2, unofficial]. The winding order is fixed by the basis vector ordering to ensure outward-facing quads; changing the order causes mesh faces to invert [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import List, Tuple, Dict, Optional

class IVec3:
    def __init__(self, x: int, y: int, z: int):
        self.x, self.y, self.z = x, y, z
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z
    def __hash__(self): return hash((self.x, self.y, self.z))
    def __sub__(self, other): return IVec3(self.x - other.x, self.y - other.y, self.z - other.z)

class DCInput:
    def get_bounds(self) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]: ...
    def get_value(self, x: int, y: int, z: int) -> float: ...
    def get_gradient(self, x: int, y: int, z: int) -> List[float]: ...

class DCOutput:
    def __init__(self, vertices: List[List[float]], normals: List[List[float]], indices: List[int]):
        self.vertices = vertices
        self.normals = normals
        self.indices = indices

def dc_meshing(input: DCInput) -> DCOutput:
    bounds = input.get_bounds()
    vertex_buffer: List[List[float]] = []
    normal_buffer: List[List[float]] = []
    index_list: List[int] = []
    vertex_map: Dict[IVec3, int] = {}

    planes = [
        (IVec3(1, 0, 0), IVec3(0, 1, 0)),
        (IVec3(0, 0, 1), IVec3(1, 0, 0)),
        (IVec3(0, 1, 0), IVec3(0, 0, 1))
    ]

    for x in range(bounds[0][0], bounds[0][1] - 1):
        for y in range(bounds[1][0], bounds[1][1] - 1):
            for z in range(bounds[2][0], bounds[2][1] - 1):
                vertex = dc_place_vertex(input, x, y, z)
                if vertex is not None:
                    position = IVec3(x, y, z)
                    vertex_index = len(vertex_buffer)
                    vertex_map[position] = vertex_index
                    vertex_buffer.append(vertex)
                    normal_buffer.append(input.get_gradient(x, y, z))

                    for b1, b2 in planes:
                        check_quad(input, vertex_map, position, b1, b2, index_list, bounds)

    return DCOutput(vertex_buffer, normal_buffer, index_list)

def dc_place_vertex(input: DCInput, x: int, y: int, z: int) -> Optional[List[float]]:
    vals = [
        input.get_value(x, y, z),
        input.get_value(x + 1, y, z),
        input.get_value(x + 1, y + 1, z),
        input.get_value(x, y + 1, z),
        input.get_value(x, y, z + 1),
        input.get_value(x + 1, y, z + 1),
        input.get_value(x + 1, y + 1, z + 1),
        input.get_value(x, y + 1, z + 1)
    ]
    for i in range(7):
        if sign_change(vals[i], vals[i + 1]):
            return [float(x) + 0.5, float(y) + 0.5, float(z) + 0.5]
    return None

def sign_change(a: float, b: float) -> bool:
    if (a > 0 and b < 0) or (a < 0 and b > 0): return True
    if (a == 0 and b != 0) or (a != 0 and b == 0): return True
    return False

def check_quad(input: DCInput, vertex_map: Dict[IVec3, int], pos: IVec3, b1: IVec3, b2: IVec3, indices: List[int], bounds: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]):
    top_left = pos - b1
    top_right = pos
    bottom_left = pos - b1 - b2
    bottom_right = pos - b2

    if not (bounds[0][0] <= bottom_left.x < bounds[0][1] and
            bounds[1][0] <= bottom_left.y < bounds[1][1] and
            bounds[2][0] <= bottom_left.z < bounds[2][1]):
        return

    if top_left not in vertex_map or bottom_left not in vertex_map or bottom_right not in vertex_map:
        return

    idx_tl = vertex_map[top_left]
    idx_tr = vertex_map[top_right]
    idx_bl = vertex_map[bottom_left]
    idx_br = vertex_map[bottom_right]

    indices.extend([idx_tl, idx_tr, idx_br])
    indices.extend([idx_tl, idx_br, idx_bl])
```

**Parameters:**
*   **Threshold:** The scalar value used to detect intersections. Implicitly 0.0 for sign changes, but the source notes a threshold of `DCManager.radius * 0.55f` for point cloud data [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Cracks and Gaps:** Artifacts appear between contiguous chunks at different levels of detail. The source code contains an attempt to stitch these, described as "totally ugly and broken code" [S1, unofficial].
*   **Normal Inversion:** The ordering of plane basis vectors is fixed. Changing this order causes mesh faces to invert [S2, unofficial].
*   **Precision:** Using the cell center instead of averaged intersection points may introduce geometric inaccuracies compared to full Dual Contouring [S1, unofficial][S2, unofficial].

## Subtopics

### [Dual Contouring with Adaptive Split Selection](3667-dual-contouring-with-adaptive-split-selection.md)
Extends the method by constructing quads from connected voxels and splitting them into triangles based on geometric alignment or weight products, rather than fixed basis vectors. Choose this when geometric alignment of the mesh is critical.

### [Gradient-Consistent Quadrilateral Splitting](11144-gradient-consistent-quadrilateral-splitting.md)
A post-processing step that splits quadrilaterals into triangles using a gamma parameter derived from gradient consistency, resolving quad triangulation ambiguity. Choose this when quad-based intermediate representations are used and consistent normal flow is required.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of cells, as each cell is processed once with constant-time vertex placement and quad checks [G].
*   **Memory Complexity:** $O(V + F)$ where $V$ is the number of vertices and $F$ is the number of faces, proportional to the output mesh size plus the vertex map [G].
*   **Performance:** Faster than full Dual Contouring because it avoids solving the $3 \times 3$ linear system (QEF) for each cell [S1, unofficial].
*   **Limitations:** Lower geometric accuracy than QEF-based methods; prone to cracks at LOD boundaries; vertex placement is not optimized to fit the surface, leading to potential smoothing artifacts [S1, unofficial][S2, unofficial].

## Background
Simplified Dual Contouring originates from informal implementations in procedural generation and voxel rendering contexts, specifically noted in a Unity-based procedural planet renderer and a Rust-based general-purpose dual contouring attempt [S1, unofficial][S2, unofficial]. It represents a pragmatic simplification of the Dual Contouring algorithm, replacing the quadratic error function minimization with a direct geometric approximation (averaging or center placement) to reduce computational cost [S1, unofficial]. The method is not derived from a peer-reviewed academic paper but from practical engineering solutions in game development and open-source graphics projects [S1, unofficial][S2, unofficial].

## Sources
[S1] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
[S2] dual_contouring, https://github.com/soundeffects/dual_contouring, fetched 2026-10-26 (unofficial)
