# Marching Cubes Lookup Table

Also called: Case Table, MC LUT, MC Lookup Table, Marching Cubes case lookup table, Precomputed Triangulation Table, Tri Table, VoxelCorners<T> struct and Marching Cubes lookup table

## Overview
The Marching Cubes Lookup Table (LUT) is a precomputed data structure that maps the 256 possible binary configurations of a voxel's eight corner signs relative to an isovalue to a specific set of triangle indices [S3, S8, S9, unofficial]. It solves the problem of determining which edges of a voxel cube are intersected by the isosurface and how to connect those intersection points into triangles without runtime branching logic for topology [S8, unofficial]. Unlike sibling methods that may use symmetry mapping [Symmetry Mapping](869-symmetry-mapping.md) to reduce table size or dynamic topology tests [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md) to resolve ambiguities, the standard LUT relies on a fixed, static configuration for all 256 cases, including ambiguous ones [S7, S8, unofficial]. This approach prioritizes O(1) lookup speed and hardware friendliness over topological correctness in degenerate cases [S7, S8, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar field value $V_i$ at each of the 8 vertices $v_i$ ($i=0..7$) of a voxel, and a scalar isovalue $I$ [S9, unofficial].
*   **Output:** A list of triangles, where each triangle is defined by three 3D coordinates [G].

**Data Structures**
The method relies on two static arrays defined in the parent [Lookup Table and Configuration](4978-lookup-table-and-configuration.md):

1.  **`edgeTable`**: An array of 256 integers (or shorts) [S12, S9, unofficial]. Each entry is a 12-bit bitmask. Bit $k$ ($0 \le k \le 11$) is set to 1 if the isosurface intersects the $k$-th edge of the cube, and 0 otherwise [G]. The standard edge numbering convention is:
    *   Bottom face ($z=0$): $e_0=(0,1), e_1=(1,2), e_2=(2,3), e_3=(3,0)$ [G]
    *   Top face ($z=1$): $e_4=(4,5), e_5=(5,6), e_6=(6,7), e_7=(7,4)$ [G]
    *   Vertical edges: $e_8=(0,4), e_9=(1,5), e_{10}=(2,6), e_{11}=(3,7)$ [G]

2.  **`triangleTable`**: A 2D array of size $256 \times 16$ [S2, S6, unofficial].
    *   Rows are indexed by the case index $C \in [0, 255]$ [G].
    *   Columns store integer indices. Indices $0–11$ refer to the 12 cube edges [G].
    *   Indices are grouped in triplets $(a, b, c)$ to form triangles [G].
    *   The sequence is terminated by the value `-1` [G].
    *   The maximum number of triangles per voxel is 5, requiring 15 indices plus 1 terminator [G].

**Algorithm Steps**

1.  **Case Index Calculation**: For each voxel, compute the 8-bit case index $C$. If $V(v_i) < I$ (or $> I$, depending on convention), bit $i$ of $C$ is set to 1; otherwise 0 [S9, unofficial]. The bit assignment must strictly match the vertex ordering assumed by the LUT generation [G].
2.  **Edge Intersection Identification**: Use $C$ to index into `edgeTable`. The resulting bitmask indicates which of the 12 edges are intersected [G].
3.  **Vertex Interpolation**: For each intersected edge $e_k$, calculate the intersection point $P_k$ by linearly interpolating between the vertex values $V_a$ and $V_b$ at the endpoints:
    $$ P_k = v_a + \frac{I - V_a}{V_b - V_a} (v_b - v_a) $$
    Store these points in an array `edge_intersections` of size 12 [G].
4.  **Triangle Generation**: Use $C$ to index into `triangleTable`. Read the integer array sequentially in triplets until a `-1` is encountered [S2, unofficial]. Each triplet $(e_a, e_b, e_c)$ represents the indices of the 3 edges that form one triangle [G].
5.  **Output**: Construct triangles using the precomputed `edge_intersections` at indices $e_a, e_b, e_c$ [G].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Static lookup tables (256 entries for edgeTable, 256x16 for triangleTable)
# In practice, these are compiled constants or loaded from a file.
EDGE_TABLE = [0] * 256
TRIANGLE_TABLE = [[-1] * 16 for _ in range(256)]

def compute_case_index(values, isovalue):
    """
    Computes the 8-bit case index for a voxel.
    values: list of 8 scalar field values at vertices v0..v7.
    isovalue: the threshold I.
    Returns: integer 0-255.
    """
    case_index = 0
    for i in range(8):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def interpolate_edge_intersection(v0, v1, val0, val1, isovalue):
    """
    Linearly interpolates the intersection point on an edge.
    v0, v1: 3D coordinates of edge endpoints.
    val0, val1: scalar field values at v0, v1.
    isovalue: the threshold I.
    Returns: 3D coordinate of intersection.
    """
    if abs(val1 - val0) < 1e-9:
        return ((v0[0] + v1[0]) / 2.0, (v0[1] + v1[1]) / 2.0, (v0[2] + v1[2]) / 2.0)
    t = (isovalue - val0) / (val1 - val0)
    return (v0[0] + t * (v1[0] - v0[0]), v0[1] + t * (v1[1] - v0[1]), v0[2] + t * (v1[2] - v0[2]))

def extract_triangles(case_index, triangle_table, edge_intersections):
    """
    Extracts triangles from the lookup table for a given case.
    case_index: integer 0-255.
    triangle_table: 2D array [256][16].
    edge_intersections: list of 12 3D coordinates, one for each edge.
    Returns: list of tuples, each tuple is (p1, p2, p3) 3D coordinates.
    """
    triangles = []
    tri_indices = triangle_table[case_index]
    for i in range(0, 16, 3):
        e1 = tri_indices[i]
        if e1 == -1:
            break
        e2 = tri_indices[i + 1]
        e3 = tri_indices[i + 2]
        triangles.append((edge_intersections[e1], edge_intersections[e2], edge_intersections[e3]))
    return triangles

def process_voxel(v_positions, v_values, isovalue):
    """
    Full processing for a single voxel.
    v_positions: list of 8 3D coordinates.
    v_values: list of 8 scalar values.
    isovalue: threshold.
    Returns: list of triangles.
    """
    case_index = compute_case_index(v_values, isovalue)
    edge_intersections = [None] * 12
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    edge_mask = EDGE_TABLE[case_index]
    for e_idx in range(12):
        if (edge_mask >> e_idx) & 1:
            v0_idx, v1_idx = edges[e_idx]
            edge_intersections[e_idx] = interpolate_edge_intersection(
                v_positions[v0_idx], v_positions[v1_idx],
                v_values[v0_idx], v_values[v1_idx], isovalue)
    return extract_triangles(case_index, TRIANGLE_TABLE, edge_intersections)
```

**Parameters**
*   `isovalue`: The threshold scalar value. Typical range depends on the data (e.g., -1.0 to 1.0 for normalized fields) [S9, unofficial].
*   `triangle_table`: The static $256 \times 16$ array. Example entry for Case 1: `{0, 8, 3, -1, ...}` forming triangle $(0, 8, 3)$ [S6, unofficial]. Example entry for Case 3: `{1, 8, 3, 9, 8, 1, -1, ...}` forming triangles $(1, 8, 3)$ and $(9, 8, 1)$ [S6, unofficial].

**Edge Cases and Pitfalls**
*   **Ambiguity**: Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous (the isosurface passes through the cube center) [S8, unofficial]. The standard LUT uses a fixed triangulation for these, which can cause cracks or holes if adjacent voxels resolve the ambiguity differently [S7, S8, unofficial].
*   **Terminator Check**: The implementation must check for `-1` to avoid reading garbage memory or out-of-bounds data when constructing triangles [S9, S13, unofficial].
*   **Case 22**: Some specific lookup table sets mark Case 22 as N/A, indicating it requires special handling or is not defined in that specific variant [S1, unofficial].
*   **Precision**: Linear interpolation assumes the field is well-behaved. If $V_a = V_b$, the denominator in interpolation becomes zero [G].

## Subtopics

### [Smart Vertex Interpolation with Auxiliary Arrays](1137-smart-vertex-interpolation-with-auxiliary-arrays.md)
Eliminates redundant vertex coordinate calculations by storing computed vertex indices in auxiliary data structures for reuse by adjacent cells. Unlike standard implementations that compute the same vertex up to four times for shared edges, this method ensures that a vertex's coordinates are calculated only once, reducing computational time and vertex table size. Choose this when memory bandwidth is a bottleneck and vertex reuse is high.

### [Layer-Based Cube Traversal](1358-layer-based-cube-traversal.md)
Processes a 3D scalar field by iterating through it one $z$-slice at a time. It reduces space complexity by maintaining only two layers of voxel data in memory at any given time, rather than the entire volume. This approach sets it apart from standard Marching Cubes implementations by significantly reducing spatial complexity for a grid of size $N$, making it suitable for large datasets or constrained memory environments. Choose this when memory is limited.

### [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md)
Resolves topological ambiguities in Marching Cubes cases 1 through 11 by computing intersection values on the cube edges and testing their signs to determine the correct triangulation. It differs from standard lookup tables by dynamically evaluating the interior of the cube to disambiguate cases where multiple triangulations are geometrically possible, ensuring a consistent manifold mesh. Choose this when topological correctness is critical and performance allows for dynamic computation.

### [Voting Marching Cubes](11825-voting-marching-cubes.md)
Mitigates surface reconstruction errors caused by noise in silhouette images. While standard Marching Cubes requires unanimous agreement across all views to classify a voxel corner as inside, VMC employs a voting threshold to tolerate individual classification errors, thereby reducing the occurrence of lost octants where noise prevents surface generation. Choose this for multi-view silhouette reconstruction with noisy input.

### Two-Body-Saddle Block Subdivision
A topological analysis technique that partitions a cube containing two body saddles into simple sub-blocks using axis-aligned planes through the saddle points, enabling exact case enumeration via finite state machines [S14]. It identifies saddle points $s_u$ and $s_l$ with distinct isovalues $u > l$, defines subdivision planes at $x=0, x_u, x_l, 1$ (and similarly for $y, z$), and computes coordinates based on displacement vectors [S14]. It exploits the trilinear property that $T$ is constant on lines co-axial with a saddle, applies color-coded gradient deduction to deduce vertex orderings, and checks faces for ambiguity, concluding that ambiguous faces only occur in the central subface [S14]. Choose this for complex scalar fields with multiple internal saddles where standard LUTs fail [S14].

### Load-Time Marching Cubes Table Generation
A technique to generate the Marching Cubes triangle table at load time rather than hardcoding it, ensuring consistency between the generator and the kernel [S15, unofficial]. It generates marching squares faces for each cube face, forms closed loops, triangulates them using fan triangulation, and applies an ambiguity rule that always separates the diagonal for ambiguous faces to ensure rotation invariance and crack-free results [S15, unofficial]. It validates the generated table against the cut-edge set of every case (max 5 triangles) to match the classic table, with load-time asserts including `maxLen == 15` and case 1 matching edges `{0,3,8}` [S15, unofficial]. To prevent table drift, the kernel interpolates literals from the generator's exports [S15, unofficial]. Note that full count symmetry does NOT hold for a face-consistent table, but equal cut-edge sets and equal triangle counts for non-ambiguous cases are enforced [S15, unofficial]. Choose this when you need to verify table correctness or use a non-standard ambiguity resolution [S15, unofficial].

### Lopes and Brodlie’s method
A method that resolves face and internal ambiguity by using mesh vertices in the interior of the cube that lie on the trilinear interpolation isosurface [S16]. The produced mesh has an increased number of facets [S16]. Choose this when high accuracy in ambiguous regions is required and extra triangles are acceptable [S16].

## Operating characteristics
*   **Time Complexity**: O(1) per voxel for case resolution and triangle generation, as it requires only a direct array lookup and sequential reading of precomputed indices [S7, unofficial].
*   **Memory Complexity**: O(1) per voxel for the table, with a fixed size of 256 entries for the LUTs [S7, unofficial]. The `triangleTable` requires $256 \times 16 \times 4$ bytes (if using 32-bit ints) = 16 KB [S9, unofficial]. The `edgeTable` requires $256 \times 4$ bytes = 1 KB [S9, unofficial].
*   **Measured Performance**: In hardware-accelerated pipelines (e.g., GPU compute shaders), the LUT is uploaded to GPU buffers (SSBOs or textures) and accessed in parallel [S9, unofficial]. Benchmarks show 4.12 ms/frame for a $128^3$ volume on M-series hardware using WebGPU [S15, unofficial].
*   **Strengths**: Extremely fast lookup; no branching for topology; easily parallelizable on GPUs [S7, S8, unofficial].
*   **Limitations**: Cannot resolve topological ambiguities (cases 46, 47, 98, 99, 210, 213, 214, 215) correctly without additional logic, leading to potential cracks or holes [S7, S8, unofficial]. Fixed triangulation may not match the true isosurface topology in degenerate cases [S8, unofficial].
*   **When to Use**: Real-time volume rendering, medical imaging viewers, and game engines where speed is prioritized over perfect topological accuracy in degenerate cases [S7, unofficial].
*   **When Not to Use**: When topological correctness is critical and the scalar field contains saddle points that trigger ambiguous cases, use a dynamic topology test instead [S8, unofficial].

## Background
The Marching Cubes algorithm was introduced in 1987 [G]. The lookup table approach was developed to optimize the algorithm by precomputing the mapping from a 256-entry cube index to a list of edge indices forming triangles, avoiding runtime decision trees for topology [S8, unofficial]. The standard table uses a fixed triangulation for ambiguous cases, which can lead to topological inconsistencies if adjacent voxels resolve them differently [S7, S8, unofficial]. Subsequent work has focused on resolving these ambiguities (e.g., [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md)) or optimizing the table generation and storage [S15, unofficial].

## Sources
[S1] 3D Volume Calculation For the Marching Cubes Algorithm in Cartesian Coordinates, https://arxiv.org/abs/1308.0387v1, fetched 2026-10-26 (unofficial)
[S2] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
[S3] keijiro/ComputeMarchingCubes, https://github.com/keijiro/ComputeMarchingCubes, fetched 2026-10-26 (unofficial)
[S4] BorisTheBrave/mc-dc, https://github.com/BorisTheBrave/mc-dc, fetched 2026-10-26 (unofficial)
[S5] Scrawk/Marching-Cubes-On-The-GPU, https://github.com/Scrawk/Marching-Cubes-On-The-GPU, fetched 2026-10-26 (unofficial)
[S6] Magnus2/MeshReconstruction, https://github.com/Magnus2/MeshReconstruction, fetched 2026-10-26 (unofficial)
[S7] CHINA-JIGE/MarchingCube, https://github.com/CHINA-JIGE/MarchingCube, fetched 2026-10-26 (unofficial)
[S8] nihaljn/marching-cubes, https://github.com/nihaljn/marching-cubes, fetched 2026-10-26 (unofficial)
[S9] mwalczyk/marching-cubes, https://github.com/mwalczyk/marching-cubes, fetched 2026-10-26 (unofficial)
[S10] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
[S11] ForeverDavid/marching-cubes-cuda, https://github.com/ForeverDavid/marching-cubes-cuda, fetched 2026-10-26 (unofficial)
[S12] HeartofTheForce/Isosurface, https://github.com/HeartofTheForce/Isosurface, fetched 2026-10-26 (unofficial)
[S13] Marching Cubes algorithm, https://github.com/thejasonfisher/marchingCubes/blob/master/MarchingCubes.cs, fetched 2026-10-30 (unofficial)
[S14] (No) More Marching Cubes, https://doi.org/10.2312/vg/vg07/081-090, fetched 2026-10-26
[S15] Renderer: marching-cubes isosurface mesh (r=mesh, WebGPU), https://github.com/nikolai3d/waterfall/pull/17, fetched 2026-10-27 (unofficial)
[S16] New metric for evaluating the accuracy of marching isosurfacing algorithms, https://doi.org/10.1145/2638404.2638484, fetched 2026-11-05
