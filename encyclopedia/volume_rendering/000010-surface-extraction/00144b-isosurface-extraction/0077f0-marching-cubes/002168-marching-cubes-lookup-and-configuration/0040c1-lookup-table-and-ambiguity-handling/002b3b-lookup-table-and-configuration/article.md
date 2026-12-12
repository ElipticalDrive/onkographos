# Lookup Table and Configuration

Also called: Marching Cubes Lookup Tables, MC LUTs

## Overview
This family provides the static data structures and configuration logic required to map the 256 binary sign configurations of a voxel's corners to specific triangle connectivity patterns [G]. It solves the problem of determining which edges are intersected by the isosurface and how to connect those intersection points into triangles without runtime branching logic for topology [G]. Unlike sibling methods that use symmetry mapping [Symmetry Mapping](869-symmetry-mapping.md) to reduce table size or dynamic topology tests [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md) to resolve ambiguities, the standard LUT relies on a fixed, static configuration for all 256 cases, prioritizing O(1) lookup speed and hardware friendliness over topological correctness in degenerate cases [G].

## Shared principles
The family relies on two precomputed data structures derived from the 256 possible binary configurations of a voxel's eight corner signs relative to an isovalue [G].

1.  **Edge Intersection Table (`edgeTable`)**: An array of 256 integers (or shorts) [G]. Each entry is a 12-bit bitmask. Bit $k$ ($0 \le k \le 11$) is set to 1 if the isosurface intersects the $k$-th edge of the cube, and 0 otherwise [G]. The standard edge numbering convention is:
    *   Bottom face ($z=0$): $e_0=(0,1), e_1=(1,2), e_2=(2,3), e_3=(3,0)$ [G]
    *   Top face ($z=1$): $e_4=(4,5), e_5=(5,6), e_6=(6,7), e_7=(7,4)$ [G]
    *   Vertical edges: $e_8=(0,4), e_9=(1,5), e_{10}=(2,6), e_{11}=(3,7)$ [G]

2.  **Triangle Connection Table (`triangleTable`)**: A 2D array of size $256 \times 16$ [G].
    *   Rows are indexed by the case index $C \in [0, 255]$ [G].
    *   Columns store integer indices. Indices $0–11$ refer to the 12 cube edges [G].
    *   Indices are grouped in triplets $(a, b, c)$ to form triangles [G].
    *   The sequence is terminated by the value `-1` [G].
    *   The maximum number of triangles per voxel is 5, requiring 15 indices plus 1 terminator [G].

**Case Index Calculation**: For each voxel, the 8-bit case index $C$ is determined by the scalar field values $V$ at the 8 vertices $v_i$ ($i=0..7$) [G]. If $V(v_i) < I$ (or $> I$, depending on convention), bit $i$ of $C$ is set to 1; otherwise 0 [G]. The bit assignment must strictly match the vertex ordering assumed by the LUT generation [G].

**Ambiguity**: Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous (the isosurface passes through the cube center) [G]. The standard LUT uses a fixed triangulation for these, which can cause cracks or holes if adjacent voxels resolve the ambiguity differently [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_voxel(v_positions, v_values, isovalue, edge_table, triangle_table):
    """
    Processes a single voxel to extract isosurface triangles.
    v_positions: list of 8 3D coordinates (v0..v7).
    v_values: list of 8 scalar field values at v0..v7.
    isovalue: threshold I.
    edge_table: static 256-entry array of 12-bit bitmasks.
    triangle_table: static 256x16 array of edge indices.
    Returns: list of tuples, each tuple is (p1, p2, p3) 3D coordinates.
    """
    # 1. Compute case index
    case_index = 0
    for i in range(8):
        if v_values[i] < isovalue:
            case_index |= (1 << i)
            
    # 2. Identify intersected edges and compute intersection points
    edge_intersections = [None] * 12
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    edge_mask = edge_table[case_index]
    
    for e_idx in range(12):
        if (edge_mask >> e_idx) & 1:
            v0_idx, v1_idx = edges[e_idx]
            v0, v1 = v_positions[v0_idx], v_positions[v1_idx]
            val0, val1 = v_values[v0_idx], v_values[v1_idx]
            
            # Linear interpolation
            if abs(val1 - val0) < 1e-9:
                t = 0.5
            else:
                t = (isovalue - val0) / (val1 - val0)
            edge_intersections[e_idx] = (
                v0[0] + t * (v1[0] - v0[0]),
                v0[1] + t * (v1[1] - v0[1]),
                v0[2] + t * (v1[2] - v0[2])
            )
            
    # 3. Extract triangles from lookup table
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
```

## Subtopics

### [Symmetry Mapping](869-symmetry-mapping.md)
Reduces the 256 configurations to 23 canonical base cases using rotation indices, trading memory for runtime rotation calculations. Chosen when memory is constrained and rotation overhead is acceptable.

### [Marching Cubes Lookup Table](4800-marching-cubes-lookup-table.md)
The standard static $256 \times 16$ table providing O(1) lookup for all cases, including ambiguous ones. Chosen for maximum speed and hardware friendliness.

### [Watt & Watt Marching Cubes](7787-watt-watt-marching-cubes.md)
Optimizes the standard LUT with vertex deduplication, modified ambiguity handling, and I/O buffering for large datasets. Chosen for out-of-core rendering and reducing redundant vertex computation.

### [Improved Marching Cubes Algorithm](9090-improved-marching-cubes-algorithm.md)
Expands the configuration set to 24 cases and uses tunable interpolation to improve efficiency and reduce voids. Chosen when topological correctness in degenerate cases and adjustable smoothness are prioritized.

### Patch Boundary Detection
*   **Definition**: A process to detect patch boundaries as groups of rings of linear contours on cell faces for automatic construction of look-up tables [S1].
*   **Steps**:
    1.  Construct a single ring using face-tracing: starting from a cell edge with a sign change, facing the positive end, look for the next edge with a sign change by turning counter-clockwise on the face boundary [S1].
    2.  Repeat the search process until it returns to the starting edge, forming a closed ring [S1].
    3.  Orient the linear contour on the cell face so that the negative region on that face lies to its left when looking from outside [S1].
    4.  Group rings constructed around the same edge-connected component of positive corners to form the boundary of a single patch [S1].

### Bloomenthal Polygonization
*   **Definition**: A fast polygonizer for algebraic surfaces based on a generalization of marching cubes [S2, unofficial].

## Background
The standard Marching Cubes lookup tables were introduced by William E. Lorensen and Harvey E. Cline in their 1987 paper "Marching Cubes: A High Resolution 3D Surface Construction Algorithm" [G]. The tables map the 256 possible sign configurations to triangle connectivity patterns [G]. The automatic construction of lookup tables using patch boundary detection was described by Jutao et al. [S1].

## Sources
[S1] Convex contouring of volumetric data, https://doi.org/10.1007/s00371-003-0216-0, fetched 2026-10-28
[S2] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
