# Symmetry Mapping

Also called: MapToBase, RotationAndBaseCase

## Overview
Symmetry Mapping reduces the 256 possible Marching Cubes cube configurations to a smaller set of canonical base cases by exploiting the geometric symmetries of the cube [S1, unofficial]. Instead of storing a full lookup table for all 256 cases, it maps each configuration to one of 23 unique base cases and a rotation index [S1, unofficial]. This simplifies the triangle generation logic by requiring only a small set of base triangle definitions, which are then rotated to match the original cube orientation [S1, unofficial]. It differs from standard lookup tables by trading memory for runtime rotation calculations, and from ambiguity-handling methods by relying on symmetry reduction rather than topological correction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: A configuration index $C \in [0, 255]$ derived from the voxel's corner signs.
*   Output: A base case index $B \in [0, 22]$ and a rotation index $R \in [0, 23]$ [S1, unofficial].

**Data Structures:**
The method uses three precomputed arrays defined in the source [S1, unofficial]:
1.  **`MapToBase`**: An array of 256 structures. Each entry corresponds to a cube configuration index.
    *   Layout: `struct RotationAndBaseCase { int Rot; int BaseCase; }`
    *   `Rot`: The index into the `BaseRotat` array.
    *   `BaseCase`: The index into the `BaseConfig` array.
2.  **`BaseRotat`**: An array of 24 rotation definitions.
    *   Layout: `struct Rotation { int r[8]; }`
    *   `r`: An array of 8 integers representing a vertex permutation [S1, unofficial].
3.  **`BaseConfig`**: An array of 23 base case configurations.
    *   Layout: Each entry defines the triangle connectivity for one of the 23 canonical cases [S1, unofficial].

**Steps:**
1.  **Lookup**: Given the computed case index $C$, access `MapToBase[C]` to retrieve the base case index $B$ and rotation index $R$ [S1, unofficial].
2.  **Retrieve Base Triangles**: Access `BaseConfig[B]` to get the list of triangles defined in the canonical orientation [S1, unofficial].
3.  **Apply Rotation**: Use the rotation information to determine which edges of the cube correspond to the edges of the base case, then generate triangles based on the base case's triangle list [S1, unofficial].
4.  **Generate Output**: Output the rotated triangles.

**Parameters:**
*   Number of unique base cases: 23 [S1, unofficial].
*   Number of rotations: 24 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Ambiguity**: Symmetry mapping alone does not resolve the topological ambiguities in cases 46, 47, 98, 99, 210, 213, 214, 215 [S1, unofficial]. The base cases for these indices must be chosen consistently or handled by a separate ambiguity resolution strategy [S1, unofficial].
*   **Vertex Ordering**: The rotation mapping must be consistent with the vertex numbering convention used to generate the case index [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed data structures (loaded from file or generated)
# MapToBase: list of 256 tuples (rot_index, base_case_index)
# BaseRotat: list of 24 lists, each containing 8 integers (vertex permutation)
# BaseConfig: list of 23 lists, each containing triangle definitions as edge index triplets terminated by -1

def get_symmetry_mapping(case_index):
    """Returns the base case index and rotation index for a given cube configuration."""
    if not (0 <= case_index <= 255):
        raise ValueError("Case index must be in [0, 255]") [G]
    return MapToBase[case_index]

def vertex_to_edge_perm(vertex_perm):
    """Converts a vertex permutation to an edge permutation for the 12 MC edges [G]."""
    edge_to_verts = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    edge_perm = [0] * 12
    for new_e in range(12):
        va, vb = edge_to_verts[new_e]
        for old_e in range(12):
            oa, ob = edge_to_verts[old_e]
            if vertex_perm[oa] == va and vertex_perm[ob] == vb:
                edge_perm[new_e] = old_e
                break
    return edge_perm

def extract_triangles_symmetry(case_index, edge_intersections):
    """Extracts triangles for a voxel using symmetry mapping."""
    rot_index, base_case_index = get_symmetry_mapping(case_index)
    vertex_perm = BaseRotat[rot_index]
    edge_perm = vertex_to_edge_perm(vertex_perm)
    base_triangles = BaseConfig[base_case_index]
    triangles = []
    for tri in base_triangles:
        if tri[0] == -1:
            break
        e1, e2, e3 = tri
        orig_e1 = edge_perm[e1]
        orig_e2 = edge_perm[e2]
        orig_e3 = edge_perm[e3]
        triangles.append((edge_intersections[orig_e1], edge_intersections[orig_e2], edge_intersections[orig_e3]))
    return triangles
```

## Subtopics

### [Simplified Marching Cubes Case Handling](3678-simplified-marching-cubes-case-handling.md)
Simplified Marching Cubes (SMC) Case Handling resolves topological ambiguities in Marching Cubes isosurface extraction by classifying cube configurations based on the count of positive-valued nodes and their axis-aligned sums. It replaces the standard 256-entry lookup table with a deterministic switch on the number of active nodes (`nnodes`), using modular arithmetic on axis sums to dynamically construct triangles or reduce complex cases to unambiguous base states. It is chosen when memory is constrained and deterministic ambiguity resolution is required without external correction passes.

### Manifold Rotation Logic
Auxiliary logic for rotating cube configurations, likely used for generating manifold dual marching cubes tables or handling symmetry [S2, unofficial]. It rotates the corner bits of a configuration [S2, unofficial]. For rotation around the X-axis, the corner bits are extracted and shifted: corners 0 and 1 shift left by 2, corners 2 and 3 shift left by 4, corners 4 and 5 shift right by 4, and corners 6 and 7 shift right by 2 [S2, unofficial]. This is used when symmetry mapping is applied to dual marching cubes or manifold variants.

## Operating characteristics
*   **Memory**: Significantly reduced compared to a full 256-entry triangle table. Requires storage for `MapToBase` (256 entries), `BaseRotat` (24 entries), and `BaseConfig` (23 entries) [S1, unofficial].
*   **Time Complexity**: Lookup is $O(1)$. Rotation application is $O(1)$ (constant number of vertices/triangles) [S1, unofficial].
*   **Strengths**: Reduces code size and lookup table memory. Simplifies the generation of new variants (e.g., manifold) by only needing to define base cases and rotations [S1, unofficial].
*   **Limitations**: Requires careful handling of vertex/edge permutation consistency. Does not inherently resolve topological ambiguities; these must be handled in the base case selection or via additional logic [S1, unofficial].

## Background
Symmetry Mapping was introduced in the context of optimizing Marching Cubes implementations by reducing the number of unique cases to handle [S1, unofficial]. It leverages the 24 rotational symmetries of the cube to map all 256 configurations to a smaller set of canonical forms [S1, unofficial]. The specific implementation details (23 base cases, 24 rotations) are documented in the `3d-model-xray` repository [S1, unofficial].

## Sources
[S1] samsfisher/3d-model-xray, https://github.com/samsfisher/3d-model-xray, fetched 2026-10-27 (unofficial)
[S2] dominikwodniok/dualmc, https://github.com/dominikwodniok/dualmc, fetched 2026-10-26 (unofficial)
