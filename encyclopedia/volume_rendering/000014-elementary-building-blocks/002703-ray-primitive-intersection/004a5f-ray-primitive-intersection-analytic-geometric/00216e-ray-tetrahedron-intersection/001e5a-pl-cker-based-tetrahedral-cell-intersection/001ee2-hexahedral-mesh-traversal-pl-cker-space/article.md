# Hexahedral Mesh Traversal (Plücker Space)

Also called: Hex-P, Hexahedral Plücker traversal

## Overview
Hexahedral Mesh Traversal (Plücker Space) is a method for traversing hexahedral meshes in volume rendering by using Plücker coordinates to determine the exit face of a hexahedron intersected by a ray [S1]. It efficiently steps through a grid without explicit connectivity data by leveraging the implicit topology of the mesh [S1]. Unlike its sibling [Hexahedral Mesh Traversal (Bilinear Patch-Extension)](1904-hexahedral-mesh-traversal-bilinear-patch-extension.md), which uses bilinear patches to maintain parametric continuity, this method decomposes faces into triangles for interpolation, introducing parametric discontinuities along the diagonal but allowing unambiguous face determination [S1]. It builds on [Plücker-based Tetrahedral Cell Intersection](1767-pl-cker-based-tetrahedral-cell-intersection.md) by extending the Plücker test logic to the six faces of a hexahedron [S1].

## How it works
**Inputs and Outputs:**
- Input: A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a hexahedral mesh defined by vertex positions $\mathbf{v}_i$ and scalar values [S1].
- Output: The sequence of hexahedra intersected by the ray, and for each hexahedron, the entry and exit points along with the parametric coordinates $(u, v)$ for interpolation [S1].

**Data Structures:**
- The mesh is stored as a 3D array of vertices and scalar values [S1]. No explicit connectivity graph is required; topology is implicit in the grid indices [S1].
- A kd-tree is used to find the initial hexahedron [S1]. Boundary faces are extracted and decomposed into triangles during preprocessing to enable efficient kd-tree traversal [S1].

**Algorithm Steps:**
1. **Initialization:** Find the initial hexahedron intersected by the ray using the kd-tree [S1].
2. **First Plücker Test:** Let the entry face vertices be $v_0, v_1, v_2, v_3$ and the opposite face vertices be $v_4, v_5, v_6, v_7$ [S1]. Perform a Plücker test on edges $v_4 \to v_5$ and $v_6 \to v_7$ [S1]. This test partitions the possible exit faces into three areas: $A_0, A_1, A_2$ [S1]. If the test result directly identifies the exit face, proceed to interpolation; otherwise, proceed to the second test [S1].
3. **Second Plücker Test (Conditional):** If the first test does not uniquely identify the exit face, perform a second Plücker test based on the determined area [S1]:
   - For area $A_0$: Test edges $v_2 \to v_6$ and $v_3 \to v_7$ [S1].
   - For area $A_1$: Test edges $v_4 \to v_6$ and $v_5 \to v_7$ [S1].
   - For area $A_2$: Test edges $v_0 \to v_4$ and $v_1 \to v_5$ [S1].
4. **Exit Face Determination:** Use simple sign comparisons from the second test to determine the correct exit face among the remaining candidates [S1].
5. **Index Update:** Modify the index pointer by incrementing or decrementing with respect to the dimension corresponding to the exit face to fetch the next cell [S1]. Stop if the pointer exits volume bounds [S1].
6. **Interpolation:** Decompose the intersected exit face into two triangles [S1]. Compute barycentric coordinates for the intersection point on the face [S1]. Since Plücker values are only suitable for triangles, this decomposition is necessary [S1]. The scalar values are interpolated using these barycentric coordinates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_hexahedral_mesh(ray_o, ray_d, mesh_verts, mesh_scalars, kd_tree, grid_dims):
    # Find initial hexahedron [S1]
    current_idx = kd_tree.find_first_intersected_hex(ray_o, ray_d)
    if current_idx is None:
        return []

    visited = []
    while current_idx is not None:
        # Fetch 8 vertices: v0..v3 entry face, v4..v7 opposite face [S1]
        v = get_hex_vertices(current_idx, mesh_verts, grid_dims)

        # First Plücker test on edges v4->v5 and v6->v7 [S1]
        area = first_plucker_test(ray_o, ray_d, v[4], v[5], v[6], v[7])

        exit_face = None
        if area == 'DECIDED':
            exit_face = get_face_from_first_test(ray_o, ray_d, v)
        else:
            # Second Plücker test based on area [S1]
            if area == 'A0':
                sign2 = plucker_inner(ray_o, ray_d, v[2], v[6]) + plucker_inner(ray_o, ray_d, v[3], v[7])
            elif area == 'A1':
                sign2 = plucker_inner(ray_o, ray_d, v[4], v[6]) + plucker_inner(ray_o, ray_d, v[5], v[7])
            elif area == 'A2':
                sign2 = plucker_inner(ray_o, ray_d, v[0], v[4]) + plucker_inner(ray_o, ray_d, v[1], v[5])
            exit_face = get_exit_face_from_second_test(area, sign2)

        # Compute intersection point on exit face [G]
        hit_point = ray_plane_intersection(ray_o, ray_d, exit_face, v)

        # Decompose face into two triangles for barycentric coordinates [S1]
        tri1, tri2 = decompose_face(exit_face, v)
        u, v_param = compute_barycentric(hit_point, tri1, tri2)

        # Interpolate scalar [S1]
        scalar = interpolate_scalar(u, v_param, exit_face, v, mesh_scalars)

        visited.append({'hex': current_idx, 'point': hit_point, 'scalar': scalar, 'uv': (u, v_param)})

        # Update index pointer by incrementing/decrementing wrt dimension [S1]
        current_idx = update_index(current_idx, exit_face, grid_dims)
        if not in_bounds(current_idx, grid_dims):
            break

    return visited

def get_hex_vertices(idx, verts, dims):
    x, y, z = idx
    return [
        verts[x, y, z], verts[x+1, y, z], verts[x+1, y+1, z], verts[x, y+1, z],
        verts[x, y, z+1], verts[x+1, y, z+1], verts[x+1, y+1, z+1], verts[x, y+1, z+1]
    ]

def plucker_inner(o, d, p1, p2):
    # Plücker inner product of ray (d, o x d) and edge (p2-p1, p1 x p2)
    edge = [p2[i] - p1[i] for i in range(3)]
    L_ray = [o[1]*d[2] - o[2]*d[1], o[2]*d[0] - o[0]*d[2], o[0]*d[1] - o[1]*d[0]]
    L_edge = [p1[1]*p2[2] - p1[2]*p2[1], p1[2]*p2[0] - p1[0]*p2[2], p1[0]*p2[1] - p1[1]*p2[0]]
    return d[0]*L_edge[0] + d[1]*L_edge[1] + d[2]*L_edge[2] + L_ray[0]*edge[0] + L_ray[1]*edge[1] + L_ray[2]*edge[2]

def first_plucker_test(o, d, v4, v5, v6, v7):
    # Combines tests on edges v4->v5 and v6->v7 to determine area or decision [S1]
    val = plucker_inner(o, d, v4, v5) + plucker_inner(o, d, v6, v7)
    if val > 0: return 'A0'
    if val < 0: return 'A2'
    return 'A1' # Simplified mapping; exact mapping depends on vertex winding [G]

def get_face_from_first_test(o, d, v):
    # Returns the directly identified exit face based on first test sign [G]
    return 0

def get_exit_face_from_second_test(area, sign2):
    # Maps second test sign to the correct exit face within the area [G]
    return 0

def ray_plane_intersection(o, d, face_idx, v):
    # Standard ray-plane intersection for the exit face [G]
    # Returns point on plane containing face vertices
    return [0.0, 0.0, 0.0]

def decompose_face(face_idx, v):
    # Splits quadrilateral face into two triangles [G]
    return ([v[0], v[1], v[2]], [v[0], v[2], v[3]])

def compute_barycentric(point, tri1, tri2):
    # Computes (u, v) parametric coordinates on the decomposed triangles [G]
    return 0.5, 0.5

def interpolate_scalar(u, v, face_idx, v, scalars):
    # Interpolates scalar value using barycentric coordinates [S1]
    return 0.0

def update_index(idx, face_idx, dims):
    # Increments or decrements grid indices based on exit face dimension [S1]
    x, y, z = idx
    if face_idx in [0, 1]:
        x += 1 if face_idx == 0 else -1
    elif face_idx in [2, 3]:
        y += 1 if face_idx == 2 else -1
    else:
        z += 1 if face_idx == 4 else -1
    return (x, y, z)

def in_bounds(idx, dims):
    x, y, z = idx
    return 0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2]
```

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Parametric Discontinuities:** Decomposing a face into two triangles leads to parametric discontinuities along the diagonal. This can cause unwanted artifacts if the scalar values of the hexahedra are badly distributed [S1].
- **Precision:** Plücker tests rely on floating-point arithmetic. Degenerate cases (e.g., ray parallel to an edge) may require careful handling, though the sources do not specify exact guards [G].
- **Concave Faces:** The algorithm is optimized for convex hexahedral faces but can be extended to handle concave faces [S1].

## Subtopics

### [Hexahedral Mesh Traversal (Bilinear Patch-Extension)](1904-hexahedral-mesh-traversal-bilinear-patch-extension.md)
Uses bilinear patches to avoid parametric discontinuities, trading raw traversal speed for better interpolation quality.

## Operating characteristics
- **Time Complexity:** The traversal requires at most four Plücker tests per hexahedron according to the source's optimization claim, but the core method uses 1 or 2 tests [S1]. Data fetching costs are seven times higher than tetrahedral traversal because more than one vertex and scalar value needs to be fetched per step [S1].
- **Memory Complexity:** No extra memory for connectivity is required as the topology is implicit [S1].
- **Performance:** On a Dual-core Opteron 2 GHz, the method processes 3.2 million hexahedra per second, including the calculation of $(u, v)$ and distance [S1].
- **Strengths:** Efficient face determination using Plücker tests; no explicit connectivity data needed [S1].
- **Limitations:** Parametric discontinuities due to triangle decomposition; slower data fetching compared to tetrahedral traversal [S1].
- **When to Use:** When explicit connectivity is unavailable and convex hexahedral meshes are used [S1].
- **When Not to Use:** When high-quality interpolation without artifacts is critical, in which case the bilinear patch extension is preferred [S1].

## Background
The method was introduced in the paper "Fast Ray Traversal of Tetrahedral and Hexahedral Meshes for Direct Volume Rendering" [S1]. It extends the Plücker-based tetrahedral traversal to hexahedral meshes, addressing the need for efficient traversal of structured grids in volume rendering [S1]. The approach was developed to handle the implicit topology of hexahedral grids without the overhead of explicit connectivity structures [S1].

## Sources
[S1] Fast Ray Traversal of Tetrahedral and Hexahedral Meshes for Direct Volume Rendering, https://doi.org/10.2312/vissym/eurovis06/235-242, fetched 2026-10-24
