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
- A kd-tree is used to find the initial hexahedron [S1]. The boundary faces of the dataset are extracted and decomposed into two triangles each for efficient kd-tree traversal [S1].

**Algorithm Steps:**
1. **Initialization:** Find the initial hexahedron intersected by the ray using the kd-tree [S1]. The kd-tree is built on the decomposed boundary faces (quadrilaterals split into two triangles) [S1].
2. **First Plücker Test:** Let the entry face vertices be $v_0, v_1, v_2, v_3$ and the opposite face vertices be $v_4, v_5, v_6, v_7$ [S1]. Perform a Plücker test on edges $v_4 \to v_5$ and $v_6 \to v_7$ [S1]. This test partitions the possible exit faces into three areas: $A_0, A_1, A_2$ [S1]. If the test result is non-zero, it directly identifies the exit face or narrows it down to one of the three areas [S1].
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
def traverse_hexahedral_mesh(ray_origin, ray_direction, mesh_vertices, mesh_scalars, kd_tree, grid_dims):
    current_idx = kd_tree.find_first_intersected_hex(ray_origin, ray_direction)
    if current_idx is None:
        return []

    visited = []
    while current_idx is not None:
        verts = get_hexahedron_vertices(current_idx, mesh_vertices, grid_dims)
        
        # First Plücker test: edges v4->v5 and v6->v7
        sign1 = plucker_test(ray_origin, ray_direction, verts[4], verts[5], verts[6], verts[7])
        
        exit_face = None
        if sign1 != 0:
            exit_face = determine_face_from_first_test(sign1, verts)
        else:
            area = determine_area(sign1, verts)
            if area == 'A0':
                sign2 = plucker_test(ray_origin, ray_direction, verts[2], verts[6], verts[3], verts[7])
            elif area == 'A1':
                sign2 = plucker_test(ray_origin, ray_direction, verts[4], verts[6], verts[5], verts[7])
            elif area == 'A2':
                sign2 = plucker_test(ray_origin, ray_direction, verts[0], verts[4], verts[1], verts[5])
            exit_face = determine_face_from_second_test(sign2, area, verts)
        
        intersection_point = compute_intersection(ray_origin, ray_direction, exit_face, verts)
        tri1, tri2 = decompose_face(exit_face, verts)
        u, v_param = compute_barycentric_coords(intersection_point, tri1, tri2)
        scalar_value = interpolate_scalar(u, v_param, exit_face, verts, mesh_scalars)
        
        visited.append({
            'hex': current_idx,
            'exit_point': intersection_point,
            'scalar': scalar_value,
            'param_coords': (u, v_param)
        })
        
        current_idx = get_next_hexahedron(current_idx, exit_face, grid_dims)
        if current_idx is None:
            break
            
    return visited

def get_hexahedron_vertices(idx, vertices, dims):
    # Returns 8 vertices for the hexahedron at grid index idx [G]
    x, y, z = idx
    return [
        vertices[x, y, z], vertices[x+1, y, z], vertices[x+1, y+1, z], vertices[x, y+1, z],
        vertices[x, y, z+1], vertices[x+1, y, z+1], vertices[x+1, y+1, z+1], vertices[x, y+1, z+1]
    ]

def plucker_test(o, d, p1, p2, p3, p4):
    ray_pl = compute_plucker(o, d)
    edge1_pl = compute_plucker(p1, p2)
    edge2_pl = compute_plucker(p3, p4)
    val = inner_product(ray_pl, edge1_pl) + inner_product(ray_pl, edge2_pl)
    return sign(val)

def compute_plucker(p1, p2):
    # Plücker coordinates: (L, M) where L = p1 x p2, M = p1 + p2
    L = cross(p1, p2)
    M = p1 + p2
    return (L, M)

def inner_product(pl1, pl2):
    L1, M1 = pl1
    L2, M2 = pl2
    return dot(L1, M2) + dot(L2, M1)

def sign(value):
    return 1 if value > 0 else (-1 if value < 0 else 0)

def determine_face_from_first_test(sign1, verts):
    # Maps first test sign to a specific exit face or area [G]
    # Exact mapping depends on vertex winding and Plücker sign convention [G]
    return None

def determine_area(sign1, verts):
    # Maps first test sign to area A0, A1, or A2 [G]
    return 'A0'

def determine_face_from_second_test(sign2, area, verts):
    # Maps second test sign to the correct exit face within the area [G]
    return None

def compute_intersection(o, d, face_idx, verts):
    # Computes ray-plane intersection for the exit face [G]
    pass

def decompose_face(face_idx, verts):
    # Splits quadrilateral face into two triangles [G]
    return [], []

def compute_barycentric_coords(point, tri1, tri2):
    # Computes (u, v) parametric coordinates on the decomposed triangles [G]
    return 0.0, 0.0

def interpolate_scalar(u, v, face_idx, verts, scalars):
    # Interpolates scalar value using barycentric coordinates [G]
    return 0.0

def get_next_hexahedron(idx, face_idx, dims):
    # Increments or decrements grid indices based on exit face dimension [S1]
    x, y, z = idx
    if face_idx in [0, 1]:
        x += 1 if face_idx == 0 else -1
    elif face_idx in [2, 3]:
        y += 1 if face_idx == 2 else -1
    else:
        z += 1 if face_idx == 4 else -1
    if 0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2]:
        return (x, y, z)
    return None
```

**Parameters:**
- Typical values are not specified as the method is geometric. Performance depends on hardware and mesh resolution [S1].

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
