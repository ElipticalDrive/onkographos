# Hexahedral Mesh Traversal (Bilinear Patch-Extension)

Also called: Bilinear Patch Traversal, Hex-H, Hybrid Hexahedral Traversal

## Overview
Hexahedral Mesh Traversal (Bilinear Patch-Extension), commonly called the hybrid approach (hex-H), traverses curvilinear hexahedral meshes by combining Plücker coordinate tests for exit-face selection with bilinear patch intersection tests for precise entry/exit determination [S1]. It solves the geometric singularities and interpolation discontinuities of pure Plücker-based traversal (hex-P) by reusing the parametric coordinates $(u, v)$ naturally derived from bilinear patch intersections, thereby eliminating the need for redundant Plücker tests during scalar interpolation [S1]. Unlike its sibling [Hexahedral Mesh Traversal (Plücker Space)](1889-hexahedral-mesh-traversal-pl-cker-space.md), which requires face decomposition into triangles for interpolation, this method leverages the bilinear surface definition to maintain continuity, trading a 15% reduction in raw traversal speed for a 25% average gain in overall rendering performance [S1].

## How it works
The method operates on a hexahedral cell defined by eight vertices $v_0$ through $v_7$ [G]. The traversal determines the exit face and computes intersection points using a hybrid of geometric tests and parametric surface evaluation [S1].

**Inputs:**
- Ray origin $O$ and direction $D$ [G].
- Hexahedron vertices $v_0, \dots, v_7$ in physical space [S1].

**Outputs:**
- Entry point $P_{in}$ and exit point $P_{out}$ on the hexahedron surface [S1].
- Parametric coordinates $(u_{in}, v_{in})$ and $(u_{out}, v_{out})$ for interpolation [S1].
- Boolean flag indicating if the ray intersects the cell [G].

**Data Structures:**
- **Plücker Coordinates:** Represented as a 6-tuple $(L_{01}, L_{02}, L_{03}, L_{23}, L_{31}, L_{12})$ for each directed edge, derived from two 3D points using the cross product and difference [G].
- **Bilinear Patch:** Defined by four corner vertices $v_0, v_1, v_2, v_3$ [G]. A point on the patch is given by $P(u, v) = (1-u)(1-v)v_0 + u(1-v)v_1 + uv v_3 + (1-u)v v_2$ (assuming standard ordering) [G].

**Steps:**

1. **Initial Face Selection via Plücker Tests:**
   Compute the Plücker values for the lines $v_4 \to v_5$, $v_6 \to v_7$, and the ray $O \to D$ [S1]. These values determine three signed areas $A_0, A_1, A_2$ [S1]. These areas identify the three candidate exit faces among the possible exits [S1].

2. **Bilinear Patch Intersection Test:**
   For each of the three candidate exit faces identified in Step 1, perform a bilinear patch intersection test [S1]. Solve for parametric coordinates $(u, v)$ where the ray intersects the bilinear surface defined by the face vertices [G]. Check all three candidate faces and stop as soon as a patch is hit, i.e., when parametric coordinates $(u, v) \in [0, 1]^2$ [S1]. Note that bilinear patches are generally not flat, which can introduce holes in the hexahedron representation because the implicit edge representation depends on all four face vertices, unlike Plücker coordinates which depend solely on two edge points [S1].

3. **Numerical Consistency Check:**
   If the bilinear patch test fails or yields inconsistent results due to insufficient floating-point accuracy (a data-dependent issue related to the geometric average unit of the cells), perform two additional Plücker tests equivalent to the second step of the pure Plücker method to resolve the exit face [S1]. This fallback is rare in tested models [S1].

4. **Intersection Point Computation:**
   Once the exit face and valid $(u, v)$ are determined, compute the exit point $P_{out}$ using the bilinear interpolation formula with the found $(u, v)$ [S1]. The entry point $P_{in}$ is computed similarly using the parametric coordinates from the entry face, which are also known from the traversal logic or previous step [S1].

5. **Scalar Interpolation:**
   Use the known parametric coordinates $(u, v)$ from the bilinear patch test to compute interpolated scalar values at $P_{in}$ and $P_{out}$ [S1]. This avoids discontinuities that would arise from re-computing parameters via Plücker tests [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_hexahedral_hybrid(ray_origin, ray_dir, hex_vertices):
    """
    ray_origin: 3D vector
    ray_dir: 3D vector
    hex_vertices: list of 8 3D vectors [v0, ..., v7]
    Returns: (entry_point, exit_point, entry_uv, exit_uv) or None
    """
    # Step 1: Plücker-based face selection
    plucker_edge1 = compute_plucker(hex_vertices[4], hex_vertices[5])
    plucker_edge2 = compute_plucker(hex_vertices[6], hex_vertices[7])
    plucker_ray = compute_plucker(ray_origin, ray_origin + ray_dir)
    candidate_faces = get_candidate_faces(plucker_edge1, plucker_edge2, plucker_ray)
    entry_uv = None
    entry_point = None
    # Step 2: Check candidates with bilinear patch test
    for face in candidate_faces:
        u, v = solve_bilinear_intersection(ray_origin, ray_dir, face.vertices)
        if u is not None and 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            exit_point = bilinear_interpolate(face.vertices, u, v)
            exit_uv = (u, v)
            return entry_point, exit_point, entry_uv, exit_uv
    # Step 3: Fallback for numerical inconsistencies
    fallback_face = pure_plucker_exit_face(ray_origin, ray_dir, hex_vertices)
    if fallback_face:
        exit_point = intersect_face_with_ray(ray_origin, ray_dir, fallback_face)
        return entry_point, exit_point, entry_uv, None
    return None

def compute_plucker(p1, p2):
    """Computes Plücker coordinates for line p1->p2: (p1×p2, p1-p2) [G]."""
    cross_prod = (p1.y*p2.z - p1.z*p2.y, p1.z*p2.x - p1.x*p2.z, p1.x*p2.y - p1.y*p2.x)
    diff = (p1.x - p2.x, p1.y - p2.y, p1.z - p2.z)
    return cross_prod + diff

def get_candidate_faces(plucker_e1, plucker_e2, plucker_ray):
    """Returns list of 3 face indices based on signs of areas A0, A1, A2 [G]."""
    # Implementation depends on specific face indexing convention [G]
    return [0, 1, 2]

def solve_bilinear_intersection(origin, direction, vertices):
    """
    Solves for u, v in: origin + t*direction = (1-u)(1-v)v0 + u(1-v)v1 + uv v3 + (1-u)v v2
    Returns (u, v) or None if no solution in [0,1]x[0,1] [G].
    """
    # Standard algebraic solution for ray-bilinear patch intersection [G]
    # Expands to a quadratic system in t, u, v. Solved via elimination or Newton-Raphson.
    # Returns (u, v) if valid, else None.
    pass

def bilinear_interpolate(vertices, u, v):
    """Computes point on bilinear patch given u, v [G]."""
    v0, v1, v2, v3 = vertices
    return (1-u)*(1-v)*v0 + u*(1-v)*v1 + u*v*v3 + (1-u)*v*v2

def pure_plucker_exit_face(ray_origin, ray_dir, hex_vertices):
    """Fallback face selection using pure Plücker tests [S1]."""
    pass

def intersect_face_with_ray(ray_origin, ray_dir, face):
    """Computes intersection point on a face using fallback logic [S1]."""
    pass
```

**Parameters:**
- Floating-point precision: Single or double precision. Inconsistencies due to insufficient accuracy are data-dependent [S1].

**Edge Cases and Pitfalls:**
- **Non-flat Faces:** Bilinear patches are not planar, which creates implicit holes in the hexahedron because edges depend on all four vertices, unlike Plücker coordinates which depend on two [S1]. This can cause traversal errors if not handled by the hybrid fallback [S1].
- **Numerical Instability:** Insufficient floating-point accuracy can lead to incorrect face selection, requiring the hybrid method's fallback to pure Plücker tests to resolve the exit face [S1].

## Subtopics

### Hexahedral Normal Calculation
A method to calculate normals for hexahedral meshes using trilinear interpolation of vertex normals, converted from computational space to physical space via the Jacobian matrix [S1]. It reuses the parametric coordinates $(u, v)$ from the bilinear patch test to interpolate a vector at the entry and exit faces, then performs a linear interpolation between these vectors based on their distance to the isosurface [S1]. To compute vertex normals, it assumes unit-length normals in computational space and converts them to physical space using the Jacobian matrix $J_{ij}$ [S1]. The Jacobian is approximated for a grid node $n$ using central differences: $J_{ij} = \frac{1}{2} \left( \frac{x_i(n)-x_i(n-1)}{\tilde{\rho}_j(n)-\tilde{\rho}_j(n+1)} + \frac{x_i(n+1)-x_i(n)}{\tilde{\rho}_j(n+1)-\tilde{\rho}_j(n)} \right)$ [S1]. The physical normal $N_p$ is derived from the computational normal $N_c$ via a linear combination of the three vectors in physical space corresponding to the basis vectors [S1].

### Hierarchical Ray Filtering for Hexahedral Meshes
A pre-intersection filtering system that discards ray/surface pairs with no spatial extent overlap to accelerate ray tracing through 3D hexahedral meshes [S2, unofficial]. It applies spatial extent tests at three levels: entire domain, single cell, and one cell plane facet [S2, unofficial]. The system identifies the independent component of the ray (the [x, y, or z] component spanning the greatest extent) [S2, unofficial]. If the ray and object overlap in this component, the two dependent ray components are trimmed to the overlap extent [S2, unofficial]. Intersections are only possible if the ray extent along each trimmed, dependent component overlaps the respective object extents [S2, unofficial].

## Operating characteristics
- **Performance:** Raw traversal performance is 15% lower compared to the pure Plücker traverser (hex-P) [S1]. However, overall rendering performance gains 25% on average due to saved time in interpolation, as parametric coordinates are already known [S1].
- **Throughput:** The hybrid algorithm processes up to 4.5 million hexahedra per second on a Dual-core Opteron 2 GHz system [S1].
- **Quality:** Delivers better quality than the pure Plücker approach (hex-P) for hexahedral meshes, primarily by avoiding discontinuities in scalar interpolation [S1].
- **Strengths:** Robust handling of curvilinear grids; avoids singularities; efficient interpolation [S1].
- **Limitations:** Slightly slower raw traversal; potential for numerical inconsistencies requiring fallback; bilinear patch non-planarity can cause geometric holes [S1].
- **When to use:** Recommended for rendering hexahedral meshes on a ray tracing basis, especially when quality and interpolation speed are prioritized over raw traversal speed [S1].
- **When not to use:** If the mesh is strictly linear (planar faces) and Plücker coordinates are sufficient, or if hardware lacks the precision to handle the bilinear patch tests reliably without frequent fallbacks [S1].

## Background
The method was introduced in the context of fast ray traversal for direct volume rendering of tetrahedral and hexahedral meshes [S1]. It builds on the pure Plücker-based traversal (hex-P) but addresses its limitations regarding singularities and discontinuities in curvilinear data sets [S1]. The bilinear patch intersection implementation referenced is based on the work of Ramsey et al. [S1]. The normal calculation method adapts a technique suggested by Frühauf [S1]. The hierarchical filtering approach is described in a separate context for the HADES project [S2, unofficial].

## Sources
[S1] Fast Ray Traversal of Tetrahedral and Hexahedral Meshes for Direct Volume Rendering, https://doi.org/10.2312/vissym/eurovis06/235-242, fetched 2026-10-24
[S2] Ray tracing through a hexahedral mesh in HADES, https://digital.library.unt.edu/ark:/67531/metadc1413331/?q=segment tracing, fetched 2026-10-29 (unofficial)
