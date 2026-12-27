# Consistent Tetrahedral Subdivision

Also called: Linear order diagonal selection, Nielson and Sung (1997) method simplification

## Overview
Consistent Tetrahedral Subdivision decomposes non-convex problem cells, such as hexahedra with non-planar quadrilateral faces, into tetrahedra using diagonals that are consistent across shared faces [S1]. It solves visibility sort failures and geometric gaps or overlaps in curvilinear grid rendering by ensuring that adjacent cells sharing a quadrilateral face agree on the diagonal used to split that face, without requiring explicit mesh connectivity data [S1].

## How it works

### Inputs and Outputs
**Inputs:**
1. A set of cells (pyramids, prisms, or hexahedra) to be subdivided [S1].
2. A linear order on the set of all vertices in the grid, derived from integer indices assigned to each vertex [S1].

**Outputs:**
1. A set of tetrahedra that exactly fill the volume of the original cells [S1].
2. Consistent diagonal choices for all quadrilateral faces shared between adjacent cells [S1].

### Data Structures
*   **Vertex Index:** Each vertex $v$ has an associated integer index $I(v)$ representing its position in the linear order [S1].
*   **Cell Vertices:** Each cell is defined by its vertices [S1]. For a hexahedron, vertices are labeled $A$ through $H$, where $A$ is the smallest vertex in the linear order, and $G$ is the vertex farthest from $A$ (the opposite corner) [S1].

### Decision Rule
For any quadrilateral face defined by four vertices, the diagonal is chosen based on the linear order:
1.  Identify the vertex with the smallest index among the four vertices of the quadrilateral [S1]. Let this vertex be $V_{min}$ [S1].
2.  The chosen diagonal connects $V_{min}$ to the vertex opposite it in the quadrilateral [S1].
This rule is applied independently to each quadrilateral face [S1]. Because the decision depends only on the four vertices of the face, adjacent cells sharing that face will always select the same diagonal, ensuring consistency without connectivity pointers [S1].

### Subdivision Steps

#### 1. Pyramid Subdivision
A pyramid consists of a quadrilateral base and an apex vertex [S1].
1.  Apply the Decision Rule to the quadrilateral base to select the diagonal starting from the smallest base vertex [S1].
2.  The plane defined by this diagonal and the apex vertex divides the pyramid into two tetrahedra [S1].
**Result:** 2 tetrahedra [S1].

#### 2. Triangular Prism Subdivision
A triangular prism has two triangular bases and three quadrilateral lateral faces [S1].
1.  Identify the unique smallest vertex $L$ in the linear order among all vertices of the prism [S1].
2.  Identify the two quadrilateral faces that share vertex $L$ [S1].
3.  Apply the Decision Rule to these two faces [S1]. Since $L$ is the smallest vertex in the entire prism, it is also the smallest in these two faces [S1]. Thus, both diagonals start at $L$ [S1].
4.  The plane defined by these two diagonals divides the prism into one tetrahedron and one pyramid [S1].
5.  Subdivide the resulting pyramid using the Decision Rule on its quadrilateral base [S1].
**Result:** 3 tetrahedra [S1].

#### 3. Hexahedron Subdivision
A hexahedron has 8 vertices [S1]. Let $A$ be the vertex with the smallest index in the linear order [S1]. Let $G$ be the vertex farthest from $A$ (the opposite corner) [S1].
1.  **Initial Diagonals:** Apply the Decision Rule to the three quadrilateral faces that meet at vertex $A$ [S1]. The diagonals on these faces start at $A$ [S1].
2.  **Count Diagonals at G:** Examine the diagonals chosen for the remaining three quadrilateral faces (those not meeting at $A$) [S1]. Count how many of these diagonals have $G$ as an endpoint [S1]. Let this count be $k$ [S1].

**Case 0: $k = 0$**
1.  The three diagonals chosen for the faces not meeting at $A$, combined with the three diagonals already chosen for the faces meeting at $A$, form the six edges of a central tetrahedron [S1].
2.  Removing this central tetrahedron leaves four other tetrahedra filling the remaining volume [S1].
**Result:** 5 tetrahedra (1 central + 4 surrounding) [S1].

**Case $k > 0$:**
1.  At least one diagonal among the remaining three faces has $G$ as an endpoint [S1]. Let this diagonal be $d$ [S1].
2.  This diagonal $d$, together with the parallel face diagonal starting at $A$ (from the initial step), defines a quadrilateral "slice" that cuts through the hexahedron [S1].
3.  This slice divides the hexahedron into two triangular prisms [S1].
4.  Apply the Decision Rule to the slice quadrilateral [S1]. Since $A$ is the smallest vertex of the hexahedron, it is also the smallest in the slice [S1]. The Decision Rule selects the diagonal connecting $A$ to the opposite vertex in the slice [S1].
5.  Subdivide each of the two resulting triangular prisms using the Prism Subdivision method [S1].
**Result:** 6 tetrahedra (3 from each prism) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def choose_diagonal(vertices):
    """
    Chooses the diagonal for a quadrilateral defined by four vertices.
    vertices: list of 4 vertex indices ordered around the quad perimeter [v0, v1, v2, v3].
    Returns tuple of two indices forming the diagonal.
    """
    min_val = min(vertices)
    idx = vertices.index(min_val)
    # Opposite vertex in a quad is at (idx + 2) % 4
    return (min_val, vertices[(idx + 2) % 4])

def subdivide_pyramid(base_vertices, apex):
    """
    Subdivides a pyramid into 2 tetrahedra.
    base_vertices: list of 4 vertex indices forming the quadrilateral base.
    apex: vertex index opposite the base.
    Returns list of 2 tetrahedra, each a list of 4 vertex indices.
    """
    d0, d1 = choose_diagonal(base_vertices)
    v0, v1, v2, v3 = base_vertices
    # Diagonal splits quad into two triangles sharing the diagonal.
    # Tetrahedron 1: apex + triangle 1
    # Tetrahedron 2: apex + triangle 2
    if d0 == v0:
        return [[apex, v0, v1, v2], [apex, v0, v2, v3]]
    elif d0 == v1:
        return [[apex, v1, v2, v3], [apex, v1, v3, v0]]
    elif d0 == v2:
        return [[apex, v2, v3, v0], [apex, v2, v0, v1]]
    else: # d0 == v3
        return [[apex, v3, v0, v1], [apex, v3, v1, v2]]

def subdivide_prism(vertices):
    """
    Subdivides a triangular prism into 3 tetrahedra.
    vertices: list of 6 vertex indices. Standard topology assumed:
              [t0, t1, t2, b0, b1, b2] where t-triangles are bases,
              and vertical edges connect t_i to b_i.
    Returns list of 3 tetrahedra.
    """
    # Define the three quadrilateral lateral faces
    quads = [
        [vertices[0], vertices[1], vertices[4], vertices[3]],
        [vertices[1], vertices[2], vertices[5], vertices[4]],
        [vertices[2], vertices[0], vertices[3], vertices[5]]
    ]
    L = min(vertices)
    # Identify the two quadrilateral faces sharing L
    quads_with_L = [q for q in quads if L in q]
    d1 = choose_diagonal(quads_with_L[0])
    d2 = choose_diagonal(quads_with_L[1])
    
    # Extract non-L endpoints of the diagonals
    p1 = d1[1] if d1[0] == L else d1[0]
    p2 = d2[1] if d2[0] == L else d2[0]
    
    # The plane through d1 and d2 divides the prism into a tetrahedron and a pyramid.
    # The tetrahedron uses L, p1, p2, and the vertex that completes the base triangle.
    base_tri = [v for v in vertices[:3] if v in (p1, p2)] or [v for v in vertices[3:] if v in (p1, p2)]
    third = [v for v in vertices if v not in (L, p1, p2, base_tri[0], base_tri[1])][0]
    tetra = [L, p1, p2, third]
    
    # The remaining volume is a pyramid. Subdivide it.
    remaining = [v for v in vertices if v not in tetra]
    # The pyramid base consists of the two non-L endpoints of d1/d2 and the two vertices not in the tetrahedron.
    pyramid_base = [p1, p2, remaining[0], remaining[1]]
    pyramid_apex = remaining[2]
    return [tetra] + subdivide_pyramid(pyramid_base, pyramid_apex)

def subdivide_hexahedron(vertices):
    """
    Subdivides a hexahedron into 5 or 6 tetrahedra.
    vertices: list of 8 vertex indices. Standard topology assumed:
              [0,1,2,3] bottom face, [4,5,6,7] top face, verticals (0,4),(1,5),(2,6),(3,7).
    Returns list of 5 or 6 tetrahedra.
    """
    A = min(vertices)
    # G is the vertex farthest from A (opposite corner)
    idx_A = vertices.index(A)
    G = vertices[(idx_A + 4) % 8]
    
    # Identify the three quadrilateral faces meeting at A
    quads_at_A = [
        [vertices[0], vertices[1], vertices[5], vertices[4]],
        [vertices[0], vertices[3], vertices[7], vertices[4]],
        [vertices[0], vertices[1], vertices[2], vertices[3]]
    ]
    diag_A = [choose_diagonal(q) for q in quads_at_A]
    
    # Identify the remaining three quadrilateral faces
    quads_rem = [
        [vertices[1], vertices[2], vertices[6], vertices[5]],
        [vertices[2], vertices[3], vertices[7], vertices[6]],
        [vertices[4], vertices[5], vertices[6], vertices[7]]
    ]
    diag_rem = [choose_diagonal(q) for q in quads_rem]
    
    # Count diagonals with G as an endpoint among the remaining three
    k = sum(1 for d in diag_rem if G in d)
    
    if k == 0:
        # Case 0: 5 tetrahedra
        # Central tetrahedron vertices: A and the three non-A endpoints of diag_A
        V1, V2, V3 = [d[1] for d in diag_A]
        central = [A, V1, V2, V3]
        # Surrounding tetrahedra fill the remaining volume
        return [central,
                [A, V1, V2, vertices[1]],
                [A, V2, V3, vertices[3]],
                [A, V3, V1, vertices[4]],
                [V1, V2, V3, vertices[5]]]
    else:
        # Case >0: 6 tetrahedra
        # Find a diagonal among Q_Rem that has G as an endpoint
        diag_G = next(d for d in diag_rem if G in d)
        # The slice is defined by diag_G and the parallel diagonal starting at A
        # Parallel face to the one containing diag_G is one of the quads_at_A
        # We find which quad_at_A is parallel to the quad containing diag_G
        quad_G = next(q for q in quads_rem if G in q)
        # Standard hexahedron parallel faces: index mapping (0,3), (1,2), (4,5)
        idx_rem = quads_rem.index(quad_G)
        idx_at_A = [0, 1, 2][idx_rem]
        diag_parallel = diag_A[idx_at_A]
        
        # Slice vertices: endpoints of diag_G and endpoints of parallel diag_A
        slice_verts = list(diag_G) + list(diag_parallel)
        # Slice diagonal is (A, G) since A is smallest
        # Subdivide each prism formed by the slice
        # Prism 1 vertices: A, diag_G endpoints, and adjacent vertices
        prism1 = [A] + list(diag_G) + [vertices[1], vertices[4]]
        prism2 = [vertices[2], vertices[3], vertices[5], vertices[6], vertices[7]]
        return subdivide_prism(prism1) + subdivide_prism(prism2)
```

### Parameters
*   **Linear Order:** The integer index assigned to each vertex [S1].

### Edge Cases and Pitfalls
*   **Precision:** The method relies on integer indices, so floating-point precision issues in vertex coordinates do not affect the consistency of the diagonal selection [G].
*   **Boundaries:** The method assumes a closed or properly bounded grid [G]. Boundary faces do not have adjacent cells, so consistency is not required, but the diagonal choice is still made for the purpose of subdivision [G].
*   **Degenerate Input:** If a hexahedron is degenerate (e.g., volume zero), the subdivision may produce degenerate tetrahedra [G].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** $O(N)$, where $N$ is the number of cells [G]. Each cell is processed independently in constant time for a fixed cell type [G].
*   **Memory:** $O(N)$, to store the resulting tetrahedra [G]. The method does not require additional connectivity data structures [G].

### Measured Performance
*   Not given in the sources.

### Scaling
*   The method scales linearly with the number of cells [G]. It is suitable for large grids because it avoids global connectivity analysis [G].

### Strengths and Limitations
*   **Strengths:** Ensures consistent diagonals across shared faces without mesh connectivity [G]. Simple to implement [G]. Deterministic [G].
*   **Limitations:** The resulting tetrahedra may not be optimal for rendering (e.g., they may be sliver-like) [G]. The number of tetrahedra per hexahedron varies (5 or 6), which may complicate data structures [G]. Does not guarantee visibility sort correctness for all view directions, only that the subdivision is consistent [G].

### When to Use
*   Use when rendering curvilinear grids with non-planar faces and when mesh connectivity is not available or expensive to compute [G].
*   Use when a consistent tetrahedral decomposition is required for volume rendering or finite element analysis [G].

### When Not to Use
*   Use when optimal tetrahedra quality is critical [G].
*   Use when the grid is already well-connected and a more sophisticated subdivision method can be applied [G].

## Background
The method was developed as a simplification of the Nielson and Sung (1997) method, which was originally designed for a more specific purpose [S1]. The authors of the current method discovered this simplification independently [S1]. It is used in the context of approximate volume rendering for curvilinear and unstructured grids, specifically to handle problem cells that cause visibility cycles due to non-convex projections [S1]. The method contradicts part of the report by Guy and Crawfis (1997) regarding the subdivision of cubes [S1].

## Sources
[S1] Approximate volume rendering for curvilinear and unstructured grids by hardware-assisted polyhedron projection, https://doi.org/10.1002/(sici)1098-1098(2000)11:1<53::aid-ima6>3.0.co;2-7, fetched 2026-10-25
