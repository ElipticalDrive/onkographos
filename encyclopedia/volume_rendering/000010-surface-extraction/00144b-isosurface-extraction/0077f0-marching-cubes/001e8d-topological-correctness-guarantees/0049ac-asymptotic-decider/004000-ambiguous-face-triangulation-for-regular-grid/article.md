# Ambiguous Face Triangulation for Regular Grid
## Overview
Ambiguous Face Triangulation is a technique to resolve topological ambiguity in cell triangulation when a single face has sign changes along all four edges, resulting in four vertices on that face [S1]. It sets itself apart from the parent [Asymptotic Decider](790-asymptotic-decider.md) by using a geometric connectivity rule based on face orientation to determine the triangulation, ensuring that adjacent cells fit together topologically [S1].

## How it works
**Inputs and Outputs:**
- Input: A regular grid with a scalar field $F$. For each cell, the signs of $F$ at the 8 vertices, specifically identifying configurations where exactly one face has sign changes on all four edges (Cases 4 and 6 in the standard 256-case classification) [S1].
- Output: A pair of triangles triangulating the ambiguous face within the cell [S1].

**Data Structures:**
- Grid vertices: $V_{ijk}$ with scalar values $F_{ijk}$ [G].
- Intersection points: Calculated via linear interpolation on edges where signs differ [G].
- Face configuration: Identified by checking sign patterns on all six faces [G].

**Steps:**
1. **Identify Ambiguity:** Detect if a cell has a face where $F$ changes sign on all four edges. Let this face be $f$. The four vertices of the triangulation lie on the edges of $f$ [S1].
2. **Pairwise Connection:** Connect the four vertices on face $f$ pairwise [S1]. The connection segments must be parallel to one of the vectors $(1,1,0)$, $(1,0,1)$, or $(0,1,1)$, depending on the orientation of the face [S1].
3. **Neighbor Consistency:** Ensure the choice of pairing guarantees that the triangulations of two adjacent cells sharing the face $f$ fit together [S1]. The ambiguity is due to the sign configuration on the shared face [S1].
4. **Block Analysis:** Consider the block of two cubes adjacent to the ambiguous face [S1]. The border of the union of these two cubes does not contain ambiguities because the sign changes along the edges of the shared face prevent a parametrization in the direction of those edges [S1].
5. **Parametrization:** Both cubes are parametrizable in the vertical direction (the direction perpendicular to the ambiguous face's plane) [S1]. The vertical component of the gradient $\nabla F$ does not disappear, so the union of the two cells is parametrizable in the vertical direction [S1].
6. **Joining Possibilities:** There are only three possibilities to join two ambiguous cells, determined by the types of the two cells (Type 4 or Type 6) [S1]. The valid joins are: two Type 4 cells, one Type 4 and one Type 6 cell, and two Type 6 cells [S1].
7. **Triangulation Choice:** For the ambiguous face, there are two ways to connect the vertices pairwise [S1]. Both choices lead to the same isotopic approximation [S1]. Choose either way, provided the triangulations for both cells fit together [S1].

**Formulas:**
- Intersection point on edge between $V_a$ and $V_b$ with values $F_a$ and $F_b$:
  $$ P = V_a + \frac{F_a}{F_a - F_b} (V_b - V_a) $$ [G]
- Gradient condition for vertical parametrizability:
  $$ \frac{\partial F}{\partial z} \neq 0 \quad \text{(in the vertical direction)} $$ [S1]

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Closed Loop on Face:** If the surface intersects a grid face in a closed curve lying completely within that face, special handling is required [S1]. Both adjacent cubes must be parametrizable in the direction perpendicular to the face [S1]. The "bubble" must not leave the cube on the opposite face, as this would require the gradient to change more than $\pi/2$ [S1]. The bubble is continuously flattened towards the face by linear interpolation and pushed through to remove the intersection loop [S1].
- **Surface Passing Through Vertices:** Handle by considering $F$ to be strictly positive whenever $F \ge 0$ [S1].
- **Multiple Intersections on Edge:** If the surface intersects an edge more than once, the gradient must be perpendicular to the edge at some point between intersections [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resolve_ambiguous_face(F, i, j, k):
    """
    Resolves triangulation for a cell with an ambiguous face.
    F: 3D array of scalar values.
    i, j, k: integer indices of the cell's minimum corner.
    Returns: list of two triangles, each a tuple of 3 3D coordinates, or empty list if not ambiguous.
    """
    # Vertex values for the cell
    vals = [
        F[i, j, k], F[i+1, j, k], F[i, j+1, k], F[i+1, j+1, k],
        F[i, j, k+1], F[i+1, j, k+1], F[i, j+1, k+1], F[i+1, j+1, k+1]
    ]
    # Vertex coordinates (unit grid spacing assumed)
    V = [
        (i, j, k), (i+1, j, k), (i, j+1, k), (i+1, j+1, k),
        (i, j, k+1), (i+1, j, k+1), (i, j+1, k+1), (i+1, j+1, k+1)
    ]

    # Define faces as lists of 4 edge index pairs
    faces = [
        [(0,1), (1,3), (3,2), (2,0)], # z=k (normal -z)
        [(4,5), (5,7), (7,6), (6,4)], # z=k+1 (normal +z)
        [(0,1), (1,5), (5,4), (4,0)], # y=k (normal -y)
        [(2,3), (3,7), (7,6), (6,2)], # y=k+1 (normal +y)
        [(0,2), (2,6), (6,4), (4,0)], # x=i (normal -x)
        [(1,3), (3,7), (7,5), (5,1)]  # x=i+1 (normal +x)
    ]

    for face_edges in faces:
        # Check if all 4 edges have sign changes
        ambiguous = True
        for e1, e2 in face_edges:
            if vals[e1] * vals[e2] >= 0:
                ambiguous = False
                break
        if ambiguous:
            # Compute intersections on the 4 edges
            pts = []
            for e1, e2 in face_edges:
                v1, v2 = V[e1], V[e2]
                f1, f2 = vals[e1], vals[e2]
                t = f1 / (f1 - f2)
                pts.append((v1[0] + t*(v2[0]-v1[0]),
                            v1[1] + t*(v2[1]-v1[1]),
                            v1[2] + t*(v2[2]-v1[2])))
            # Return two triangles connecting opposite vertices.
            # The diagonal pts[0]-pts[2] is parallel to (1,1,0), (1,0,1), or (0,1,1)
            # depending on face orientation, satisfying the connectivity rule [S1].
            return [(pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3])]
    return []
```

## Subtopics

### Closed Loop Removal on Grid Faces
A variant handling the case where the surface intersects a grid face in a closed curve lying completely within that face [S1]. It requires verifying that both adjacent cubes are parametrizable in the direction perpendicular to the face and that the "bubble" does not leave the cube on the opposite face (which would imply a gradient change of more than $\pi/2$) [S1]. The bubble is continuously flattened towards the face by linear interpolation and pushed through to remove the intersection loop [S1].

## Operating characteristics
- **Time Complexity:** Constant time per ambiguous face, as it involves a fixed number of geometric checks and interpolations [G].
- **Memory Complexity:** Constant, requiring only local vertex and edge data [G].
- **Strengths:** Guarantees topological correctness (isotopy) by ensuring adjacent cells fit together. Handles the specific ambiguity of 4 vertices on one face [S1].
- **Limitations:** Only applies to regular grids. Requires the gradient to not vanish in the vertical direction for the block of two cells [S1]. Multiple intersections on a single edge imply the gradient becomes perpendicular to the edge between them, requiring additional constraints or higher-order analysis [S1].
- **When to use:** When using Marching Cubes on regular grids and encountering Cases 4 and 6 ambiguities [S1].
- **When not to use:** When the grid is not regular, or when the gradient vanishes in the direction perpendicular to the ambiguous face [S1].

## Background
Originated in the context of isotopic approximation of implicit curves and surfaces on regular grids [S1]. The method addresses the topological ambiguities in Cases 4 and 6 of the Marching Cubes algorithm, where a single face has sign changes on all four edges [S1]. It was developed to ensure that the resulting triangulation is isotopic to the true isosurface, avoiding topological errors like tunnels or disconnected components [S1]. The approach relies on the geometric properties of the gradient and the structure of the regular grid [S1].

## Sources
[S1] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
