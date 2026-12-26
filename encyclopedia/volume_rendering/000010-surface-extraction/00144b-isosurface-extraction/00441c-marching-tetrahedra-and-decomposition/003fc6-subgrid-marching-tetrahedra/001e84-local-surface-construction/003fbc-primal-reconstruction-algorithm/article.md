# Primal Reconstruction Algorithm

Also called: Subgrid Marching Tetrahedra primal reconstruction

## Overview
The Primal Reconstruction Algorithm is a surface reconstruction method that recursively subdivides tetrahedra to construct piecewise linear surfaces, guaranteeing global embedding (no self-intersections) in $\mathbb{R}^3$ [S1]. It distinguishes itself from standard marching tetrahedra by explicitly handling non-normal curves via smeared polygons, contraction, and recursive subdivision to resolve ambiguous configurations that would otherwise produce self-intersecting or invalid meshes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A tetrahedron with scalar field values at its vertices, defining an isosurface intersection pattern [S1].
*   **Output:** A set of non-intersecting, piecewise linear surface patches (triangles, smeared polygons, or curves) contained within the tetrahedron [S1].

**Data Structures:**
The algorithm operates on integer edge coordinates $(d_1, d_2)$ representing the connectivity pattern of normal curves on the tetrahedron's faces [S1]. Edge coordinates on a face $ijk$ after extracting/removing triangles are given by $e_{ij} = q_{ik} + q_{il}$, $e_{jk} = q_{ik} + q_{ij}$, $e_{ki} = q_{ij} + q_{il}$, where at least one $q$ value is zero [S1]. The remaining two $q$ values are denoted $d_1$ and $d_2$, yielding edge coordinates $d_1, d_2, d_1+d_2$ [S1].

**Algorithm Steps:**
1.  **Classify Surface Type:** Determine if the current configuration consists of corner triangles, contractible non-normal curves, corner-type non-normal curves, or diagonal-type curves [S1]. Surfaces are classified and processed in this specific order to prove intersection freedom [S1].
2.  **Process Corner Triangles:** Extract and remove triangles at vertices [S1]. The proof of intersection freedom assumes these are handled first and removed from subsequent analysis [S1].
3.  **Handle Contractible Non-Normal Curves:** Apply the contraction operation to pull the curve tight at non-normal segments until it becomes normal [S1]. Discrete implementation: on any edge where the curve has a scoop, reduce the edge coordinate by 2 [S1]. Repeat until the curve is normal [S1]. Smeared polygons remain smeared or are removed; no new intersections are introduced [S1].
4.  **Handle Non-Normal Curves (Subdivision):** If non-normal curves persist, check the edge coordinates $(d_1, d_2)$ on the faces [S1].
    *   **Termination Check:** If $d_1 = d_2$, the configuration is an explicit octagon case handled without further subdivision [S1].
    *   **Recursive Subdivision:** If $d_1 > d_2$, split the tetrahedron [S1]. Splitting creates a new vertex with incident edge coordinates $d_1, d_2, 2d_2, d_1-d_2$ [S1]. The maximum edge coordinate strictly decreases, ensuring progress [S1].
5.  **Connectivity Analysis:** To determine the number of connected components for a $(d_1, d_2)$ pattern, apply a shortening operation analogous to the Euclidean algorithm: repeatedly replace $(d_1, d_2)$ with $(d_1-d_2, d_2)$ by moving the first $2d_2$ points toward their bottom-pairs until they merge [S1]. Terminate when the pair reaches $(d, 0)$ where $d = \gcd(d_1, d_2)$ [S1]. The number of connected components is $d$ [S1].
6.  **Compute Component Length:** For a $(d_1, d_2)$ pattern, the length $\ell$ of every connected component is $\ell = \frac{4(d_1+d_2)}{\gcd(d_1, d_2)}$ [S1]. When $d_1, d_2 \ge 1$, the number of segments is at least 8 [S1].
7.  **Scoop Construction Guard:** Scoops are constructed only when residual points on an edge violate the triangle inequality, ensuring no conflicting 2D corner segments form at the opposite vertex [S1]. This prevents path crossings inside scoops [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def primal_reconstruct(tetrahedron):
    # tetrahedron.faces: list of 4 faces, each face is a tuple of 3 integer edge coordinates (e0, e1, e2)
    # Step 1 & 2: Classify and process corner triangles first
    # [G] Standard extraction of corner triangles at vertices crossing the isosurface
    corner_triangles = extract_corner_triangles(tetrahedron)
    surfaces = list(corner_triangles)

    # Step 3: Contraction of non-normal curves
    changed = True
    while changed:
        changed = False
        for face_idx in range(4):
            e0, e1, e2 = tetrahedron.faces[face_idx]
            # Scoop condition: triangle inequality violation
            if e0 + e1 <= e2:
                tetrahedron.faces[face_idx] = (e0, e1, e2 - 2)
                changed = True
            elif e1 + e2 <= e0:
                tetrahedron.faces[face_idx] = (e1, e2, e0 - 2)
                changed = True
            elif e2 + e0 <= e1:
                tetrahedron.faces[face_idx] = (e2, e0, e1 - 2)
                changed = True

    # Step 4: Subdivision or Octagon
    # Extract d1, d2 from the face coordinates (d1 >= d2 >= 0)
    d1, d2 = get_d1_d2(tetrahedron)

    if d1 == d2:
        # Step 4a: Termination check - explicit octagon case
        surfaces.append(construct_octagon(tetrahedron, d1))
    else:
        # Step 4b: Recursive subdivision
        # Split creates new vertex with incident coords d1, d2, 2*d2, d1-d2
        new_tetrahedra = split_tetrahedron(tetrahedron, d1, d2)
        for new_tet in new_tetrahedra:
            surfaces.extend(primal_reconstruct(new_tet))

    return surfaces

def extract_corner_triangles(tetrahedron):
    # [G] Identify vertices crossing the isosurface and form corner triangles
    return []

def get_d1_d2(tetrahedron):
    # [G] Extract the dominant edge coordinates from the tetrahedron's faces
    # Returns (d1, d2) where d1 >= d2
    return 0, 0

def construct_octagon(tetrahedron, d1):
    # [G] Explicit geometric construction for the d1 == d2 octagon case
    return []

def split_tetrahedron(tetrahedron, d1, d2):
    # [G] Geometric split preserving edge coordinates d1, d2, 2*d2, d1-d2
    return []
```

**Edge Cases and Pitfalls:**
*   **Precision:** The algorithm relies on integer arithmetic for edge coordinates and connectivity [S1].
*   **Boundary Conditions:** The algorithm assumes the tetrahedron is part of a larger mesh, and global embedding is guaranteed because surfaces are contained within their respective tetrahedra (up to $\epsilon$-perturbation) [S1].
*   **Degenerate Input:** If $d_1 = d_2$, the algorithm terminates without recursion, handling the octagon case explicitly [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm terminates after $O(n)$ subdivisions for a tetrahedron with sum of edge coordinates $n$, running in linear time [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees a globally embedded, intersection-free mesh [S1]. Handles ambiguous non-normal configurations that standard marching tetrahedra fail to resolve correctly [S1].
*   **Limitations:** Requires recursive subdivision [S1].
*   **When to use:** When topological correctness and non-intersection are critical [S1].
*   **When not to use:** Not given in the sources.

## Background
The Primal Reconstruction Algorithm is part of the Subgrid Marching Tetrahedra method [S1]. It was introduced to address the limitations of standard marching tetrahedra, which can produce self-intersecting or ambiguous configurations [S1]. The algorithm's theoretical foundation includes proofs of termination (Theorem C.1) and the no-intersection property (Theorem D.1) [S1].

## Sources
[S1] Subgrid Marching Tetrahedra, https://doi.org/10.1145/3811358, fetched 2026-10-26
