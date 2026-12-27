# Simplification with Topology Safety

Also called: Safe Simplification, Topology-Preserving Simplification

## Overview
This method guarantees that the topological connectivity of the dual contour and its textured regions is preserved when collapsing an interior octree node into a pseudo-leaf node [S1, unofficial]. It prevents distinct parts of the contour from merging, which would otherwise change topology and make features difficult to recognize [S1, unofficial]. It sets itself apart from standard dual contouring simplification by introducing explicit safety tests based on sign or index configurations before allowing a collapse [S1, unofficial].

## How it works
**Inputs:** An interior octree node whose eight children are leaves [S1, unofficial]. The signs (in the two-material case) or material indices (in the multi-material case) at the corners of the eight leaf cubes, forming a $3 \times 3 \times 3$ grid, are required [S1, unofficial].
**Outputs:** A boolean indicating whether the collapse is safe, and if so, the permission to proceed with the standard QEF-based vertex placement defined in [Dual Contouring with Octree Simplification](3685-dual-contouring-with-octree-simplification.md) [S1, unofficial].

**Data Structures:**
1.  **Sign/Index Grid:** A $3 \times 3 \times 3$ grid of values representing the signs or indices at the corners of the eight leaf cubes [S1, unofficial]. The corners of this grid define a $2 \times 2 \times 2$ coarse grid [S1, unofficial].
2.  **Manifold Lookup Table:** A pre-computed table of size $2^8$ for the two-signed case [S1, unofficial].
3.  **Quasi-Manifold Lookup Table:** A pre-computed table of size $4^8$ for the multi-material case [S1, unofficial].

**Algorithm:**
The safety test proceeds in three phases [S1, unofficial]. If any phase fails, the simplification is aborted [S1, unofficial].

### Phase 1: Coarse Manifold Check
Test if the dual contour for the coarse cube (the $2 \times 2 \times 2$ grid) is a manifold [S1, unofficial].
*   **Two-signed case:** Use the pre-computed $2^8$ lookup table for the manifold check on the coarse cube [S1, unofficial].
*   **Multi-material case:** Use the quasi-manifold test (see below) [S1, unofficial].
*   If not manifold, stop [S1, unofficial].

### Phase 2: Fine Manifold Check
Test if the dual contour for each individual fine cube (the eight leaf cubes) is a manifold [S1, unofficial].
*   **Two-signed case:** Use the pre-computed $2^8$ lookup table for the manifold check on each leaf cube [S1, unofficial].
*   **Multi-material case:** Use the quasi-manifold test for each leaf cube [S1, unofficial].
*   If any fine cube is not manifold, stop [S1, unofficial].
*   *Note:* This check can be skipped if the fine leaf cubes are themselves the results of a previous collapse [S1, unofficial].

### Phase 3: Topological Equivalence Check
Test if the fine contour is topologically equivalent to the coarse contour on each sub-face of the coarse cube (edges, faces, and interior) [S1, unofficial]. This is implemented via sign comparisons on the $3 \times 3 \times 3$ grid [S1, unofficial].

1.  **Edge Check:** For each of the 12 coarse edges, the sign in the middle of the coarse edge must agree with the sign of at least one of the edge’s two endpoints [S1, unofficial].
2.  **Face Check:** For each of the 6 coarse faces, the sign in the middle of the coarse face must agree with the sign of at least one of the face’s four corners [S1, unofficial].
3.  **Interior Check:** For the coarse cube interior, the sign in the middle of the coarse cube must agree with the sign of at least one of the cube’s eight corners [S1, unofficial].

If any check fails, stop. Otherwise, safely collapse [S1, unofficial].

**Manifold/Quasi-Manifold Test Implementation:**
For a single cube (either coarse or fine), the manifold status is determined by collapsing edges [S1, unofficial].
*   **Two-signed case:** Repeatedly collapse edges of the cube whose corners have the same sign to a single vertex [S1, unofficial]. The contour is manifold if and only if the result is a single edge [S1, unofficial].
*   **Multi-material case:** A multi-material contour is a quasi-manifold if the boundary of each material's region is a manifold [S1, unofficial]. The test collapses each edge of the cube whose endpoints have the same index [S1, unofficial]. The contour is a quasi-manifold if and only if the collapsed edge graph is a simplex (a point, segment, triangle, or tetrahedron) [S1, unofficial]. If a cube has 5 or more distinct indices, it cannot be a quasi-manifold [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_safe_to_collapse(grid_3x3x3, is_multi_material=False):
    """
    grid_3x3x3: 3x3x3 array of signs (0/1) or material indices.
    is_multi_material: Boolean flag for material type.
    Returns True if collapse is safe, False otherwise.
    """
    # Extract coarse grid (2x2x2) from corners of 3x3x3
    coarse_grid = [[[grid_3x3x3[i][j][k] for k in (0, 2)] for j in (0, 2)] for i in (0, 2)]

    # Phase 1: Coarse Manifold Check
    if is_multi_material:
        if not is_quasi_manifold(coarse_grid):
            return False
    else:
        if not is_manifold(coarse_grid):
            return False

    # Phase 2: Fine Manifold Check
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                leaf = [[[grid_3x3x3[i*2+di][j*2+dj][k*2+dk] for dk in (0, 1)] for dj in (0, 1)] for di in (0, 1)]
                if is_multi_material:
                    if not is_quasi_manifold(leaf):
                        return False
                else:
                    if not is_manifold(leaf):
                        return False

    # Phase 3: Topological Equivalence Check
    # Edge Check: 12 edges
    for axis in range(3):
        for p1 in (0, 2):
            for p2 in (0, 2):
                mid = [1, 1, 1]
                mid[axis] = 1
                other_axes = [d for d in range(3) if d != axis]
                mid[other_axes[0]] = p1
                mid[other_axes[1]] = p2
                end1 = list(mid)
                end1[axis] = 0
                end2 = list(mid)
                end2[axis] = 2
                mid_val = grid_3x3x3[mid[0]][mid[1]][mid[2]]
                end_vals = [grid_3x3x3[end1[0]][end1[1]][end1[2]],
                            grid_3x3x3[end2[0]][end2[1]][end2[2]]]
                if not any(mid_val == v for v in end_vals):
                    return False

    # Face Check: 6 faces
    for axis in range(3):
        for p in (0, 2):
            mid = [1, 1, 1]
            mid[axis] = p
            mid_val = grid_3x3x3[mid[0]][mid[1]][mid[2]]
            corners = []
            for c1 in (0, 2):
                for c2 in (0, 2):
                    corner = [1, 1, 1]
                    corner[axis] = p
                    other_axes = [d for d in range(3) if d != axis]
                    corner[other_axes[0]] = c1
                    corner[other_axes[1]] = c2
                    corners.append(grid_3x3x3[corner[0]][corner[1]][corner[2]])
            if not any(mid_val == c for c in corners):
                return False

    # Interior Check: 1 cell
    mid_val = grid_3x3x3[1][1][1]
    corners = []
    for c1 in (0, 2):
        for c2 in (0, 2):
            for c3 in (0, 2):
                corners.append(grid_3x3x3[c1][c2][c3])
    if not any(mid_val == c for c in corners):
        return False

    return True

def is_manifold(cube_2x2x2):
    """
    cube_2x2x2: 2x2x2 array of signs.
    Returns True if manifold, False otherwise.
    Uses pre-computed lookup table of size 2^8.
    """
    index = 0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                index = (index << 1) | cube_2x2x2[i][j][k]
    return MANIFOLD_LOOKUP_TABLE[index]

def is_quasi_manifold(cube_2x2x2):
    """
    cube_2x2x2: 2x2x2 array of material indices.
    Returns True if quasi-manifold, False otherwise.
    Uses pre-computed lookup table of size 4^8.
    """
    if len(set(val for row in cube_2x2x2 for cell in row for val in cell)) > 4:
        return False
    index = tuple(val for row in cube_2x2x2 for cell in row for val in cell)
    return QUASI_MANIFOLD_LOOKUP_TABLE[index]

# Pre-computed lookup tables populated during initialization based on sign configurations [G]
# Lookup table population not given in sources [G]
MANIFOLD_LOOKUP_TABLE = [False] * 256
QUASI_MANIFOLD_LOOKUP_TABLE = [False] * (4**8)
```

**Parameters:**
*   Lookup table sizes: $2^8$ for two-signed, $4^8$ for multi-material [S1, unofficial].
*   Distinct index limit: 4 (if 5 or more distinct indices, quasi-manifold test fails immediately) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-manifold contours:** Standard dual contouring can produce non-manifold vertices in ambiguous sign configurations [S1, unofficial]. The safety test explicitly rejects these to maintain manifold properties [S1, unofficial].
*   **Distinct parts merging:** Unsafe simplification can cause distinct parts of the contour to merge, changing topology and making features difficult to recognize (e.g., distinct parts of a Chinese character merging) [S1, unofficial].
*   **Multi-material complexity:** In multi-material cases, the test ensures that the boundary of *each* material's region is a manifold (quasi-manifold condition) [S1, unofficial].

## Subtopics

### [Two-Signed Topology Safety Test](23385-two-signed-topology-safety-test.md)
The Two-Signed Topology Safety Test is a verification method used during the simplification of an octree in adaptive dual contouring. It guarantees that the topological connectivity of the dual contour and its associated textured regions is preserved when collapsing an interior node whose eight children are leaves. It distinguishes itself from generic simplification by explicitly rejecting collapses that would alter the manifold status or topological equivalence of the surface, preventing artifacts such as merged components or broken textures.

## Operating characteristics
*   **Time Complexity:** The safety test involves a constant number of checks per node collapse (Phase 1, 2, and 3) [S1, unofficial]. The manifold/quasi-manifold checks use pre-computed lookup tables, making them $O(1)$ [S1, unofficial]. The topological equivalence checks involve iterating over a fixed number of edges (12), faces (6), and the interior (1) of the coarse cube, also $O(1)$ [S1, unofficial].
*   **Memory Complexity:** Requires storage for two lookup tables: $2^8$ entries for the two-signed case and $4^8$ entries for the multi-material case [S1, unofficial].
*   **Strengths:** Guarantees topological preservation, preventing artifacts like merging features [S1, unofficial].
*   **Limitations:** The method may reject valid simplifications in ambiguous configurations to guarantee topological safety, as topological changes are not always undesirable but are explicitly controlled here [S1, unofficial].
*   **When to use:** When topological correctness of the mesh and its textured regions is critical [S1, unofficial].

## Background
This method addresses the issue that standard simplification in dual contouring can alter the topological connectivity of the contour and its textured regions [S1, unofficial]. The method builds on the manifold test described by Gerstner and Pajarola (2000) for determining if a contour associated with a single cube is a manifold [S1, unofficial].

## Sources
[S1] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
