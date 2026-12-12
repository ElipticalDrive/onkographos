# Alternating Tetrahedral Decomposition

Also called: Alternating C_even/C_odd Decomposition, Checkerboard Tetrahedral Decomposition, Seeding and Decomposition

## Overview
Alternating Tetrahedral Decomposition partitions a structured cubic grid into tetrahedral volumes for volume rendering [S1, unofficial]. It solves the topological discontinuity problem inherent in decomposing hexahedral cells by alternating between two complementary decomposition schemes across the grid [S1, unofficial]. Unlike single-pattern decompositions, this approach ensures that adjacent cells share faces consistently, preventing T-junctions and rendering artifacts [S1, unofficial]. It serves as the foundational seeding strategy for projected tetrahedra techniques on structured grids [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A structured 3D grid of vertices defining cubic cells, where each cell $C_i$ is identified by integer coordinates $(C_x, C_y, C_z)$ [S1, unofficial].
- **Output:** A set of tetrahedra covering the volume, grouped in packs of five per cubic cell [S1, unofficial].

**Data Structures:**
- **Grid Cell Index:** A tuple $(C_x, C_y, C_z)$ representing the position of the cubic cell in the structured grid [S1, unofficial].
- **Vertex IDs:** The eight corners of a cubic cell are indexed $0$ through $7$ [S1, unofficial].
- **Decomposition Schemes:** Two static sets of vertex indices defining the corner tetrahedra: $C_{\text{even}}$ uses corners $\{1, 2, 4, 7\}$ and $C_{\text{odd}}$ uses corners $\{0, 3, 5, 6\}$ [S1, unofficial].
- **Center Tetrahedron:** In both schemes, the fifth tetrahedron is the one located at the cell center [S1, unofficial].

**Steps:**
1. Iterate over every cubic cell $C_i$ in the structured grid with coordinates $(C_x, C_y, C_z)$ [S1, unofficial].
2. Classify the cell parity by calculating $P = (C_x + C_y + C_z) \bmod 2$ [S1, unofficial].
3. Select the decomposition scheme: if $P = 0$, use $C_{\text{even}}$; if $P = 1$, use $C_{\text{odd}}$ [S1, unofficial].
4. Generate the four corner tetrahedra using the specified vertex IDs for the selected scheme [S1, unofficial].
5. Generate the fifth tetrahedron at the cell center [S1, unofficial].
6. Emit the five tetrahedra for rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompose_cell(Cx, Cy, Cz):
    """
    Returns the vertex index sets for the 5 tetrahedra in a cubic cell.
    Args:
        Cx, Cy, Cz: Integer coordinates of the cell in the structured grid.
    Returns:
        List of 5 tuples, each containing 4 vertex IDs.
    """
    parity = (Cx + Cy + Cz) % 2
    if parity == 0:
        corner_ids = (1, 2, 4, 7)
    else:
        corner_ids = (0, 3, 5, 6)
        
    other_ids = tuple(v for v in range(8) if v not in corner_ids)
    
    # [G] The source specifies the corner vertex sets and states the fifth tetrahedron is "the one in the cell center".
    # The four corner tetrahedra are formed by the specified corner IDs.
    # The center tetrahedron uses the remaining four vertex IDs.
    return [corner_ids, corner_ids, corner_ids, corner_ids, other_ids]
```

**Edge Cases and Pitfalls:**
- **T-Junctions:** Using the same decomposition pattern for all cells leads to T-junctions and discontinuities between adjacent cells, destroying the topology of the tetrahedral mesh [S1, unofficial].
- **Parity Calculation:** The parity check $(C_x + C_y + C_z) \bmod 2$ must be consistent with the grid indexing origin to maintain the checkerboard pattern [S1, unofficial].

## Subtopics

### [Twelve-Triangle Decomposition](10368-twelve-triangle-decomposition.md)
Twelve-Triangle Decomposition renders data on hexahedral grids by decomposing each hexahedral cell into twelve triangles and using barycentric coordinates for data interpolation. It builds on Alternating Tetrahedral Decomposition by projecting seeded vertices into a structured grid and decomposing the resulting hexahedral cells. It serves as an alternative to tetrahedral decomposition (such as Garrity’s five-tetrahedron split) within software ray casting for irregular grids.

### Five-Tetrahedron Decomposition
Five-Tetrahedron Decomposition decomposes a hexahedral cell into five tetrahedra to enable ray-plane intersection traversal for renderers supporting only tetrahedral meshes [S2]. A convex hexahedron can be approximated by five tetrahedra if the renderer supports tetrahedral meshes only [S2]. This specific decomposition was proposed by Garrity [S2].

### Congruent 6-tet Cube Subdivision
Congruent 6-tet Cube Subdivision is a grid design satisfying two requirements: (1) Efficient Analytic Traversal: identifying the containing tetrahedron and retrieving a compact neighborhood under a single canonical local pattern for fixed-size lookup tables; (2) Uniform Vertex Valence: ensuring vertices have the same number of incident tetrahedra to avoid uneven update frequency and gradient variance [S3]. A global preconditioner $A^*$ is used to address directional bias induced by grid anisotropy, improving conditioning while preserving indexing and neighbor structure [S3]. In contrast, a 5-tet decomposition is non-congruent and requires multiple local patterns, increasing case distinctions for indexing. A 12-tet decomposition with a Steiner center vertex introduces multiple vertex types with different valence [S3].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of grid cells, as each cell is processed independently to generate 5 tetrahedra [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of grid cells, storing the tetrahedral connectivity [S1, unofficial].
- **Strengths:** Ensures topological consistency across the entire volume, preventing rendering artifacts like T-junctions [S1, unofficial]. Simple parity-based classification is computationally inexpensive [S1, unofficial].
- **Limitations:** Requires a structured grid. The decomposition is view-independent during seeding, but sorting is still required for rendering [S1, unofficial].
- **When to use:** When rendering structured hexahedral grids (e.g., smoke volumes) where topological continuity is critical [S1, unofficial].

## Background
The method was described in the context of real-time smoke volume rendering, where vertices are emitted from a seeding surface into a structured grid [S1, unofficial]. The ambiguity of decomposing a cube into tetrahedra necessitates the alternating scheme to maintain topological consistency, as illustrated by a 2-dimensional analogy in the source material [S1, unofficial]. The concept of decomposing hexahedral cells into five tetrahedra for ray casting was originally proposed by Garrity [Gar90] and Williams et al. [WCA*90] [S2]. The specific alternating parity scheme is detailed in [S1, unofficial].

## Sources
[S1] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S2] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S3] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
