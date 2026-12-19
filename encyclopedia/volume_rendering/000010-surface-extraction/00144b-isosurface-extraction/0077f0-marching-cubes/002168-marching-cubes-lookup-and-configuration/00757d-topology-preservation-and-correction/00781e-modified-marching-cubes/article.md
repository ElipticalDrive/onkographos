# Modified Marching Cubes

Also called: Lee et al. algorithm, Lengyel's Modified Marching Cubes, Preferred Polarity Marching Cubes, Robust Marching Cubes

## Overview
Modified Marching Cubes (MMC) is a surface extraction algorithm that regularizes the connectivity of the isosurface mesh by eliminating ambiguous triangulation cases present in the original Marching Cubes algorithm [S1][S3, unofficial]. It solves the problem of topological inconsistencies (holes) in terrain meshes generated from voxel data by enforcing a consistent edge placement rule and splitting ambiguous equivalence classes [S2, unofficial][S3, unofficial]. Unlike the original algorithm, MMC ensures a watertight mesh without requiring per-cell saddle point calculations [S3, unofficial]. A related modification by Lee et al. achieves a maximum vertex valence of six and reduces connectivity coding cost [S1].

## How it works
**Inputs:** A 3D voxel grid where each voxel has a scalar value (e.g., density or height) and a specified isovalue threshold [S1][S3, unofficial].
**Outputs:** A triangle mesh representing the isosurface [S3, unofficial].

**Data Structures:**
The algorithm uses a lookup table mapping the 256 possible cube configurations to triangulation patterns derived from 18 equivalence classes, replacing the standard 15 classes of the original Marching Cubes [S3, unofficial].

**Numbered Steps:**
1. **Voxel Processing:** Iterate through each voxel cube in the grid [G].
2. Sample the scalar value at each of the 8 corners [G].
3. **Class Identification:** Determine the inside/outside state of each corner relative to the isovalue. Compute the 8-bit configuration index. Count the number of inside corners [S3, unofficial].
4. **Equivalence Class Mapping:** For original classes #2, #6, and #7, split the configuration based on the inside corner count [S3, unofficial].
5. **Edge Placement:** For each edge of the cube that intersects the isosurface, place a vertex at the intersection point [G].
6. **Mesh Assembly:** Generate triangles based on the selected triangulation pattern for each cube [G].

**Formulas and Rules:**
*   **Preferred Polarity Rule:** On an ambiguous face, the algorithm mandates connecting vertices on adjacent edges sharing an inside corner [S3, unofficial].
*   **Equivalence Class Splitting:** The original ambiguous classes #2, #6, and #7 are split based on the number of corners inside the solid space:
    *   Class #2 splits into #2 (fewer than 4 corners inside) and #15 (more than 4 corners inside) [S3, unofficial].
    *   Class #6 splits into #6 (fewer than 4 corners inside) and #16 (more than 4 corners inside) [S3, unofficial].
    *   Class #7 splits into #7 (fewer than 4 corners inside) and #17 (more than 4 corners inside) [S3, unofficial].
    *   The total number of equivalence classes increases from 15 to 18 [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def modified_marching_cubes(voxel_grid, isovalue):
    """
    voxel_grid: nested list of scalar values [x][y][z]
    isovalue: float threshold
    Returns: list of triangles (each triangle is a tuple of 3 vertex indices)
    """
    triangles = []
    lookup_table = _build_mmc_lookup_table()
    nx, ny, nz = len(voxel_grid), len(voxel_grid[0]), len(voxel_grid[0][0])

    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # 1. Determine corner states
                corner_states = []
                for i in range(8):
                    cx, cy, cz = x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1)
                    # Use >= for tie-breaking consistency [G]
                    corner_states.append(voxel_grid[cx][cy][cz] >= isovalue)

                # 2. Calculate cube index and count inside corners
                cube_index = sum(1 << i for i in range(8) if corner_states[i])
                inside_count = sum(corner_states)
                
                # 3. Map to original MC class (standard symmetry reduction)
                # Sources do not provide the full 256-to-15 symmetry table [G].
                orig_class = _standard_mc_symmetry_map(cube_index)

                # 4. Map to MMC class (split ambiguous classes)
                if orig_class in (2, 6, 7):
                    if inside_count > 4:
                        mmc_class = {2: 15, 6: 16, 7: 17}[orig_class]
                    else:
                        mmc_class = orig_class
                else:
                    mmc_class = orig_class

                # 5. Retrieve pattern and generate triangles
                pattern = lookup_table[mmc_class]
                edge_vertices = _compute_edge_intersections(voxel_grid, x, y, z, isovalue)
                for tri in pattern:
                    triangles.append((edge_vertices[tri[0]], edge_vertices[tri[1]], edge_vertices[tri[2]]))
    return triangles

def _standard_mc_symmetry_map(index):
    """
    Maps the 256 bit patterns to the 15 original MC equivalence classes.
    Uses standard MC symmetry reduction (rotation/reflection grouping) [G].
    """
    # Full mapping table omitted; implementers should use standard MC symmetry reduction.
    return index % 15  # Placeholder for full symmetry table; replace with standard MC mapping.

def _build_mmc_lookup_table():
    """
    Constructs the 256-entry lookup table mapping to 18 equivalence classes.
    Uses Lengyel's Table 3.2 [S3, unofficial].
    Each entry is a list of triangles (triples of edge indices 0-11).
    """
    # Lengyel's Table 3.2 [S3, unofficial] provides the 18-class patterns.
    # Full 256-entry array omitted for brevity; implementers should transcribe the table.
    return [[] for _ in range(256)]

def _compute_edge_intersections(grid, x, y, z, isovalue):
    """
    Computes vertex positions on the 12 cube edges.
    Places vertices at edge midpoints as specified by Lee et al. [S1].
    """
    edges = [None] * 12
    edge_corners = [
        (0,1), (1,3), (3,2), (2,0), (4,5), (5,7), (7,6), (6,4),
        (0,4), (1,5), (3,7), (2,6)
    ]
    for i in range(12):
        c1, c2 = edge_corners[i]
        p1 = (x + (c1 & 1), y + ((c1 >> 1) & 1), z + ((c1 >> 2) & 1))
        p2 = (x + (c2 & 1), y + ((c2 >> 1) & 1), z + ((c2 >> 2) & 1))
        # Midpoint placement [S1]
        edges[i] = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (p1[2] + p2[2]) / 2)
    return edges
```

**Parameters:**
*   **Isovalue:** The threshold scalar value defining the surface. The algorithm operates on voxel data at multiple resolutions, adjusting vertex positions and triangle arrangements in lower-resolution meshes to match geometric features in higher-resolution meshes [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Holes:** If inversion is allowed for ambiguous classes, adjacent cells may generate mismatching edges on shared faces, creating holes in the mesh [S3, unofficial]. MMC prevents this by splitting classes and removing inversion from the equivalence relation for ambiguous faces [S3, unofficial].
*   **Precision:** Vertex positions are placed at edge midpoints [S1]. Precision issues may arise if the isovalue exactly matches a corner value; a consistent tie-breaking rule (e.g., `>=`) is required [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** MMC is faster than methods requiring per-cell bilinear interpolation or saddle point calculations (e.g., Nielson-Hamann) because it uses a fixed lookup table with no extra per-cell computation [S3, unofficial].
*   **Strengths:** Guarantees a watertight mesh without holes; simplifies level-of-detail design; reduces connectivity coding cost; achieves a maximum vertex valence of six [S1][S3, unofficial].
*   **Limitations:** May produce less geometrically accurate surfaces in ambiguous cases compared to methods that compute saddle points, as it enforces a fixed topology [S3, unofficial].
*   **When to Use:** Ideal for real-time terrain rendering where robustness and speed are critical, and seamless LOD transitions are needed [S2, unofficial][S3, unofficial].
*   **When Not to Use:** Not given in the sources.

## Subtopics

### Transvoxel
An extension of MMC that supports seamless level-of-detail transitions between different resolutions of voxel terrain [S3, unofficial]. It uses MMC as the base surface extraction method and adds a transition structure to handle boundary mismatches between LOD levels [S2, unofficial].

### Marching Cubes with Topological Correction (Case 6c)
A sibling method that addresses topological inconsistencies by specifically correcting Case 6c of the original Marching Cubes [G]. Unlike MMC, which splits classes to avoid ambiguity entirely, this method may use additional per-cell computation to resolve specific ambiguous configurations [G].

## Background
Modified Marching Cubes was introduced by Eric Lengyel in his dissertation "Voxel-Based Terrain for Real-Time Virtual Simulations" (2005) [S3, unofficial]. It was designed to provide a robust, high-performance surface extraction method for voxel-based terrain rendering, specifically addressing the ambiguity problems of the original Marching Cubes algorithm that could lead to holes in the mesh [S3, unofficial]. The algorithm is also known as the Lee et al. algorithm, referencing earlier work that proposed similar modifications to regularize mesh connectivity [S1]. It is a core component of the Transvoxel algorithm for multiresolution terrain rendering [S2, unofficial].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S2] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)
[S3] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
