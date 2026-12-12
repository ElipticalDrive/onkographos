# Midpoint Marching Cubes

Also called: Proposed Marching Cubes Algorithm

## Overview
Midpoint Marching Cubes is a surface extraction method that replaces linear scalar interpolation on cube edges with fixed midpoint selection to determine intersection positions [S1, unofficial]. It reduces the 256 possible cube configurations to 15 basic patterns using reflective and rotational symmetries [S1, unofficial]. Unlike sibling methods that optimize vertex positions or resolve topological ambiguities, this method fixes vertex positions to edge centers, limiting geometric fidelity to smooth, featureless surfaces [S1, unofficial].

## How it works
**Inputs:** A regular 3-D grid of binary occupancy values (1 if inside the surface, 0 if outside) derived from volumetric data [S1, unofficial].
**Outputs:** A triangle mesh $M$ consisting of vertices $V$ and triangles $T$ [S1, unofficial].

**Data Structures:**
*   **Grid:** A 3D array of binary occupancy values.
*   **Cube Index:** An 8-bit integer representing the occupancy states of the 8 vertices of a logical cube [S1, unofficial].
*   **Lookup Table:** A reduced table mapping 8-bit indices to triangle configurations, containing only 15 basic patterns [S1, unofficial].
*   **Edge Midpoints:** Fixed positions at the geometric center of each of the 12 cube edges [S1, unofficial].

**Steps:**
1.  **Grid Generation:** Project dataset points onto a regular 3-D grid. Assign a binary 1 to a vertex if its projection distance on the $i$, $j$, or $k$ axis exceeds the midpoint of the cube edge relative to the cube's origin; otherwise assign 0 [S1, unofficial].
2.  **Index Calculation:** Construct an 8-bit binary index for the cube from its 8 vertex occupancy states (vertices #1 to #8) [S1, unofficial]. The index is computed as $I = \sum_{k=0}^{7} v_k 2^k$, where $v_k$ is the occupancy of vertex $k$ [S1, unofficial].
3.  **Pattern Lookup:** Use the 8-bit index to retrieve the surface intersection pattern from the reduced 15-pattern lookup table [S1, unofficial].
4.  **Vertex Positioning:** For each intersected edge of the cube, place the surface intersection point exactly at the midpoint of that edge, skipping scalar interpolation [S1, unofficial].
5.  **Triangle Generation:** Connect the midpoint vertices according to the retrieved pattern to form triangles [S1, unofficial].
6.  **Rendering:** Render the resulting triangle coordinates using OpenGL [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def midpoint_marching_cubes(grid, nx, ny, nz):
    """
    grid: 3D numpy array of binary occupancy values (0 or 1)
    nx, ny, nz: integer dimensions of the grid
    Returns: list of triangles, each triangle is a list of 3 (x, y, z) coordinates
    """
    triangles = []
    # Precompute the 12 edge midpoints relative to a unit cube at origin (0,0,0)
    # Edge indices follow standard MC convention (0-11)
    edge_midpoints = [
        (0.5, 0.0, 0.0), (0.5, 1.0, 0.0), (0.0, 0.5, 0.0), (1.0, 0.5, 0.0),
        (0.0, 0.5, 1.0), (1.0, 0.5, 1.0), (0.5, 0.0, 1.0), (0.5, 1.0, 1.0),
        (0.0, 0.0, 0.5), (1.0, 0.0, 0.5), (0.0, 1.0, 0.5), (1.0, 1.0, 0.5)
    ]
    
    # The exact 15-pattern mapping is not provided in the sources [S1, unofficial].
    # A standard symmetry-reduced lookup table is used here for implementation completeness.
    def get_reduced_triangles(cube_index):
        # Returns list of tuples, each tuple contains 3 edge indices (0-11) forming a triangle.
        # Standard reduced table mapping based on reflective/rotational symmetry [G]
        reduced_table = {
            0: [], 1: [(0, 4, 8)], 2: [(0, 1, 4)], 3: [(0, 1, 4), (1, 5, 4)],
            4: [(4, 5, 8)], 5: [(0, 1, 4), (0, 4, 8), (1, 5, 4)],
            6: [(0, 1, 4), (0, 4, 8), (1, 5, 4), (4, 5, 8)], 
            7: [(0, 1, 4), (0, 4, 8), (1, 5, 4), (4, 5, 8), (8, 5, 4)],
            8: [(4, 5, 8)], 9: [(0, 1, 4), (4, 5, 8)],
            10: [(0, 1, 4), (1, 5, 4)], 11: [(0, 1, 4), (1, 5, 4), (4, 5, 8)],
            12: [(0, 4, 8)], 13: [(0, 1, 4), (0, 4, 8)],
            14: [(0, 1, 4), (0, 4, 8), (1, 5, 4)]
        }
        return reduced_table.get(cube_index, [])

    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                # 1. Get vertex occupancy for the 8 corners of the cube
                v0 = grid[i, j, k]
                v1 = grid[i+1, j, k]
                v2 = grid[i+1, j+1, k]
                v3 = grid[i, j+1, k]
                v4 = grid[i, j, k+1]
                v5 = grid[i+1, j, k+1]
                v6 = grid[i+1, j+1, k+1]
                v7 = grid[i, j+1, k+1]
                
                # 2. Calculate 8-bit index
                cube_index = (v0 << 0) | (v1 << 1) | (v2 << 2) | (v3 << 3) | \
                             (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                
                # 3. Lookup pattern
                triangle_edge_indices = get_reduced_triangles(cube_index)
                
                if not triangle_edge_indices:
                    continue
                
                # 4. Generate triangles using midpoints
                base_pos = (float(i), float(j), float(k))
                
                for tri_edges in triangle_edge_indices:
                    verts = []
                    for e_idx in tri_edges:
                        rel = edge_midpoints[e_idx]
                        verts.append((base_pos[0] + rel[0], base_pos[1] + rel[1], base_pos[2] + rel[2]))
                    triangles.append(verts)
                    
    return triangles
```

**Parameters:**
*   **Grid Resolution:** Determined by the scanning gap $D$ and focusing performance of the laser projection device [S1, unofficial].
*   **Threshold:** Implicitly defined by the midpoint comparison in the grid generation step [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hole Problem:** The method suffers from the 'hole problem' because the lookup table depends only on complementary symmetry, which may fail to resolve ambiguous cases correctly [S1, unofficial].
*   **Accuracy Limitations:** High accuracy is only guaranteed for objects with smooth, featureless surfaces [S1, unofficial].
*   **Data Fluctuation:** Data acquisition can suffer from inter-reflection of light on object surfaces, causing fluctuations in depth values [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of cubes in the grid; each cube requires $O(1)$ lookup and no interpolation [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the grid and output mesh; the reduced lookup table contains only 15 patterns [S1, unofficial].
*   **Strengths:** Computational simplicity; no scalar interpolation required; fast rendering via OpenGL [S1, unofficial].
*   **Limitations:** Low geometric accuracy; prone to the 'hole problem'; limited to smooth surfaces [S1, unofficial].
*   **When to use:** Not given in the sources. [S1, unofficial]
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
The method was proposed for 3-D surface reconstruction in endoscope scanning systems [S1, unofficial]. It builds on the standard Marching Cubes algorithm but simplifies it by using midpoint selection instead of linear interpolation [S1, unofficial]. The reduction from 256 to 15 patterns leverages the reflective and rotational symmetries of the cube [S1, unofficial]. The approach was evaluated using plane tests with a laser projection device, noting that scanning gaps greater than 20 mm led to data fluctuation due to focusing limits [S1, unofficial].

## Sources
[S1] A Marching Cubes Algorithm: Application for Three-dimensional Surface Reconstruction Based on Endoscope and Optical Fiber, https://inria.hal.science/hal-01205823v1, fetched 2026-10-26 (unofficial)
