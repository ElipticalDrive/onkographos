# Marching Squares

Also called: 2D Isocontour Extraction, 2D Isosurface Extraction, Marching Cubes 2D

## Overview
Marching Squares is a 2D surface extraction algorithm that generates contours (isolines or isobands) for a scalar field defined on a regular grid [S2, S12]. It solves the problem of converting a discrete 2D scalar field into an explicit geometric representation of the zero-level set (or any isovalue $L$) [S1, S3, unofficial]. Unlike its 3D counterpart, [Marching Cubes](23845-marching-cubes.md), which extracts surfaces, Marching Squares extracts 1D curves in 2D space [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D scalar field $f$ defined on a regular grid of size $N_x \times N_y$ [S2][S8, unofficial].
*   **Input:** An isovalue $L$ (threshold) [S2][S5, unofficial].
*   **Output:** A set of line segments (isolines) or polygonal regions (isobands) approximating the contour $f(x,y) = L$ [S2].

**Data Structures:**
*   **Grid:** A 2D array or list of floats, `grid[x][y]`, where `x` is the column index and `y` is the row index [S8, unofficial].
*   **Lookup Table:** A pre-built table with 16 entries (for isolines) or 81 entries (for isobands), keyed on the cell configuration index [S2, S12].
*   **Vertex Buffer:** A list or hash map storing unique grid vertices to avoid duplicates, often used with an index buffer for efficient rendering [S11, unofficial].

**Numbering Convention:**
The four corners of a cell are numbered 0 to 3 [S2, S12]. A common convention is:
*   Corner 0: Top-Left
*   Corner 1: Top-Right
*   Corner 2: Bottom-Right
*   Corner 3: Bottom-Left
The cell index is computed by walking clockwise and setting bit $k$ if corner $k$ is "inside" (value $\ge L$) [S12]. Consistency in treating values equal to $L$ is critical to avoid ambiguity [S2].

**Steps:**

1.  **Iterate over cells:** Loop through all cells in the grid. A cell is defined by its top-left corner $(i, j)$ where $0 \le i < N_x - 1$ and $0 \le j < N_y - 1$ [S2][S5, unofficial].
2.  **Evaluate corners:** Retrieve the scalar values at the four corners: $v_0 = f(i, j)$, $v_1 = f(i+1, j)$, $v_2 = f(i+1, j+1)$, $v_3 = f(i, j+1)$ [S4, S7, unofficial].
3.  **Compute cell index:** Determine the binary state of each corner relative to the isovalue $L$. Let $b_k = 1$ if $v_k \ge L$, else $0$. Compute the index:
    $$ \text{index} = b_0 + 2b_1 + 4b_2 + 8b_3 $$
    [S4, unofficial][S7, unofficial][S12].
4.  **Lookup geometry:** Use the `index` to access the lookup table [S2, S12]. The table returns a list of edges that intersect the contour [S4, unofficial].
5.  **Intersect edges:** For each intersected edge, calculate the exact intersection point using linear interpolation [S2, S12].
6.  **Connect segments:** Connect the intersection points based on the lookup table's configuration [S2].
7.  **Handle Ambiguities (Saddle Points):** Cases 5 (binary 0101) and 10 (binary 1010) are topologically ambiguous [S12]. Resolve this by evaluating the scalar value at the center of the cell, $f_{center} = \frac{1}{4}(v_0 + v_1 + v_2 + v_3)$ [S2, S12]. If $f_{center} \ge L$, choose the configuration corresponding to index 10; otherwise, choose index 5 [S2, S12].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_squares(grid, isovalue, width, height):
    """
    Extracts isolines from a 2D scalar grid.
    
    Args:
        grid: 2D list of floats, grid[x][y]
        isovalue: float, the threshold L
        width: int, number of columns (N_x)
        height: int, number of rows (N_y)
        
    Returns:
        list of tuples: [(x1, y1, x2, y2), ...] representing line segments
    """
    segments = []
    # Standard lookup table for 16 cases.
    # Index = v0 + 2*v1 + 4*v2 + 8*v3 (v0=TL, v1=TR, v2=BR, v3=BL)
    # Edges: 0=Top(0-1), 1=Right(1-2), 2=Bottom(2-3), 3=Left(3-0)
    # Cases 5 and 10 are ambiguous and handled separately.
    table = [
        [],       # 0: 0000
        [3, 2],   # 1: 0001 (v3)
        [1, 2],   # 2: 0010 (v2)
        [1, 3],   # 3: 0011 (v2,v3)
        [0, 1],   # 4: 0100 (v1)
        None,     # 5: 0101 (v1,v3) ambiguous
        [0, 2],   # 6: 0110 (v1,v2)
        [0, 3],   # 7: 0111 (v1,v2,v3)
        [0, 3],   # 8: 1000 (v0)
        [0, 2],   # 9: 1001 (v0,v3)
        None,     # 10: 1010 (v0,v2) ambiguous
        [1, 2],   # 11: 1011 (v0,v2,v3)
        [1, 3],   # 12: 1100 (v0,v1)
        [1, 2],   # 13: 1101 (v0,v1,v3)
        [2, 3],   # 14: 1110 (v0,v1,v2)
        []        # 15: 1111
    ]

    for j in range(height - 1):
        for i in range(width - 1):
            v0 = grid[i][j]       # TL
            v1 = grid[i+1][j]     # TR
            v2 = grid[i+1][j+1]   # BR
            v3 = grid[i][j+1]     # BL

            idx = 0
            if v0 >= isovalue: idx += 1
            if v1 >= isovalue: idx += 2
            if v2 >= isovalue: idx += 4
            if v3 >= isovalue: idx += 8

            edges = table[idx]
            if not edges:
                continue

            if idx == 5 or idx == 10:
                center_val = (v0 + v1 + v2 + v3) / 4.0
                if center_val >= isovalue:
                    edges = [0, 2]
                else:
                    edges = [1, 3]

            points = []
            for edge_idx in edges:
                if edge_idx == 0: # Top: V0-V1
                    if v1 == v0: continue
                    t = (isovalue - v0) / (v1 - v0)
                    points.append((i + t, j))
                elif edge_idx == 1: # Right: V1-V2
                    if v2 == v1: continue
                    t = (isovalue - v1) / (v2 - v1)
                    points.append((i + 1, j + t))
                elif edge_idx == 2: # Bottom: V2-V3
                    if v3 == v2: continue
                    t = (isovalue - v2) / (v3 - v2)
                    points.append((i + 1 - t, j + 1))
                elif edge_idx == 3: # Left: V3-V0
                    if v0 == v3: continue
                    t = (isovalue - v3) / (v0 - v3)
                    points.append((i, j + 1 - t))

            if len(points) == 2:
                segments.append((points[0], points[1]))

    return segments
```

**Edge Cases and Pitfalls:**
*   **Saddle Points:** Cases 5 and 10 are topologically ambiguous [S2, S12].
*   **Degenerate Cases:** If a vertex value equals the isovalue exactly, the sign check must be consistent (e.g., $\ge$) to avoid gaps or overlaps [S2].
*   **Precision:** Directly checking $f(x) == 0$ causes severe aliasing because floating-point values rarely land exactly on 0; rare occurrences of $f(x) == 0$ should be treated as inside [S1, unofficial].
*   **Boundary Conditions:** Cells on the grid boundary have fewer neighbors. The algorithm typically processes only internal cells ($0 \le i < N_x-1, 0 \le j < N_y-1$) [S2].

## Subtopics

### [Marching Lines Algorithm](942-marching-lines-algorithm.md)
The Marching Lines Algorithm (MLA) extracts the intersection curves of two iso-surfaces in 3D space, generalizing Marching Cubes to compute curves rather than surfaces. It guarantees manifold properties, producing oriented, complete surfaces without holes (except at grid boundaries) and no self-intersections. Unlike template-based methods, MLA is not template-based and requires specific orientation conventions to resolve apparent cell ambiguities. It is used in visualization software like PyMOL to render electron density meshes as wireframes. It builds on [Marching Squares](918-marching-squares.md) and differs from siblings [Dual Marching Squares](1418-dual-marching-squares.md), [Marching Squares (Isoband)](14185-marching-squares-isoband.md), and [2D Edge-Bisection Isocontour Refinement](24417-2d-edge-bisection-isocontour-refinement.md) by operating on 3D cubic cells to extract 1D intersection curves.

### [Dual Marching Squares](1418-dual-marching-squares.md)
Dual Marching Squares (DMS) is a 2D surface extraction algorithm that generates a polygonal mesh from a scalar field by placing a single vertex per grid cell (or quadtree leaf) at the cell's center (dual grid position) and connecting these vertices into quads. Unlike standard Marching Squares, which places vertices on cell edges, DMS produces smoother results and avoids topological inconsistencies and self-intersections common in other techniques, though it may lose sharp features due to the fixed center placement.

### [Marching Squares (Isoband)](14185-marching-squares-isoband.md)
Marching Squares (Isoband) is a surface extraction algorithm that generates filled contour bands (isobands) between an upper and lower threshold value, producing polygonal fragments from a 2D scalar field. It extends [Marching Squares](918-marching-squares.md) by classifying grid cells into three states (below, within, or above the band) rather than two, allowing for the creation of continuous filled regions rather than just isoline segments.

### [2D Edge-Bisection Isocontour Refinement](24417-2d-edge-bisection-isocontour-refinement.md)
This method extracts isocontours from 2D scalar fields defined on triangular meshes by progressively refining the mesh via edge-bisection and directly updating the isocontour representation. Unlike [Marching Squares](918-marching-squares.md), which recomputes contour segments for each cell independently, this algorithm augments the output structure incrementally, creating a multi-resolution hierarchy that supports adaptive traversal and guaranteed response times for dynamic or time-critical applications.

### 2D Banded Contouring
This variant extracts regions where the scalar field lies within an interval $[L, H]$ [S3, unofficial]. Each corner is assigned a ternary value: 0 if $f < L$, 1 if $L \le f \le H$, and 2 if $f > H$ [S3, unofficial]. This results in $3^4 = 81$ cases, reduced to 13 canonical cases via symmetry [S3, unofficial]. The case numbers in the first row are 0, 40, 1, 2, and 3; the second row are 5, 8, 10, 11, and 13; the last row are 14, 16, and 20 [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(N_x N_y)$, as each cell is processed independently [S2, S12].
*   **Memory:** $O(N_x N_y)$ for the input grid. Output size depends on the number of intersected cells and may contain duplicate vertices in naive implementations [S2, S12].

**Measured Performance:**
*   The algorithm is embarrassingly parallel, as cells are processed independently [S2, S12].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement, fast, produces manifold curves, easy to parallelize [S2, S12].
*   **Limitations:** Sensitive to grid alignment, may produce jagged contours at low resolution, ambiguous saddle points require resolution [S1, unofficial][S2, S12].
*   **When to Use:** 2D scalar field visualization, topographic maps, weather maps [S2].

## Background
Marching Squares is the 2D analog of the [Marching Cubes](23845-marching-cubes.md) algorithm [S2, S12]. It was developed to extract contours from 2D scalar fields, such as those found in topographic maps and weather data [S2]. The algorithm shares the same principles of cell indexing, lookup tables, and linear interpolation as its 3D counterpart [S2, S12].

## Sources
[S1] Marching Cubes, Explained Using Marching Squares, https://blog.42yeah.is/algorithm/2023/07/15/marching-cubes.html, fetched 2026-10-26 (unofficial)
[S2] Marching squares, https://en.wikipedia.org/wiki/Marching_squares, fetched 2026-10-26
[S3] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S4] BorisTheBrave/mc-dc, https://github.com/BorisTheBrave/mc-dc, fetched 2026-10-26 (unofficial)
[S5] killerv1per/vtk-data-visualization, https://github.com/killerv1per/vtk-data-visualization, fetched 2026-10-26 (unofficial)
[S6] thebusytypist/cudc, https://github.com/thebusytypist/cudc, fetched 2026-10-26 (unofficial)
[S7] alphaparkinc/genpark-marching-cubes-isosurface-extractor-skill, https://github.com/alphaparkinc/genpark-marching-cubes-isosurface-extractor-skill, fetched 2026-10-27 (unofficial)
[S8] Alpha-Park/genpark-marching-cubes-isosurface-extractor-skill, https://github.com/Alpha-Park/genpark-marching-cubes-isosurface-extractor-skill, fetched 2026-10-27 (unofficial)
[S9] https://www.scitepress.org/PublishedPapers/2007/20798/pdf/index.html, fetched 2026-10-27 (unofficial)
[S10] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S11] 2453852330/VoxelHelper, https://github.com/2453852330/VoxelHelper, fetched 2026-10-27 (unofficial)
[S12] Marching squares, https://smunix.github.io/en.wikipedia.org/wiki/Marching_squares.html, fetched 2026-10-30
