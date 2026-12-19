# Canonical Enumeration

Also called: Linear Scan, Sequential Enumeration

## Overview
Canonical Enumeration is the fundamental method for identifying active cells in isosurface extraction by sequentially visiting every cell in the volume and checking if the isovalue lies within the cell's scalar range [S1, unofficial]. It solves the cell extraction problem with the lowest possible worst-case time complexity for methods based solely on isovalue comparisons, serving as the baseline against which accelerated hierarchical or sparse methods are measured [S1, unofficial]. Unlike [Isosurface Propagation from Seed Cells](6942-isosurface-propagation-from-seed-cells.md), which avoids visiting non-active cells by relying on a pre-computed seed set, Canonical Enumeration guarantees completeness by inspecting the entire domain, making it robust but potentially inefficient for sparse isosurfaces [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volume data structure $V$ containing scalar values $V_{i,j,k}$ at grid vertices, and a scalar isovalue $t \in \mathbb{R}$ [G].
- Output: A list of active cells $C_{i,j,k}$ where the isosurface intersects the cell [S1, unofficial].

**Data Structures:**
- The volume is represented as a regular grid of cells [G].
- Each cell $C_{i,j,k}$ is defined by its 8 corner vertices with associated scalar values [G].
- No auxiliary data structures are required beyond the input volume and temporary variables for min/max calculations [S1, unofficial].

**Steps:**
1. Iterate through every cell $C_{i,j,k}$ in the volume grid [G].
2. For each cell, determine the minimum scalar value $v_{min}$ and maximum scalar value $v_{max}$ among its vertices:
   $$ v_{min} = \min(V_{i,j,k}) $$
   $$ v_{max} = \max(V_{i,j,k}) $$
   [S1, unofficial]
3. Define the interpolation range for the cell as the half-open interval $[v_{min}, v_{max})$. The use of a half-open interval forces a deterministic reporting order for cells sharing edges or faces where the isovalue exactly matches a vertex value [S1, unofficial].
4. Check if the isovalue $t$ is contained in the interval:
   $$ v_{min} \le t < v_{max} $$
   [S1, unofficial]
5. If the condition holds, the cell is marked as active and added to the output list. Otherwise, it is considered empty [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def canonical_enumeration(volume, isovalue):
    """
    volume: 3D list of scalar values V[i][j][k]
    isovalue: float t
    Returns: list of active cell indices (i, j, k)
    """
    active_cells = []
    Dx, Dy, Dz = len(volume), len(volume[0]), len(volume[0][0])
    for i in range(Dx - 1):
        for j in range(Dy - 1):
            for k in range(Dz - 1):
                vertices = [
                    volume[i][j][k], volume[i+1][j][k], volume[i][j+1][k], volume[i+1][j+1][k],
                    volume[i][j][k+1], volume[i+1][j][k+1], volume[i][j+1][k+1], volume[i+1][j+1][k+1]
                ]
                v_min = min(vertices)
                v_max = max(vertices)
                if v_min <= isovalue < v_max:
                    active_cells.append((i, j, k))
    return active_cells
```

**Edge Cases and Pitfalls:**
- If $t = v_{max}$, the cell is excluded due to the half-open interval definition [S1, unofficial].
- If $v_{min} = v_{max}$, the interval is empty, and the cell is never active for a real isovalue [G].

## Subtopics

### [Isosurface Propagation from Seed Cells](6942-isosurface-propagation-from-seed-cells.md)
Isosurface Propagation from Seed Cells is a geometric decomposition technique that extracts isosurfaces by starting from a pre-computed set of "seed" cells and propagating to neighbors, rather than visiting every cell in the volume. It solves the problem of output sensitivity in isosurface extraction by avoiding unnecessary cell visits, making it efficient for sparse isosurfaces or specific contour tracking. Unlike Canonical Enumeration, which sequentially visits all cells, this method relies on a seed set $S$ defined such that any isosurface component intersects at least one cell in $S$. It differs from span space techniques like [NOISE](1780-noise.md) by establishing volume structure explicitly via adjacency, whereas span space methods map cells to 2D parameter spaces.

## Operating characteristics
- Time complexity is $O(n)$, where $n$ is the total number of cells in the volume data [S1, unofficial]. This is the lowest possible worst-case extraction time for any method based on isovalue comparisons [S1, unofficial].
- Memory complexity is $O(1)$ auxiliary space. The method requires only storage for the original volume data and a small constant amount for variables [S1, unofficial].
- The method is simple to implement and has low overhead. However, for large volumes with sparse isosurfaces, it performs many unnecessary checks on empty cells [S1, unofficial]. Acceleration can be achieved by using hierarchical spatial subdivisions (e.g., octrees) where nodes store aggregated min/max intervals, but this increases CPU storage space [S1, unofficial].
- Strengths include predictable performance, minimal memory footprint, and robust handling of all cells [S1, unofficial].
- Limitations include inefficiency for sparse data and poor scaling with very large volumes unless combined with spatial indexing [S1, unofficial].

## Background
The canonical enumeration method was used in the original "Marching Cubes" paper by Lorenson and Cline [S1, unofficial]. It serves as the elementary baseline for cell extraction in isosurface algorithms [S1, unofficial]. The approach relies on the property that if the isovalue lies within the range of scalar values at a cell's vertices, the isosurface must pass through that cell [S1, unofficial].

## Sources
[S1] Optimal hybrid memory constrained isosurface extraction, http://nbn-resolving.de/urn:nbn:de:bsz:352-130091, fetched 2026-10-30 (unofficial)
