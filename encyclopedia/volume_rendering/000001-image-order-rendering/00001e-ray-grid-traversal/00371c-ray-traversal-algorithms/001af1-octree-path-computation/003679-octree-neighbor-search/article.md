# Octree Neighbor Search

Also called: Get Neighbour Algorithm

## Overview
Octree Neighbor Search is an algorithm to find the adjacent cell 'a' sharing a specific face 'f' with a given cell 'c' in a generalized octree, handling cases where the neighbor might be at a different subdivision level [S1].

## How it works
**Inputs:** A cell `c` and a face `f` for which the neighbor is sought [S1].
**Outputs:** The adjacent cell `a` sharing face `f` with `c`, or `None` if no such cell exists [S1].

**Data Structures:**
*   **Cell Representation:** Cells store spatial coordinates and subdivision level, which are converted into Morton codes for neighbor access [S1].

**Steps:**
1.  **Get Level:** Determine the subdivision level of cell `c` [S1].
2.  **Get Coincident Face:** Determine the face of the neighbor that coincides with `f` (e.g., if `f` is `+x`, the coincident face is `-x`) [G].
3.  **Initialize Offset:** Set `offset` to 1 [S1].
4.  **Loop:** While `offset <= level`:
    a.  **Get Adjacent Cell by Face:** Calculate the Morton code of the potential neighbor `a` by obtaining the spatial coordinates of `c`, adding an offset in the direction of `f` at the scale of `offset`, and converting the result into a Morton code [S1].
    b.  **Check Existence:** Check if a cell `a` exists at the calculated Morton code [G].
    c.  **Get Cell Limits:** Get the geometric limit of cell `c` in the direction of `f` (`cellLimitC`) and the geometric limit of cell `a` in the direction of `coincidentFace` (`cellLimitA`) [S1].
    d.  **Verify Match:** If `cellLimitC == cellLimitA`, then `a` is the correct neighbor. Return `a` [S1].
    e.  **Increment Offset:** If limits do not match, increment `offset` by 1 and repeat the loop [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GetNeighbor(c, f):
    level = c['level']
    coincidentFace = GetCoincidentFace(f)
    offset = 1
    
    while offset <= level:
        a = GetAdjacentCellByFace(c, f, offset)
        if Exists(a):
            cellLimitC = GetCellLimitByFace(c, f)
            cellLimitA = GetCellLimitByFace(a, coincidentFace)
            if cellLimitC == cellLimitA:
                return a
        offset += 1
    return None

def GetCoincidentFace(f):
    return {'+x': '-x', '-x': '+x', '+y': '-y', '-y': '+y', '+z': '-z', '-z': '+z'}[f]

def GetAdjacentCellByFace(c, f, offset):
    # Source: "obtaining the spatial coordinates of the current cell, adding an offset
    # in the corresponding direction, and converting the spatial coordinates into a Morton code."
    spatial = MortonToSpatial(c['morton_code'], c['level'])
    spatial[f] += offset
    return SpatialToMorton(spatial)

def Exists(morton_code):
    return morton_code in octree_cells

def GetCellLimitByFace(cell, f):
    return cell['bounds'][f]

def MortonToSpatial(morton, level):
    # Standard Morton decoding [G]
    x, y, z = 0, 0, 0
    for i in range(level):
        x |= ((morton >> (3 * i)) & 1) << i
        y |= ((morton >> (3 * i + 1)) & 1) << i
        z |= ((morton >> (3 * i + 2)) & 1) << i
    return {'x': x, 'y': y, 'z': z}

def SpatialToMorton(spatial):
    # Standard Morton encoding [G]
    x, y, z = spatial['x'], spatial['y'], spatial['z']
    m = 0
    for i in range(32):
        m |= (x & 1) << (3 * i)
        m |= (y & 1) << (3 * i + 1)
        m |= (z & 1) << (3 * i + 2)
        x >>= 1; y >>= 1; z >>= 1
    return m
```

**Parameters:**
*   `offset`: Starts at 1. The maximum value is bounded by the subdivision level of the input cell `c` [S1].

**Edge Cases and Pitfalls:**
*   **Anisotropic Subdivision:** The method handles irregular subdivision by checking geometric limits rather than assuming uniform grid structure [S1].
*   **No Neighbor:** If the loop completes without finding a matching neighbor, the function returns `None`, indicating no adjacent cell exists in that direction [S1].
*   **Precision:** The method relies on exact geometric limit comparison. Floating-point precision issues may arise if limits are not computed consistently [G].

## Subtopics

### [Indirect Neighbor Search](14139-indirect-neighbor-search.md)
Indirect Neighbor Search computes the set of neighbors for the three faces of a cell $c$ that are not covered by direct neighbors. These neighbors are separated from $c$ by splitting planes located deeper in the octree hierarchy. While Direct Neighbor Search handles the immediate vicinity resulting from the last three splitting steps, Indirect Neighbor Search handles the remaining faces by traversing the tree structure to find cells or planes on the opposite side of bounding splitting planes. It is the second phase of the complete neighborhood computation in generalized octrees.

### [Plücker-based Neighbor Search](24100-pl-cker-based-neighbor-search.md)
Plücker-based Neighbor Search is an octree traversal algorithm that moves from cell to cell using leaf connectivity (face neighbors) rather than tree hierarchy, utilizing Plücker coordinates to determine the exit face without division or branching. It solves the problem of efficient ray traversal in generalized octrees by offering constant-time neighbor access and drastically reduced branching compared to traditional depth-first or breadth-first methods. Unlike [Indirect Neighbor Search](14139-indirect-neighbor-search.md), which may involve indirect lookups or hierarchical navigation, this method relies on direct adjacency lists stored in leaf nodes, making it suitable for massively parallel platforms where memory latency and branch divergence are bottlenecks.

### Hong Implicit Neighbor Octree
Generate fragments corresponding to rays intersecting the cell [S2, unofficial].

### Octree Border Transfer
A 6-pass process to transfer surface attribute and light information across octree borders [S3, unofficial]. Execute 6 passes in the directions: -x, +x, -y, +y, -z, +z [S3, unofficial]. In each pass, add the neighbor's value, then copy back [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The loop runs at most `level` times, where `level` is the subdivision depth of the input cell `c`. Each iteration involves constant-time geometric limit checks and Morton code calculations, yielding $O(\text{level})$ complexity [S1].
*   **Memory Complexity:** The algorithm requires $O(1)$ additional memory beyond the cell data structures [G].
*   **Strengths:** Handles anisotropic and irregular octrees effectively by relying on geometric limits rather than rigid grid assumptions [S1].
*   **Limitations:** Requires efficient implementation of neighbor lookup and geometric limit retrieval.
*   **When to Use:** When accessing neighbors in a generalized octree where cells may have different subdivision levels [S1].
*   **When Not to Use:** For regular, uniform grids where direct index arithmetic is sufficient and faster [G].

## Background
The algorithm was described by Ricardo Uribe Lobello, Florence Denis, and Florent Dupont in their work on adaptive surface extraction from anisotropic volumetric data [S1]. It was developed to support contouring on generalized octrees, where standard neighbor access methods fail due to irregular subdivision [S1].

## Sources
[S1] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S3] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
