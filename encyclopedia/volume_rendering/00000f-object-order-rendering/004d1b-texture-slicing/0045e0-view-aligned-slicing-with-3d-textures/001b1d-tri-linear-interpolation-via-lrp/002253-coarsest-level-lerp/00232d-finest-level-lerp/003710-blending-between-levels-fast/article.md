# Blending Between Levels (Fast)
Also called: blendFast

## Overview
Blending Between Levels (Fast) is an optimized continuous volume rendering method that resolves visual discontinuities inherent in selecting a single discrete level of detail for adaptive datasets [S1, unofficial]. Unlike [Blending Between Levels (Naive)](8950-blending-between-levels-naive.md), which iterates sequentially from the coarsest level upwards, this method starts at the leaf level and blends both upwards (to finer levels) and downwards (to coarser levels) until fully transparent or opaque boundaries are found [S1, unofficial]. This bidirectional approach reduces computational cost compared to the naive method [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A query point $P$ in 3D space [S1, unofficial].
- Output: A blended scalar value $f$ [S1, unofficial].

**Data Structures:**
- **Leaf Cell $C$**: The finest-level cell containing $P$ [S1, unofficial].
- **Dual Cell $D$**: The logical dual cell at level $C.l$ containing $P$ [S1, unofficial].
- **Virtual vs. Leaf Vertices**: Vertices of a dual cell are classified as "leaf" (actual data exists) or "virtual" (no data, transparent) [S1, unofficial].
- **Lerp Operations**:
  - $D.lerp(P)$: Returns the trilinearly interpolated value $f_l$ at $P$ for level $l$ [S1, unofficial].
  - $D.lerpAlpha(P)$: Returns the interpolated opacity $\alpha_l$ at $P$, based on the presence of actual cells (opaque) vs. virtual cells (transparent) [S1, unofficial].

**Numbered Steps:**
1. Find leaf cell $C$ of $P$ [S1, unofficial].
2. Find dual cell $D$ of $C.l$ at $P$ [S1, unofficial].
3. Compute initial $f = D.lerp(P)$ [S1, unofficial].
4. Blend towards finer levels: Initialize $D' = D$ [S1, unofficial]. Loop $l$ from $C.l + 1$ to $MAX\_LEVEL$. If all vertices of $D'$ are leaves, break [S1, unofficial]. Find dual cell $D'$ for level $l$. Get $(f_l, a_l)$ from $D'.lerp(P)$. Update $f = a_l \cdot f_l + (1 - a_l) \cdot f$ [S1, unofficial].
5. Blend towards coarser levels: If any vertices in $D$ are virtual, compute $a = D.lerpAlpha(P)$ [S1, unofficial]. Update $f = f \cdot a$. Loop $l$ from $C.l - 1$ to $0$. Find dual cell $D'$ for level $l$. Update $f += (1 - a) \cdot D'.lerp(P)$. If all vertices in $D'$ exist, break. Update $a += (1 - a) \cdot D'.lerpAlpha(P)$ [S1, unofficial].
6. Return $f$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blendFast(P, MAX_LEVEL):
    # Standard hierarchical grid traversal to find the finest cell containing P [G]
    C = findLeafCell(P)
    # Construct the 8-vertex dual cell at level C.l containing P [G]
    D = findDualCell(C.l, P)
    f = D.lerp(P)

    D_prime = D
    for l in range(C.l + 1, MAX_LEVEL + 1):
        if all_vertices_are_leaves(D_prime):
            break
        D_prime = findDualCell(l, P)
        f_l, a_l = D_prime.lerp(P)
        f = a_l * f_l + (1 - a_l) * f

    if any_vertices_are_virtual(D):
        a = D.lerpAlpha(P)
        f = f * a
        for l in range(C.l - 1, -1, -1):
            D_prime = findDualCell(l, P)
            f += (1 - a) * D_prime.lerp(P)
            if all_vertices_are_leaves(D_prime):
                break
            a += (1 - a) * D_prime.lerpAlpha(P)

    return f

# Standard hierarchical grid operations [G]
def findLeafCell(P):
    # Traverse grid hierarchy from root to leaves until the finest cell containing P is found
    pass  # Implementation depends on specific AMR tree structure

def findDualCell(level, P):
    # Construct the logical dual cell (8 vertices) at the specified level containing P
    pass  # Implementation depends on specific AMR tree structure

def all_vertices_are_leaves(cell):
    # Check if all 8 vertices of the dual cell are leaf vertices
    pass  # Implementation depends on specific AMR tree structure

def any_vertices_are_virtual(cell):
    # Check if any vertex of the dual cell is virtual
    pass  # Implementation depends on specific AMR tree structure
```

**Parameters:**
- $MAX\_LEVEL$: The maximum level of the adaptive dataset [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundaries**: The method handles boundaries between different resolution levels smoothly by treating virtual cells as transparent [S1, unofficial].
- **Degenerate Input**: If $P$ lies exactly on a boundary where multiple levels have equal contribution, the dual cell selection logic ensures a consistent result based on the leaf cell containing $P$ [S1, unofficial].

## Subtopics

### [Blending Between Levels (Naive)](8950-blending-between-levels-naive.md)
A conceptually simpler but computationally more expensive method that iterates sequentially from level 0 to MAX_LEVEL. Choose this for debugging or when performance is not critical.

## Operating characteristics
- **Time Complexity**: The method iterates from the leaf level up to $MAX\_LEVEL$ and down to $0$, but breaks early if fully transparent or opaque levels are found [S1, unofficial]. In homogeneous regions, it behaves like trilinear interpolation on a single level [S1, unofficial]. Across boundaries, it blends multiple levels [S1, unofficial]. The worst-case complexity is proportional to the number of levels, but typically much less due to early termination [S1, unofficial].
- **Memory Complexity**: Requires storage for the adaptive mesh structure and dual cell lookups [S1, unofficial]. No additional significant memory overhead compared to naive blending [S1, unofficial].
- **Measured Performance**: Faster than [Blending Between Levels (Naive)](8950-blending-between-levels-naive.md) in most cases, especially in adaptive datasets with large variations in resolution [S1, unofficial].
- **Strengths**: Continuous blending, adaptive, efficient for volume rendering of adaptive mesh refinement data [S1, unofficial].
- **Limitations**: More complex implementation than naive blending [S1, unofficial]. Performance depends on the distribution of leaf cells [S1, unofficial].

## Background
The method was introduced for volume rendering of adaptive mesh refinement data to address the discontinuity problem of discrete level selection by treating virtual cells as transparent and actual cells as opaque, allowing for smooth blending between levels [S1, unofficial]. The "fast" variant optimizes the naive approach by starting at the leaf level and blending bidirectionally [S1, unofficial].

## Sources
[S1] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
