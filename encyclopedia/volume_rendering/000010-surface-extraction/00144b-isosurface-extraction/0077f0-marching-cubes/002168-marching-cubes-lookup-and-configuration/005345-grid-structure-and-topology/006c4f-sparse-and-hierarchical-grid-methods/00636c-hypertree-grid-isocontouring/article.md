# Hypertree Grid Isocontouring

Also called: Dual-based isocontouring for hypertree grids, Native isocontour filter

## Overview
Hypertree Grid Isocontouring is a method for generating isocontours on hypertree grids (adaptive mesh refinement with rectilinear geometry) using a dual-based approach to avoid the prohibitive memory and time costs of subdividing general polyhedra into simplices [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G] and operates directly on the hierarchical tree structure, distinguishing it from sibling methods like [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md) and [Dual Marching Cuboids](11163-dual-marching-cuboids.md) that typically require uniform or semi-uniform grid decompositions, and unlike [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md), it handles level-of-detail boundaries via recursive traversal guided by sign arrays rather than transition cells [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A hypertree grid $H$ with $n_v$ vertices, a scalar field defined on cell centers, and an array $C$ of isovalues [S1, unofficial].
*   **Output:** A set of isocontours (polygons/lines) generated via dual cell construction and Marching Cubes lookup [S1, unofficial].

**Data Structures:**
1.  **Sign Array ($S_j$):** For each isovalue $C[j]$ where $j \in \{1, \dots, |C|\}$, a Boolean array of length $n_v$ [S1, unofficial]. $S_j[v]$ is `True` if the cell-centered value at vertex $v$ is greater than $C[j]$, and `False` otherwise [S1, unofficial].
2.  **Truth Array ($T$):** A single Boolean array of length $n_v$, global to all isocontours [S1, unofficial]. $T[v]$ is `True` if vertex $v$ is intercepted by at least one isocontour (requiring dual cell generation), and `False` otherwise [S1, unofficial].

**Pre-processing:**
The algorithm populates $S_j$ and $T$ for every cursor position $c$ in $H$ using `RecursivelyPreProcessTree(c)` [S1, unofficial].
*   **Coarse Node Logic:** If $c$ is coarse, $T[c]$ is `True` only if its descent contains at least two leaf cells with opposed signs; in this case, $S_j[c]$ values are irrelevant [S1, unofficial]. If $c$ is coarse and $T[c]$ is `False`, the entire descent has the same sign; $S_j[c]$ stores this sign, and $T[c]$ is `False` [S1, unofficial].
*   **Leaf Node Logic:** If $c$ is a leaf, $T[c]$ is assigned `False` by default (not meaningful); $S_j[c]$ values are relevant and store the sign relative to each isovalue [S1, unofficial].
*   **Masked Cells:** Masked cells are excluded from traversal and sign evaluation [S1, unofficial].

**Contouring Stage:**
The main processing phase executes `RecursivelyProcessTree(s)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global arrays initialized before processing
S = [None] * len(C)  # List of sign arrays, one per isovalue
T = [False] * n_v    # Truth array, global to all isocontours

# Helper definitions (standard tree/grid operations)
def IsLeaf(node): return node.depth == max_depth
def Masked(node): return node.flags & MASKED
def GetGlobalIndex(node): return node.global_index
def GetNeighborGlobalIndex(node, direction): return node.neighbors[direction].global_index
def IsOwner(node, vertex_index): return vertex_index in node.vertices
def GenerateDualCell(node, vertex_index): return compute_dual_geometry(node, vertex_index)
def MarchingCube(dual_cell, isovalue_index): return lookup_marching_cubes_case(dual_cell, S[isovalue_index])
def GetChild(node, child_index): return node.children[child_index]
def FieldValue(node): return node.cell_center_value

def RecursivelyPreProcessTree(c):
    if IsLeaf(c):
        if not Masked(c):
            for i in range(2**d):
                if IsOwner(c, i):
                    for j in range(len(C)):
                        S[j][GetGlobalIndex(c)] = (FieldValue(c) > C[j])
        return

    # Coarse node logic
    i = GetGlobalIndex(c)
    has_opposed = False
    first_sign = None
    # Standard tree traversal to collect leaf nodes in the descent [G]
    for leaf in TraverseLeaves(c):
        if Masked(leaf):
            continue
        leaf_idx = GetGlobalIndex(leaf)
        for j in range(len(C)):
            sign = S[j][leaf_idx]
            if first_sign is None:
                first_sign = sign
            elif sign != first_sign:
                has_opposed = True
                break
        if has_opposed:
            break

    if has_opposed:
        T[i] = True
    else:
        T[i] = False
        for j in range(len(C)):
            S[j][i] = first_sign

def RecursivelyProcessTree(s):
    if IsLeaf(s):
        if not Masked(s):
            for i in range(2**d):
                if IsOwner(s, i):
                    D = GenerateDualCell(s, i)
                    for j in range(len(C)):
                        MarchingCube(D, j)
        return

    i = GetGlobalIndex(s)
    for j in range(len(C)):
        for k in range(2**d):
            l = GetNeighborGlobalIndex(s, k)
            if T[i] or T[l] or S[j][i] != S[j][l]:
                for k_child in range(2**d):
                    RecursivelyProcessTree(GetChild(s, k_child))
                return
```

**Parameters:**
*   $C$: Array of isovalues. The algorithm generates $|C|$ Boolean sign arrays [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Geometric Oddities:** Near non-convexities caused by masked cells, the implementation uses a non-adjusted dual; the isocontours are topologically correct but do not intercept the primal boundary, leading to geometric artifacts [S1, unofficial].
*   **Masked Cells:** Masked cells are excluded from the traversal, requiring the dual generation to handle resulting non-convex boundaries without full geometric adjustment [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm avoids subdividing polyhedra into simplices, which is prohibitive in memory and time for general polyhedral meshes [S1, unofficial]. The pre-selection criterion allows skipping large parts of the tree that do not intersect any isosurface [S1, unofficial].
*   **Memory Complexity:** Uses $O(n_v \cdot |C|)$ for sign arrays and $O(n_v)$ for the truth array, where $n_v$ is the number of vertices in the hypertree grid [S1, unofficial].
*   **Strengths:** Efficient for large-scale, tree-based adaptive mesh refinement simulations with rectilinear geometry; avoids the complexity of simplex subdivision [S1, unofficial].
*   **Limitations:** Geometric inaccuracies near masked cells due to non-adjusted duals; the method is specific to hypertree grids and may not generalize to arbitrary polyhedral meshes without modification [S1, unofficial].

## Background
The method was introduced in the context of efficient visualization and analysis of large-scale, tree-based adaptive mesh refinement (AMR) simulations with rectilinear geometry [S1, unofficial]. It addresses the limitations of canonical approaches that subdivide polyhedra into simplices, which are computationally expensive for general polyhedral meshes [S1, unofficial]. The approach leverages the hierarchical nature of hypertree grids to perform pre-selection of cells that may be intercepted by an isocontour, thereby reducing the computational load [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
