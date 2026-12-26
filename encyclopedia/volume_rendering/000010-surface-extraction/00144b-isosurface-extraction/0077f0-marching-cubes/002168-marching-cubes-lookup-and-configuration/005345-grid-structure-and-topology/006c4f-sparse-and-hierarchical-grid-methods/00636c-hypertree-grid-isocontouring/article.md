# Hypertree Grid Isocontouring

Also called: Dual-based isocontouring for hypertree grids, Native isocontour filter

## Overview
Hypertree Grid Isocontouring generates isocontours on hypertree grids (adaptive mesh refinement with rectilinear geometry) using a dual-based approach to avoid the prohibitive memory and time costs of subdividing general polyhedra into simplices [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G] and operates directly on the hierarchical tree structure, distinguishing it from siblings like [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md) and [Dual Marching Cuboids](11163-dual-marching-cuboids.md) that require uniform decompositions, and unlike [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md), it handles level-of-detail boundaries via recursive traversal guided by sign arrays rather than transition cells [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A hypertree grid $H$ with $n_v$ vertices, a scalar field defined on cell centers, and an array $C$ of isovalues [S1, unofficial].
*   **Output:** A set of isocontours (polygons/lines) generated via dual cell construction and Marching Cubes lookup [S1, unofficial].

**Data Structures:**
1.  **Sign Array ($S_j$):** For each isovalue $C[j]$ where $j \in \{0, \dots, |C|-1\}$, a Boolean array of length $n_v$ [S1, unofficial]. $S_j[v]$ is `True` if the cell-centered value at vertex $v$ is greater than $C[j]$, and `False` otherwise [S1, unofficial].
2.  **Truth Array ($T$):** A single Boolean array of length $n_v$, global to all isocontours [S1, unofficial]. $T[v]$ is `True` if vertex $v$ is intercepted by at least one isocontour (requiring dual cell generation), and `False` otherwise [S1, unofficial].

**Pre-processing:**
The algorithm populates $S_j$ and $T$ for every cursor position $c$ in $H$ via `RecursivelyPreProcessTree(c)` [S1, unofficial]. If $c$ is coarse, $T[c]$ is `True` only if its descent contains at least two leaf cells with opposed signs; in this case, $S_j[c]$ values are irrelevant [S1, unofficial]. If $c$ is coarse and $T[c]$ is `False`, the entire descent has the same sign; $S_j[c]$ stores this sign, and $T[c]$ is `False` [S1, unofficial]. If $c$ is a leaf, $T[c]$ is assigned `False` by default; $S_j[c]$ values are relevant and store the sign relative to each isovalue [S1, unofficial]. Masked cells are excluded from traversal and sign evaluation [S1, unofficial].

**Contouring Stage:**
The main processing phase executes `RecursivelyProcessTree(s)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state
n_v = ...  # Total number of vertices in the hypertree grid
C = [...]  # Array of isovalues
d = 2      # Spatial dimension (2D or 3D)
S = [[False] * n_v for _ in range(len(C))]  # Sign arrays
T = [False] * n_v  # Truth array

def IsLeaf(node): return node.is_leaf
def IsMasked(node): return node.is_masked
def GetGlobalIndex(node): return node.global_index
def GetNeighborGlobalIndex(node, dir_idx):
    neighbor = node.neighbors[dir_idx]
    return neighbor.global_index if neighbor else -1
def IsOwner(node, vertex_idx): return vertex_idx in node.vertex_indices
def GenerateDualCell(node, vertex_idx): return node.compute_dual_geometry(vertex_idx)
def MarchingCubeLookup(dual_cell, sign_array): return standard_marching_cubes(dual_cell, sign_array)
def GetChild(node, child_idx): return node.children[child_idx]

def RecursivelyPreProcessTree(c):
    if IsLeaf(c):
        if not IsMasked(c):
            idx = GetGlobalIndex(c)
            val = c.cell_center_value
            for j in range(len(C)):
                S[j][idx] = (val > C[j])
        return

    idx = GetGlobalIndex(c)
    has_opposed = False
    first_sign = None
    stack = [c]
    while stack:
        curr = stack.pop()
        if IsLeaf(curr):
            if not IsMasked(curr):
                leaf_idx = GetGlobalIndex(curr)
                for j in range(len(C)):
                    sign = S[j][leaf_idx]
                    if first_sign is None:
                        first_sign = sign
                    elif sign != first_sign:
                        has_opposed = True
                        break
                if has_opposed: break
            continue
        for child in curr.children:
            stack.append(child)
        if has_opposed: break

    if has_opposed:
        T[idx] = True
    else:
        T[idx] = False
        if first_sign is not None:
            for j in range(len(C)):
                S[j][idx] = first_sign

def RecursivelyProcessTree(s):
    if IsLeaf(s):
        if not IsMasked(s):
            for i in range(2**d):
                if IsOwner(s, i):
                    D = GenerateDualCell(s, i)
                    for j in range(len(C)):
                        MarchingCubeLookup(D, S[j])
        return

    idx = GetGlobalIndex(s)
    for j in range(len(C)):
        for k in range(2**d):
            l = GetNeighborGlobalIndex(s, k)
            if l == -1: continue
            if T[idx] or T[l] or S[j][idx] != S[j][l]:
                for child_idx in range(2**d):
                    RecursivelyProcessTree(GetChild(s, child_idx))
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
