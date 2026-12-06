# Hypertree Grid Isocontouring

Also called: Dual-based isocontouring for hypertree grids, Native isocontour filter

## Overview
Hypertree Grid Isocontouring is a surface extraction method for hypertree grids, which are adaptive mesh refinement structures with rectilinear geometry [S1, unofficial]. It generates isocontours using a dual-based approach to avoid the prohibitive memory and time costs of subdividing general polyhedra into simplices [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A hypertree grid $H$ with $n_v$ vertices and an array $C$ of isovalues [S1, unofficial].
*   **Output:** A set of isocontours representing the surfaces where the field value equals the isovales in $C$ [S1, unofficial].

**Data Structures**
The method relies on two Boolean arrays of length $n_v$, indexed by vertex $v$:
1.  **Sign Array ($S_j$):** For each isovalue $C[j]$ (where $j \in \{0, \dots, |C|-1\}$), a Boolean array $S_j$ of length $n_v$. $S_j[v]$ is `True` if the cell-centered value at vertex $v$ is greater than $C[j]$, and `False` otherwise [S1, unofficial].
2.  **Truth Array ($T$):** A single Boolean array of length $n_v$, global to all isocontours. $T[v]$ is `True` if vertex $v$ is intercepted by at least one isocontour (i.e., requires dual cell generation), and `False` otherwise [S1, unofficial].

**Algorithm Steps**
The method executes two phases: pre-processing and contouring [S1, unofficial].

1.  **Pre-processing:** Determine the sign of each vertex relative to each isovalue and identify which cells contain an isocontour [S1, unofficial]. This is done using `RecursivelyPreProcessTree(c)` for every cursor position $c$ in $H$ [S1, unofficial].
    *   **Leaf Node Logic:** If $c$ is a leaf and not masked:
        *   $T[c]$ is assigned `False` by default (not meaningful for leaves) [S1, unofficial].
        *   $S_j[c]$ is computed for all $j$: compare the cell-centered value at $c$ with $C[j]$ [S1, unofficial].
    *   **Coarse Node Logic:** If $c$ is a coarse node:
        *   Check the descent of $c$. If the descent contains at least two leaf cells with opposed signs (relative to any isovalue), then $T[c]$ is `True`. In this case, $S_j[c]$ values are irrelevant [S1, unofficial].
        *   If $c$ is coarse and $T[c]$ is `False`, the entire descent has the same sign. $S_j[c]$ stores this sign (consistent with the leaves in the descent), and $T[c]$ is `False` [S1, unofficial].
    *   This stage requires no geometric or topological neighbor information, allowing the use of a lightweight cursor [S1, unofficial].

2.  **Contouring:** Traverse the tree to generate dual cells and apply Marching Cubes [S1, unofficial]. This is done using `RecursivelyProcessTree(s)` starting from the root [S1, unofficial].
    *   If $s$ is a leaf and not masked:
        *   For each dimension $i$ (owner check):
            *   Generate the dual cell $D$ for $s$ in dimension $i$ using `GenerateDualCell(s, i)` [S1, unofficial].
            *   For each isovalue $j$: Extract the isocontour $I$ from $D$ using `MarchingCube(D, j)` [S1, unofficial].
    *   If $s$ is a coarse node:
        *   Let $i$ be the global index of $s$ [S1, unofficial].
        *   For each isovalue $j$:
            *   For each neighbor direction $k$ (in $2^d$ directions):
                *   Let $l$ be the global index of the neighbor in direction $k$ [S1, unofficial].
                *   If $T[i]$ is `True` OR $T[l]$ is `True` OR $S_j[i] \neq S_j[l]$: Recursively call `RecursivelyProcessTree(GetChild(s, k'))` for each child $k'$ of $s$, then return to stop processing this branch further [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_tree(cursor, C, S, T):
    """Pre-processes the hypertree grid to populate Sign Arrays (S) and Truth Array (T)."""
    idx = cursor.get_global_index()
    if cursor.is_leaf():
        if not cursor.is_masked():
            for j in range(len(C)):
                val = cursor.get_cell_centered_value()
                S[j][idx] = val > C[j]
        # T[idx] remains False by default for leaves
        return

    # Coarse node logic: check descent for opposed signs
    has_opposed = False
    for j in range(len(C)):
        signs = set()
        # [G] Traverse leaves in descent to collect signs
        for leaf in cursor.get_leaves_in_descent():
            if not leaf.is_masked():
                signs.add(leaf.get_cell_centered_value() > C[j])
        if len(signs) > 1:
            has_opposed = True
            break

    if has_opposed:
        T[idx] = True
        # S[j][idx] values are irrelevant
    else:
        T[idx] = False
        for j in range(len(C)):
            for leaf in cursor.get_leaves_in_descent():
                if not leaf.is_masked():
                    S[j][idx] = leaf.get_cell_centered_value() > C[j]
                    break

def process_tree(node, C, S, T):
    """Recursively traverses the tree to generate dual cells and extract isocontours."""
    if node.is_leaf():
        if not node.is_masked():
            d = node.get_dimension()
            for i in range(2**d):
                if node.is_owner(i):
                    D = generate_dual_cell(node, i)
                    for j in range(len(C)):
                        marching_cubes(D, j)
        return

    idx = node.get_global_index()
    d = node.get_dimension()
    for j in range(len(C)):
        for k in range(2**d):
            neighbor = node.get_neighbor(k)
            if neighbor is not None:
                l = neighbor.get_global_index()
                if T[idx] or T[l] or S[j][idx] != S[j][l]:
                    for k_child in range(node.get_num_children()):
                        process_tree(node.get_child(k_child), C, S, T)
                    return
```

**Edge Cases and Pitfalls**
Geometric oddities occur near non-convexities caused by masked cells because the implementation uses a non-adjusted dual [S1, unofficial]. The isocontours are topologically correct but do not intercept the primal boundary [S1, unofficial].

## Operating characteristics

## Background

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
