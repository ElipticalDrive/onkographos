# Minimal Seed Set Extraction

Also called: Contour tree seed set computation, Greedy Seed Set Algorithm for Isosurface Traversal, Minimal Seed Set, Seed Set, Sweep algorithm for small seed sets

## Overview
Minimal Seed Set Extraction computes a small subset of mesh cells (seeds) such that every possible isosurface contour of a scalar field passes through at least one seed, enabling complete isosurface traversal connectivity [S1]. It differs from global optimization approaches like [Minimum Size Seed Set Selection via Min-Cost Flow](24423-minimum-size-seed-set-selection-via-min-cost-flow.md) by using a greedy sweep algorithm that guarantees a seed set with at most $b$ more seeds than the optimum, where $b$ is the number of bifurcations in the contour tree [S1]. It builds on [Contour Tree](9312-contour-tree.md) by operating directly on the topological structure to determine coverage [S1].

## How it works
**Inputs:** A contour tree $\mathcal{T}$ derived from a scalar field mesh, where nodes represent critical points or regions of constant value, and edges (superarcs) represent monotonic paths between them [S1]. The tree is traversed from high to low values [S1].
**Outputs:** A global set $S$ of seed cells (triangles in 2D, tetrahedra in 3D) sufficient to generate all possible contours [S2].

**Data Structures:**
*   **Global Set $S$:** Stores the final selected seeds [S1].
*   **Active Sets $S_a, C_a$:** For each active superarc $a$ (passed its upper node but not its lower node), maintain:
    *   $S_a$: Subset of active seeds covering $a$. Contains only "deepest going" seeds. If $s, s' \in \hat{S}_a$ and $s$ is an ancestor of $s'$, $s \notin S_a$ [S1].
    *   $C_a$: Subset of active candidate seeds covering $a$. Contains only deepest candidates that go deeper than any seed in $S_a$. If $c, c' \in \hat{C}_a$ and $s \in S_a$, if $c$ is an ancestor of $c'$ or $s$, $c \notin C_a$ [S1].
*   **Binary Search Trees (BSTs):** $S_a$ and $C_a$ are stored in balanced BSTs ordered by the "first number" assigned to the lower endpoints of the segments [S1]. The points formed by (first number, second number) of lower endpoints form a "staircase" shape, ensuring no ancestor/predecessor relationships exist within the set [S1].
*   **Heap:** A min-heap on the lower endpoints of candidates in $C_a$, with cross-pointers to the BST nodes, allowing efficient extraction of the candidate with the lowest lower endpoint [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize global set $S = \emptyset$ [S1].
2.  **Sweep:** Traverse nodes of $\mathcal{T}$ from highest to lowest value [S1]. Handle events:
    *   **Source Event:** For a superarc $a$ starting at a source node, initialize $S_a = \emptyset$ and $C_a = \emptyset$ ($O(1)$) [S1]. Proceed as a normal node.
    *   **Normal Node $v$:**
        1.  **Candidate Update:** For each segment $s$ starting at $v$ with lower endpoint $u$:
            *   Query $S_a$ for ancestor of $u$. If found, discard $s$.
            *   Query $C_a$ for ancestor of $u$. If found, discard $s$.
            *   Query $C_a$ for descendant of $u$. If found (at most one), replace that candidate with $s$ [S1].
            *   If no ancestor/descendant relation, insert $s$ into BST and heap for $C_a$ [S1].
        2.  **Coverage Check:** Test if the arc starting at $v$ is covered by $S_a$ [S1].
            *   If $|S_a| > 1$, the arc is surely covered (endpoints lie in different subtrees below bifurcations) [S1].
            *   If $|S_a| = 1$, check if the segment in $S_a$ ends at $v$ [S1]. If yes, remove it from $S_a$ and choose a new seed [S1].
        3.  **Choosing New Seed:** If a new seed is needed:
            *   Extract candidate with lowest lower endpoint from heap $C_a$ [S1].
            *   Remove from BST $C_a$ using cross-pointers [S1].
            *   Insert this candidate into $S_a$ and global set $S$ [S1].
    *   **Sink Event:** Remove sets $S_a$ and $C_a$ for the superarc ending at the sink [S1].
    *   **Junction - Merge Decision:** For incoming arcs $a$ and $b$, compare $|S_a| + |C_a|$ and $|S_b| + |C_b|$. Assume $|S_a| + |C_a|$ is smaller. Merge $S_a$ into $S_b$ [S1].
    *   **Junction - Merge Seeds:** For each seed $s \in S_a$ with lower endpoint $u$:
        1.  Query $S_b$ for ancestor/descendant of $u$ [S1]. If ancestor, do nothing. If descendant of $s' \in S_b$, replace $s'$ with $s$ [S1]. If no relation, insert $s$ into $S_b$.
        2.  If $s$ is stored in $S_b$, query $C_b$ for descendant of $u$. If candidate $c$ has $u$ as ancestor, remove $c$ from $C_b$ [S1].
    *   **Junction - Merge Candidates:** For each candidate $c \in C_a$ with lower endpoint $u$:
        1.  Query $S_{a,b}$ for ancestor of $u$. If found, discard $c$.
        2.  Query $C_b$ for ancestor/descendant of $u$. If ancestor, discard $c$. If descendant of $c' \in C_b$, replace $c'$ with $c$. If no relation, insert $c$ into $C_b$ [S1].
    *   **Bifurcation - Split Decision:** Split active seeds $S_a$ into $S_b$ (left) and $S_{b'}$ (right). Lower endpoints in $S_b$ have smaller first numbers than $S_{b'}$. Test segments in $S_a$ from low/high ends to find the smaller resulting set in $O(\min(|S_b|, |S_{b'}|))$ time [S1].
    *   **Bifurcation - Split Execution:** Extract seeds for the smaller set from $S_a$ and insert into new set. Time: $O(\min(|S_b|, |S_{b'}|) \log n)$. Repeat for candidates $C_a$ to get $C_b, C_{b'}$ [S1].
    *   **Bifurcation - Processing:** Process current node twice as a normal node: once for left subtree arcs/segments, once for right subtree [S1].

**Formulas:**
*   Approximation Guarantee: $|S| \le |S_{\text{opt}}| + b$, where $b$ is the number of bifurcations [S1].
*   Time Complexity: $O(n \log n)$ for sources, sinks, and normal nodes. $O(n \log^2 n)$ for junctions and bifurcations in 2D [S1].
*   Space Complexity: $\Omega(t)$ where $t$ is the number of supernodes, and $O(n)$ as a trivial upper bound [S2].

**Parameters:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Junction Merge:** Cannot independently merge seeds and candidates. Must compare seeds in $S_a$ with candidates in $C_b$, and seeds in $S_b$ with candidates in $C_a$ to maintain the "deepest going" property [S1].
*   **Many-to-one Correspondence:** A single contour may intersect multiple seed cells (e.g., contour at height 3.5 intersects triangles A, C, and E), requiring visited flags to avoid extracting the same contour multiple times in 3D+ [S2].
*   **Worst-case Size:** Minimal seed set size can be $\Theta(n)$ even when contour tree size $t=1$ [S2].

## Subtopics

### [Bifurcation Cutting with Fake Sources](24422-bifurcation-cutting-with-fake-sources.md)
Simplifies contour trees with bifurcations by cutting loose branches, decomposing the tree into bifurcation-free subtrees to facilitate greedy strategies.

### [Minimum Size Seed Set Selection via Min-Cost Flow](24423-minimum-size-seed-set-selection-via-min-cost-flow.md)
Computes a minimum-size complete seed set by reducing the problem to a minimum cost flow problem, guaranteeing optimality at higher computational cost.

## Operating characteristics
*   **Time Complexity:** $O(n \log^2 n)$ for sources, sinks, normal nodes, junctions, and bifurcations in 2D [S1]. In higher dimensions, the approximation algorithm runs in $O(n^2)$ [S2]. The total time for sources, sinks, and normal nodes is $O(n \log n)$, while junctions and bifurcations contribute $O(n \log^2 n)$ [S1].
*   **Space Complexity:** $\Omega(t)$ where $t$ is the number of supernodes, and $O(n)$ as a trivial upper bound [S2]. Memory is proportional to the size of binary trees of all active superarcs, worst-case $O(n)$ [S1, S2].
*   **Approximation Guarantee:** The algorithm yields a seed set with at most $b$ more seeds than an optimum seed set, where $b$ is the number of bifurcations [S1]. An alternative approximation guarantee states no more than twice the minimum number of seed cells are chosen [S2].
*   **Strengths:** Linear storage, efficient sweep-based construction, good approximation for bifurcated trees.
*   **Limitations:** Seed set size can be large ($\Theta(n)$) even for simple topologies. Many-to-one correspondence between contours and seeds complicates extraction in 3D [S2].

## Background
The method originates from the work of van Kreveld et al., who presented a sweep algorithm for computing small seed sets for isosurface traversal [S1]. Subsequent work identified drawbacks such as many-to-one contour correspondence, leading to alternatives like path seeds [S2].

## Sources
[S1] Contour trees and small seed sets for isosurface traversal, https://doi.org/10.1145/262839.269238, fetched 2026-10-27
[S2] Path Seeds and Flexible Isosurfaces Using Topology for Exploratory Visualization, https://doi.org/10.2312/vissym/vissym03/049-058, fetched 2026-10-30
