# Path Seeds

Also called: First Steps

## Overview
Path seeds are a method for generating isosurface seeds directly from a contour tree at runtime, replacing pre-computed minimal seed sets [S1]. This approach reduces memory overhead and pre-processing time while maintaining a one-to-one correspondence between contours, isosurface seeds, and superarcs of the contour tree [S1]. It sets itself apart from minimal seed sets (van Kreveld et al.) by storing only the initial edge from critical points, achieving provably minimal storage complexity of $\Theta(t)$ where $t$ is the number of branches, rather than potentially $\Theta(n)$ [S1]. Unlike the [Reeb Graph](9315-reeb-graph.md) or [Contour-Tree-Defined Segmentation](11672-contour-tree-defined-segmentation.md), it focuses on on-demand contour extraction rather than global topology simplification or segmentation, and builds on the [Contour Tree](9312-contour-tree.md) framework [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar field defined on a mesh (vertices and edges), and the contour tree containing critical points and superarcs [S1].
*   **Output:** A set of "path seeds" (edges) stored within the contour tree structure, which generate specific isosurface contours on demand [S1].

**Data Structures**
The method integrates with the standard contour tree construction algorithm (Carr, Snoeyink & Axen [S1]). The key data structures are the **Join Tree** and **Split Tree**, which are merged to form the **Contour Tree** [S1].
*   **Join Tree:** Constructed by sweeping from high to low isovalues [S1]. It uses Tarjan’s Union-Find structure to track connected components of the super-level set $\{x : f(x) \geq h\}$ [S1].
*   **Split Tree:** Constructed by sweeping from low to high isovalues (or identifying splits) [S1]. It identifies split points where components separate and stores ascending edges from those points as path seeds [S1].
*   **Path Seed Storage:** For each superarc in the contour tree, the algorithm stores a single edge, referred to as the "first step" or "path seed" [S1]. This edge originates at a critical point (local extremum or saddle) and ascends into the first non-critical vertex along the monotone path corresponding to that superarc [S1].

**Steps**
1.  **Construct Join Tree:**
    *   Sweep isovalues from high to low [S1].
    *   Use Tarjan’s Union-Find structure to determine connected components of the super-level set $\{x : f(x) \geq h\}$ [S1].
    *   When a vertex $v$ is added to the Union-Find, identify edges ascending from $v$ into the connected components that are merging [S1].
    *   Specifically, if adding $v$ causes two previously disjoint components to merge, identify the edges from $v$ into these components [S1].
    *   Store these edges as path seeds in the Join Tree [S1].
2.  **Construct Split Tree:**
    *   Sweep isovalues from low to high (or identify splits) [S1].
    *   Identify split points where components separate [S1].
    *   Store ascending edges from split points as path seeds in the Split Tree [S1].
3.  **Merge Trees:**
    *   Merge the Join Tree and Split Tree to obtain the Contour Tree [S1].
    *   Transfer the stored path seeds from the Join and Split Trees to the corresponding superarcs in the Contour Tree [S1].
4.  **Runtime Extraction:**
    *   To extract a contour for a specific isovalue $h$ along a superarc:
    *   Start at the stored path seed edge (the "first step") originating from the critical point associated with that superarc [S1].
    *   Follow the path through the mesh (ascending or descending as defined by the superarc) until the desired isovalue $h$ is reached [S1].

**Formulas and Definitions**
*   **Path Seed:** The first edge $(v, u)$ from a critical point $v$ to a non-critical vertex $u$ along a monotone path corresponding to a superarc [S1].
*   **Storage Complexity:** $\Theta(t)$, where $t$ is the number of supernodes/branches in the contour tree [S1]. This is provably minimal because distinct seeds are required for each branch at any fork in the contour tree [S1].
*   **Construction Cost:** $O(n \log n + t\alpha(t))$, where $n$ is the number of vertices and $\alpha(t)$ is the inverse Ackermann function [S1]. This is the same asymptotic cost as the contour tree algorithm itself, with constant cost per edge for seed extraction [S1].

**Parameters and Edge Cases**
*   **Path Choice:** The path need not extend to a local extremum, need not take the steepest ascent, and need not terminate at a critical point [S1]. Any monotone path from the critical point along the superarc is valid because all ascending edges from a non-critical vertex pass through the same set of contours [S1].
*   **Runtime Cost:** While storage is minimal, extracting the full contour on demand can cost $\Omega(n)$ in the worst case for triangulation, though this is typically dwarfed by the cost of the actual contour extraction $O(N^{(d-1)/d})$ [S1].
*   **Precision:** The method relies on exact topological correspondence between seeds and surface components [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class UnionFind:
    def __init__(self, elements):
        self.parent = {e: e for e in elements}
        self.rank = {e: 0 for e in elements}
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry: return
        if self.rank[rx] < self.rank[ry]: rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]: self.rank[rx] += 1

def generate_path_seeds(vertices, edges, scalar_field):
    # Build adjacency for runtime extraction
    adjacency = {v: [] for v in vertices}
    for u, w in edges:
        adjacency[u].append(w)
        adjacency[w].append(u)

    # Join Tree: sweep high to low
    sorted_vertices_desc = sorted(vertices, key=lambda v: scalar_field[v], reverse=True)
    uf_join = UnionFind(vertices)
    join_seeds = {}

    for v in sorted_vertices_desc:
        v_val = scalar_field[v]
        higher_neighbors = [u for u in adjacency[v] if scalar_field[u] > v_val]
        components = {}
        for u in higher_neighbors:
            root = uf_join.find(u)
            components.setdefault(root, []).append(u)
        if len(components) > 1:
            seeds = []
            for root, neighbor_list in components.items():
                seeds.append((v, neighbor_list[0]))
            join_seeds[v] = seeds
        for u in higher_neighbors:
            uf_join.union(v, u)

    # Split Tree: sweep low to high
    sorted_vertices_asc = sorted(vertices, key=lambda v: scalar_field[v])
    uf_split = UnionFind(vertices)
    split_seeds = {}

    for v in sorted_vertices_asc:
        v_val = scalar_field[v]
        lower_neighbors = [u for u in adjacency[v] if scalar_field[u] < v_val]
        components = {}
        for u in lower_neighbors:
            root = uf_split.find(u)
            components.setdefault(root, []).append(u)
        if len(components) > 1:
            seeds = []
            for root, neighbor_list in components.items():
                seeds.append((v, neighbor_list[0]))
            split_seeds[v] = seeds
        for u in lower_neighbors:
            uf_split.union(v, u)

    # Merge Join and Split Trees to form Contour Tree
    contour_tree = {}
    for v, seeds in join_seeds.items():
        contour_tree[v] = seeds
    for v, seeds in split_seeds.items():
        contour_tree[v] = seeds
    return contour_tree, adjacency

def extract_contour(contour_tree, adjacency, scalar_field, critical_point, target_isovalue, direction):
    # Retrieve the path seed (first step edge) for the superarc
    seeds = contour_tree.get(critical_point)
    if not seeds:
        return []
    seed_edge = seeds[0]
    current = seed_edge[1]
    path = [seed_edge]
    # Follow the path through the mesh until the desired isovalue is reached
    while abs(scalar_field[current] - target_isovalue) > 1e-9:
        next_v = None
        for neighbor in adjacency[current]:
            if direction * (scalar_field[neighbor] - scalar_field[current]) > 0:
                next_v = neighbor
                break
        if next_v is None:
            break
        path.append((current, next_v))
        current = next_v
    return path
```

## Operating characteristics
*   **Time Complexity:** Asymptotic construction cost is $O(n \log n + t\alpha(t))$, identical to the contour tree algorithm [S1]. Runtime extraction cost depends on the path length but is generally efficient for visualization purposes [S1].
*   **Memory Complexity:** $\Theta(t)$, where $t$ is the number of branches in the contour tree [S1]. This is provably minimal and significantly cheaper than minimal seed sets, which can be $\Theta(n)$ in higher dimensions [S1].
*   **Strengths:** Reduces memory overhead and pre-processing time [S1]. Guarantees a 1-1 correspondence between contours, seeds, and superarcs, enabling individual contour tracking and annotation [S1].
*   **Limitations:** Requires the contour tree to be constructed first [S1]. Runtime extraction adds a small overhead compared to pre-computed seeds, though this is negligible compared to full isosurface extraction [S1].

## Background
Path seeds were introduced in the context of exploratory visualization using topology [S1]. The method was proposed to replace the minimal seed set approach of van Kreveld et al. [S1]. It integrates seed generation directly with the contour tree construction algorithm of Carr, Snoeyink & Axen [S1]. The technique enables "flexible isosurfaces," allowing users to select, manipulate, and annotate individual contours at different isovalue levels, generalizing the concept of a single isosurface [S1].

## Sources
[S1] Path Seeds and Flexible Isosurfaces Using Topology for Exploratory Visualization, https://doi.org/10.2312/vissym/vissym03/049-058, fetched 2026-10-30
