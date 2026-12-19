# Minimum Size Seed Set Selection via Min-Cost Flow

Also called: Flow-based seed set selection, Min-Cost Flow Seed Selection, Minimum Cost Flow for Minimum Seed Set, Minimum Size Seed Set Computation, Optimal seed set via min-cost flow

## Overview
This method computes a minimum-size complete seed set for contour tracing by reducing the problem to a minimum cost flow problem on a derived flow network [S1]. A seed set is a subset of mesh cells such that every possible contour of the scalar function passes through at least one seed [S1]. While [Bifurcation Cutting with Fake Sources](24422-bifurcation-cutting-with-fake-sources.md) uses heuristic cuts, this method guarantees an optimal solution by solving a flow problem, at the cost of higher computational complexity [S1].

## How it works
**Inputs:**
1. A contour tree $\mathcal{T}$ of a scalar function on a mesh [S1].
2. The set of mesh cells, where each cell is represented as a segment connecting two nodes in $\mathcal{T}$ [S1].
3. The scalar height of each node in $\mathcal{T}$ [S1].

**Outputs:**
A minimum-size seed set $\mathcal{S}$, defined as the subset of mesh cell segments that have non-zero flow in the optimal solution [S1].

**Data Structures:**
The algorithm constructs a directed acyclic graph (DAG) $\mathcal{G}$ and a flow network $\mathcal{G}'$ [S1].

*   **Graph $\mathcal{G}$:**
    *   **Nodes:** All nodes from the contour tree $\mathcal{T}$ (maxima, minima, bifurcations, junctions, and regular vertices) [S1].
    *   **Arcs:** Directed edges from $\mathcal{T}$, oriented upward (from lower to higher scalar values) [S1].
    *   **Segments:** Directed edges representing mesh cells, oriented downward (from higher to lower scalar values). Each segment connects an ancestor node to a descendant node in $\mathcal{T}$ [S1].

*   **Flow Network $\mathcal{G}'$:**
    *   **Nodes:** All nodes in $\mathcal{G}$, plus a global source $\sigma$ and a global sink $\sigma'$ [S1].
    *   **Node Ordering:** Nodes are ordered by height. $\sigma$ is the highest node; $\sigma'$ is the lowest [S1].
    *   **Edges and Properties:**
        1.  **Segments from $\mathcal{G}$:** Directed downward (higher to lower) [S1]. Capacity $= 1$, Cost $= 1$ [S1].
        2.  **Arcs from $\mathcal{G}$:** Directed upward (lower to higher) [S1]. Capacity $= \infty$, Cost $= 0$ [S1].
        3.  **Source Segments:** From $\sigma$ to all maxima and bifurcations in $\mathcal{G}$ [S1]. Capacity $= 1$, Cost $= 0$ [S1].
        4.  **Sink Segments:** From all minima and junctions in $\mathcal{G}$ to $\sigma'$ [S1]. Capacity $= 1$, Cost $= 0$ [S1].

**Algorithm Steps:**
1.  **Construct $\mathcal{G}'$:** Build the flow network as defined above [S1].
2.  **Calculate Flow Value $f$:** Compute $f = (\text{number of maxima}) + (\text{number of bifurcations})$ [S1].
3.  **Solve Min-Cost Flow:** Solve the minimum cost flow problem on $\mathcal{G}'$ for a total flow value of $f$ using the successive shortest path algorithm [S1].
4.  **Extract Seed Set:** Identify $\mathcal{S}$ as the set of segments in $\mathcal{G}$ (mesh cells) that have a non-zero flow assignment in the solution [S1].

**Formulas:**
*   Let $f$ be the number of maxima plus the number of bifurcations [S1]. By Lemma 1, this equals the number of minima plus the number of junctions [S1].
*   The flow value from $\sigma$ to $\sigma'$ is $f$ [S1].
*   The cost of an integral solution equals the number of segments in the resulting seed set $\mathcal{S}$ [S1].

**Parameters:**
*   $f$: The total flow value, equal to the number of maxima plus the number of bifurcations [S1].
*   Algorithm: Successive shortest path algorithm [S1].

**Edge Cases and Pitfalls:**
*   **Integral Solution:** The algorithm requires an integral solution [S1]. The successive shortest path algorithm guarantees this because all capacities are integers (1 or $\infty$) and all costs are integers [S1].
*   **Graph Construction:** Segments must be correctly directed from higher to lower values [S1]. Arcs must be directed from lower to higher values [S1].
*   **Node Classification:** Correct identification of maxima, minima, bifurcations, and junctions is required to connect the source and sink correctly [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def compute_min_cost_flow_seed_set(contour_tree, mesh_cells):
    # Step 1: Construct Flow Network G'
    source = "sigma"
    sink = "sigma_prime"
    nodes = list(contour_tree.nodes) + [source, sink]
    node_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = [[] for _ in range(n)]

    def add_edge(u, v, cap, cost):
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])

    # Arcs from contour tree (upward, lower to higher)
    for arc in contour_tree.arcs:
        u, v = arc
        add_edge(node_idx[u], node_idx[v], float('inf'), 0)

    # Segments from mesh cells (downward, higher to lower)
    cell_indices = []
    for cell in mesh_cells:
        u, v = cell
        u_idx, v_idx = node_idx[u], node_idx[v]
        add_edge(u_idx, v_idx, 1, 1)
        cell_indices.append((u_idx, v_idx, cell))

    # Source and sink connections
    for node in contour_tree.get_maxima() + contour_tree.get_bifurcations():
        add_edge(node_idx[source], node_idx[node], 1, 0)
    for node in contour_tree.get_minima() + contour_tree.get_junctions():
        add_edge(node_idx[node], node_idx[sink], 1, 0)

    # Step 2: Calculate flow value f
    f = len(contour_tree.get_maxima()) + len(contour_tree.get_bifurcations())

    # Step 3: Solve Min-Cost Flow using Successive Shortest Path [G]
    flow_value = 0
    potentials = [0] * n

    while flow_value < f:
        dist = [float('inf')] * n
        prev_node = [-1] * n
        prev_edge = [-1] * n
        dist[node_idx[source]] = 0
        pq = [(0, node_idx[source])]

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]: continue
            for i, (v, cap, cost, _) in enumerate(adj[u]):
                if cap > 0:
                    rc = cost + potentials[u] - potentials[v]
                    if dist[u] + rc < dist[v]:
                        dist[v] = dist[u] + rc
                        prev_node[v] = u
                        prev_edge[v] = i
                        heapq.heappush(pq, (dist[v], v))

        if dist[node_idx[sink]] == float('inf'):
            raise ValueError("No augmenting path found.")

        for i in range(n):
            if dist[i] < float('inf'):
                potentials[i] += dist[i]

        # Augment flow (bottleneck is always 1 per evidence)
        flow_value += 1
        curr = node_idx[sink]
        while curr != node_idx[source]:
            p = prev_node[curr]
            e_idx = prev_edge[curr]
            adj[p][e_idx][1] -= 1
            rev_idx = adj[p][e_idx][3]
            adj[curr][rev_idx][1] += 1
            curr = p

    # Step 4: Extract Seed Set
    seed_set = set()
    for u_idx, v_idx, cell in cell_indices:
        for v, cap, cost, _ in adj[u_idx]:
            if v == v_idx and cost == 1 and cap == 0:
                seed_set.add(cell)
                break
    return seed_set
```

## Subtopics

### Approximate Small Seed Set Selection
A method to obtain a complete seed set at most twice the size of the minimum possible, using $O(n \log^2 n)$ time and linear storage [S1]. It takes the contour tree and the segments representing mesh cells as input [S1]. It is chosen when computational efficiency is prioritized over optimality [S1].

## Operating characteristics
**Time Complexity:**
$O(n^2 \log n)$, where $n$ is the number of nodes/elements in the contour tree/flow network [S1]. This is derived from running Dijkstra's algorithm in each of the $f$ iterations, where $f \le n$ [S1].

**Memory Complexity:**
$O(n)$ [S1].

**Strengths:**
*   Guarantees a minimum-size seed set [S1].
*   Polynomial time complexity [S1].

**Limitations:**
*   Higher time complexity ($O(n^2 \log n)$) compared to approximate methods ($O(n \log^2 n)$) [S1].
*   Requires constructing and solving a flow network, which adds implementation complexity [S1].

**When to use:**
Use when an optimal seed set is required and the dataset size allows for $O(n^2 \log n)$ computation [S1].

## Background
The method was introduced in the paper "Contour trees and small seed sets for isosurface traversal" [S1]. It builds on the concept of contour trees, which have been used in image processing and GIS research [S1]. The contour tree is also known as the topographic change tree and is related to the Reeb graph used in Morse Theory [S1]. The reduction of seed set selection to min-cost flow allows for the application of well-established graph algorithms to solve the visualization problem [S1].

## Sources
[S1] Contour trees and small seed sets for isosurface traversal, https://doi.org/10.1145/262839.269238, fetched 2026-10-27
