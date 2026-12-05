# Vertex Classification for Piecewise Linear Fields

Also called: Edge graph classification, Gerstner and Pajarola's Vertex Classification for Piecewise Linear Fields, Local tetrahedral partitioning, Surrounding polyhedron method, Vertex Classification via Implicit Tetrahedrization

## Overview
This method classifies mesh vertices in piecewise linear (C⁰-continuous) scalar fields as regular, maximum, minimum, or saddle points by analyzing the connectivity of an edge graph derived from the vertex's local neighborhood [S1]. It distinguishes itself from differentiable field methods (like [Critical Point Classification](14338-critical-point-classification.md)) by operating on discrete, non-differentiable data where critical points are restricted to mesh vertices, using topological connectivity rather than Hessian eigenvalues [S1].

## How it works
**Inputs:** A scalar field $F$ defined on a mesh (tetrahedral or hexahedral/trilinear), and a target vertex $v_0$ with value $F(v_0)$ [S1].
**Outputs:** A classification label for $v_0$: {Regular, Maximum, Minimum, Saddle} [S1].

**Data Structures:**
1. **Surrounding Polyhedron:** The set of all tetrahedra sharing an edge that is to be collapsed, where the vertices of this polyhedron constitute the local neighborhood [S1].
2. **Edge Graph:** A graph where nodes are the neighborhood vertices (excluding $v_0$) and edges are the connections between them within the surrounding polyhedron [S1].
3. **Polarity Map:** A mapping from each neighborhood vertex $v_i$ to a sign $s_i \in \{+, -\}$ [S1].

**Steps:**
1. **Identify Neighborhood:** Determine the "surrounding polyhedron" consisting of all tetrahedra sharing an edge to be collapsed, where the vertices of this polyhedron constitute the local neighborhood [S1]. Let $V_{nb}$ be the set of vertices in this polyhedron excluding $v_0$ [S1].
2. **Assign Polarity:** For each $v_i \in V_{nb}$: If $F(v_i) > F(v_0)$, set $s_i = '+'$ [S1]. If $F(v_i) < F(v_0)$, set $s_i = '-'$ [S1]. If $F(v_i) = F(v_0)$, ignore $v_i$ (do not include in graph or count) [S1].
3. **Construct Edge Graph:** Create a graph $G=(V_{nb}, E)$ where $E$ contains all edges from the surrounding polyhedron connecting vertices in $V_{nb}$ [S1].
4. **Filter Edges:** Remove all edges $(u, v) \in E$ where $s_u \neq s_v$ (i.e., edges connecting vertices of different polarities) [S1].
5. **Count Components:** Calculate the number of connected components $C$ in the remaining graph [S1].
6. **Classify:** If $C = 1$: The vertex is a Maximum if the component consists of '+' vertices, or a Minimum if it consists of '-' vertices [S1]. If $C = 2$: The vertex is a Regular point [S1]. If $C > 2$: The vertex is a Saddle point [S1].

**Alternative Implementation (Hexahedral/Trilinear):**
For hexahedral cells, the method leverages the fact that trilinear interpolation near a vertex mimics linear interpolation [S1].
1. Identify the three edge-connected neighbors $v_1, v_2, v_4$ of $v_0$ within the same cell [S1].
2. Treat $v_0, v_1, v_2, v_4$ as an implicit tetrahedron [S1].
3. Apply the polarity and connectivity logic to these vertices [S1].
4. The sources note that for trilinear fields, a case table of $2^6 = 64$ entries can be precomputed based on the signs of the 6 edge-connected vertices in a hexahedron, mapping the configuration to a classification [S1].

**Formulas and Definitions:**
Let $F: \mathbb{R}^d \rightarrow \mathbb{R}$ be the scalar field [S1]. Let $U_\delta$ be a small neighborhood of $v_0$ [S1]. Let $R = U_\delta \cap C$ be the intersection with the cell $C$ containing $v_0$ [S1].
Let $\bigcup_{i=1}^{n_p} P_i$ be a partition of the preimage of $[F(v_0), +\infty)$ in $R \setminus \{v_0\}$ into positive connected components, and $\bigcup_{j=1}^{n_n} N_j$ be a partition of the preimage of $(-\infty, F(v_0))$ in $R \setminus \{v_0\}$ into negative connected components [S1].
The classification is determined by the number of connected components $n_n$ (negative) and $n_p$ (positive) in the neighborhood:
* **Regular:** $n_p = n_n = 1$ and $P_1 \neq N_1$ [S1].
* **Minimum:** $n_p = 1$ and $n_n = 0$ [S1].
* **Maximum:** $n_n = 1$ and $n_p = 0$ [S1].
* **Saddle:** $n_p + n_n > 2$ [S1].
The edge graph method approximates these topological properties [S1]. The deletion of edges between different polarities effectively isolates the connected regions of higher/lower values [S1].
Local behavior near $v_0$ with edge-connected neighbors $v_1, v_2, v_4$ follows: (a) If $v_0 > \max\{v_1, v_2, v_4\}$, then $n_n = 1$ and $N_1 = R$ (all neighbors < $v_0$) [S1]. (b) If $v_0 > \max\{v_i, v_j\}$ and $v_0 < v_k$ for distinct $i,j,k \in \{1,2,4\}$, then $n_n = n_p = 1$ and $R$ contains a surface dividing $N_1$ and $P_1$ [S1]. (c) If $v_0 < \min\{v_i, v_j\}$ and $v_0 > v_k$, then $n_n = n_p = 1$ and $R$ contains a surface [S1]. (d) If $v_0 < \max\{v_1, v_2, v_4\}$, then $n_n = 1$ and $N_1 = R$ (all neighbors > $v_0$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_vertex(v0_idx, scalar_values, neighborhood_vertices, neighborhood_edges):
    """
    Classifies vertex v0_idx in a piecewise linear scalar field.
    v0_idx: The vertex index to classify.
    scalar_values: Array of scalar values for all vertices.
    neighborhood_vertices: List of vertex indices in the surrounding polyhedron (excluding v0).
    neighborhood_edges: List of edges (u, v) connecting vertices in neighborhood_vertices.
    """
    v0_val = scalar_values[v0_idx]
    
    # Step 1 & 2: Assign polarity and build graph nodes
    node_to_idx = {}
    graph_nodes = []
    
    for v in neighborhood_vertices:
        val = scalar_values[v]
        if val == v0_val:
            continue  # Ignore equal values
        polarity = '+' if val > v0_val else '-'
        graph_nodes.append({'id': v, 'polarity': polarity})
        node_to_idx[v] = len(graph_nodes) - 1
        
    # Step 3 & 4: Construct edge graph and filter
    adj = {v: [] for v in node_to_idx}
    for u, v in neighborhood_edges:
        if u in node_to_idx and v in node_to_idx:
            u_polarity = graph_nodes[node_to_idx[u]]['polarity']
            v_polarity = graph_nodes[node_to_idx[v]]['polarity']
            if u_polarity == v_polarity:
                adj[u].append(v)
                adj[v].append(u)
                
    # Step 5: Count connected components
    visited = set()
    components = 0
    first_component_polarity = None
    
    for v in adj:
        if v not in visited:
            components += 1
            if components == 1:
                first_component_polarity = graph_nodes[node_to_idx[v]]['polarity']
            
            # BFS to mark visited
            queue = [v]
            while queue:
                curr = queue.pop(0)
                if curr not in visited:
                    visited.add(curr)
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            queue.append(neighbor)
                            
    # Step 6: Classify
    if components == 1:
        return 'Maximum' if first_component_polarity == '+' else 'Minimum'
    elif components == 2:
        return 'Regular'
    else:
        return 'Saddle'
```

**Parameters:**
* Neighborhood definition: "Surrounding polyhedron" defined by tetrahedra sharing an edge to be collapsed [S1].
* Equality handling: Vertices with equal scalar values are ignored [S1].
* Typical values: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
* **Equal Values:** Vertices with $F(v_i) = F(v_0)$ are excluded from the graph [S1].
* **Degenerate Input:** Not given in the sources [S1].
* **Trilinear Approximation:** The method relies on the lemma that trilinear interpolation near a vertex partitions space similarly to linear interpolation [S1].

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of edges in the surrounding polyhedron [G]. The dominant step is graph traversal (BFS/DFS) to count components [G].
* **Memory Complexity:** Linear with respect to the size of the local neighborhood [G].
* **Strengths:** Robust for discrete, piecewise linear data where derivatives are undefined. Simple to implement using standard graph algorithms [G].
* **Limitations:** Only classifies vertices, not interior critical points.
* **When to use:** When analyzing critical points in tetrahedral or hexahedral meshes with piecewise linear or trilinear interpolation, especially in adaptive refinement contexts where edge collapsing is performed [S1].

## Background
The method was introduced by Gerstner and Pajarola [S1]. It is based on the observation that for piecewise linear interpolation on tetrahedral grids, critical points can only occur at mesh vertices [S1]. The method extends to trilinear fields by leveraging the local linear behavior near vertices (Lemma 3 in the source) [S1].

## Sources
[S1] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
