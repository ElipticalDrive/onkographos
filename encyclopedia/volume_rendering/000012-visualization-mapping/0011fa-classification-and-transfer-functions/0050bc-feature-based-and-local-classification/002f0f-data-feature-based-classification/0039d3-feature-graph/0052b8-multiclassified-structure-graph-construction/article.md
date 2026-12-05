# Multiclassified Structure Graph Construction

Also called: Isoclass Graph, Structure Graph

## Overview
Multiclassified Structure Graph Construction builds a directed acyclic graph representing the inclusion relationships between isoclasses in a voxel model classified by multiple independent criteria [S1, unofficial]. It solves the problem of visualizing complex semantic hierarchies where a single voxel can belong to multiple classes simultaneously, enabling users to explore structural semantics through focus+context rendering [S1, unofficial]. It differs from standard single-criterion classification by explicitly modeling the subset relationships between disjoint classes of different criteria, creating a graph where nodes are class identifiers and edges represent inclusion [S1, unofficial]. It builds on [Feature Graph](8595-feature-graph.md) [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A voxel model $V$ and $n_c$ independent classification criteria [S1, unofficial]. Each criterion $i$ defines a set of disjoint class identifiers $\tilde{c}_i = \{c_{i1}, \dots, c_{i n_{ci}}\}$ and a classification function $C_i: V \to \tilde{c}_i$ [S1, unofficial].
*   **Output:** A directed graph $G = (I, E)$ where $I$ is the set of all isoclass identifiers and $E$ represents inclusion relationships, a labelled voxel model $LV$, and a cluster list $R$ with a binary relation $F$ [S1, unofficial].

**Data Structures**
1.  **Graph Nodes ($I$):** Each node represents an isoclass identifier $c_{ij}$ [S1, unofficial].
2.  **Adjacency Table:** A matrix storing the number of voxels for each pair of isoclasses [S1, unofficial]. Rows correspond to potential included isoclasses and columns to potential includers [S1, unofficial]. Non-zero entries indicate voxel overlap and zero entries indicate non-inclusion [S1, unofficial].
3.  **Labelled Voxel Model ($LV$):** A voxel model aligned with $V$, where each voxel value is a cluster identifier $r \in R$ [S1, unofficial].
4.  **Cluster List ($R$):** A list of unique cluster identifiers, each associated with a tuple of isoclass identifiers $CR$ [S1, unofficial].

**Steps**
1.  **Construct Isoclasses:** Separate the classified voxels into sets based on each criterion [S1, unofficial]. For each isoclass, compute the number of voxels, the bounding box, the opacity as a factor of the bounding sphere radius and voxel count, and the initial color using Stone’s coloring model [S1, unofficial]. Create one graph node per isoclass [S1, unofficial].
2.  **Compute Inclusion Hierarchy:** Process input voxels slice by slice to avoid excessive memory load for huge models [S1, unofficial]. Construct an adjacency table storing the number of voxels of included isoclasses as non-zero values and non-included isoclasses as zero [S1, unofficial]. Sort the rows of the adjacency table by increasing number of voxels [S1, unofficial]. Derive the inclusion hierarchy through a simple matrix traversal of the sorted table [S1, unofficial].
3.  **Construct Labelled Voxel Model and Clusters:** For each voxel $v$, identify the set of isoclasses it belongs to as an $n_c$-tuple [S1, unofficial]. Compute a cluster identifier $r$ as a hash code of the isoclass identifiers in the tuple [S1, unofficial]. Label voxel $v$ in $LV$ with $r$ and insert $r$ into the cluster list $R$ if it is new [S1, unofficial]. Codify the relationship $F$ between graph nodes and clusters in the hash code [S1, unofficial].

**Formulas**
*   **Implication/Inclusion:**
    $$c_{kj} \Rightarrow c_{li} \iff \text{isoclas}(c_{kj}) \subset \text{isoclas}(c_{li})$$
    Where $c_{kj}$ implies $c_{li}$ if the isoclass of $c_{li}$ includes all voxels of $c_{kj}$ [S1, unofficial]. Edges in $G$ are directed from the inclusor isoclass to the included isoclass, which is opposite to the implication direction [S1, unofficial].
*   **Cluster-Node Relationship ($F$):**
    $$\forall i \in I \land \forall r \in R, i F r \iff \exists c_i \in CR \mid i = c_i \land \neg(\exists c_j \in CR, c_j \neq c_i \mid c_j \Rightarrow c_i)$$
    Node $i$ is related to cluster $r$ if $i$ is in the cluster's isoclass tuple $CR$ and no descendant of $i$ in $G$ has an identifier in $CR$ [S1, unofficial].
*   **Stone’s Coloring Model Arithmetic:**
    Let $c_1 = (r_1, g_1, b_1)$ and $c_2 = (r_2, g_2, b_2)$ [S1, unofficial].
    *   Negation: $\bar{c}_1 = (MAX - r_1, MAX - g_1, MAX - b_1)$ [S1, unofficial].
    *   Union: $c_1 \cup c_2 = (\max(r_1, r_2), \max(g_1, g_2), \max(b_1, b_2))$ [S1, unofficial].
    *   Intersection: $c_1 \cap c_2 = (\min(r_1, r_2), \min(g_1, g_2), \min(b_1, b_2))$ [S1, unofficial].

**Parameters**
*   $n_c$: Number of independent classification criteria [S1, unofficial].
*   $MAX$: Maximum intensity value used in color arithmetic operations [S1, unofficial].
*   $\beta$: User-specified blending factor, $0 \le \beta \le 1$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_multiclassified_structure_graph(V, classification_functions):
    nc = len(classification_functions)
    I = []
    E = []
    adjacency_table = {}
    MAX = 255

    # Step 1: Construct Isoclasses
    for i in range(nc):
        C_i = classification_functions[i]
        isoclass_sets = {}
        for v in V.voxels:
            cid = C_i(v)
            if cid not in isoclass_sets:
                isoclass_sets[cid] = []
            isoclass_sets[cid].append(v)
            if cid not in I:
                I.append(cid)
        for cid, voxels in isoclass_sets.items():
            voxel_count = len(voxels)
            bbox = compute_bounding_box(voxels)
            radius = compute_radius(bbox)
            opacity = compute_opacity(radius, voxel_count)
            color = stone_coloring_model(cid, MAX)

    # Step 2: Compute Inclusion Hierarchy
    for slice in V.slices:
        for v in slice.voxels:
            voxel_isoclasses = [C_i(v) for C_i in classification_functions]
            for inc_id in voxel_isoclasses:
                for incl_id in voxel_isoclasses:
                    if inc_id != incl_id:
                        key = (inc_id, incl_id)
                        adjacency_table[key] = adjacency_table.get(key, 0) + 1
    sorted_edges = sorted(adjacency_table.items(), key=lambda x: x[1])
    for (inc_id, incl_id), count in sorted_edges:
        if count > 0:
            E.append((incl_id, inc_id))

    # Step 3: Construct Labelled Voxel Model and Clusters
    LV = create_voxel_model_aligned_with(V)
    R = []
    cluster_map = {}
    for v in V.voxels:
        voxel_isoclasses = tuple(C_i(v) for C_i in classification_functions)
        hash_code = compute_hash(voxel_isoclasses)
        if hash_code not in cluster_map:
            new_cluster_id = len(R)
            R.append({'id': new_cluster_id, 'isoclass_tuple': voxel_isoclasses})
            cluster_map[hash_code] = new_cluster_id
        LV.set_value(v, cluster_map[hash_code])

    F = {}
    for r in R:
        for node_id in r['isoclass_tuple']:
            has_descendant = any(is_descendant(other_id, node_id, E) for other_id in r['isoclass_tuple'] if other_id != node_id)
            if not has_descendant:
                F[node_id] = r['id']
    return I, E, LV, R, F

def compute_bounding_box(voxels):
    return (min(v.coords for v in voxels), max(v.coords for v in voxels))

def compute_radius(bbox):
    return sum((c - (bbox[0][i] + bbox[1][i])/2)**2 for i in range(3)) ** 0.5

def compute_opacity(radius, voxel_count):
    return radius * voxel_count

def stone_coloring_model(cid, MAX):
    h = (cid * 137) % 360
    s, v = 0.8, 0.9
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    if h < 60: rgb = (c, x, 0)
    elif h < 120: rgb = (x, c, 0)
    elif h < 180: rgb = (0, c, x)
    elif h < 240: rgb = (0, x, c)
    elif h < 300: rgb = (x, 0, c)
    else: rgb = (c, 0, x)
    return tuple(int((ch + m) * MAX) for ch in rgb)

def create_voxel_model_aligned_with(V):
    return type(V)(V.resolution, V.origin)

def compute_hash(tuple_data):
    return hash(tuple_data)

def is_descendant(desc_id, anc_id, E):
    visited = set()
    queue = [anc_id]
    while queue:
        current = queue.pop(0)
        if current == desc_id: return True
        if current in visited: continue
        visited.add(current)
        for parent, child in E:
            if parent == current and child not in visited:
                queue.append(child)
    return False
```

**Edge Cases and Pitfalls**
*   **Memory Load:** Processing all voxels at once for huge models with many criteria can exceed memory [S1, unofficial]. The method specifies slice-by-slice processing for the adjacency table construction [S1, unofficial].
*   **Empty Classes:** The source notes that "empty" classes across different criteria are equivalent and should be handled (remapped) to avoid spurious inclusion relationships [S1, unofficial].
*   **Precision:** Opacity and color computations depend on bounding box accuracy and $MAX$ value consistency [S1, unofficial].

## Subtopics

### Cluster Definition and Labelled Voxel Model
This subtopic defines the binary relation $F$ that links graph nodes to clusters in the labelled voxel model $LV$ [S1, unofficial]. A node $i$ is related to a cluster $r$ if $i$ is present in the cluster's isoclass tuple $CR$ and no descendant of $i$ in the graph $G$ is also present in $CR$ [S1, unofficial]. This ensures that each cluster is associated with the most specific (highest) isoclass in the hierarchy that contains it, allowing efficient access to voxels during graph traversal queries [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The inclusion hierarchy construction involves processing voxels slice by slice and sorting an adjacency table [S1, unofficial]. The complexity depends on the number of voxels, the number of classification criteria $n_c$, and the number of classes per criterion [S1, unofficial]. Sorting the adjacency table adds a logarithmic factor relative to the number of isoclass pairs [S1, unofficial].
*   **Memory Complexity:** The method uses an adjacency table and a labelled voxel model $LV$ [S1, unofficial]. Slice-by-slice processing of the input voxels reduces peak memory usage during hierarchy construction [S1, unofficial].
*   **Strengths:** Enables structural focus+context rendering by providing a clear hierarchy of semantic relationships [S1, unofficial]. Allows users to explore complex multiclassified data through boolean queries on isoclasses [S1, unofficial].
*   **Limitations:** The construction process can be memory-intensive for very large models if not processed carefully [S1, unofficial]. The reliance on Stone’s coloring model may not suit all visual preferences, though it is interactive [S1, unofficial].
*   **When to use:** When visualizing volume data classified by multiple independent criteria where the inclusion relationships between classes are semantically important and need to be explored interactively [S1, unofficial].

## Background
The Multiclassified Structure Graph Construction method was introduced in the paper "Structural focus+context rendering of multiclassified volume data" [S1, unofficial]. It builds on the concept of Feature Graphs, extending them to handle multiple classification criteria simultaneously [S1, unofficial]. The method uses Stone’s coloring model for initial color assignment [S1, unofficial]. It employs multimodal 3D texture-mapping for rendering, composing proxy polygons parallel to the viewing plane [S1, unofficial].

## Sources
[S1] Structural focus+context rendering of multiclassified volume data, http://hdl.handle.net/2117/86811, fetched 2026-10-26 (unofficial)
