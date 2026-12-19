# Feature Graph

Also called: Feature Graph Construction, Feature Graph building

## Overview
The Feature Graph is a hierarchical data structure that represents classified voxel models as a directed acyclic graph (DAG) [S1, unofficial]. It solves the problem of managing complex, multi-criteria classifications where voxels belong to multiple overlapping semantic classes simultaneously [S1, unofficial]. Unlike standard single-criterion classification, it explicitly models the inclusion relationships between disjoint classes of different criteria, enabling efficient multiresolution storage and focus+context rendering [S1, unofficial]. It builds on [Data Feature-Based Classification](5934-data-feature-based-classification.md) [G].

## How it works
**Inputs:** A labeled voxel volume $V$ and a set of $n_c$ non-exclusive boolean classification criteria (e.g., "bone", "leg", "toe") [S1, unofficial].
**Outputs:** A Feature Graph $G=(N, E)$, a Feature Hash Table, and associated Sets of Voxels (SOVs) [S1, unofficial].

**Data Structures:**
1.  **Feature Graph $G$:** A directed acyclic graph [S1, unofficial].
    *   **Nodes ($N$):** Represent *features*. A feature $f_i$ is a non-empty cluster of voxels sharing a specific subset of label values [S1, unofficial].
    *   **Edges ($E$):** Directed arcs from ancestor (larger voxel set) to descendant (smaller voxel set) representing set inclusion [S1, unofficial].
    *   **Special Node:** `fall` (fall node), the root entry point including all features without an ancestor [S1, unofficial].
2.  **Feature Hash Table:** A lookup table mapping label combinations (hash codes) to graph nodes [S1, unofficial].
3.  **Set of Voxels (SOV $f_i$):** The set of voxels belonging to feature $f_i$ [S1, unofficial].
    *   **Storage Policy:** SOVs are stored **only** in leaf nodes to avoid redundancy [S1, unofficial]. An intermediate node's SOV is the union of its descendants' SOVs [S1, unofficial].
    *   **Representation:**
        *   *Submodel:* A voxel grid (e.g., octree) where voxels not in the feature have value 0. Preserves spatial ordering [S1, unofficial].
        *   *List:* A list of voxels (optionally with varying sizes via octree black nodes). Does not preserve spatial ordering [S1, unofficial].

**Algorithm:**

1.  **Classification:**
    For each voxel $v$, compute $n_c$ boolean labels $r_i(v)$ for $i \in [1, n_c]$ [S1, unofficial].

2.  **Clustering (Step 1):**
    a. Initialize an empty Feature Hash Table.
    b. Traverse the voxel volume. For each voxel $v$, compute its hash code $H(v)$ from its label vector $\mathbf{r}(v)$ [S1, unofficial].
    c. Add $v$ to the SOV list indexed by $H(v)$ in the Feature Hash Table [S1, unofficial].
    d. After traversal, for each non-empty SOV:
        i. Compute the bounding box.
        ii. Create a voxel submodel (octree) for the SOV [S1, unofficial].
        iii. Optionally compress the octree into a list-based representation with variable-sized voxels [S1, unofficial].

3.  **Hierarchy Creation (Step 2):**
    a. Create leaf nodes in $G$ for each non-empty SOV computed in Step 1 [S1, unofficial].
    b. Derive the hierarchy iteratively:
        i. Identify nodes sharing a common bit in their hash codes [S1, unofficial].
        ii. Create common ancestor nodes for these groups [S1, unofficial].
        iii. Add directed edges from ancestors to descendants [S1, unofficial].
    c. Update the Feature Hash Table to reference the new ancestor nodes [S1, unofficial].
    d. If the graph has multiple disconnected components, create the `fall` node as the common root and connect all roots to it [S1, unofficial].

4.  **Multiresolution Handling (Step 3):**
    a. Compute label sets at coarser resolution levels by grouping voxels [S1, unofficial].
    b. Repeat Clustering (Step 1) for larger voxels to generate SOVs at lower resolutions [S1, unofficial].
    c. Distribute these coarse SOVs through the existing graph hierarchy, attaching them to the corresponding feature nodes [S1, unofficial].
    d. Note: A feature may be a leaf at one resolution and an intermediate node at another. SOVs are stored only at the leaves of each specific resolution level [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, feature_id, sov=None, is_leaf=True):
        self.feature_id = feature_id
        self.sov = sov
        self.is_leaf = is_leaf
        self.children = []

def add_edge(parent, child):
    if child not in parent.children:
        parent.children.append(child)

def create_sov_representation(voxel_list):
    if not voxel_list:
        return None
    coords = [(v.x, v.y, v.z) for v in voxel_list]
    min_c = tuple(min(c) for c in zip(*coords))
    max_c = tuple(max(c) for c in zip(*coords))
    return {'voxels': coords, 'bounding_box': (min_c, max_c)}

def downsample(voxels, factor=2):
    coarse = {}
    for v in voxels:
        key = (v.x // factor, v.y // factor, v.z // factor)
        if key not in coarse:
            coarse[key] = []
        coarse[key].append(v)
    return list(coarse.values())

def build_feature_graph(voxels, criteria_count):
    # Step 1: Clustering
    feature_hash_table = {}
    for v in voxels:
        hash_code = tuple(v.label_vector)
        if hash_code not in feature_hash_table:
            feature_hash_table[hash_code] = []
        feature_hash_table[hash_code].append(v)

    leaf_nodes = []
    for hash_code, voxel_list in feature_hash_table.items():
        if not voxel_list:
            continue
        sov = create_sov_representation(voxel_list)
        node = Node(feature_id=hash_code, sov=sov, is_leaf=True)
        leaf_nodes.append(node)
        feature_hash_table[hash_code] = node

    # Step 2: Hierarchy Creation
    all_nodes = list(leaf_nodes)
    # Create ancestors for each bit position shared by multiple nodes
    for bit_idx in range(criteria_count):
        group = [n for n in all_nodes if n.feature_id[bit_idx] == 1]
        if len(group) > 1:
            ancestor_id = list(group[0].feature_id)
            ancestor_id[bit_idx] = 1
            ancestor_id = tuple(ancestor_id)
            if ancestor_id not in feature_hash_table:
                ancestor_node = Node(feature_id=ancestor_id, sov=None, is_leaf=False)
                all_nodes.append(ancestor_node)
                feature_hash_table[ancestor_id] = ancestor_node
            else:
                ancestor_node = feature_hash_table[ancestor_id]
            for child in group:
                add_edge(ancestor_node, child)

    # Step 2d: Create fall node if needed
    roots = [n for n in all_nodes if not any(n in p.children for p in all_nodes)]
    if len(roots) > 1:
        fall_node = Node(feature_id='fall', sov=None, is_leaf=False)
        for root in roots:
            add_edge(fall_node, root)
        roots = [fall_node]

    # Step 3: Multiresolution
    coarse_voxel_lists = downsample(voxels)
    for coarse_voxel_list in coarse_voxel_lists:
        coarse_hash_table = {}
        for v in coarse_voxel_list:
            hash_code = tuple(v.label_vector)
            if hash_code not in coarse_hash_table:
                coarse_hash_table[hash_code] = []
            coarse_hash_table[hash_code].append(v)
        for hash_code, voxel_list in coarse_hash_table.items():
            if not voxel_list:
                continue
            sov = create_sov_representation(voxel_list)
            if hash_code in feature_hash_table:
                feature_hash_table[hash_code].sov = sov

    return roots[0], feature_hash_table
```

**Parameters:**
*   $n_c$: Number of non-exclusive classification criteria [S1, unofficial].
*   `fall`: The entry point node of the graph [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Clusters:** The theoretical number of clusters is $2^{n_c}$, but many are empty. Only non-empty clusters become features [S1, unofficial].
*   **Resolution Changes:** Clusters non-empty at high resolution may become empty at lower resolution. Not all features exist at all levels [S1, unofficial].
*   **Redundancy:** Storing SOVs in intermediate nodes causes redundancy. The algorithm strictly stores SOVs only in leaves [S1, unofficial].
*   **Spatial Ordering:** List-based SOVs do not preserve spatial ordering, requiring view-aligned splatting for rendering [S1, unofficial].

## Subtopics

### [Multiclassified Structure Graph Construction](14781-multiclassified-structure-graph-construction.md)
Builds a directed acyclic graph representing inclusion relationships between isoclasses in a voxel model classified by multiple independent criteria. It solves the problem of visualizing complex semantic hierarchies where a single voxel can belong to multiple classes simultaneously, enabling users to explore structural semantics through focus+context rendering. It differs from standard single-criterion classification by explicitly modeling subset relationships between disjoint classes of different criteria, creating a graph where nodes are class identifiers and edges represent inclusion. It builds on [Feature Graph](8595-feature-graph.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** SOVs are stored only at leaves, reducing redundancy [S1, unofficial].
*   **Performance:** Efficient for focused features and multiresolution rendering. Reduces aliasing in perspective projection [S1, unofficial].
*   **Strengths:** Handles multi-criteria classification naturally. Supports multiresolution. Direct index access via Feature Hash Table [S1, unofficial].
*   **Limitations:** List representation loses spatial ordering [S1, unofficial].
*   **When to use:** When visualizing complex semantic hierarchies with overlapping classes and requiring multiresolution focus+context rendering [S1, unofficial].
*   **When not to use:** When single-criterion classification suffices or when spatial ordering is critical for the rendering algorithm and list representation is used [S1, unofficial].

## Background
The Feature Graph was introduced in the paper "Splatting multiresolution volume data using the feature graph" [S1, unofficial]. It addresses the need for efficient visualization of voxel data classified by multiple non-exclusive criteria [S1, unofficial]. The method supports multiresolution representations and focus+context rendering by storing SOVs only at leaf nodes and distributing them through the graph hierarchy [S1, unofficial].

## Sources
[S1] Splatting multiresolution volume data using the feature graph, http://hdl.handle.net/2117/86461, fetched 2026-10-26 (unofficial)
