# Feature Graph

Also called: Feature Graph Construction, Feature Graph building

## Overview
The Feature Graph is a hierarchical data structure for volume rendering that represents classified voxel models as a directed acyclic graph [S1, unofficial]. It solves the problem of visualizing complex semantic hierarchies where voxels belong to multiple overlapping classes simultaneously, enabling focus+context rendering through direct access to feature-specific voxel sets [S1, unofficial]. It differs from standard single-criterion classification by modeling inclusion relationships among overlapping, non-exclusive feature sets rather than disjoint classes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel volume $V$ and $n_c$ non-exclusive boolean classification criteria [S1, unofficial].
*   **Output:** A Feature Graph $G=(N, E)$ where $N$ are feature nodes and $E$ are inclusion arcs, along with associated Sets of Voxels (SOVs) stored primarily at leaf nodes [S1, unofficial].

**Data Structures:**
1.  **Feature Hash Table:** A hash map providing direct index access to feature nodes, keyed by the voxel's label vector (hash code) [S1, unofficial].
2.  **Feature Node:** Represents a feature $f_i$ [S1, unofficial]. Contains:
    *   `labels`: The boolean vector defining the feature.
    *   `children`: List of descendant feature nodes.
    *   `sov`: Reference to the Set of Voxels (only stored for leaf nodes in the current resolution hierarchy) [S1, unofficial].
3.  **Set of Voxels (SOV):** The spatial subset of voxels belonging to a feature $f_i$ [S1, unofficial]. Two representations are supported:
    *   **Submodel:** An octree or voxel grid where voxels not belonging to the feature are assigned zero value [S1, unofficial]. Preserves spatial ordering and is convenient for compact voxel distributions [S1, unofficial].
    *   **List:** A list of voxels (optionally with size/extent for homogeneous regions) [S1, unofficial]. Does not preserve spatial ordering but allows direct access [S1, unofficial].

**Algorithm Steps:**
The construction takes the labeled voxel model as input and proceeds in three steps [S1, unofficial]:
1.  **Classification and Clustering:** For each voxel $v$, compute a label vector $L(v) = [r_1(v), \dots, r_{n_c}(v)]$ where $r_i(v) \in \{0, 1\}$ indicates if $v$ satisfies criterion $i$ [S1, unofficial]. Traverse the volume, use $L(v)$ as a hash code for the Feature Hash Table, and add $v$ to the SOV indexed by that hash code [S1, unofficial]. SOVs are initially represented as lists of voxels [S1, unofficial].
2.  **Compression:** Compute the bounding box for each filled SOV [S1, unofficial]. Create a voxel submodel (octree) for each bounding box [S1, unofficial]. Compress these submodels as octrees [S1, unofficial]. Optionally, traverse the octrees to create a list-based representation of SOVs storing only black nodes with their associated voxel sizes [S1, unofficial].
3.  **Hierarchy Creation:** Create leaf nodes in the graph and associate them with the computed SOVs [S1, unofficial]. Derive the hierarchy iteratively using boolean operations between feature labels [S1, unofficial]. Recursively create common ancestor nodes for all nodes sharing a bit in their hash code [S1, unofficial]. Update the Feature Hash Table to reference the newly created ancestor nodes [S1, unofficial]. If the graph consists of multiple disconnected hierarchies, create a `fall` node as the common root [S1, unofficial].
4.  **Multiresolution Handling:** Compute label sets at coarser resolution levels [S1, unofficial]. Repeat the clustering process for larger voxels [S1, unofficial]. Distribute the SOVs computed from these coarser clusters through the graph hierarchy, attaching them to corresponding nodes [S1, unofficial]. Each node can contain SOVs from different resolution levels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_feature_graph(volume, nc):
    # Step 1: Classification & Clustering
    feature_hash_table = {}
    for v in volume:
        labels = tuple(1 if v.satisfies(c) else 0 for c in range(nc))
        if labels not in feature_hash_table:
            feature_hash_table[labels] = FeatureNode(labels=labels, sov=[])
        feature_hash_table[labels].sov.append(v)

    # Step 1: Compression
    for labels, node in feature_hash_table.items():
        if not node.sov: continue
        min_coord = min(v.coord for v in node.sov)
        max_coord = max(v.coord for v in node.sov)
        node.sov.submodel = Octree(min_coord, max_coord)
        for v in node.sov:
            node.sov.submodel.set(v.coord, 1)
        node.sov.submodel.compress()
        node.sov.list_repr = node.sov.submodel.get_black_nodes()

    # Step 2: Hierarchy Creation
    leaf_nodes = list(feature_hash_table.values())
    
    def build_hierarchy(nodes, bit_index):
        if bit_index < 0 or len(nodes) <= 1:
            return nodes
        groups = {0: [], 1: []}
        for node in nodes:
            groups[node.labels[bit_index]].append(node)
        if not groups[1]:
            return build_hierarchy(groups[0], bit_index - 1)
        parent = FeatureNode(labels=None)
        parent.children = build_hierarchy(groups[1], bit_index - 1)
        if groups[0]:
            parent.children.extend(build_hierarchy(groups[0], bit_index - 1))
        return [parent]

    root_nodes = build_hierarchy(leaf_nodes, nc - 1)
    for node in feature_hash_table.values():
        feature_hash_table[node.labels] = node

    # Step 2: Root Creation
    disconnected_roots = [n for n in root_nodes if n.parent is None]
    if len(disconnected_roots) > 1:
        fall_node = FeatureNode(labels=None)
        for root in disconnected_roots:
            fall_node.children.append(root)
            root.parent = fall_node
        return feature_hash_table, fall_node
    elif len(disconnected_roots) == 1:
        return feature_hash_table, disconnected_roots[0]
    else:
        return feature_hash_table, None

    # Step 3: Multiresolution
    for resolution_level in coarser_levels:
        coarse_volume = aggregate(volume, resolution_level)
        coarse_sovs = {}
        for v in coarse_volume:
            labels = tuple(1 if v.satisfies(c) else 0 for c in range(nc))
            if labels not in coarse_sovs:
                coarse_sovs[labels] = []
            coarse_sovs[labels].append(v)
        for labels, voxels in coarse_sovs.items():
            if labels in feature_hash_table:
                node = feature_hash_table[labels]
                if not hasattr(node, 'sov_at_levels'):
                    node.sov_at_levels = {}
                node.sov_at_levels[resolution_level] = voxels

    return feature_hash_table, fall_node
```

**Formulas:**
*   **Feature Definition:** A feature $f_i$ is a non-empty cluster defined by a set of values for a subset of boolean expressions [S1, unofficial].
    $$ SOV(f_i) = \{ v \in V \mid \forall j \in \text{subset}, r_j(v) = \text{label}_j(f_i) \} \neq \emptyset $$
*   **Inclusion:** An arc exists from node $A$ to node $B$ if $SOV(B) \subset SOV(A)$, directed from larger (ancestor) to smaller (descendant) features [S1, unofficial].
*   **Redundancy Avoidance:** The SOV of an intermediate feature is obtained by the union of the SOVs of its descendant leaf nodes [S1, unofficial].
    $$ SOV(A) = \bigcup_{B \in \text{descendants}(A)} SOV(B) $$
    Therefore, only $SOV(\text{leaf})$ is stored explicitly [S1, unofficial].

**Parameters:**
*   $n_c$: Number of non-exclusive classification criteria [S1, unofficial].
*   $f_{all}$: The entry point node of the graph, representing a feature that includes all features that do not have an ancestor [S1, unofficial].
*   Leaf nodes: Nodes in the graph that do not include any other feature [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Clusters:** Not all $2^{n_c}$ combinations of labels exist. The algorithm only creates nodes for non-empty clusters [S1, unofficial].
*   **Resolution Changes:** Clusters non-empty at high resolution may become empty at lower resolution. The graph structure must handle features appearing/disappearing across levels [S1, unofficial].
*   **Spatial Overlap:** In the submodel representation, bounding boxes of disjoint SOVs may overlap. Voxels outside the feature must be explicitly zeroed to ensure a voxel has a non-zero value in only one unique leaf SOV [S1, unofficial].

## Subtopics

### [Multiclassified Structure Graph Construction](14781-multiclassified-structure-graph-construction.md)
Builds a directed acyclic graph representing inclusion relationships between isoclasses in a voxel model classified by multiple independent criteria. It differs from Feature Graph by explicitly modeling subset relationships between disjoint classes of different criteria for focus+context rendering. It builds on Feature Graph.

## Operating characteristics
*   **Time Complexity:** Graph construction requires traversing the volume ($O(N)$ where $N$ is voxel count) and building the hierarchy based on $n_c$ criteria [G]. Multiresolution adds overhead proportional to the number of resolution levels [G].
*   **Memory Complexity:** Depends on the SOV representation [S1, unofficial]. Submodels (octrees) preserve spatial ordering but may have overlapping bounding boxes [S1, unofficial]. Lists do not preserve ordering but allow compact storage of homogeneous regions [S1, unofficial]. Redundancy is minimized by storing SOVs only at leaves [S1, unofficial].
*   **Strengths:** Direct index access to features via hash table. Supports multiresolution and focus+context visualization [S1, unofficial]. Handles non-exclusive classification naturally [S1, unofficial].
*   **Limitations:** List representation loses spatial ordering, requiring view-aligned splatting for rendering. Submodel representation may have memory overhead due to overlapping bounding boxes and zero-filled voxels [S1, unofficial].
*   **When to use:** When visualizing complex semantic hierarchies with overlapping classes and requiring multiresolution focus+context rendering [G].
*   **When not to use:** When strict spatial ordering within features is required for ray-casting without splatting, or when classification criteria are mutually exclusive (simpler tree structures suffice) [G].

## Background
The Feature Graph was introduced in the paper "Splatting multiresolution volume data using the feature graph" [S1, unofficial]. It is designed to address the limitations of traditional transfer functions by incorporating semantic information derived from multiple classification criteria [G]. The method supports both submodel and list-based voxel storage, with rendering typically performed using view-aligned splatting for list representations [S1, unofficial].

## Sources
[S1] Splatting multiresolution volume data using the feature graph, http://hdl.handle.net/2117/86461, fetched 2026-10-26 (unofficial)
