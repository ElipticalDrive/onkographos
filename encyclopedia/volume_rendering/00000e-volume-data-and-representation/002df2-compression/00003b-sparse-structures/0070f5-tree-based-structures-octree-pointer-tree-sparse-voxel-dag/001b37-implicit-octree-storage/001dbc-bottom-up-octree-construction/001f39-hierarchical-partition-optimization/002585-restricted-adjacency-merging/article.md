# Restricted Adjacency Merging

Also called: Asynchronous merging, Block Merging with Common Border Criterion, Brother/Nephew Merging, Tree-based merging

## Overview
Restricted Adjacency Merging is a load-balancing strategy for parallel isosurface extraction that allows a processing block to merge with its brother or a nephew (a brother's child) if they share a common geometric boundary [S1, S2]. Unlike strict hierarchical merging which waits for all siblings to complete, this method enables asynchronous completion by relaxing the merge target to include nephews, thereby reducing idle time caused by uneven computational loads across sub-blocks [S1, S2]. It differs from its parent, Hierarchical Partition Optimization, by introducing specific ancestry-based eligibility criteria for merging non-sibling nodes [S1, S2].

## How it works
**Inputs:** A set of extracted surface components from sub-blocks of a volume dataset; the spatial hierarchy (octree/tree structure) defining the relationship between blocks (father, brother, nephew) [G].
**Outputs:** A unified surface mesh for the global domain, with boundary vertices merged [G].

**Data Structures:**
*   **Node Type:** Enumerated value representing the position of a node relative to its father's split plane [S1, S2].
    *   X-split: `left`, `right` [S1, S2].
    *   Y-split: `up`, `down` [S1, S2].
    *   Z-split: `front`, `bottom` (or `back` in some notations) [S1, S2].
*   **Ancestry Set:** A set of nodes containing a node $n$ and its recursive fathers up to a root $p$, denoted $A_{p,n}$ [S1, S2].

**Definitions:**
1.  **Opposite Operator:** Defines the spatial counterpart of a node type:
    $$ \text{left} = \text{right}, \quad \text{right} = \text{left} $$
    $$ \text{up} = \text{down}, \quad \text{down} = \text{up} $$
    $$ \text{front} = \text{bottom}, \quad \text{bottom} = \text{front} $$
    *(Note: Source [S2] uses `back` instead of `bottom` for the Z-axis opposite, but defines the operator symmetrically.)* [S1, S2]
2.  **Ancestry:** The set of nodes on the path from $n$ to $p$ (inclusive):
    $$ A_{p,n} = \begin{cases} \{n\} & \text{if } n = p \\ \{n\} \cup A_{p,f_n} & \text{otherwise} \end{cases} $$
    where $f_n$ is the father of $n$. [S1, S2]
3.  **Common Border Criterion (Brother):** A node $p$ in tree $T_{p1}$ has a common border with node $p2$ if:
    $$ \forall p' \in A_{p, p1}, \text{type}(p') \neq \text{type}(p2) $$
    [S1]
4.  **Common Boundary Criterion (Nephew):** A nephew node $n$ in tree $T_{c_{p2}}$ has a common boundary with $p1$ if:
    $$ \forall n' \in A_{c_{p2}, n}, \text{type}(n') \neq \text{type}(p1) $$
    [S2]

**Algorithm Steps:**

1.  **Type Assignment:** For each block in the hierarchy, determine its type based on the split direction of its father [S1, S2]. If the father splits along X, children are `left`/`right` [S1, S2]. If Y, `up`/`down` [S1, S2]. If Z, `front`/`bottom` [S1, S2].
2.  **Eligibility Check:** For a candidate merge pair (e.g., node $n$ and target $p1$):
    *   If $n$ is a brother of $p1$, check if they share a boundary using the Brother Criterion [S1].
    *   If $n$ is a nephew of $p1$ (child of $p1$'s brother), check if they share a boundary using the Nephew Criterion [S2].
    *   The check requires iterating up the ancestry of the candidate node [S2]. If any ancestor in the path to the common uncle/aunt has the same type as the target node, the merge is invalid (no common boundary) [S2].
3.  **Boundary Point Identification:** Identify vertices on the shared boundary between two blocks to be merged [S1].
    *   Do not use coordinate comparison due to numerical inaccuracy [S1].
    *   Use the property of the Marching Cubes algorithm: points generated on common cell edges are identical [S1]. Merge vertices that lie on the same cell edge across the block boundary [S1].
4.  **Simplification (Time Lag):** Simplify the merged area using the same error criteria ($E_0$) as the surface extraction [S1].
    *   Prevent edge contractions where the "time lag sphere" (centered on the edge midpoint with radius $rad(c)$) is not fully included in the merged blocks [S1].
5.  **State Update:** When two brothers are merged, their father node is considered "completely processed" [S2].
6.  **Dumping:** Dump the finished, merged components to disk or the global mesh structure [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_ancestry(node, root):
    """Returns the set of nodes from node up to root (inclusive)."""
    ancestry = set()
    current = node
    while current is not None:
        ancestry.add(current)
        if current == root:
            break
        current = current.father
    return ancestry

def has_common_boundary_brother(node_p, node_p1, node_p2):
    """Check if node_p (in tree of p1) and node_p2 (brother of p1) share a common border."""
    ancestry_p = get_ancestry(node_p, node_p1)
    for p_prime in ancestry_p:
        if p_prime.type == node_p2.type:
            return False
    return True

def has_common_boundary_nephew(nephew_node, node_p2, node_p1):
    """Check if nephew_node (in tree of p2) shares a common boundary with node_p1."""
    ancestry_n = get_ancestry(nephew_node, node_p2)
    for n_prime in ancestry_n:
        if n_prime.type == node_p1.type:
            return False
    return True

def is_nephew(node, target):
    """Check if node is a child of target's brother."""
    if target.father is None or node.father is None:
        return False
    if target.father == node.father:
        return False
    grand_father = target.father.father
    if grand_father is None:
        return False
    return node.father in grand_father.children and target.father in grand_father.children

def find_uncle(nephew_node, target_node):
    """Finds the brother of target_node's father that is also the father of nephew_node."""
    current = nephew_node
    while current.father is not None:
        if current.father == target_node.father:
            return current
        current = current.father
    return None

def perform_merge(block_a, block_b):
    """Combines surface meshes, merges shared boundary vertices, simplifies, and dumps."""
    # Identify common points using Marching Cubes property: points on common cell edges are identical [S1]
    common_edges = set(block_a.cell_edges) & set(block_b.cell_edges)
    # Merge vertices on shared edges to handle numerical inaccuracy [S1]
    for edge in common_edges:
        merge_vertices(edge.vertices)
    # Simplify merged area using error criteria E0 [S1]
    # Prevent edge contraction where time lag sphere is not fully included in merged blocks [S1]
    simplify_merged_region(block_a, block_b, E0)
    # Dump finished components to disk [S1]
    dump_component_to_disk(block_a)

def mark_father_as_processed(father_node):
    """Marks the father node as completely processed so it cannot be used as a merge target."""
    father_node.processed = True

def merge_blocks(block_a, block_b):
    """Merges two blocks if they share a common boundary. Returns True if merged, False otherwise."""
    if block_a.father == block_b.father:
        # Brothers
        if has_common_boundary_brother(block_a, block_a.father, block_b):
            perform_merge(block_a, block_b)
            mark_father_as_processed(block_a.father)
            return True
    else:
        # Check Nephew relationship
        if is_nephew(block_a, block_b):
            uncle = find_uncle(block_a, block_b)
            if uncle is not None and has_common_boundary_nephew(block_a, uncle, block_b):
                perform_merge(block_a, block_b)
                return True
        if is_nephew(block_b, block_a):
            uncle = find_uncle(block_b, block_a)
            if uncle is not None and has_common_boundary_nephew(block_b, uncle, block_a):
                perform_merge(block_b, block_a)
                return True
    return False
```

**Edge Cases and Pitfalls:**
*   **Numerical Inaccuracy:** Vertex coordinates on boundaries may differ slightly [S1]. Do not use epsilon-based coordinate comparison for merging; use topological edge identity (Marching Cubes property) [S1].
*   **Ancestry Check Failure:** If an ancestor of the nephew shares the same type as the target, the blocks do not share a boundary (they are separated by a plane of the same orientation) [S2].
*   **Processing Order:** When brothers are merged, their father is marked "completely processed." This state must be tracked to prevent invalid merges involving that father as a target [S2].

## Subtopics

### [Boundary Point Identification and Merge Simplification](5296-boundary-point-identification-and-merge-simplification.md)
Boundary Point Identification and Merge Simplification is a post-processing step in parallel isosurface extraction that resolves geometric inconsistencies at the interfaces of spatially partitioned blocks. It identifies shared boundary points between adjacent sub-blocks, merges duplicate vertices caused by numerical inaccuracies, and simplifies the resulting triangulation to maintain topological integrity and visual quality. It differs from its parent, Restricted Adjacency Merging, which handles the logical/ancestry-based eligibility of blocks to merge; this method handles the geometric realization of those merges.

### STITCHJOINTREES
STITCHJOINTREES is an algorithm to stitch two local join trees (JT1 and JT2) for sub-domains sharing a common boundary into a single global join tree [S3]. It initializes the result as the union of JT1 and JT2, merges sorted node lists, and uses a Union-Find data structure to handle redundant nodes on the common boundary [S3]. It takes $O(n_t n_c \alpha(n_t n_c))$ time due to Find and Union calls [S3].

## Operating characteristics
*   **Time Complexity:** The merging logic complexity is not given in the sources [S1, S2]. The STITCHJOINTREES variant takes $O(n_t n_c \alpha(n_t n_c))$ time, where $n_t$ is the number of triangles and $n_c$ is related to the polynomial degree [S3].
*   **Memory Complexity:** Requires storage for the tree hierarchy, node types, and the Union-Find structure for stitching [S3].
*   **Strengths:** Significantly reduces idle time in parallel extraction by allowing asynchronous merging with nephews, improving load balancing when components are unevenly distributed [S1, S2].
*   **Limitations:** Requires careful implementation of the ancestry type checks to avoid invalid merges. The complexity of determining nephews and checking boundaries adds overhead compared to simple brother merging [S2].
*   **When to use:** When parallel extraction tasks have highly variable completion times (load imbalance) and the volume data has complex structures causing uneven distribution of isosurface components [S1, S2].

## Background
Restricted Adjacency Merging was introduced in the context of parallel isosurface extraction for very large geophysical datasets [S1, S2]. It addresses the limitation of strict hierarchical merging, which can lead to significant idle time if extraction times of sibling blocks differ drastically [S1, S2]. The method was developed to optimize load balancing on cluster environments managed by task schedulers like LSF-HPC [S1]. The STITCHJOINTREES variant appears in the context of computing contour trees for piecewise polynomial functions [S3].

## Sources
[S1] Isosurface extraction and interpretation on very large datasets in geophysics, https://inria.hal.science/inria-00277070v1, fetched 2026-10-26
[S2] Parallel extraction and simplification of large isosurfaces using an extended tandem algorithm, https://doi.org/10.1016/j.cad.2009.04.016, fetched 2026-10-26
[S3] Computing Contour Trees for 2D Piecewise Polynomial Functions, https://doi.org/10.1111/cgf.13165, fetched 2026-10-26
