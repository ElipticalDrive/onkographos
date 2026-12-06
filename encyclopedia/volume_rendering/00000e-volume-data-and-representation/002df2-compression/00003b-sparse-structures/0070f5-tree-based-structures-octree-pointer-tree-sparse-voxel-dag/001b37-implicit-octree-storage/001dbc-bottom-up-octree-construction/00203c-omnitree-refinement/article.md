# Omnitree Refinement

Also called: Anisotropic refinement, Omnitree construction

## Overview
Omnitree Refinement converts an initial omnitree into a target omnitree with higher anisotropic resolution by propagating dimension-specific refinement markers through the hierarchy [S1, unofficial]. It solves the problem of updating a sparse voxel representation to capture finer details in specific dimensions without globally increasing the tree depth [S1, unofficial]. Unlike standard octree refinement which treats all dimensions uniformly, Omnitree Refinement uses binary splitting labels to allow independent refinement rates per axis [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An initial omnitree $T$ with $N$ nodes, represented by a binary descriptor and a flat data array. Each node $v$ has a splitting label $\vec{b}(v) \in \{0, 1\}^d$ [S1, unofficial].
*   **Input:** A set of refinement markers $\vec{m}(v) \in \mathbb{N}^d$ specifying additional refinement levels per dimension. The default is $\vec{m}(v) = \vec{0}$ [S1, unofficial].
*   **Output:** A target omnitree $T'$ with $N'$ nodes, a new binary descriptor, and an index mapping $M$ from initial to target indices [S1, unofficial].

**Data Structures:**
*   **Binary Descriptor:** A linearized array storing the tree topology in Z-curve order. The splitting label $\vec{b}(v_i)$ for node $v_i$ is accessed as the $i$-th tuple of $d$ bits [S1, unofficial].
*   **Flat Data Array:** Stores spatial data at leaf nodes. Its length equals the number of leaves in the current tree [S1, unofficial].
*   **Markers:** $\vec{m}(v)$ is a vector of $d$ non-negative integers. Negative markers are used internally during the bottom-up sweep to compensate for existing splits [S1, unofficial].

**Definitions:**
*   **Domain:** $\Omega = (0, 1)^d$ [S1, unofficial].
*   **Rectangle:** A node $v$ with index $\vec{i}$ and per-dimension refinement levels $\vec{\ell}$ maps to $Q_{\vec{i},\vec{\ell}} = \prod_{j=1}^d (i_j 2^{-\ell_j}, (i_j + 1) 2^{-\ell_j})$ [S1, unofficial].
*   **Splitting Label:** $\vec{b}(v) \in \{0, 1\}^d$. If $b_j = 1$, the node is split in dimension $j$. The all-zero label $\vec{b} = \vec{0}$ denotes a leaf [S1, unofficial].
*   **Normalization:** Splits are gathered as high in the tree as possible to ensure a unique, shallowest representation [S1, unofficial].

**Algorithm Steps:**

1.  **Marker Attachment:**
    Initialize $\vec{m}(v) = \vec{0}$ for all nodes $v \in T$. Attach user-specified or computed refinement markers to the relevant nodes [S1, unofficial].

2.  **Bottom-Up Sweep:**
    Traverse the tree from leaves to root. For each node $v$ and dimension $j$:
    *   Markers migrate upward when all siblings share a common marker or already carry a split ($b_j = 1$) in dimension $j$ [S1, unofficial].
    *   Existing splits are compensated with negative markers to balance the upward migration [S1, unofficial].

3.  **Top-Down Sweep:**
    Traverse the tree from root to leaves. If a node $v$ has a marker $\vec{m}(v)$ that cannot be resolved by its current children (e.g., markers lifted too high), push the excess markers down to its children where the refinement can be resolved [S1, unofficial].

4.  **Tree Construction:**
    Perform a preorder depth-first traversal to greedily construct the target descriptor [S1, unofficial].
    *   At each rectangle $q$, locate the initial node $s$ whose rectangle covers $q$ [S1, unofficial].
    *   Child rectangles are identified by substituting trailing $\lambda$ entries in $\vec{b}(v)$ with $0$ or $1$, and the procedure recurses [S1, unofficial].
    *   At leaf nodes, the subtree is expanded directly from $\vec{m}$ [S1, unofficial].
    *   Positive markers increase branching (requiring grandchild adoption) and negative markers decrease branching (requiring node culling) [S1, unofficial].

5.  **Index Mapping:**
    Compute the mapping $M: \{0, \dots, N-1\} \rightarrow \mathcal{P}(\{0, \dots, N'-1\})$ [S1, unofficial].
    *   For a refined leaf node $v_i$ with target splitting label $\vec{b}(v_i)$, the mapping covers a range of target indices: $M[i] = \{i', i'+1, \dots, i'+2^{|\vec{b}(v_i)|}\}$, where $i'$ is the target index of $v_i$ [S1, unofficial].
    *   For non-refined nodes $j > i$, the shift is $\delta = 2^{|\vec{b}(v_i)|}$, so $M[j] = \{j + \delta\}$ [S1, unofficial].

6.  **Normalization (Optional Post-Processing):**
    The resulting tree $T'$ is valid but may not be in the unique normalized representation [S1, unofficial]. To normalize:
    *   Detect nodes violating the uniqueness condition [S1, unofficial].
    *   Attach positive markers to the node and negative markers to its children [S1, unofficial].
    *   Apply the tree construction step [S1, unofficial].
    *   Repeat until no nodes in the newly constructed tree violate the uniqueness condition [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def omnitree_refinement(initial_tree, markers):
    """
    initial_tree: List of dicts, each with:
        - 'b': splitting label (tuple of d bits)
        - 'children': list of child indices (empty for leaves)
        - 'm': marker vector (tuple of d ints)
        - 'parent': parent index (None for root)
    markers: Dict mapping node index to marker vector (tuple of d ints)
    Returns: target_tree, index_mapping
    """
    d = len(initial_tree[0]['b'])
    N = len(initial_tree)
    
    # Step 1: Marker Attachment
    for i in range(N):
        initial_tree[i]['m'] = tuple(markers.get(i, (0,) * d))
        
    # Step 2: Bottom-Up Sweep
    # Collect nodes in reverse topological order to guarantee leaves are processed before parents
    order = []
    stack = [0]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in initial_tree[u]['children']:
            stack.append(c)
            
    for i in range(N - 1, -1, -1):
        node = initial_tree[order[i]]
        if not node['children']:
            parent_idx = node['parent']
            if parent_idx is not None:
                parent = initial_tree[parent_idx]
                for j in range(d):
                    siblings = [initial_tree[c] for c in initial_tree[parent_idx]['children']]
                    all_share = all(s['m'][j] == node['m'][j] for s in siblings)
                    has_split = node['b'][j] == 1
                    
                    if all_share and node['m'][j] > 0:
                        parent['m'] = list(parent['m'])
                        parent['m'][j] += node['m'][j]
                        parent['m'] = tuple(parent['m'])
                    elif has_split:
                        # Compensate existing split with negative marker
                        parent['m'] = list(parent['m'])
                        parent['m'][j] -= 1
                        parent['m'] = tuple(parent['m'])

    # Step 3: Top-Down Sweep
    # Push markers lifted too high down to children where refinement can be resolved
    for i in range(N):
        node = initial_tree[order[i]]
        if node['children']:
            for j in range(d):
                if node['m'][j] > 0:
                    for child_idx in node['children']:
                        child = initial_tree[child_idx]
                        child['m'] = list(child['m'])
                        child['m'][j] += node['m'][j]
                        child['m'] = tuple(child['m'])
                    node['m'] = (0,) * d

    # Step 4: Tree Construction & Index Mapping
    target_tree = []
    index_mapping = {i: [] for i in range(N)}
    
    def get_child_labels(b):
        """Generates child splitting labels by substituting trailing lambda entries."""
        last_split = -1
        for k in range(len(b) - 1, -1, -1):
            if b[k] == 1:
                last_split = k
                break
        if last_split == -1:
            return []
        children = []
        for val in [0, 1]:
            child_b = list(b)
            child_b[last_split] = val
            # Lower dimensions become 0
            for k in range(last_split):
                child_b[k] = 0
            children.append(tuple(child_b))
        return children

    def build_subtree(node_idx, current_target_idx):
        node = initial_tree[node_idx]
        new_b = list(node['b'])
        for j in range(d):
            if node['m'][j] > 0:
                new_b[j] = 1
        new_b = tuple(new_b)
        
        new_node = {
            'b': new_b,
            'children': [],
            'm': (0,) * d
        }
        target_tree.append(new_node)
        target_idx = len(target_tree) - 1
        index_mapping[node_idx].append(target_idx)
        
        if new_b == (0,) * d:
            return target_idx
        else:
            child_labels = get_child_labels(new_b)
            for _ in child_labels:
                child_target_idx = build_subtree(node_idx, target_idx)
                target_tree[target_idx]['children'].append(child_target_idx)
            return target_idx

    for i in range(N):
        if not index_mapping[i]:
            build_subtree(i, 0)
            
    return target_tree, index_mapping
```

**Edge Cases and Pitfalls:**
*   **Precision:** Marker values are handled as integers to maintain exact dyadic rational boundaries [S1, unofficial].
*   **Normalization:** The iterative normalization step is required if the initial tree is not in its unique normalized representation [S1, unofficial].
*   **Degenerate Input:** Empty trees or inconsistent marker assignments require explicit validation before execution [G].

## Subtopics

### [Omnitree Coarsening](3450-omnitree-coarsening.md)
Omnitree Coarsening reverses Omnitree Refinement by fusing children of a node $v$ along a set of dimensions $C$, reducing the number of children and simplifying the tree structure while preserving the set of leaf boxes. It is distinguished from general tree pruning by its specific mechanism of decrementing selected positions from the splitting label via negative markers, ensuring the resulting structure remains a valid omnitree with normalized splitting labels. The method restricts operations to last-level coarsening requests, guaranteeing that fusion is well-defined without requiring complex subtree rotation or validation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Supports anisotropic refinement, allowing independent control over resolution in each dimension [S1, unofficial].
*   **Limitations:** The normalization step can be iterative and costly if the initial tree is far from normalized [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Omnitrees partition a $d$-dimensional Cartesian domain $\Omega \subset \mathbb{R}^d$ into $N$ nonoverlapping subdomains where boundaries occur at dyadic rationals [S1, unofficial]. The concept of using splitting labels to encode dyadic partitions allows for flexible tree structures that adapt to the geometry of the data [S1, unofficial]. The refinement algorithm is part of a broader framework for dynamic omnitree transformations [S1, unofficial].

## Sources
[S1] Towards Fully Dynamic Omnitrees: Moment-Conserving Anisotropic Compression With Wavelets, https://doi.org/10.48550/arxiv.2607.04881, fetched 2026-10-26 (unofficial)
