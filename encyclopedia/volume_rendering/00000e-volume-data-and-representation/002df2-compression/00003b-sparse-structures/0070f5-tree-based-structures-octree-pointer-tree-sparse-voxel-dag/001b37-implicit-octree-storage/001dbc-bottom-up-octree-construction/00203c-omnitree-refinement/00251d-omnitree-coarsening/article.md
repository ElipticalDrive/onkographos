# Omnitree Coarsening

Also called: Last-level coarsening, reverse refinement

## Overview
Omnitree Coarsening reverses Omnitree Refinement by fusing children of a node $v$ along a set of dimensions $C$, reducing the number of children and simplifying the tree structure while preserving the set of leaf boxes [S1, unofficial]. It is distinguished from general tree pruning by its specific mechanism of decrementing selected positions from the splitting label via negative markers, ensuring the resulting structure remains a valid omnitree with normalized splitting labels [S1, unofficial]. The method restricts operations to last-level coarsening requests, guaranteeing that fusion is well-defined without requiring complex subtree rotation or validation [S1, unofficial].

## How it works
The method operates by applying coarsening markers to internal nodes of the omnitree [S1, unofficial]. These markers instruct the tree construction algorithm to remove specific split dimensions from a node's splitting label, effectively merging the node's children [S1, unofficial]. The implementation relies on the assumption of last-level coarsening, where the operation is restricted to reversing refinements that occurred at the deepest level of the current tree, ensuring that the subtrees being merged are identical and the fusion is well-defined [S1, unofficial].

### Inputs and Outputs
*   **Input:** An initial omnitree $T$ represented as a linearized descriptor, and a set of coarsening requests attached to internal nodes [S1, unofficial].
*   **Output:** A target omnitree $T'$ with a new linearized descriptor and a mapping $M$ from indices in $T$ to indices in $T'$ [S1, unofficial].

### Data Structures
*   **Splitting Label $\vec{b}(v)$:** A binary vector of length $d$ (where $d$ is the dimensionality). $\vec{b}(v)_j = 1$ indicates a split in dimension $j$, and $0$ indicates no split [S1, unofficial].
*   **Coarsening Marker $\vec{m}(v)$:** A vector of length $d$ with values in $\{-1, 0\}$. $m_j = -1$ if dimension $j$ is to be coarsened, and $m_j = 0$ otherwise [S1, unofficial].
*   **Mapping $M$:** An array or hash map where $M[a]$ stores the index of the corresponding node in the target tree $T'$ for a node at index $a$ in the initial tree $T$ [S1, unofficial].

### Definitions
Let $v$ be an internal node of a $d$-dimensional omnitree [S1, unofficial].
Let $\sigma(v) = \{j \in D : b_j(v) = 1\}$ be the set of split dimensions for node $v$ [S1, unofficial].
Let $C \subseteq \sigma(v), C \neq \emptyset$ be the set of dimensions in which coarsening is requested [S1, unofficial].
Let $\bar{C} = \sigma(v) \setminus C$ be the set of split dimensions that remain after coarsening [S1, unofficial].

### Steps

1.  **Attach Markers:** For each node $v$ targeted for coarsening, attach a negative marker $\vec{m}(v)$ to the internal node itself [S1, unofficial]. The marker is defined such that $m_j(v) = -1$ for all $j \in C$ and $m_j(v) = 0$ otherwise [S1, unofficial]. Unlike refinement markers, these negative markers do not propagate during upward or downward sweeps [S1, unofficial].
2.  **Compute New Splitting Label:** Calculate the new splitting label $\vec{b}(v')$ for the coarsened node $v'$ using component-wise addition:
    $$ \vec{b}(v') = \vec{b}(v) + \vec{m}(v) $$
    Since $b_j \in \{0, 1\}$ and $m_j \in \{-1, 0\}$:
    *   If $b_j(v) = 1$ and $m_j(v) = -1$, then $b_j(v') = 0$ (dimension removed from split) [S1, unofficial].
    *   If $b_j(v) = 1$ and $m_j(v) = 0$, then $b_j(v') = 1$ (dimension retained) [S1, unofficial].
    *   If $b_j(v) = 0$, then $b_j(v') = 0$ [S1, unofficial].
3.  **Determine Fusion Groups:** The $2^{|\sigma(v)|}$ children of $v$ in the initial tree are indexed by local Morton codes (binary tuples) $e \in \{0, 1\}^{\sigma(v)}$ [S1, unofficial]. Children are grouped for fusion based on their coordinates in the non-coarsened dimensions $\bar{C}$ [S1, unofficial]. All children sharing the same indices in $\bar{C}$ are fused into a single child $v'_a$ in the target tree [S1, unofficial]. The target node $v'$ will have $2^{|\bar{C}|}$ children [S1, unofficial].
4.  **Construct Target Descriptor and Mapping:** Iterate through the initial tree's linearized descriptor to build $T'$ and $M$ [S1, unofficial]. When encountering the first member $v_a$ of a fusion group (identified by its location code stack $\$$), emit the corresponding node $v'_a$ in the target tree [S1, unofficial]. Record the mapping: $M[a] = \text{index}(v'_a)$ [S1, unofficial]. Identify all other members $v_i$ of the same fusion group by appending their local binary location to the location code stack $\$$ and locating them in the initial tree's structure [S1, unofficial]. For each subsequent member $v_i$ in the group, set $M[i] = \text{index}(v'_a)$ to map them to the same target node [S1, unofficial]. Skip emitting duplicate nodes for $v_i$ in the target descriptor; they are conceptually merged into $v'_a$ [S1, unofficial].
5.  **Handle Leaf Absorption (Special Case):** If $C = \sigma(v)$, then $\bar{C} = \emptyset$ and $\vec{b}(v') = \vec{0}$ [S1, unofficial]. The node $v'$ becomes a leaf with no children [S1, unofficial]. No children of $v'$ are emitted to the target tree [S1, unofficial]. All $2^{|\sigma(v)|}$ direct children of $v$ in the initial tree (which are leaves) are mapped to the index of $v'$ in $M$ [S1, unofficial]. These children are identified as the immediate successors of $v$ in the initial tree's linearized descriptor [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coarsen_omnitree(initial_tree, coarsening_requests):
    """
    Coarsens an omnitree based on negative markers.
    
    Args:
        initial_tree: List of node descriptors [{'splitting_label': tuple, 'children_indices': list, 'location_code': tuple}, ...]
        coarsening_requests: Dict mapping node_index -> set of dimensions to coarsen.
        
    Returns:
        target_tree: List of node descriptors for the coarsened omnitree.
        mapping: Dict mapping initial_index -> target_index.
    """
    target_tree = []
    mapping = {}
    # Location code stack ($) tracks the path from root to current node during traversal
    location_stack = []

    def traverse(node_idx, current_loc):
        location_stack.append(current_loc)
        node = initial_tree[node_idx]
        b = list(node['splitting_label'])
        children = node['children_indices']

        if node_idx in coarsening_requests:
            dims_to_coarsen = coarsening_requests[node_idx]
            # Compute new splitting label: b(v') = b(v) + m(v) component-wise
            for j in dims_to_coarsen:
                if b[j] == 1:
                    b[j] = 0
            remaining_dims = [j for j, val in enumerate(b) if val == 1]
            num_remaining = len(remaining_dims)

            # Group children for fusion based on coordinates in remaining dimensions
            fused_groups = {}  # key: tuple of bits in remaining dims -> target_node_idx

            for i, child_idx in enumerate(children):
                # Derive local Morton code bits for this child relative to parent
                # Assuming children are ordered by local Morton code in the linearized descriptor
                local_bits = tuple((i >> d) & 1 for d in range(num_remaining))
                key = local_bits

                if key not in fused_groups:
                    # First member of group: emit target node v'a
                    new_target_idx = len(target_tree)
                    fused_groups[key] = new_target_idx

                    new_node = {
                        'splitting_label': tuple(b),
                        'children_indices': [],
                        'location_code': current_loc + local_bits
                    }
                    target_tree.append(new_node)

                    # Record mapping for first child: M[a] = index(v'a)
                    mapping[child_idx] = new_target_idx
                else:
                    # Subsequent members: map to same target node
                    mapping[child_idx] = fused_groups[key]

            # Special case: all split dimensions removed (b(v') = 0)
            # v' becomes a leaf. All initial children map to v' index.
            # Handled by the loop above; fused_groups contains one empty key.
        else:
            # No coarsening: emit node as-is
            new_target_idx = len(target_tree)
            new_node = {
                'splitting_label': tuple(b),
                'children_indices': [],
                'location_code': current_loc
            }
            target_tree.append(new_node)
            mapping[node_idx] = new_target_idx

        # Recursively traverse children
        for child_idx in children:
            # Determine child's location code by appending its local Morton code
            child_local = get_child_local_morton(child_idx, node)
            traverse(child_idx, current_loc + child_local)

        location_stack.pop()

    def get_child_local_morton(child_idx, parent_node):
        # Extract local Morton code bits for a child relative to its parent
        sigma = parent_node['splitting_label']
        split_dims = [j for j, val in enumerate(sigma) if val == 1]
        # Find position of child_idx among children in the linearized descriptor
        pos = parent_node['children_indices'].index(child_idx)
        bits = []
        for d in range(len(split_dims) - 1, -1, -1):
            bits.append((pos >> d) & 1)
        return tuple(bits)

    # Start traversal from root (index 0)
    traverse(0, ())
    return target_tree, mapping
```

### Parameters and Edge Cases
*   **Last-Level Restriction:** Coarsening is restricted to nodes whose children are all leaves [S1, unofficial]. This ensures that the subtrees being fused are identical, avoiding complex conditional logic [S1, unofficial].
*   **Precision:** The method relies on exact binary arithmetic for splitting labels. No floating-point operations are involved in the structural changes [G].
*   **Degenerate Input:** If a coarsening request is made on a node that is not an internal node (i.e., a leaf), the operation is invalid. The algorithm assumes valid input where $C \subseteq \sigma(v)$ [G].

## Subtopics

### [User-Defined ROI Refinement](23548-user-defined-roi-refinement.md)
An interactive technique that uses coarsening and refinement to allow users to dynamically adjust detail levels in specific regions of interest, balancing performance and fidelity.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Coarsening reuses the existing tree construction infrastructure from the refinement algorithm [S1, unofficial]. The restriction to last-level coarsening avoids the need for complex subtree rotation or validation [S1, unofficial].
*   **Strengths:** Allows for dynamic reduction of memory footprint and rendering complexity. Preserves the omnitree's normalization and uniqueness properties [S1, unofficial].
*   **Limitations:** Cannot coarsen arbitrary internal nodes; restricted to last-level refinements. Requires careful management of the mapping array to ensure data consistency for compression [S1, unofficial].

## Background
Omnitree Coarsening was introduced as part of the framework for fully dynamic omnitrees, specifically in the context of moment-conserving anisotropic compression with wavelets [S1, unofficial]. The method was developed to support interactive volume rendering of large scattered datasets, where users need to dynamically adjust the level of detail [S1, unofficial]. The approach is detailed in the paper "Towards Fully Dynamic Omnitrees: Moment-Conserving Anisotropic Compression With Wavelets" [S1, unofficial].

## Sources
[S1] Towards Fully Dynamic Omnitrees: Moment-Conserving Anisotropic Compression With Wavelets, https://doi.org/10.48550/arxiv.2607.04881, fetched 2026-10-26 (unofficial)
