# Histogram Pyramid-based Octree Construction

Also called: Octree Construction Using Histogram Pyramids

## Overview
This method initializes pointer-based octrees by parallelizing the construction of internal and leaf node lists using histogram pyramids [S1, unofficial]. It differs from standard SVO builders by explicitly separating internal and leaf structures during the GPU-based reduction phase, allowing for efficient pointer resolution via co-traversal [S1, unofficial].

## How it works
**Inputs:** A set of voxel coordinates or binary classified input data representing occupied regions [S1, unofficial].
**Outputs:** An octree structure consisting of an internal node list and a leaf node list, where internal nodes store pointers to children and leaf nodes store values [S1, unofficial].

**Data Structures:**
1.  **Internal Node List:** Stores internal nodes. Each node contains an array of pointers initialized to `-1` (not-set flag) [S1, unofficial].
2.  **Leaf Node List:** Stores leaf nodes. Each node contains a value [S1, unofficial].
3.  **Histogram Pyramids:** Two temporary GPU-resident structures generated via parallel reductions [S1, unofficial].

**Algorithm Steps:**

1.  **Generate Histogram Pyramids:**
    Compute the internal and leaf histogram pyramids from the input data using parallel reductions, temporarily storing them on the GPU [S1, unofficial].

2.  **Parallel Node Construction:**
    Execute the construction phase in parallel for all $n_{internal} + n_{leaf}$ final octree nodes [S1, unofficial]. Distinguish between two traversal types:

    **A. Internal Node Traversal:**
    *   Initialize all pointers in the internal node list to `-1` (not-set flag) [S1, unofficial].
    *   Traverse the internal histogram pyramid from root to children to resolve parent-child relationships [S1, unofficial].
    *   **Termination Condition:** Unlike voxel list generation which stops at the leaf level, this traversal can terminate at internal levels of the histogram pyramid [S1, unofficial].
    *   **Index Matching:** If an index is exactly matched during traversal, an internal node is found [S1, unofficial].
    *   **Parent Resolution:** To find the parent of an internal node at index $I$, look at the index one level above $I$ in the histogram pyramid [S1, unofficial].
        *   *Example:* To find the parent of index 6, increase by one to 7. Check histogram pyramid entries until finding the node corresponding to 7. The parent node is at index $8 - 1 = 7$ [S1, unofficial].
    *   **Pointer Writing:** Children write their index into their parent’s pointer array [S1, unofficial].
    *   **Limitation:** This step initializes all internal nodes except the highest level (root), which points to leaves and is handled in leaf traversal [S1, unofficial].

    **B. Leaf Node Traversal:**
    *   Write values into leaf nodes [S1, unofficial].
    *   Set pointers from the lowest level internal nodes to leaf nodes [S1, unofficial].
    *   **Reverse Order:** Write pointers in reverse order [S1, unofficial].
    *   **Co-traversal:** Traverse both the internal and leaf histogram pyramids simultaneously (co-traversal) to find the leaf node's parent index [S1, unofficial].
    *   **Parent Retrieval:** Retrieve the parent node index from the internal node histogram pyramid while traversing the leaf histogram pyramid [S1, unofficial].
    *   **Pointer Writing:** Write the leaf node index into the parent internal node's pointer array [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def histogram_pyramid_octree_construction(voxel_data):
    # Step 1: Generate two histogram pyramids (internal and leaf) using reductions [S1, unofficial]
    # Temporarily store them on the GPU [S1, unofficial]
    internal_hist_pyramid = compute_histogram_pyramid(internal_nodes_data) # Not given in the sources.
    leaf_hist_pyramid = compute_histogram_pyramid(leaf_nodes_data)       # Not given in the sources.

    n_internal = len(internal_node_list)
    n_leaf = len(leaf_node_list)

    # Step 2: Execute construction in parallel for all n_internal + n_leaf final octree nodes [S1, unofficial]

    # Internal Node Traversal
    for node_index in range(n_internal):
        # Set all pointers to -1 (not-set flag) [S1, unofficial]
        internal_node_list[node_index].pointers = [-1] * 8

        # Traverse histogram pyramid down to children [S1, unofficial]
        # Children write their index into their parent’s pointer [S1, unofficial]
        # Start at root. Terminate on internal levels if index exactly matched [S1, unofficial]
        current_idx = node_index
        target = current_idx + 1
        parent_idx = -1
        for level in internal_hist_pyramid:
            if level[target] == target:
                parent_idx = level[target] - 1
                break
        # Find parent node at index one level above current node I [S1, unofficial]
        internal_node_list[parent_idx].pointers[get_child_slot(current_idx)] = current_idx

    # Leaf Node Traversal
    for leaf_index in range(n_leaf):
        # Write values into octree leaf nodes [S1, unofficial]
        leaf_node_list[leaf_index].value = get_leaf_value(leaf_index)

        # Set pointers from lowest level internal nodes to leaf nodes [S1, unofficial]
        # Write pointers in reverse order [S1, unofficial]
        # Traverse to leaf nodes using same algorithm as voxel list generation [S1, unofficial]
        # Perform co-traversal on both internal and leaf histogram pyramids to find leaf node's parent index [S1, unofficial]
        internal_parent_idx, _ = co_traverse_histograms(leaf_index, internal_hist_pyramid, leaf_hist_pyramid)

        # Retrieve parent node index from internal node histogram pyramid [S1, unofficial]
        # Write pointer and value for each leaf node [S1, unofficial]
        internal_node_list[internal_parent_idx].pointers[get_child_slot(leaf_index)] = leaf_index

# Helper functions
def compute_histogram_pyramid(data):
    # Not given in the sources. Standard parallel prefix-sum reduction.
    return []

def get_child_slot(index):
    # Adaptation of Morton order computations for octrees [S1, unofficial]
    # Exact Morton code extraction not detailed in sources.
    return index % 8

def co_traverse_histograms(leaf_index, internal_hist, leaf_hist):
    # Not given in the sources. Executes exact same traversal steps in both pyramids [S1, unofficial].
    # Retrieves parent node index from internal node histogram pyramid [S1, unofficial].
    return find_parent_in_histogram(leaf_index, internal_hist), leaf_index

def find_parent_in_histogram(idx, hist):
    # Increase by one, check with histogram pyramid entries until finding node corresponding to idx+1 [S1, unofficial]
    target = idx + 1
    for level in hist:
        if level[target] == target:
            return level[target] - 1
    return -1
```

**Parameters:**
*   **Morton Order:** Required for spatial sorting. Adaptation from quad- to octree requires updating Morton code computations [S1, unofficial].
*   **Not-Set Flag:** `-1` [S1, unofficial].

**Edge Cases:**
*   **Root Node:** The highest level internal nodes point to leaves and are only written during leaf traversal [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Memory:** Requires temporary storage for two histogram pyramids on the GPU [S1, unofficial].
*   **Strengths:** Fully parallelizable construction of both internal and leaf lists; efficient pointer resolution via histogram traversal [S1, unofficial].
*   **Limitations:** Requires significant GPU memory for temporary histogram structures; complex traversal logic for parent resolution [S1, unofficial].

## Background
This method is based on the work of Ziegler [S1, unofficial], who explained the use of histogram pyramids for initializing octrees. It generalizes previous quadtree construction methods to octrees by adapting Morton order computations [S1, unofficial]. The approach is part of the JiTTree construction pipeline, following the selection of optimal brick types [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
