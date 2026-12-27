# Occupancy Histogram Tree

Also called: Occupancy Classes, Occupancy Histograms

## Overview
The Occupancy Histogram Tree (OHT) is a sparse data structure for volume rendering that replaces binary occupancy flags with histograms over three classes: empty, non-empty, and unknown [S1, unofficial]. Unlike standard octrees where a non-empty child forces all ancestors to be non-empty, the OHT computes parent occupancy via histogram summation, allowing precise empty-space skipping even when only a subset of a parent's children are visible [S1, unofficial]. It supports delayed culling via the "unknown" class, enabling scalable rendering of large datasets by deferring expensive metadata checks until a ray actually probes the region [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volume dataset with associated metadata (e.g., min/max scalar values, object IDs), a transfer function, and a set of active objects.
- Output: An octree structure where each node stores an occupancy histogram, enabling efficient ray traversal and empty-space skipping.

**Data Structures:**
Each node in the tree contains:
- `histogram`: An array of three integers `[count_empty, count_non_empty, count_unknown]`.
- `children`: An array of 8 pointers to child nodes (for internal nodes).
- `occupancy_class`: A single enum value (`EMPTY`, `NON_EMPTY`, `UNKNOWN`) stored only in leaf nodes.

Leaf nodes do not store a full histogram; they store only their direct occupancy class [S1, unofficial].

**Steps:**

1. **Leaf Classification (Culling):**
   For each leaf node, determine its occupancy class by comparing stored metadata against the current transfer function and active objects [S1, unofficial]:
   - If all contained objects are globally disabled, the class is `EMPTY`.
   - If the node has zero opacity (min/max scalar values result in zero opacity under the transfer function), the class is `EMPTY`.
   - Otherwise, the class is `NON_EMPTY`.
   - If culling is deferred (delayed culling), the class is set to `UNKNOWN` [S1, unofficial].

2. **Histogram Propagation:**
   Traverse the tree recursively in depth-first order starting at the root [S1, unofficial]:
   - For each internal node, first visit all 8 children.
   - After children return, compute the node's histogram as the sum of its children's histograms:
     $$
     H_{node} = \sum_{i=0}^{7} H_{child_i}
     $$
     where $H_{node}$ and $H_{child_i}$ are the 3-element histograms of the node and its $i$-th child, respectively.
   - Leaf nodes do not propagate histograms; they provide their single occupancy class count (e.g., if a leaf is `NON_EMPTY`, its histogram is `[0, 1, 0]`) [S1, unofficial].

3. **Tree Growth:**
   If a ray encounters a region not present in the tree (an occupancy miss for a missing node), the tree is automatically grown to include that node. New nodes are initialized with the `UNKNOWN` class [S1, unofficial].

4. **Ray Traversal Interaction:**
   During ray casting, if a ray segment falls within a node classified as `UNKNOWN`, the ray-caster generates an occupancy miss. This triggers asynchronous culling to determine the true class (`EMPTY` or `NON_EMPTY`) before proceeding [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_histogram(node):
    """
    Recursively computes the occupancy histogram for a node.
    Assumes children are already processed if internal.
    """
    if node.is_leaf():
        # Leaf nodes store their class directly
        if node.occupancy_class == EMPTY:
            return [1, 0, 0]
        elif node.occupancy_class == NON_EMPTY:
            return [0, 1, 0]
        else: # UNKNOWN
            return [0, 0, 1]
    else:
        # Internal node: sum children's histograms
        total_histogram = [0, 0, 0]
        for child in node.children:
            child_hist = compute_histogram(child)
            for k in range(3):
                total_histogram[k] += child_hist[k]
        return total_histogram

def classify_leaf(leaf_node, transfer_function, active_objects):
    """
    Determines the occupancy class of a leaf node.
    """
    # Check if all objects are disabled
    if all_objects_disabled(leaf_node.objects, active_objects):
        leaf_node.occupancy_class = EMPTY
        return

    # Check opacity based on metadata
    min_val = leaf_node.metadata.min_scalar
    max_val = leaf_node.metadata.max_scalar
    opacity = transfer_function.evaluate(min_val, max_val)
    
    if opacity == 0:
        leaf_node.occupancy_class = EMPTY
    else:
        # For delayed culling, this might be set to UNKNOWN initially
        # and resolved later. Here we assume immediate culling for simplicity
        # unless deferred mode is explicitly enabled.
        leaf_node.occupancy_class = NON_EMPTY
```

**Parameters:**
- **Occupancy Classes:** `EMPTY` (region is transparent/occluded), `NON_EMPTY` (region has visible content), `UNKNOWN` (culling not yet performed) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Non-Empty Propagation:** In standard octrees, a non-empty leaf implies all parents are non-empty. In OHT, this is not true; parents are computed via histogram summation. A parent may have a non-zero `count_non_empty` but also a high `count_empty`, allowing for more granular culling [S1, unofficial].
- **Precision:** Histogram counts can grow large for deep trees. Ensure integer types are sufficient to avoid overflow [G].
- **Delayed Culling:** If `UNKNOWN` nodes are not resolved, rays may waste time traversing potentially empty regions. Implement a background thread or asynchronous task to resolve `UNKNOWN` nodes when they are frequently accessed [G].

## Operating characteristics
- **Time Complexity:** Histogram propagation is $O(N)$ where $N$ is the number of nodes in the tree. Ray traversal is accelerated by skipping empty regions, but unknown regions may cause additional culling overhead.
- **Memory Complexity:** Each internal node stores a 3-integer histogram. Leaf nodes store a single enum. This is slightly more memory than a binary flag but allows for more efficient culling in sparse volumes.
- **Strengths:** Enables efficient empty-space skipping in large-scale volumes by avoiding the "non-empty parent" bottleneck of standard octrees. Supports delayed culling for scalability.
- **Limitations:** Requires additional memory for histograms. Delayed culling adds complexity to the ray-caster and may require synchronization mechanisms.
- **When to Use:** Large-scale volume rendering where empty space is significant and standard octree culling is inefficient due to sparse non-empty regions.
- **When Not to Use:** Small volumes where the overhead of histogram computation outweighs the benefits, or when immediate culling is critical and asynchronous processing is not feasible.

## Background
The Occupancy Histogram Tree was introduced in the context of the SparseLeap system for efficient empty space skipping in large-scale volume rendering [S1, unofficial]. It addresses limitations of standard occupancy octrees by allowing more granular control over empty space detection through histogram-based aggregation.

## Sources
[S1] SparseLeap: Efficient Empty Space Skipping for Large-Scale Volume Rendering, https://repository.kaust.edu.sa/handle/10754/625462, fetched 2026-12-26 (unofficial)
