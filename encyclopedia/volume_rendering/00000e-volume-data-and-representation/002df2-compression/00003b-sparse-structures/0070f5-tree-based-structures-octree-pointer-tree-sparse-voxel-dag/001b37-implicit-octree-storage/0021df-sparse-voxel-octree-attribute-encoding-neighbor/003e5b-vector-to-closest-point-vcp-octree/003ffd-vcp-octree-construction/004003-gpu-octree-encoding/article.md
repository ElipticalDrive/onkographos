# GPU Octree Encoding
Also called: 32-bit Signed Integer Octree Node

## Overview
This method defines the memory layout and traversal optimization for the implicit octree used in VCP surface ray-casting [S1, unofficial]. It encodes the octree hierarchy into a compact array of 32-bit signed integers to eliminate explicit pointer indirections on the GPU [S1, unofficial]. It differs from standard octrees by packing internal node children, empty leaf distances, and non-empty leaf indices into a single signed integer per node [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A constructed VCP octree hierarchy from [VCP Octree Construction](10082-vcp-octree-construction.md) [S1, unofficial].
*   **Output:** A flat array of 32-bit signed integers representing the octree nodes, and a separate data structure for non-empty leaf VCP data [S1, unofficial].

**Data Structures:**
1.  **Octree Array:** A contiguous array of 32-bit signed integers where each element represents one node [S1, unofficial].
2.  **VCP Leaf Data:** A separate structure storing the actual VCP vectors for non-empty leaves [S1, unofficial]. Each non-empty leaf stores $2^3 = 8$ VCP vectors, with adjacent overlapping leaves sharing 4 vectors to reduce memory requirements [S1, unofficial].

**Construction Steps:**
1.  Build the octree bottom-up from the VCP grid [S1, unofficial].
2.  Stop construction at a level where the memory requirement falls below a given threshold, creating an indirection pool of root nodes instead of a single root [S1, unofficial].
3.  Encode each node into a 32-bit signed integer based on its type [S1, unofficial].
4.  Store the VCP vectors for non-empty leaves in the separate data structure, sorting leaves to maximize vector sharing between overlapping adjacent blocks [S1, unofficial].

**Node Layout and Formulas:**
The encoding depends on the node type:
1.  **Internal Node:** The integer stores the index of the first child [S1, unofficial]. The 8 children are stored at subsequent locations in the array, from `index` to `index + 7` [S1, unofficial]. The maximum valid index for a child is `0x40000000 - 1` ($2^{30} - 1$) [S1, unofficial].
2.  **Empty Leaf:** The integer is $\ge 0x40000000$ ($2^{30}$) [S1, unofficial]. It encodes the minimum distance $d_{min}$ to the nearest VCP vector for all grid points on the boundary of the spatial region covered by this node [S1, unofficial]. The value is computed as:
    $$v = \left(\min\left(\frac{d_{min}}{D}, 1\right) \cdot (2^{30} - 1)\right) + 2^{30}$$
    where $D$ is a cutoff value [S1, unofficial].
3.  **Non-Empty Leaf:** The integer is negative, specifically `-(leafIdx + 1)` [S1, unofficial]. `leafIdx` is an index pointing into the separate VCP leaf data structure [S1, unofficial].

**Parameters:**
*   **Threshold:** Construction stops when memory requirement falls below a given threshold, creating an indirection pool rather than a single root node [S1, unofficial].
*   **Step Size Restriction:** The planar step size optimization is restricted by a threshold of $2\epsilon$ to prevent artifacts from non-planar surfaces [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Using the planar step size formula without restriction leads to rendering artifacts because the surface is not planar on a larger scale [S1, unofficial].
*   The indirection pool means traversal may start from multiple root indices rather than a single global root [S1, unofficial].

**Pseudocode (Encoding/Decoding):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_node(node_type, value):
    if node_type == "internal":
        return value  # index of first child, < 2^30
    elif node_type == "empty_leaf":
        d_min, D = value
        return int(min(d_min / D, 1.0) * (2**30 - 1) + 2**30)
    elif node_type == "non_empty_leaf":
        leaf_idx = value
        return -(leaf_idx + 1)

def decode_node(encoded_int):
    if encoded_int >= 0:
        if encoded_int < 2**30:
            return "internal", encoded_int
        else:
            d_min = (encoded_int - 2**30) / (2**30 - 1)
            return "empty_leaf", d_min
    else:
        leaf_idx = -encoded_int - 1
        return "non_empty_leaf", leaf_idx

# Traversal starts from any index in the indirection pool rather than a single root.
# Sources do not specify the exact pool management algorithm [G].
```

## Subtopics

### Optimized Ray Marching
A traversal optimization strategy for the GPU-encoded octree [S1, unofficial]. It avoids root-to-leaf traversal at every step by caching the last visited node index, reusing it for subsequent steps when the step size is small [S1, unofficial]. It further optimizes by caching the 8 VCP vectors of the current non-empty leaf in local memory [S1, unofficial]. This enables avoiding re-accessing the same values in global memory while staying in the same cell during small step sizes [S1, unofficial]. It uses a planar surface assumption to calculate larger step sizes ($s = d / (\|vcp\| \cdot r)$), but restricts this increase by a threshold ($2\epsilon$) to prevent artifacts from non-planar surfaces [S1, unofficial].

## Operating characteristics
*   **Memory Efficiency:** By encoding the tree in a flat array of 32-bit integers and stopping construction at a memory threshold, it minimizes memory indirections and overhead compared to pointer-based trees [S1, unofficial].
*   **Performance:** The optimized ray marching significantly increases frame rates by reducing global memory accesses [S1, unofficial]. Caching leaf VCPs in local memory is crucial when step sizes are very small [S1, unofficial].
*   **Limitations:** The planar surface assumption for step size calculation can cause artifacts if not properly clamped by the $2\epsilon$ threshold [S1, unofficial].

## Background
This encoding method was introduced in the context of Vector-to-Closest-Point (VCP) octrees for surface ray-casting [S1, unofficial]. It addresses the specific needs of GPU rendering where memory bandwidth and indirection costs are critical bottlenecks [S1, unofficial]. The approach builds on the VCP grid construction and adapts the octree storage for efficient parallel traversal [S1, unofficial].

## Sources
[S1] Vector-to-Closest-Point Octree for Surface Ray-Casting, https://doi.org/10.2312/vmv.20151259, fetched 2026-10-26 (unofficial)
