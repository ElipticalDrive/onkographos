# Sparse Voxel DAG Ray Traversal

Also called: Ray tracing a sparse voxel DAG, SVO DAG Ray Tracer

## Overview
Sparse Voxel DAG Ray Traversal is a GPU-based method for efficiently traversing a Sparse Voxel Directed Acyclic Graph (SVDAG) to perform visibility queries, including primary ray intersection, hard shadows, soft shadows, and ambient occlusion [S1]. It differs from standard Sparse Voxel Octree (SVO) traversal by leveraging shared nodes to reduce memory footprint while maintaining comparable traversal speed, as the traversal loop requires only minor modifications to handle the graph structure [S1]. It builds on [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by combining lossless compression with efficient ray casting [S1].

## How it works
The method implements a CUDA-based ray tracer that traverses the SVDAG to find intersections or occlusions [S1].

**Inputs and Outputs:**
*   **Input:** A Sparse Voxel DAG representing scene geometry.
*   **Output:** Hit points for primary rays, or occlusion/shadow status for visibility queries [S1].

**Data Structures:**
*   **Node Layout:** Nodes contain a 4-byte child mask and 4-byte pointers to non-empty children, stored consecutively after the mask [S1]. Node size scales with the number of children [S1].
*   **Traversal State:** Maintains the current node pointer and ray direction parameters [G]. Unlike standard SVO traversal, explicit distance tracking along the ray is omitted because voxels are traversed strictly in ray order and contour intersection tests are unnecessary [S1].
*   **Shared Nodes:** The DAG structure allows node sharing [G]. Traversal follows pointers to children, including shared DAG nodes, without requiring explicit cycle detection due to the hierarchical depth and DAG property [G].
*   **Material Information:** The SVDAG typically stores geometry only [S1]. Material information must be queried from a separate traditional SVO structure using hit points [S1].
*   **Memory Efficiency:** SVDAGs provide significant compression over SVOs [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Start traversal from the root node for each ray or beam [S1].
2.  **Traversal Loop:** Step to the next voxel along the ray in ray order [G]. Compute the child index from the ray direction signs. Check the child mask to identify active children [S1]. Follow the pointer to the next active child, including shared DAG nodes [G]. Continue until a leaf node is reached or the ray exits the bounding volume [G]. Record the hit point or occlusion status [S1].
3.  **Primary Ray Intersection:** Use beam optimization with a beam size of $8 \times 8$ pixels to improve performance [S1]. Trace the beam to find the closest intersection [S1]. Query a traditional SVO structure containing material information using the hit points obtained from the DAG traversal to retrieve shading attributes [S1].
4.  **Soft Shadow Tracing:** For each pixel, shoot a beam of four rays from the view-sample position to the area light [S1]. Find the conservative furthest distance along these rays where no geometry is intersected [S1]. Shorten all shadow rays for that pixel accordingly [S1]. Trace the same beam rays in reverse (from the light source) to find a conservative interval where geometry may be intersected, further improving traversal speed [S1]. If the entire beam has no intersection, no additional shadow rays are required for that pixel [S1].
5.  **Ambient Occlusion:** Approximate occlusion by casting rays over the hemisphere and mapping the first-hit distance to a falloff function [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_svdag_ray(ray_direction, root_node, max_depth=30):
    """
    Traces a single ray against a Sparse Voxel DAG.
    Assumes nodes are accessed via a global pointer table.
    Returns the first occupied leaf node pointer or None.
    """
    node = root_node
    for depth in range(max_depth):
        if node is None or node.is_leaf:
            return node

        # Determine child index from ray direction signs
        # Standard SVO ordering: 0=000, 1=100, 2=010, 3=110, 4=001, 5=101, 6=011, 7=111
        child_idx = 0
        if ray_direction.x > 0: child_idx |= 1
        if ray_direction.y > 0: child_idx |= 2
        if ray_direction.z > 0: child_idx |= 4

        # Handle zero direction components by defaulting to positive [G]
        if ray_direction.x == 0: child_idx |= 1
        if ray_direction.y == 0: child_idx |= 2
        if ray_direction.z == 0: child_idx |= 4

        # Check if child exists in node mask
        if (node.child_mask >> child_idx) & 1:
            # Follow pointer to the next node (shared or unique)
            node = node.pointers[child_idx]
        else:
            # Ray passes through empty space in this branch
            return None
    return None
```

**Parameters:**
*   **Beam Size:** $8 \times 8$ pixels for primary rays [S1].
*   **Shadow Beam Rays:** 4 rays per pixel for soft shadows [S1].

**Edge Cases and Pitfalls:**
*   **Zero Direction Components:** Rays aligned with axes lack a sign; the traversal defaults to the positive child index to maintain deterministic ray order [G].
*   **Shared Nodes:** The DAG structure allows node sharing [G]. Traversal follows pointers to children, including shared DAG nodes, without requiring explicit cycle detection due to the hierarchical depth and DAG property [G].
*   **Material Information:** The SVDAG typically stores geometry only [S1]. Material information must be queried from a separate traditional SVO structure using hit points [S1].
*   **Precision:** Standard floating-point ray direction comparisons apply; degenerate rays (zero direction components) are handled by skipping axis steps and using infinity for `t_max`/`t_delta` in auxiliary DDA calculations [G].

## Subtopics

### [GPU Ray-tracing of SSVDAG](1361-gpu-ray-tracing-of-ssvdag.md)
A GPU-based ray traversal method for Sparse Voxel Symmetry-aware Voxel DAGs (SSVDAG) that adapts standard octree traversal to handle variable-rate encoded child pointers and apply symmetry transformations upon entering subtrees. It differs from standard SVDAG traversal by explicitly managing the coordinate system transformations associated with symmetry nodes, enabling efficient visibility queries and primary ray intersection on compressed data. The tracing overhead for SSVDAG compared to standard SVO/SVDAG tracing is less than 15%. The tracing routine is essentially unchanged from SVO/SVDAG tracing, with small overhead to handle reflective transformations encoded in tagged pointers. It is used for primary ray tracing and hard shadow ray tracing directly in the SSVDAG structure.

## Operating characteristics
*   **Performance:** The tracing overhead for SSVDAG compared to standard SVO/SVDAG is less than 15% [S2, unofficial].
*   **Memory Efficiency:** SVDAGs provide significant compression over SVOs [S2, unofficial]. For example, a scene with nearly 100 billion voxels can be stored in 1.0 GB as an SVDAG, compared to 31.1 GB for an SVO (without pointers) [S2, unofficial].
*   **Hardware:** Implemented on GPU using CUDA [S1].
*   **Strengths:** High compression ratio, efficient visibility queries, suitable for large scenes with repetitive geometry or symmetry [S1][S2, unofficial].
*   **Limitations:** Requires additional memory for material information if not integrated into the DAG [S1]. Construction uses a bottom-up external-memory algorithm with optional simpler variants [S2, unofficial].

## Background
The method was introduced in the context of high-resolution sparse voxel DAGs for GPU rendering [S1]. It builds on the work of Laine and Karras [2010a] for SVO traversal [S1]. The SSVDAG variant was introduced by Jaspe Villanueva et al. [S2, unofficial] to further compress geometry by merging subtrees identical up to a similarity transform.

## Sources
[S1] High resolution sparse voxel DAGs, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S2] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
