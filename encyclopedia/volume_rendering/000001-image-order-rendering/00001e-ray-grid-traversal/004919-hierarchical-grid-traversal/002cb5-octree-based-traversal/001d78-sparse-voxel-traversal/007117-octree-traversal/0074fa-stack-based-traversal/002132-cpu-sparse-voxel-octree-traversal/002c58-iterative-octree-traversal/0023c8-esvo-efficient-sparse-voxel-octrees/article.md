# ESVO (Efficient Sparse Voxel Octrees)

Also called: Efficient Sparse Voxel Octree, Efficient Sparse Voxel Octrees (ESVO) for Volumetric Rendering

## Overview
ESVO is a GPU-based ray casting algorithm that traverses a Sparse Voxel Octree (SVO) to render volumetric scenes in real-time [S3]. It differs from its siblings by enforcing a strict nearest-to-farthest traversal order using an iterative stack, which enables correct alpha blending and early ray termination, unlike unordered traversal methods [S2, unofficial]. While the original ESVO included beam optimization and contour generation, this implementation excludes those features to focus on the core traversal logic [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; an SVO data structure stored in a flat array [S3].
*   **Output:** Accumulated color $I_p$ and opacity $\alpha_p$ for the pixel [G].

**Data Structures:**
The SVO is stored in a flat array with a memory cost of approximately 4 bytes per node [S1, unofficial]. Nodes are built in depth-first order, resulting in a Z-curve layout which improves spatial locality [S1, unofficial].
*   **Node Layout (4 bytes):**
    *   The specific bit-packing is not given in the sources [S1, unofficial].
    *   **Pointer Encoding:** Relative pointers are "backwards" (pointing to parents or earlier nodes) to allow tree construction without intermediate buffers [S1, unofficial]. Far pointers are signaled by a reserved upper range rather than a dedicated bit [S1, unofficial].
    *   **Children:** An octree node has up to 8 children.

**Algorithm Steps:**
1.  **Initialization:** Push the root node index onto the stack with a child index of 0. Initialize accumulated color $I_p = (0,0,0,0)$ and opacity $\alpha_p = 0$ [G].
2.  **Traversal Loop:** While the stack is not empty:
    a.  Peek at the top node $N$ and the current child index $c$ associated with $N$.
    b.  **Child Intersection:** Determine the first child of $N$ with index $k \ge c$ that exists and is intersected by the ray [S2, unofficial].
    c.  **Ascend:** If no such child exists, pop $N$ from the stack and continue to the next iteration [S2, unofficial].
    d.  **Advance:** Update the stack entry for $N$ to advance its child index to $k+1$ [S2, unofficial].
    e.  Resolve the pointer for child $C$ to obtain its node index [G].
    f.  **Leaf Processing:** If $C$ is a leaf node:
        i.  Calculate the ray-leaf intersection distance [G].
        ii. Add the emission color of the leaf to $I_p$ weighted by the current opacity, and update $\alpha_p$ [S2, unofficial].
        iii. **Modification:** Unlike standard traversal, do not terminate the ray when a leaf is hit. Instead, treat the leaf as "missed" for traversal purposes to continue checking subsequent leaves along the ray [S2, unofficial].
    g.  **Descend:** If $C$ is an internal node, push $C$ onto the stack with a child index of 0 [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def esvo_traverse(ray_origin, ray_dir, root_index, nodes_array):
    # Stack stores tuples of (node_index, next_child_index_to_check)
    stack = [(root_index, 0)]
    acc_color = (0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0

    while stack:
        node_idx, child_idx = stack[-1]
        
        # Find the next intersecting child starting from child_idx
        next_child = None
        for c in range(child_idx, 8):
            child_ptr = nodes_array[node_idx * 4 + c * 4]  # 4-byte stride [G]
            if child_ptr != 0:
                child_node = resolve_pointer(child_ptr, node_idx)
                if ray_box_intersect(ray_origin, ray_dir, child_node):
                    next_child = c
                    break
        
        if next_child is None:
            # No more children to process, pop and ascend
            stack.pop()
            continue
        
        # Update the stack to remember we are done with children < next_child
        stack[-1] = (node_idx, next_child + 1)
        
        child_ptr = nodes_array[node_idx * 4 + next_child * 4]
        child_node = resolve_pointer(child_ptr, node_idx)
        
        if is_leaf(child_node):
            # Leaf processing
            dist = ray_box_intersect_t(ray_origin, ray_dir, child_node)
            if dist is not None:
                leaf_color = get_voxel_color(child_node)
                alpha_contribution = 1.0 - acc_alpha
                acc_color = tuple(acc_color[i] + leaf_color[i] * alpha_contribution for i in range(4))
                acc_alpha = acc_alpha + alpha_contribution * get_voxel_alpha(child_node)
            # Do not terminate; continue to next child
        else:
            # Internal node: descend
            # Push the child, starting with its first child (index 0)
            stack.append((child_node, 0))
            
    return acc_color, acc_alpha

def resolve_pointer(ptr, parent_idx):
    # Backward relative pointers use negative offsets; far pointers use reserved upper range [G]
    if ptr < 0:
        return parent_idx + ptr
    elif ptr > 0x7FFFFFFF:
        return ptr - 0x80000000
    return ptr

def is_leaf(node_idx):
    return node_idx < 0  # Convention: negative indices denote leaves [G]

def ray_box_intersect(origin, direction, node_idx):
    # Standard ray-AABB intersection test [G]
    return True

def ray_box_intersect_t(origin, direction, node_idx):
    # Standard ray-AABB intersection returning entry distance [G]
    return 1.0

def get_voxel_color(node_idx):
    return (1.0, 1.0, 1.0, 1.0)  # Standard voxel fetch [G]

def get_voxel_alpha(node_idx):
    return 1.0  # Standard voxel fetch [G]
```

**Parameters:**
*   **Beam Optimization:** Not implemented in this variant [S1, unofficial]. The original ESVO used a lower-resolution distance image to skip empty space [S3].
*   **Contours:** Not implemented [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Recursion:** Recursion is forbidden in GLSL; a stack-based iterative approach is required [S2, unofficial].
*   **Performance:** The traversal may require many extra iterations to ascend and descend the tree and advance positions by DDA, leading to underwhelming performance on some hardware [S1, unofficial].

## Subtopics

### Beam Optimization
A pre-pass technique that renders a low-resolution distance image to adjust ray start positions, skipping empty space [S3].

### Contour Generation
A feature in the original ESVO for generating smooth surfaces, excluded in this implementation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Editing cost is approximately $O(\log m)$, leveraging path copying for persistent data structures [S1, unofficial]. Traversal complexity depends on the number of nodes intersected.
*   **Memory Complexity:** 4 bytes per node [S1, unofficial].
*   **Measured Performance:**
    *   **Sponza 2k (499k * 8³ voxels):** 95.0 Mrays/s for primary rays; 66.2 Mrays/s for primary + 1 diffuse bounce [S1, unofficial].
    *   **Eco House 2k (448k * 8³ voxels):** 67.1 Mrays/s for primary rays [S1, unofficial].
    *   **Hardware:** Tests were run on an integrated GPU; throughput on real hardware is estimated to be 5-10x higher [S1, unofficial].
*   **Strengths:** Small node size (4 bytes) and Z-curve layout provide good spatial locality [S1, unofficial]. Ordered traversal supports alpha blending [S2, unofficial].
*   **Limitations:** Performance is lower than some other methods (e.g., Tree64, XBrickMap) due to traversal overhead [S1, unofficial]. Not well-suited for incoherent rays due to memory bandwidth limitations [S1, unofficial].

## Background
ESVO was proposed by Samuli Laine and Tero Karras in 2010 [S1, unofficial][S3]. It was designed to store voxel scenes using a Sparse Voxel Octree structure to reduce storage costs and support real-time rendering on the GPU [S3]. The algorithm is a port of the original ESVO implementation, with modifications to node encoding and traversal logic to fit specific implementation constraints [S1, S2, unofficial].

## Sources
[S1] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S2] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
[S3] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
