# Two-Pass Hierarchy Traversal

Also called: Two-Step Hierarchy Traversal, Two-pass traversal

## Overview
Two-Pass Hierarchy Traversal reduces computational cost by splitting spatial hierarchy traversal into a coarse subtree extraction followed by a detailed traversal, solving redundant hierarchy checks in participating media rendering [S1]. It differs from [Iterative Up-Down Tree Traversal](21243-iterative-up-down-tree-traversal.md) by explicitly decoupling the coarse and fine stages into separate execution steps rather than interleaving them in a single iterative loop [S1].

## How it works
**Inputs and Outputs:**
- Input: A spatial hierarchy (e.g., octree) representing the participating medium, a ray, and a stopping depth parameter $d_{\text{stop}}$ [S1].
- Output: A set of leaf nodes or intersection points within the hierarchy for the ray [S1].

**Data Structures:**
- **Hierarchy:** A tree structure where nodes represent spatial volumes [S1].
- **Cut Buffer:** A temporary storage structure holding the nodes identified at the stopping depth in the first pass [S1]. The layout is a list of pointers or indices to nodes at depth $d_{\text{stop}}$ relative to the leaves [S1].

**Parameters:**
- **Stopping Depth ($d_{\text{stop}}$):** The depth relative to the leaves where the first traversal stops [S1]. A value of $d_{\text{stop}}=3$ means the first pass stops 3 levels above the leaves, producing a set of subtrees of depth 3 [S1]. Typical optimal value is 3 [S1].

**Steps:**
1. **First Pass (Coarse Extraction):** Start traversal from the tree root [S1]. Traverse down the hierarchy [S1]. Stop traversal when the current node's depth relative to the leaves equals $d_{\text{stop}}$ [S1]. Collect all such nodes into the Cut Buffer [S1]. These nodes form the roots of the coarse subtrees [S1]. If $d_{\text{stop}}=0$, the first pass descends through the entire hierarchy, and the second pass is skipped [S1].
2. **Second Pass (Detailed Traversal):** For each node in the Cut Buffer, restart traversal from that node [S1]. Traverse down to the leaves (or until the ray exits the medium) [S1]. Perform the actual scattering/intersection calculations at the leaf level [S1].

**Edge Cases and Pitfalls:**
- **Stopping Depth 0:** If $d_{\text{stop}}=0$, the second step cost is null, and performance equals the direct implementation [S1].
- **Secondary Rays:** Do not apply the savings of sharing the first pass to secondary rays (rays that have bounced at least once) [S1].
- **Material Edges:** Do not apply the savings when a 2x2 pixel block covers an edge of the material [S1].
- **Precision:** Ensure that the depth calculation relative to leaves is consistent between passes to avoid missing nodes or double-counting [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_pass_hierarchy_traversal(ray, hierarchy_root, stopping_depth):
    # Step 1: Extract coarse subtree down to stopping_depth relative to leaves
    cut_buffer = []
    traverse_down(ray, hierarchy_root, stopping_depth, cut_buffer)
    
    # Step 2: Traverse from the cut buffer nodes down to leaves
    results = []
    for node in cut_buffer:
        results.extend(traverse_down_to_leaves(ray, node))
    return results

def traverse_down(ray, current_node, remaining_depth, cut_buffer):
    # Skip nodes outside the ray's path [G]
    if current_node is None or not ray_intersects_bounding_box(ray, current_node.bbox):
        return []
    
    # If remaining_depth reaches 0, we are at the stopping level relative to leaves
    if remaining_depth == 0:
        if cut_buffer is not None:
            # First pass: collect nodes for the cut buffer
            cut_buffer.append(current_node)
            return []
        else:
            # Second pass: process the node (leaf or exit condition)
            return compute_scattering_contribution(ray, current_node)
    
    # Recurse to children, decrementing remaining depth
    results = []
    for child in current_node.children:
        results.extend(traverse_down(ray, child, remaining_depth - 1, cut_buffer))
    return results

def traverse_down_to_leaves(ray, current_node):
    # Skip nodes outside the ray's path [G]
    if current_node is None or not ray_intersects_bounding_box(ray, current_node.bbox):
        return []
    # Base case: leaf node or exit condition
    if current_node.is_leaf:
        return compute_scattering_contribution(ray, current_node)
    # Recurse down to leaves
    results = []
    for child in current_node.children:
        results.extend(traverse_down_to_leaves(ray, child))
    return results

def ray_intersects_bounding_box(ray, bbox):
    # Standard ray-AABB intersection test [G]
    t_min, t_max = ray.intersect_aabb(bbox)
    return t_min <= t_max and t_max >= 0

def compute_scattering_contribution(ray, node):
    # Compute scattering/intersection for a leaf node [G]
    return [ray.origin + ray.direction * node.distance]
```

## Subtopics

### Rendering Pipeline
In the context of the point-based rendering algorithm for participating media, the two-pass concept is extended to the rendering pipeline itself [S1]. In the first step, rays are traced from the camera, and any ray encountering translucent material is stored in an auxiliary buffer with its start and end points [S1]. In the second step, all rays from this buffer are treated to compute single, double, and multiple scattering contributions, which are then added to the corresponding pixel values [S1]. This buffer contains both primary and secondary rays [S1]. For each ray from the camera, after each bounce, attenuation caused by material absorption and BRDF reflectance is computed, and tracing stops when attenuation exceeds a threshold [S1]. For single scattering, contributions are gathered only over a material layer of thickness $\ell$ (one mean-free-path), as it becomes negligible compared to multiple scattering after roughly one mean-free-path [S1]. For multiple scattering, effects are mostly low frequency, so neighbouring rays are grouped using 4 × 4 downsampling and interpolation [S1].

## Operating characteristics
- **Time Complexity:** The method reduces traversal time by up to 30% compared to naive direct implementation when combined with tile sharing [S1]. The optimal stopping depth is 3, which reduces time by 15% for the two-pass method alone [S1].
- **Memory Complexity:** Requires additional memory for the Cut Buffer to store nodes at the stopping depth [S1].
- **Measured Performance:** Provides a 20% performance improvement over naive hierarchy traversal without tile sharing [S1]. With tile sharing (sharing the first pass result over 2x2 tiles of neighboring pixels for single scattering), the reduction is up to 30% [S1]. Hardware, resolution, and scene specifics for these measurements are Not given in the sources [S1].
- **Scaling:** Performance gain depends on the stopping depth; $d_{\text{stop}}=0$ yields no benefit [S1].
- **Strengths:** Significant speedup for single and multiple scattering computations by discarding large subsets of the hierarchy [S1].
- **Limitations:** Not applicable to secondary rays or material edges where 2x2 pixel blocks are inconsistent [S1].
- **When to use/not use:** Use for primary rays in single scattering computations on homogeneous participating media where tile sharing is viable [S1]. Do not use for secondary rays or when 2x2 pixel blocks cover material edges [S1].

## Background
The method was introduced in the GPU implementation of the point-based rendering algorithm for participating media [S1]. It was designed to address the main computational cost of traversing the spatial hierarchy for both single and multiple scattering computations [S1]. The technique was further improved by reusing the results of the first pass between neighboring pixels for single scattering [S1].

## Sources
[S1] Point-Based Rendering for Homogeneous Participating Media with Refractive Boundaries, https://doi.org/10.1109/TVCG.2017.2768525, fetched 2026-10-26
