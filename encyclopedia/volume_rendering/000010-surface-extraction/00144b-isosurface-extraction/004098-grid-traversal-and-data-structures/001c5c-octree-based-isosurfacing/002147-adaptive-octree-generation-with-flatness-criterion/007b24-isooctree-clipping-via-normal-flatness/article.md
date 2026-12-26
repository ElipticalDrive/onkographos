# IsoOctree Clipping via Normal Flatness

Also called: IsoOctree Clipping, Normal Flatness Pruning

## Overview
IsoOctree Clipping via Normal Flatness is a pruning technique used during the adaptive octree generation for isosurface extraction. It evaluates the geometric flatness of surface regions within octree nodes to determine whether a node can be safely removed (clipped) from the final mesh or if it requires further refinement. By calculating the ratio of the normal vector magnitude to the surface area, the method identifies high-curvature regions that must be preserved while culling flat, low-detail areas. This approach complements the parent method, [Adaptive Octree Generation with Flatness Criterion](2482-adaptive-octree-generation-with-flatness-criterion.md), by providing a specific metric for node validity based on pre-computed surface normals.

## How it works
The method determines the "clippability" of an octree node by comparing a computed flatness ratio against a threshold. It relies on a pre-computed hash map of flatness data associated with node centers.

**Inputs and Outputs:**
*   **Input:** An octree node, a hash map `flatness` mapping node keys to `{normal, area}` pairs, a boolean `forceConforming`, and a scalar `clipValue`.
*   **Output:** An integer `1` if the node is clippable (can be removed/pruned), `0` if it must be kept (refined or retained).

**Data Structures:**
*   `flatness`: A hash map (`stdext::hash_map` or equivalent) where keys are unique node identifiers and values are structures containing:
    *   `normal`: A 3D vector representing the surface normal at the node's center.
    *   `area`: A scalar representing the surface area associated with the node.
*   `OctNode::CenterIndex(nIndex, maxDepth)`: A function that generates a unique integer key for a node based on its index and the maximum tree depth.

**Parameters:**
*   `clipValue`: The threshold for the flatness ratio. If the ratio exceeds this value, the node is considered too curved to be clipped. Typical value: `0.99` [S1, unofficial].

**Algorithm Steps:**
1.  **Conforming Check:** If `forceConforming` is true, verify mesh conformity constraints.
    *   Check if any face or edge neighbor of the current node has grand-children (i.e., children that have been subdivided).
    *   If such neighbors exist, the node cannot be clipped to maintain a conforming mesh. Return `0`.
    *   [G] This check ensures that adjacent nodes do not have mismatched levels of detail, which would create holes or non-manifold edges.
2.  **Key Generation:** Compute a unique key for the current node using `OctNode::CenterIndex(nIndex, isoTree.maxDepth)`.
3.  **Lookup:** Look up the key in the `flatness` hash map.
4.  **Default Case:** If the key is not found in the hash map, the node is assumed to be clippable. Return `1`.
5.  **Retrieve Data:** Get the `normal` vector and `area` scalar from the hash map entry.
6.  **Compute Metrics:**
    *   Calculate `normalSize` as the Euclidean length (magnitude) of the `normal` vector: $\| \mathbf{n} \|$.
    *   Calculate `areaSize` as the `area` scalar.
7.  **Flatness Ratio:** Compute the ratio $R = \frac{\| \mathbf{n} \|}{\text{area}}$.
8.  **Decision:**
    *   If $R > \text{clipValue}$, the node has high curvature/flatness and is **not** clippable. Return `0`.
    *   Otherwise, the node is flat enough to be clipped. Return `1`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_clippable(node, force_conforming, flatness_map, clip_value, max_depth):
    """
    Determines if an octree node can be clipped based on normal flatness.
    
    Args:
        node: The octree node to evaluate.
        force_conforming: Boolean, if true, checks neighbor conformity.
        flatness_map: Hash map mapping node keys to {normal, area}.
        clip_value: Threshold for the flatness ratio (default ~0.99).
        max_depth: Maximum depth of the octree.
        
    Returns:
        int: 1 if clippable, 0 if not.
    """
    # Step 1: Conforming Check
    if force_conforming:
        # Check face and edge neighbors for grand-children
        neighbors = get_face_and_edge_neighbors(node)
        for neighbor in neighbors:
            if neighbor.has_grandchildren():
                return 0  # Not clippable to maintain conformity
    
    # Step 2: Key Generation
    # nIndex is the unique index of the node in the tree
    key = oct_node_center_index(node.nIndex, max_depth)
    
    # Step 3: Lookup
    if key not in flatness_map:
        return 1  # Default to clippable if no data
    
    # Step 4: Retrieve Data
    entry = flatness_map[key]
    normal = entry.normal
    area = entry.area
    
    # Step 5: Compute Metrics
    normal_size = vector_length(normal)
    area_size = area
    
    # Step 6: Flatness Ratio
    # Avoid division by zero if area is zero
    if area_size == 0:
        return 0  # Assume not clippable if area is zero
        
    ratio = normal_size / area_size
    
    # Step 7: Decision
    if ratio > clip_value:
        return 0  # Not clippable (high curvature)
    else:
        return 1  # Clippable (flat)
```

**Edge Cases and Pitfalls:**
*   **Zero Area:** If `area` is zero, the ratio is undefined. The implementation should handle this, typically by returning `0` (not clippable) to avoid aggressive pruning of degenerate nodes [G].
*   **Missing Data:** Nodes not present in the `flatness` map are treated as clippable by default. This assumes that all relevant surface nodes have been pre-processed into the map.
*   **Conforming Constraints:** The `forceConforming` check is critical for generating watertight meshes. Ignoring it may result in non-manifold geometry.

## Subtopics

### Curvature-guided Adaptive Subdivision
An alternative adaptive octree expansion strategy used in IsoOctree implementations. Instead of clipping based on pre-computed normal/area ratios, it uses gradient sampling at node corners to estimate surface curvature. It culls nodes far from the iso-surface based on scalar value sign changes and gradient alignment. Key steps include: always expanding nodes with depth < 3 or < 5 (depending on the specific check); culling nodes if corner scalar values do not change sign and are sufficiently large; and using a `getMinDot` function to compare corner gradients against a mean normal. Expansion occurs if the maximum dot product between corner normals and the mean normal is below `MIN_DOT_THR` (cos(3°) ≈ 0.9986) [S2, unofficial]. This method is chosen when gradient-based curvature estimation is preferred over pre-computed flatness maps.

## Operating characteristics
*   **Time Complexity:** The clipping check is $O(1)$ per node, assuming hash map lookup is $O(1)$. The conforming check requires iterating over neighbors, which is a small constant factor.
*   **Memory Complexity:** Requires storing the `flatness` hash map, which scales with the number of nodes in the octree. Each entry stores a 3D vector and a scalar.
*   **Performance:** The method is efficient for pruning large flat regions, reducing the final mesh complexity. However, it depends on the accuracy of the pre-computed normals and areas.
*   **Strengths:** Simple to implement; effective at reducing mesh size for smooth surfaces; integrates well with conforming mesh constraints.
*   **Limitations:** Requires pre-computation of normals and areas; may over-prune if `clipValue` is set too high; sensitive to the quality of the input mesh normals.
*   **When to Use:** Suitable for isosurface extraction from polygon meshes where flatness is a good indicator of surface detail. Best used when a conforming mesh is required.
*   **When Not to Use:** Not suitable for volumetric data where normals are not directly available without additional computation; may fail on highly noisy surfaces where flatness is not a reliable indicator.

## Background
The IsoOctree Clipping via Normal Flatness method originates from the IsoOctree library developed by Misha Kazhdan and later ported/unofficially maintained by others [S1, S2, unofficial]. It is part of a broader family of adaptive octree-based isosurface extraction techniques that aim to balance mesh quality and computational efficiency. The method leverages the geometric properties of the input mesh (normals and areas) to guide the adaptive refinement process, ensuring that high-curvature regions are preserved while flat regions are simplified.

## Sources
[S1] GitHub - maxjiang93/IsoOctree: IsoOctree (Unix Port for Misha Kazhdan's ..., https://github.com/maxjiang93/IsoOctree, fetched 2026-11-16 (unofficial)
[S2] IsoOctree, https://github.com/SpectacularAI/IsoOctree, fetched 2026-11-06 (unofficial)
