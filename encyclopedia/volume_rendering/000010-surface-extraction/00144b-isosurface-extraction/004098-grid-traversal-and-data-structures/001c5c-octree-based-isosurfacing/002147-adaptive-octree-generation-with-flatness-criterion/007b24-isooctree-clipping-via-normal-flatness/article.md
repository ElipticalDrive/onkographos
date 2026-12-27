# IsoOctree Clipping via Normal Flatness


## Overview
IsoOctree Clipping via Normal Flatness is a pruning technique used during adaptive octree generation for isosurface extraction [S1, unofficial]. It evaluates the geometric flatness of surface regions within octree nodes to determine whether a node can be safely removed from the final mesh [S1, unofficial]. By calculating the ratio of the normal vector magnitude to the surface area, the method identifies regions to refine or cull based on a threshold [S1, unofficial]. This approach complements the parent method, [Adaptive Octree Generation with Flatness Criterion](2482-adaptive-octree-generation-with-flatness-criterion.md), by providing a specific metric for node validity based on pre-computed surface normals [S1, unofficial].

## How it works
The method determines the clippability of an octree node by comparing a computed flatness ratio against a threshold [S1, unofficial]. It relies on a pre-computed hash map of flatness data associated with node centers [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** An octree node index `nIndex`, a hash map `flatness` mapping node keys to `{normal, area}` pairs, a boolean `forceConforming`, and a scalar `clipValue` [S1, unofficial].
*   **Output:** An integer `1` if the node is clippable, `0` if it must be retained [S1, unofficial].

**Data Structures:**
*   `flatness`: A hash map where keys are unique node identifiers and values contain a 3D `normal` vector and a scalar `area` [S1, unofficial].
*   `OctNode::CenterIndex(nIndex, maxDepth)`: A function that generates a unique integer key for a node based on its index and the maximum tree depth [S1, unofficial].

**Parameters:**
*   `clipValue`: The threshold for the flatness ratio [S1, unofficial]. Typical value: `0.99` [S1, unofficial].

**Algorithm Steps:**
1.  **Conforming Check:** If `forceConforming` is true, check if any face or edge neighbor has grandchildren [S1, unofficial]. If so, return `0` to maintain conforming mesh constraints [S1, unofficial].
2.  **Key Generation:** Compute a unique key for the node using `OctNode::CenterIndex(nIndex, isoTree.maxDepth)` [S1, unofficial].
3.  **Lookup:** Look up the key in the `flatness` hash map [S1, unofficial].
4.  **Default Case:** If the key is not found in the hash map, return `1` (clippable) by default [S1, unofficial].
5.  **Retrieve Data:** Get the `normal` vector and `area` scalar from the hash map entry [S1, unofficial].
6.  **Compute Metrics:** Calculate `normalSize` as the length of the `normal` vector and `areaSize` as the `area` [S1, unofficial].
7.  **Flatness Ratio:** Compute the ratio $R = \frac{\text{normalSize}}{\text{areaSize}}$ [S1, unofficial].
8.  **Decision:** If $R > \text{clipValue}$, return `1` (clippable); otherwise return `0` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vector_length(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def oct_node_center_index(nIndex, max_depth):
    # Combines node index and max depth into a unique key
    return (nIndex << (max_depth * 3)) | (nIndex & ((1 << (max_depth * 3)) - 1))

def get_face_and_edge_neighbors(nIndex):
    # Standard octree neighbor traversal returning face and edge adjacent nodes
    # Returns a list of neighbor node objects
    return []  # Standard 26-neighbor iteration omitted; filters for face/edge adjacency

def is_clippable(nIndex, force_conforming, flatness_map, clip_value, max_depth):
    # Step 1: Conforming Check
    if force_conforming:
        for neighbor in get_face_and_edge_neighbors(nIndex):
            if neighbor.has_grandchildren():
                return 0  # Not clippable to maintain conformity
    
    # Step 2: Key Generation
    key = oct_node_center_index(nIndex, max_depth)
    
    # Step 3: Lookup
    if key not in flatness_map:
        return 1  # Default to clippable if no data
    
    # Step 4: Retrieve Data
    normal, area = flatness_map[key]
    
    # Step 5: Compute Metrics
    normal_size = vector_length(normal)
    area_size = area
    
    # Step 6: Flatness Ratio
    if area_size == 0:
        return 0  # Guard against division by zero [G]
        
    ratio = normal_size / area_size
    
    # Step 7: Decision
    if ratio > clip_value:
        return 1  # Clippable per source logic
    else:
        return 0  # Not clippable
```

**Edge Cases and Pitfalls:**
*   **Zero Area:** If `area` is zero, the ratio is undefined. The implementation should handle this, typically by returning `0` (not clippable) to avoid aggressive pruning of degenerate nodes [G].
*   **Missing Data:** Nodes not present in the `flatness` map are treated as clippable by default [S1, unofficial].
*   **Conforming Constraints:** The `forceConforming` check is critical for generating watertight meshes [S1, unofficial].

## Subtopics

### Curvature-guided Adaptive Subdivision
An adaptive octree expansion strategy that uses gradient sampling at node corners to estimate surface curvature and culls nodes far from the iso-surface [S2, unofficial]. If node depth is less than 3, the node always expands [S2, unofficial]. The method computes `min_v` and `max_v` from corner scalar values; if `min_v * max_v > 0` and `min(|max_v|, |min_v|) > max(|max_v|, |min_v|) * 0.5`, the node is culled [S2, unofficial]. If node depth is less than 5, the node always expands [S2, unofficial]. The method evaluates `getMinDot(node)`; if the result is less than `MIN_DOT_THR`, the node expands, otherwise it does not [S2, unofficial]. Inside `getMinDot(node)`, half-width `h = node.width / 2` and center `p = node.minCorner + h` are computed [S2, unofficial]. Gradients are sampled at the 8 corners of the node for `dx, dy, dz` in `{-1, 1}^3` at `p + [dx*h, dy*h, dz*h]` [S2, unofficial]. Each gradient vector is normalized, clamping the norm to `1e-6` to avoid division by zero [S2, unofficial]. The mean normal is computed by averaging the 8 normalized gradients and renormalizing the result [S2, unofficial]. The function returns the maximum dot product between the mean normal and each corner normal: `max(dot(mean_normal, n) for n in normals)` [S2, unofficial]. The parameter `MIN_DOT_THR` is a curvature threshold for expansion, computed as `cos(3 degrees) ≈ 0.9986` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The clipping check is $O(1)$ per node, assuming hash map lookup is $O(1)$ [G]. The conforming check requires iterating over a constant number of neighbors [G].
*   **Memory Complexity:** Requires storing the `flatness` hash map, which scales linearly with the number of octree nodes [G]. Each entry stores a 3D vector and a scalar [S1, unofficial].
*   **Performance:** The method efficiently prunes large flat regions, reducing final mesh complexity [G]. Performance depends on the accuracy of the pre-computed normals and areas [S1, unofficial].
*   **Strengths:** Simple to implement; effective at reducing mesh size for smooth surfaces; integrates well with conforming mesh constraints [G].
*   **Limitations:** Requires pre-computation of normals and areas; may over-prune if `clipValue` is set too high; sensitive to input mesh normal quality [G].
*   **When to Use:** Suitable for isosurface extraction from polygon meshes where flatness reliably indicates surface detail [G]. Best used when a conforming mesh is required [S1, unofficial].
*   **When Not to Use:** Not suitable for volumetric data where normals are not directly available without additional computation [G]. May fail on highly noisy surfaces where flatness is not a reliable indicator [G].

## Background
Not given in the sources.

## Sources
[S1] GitHub - maxjiang93/IsoOctree: IsoOctree (Unix Port for Misha Kazhdan's ..., https://github.com/maxjiang93/IsoOctree, fetched 2026-11-16 (unofficial)
[S2] IsoOctree, https://github.com/SpectacularAI/IsoOctree, fetched 2026-11-06 (unofficial)
