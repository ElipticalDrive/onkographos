# ROAM (Real Time Optimally Adapting Meshes)
Also called: Real Time Optimally Adapting Meshes, Serial Tessellation Algorithm

## Overview
ROAM is a view-dependent level-of-detail algorithm that dynamically generates an optimal triangulation for each frame by recursively splitting and merging triangles in a bintree structure [S2, unofficial]. It builds upon the Continuous Level of Detail (CLOD) algorithm by organizing terrain meshes into a triangle bintree structure for which view-independent error bounds are precalculated [S1, unofficial].

## How it works
**Inputs:** Height map data; camera position; adaptive tolerance parameter $t$ [S2, unofficial].
**Outputs:** A consistent triangle mesh for rendering [G].

**Data Structures:**
*   **Triangle Bintree Tree (BTT):** Each node represents a triangle or a diamond of two adjacent triangles. The terrain is subdivided into patches to keep the depth of the tree structures controlled [S2, unofficial].
*   **Triangle Node:** All triangles are linked together by pointers to their three neighbours [S2, unofficial].
*   **Vertex Pool:** A pool of available vertices. When a split occurs, a new vertex is allocated from this pool and removed from it. If the pool is empty, no further refinement is possible [S2, unofficial].

**Steps:**
1.  **Initialization:** Organize terrain meshes into a triangle bintree structure and precalculate view-independent error bounds for each triangle [S1, unofficial]. Initialize the landscape [S2, unofficial].
2.  **Frame Loop:**
    a.  **Tessellation:** Recursively traverse the BTT structures in each visible patch and refine the mesh until the desired level of detail is reached [S2, unofficial].
    b.  **Split Condition:** For each triangle $T$ in the BTT, compute the adaptive tolerance $t$ based on the distance of the triangle's position to the observer [S2, unofficial]. Calculate the distance $d$ between the middle point of the triangle's base and the corresponding point in the height map [S2, unofficial]. If $d > t$, the triangle must be split [S2, unofficial].
    c.  **LEPP Traversal:** If triangle $T$ needs to split but its base neighbor $T_b$ is at a coarser level, $T$ cannot split immediately to avoid cracks [S2, unofficial]. Instead, traverse the Longest Edge Propagation Path (LEPP) [S2, unofficial]. Recursively force $T_b$ (and any other required triangles along the path) to split until a terminal edge is found (a base edge for two adjacent triangles or a border edge of the mesh) [S2, unofficial].
    d.  **Split Operation:** Replace triangle $T$ with its children $T_0$ and $T_1$. Simultaneously, replace the adjacent triangle with its children. This introduces a new vertex at the center of the diamond formed by the two triangles, resulting in a continuous triangulation [S2, unofficial]. The new vertex is taken from the vertex pool [S2, unofficial].
    e.  **Merge Operation:** If a triangle's error is below the threshold and its neighbors allow, merge it with its sibling to reduce detail [S2, unofficial].
    f.  **Render:** Render the resulting frame [S2, unofficial].

**Formula:**
Split condition: $d = \text{distance}(\text{middle\_point}(\text{base}), \text{height\_map\_point})$. Split if $d > t$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_frame(camera_position, height_map, vertex_pool, patches):
    for patch in patches:
        traverse_and_refine(patch.root, camera_position, height_map, vertex_pool)
    render_mesh()

def compute_tolerance(point, camera_position):
    # t depends on the distance of the point to the observer [S2, unofficial]
    return max(0.0, distance(point, camera_position) * 0.1) # [G]

def render_mesh():
    # Final rendering step [G]
    pass

def traverse_and_refine(diamond, camera_position, height_map, vertex_pool):
    if diamond is None or diamond.is_leaf():
        return
    t = compute_tolerance(diamond.center, camera_position)
    base_mid = diamond.base_midpoint
    height_val = height_map.sample(base_mid)
    d = distance(base_mid, height_val)
    if d > t:
        base_neighbor = diamond.base_neighbor
        if base_neighbor is not None and base_neighbor.level < diamond.level:
            traverse_and_refine(base_neighbor, camera_position, height_map, vertex_pool)
        if not vertex_pool.empty():
            new_vertex = vertex_pool.allocate()
            split_diamond(diamond, new_vertex)
    for child in diamond.children:
        traverse_and_refine(child, camera_position, height_map, vertex_pool)

def split_diamond(diamond, new_vertex):
    # Replace the diamond with two new diamonds sharing the new vertex
    # Update neighbor pointers to maintain mesh connectivity [G]
    # The new vertex is removed from the pool and becomes part of the triangulation [S2, unofficial]
    pass
```

**Parameters:**
*   $t$: Adaptive tolerance parameter, dependent on the distance of the point to the observer [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Cracks:** Occur if a triangle $T$ is split while its base neighbor $T_b$ is of a coarser level. $T_b$ must be split first, potentially triggering a chain of splits via LEPP [S2, unofficial].
*   **Vertex Pool Exhaustion:** If the pool of allocatable vertices is empty, no further refinement is possible [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The tessellation process is described as by far the most CPU expensive part of the algorithm [S2, unofficial]. Traditional implementations run on a single processor, creating significant CPU overhead [S2, unofficial]. Parallel methods can reduce this time but introduce synchronization issues for vertex allocation [S2, unofficial].
*   **Memory Complexity:** Depends on the size of the vertex pool and the BTT structure [S2, unofficial]. The depth of the tree structures is controlled by subdividing the terrain into patches [S2, unofficial].
*   **Strengths:** Adapts mesh to optimal triangulation for the camera viewpoint; avoids the huge CPU overhead of CLOD [S2, unofficial].
*   **Limitations:** High CPU overhead in serial implementations; potential for vertex pool exhaustion; cracks if LEPP is not handled correctly [S2, unofficial].

## Background
ROAM was introduced by Duchaineau et al. in 1997 [S2, unofficial]. It builds upon the CLOD algorithm by organizing terrain meshes into a triangle bintree structure for which view-independent error bounds are precalculated [S1, unofficial]. It is a View Dependant Level of Detail algorithm [S2, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
[S2] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/Papers/2007/20832/, fetched 2026-10-30 (unofficial)
