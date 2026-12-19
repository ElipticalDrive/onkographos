# Leaf Octree for Iso Mesh

Also called: leafoctree

## Overview
The Leaf Octree is a compact spatial data structure for storing iso-surface mesh elements (quads and points) in octree leaf nodes, using a 30-bit index and 1-bit flags per node entry [S1, unofficial]. It differs from general volume octrees by storing explicit mesh primitives rather than scalar field values, and from standard pointer trees by using a fixed 32-bit node layout that eliminates pointer indirection for leaf data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of iso-surface mesh primitives (vertices and faces) derived from a scalar field or implicit surface [S1, unofficial].
*   **Output:** A tree structure where internal nodes represent spatial bounding boxes and leaf nodes contain packed indices to mesh primitives [S1, unofficial].

**Data Structures:**
The structure relies on two primary data layouts, packed into standard integer types to minimize memory footprint [S1, unofficial].

1.  **Node Entry:** Stored in internal nodes and as placeholders in leaf arrays [S1, unofficial]. It is a single 32-bit unsigned integer (`u32`) composed of a 30-bit unsigned integer `idx`, a 1-bit boolean `isleaf`, and a 1-bit boolean `empty`, packed into `[30 bits idx][1 bit isleaf][1 bit empty]` [S1, unofficial]. In internal nodes, `idx` is an index into a children array; in leaf nodes, it is an index into the leaf's primitive data [S1, unofficial].
2.  **Quad Primitive:** Stored in leaf nodes [S1, unofficial]. It contains a signed char array `index[4]` for vertex indices, and a 32-bit unsigned integer `matindex` [S1, unofficial].

**Algorithm Steps:**
1.  **Spatial Segmentation:** Divide the 3D domain into a grid of subgrids using a `SUBGRID` constant of 16 [S1, unofficial].
2.  **Tree Construction:** Recursively subdivide the domain [G]. If a region contains no mesh elements, mark the node as `empty` and prune further subdivision [S1, unofficial]. If a region contains mesh elements and is not at the maximum depth, create child nodes [G]. If a region contains mesh elements and is a leaf, populate the leaf's data array with `Quad` structures [S1, unofficial].
3.  **Indexing:** Assign unique indices to all mesh primitives [G]. For each quad in a leaf node, store the 4 vertex indices in `index` and the material ID in `matindex` [S1, unofficial]. Store the offset to the leaf's data array in the parent node's `idx` field (masked to 30 bits) [S1, unofficial].
4.  **Traversal:** Traverse the tree from the root using the ray's coordinates [G]. At each internal node, check the `empty` flag; if set, skip the subtree [S1, unofficial]. If `isleaf` is set, retrieve the leaf data using `idx` and iterate through the quads to test for ray intersection [S1, unofficial]. For internal nodes, test ray intersection against child bounding boxes and recurse into all intersected children [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_isleaf(value):
    return (value >> 1) & 1

def get_empty(value):
    return value & 1

def get_idx(value):
    return value >> 2

def ray_box_intersect(ray_o, ray_d, bbox_min, bbox_max):
    tmin = float('-inf')
    tmax = float('inf')
    for axis in range(3):
        if ray_d[axis] == 0:
            if ray_o[axis] < bbox_min[axis] or ray_o[axis] > bbox_max[axis]:
                return False
        else:
            t1 = (bbox_min[axis] - ray_o[axis]) / ray_d[axis]
            t2 = (bbox_max[axis] - ray_o[axis]) / ray_d[axis]
            if t1 > t2: t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax: return False
    return True

def traverse_ray(node, ray_o, ray_d):
    node_val = node.value
    if get_empty(node_val):
        return None
    if not ray_box_intersect(ray_o, ray_d, node.bbox_min, node.bbox_max):
        return None
    if get_isleaf(node_val):
        leaf_data = node.leaf_data
        idx = get_idx(node_val)
        # intersect_ray_quad: standard ray-primitive intersection [G]
        for quad in leaf_data:
            if intersect_ray_quad(ray_o, ray_d, quad):
                return quad
        return None
    children = node.children
    for i in range(8):
        child = children[i]
        if child is not None:
            hit = traverse_ray(child, ray_o, ray_d)
            if hit is not None:
                return hit
    return None
```

**Parameters and Edge Cases:**
*   **SUBGRID:** The constant 16 defines the initial spatial segmentation granularity [S1, unofficial].
*   **Precision:** Vertex indices are stored as `i8`, limiting the maximum number of vertices per leaf to 256 (signed) or 128 (if negative indices are used for other purposes) [G]. If more vertices are needed, a global vertex buffer with larger indices is required, and `index` must be expanded [G].
*   **Empty Nodes:** The `empty` flag allows for significant memory savings in sparse scenes by avoiding the allocation of child arrays for empty regions [S1, unofficial].
*   **Boundary Conditions:** Ray traversal must handle rays parallel to axes (zero direction components) and rays originating inside or outside the bounding box [G].

## Subtopics

### Iso Surface Octree
An octree structure for spatial segmentation used in iso-surface extraction, supporting merged points and BVH acceleration for ray tracing [S1, unofficial]. It differs from the basic Leaf Octree by adding a `ref<rt::intersector> bvh` pointer and a `vec3i org` (origin) field to each node, allowing for hierarchical acceleration within the leaf's spatial extent [S1, unofficial]. It is chosen when ray tracing performance is critical and the scene has high geometric complexity within leaves [G]. The point structure includes `vec3f pos` for world position and `u32 ownerlo` (with optional `u32 ownerhi` for 64-bit pointers) to track parent leaf or collapsed point pointers, where the lowest bit of `ownerlo` indicates if the point is merged [S1, unofficial]. The node structure uses a union of `node *children` and `leafoctree<point> *leaf`, along with 30-bit `level`, 1-bit `isleaf`, 1-bit `empty`, and 32-bit `flag` [S1, unofficial].

## Operating characteristics
*   **Memory:** Extremely compact due to the 32-bit node structure and 8-bit vertex indices. Memory usage is proportional to the number of leaf nodes and primitives, with minimal overhead for internal nodes [S1, unofficial].
*   **Time Complexity:** Traversal is $O(\log N)$ for tree depth, with leaf intersection being linear in the number of primitives per leaf [G]. BVH acceleration in the Iso Surface Octree variant reduces leaf intersection to $O(\log M)$ [S1, unofficial].
*   **Strengths:** High memory efficiency, fast traversal for sparse isosurfaces, and simple node layout suitable for GPU implementation [G].
*   **Limitations:** Limited vertex index range (8-bit) requires careful management of vertex buffers. Not suitable for dense volumetric data where most voxels are occupied [G].

## Background
The Leaf Octree was introduced in the `mini.q` project by bsegovia as a lightweight, efficient structure for rendering isosurfaces [S1, unofficial].

## Sources
[S1] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
