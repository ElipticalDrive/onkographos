# Traversal Acceleration
## Overview
Traversal acceleration refers to a family of techniques that optimize the navigation of hierarchical volume data structures (such as octrees, pointer trees, and sparse voxel DAGs) during rendering or querying [G]. It solves the problem of excessive computational cost when traversing large, sparse 3D domains by skipping empty or homogeneous regions that do not contribute to the final image or result [G]. What sets this family apart from its siblings is the specific mechanism used to prune the traversal path—ranging from spatial bounding boxes and range-space bounds to pre-computed shadow grids and summed area tables—rather than the storage format of the tree itself [G].
## Shared principles
All traversal acceleration methods in this family share the following mechanism:
1. **Hierarchical Pruning:** The traversal algorithm leverages the hierarchical nature of the underlying data structure to skip subtrees. If a node's bounding volume or metadata indicates it contains no relevant data, the entire subtree is discarded without visiting its children [G].
2. **Conservative Approximation:** Acceleration structures use conservative bounds (such as Axis-Aligned Bounding Boxes or Range Bounding Boxes) to represent node content. These bounds may include empty space or non-intersecting elements, leading to false positives that are resolved at the leaf level [G].
3. **Pre-computed Metadata:** Nodes store pre-computed metadata (occupancy flags, bounding box extents, min/max values, or shadow status) to enable fast pruning without accessing leaf data [G].
4. **Traversal Order Optimization:** Node visitation order is optimized to maximize early pruning, such as sorting children by distance along a ray or using space-leaping to step over empty regions [G].
## Subtopics

### [Domain-based Octree with Range Bounding Boxes](2806-domain-based-octree-with-range-bounding-boxes.md)
This method accelerates the identification of tetrahedra intersecting a Fiber Surface Control Polygon (FSCP) edge by organizing the tetrahedral mesh into an octree over the spatial domain, where each node stores a Range Bounding Box (RBB) representing the extent of the function values within that spatial region. It solves the problem of efficiently filtering tetrahedra that cannot intersect a query edge by replacing expensive exact polygon-polygon intersection tests with conservative axis-aligned bounding box (AABB) intersection tests in the range space. Unlike the domain-based BVH, which partitions the range space directly, this method partitions the spatial domain, resulting in a structure that is not necessarily balanced and may return more tetrahedra than the range-based counterpart. Choose this method when querying geometric meshes with scalar functions for fiber surfaces or isosurfaces.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_rbb(tetrahedra):
    """Compute the RBB (min/max per component) for the function values at tetrahedron vertices."""
    min_vals = [float('inf')] * 3
    max_vals = [float('-inf')] * 3
    for tet in tetrahedra:
        for vertex in tet:
            fx, fy, fz = vertex[3], vertex[4], vertex[5]
            for i, val in enumerate((fx, fy, fz)):
                if val < min_vals[i]: min_vals[i] = val
                if val > max_vals[i]: max_vals[i] = val
    return (min_vals, max_vals)

def subdivide_bounds(bounds):
    """Split a 3D spatial bounding box into 8 octants."""
    min_x, min_y, min_z = bounds[0]
    max_x, max_y, max_z = bounds[1]
    mid_x, mid_y, mid_z = (min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2
    octants = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                new_min = (min_x + dx * (mid_x - min_x), min_y + dy * (mid_y - min_y), min_z + dz * (mid_z - min_z))
                new_max = (mid_x + dx * (max_x - mid_x), mid_y + dy * (max_y - mid_y), mid_z + dz * (max_z - mid_z))
                octants.append((new_min, new_max))
    return octants

def intersects_tet_octant(tet, bounds):
    """Check if a tetrahedron intersects a 3D spatial octant."""
    tet_min = [min(v[i] for v in tet) for i in range(3)]
    tet_max = [max(v[i] for v in tet) for i in range(3)]
    for i in range(3):
        if tet_max[i] < bounds[0][i] or tet_min[i] > bounds[1][i]:
            return False
    return True

def intersects_segment_aabb(edge, rbb):
    """Check if a 3D line segment intersects a 3D AABB in range space."""
    (x1, y1, z1), (x2, y2, z2) = edge
    (min_x, min_y, min_z), (max_x, max_y, max_z) = rbb
    seg_min_x, seg_max_x = min(x1, x2), max(x1, x2)
    seg_min_y, seg_max_y = min(y1, y2), max(y1, y2)
    seg_min_z, seg_max_z = min(z1, z2), max(z1, z2)
    if seg_max_x < min_x or seg_min_x > max_x or \
       seg_max_y < min_y or seg_min_y > max_y or \
       seg_max_z < min_z or seg_min_z > max_z:
        return False
    return True

class OctreeNode:
    def __init__(self):
        self.children = [None] * 8
        self.rbb = None
        self.tetrahedra = []

def build_octree(tetrahedra, bounds, n_T, alpha, global_rbb):
    node = OctreeNode()
    if len(tetrahedra) <= n_T:
        node.rbb = compute_rbb(tetrahedra)
        node.tetrahedra = tetrahedra
        if global_rbb is not None:
            rbb_size = sum(node.rbb[1][i] - node.rbb[0][i] for i in range(3))
            global_size = sum(global_rbb[1][i] - global_rbb[0][i] for i in range(3))
            if rbb_size < alpha * global_size:
                return node
        return node

    octants = subdivide_bounds(bounds)
    child_tets = [[] for _ in range(8)]
    for tet in tetrahedra:
        for i, octant in enumerate(octants):
            if intersects_tet_octant(tet, octant):
                child_tets[i].append(tet)

    for i in range(8):
        if child_tets[i]:
            node.children[i] = build_octree(child_tets[i], octants[i], n_T, alpha, global_rbb)

    if any(c is not None for c in node.children):
        min_vals = [float('inf')] * 3
        max_vals = [float('-inf')] * 3
        for child in node.children:
            if child is not None and child.rbb is not None:
                for i in range(3):
                    min_vals[i] = min(min_vals[i], child.rbb[0][i])
                    max_vals[i] = max(max_vals[i], child.rbb[1][i])
        node.rbb = (min_vals, max_vals)

    if global_rbb is not None:
        rbb_size = sum(node.rbb[1][i] - node.rbb[0][i] for i in range(3))
        global_size = sum(global_rbb[1][i] - global_rbb[0][i] for i in range(3))
        if rbb_size < alpha * global_size:
            return node

    return node

def query_octree(node, edge, results):
    if node.rbb is None:
        return
    if not intersects_segment_aabb(edge, node.rbb):
        return
    if node.tetrahedra:
        results.extend(node.tetrahedra)
        return
    for child in node.children:
        if child is not None:
            query_octree(child, edge, results)
```

### Fast Classification Shear-Warp
A fast classification shear-warp method that uses a min-max octree and a summed area table to skip transparent voxels, enabling interactive classification [S1]. It accelerates the shear-warp algorithm by avoiding the processing of voxels that are fully transparent, thereby reducing the number of compositing operations required [S1]. Acceleration structures are implemented as templated classes, with functions named `CompositeIntermediateNearestUnclassified` and `CompositeIntermediateLinearUnclassified` [S1]. Choose this method when interactive classification with nearest-neighbor or linear interpolation is required [S1].

### Octree Space Leaping
A technique that builds an octree data structure hierarchically containing important regions to avoid processing empty regions of a volume [S2, book]. The root node contains the entire volume and has eight child nodes, each representing 1/8 of the volume, created by dividing the volume in half along the x, y, and z axes [S2, book]. Subdivision continues recursively until a node represents a homogeneous region [S2, book]. For object-order rendering, it traverses only nonempty leaf nodes of the octree during rendering [S2, book]. For image-order ray casting, it casts rays through leaf nodes, using the regular structure of the octree to quickly step over empty nodes [S2, book]. Choose this method when rendering large volumes with significant empty space using either object-order or image-order techniques [S2, book].

### Grid-based Shadow Ray Acceleration
A technique to reduce the number of shadow rays cast in scenes with many light sources by using a grid to store shadow information per voxel [S3, unofficial]. It stores shadow status in the grid for each light source per voxel to determine if shadow rays are necessary, thereby avoiding their execution [S3, unofficial]. The storage cost is two bits per light source per voxel: one bit indicates the voxel is completely in shadow, and the other indicates nothing blocks the voxel from seeing the light source [S3, unofficial]. Choose this method when optimizing ray tracing performance in scenes with multiple light sources [S3, unofficial].

## Background
Traversal acceleration techniques have been developed alongside hierarchical volume representations to address the computational bottleneck of rendering large, sparse datasets [G]. Early methods focused on space leaping using octrees to skip empty regions in ray casting [S2, book]. Later, specialized structures like min-max octrees and summed area tables were introduced to accelerate classification-based volume rendering [S1]. More recent approaches have extended these concepts to shadow ray optimization in ray tracing [S3, unofficial] and range-space bounding for geometric queries [S1].
## Sources
[S1] Shear Warp, https://www.cg.tuwien.ac.at/courses/Visualisierung/2002-2003/Beispiel2/2-BrucknerSt-SeemannR/index2.htm, fetched 2026-10-29
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] A Fast Voxel Traversal AlgorithmforRay Tracing, https://devpress.csdn.net/v1/article/detail/102420463, fetched 2026-10-26 (unofficial)
