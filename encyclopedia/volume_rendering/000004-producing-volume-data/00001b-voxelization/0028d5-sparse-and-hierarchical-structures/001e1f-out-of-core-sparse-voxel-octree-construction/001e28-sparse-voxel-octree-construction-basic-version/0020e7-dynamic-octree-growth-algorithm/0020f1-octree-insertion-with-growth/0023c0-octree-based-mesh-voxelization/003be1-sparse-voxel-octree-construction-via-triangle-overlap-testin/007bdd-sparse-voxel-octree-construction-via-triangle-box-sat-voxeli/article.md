# Sparse Voxel Octree Construction via Triangle-Box SAT Voxelization

Also called: SVO build

## Overview
This method constructs a sparse voxel octree (SVO) from a triangle mesh by iterating over the bounding box of the mesh, dividing it into a grid of voxel-sized boxes, and testing each box against every triangle using the Separating Axis Theorem (SAT) [S1, unofficial]. If a triangle overlaps a voxel box, the corresponding leaf node in the octree is marked as solid [S1, unofficial]. It differs from its parent, [Sparse Voxel Octree Construction via Triangle Overlap Testing](9070-sparse-voxel-octree-construction-via-triangle-overlap-testin.md), by using explicit geometric SAT tests against axis-aligned voxel boxes rather than hierarchical triangle overlap checks, providing a direct spatial mapping for subsequent raycasting [S1, unofficial].

## How it works
**Inputs:** A triangle mesh defined by vertices and faces, and a maximum tree depth `maxDepth`.
**Outputs:** A sparse voxel octree where leaf nodes corresponding to voxels intersected by the mesh are marked `isSolid = true`.

**Data Structures:**
*   `OctreeNode`:
    *   `bool isLeaf`: Default `true`. Indicates if the node has children.
    *   `bool isSolid`: Default `false`. Indicates if the voxel is occupied.
    *   `OctreeNode* child[8]`: Array of 8 pointers to child nodes, initialized to `nullptr`.
*   `Octree`:
    *   `OctreeNode* root`: Pointer to the root node, initialized to `nullptr`.
    *   `AABB bounds`: Axis-Aligned Bounding Box containing the mesh.
    *   `int maxDepth`: Maximum depth of the octree.

**Parameters:**
*   `maxDepth`: Determines the resolution of the voxel grid. The grid size is $N = 2^{\text{maxDepth}}$. Default value is 128 [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Compute the bounding box of the input mesh. Initialize the octree with this bounding box and the specified `maxDepth` [S1, unofficial].
2.  **Voxel Grid Calculation:** Calculate the cell size based on the bounding box dimensions and $N$ [S1, unofficial]:
    $$ \text{cellSize} = \frac{\text{bounds.max} - \text{bounds.min}}{N} $$
3.  **Triangle Processing:** For each triangle in the mesh:
    a.  Compute the bounding box of the triangle ($\text{triMin}, \text{triMax}$) [S1, unofficial].
    b.  Determine the range of voxel indices $(i, j, k)$ that overlap with the triangle's bounding box:
        $$ i_0 = \max(0, \lfloor \frac{\text{triMin}_x - \text{bounds.min}_x}{\text{cellSize}_x} \rfloor), \quad i_1 = \min(N-1, \lfloor \frac{\text{triMax}_x - \text{bounds.min}_x}{\text{cellSize}_x} \rfloor) $$
        (Similarly for $j, k$) [S1, unofficial].
    c.  Iterate through each voxel $(i, j, k)$ in this range:
        i.  Compute the voxel box center and half-extents:
            $$ \text{cmin} = \text{bounds.min} + (i \cdot \text{cellSize}_x, j \cdot \text{cellSize}_y, k \cdot \text{cellSize}_z) $$
            $$ \text{boxCenter} = \text{cmin} + \frac{\text{cellSize}}{2} $$
            $$ \text{boxHalf} = \frac{\text{cellSize}}{2} $$
        ii. Test for overlap between the triangle and the voxel box using SAT (see below) [S1, unofficial].
        iii. If overlapping, call `markVoxel(i, j, k)` [S1, unofficial].

4.  **SAT Overlap Test (`triangleOverlapsBoxSAT`):**
    a.  Translate triangle vertices relative to the box center: $v_k = v_k - \text{boxCenter}$ for $k \in \{0, 1, 2\}$ [S1, unofficial].
    b.  Compute triangle edges: $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial].
    c.  **Axis-Aligned Bounds Check:** If the triangle is completely outside the box along any axis, return false:
        $$ \max(v_{0,x}, v_{1,x}, v_{2,x}) < -\text{boxHalf}_x \quad \text{or} \quad \min(v_{0,x}, v_{1,x}, v_{2,x}) > \text{boxHalf}_x $$
        (Repeat for y and z axes) [S1, unofficial].
    d.  **Triangle Normal Test:** Compute axis $a = e_0 \times e_1$. If `axisTest(a)` fails, return false [S1, unofficial].
    e.  **Edge-Axis Tests:** For each triangle edge $E_i$ ($i \in \{0,1,2\}$) and each coordinate axis $AX_j$ ($j \in \{0,1,2\}$):
        i.  Compute axis $a = E_i \times AX_j$.
        ii. If $a$ is non-zero, call `axisTest(a)`. If it fails, return false [S1, unofficial].
    f.  Return true if all tests pass [S1, unofficial].

5.  **Separation Test (`axisTest`):**
    Given an axis $a$:
    a.  Compute projection of vertices: $p_k = v_k \cdot a$ for $k \in \{0, 1, 2\}$ [S1, unofficial].
    b.  Compute radius $r$:
        $$ r = |a_x| \cdot \text{boxHalf}_x + |a_y| \cdot \text{boxHalf}_y + |a_z| \cdot \text{boxHalf}_z $$
    c.  Return true if $\min(p_0, p_1, p_2) \le r$ and $\max(p_0, p_1, p_2) \ge -r$ [S1, unofficial].

6.  **Octree Insertion (`markVoxel`):**
    a.  Clamp voxel indices $i_x, i_y, i_z$ to $[0, N-1]$ [S1, unofficial].
    b.  Ensure root exists: `n = ensureRoot()`. Set `n->isLeaf = (maxDepth == 0)` [S1, unofficial].
    c.  Loop `level` from 0 to `maxDepth - 1`:
        i.  Compute bit: `bit = 1 << (maxDepth - 1 - level)` [S1, unofficial].
        ii. Extract child coordinates:
            $$ c_x = (i_x \& \text{bit}) ? 1 : 0 $$
            $$ c_y = (i_y \& \text{bit}) ? 1 : 0 $$
            $$ c_z = (i_z \& \text{bit}) ? 1 : 0 $$
        iii. Compute child index:
            $$ c = c_x + 2c_y + 4c_z $$
        iv. If `n->child[c]` is null:
            - Set `n->isLeaf = false`.
            - Allocate `n->child[c] = new OctreeNode()` [S1, unofficial].
        v.  Set `n->isLeaf = false`.
        vi. Advance `n = n->child[c]` [S1, unofficial].
    d.  After loop, set `n->isLeaf = true` and `n->isSolid = true` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_voxel_octree(mesh, max_depth):
    bounds = compute_mesh_bounds(mesh)
    tree = Octree()
    tree.max_depth = max_depth
    tree.bounds = bounds
    N = 1 << max_depth
    cell_size = (bounds.max - bounds.min) / N

    for triangle in mesh.faces:
        tri_min = min(triangle.vertices)
        tri_max = max(triangle.vertices)
        
        ix0 = max(0, floor((tri_min.x - bounds.min.x) / cell_size.x))
        iy0 = max(0, floor((tri_min.y - bounds.min.y) / cell_size.y))
        iz0 = max(0, floor((tri_min.z - bounds.min.z) / cell_size.z))
        ix1 = min(N - 1, floor((tri_max.x - bounds.min.x) / cell_size.x))
        iy1 = min(N - 1, floor((tri_max.y - bounds.min.y) / cell_size.y))
        iz1 = min(N - 1, floor((tri_max.z - bounds.min.z) / cell_size.z))

        for k in range(iz0, iz1 + 1):
            for j in range(iy0, iy1 + 1):
                for i in range(ix0, ix1 + 1):
                    cmin = bounds.min + (i * cell_size.x, j * cell_size.y, k * cell_size.z)
                    box_center = cmin + cell_size / 2
                    box_half = cell_size / 2
                    
                    if triangle_overlaps_box_sat(box_center, box_half, triangle.vertices):
                        tree.mark_voxel(i, j, k)
    return tree

def triangle_overlaps_box_sat(box_center, box_half, vertices):
    v0 = vertices[0] - box_center
    v1 = vertices[1] - box_center
    v2 = vertices[2] - box_center
    
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    
    # Axis-aligned bounds check
    if max(v0.x, v1.x, v2.x) < -box_half.x or min(v0.x, v1.x, v2.x) > box_half.x:
        return False
    if max(v0.y, v1.y, v2.y) < -box_half.y or min(v0.y, v1.y, v2.y) > box_half.y:
        return False
    if max(v0.z, v1.z, v2.z) < -box_half.z or min(v0.z, v1.z, v2.z) > box_half.z:
        return False
        
    if not axis_test(v0, v1, v2, box_half, cross(e0, e1)):
        return False
        
    axes = [e0, e1, e2]
    coord_axes = [(1,0,0), (0,1,0), (0,0,1)]
    
    for e in axes:
        for ax in coord_axes:
            cross_ax = cross(e, ax)
            if cross_ax.x != 0 or cross_ax.y != 0 or cross_ax.z != 0:
                if not axis_test(v0, v1, v2, box_half, cross_ax):
                    return False
    return True

def axis_test(v0, v1, v2, box_half, axis):
    p0 = dot(v0, axis)
    p1 = dot(v1, axis)
    p2 = dot(v2, axis)
    mn = min(p0, p1, p2)
    mx = max(p0, p1, p2)
    
    abs_axis = (abs(axis.x), abs(axis.y), abs(axis.z))
    r = box_half.x * abs_axis.x + box_half.y * abs_axis.y + box_half.z * abs_axis.z
    
    return not (mn > r or mx < -r)

def mark_voxel(tree, ix, iy, iz):
    N = 1 << tree.max_depth
    ix = max(0, min(N - 1, ix))
    iy = max(0, min(N - 1, iy))
    iz = max(0, min(N - 1, iz))
    
    n = tree.ensure_root()
    n.is_leaf = (tree.max_depth == 0)
    
    for level in range(tree.max_depth):
        bit = 1 << (tree.max_depth - 1 - level)
        cx = 1 if (ix & bit) else 0
        cy = 1 if (iy & bit) else 0
        cz = 1 if (iz & bit) else 0
        c = cx + (cy << 1) + (cz << 2)
        
        if not n.child[c]:
            n.is_leaf = False
            n.child[c] = OctreeNode()
            
        n.is_leaf = False
        n = n.child[c]
        
    n.is_leaf = True
    n.is_solid = True
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point comparisons in SAT tests should account for epsilon if necessary, though the provided implementation uses direct comparisons [S1, unofficial].
*   **Boundaries:** Voxel indices are clamped to $[0, N-1]$ to prevent out-of-bounds access [S1, unofficial].
*   **Memory:** Iterative tree traversal for deallocation uses a visited set to prevent double-freeing shared nodes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Node creation is $O(1)$ per voxel mark [S1, unofficial]. SAT overlap testing performs a constant number of axis tests: 1 triangle normal + 9 edge axes, plus 3 axis-aligned bounds checks [S1, unofficial]. The overall complexity depends on the number of triangles and the number of voxels they intersect.
*   **Memory Complexity:** Proportional to the number of nodes in the octree. Each node uses 2 booleans and 8 pointers.
*   **Strengths:** Direct geometric testing ensures accurate voxel marking. Simple implementation.
*   **Limitations:** SAT testing per voxel per triangle can be computationally expensive for high-resolution grids and complex meshes.
*   **Usage:** Used in the `buildVoxelOctree` pipeline to convert OBJ mesh triangles into a sparse voxel representation for subsequent raycasting [S1, unofficial].

## Background
This method is part of the SVO construction pipeline described in the GitHub repository `4To4ka/svo-compression` [S1, unofficial]. It serves as a foundational step for generating sparse voxel data structures from triangle meshes, enabling efficient volume rendering and compression techniques like SVDAG and TSVDAG [S1, unofficial].

## Sources
[S1] GitHub - 4To4ka/svo-compression: Simple SVDAG and TSVDAG SVO ..., https://github.com/4To4ka/svo-compression, fetched 2026-11-16 (unofficial)
