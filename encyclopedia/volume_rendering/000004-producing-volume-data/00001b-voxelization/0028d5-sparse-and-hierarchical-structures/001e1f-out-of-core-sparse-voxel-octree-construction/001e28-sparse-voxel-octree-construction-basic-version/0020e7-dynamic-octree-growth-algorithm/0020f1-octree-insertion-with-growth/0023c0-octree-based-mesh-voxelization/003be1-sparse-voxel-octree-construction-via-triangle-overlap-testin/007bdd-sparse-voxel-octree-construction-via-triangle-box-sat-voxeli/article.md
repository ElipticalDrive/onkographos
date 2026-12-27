# Sparse Voxel Octree Construction via Triangle-Box SAT Voxelization

Also called: SVO build

## Overview
This method constructs a sparse voxel octree from a triangle mesh by testing each triangle against voxel boxes using the Separating Axis Theorem (SAT) and marking overlapping voxels as solid [S1, unofficial]. It differs from its parent, [Sparse Voxel Octree Construction via Triangle Overlap Testing](9070-sparse-voxel-octree-construction-via-triangle-overlap-testin.md), by using explicit geometric SAT tests against axis-aligned voxel boxes rather than hierarchical triangle overlap checks, providing a direct spatial mapping for subsequent raycasting [S1, unofficial].

## How it works
**Inputs:** A triangle mesh defined by vertices and faces, and a maximum tree depth `maxDepth` [S1, unofficial].
**Outputs:** A sparse voxel octree where leaf nodes corresponding to voxels intersected by the mesh are marked `isSolid = true` [S1, unofficial].

**Data Structures:**
*   `OctreeNode`:
    *   `bool isLeaf`: Default `true`. Indicates if the node has children [S1, unofficial].
    *   `bool isSolid`: Default `false`. Indicates if the voxel is occupied [S1, unofficial].
    *   `OctreeNode* child[8]`: Array of 8 pointers to child nodes, initialized to `nullptr` [S1, unofficial].
*   `Octree`:
    *   `OctreeNode* root`: Pointer to the root node, initialized to `nullptr` [S1, unofficial].
    *   `AABB bounds`: Axis-Aligned Bounding Box containing the mesh [S1, unofficial].
    *   `int maxDepth`: Maximum depth of the octree [S1, unofficial].

**Parameters:**
*   `maxDepth`: Maximum tree depth, determines voxel grid resolution $N = 1 \ll \text{maxDepth}$ (default: 128) [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Compute the bounding box of the input mesh. Initialize the octree with this bounding box and the specified `maxDepth` [S1, unofficial].
2.  **Voxel Grid Calculation:** Calculate the cell size based on the bounding box dimensions and $N$: $\text{cellSize} = (\text{bounds.max} - \text{bounds.min}) / N$ [S1, unofficial].
3.  **Triangle Processing:** For each triangle in the mesh: compute its bounding box ($\text{triMin}, \text{triMax}$) [S1, unofficial]. Determine the range of voxel indices $(i, j, k)$ overlapping the triangle's bounding box: $i_0 = \max(0, \lfloor (\text{triMin}_x - \text{bounds.min}_x) / \text{cellSize}_x \rfloor)$, $i_1 = \min(N-1, \lfloor (\text{triMax}_x - \text{bounds.min}_x) / \text{cellSize}_x \rfloor)$ (similarly for $j, k$) [S1, unofficial]. Iterate through each voxel $(i, j, k)$ in this range: compute voxel box center $\text{boxCenter} = \text{cmin} + \text{cellSize}/2$ and half-extents $\text{boxHalf} = \text{cellSize}/2$ [S1, unofficial]. Test for overlap using SAT [S1, unofficial]. If overlapping, call `markVoxel(i, j, k)` [S1, unofficial].
4.  **SAT Overlap Test:** Translate triangle vertices relative to the box center: $v_k = v_k - \text{boxCenter}$ [S1, unofficial]. Compute triangle edges: $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial]. Test axis-aligned bounds: if $\max(v_{k,x}) < -\text{boxHalf}_x$ or $\min(v_{k,x}) > \text{boxHalf}_x$ along any axis, return false [S1, unofficial]. Test triangle normal axis: `axisTest(cross(e0, e1))` [S1, unofficial]. Test 9 edge axes: loop $i \in \{0,1,2\}$, $j \in \{0,1,2\}$, compute $ax = \text{cross}(E[i], AX[j])$, if non-zero test `axisTest(ax)` [S1, unofficial].
5.  **Separation Test:** Given an axis $a$, compute projections $p_k = v_k \cdot a$ [S1, unofficial]. Compute radius $r = |a_x| \cdot \text{boxHalf}_x + |a_y| \cdot \text{boxHalf}_y + |a_z| \cdot \text{boxHalf}_z$ [S1, unofficial]. Return true if $\min(p_0, p_1, p_2) \le r$ and $\max(p_0, p_1, p_2) \ge -r$ [S1, unofficial].
6.  **Octree Insertion:** Clamp voxel indices $i_x, i_y, i_z$ to $[0, N-1]$ [S1, unofficial]. Initialize traversal at root: `n = ensureRoot()`, set `n->isLeaf = (maxDepth == 0)` [S1, unofficial]. Loop `level` from 0 to `maxDepth - 1`: compute `bit = 1 << (maxDepth - 1 - level)`, extract child coordinates $c_x = (i_x \& \text{bit}) ? 1 : 0$, etc. [S1, unofficial]. Compute child index $c = c_x + 2c_y + 4c_z$ [S1, unofficial]. If child node does not exist, set `n->isLeaf = false`, allocate `n->child[c] = new OctreeNode()` [S1, unofficial]. Set `n->isLeaf = false`, advance `n = n->child[c]` [S1, unofficial]. After loop, set leaf `n->isLeaf = true` and `n->isSolid = true` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o): return Vec3(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def abs(self): return Vec3(abs(self.x), abs(self.y), abs(self.z))

class OctreeNode:
    def __init__(self):
        self.is_leaf = True
        self.is_solid = False
        self.child = [None] * 8

class Octree:
    def __init__(self):
        self.root = None
        self.bounds_min = None
        self.bounds_max = None
        self.max_depth = 0
    def ensure_root(self):
        if self.root is None: self.root = OctreeNode()
        return self.root

def compute_mesh_bounds(vertices):
    mn = Vec3(float('inf'), float('inf'), float('inf'))
    mx = Vec3(float('-inf'), float('-inf'), float('-inf'))
    for v in vertices:
        mn.x = min(mn.x, v.x); mn.y = min(mn.y, v.y); mn.z = min(mn.z, v.z)
        mx.x = max(mx.x, v.x); mx.y = max(mx.y, v.y); mx.z = max(mx.z, v.z)
    return mn, mx

def build_voxel_octree(mesh, max_depth):
    bounds_min, bounds_max = compute_mesh_bounds(mesh.vertices)
    tree = Octree()
    tree.max_depth = max_depth
    tree.bounds_min = bounds_min
    tree.bounds_max = bounds_max
    N = 1 << max_depth
    cell_size = (bounds_max - bounds_min) / N

    for face in mesh.faces:
        tri_verts = [mesh.vertices[idx] for idx in face]
        tri_min = Vec3(min(v.x for v in tri_verts), min(v.y for v in tri_verts), min(v.z for v in tri_verts))
        tri_max = Vec3(max(v.x for v in tri_verts), max(v.y for v in tri_verts), max(v.z for v in tri_verts))

        ix0 = max(0, int((tri_min.x - bounds_min.x) / cell_size.x))
        iy0 = max(0, int((tri_min.y - bounds_min.y) / cell_size.y))
        iz0 = max(0, int((tri_min.z - bounds_min.z) / cell_size.z))
        ix1 = min(N - 1, int((tri_max.x - bounds_min.x) / cell_size.x))
        iy1 = min(N - 1, int((tri_max.y - bounds_min.y) / cell_size.y))
        iz1 = min(N - 1, int((tri_max.z - bounds_min.z) / cell_size.z))

        for k in range(iz0, iz1 + 1):
            for j in range(iy0, iy1 + 1):
                for i in range(ix0, ix1 + 1):
                    cmin = Vec3(bounds_min.x + i * cell_size.x, bounds_min.y + j * cell_size.y, bounds_min.z + k * cell_size.z)
                    box_center = cmin + cell_size * 0.5
                    box_half = cell_size * 0.5
                    if triangle_overlaps_box_sat(box_center, box_half, tri_verts):
                        tree.mark_voxel(i, j, k)
    return tree

def triangle_overlaps_box_sat(box_center, box_half, vertices):
    v0 = vertices[0] - box_center
    v1 = vertices[1] - box_center
    v2 = vertices[2] - box_center
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2

    if max(v0.x, v1.x, v2.x) < -box_half.x or min(v0.x, v1.x, v2.x) > box_half.x: return False
    if max(v0.y, v1.y, v2.y) < -box_half.y or min(v0.y, v1.y, v2.y) > box_half.y: return False
    if max(v0.z, v1.z, v2.z) < -box_half.z or min(v0.z, v1.z, v2.z) > box_half.z: return False

    if not axis_test(v0, v1, v2, box_half, e0.cross(e1)): return False

    axes = [e0, e1, e2]
    coord_axes = [Vec3(1,0,0), Vec3(0,1,0), Vec3(0,0,1)]
    for e in axes:
        for ax in coord_axes:
            cross_ax = e.cross(ax)
            if cross_ax.x != 0 or cross_ax.y != 0 or cross_ax.z != 0:
                if not axis_test(v0, v1, v2, box_half, cross_ax): return False
    return True

def axis_test(v0, v1, v2, box_half, axis):
    p0 = v0.dot(axis)
    p1 = v1.dot(axis)
    p2 = v2.dot(axis)
    mn = min(p0, p1, p2)
    mx = max(p0, p1, p2)
    abs_axis = axis.abs()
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
*   **Precision:** Floating-point comparisons in SAT tests use direct comparisons without epsilon guards [S1, unofficial].
*   **Boundaries:** Voxel indices are clamped to $[0, N-1]$ to prevent out-of-bounds access [S1, unofficial].
*   **Memory:** Iterative tree traversal for deallocation uses a visited set to prevent double-freeing shared nodes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Node creation is $O(1)$ per voxel mark [S1, unofficial]. SAT overlap testing performs a constant number of axis tests: 1 triangle normal + 9 edge axes, plus 3 axis-aligned bounds checks [S1, unofficial]. The overall complexity depends on the number of triangles and the number of voxels they intersect [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of nodes in the octree [S1, unofficial]. Each node uses 2 booleans and 8 pointers [S1, unofficial].
*   **Strengths:** Direct geometric testing ensures accurate voxel marking [S1, unofficial].
*   **Limitations:** SAT testing per voxel per triangle can be computationally expensive for high-resolution grids and complex meshes [S1, unofficial].
*   **Usage:** Used in the `buildVoxelOctree` pipeline to convert OBJ mesh triangles into a sparse voxel representation for subsequent raycasting [S1, unofficial].

## Background
This method is part of the SVO construction pipeline described in the GitHub repository `4To4ka/svo-compression` [S1, unofficial]. It serves as a foundational step for generating sparse voxel data structures from triangle meshes, enabling efficient volume rendering and compression techniques like SVDAG and TSVDAG [S1, unofficial].

## Sources
[S1] GitHub - 4To4ka/svo-compression: Simple SVDAG and TSVDAG SVO ..., https://github.com/4To4ka/svo-compression, fetched 2026-11-16 (unofficial)
