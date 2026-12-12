# Domain-based Octree with Range Bounding Boxes

Also called: Domain-Based Acceleration (Octree), Domain-based acceleration data-structure (Octree), Octree Acceleration, Range Bounding Box (RBB) Octree

## Overview
This method accelerates fiber surface extraction on tetrahedral meshes by organizing tetrahedra into an octree over the spatial domain, where each node stores a Range Bounding Box (RBB) representing the function's value range [S1]. It solves the problem of efficiently identifying which tetrahedra intersect a given edge of the Fiber Surface Control Polygon (FSCP) by reducing the query to a 2D intersection test between the FSCP edge and the node's RBB [S1]. Unlike the [Domain-based BVH with Range Bounding Boxes](2808-domain-based-bvh-with-range-bounding-boxes.md), which partitions the range space directly, this method partitions the spatial domain, resulting in more returned tetrahedra and higher memory usage but maintaining a standard spatial hierarchy [S1].

## How it works
**Inputs:**
* A tetrahedral mesh with a scalar function $f$ defined on it [S1].
* A Fiber Surface Control Polygon (FSCP) defined by a sequence of edges $e$ [S1].
* Parameters: $n_T$ (minimum tetrahedra per node threshold) and $\alpha$ (RBB size fraction threshold) [S1].

**Outputs:**
* A subset of tetrahedra that potentially intersect the FSCP edges, used for subsequent exact extraction [S1].

**Data Structures:**
* **Octree Node:**
    * `children`: Array of 8 child nodes (or null if leaf) [S1].
    * `rbb_min`: 2D vector $(min_u, min_v)$ representing the lower bounds of the function range [S1].
    * `rbb_max`: 2D vector $(max_u, max_v)$ representing the upper bounds of the function range [S1].
    * `tetrahedra`: List of tetrahedra indices (stored only at leaves or nodes below threshold $n_T$) [S1].
    * `is_leaf`: Boolean flag [S1].

**Construction (Off-line):**
1. Compute the octree of the domain $Dom_f$ in a top-to-bottom fashion by recursively dividing the domain into octants [S1].
2. For each node, compute its RBB by taking the RBBs of its children and computing the component-wise minimum and maximum:
   $$ RBB_{node}.min = \min_{c \in children} (RBB_c.min) $$
   $$ RBB_{node}.max = \max_{c \in children} (RBB_c.max) $$
3. Recursion termination criteria:
    * If the number of tetrahedra in the current node is less than $n_T$, compute the base level RBB from the vertices of these tetrahedra and mark as leaf [S1].
    * If the node's RBB size is smaller than a fraction $\alpha$ of the entire mesh's RBB, terminate recursion to prevent arbitrarily deep sub-trees [S1].

**Query (On-line):**
1. Start at the root node [S1].
2. For each FSCP edge $e$, perform a conservative intersection test between the 2D bounding box of $e$ and the node's RBB [S1].
3. If the RBB intersects or overlaps $e$, recursively visit all children [S1].
4. If the node is a leaf, return its stored tetrahedra for exact processing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, rbb_min, rbb_max, tetrahedra=None, children=None):
        self.rbb_min = rbb_min  # 2D vector (min_u, min_v)
        self.rbb_max = rbb_max  # 2D vector (max_u, max_v)
        self.tetrahedra = tetrahedra if tetrahedra else []
        self.children = children if children else [None] * 8
        self.is_leaf = len(self.children) == 0 or all(c is None for c in self.children)

    def intersects_rbb(self, edge_min, edge_max):
        # Conservative 2D AABB intersection test
        if self.rbb_max[0] < edge_min[0] or self.rbb_min[0] > edge_max[0]:
            return False
        if self.rbb_max[1] < edge_min[1] or self.rbb_min[1] > edge_max[1]:
            return False
        return True

def split_cells_into_octants(cells):
    # [G] Standard spatial partitioning: divides the bounding box of cells into 8 octants
    # and distributes cells into the corresponding octant lists.
    pass 

def build_octree(cells, n_T, alpha, global_rbb_area):
    if len(cells) < n_T:
        min_u = min(t.min_u for t in cells)
        min_v = min(t.min_v for t in cells)
        max_u = max(t.max_u for t in cells)
        max_v = max(t.max_v for t in cells)
        return OctreeNode((min_u, min_v), (max_u, max_v), cells)

    octants = split_cells_into_octants(cells)
    children = [build_octree(oct, n_T, alpha, global_rbb_area) for oct in octants if oct]

    min_u = min(c.rbb_min[0] for c in children)
    min_v = min(c.rbb_min[1] for c in children)
    max_u = max(c.rbb_max[0] for c in children)
    max_v = max(c.rbb_max[1] for c in children)

    current_rbb_area = (max_u - min_u) * (max_v - min_v)
    if current_rbb_area < alpha * global_rbb_area:
        return OctreeNode((min_u, min_v), (max_u, max_v), [])

    return OctreeNode((min_u, min_v), (max_u, max_v), [], children)

def query_octree(node, edge_min, edge_max, results):
    if node is None:
        return
    if not node.intersects_rbb(edge_min, edge_max):
        return
    if node.is_leaf:
        results.extend(node.tetrahedra)
        return
    for child in node.children:
        if child is not None:
            query_octree(child, edge_min, edge_max, results)
```

**Parameters:**
* $n_T$: Threshold for minimum number of tetrahedra per node. Default/typical value: 1, but set to 5 for 5-subdivided regular grids in experiments [S1].
* $\alpha$: Fraction of the entire mesh's RBB used as a termination criterion. Typical value: 0.001 offered the best trade-off in experiments [S1].

**Pitfalls:**
* The octree is not necessarily balanced, and sub-trees can be arbitrarily deep, leading to many line-bounding-box intersection tests [S1].
* For 5-subdivided regular grids, the minimum number of tets per octree leaf is 5 (one voxel), causing the RBB of a leaf to intersect a FSCP edge even if none of its tets are actually intersected (false positives) [S1].
* The method uses a conservative AABB test in the range instead of exact polygon-in-polygon tests, returning cells that do not intersect the fiber surface, which are then discarded by the extraction algorithm [S1].

## Subtopics

### [Domain-based BVH with Range Bounding Boxes](2808-domain-based-bvh-with-range-bounding-boxes.md)
This method accelerates fiber surface extraction on tetrahedral meshes by organizing tetrahedra into a Bounding Volume Hierarchy (BVH) over the 2D range space, where each node stores a Range Bounding Box (RBB) and a list of tetrahedra whose RBBs are contained within it. It solves the problem of efficiently identifying which tetrahedra intersect a given edge of the Fiber Surface Control Polygon (FSCP) by reducing the query to a 2D intersection test between the FSCP edge and the node's RBB. Unlike the domain-based octree, which partitions the spatial domain, the BVH partitions the range space directly, resulting in fewer returned tetrahedra, smaller memory requirements, and faster queries for the same dataset.

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources. For the EthaneDiol dataset, the octree used 649.736 MB memory [S1].
* **Performance:** On the EthaneDiol dataset, pre-processing took 2.362s, queried 35.260% of tetrahedra, and extraction took 0.311s [S1]. Average speedup over non-accelerated algorithm is 18x [S1].
* **Strengths:** Provides significant speedups, especially for small fiber surfaces. Interactive rates are reached [S1].
* **Limitations:** Conservative testing leads to false positives (more tetrahedra returned than BVH). Unbalanced trees can lead to deep recursion and many intersection tests [S1].

## Background
This method was introduced in the context of fast and exact fiber surface extraction for tetrahedral meshes [S1]. It extends the use of octrees for interval storage (common in isosurface extraction) to polygon-polygon intersection tests in the range space [S1].

## Sources
[S1] Fast and Exact Fiber Surfaces for Tetrahedral Meshes, https://hal.science/hal-01206120v2, fetched 2026-10-26
