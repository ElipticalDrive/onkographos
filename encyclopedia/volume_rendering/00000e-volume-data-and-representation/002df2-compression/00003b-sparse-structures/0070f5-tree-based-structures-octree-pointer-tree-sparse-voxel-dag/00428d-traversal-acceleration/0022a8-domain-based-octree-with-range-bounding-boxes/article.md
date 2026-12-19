# Domain-based Octree with Range Bounding Boxes

Also called: Domain-Based Acceleration (Octree), Domain-based acceleration data-structure (Octree), Octree Acceleration, Range Bounding Box (RBB) Octree

## Overview
This method accelerates the identification of tetrahedra intersecting a Fiber Surface Control Polygon (FSCP) edge in tetrahedral mesh volume rendering by organizing the spatial domain into an octree where each node stores a Range Bounding Box (RBB) [S1]. Unlike methods that partition the range space directly (such as the Domain-based BVH with Range Bounding Boxes), this approach partitions the 3D domain, using conservative AABB tests in the range to filter out tetrahedra that cannot intersect the query edge [S1]. It solves the problem of expensive polygon-polygon intersection tests by replacing them with faster line-AABB intersection tests, accepting false positives that are later discarded by the extraction algorithm [S1].

## How it works
**Inputs:**
- A tetrahedral mesh with a scalar function $f$ defined on it [S1].
- A Fiber Surface Control Polygon (FSCP), defined as a sequence of 2D points forming edges $e$ [S1].
- Construction parameters: $n_T$ (minimum tetrahedra per node threshold) and $\alpha$ (RBB size fraction threshold) [S1].

**Outputs:**
- An octree data structure [S1].
- For each FSCP edge $e$, a list of candidate tetrahedra that intersect or potentially intersect $e$ [S1].

**Data Structures:**
- **Octree Node:**
  - `children`: Array of 8 pointers to child nodes (or `None` if leaf) [S1].
  - `rbb_min`: Scalar representing the minimum bound of the function range for this node [S1].
  - `rbb_max`: Scalar representing the maximum bound of the function range for this node [S1].
  - `tetrahedra`: List of tetrahedra indices (only present if the node is a leaf or below threshold $n_T$) [S1].

**Algorithm Steps:**

1. **Off-line Construction:**
   1. Compute the global RBB of the entire mesh: $RBB_{global} = [\min(f(v)), \max(f(v))]$ for all vertices $v$ [S1].
   2. Recursively subdivide the spatial domain into octants starting from the root [S1].
   3. For each node $N$:
      a. If $N$ is a leaf or the number of tetrahedra $T_N$ in the spatial region of $N$ is $\le n_T$:
         i. Compute the RBB for $N$ by taking the min/max of $f(v)$ for all vertices $v$ of the tetrahedra in $T_N$ [S1].
         ii. Store the list of tetrahedra $T_N$ in $N$ [S1].
         iii. Terminate recursion for this branch [S1].
      b. If $T_N > n_T$:
         i. Check termination criterion: If the height of the current RBB (or a representative dimension) is smaller than $\alpha \times$ the corresponding dimension of $RBB_{global}$, terminate recursion and compute RBB from vertices as in step 3.a [S1].
         ii. Otherwise, split $N$ into 8 children [S1].
         iii. For each child $C$, compute its RBB by aggregating the RBBs of its own children (if they exist) or its tetrahedra. Specifically, $RBB_C.min = \min_{c \in children(C)} c.RBB.min$ and $RBB_C.max = \max_{c \in children(C)} c.RBB.max$ [S1].
   4. Note: The octree is not necessarily balanced [S1].

2. **On-line Query (for a single FSCP edge $e$):**
   1. Start at the root node $R$ [S1].
   2. Perform a recursive traversal:
      a. Let $e$ be the line segment in 2D range space defined by the FSCP edge endpoints [S1].
      b. Let $RBB_N$ be the Range Bounding Box of the current node $N$ [S1].
      c. Test for intersection between the line segment $e$ and the AABB $RBB_N$ [S1].
         i. If they do **not** intersect, discard node $N$ and all its descendants [S1].
         ii. If they **do** intersect (conservative test):
             - If $N$ is a leaf (or contains tetrahedra list): Add all tetrahedra in $N$ to the candidate list [S1].
             - If $N$ is internal: Recursively visit all 8 children [S1].
   3. Return the candidate list of tetrahedra [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_rbb_from_tets(tetrahedra, scalar_values):
    """Compute min/max range of scalar values for a list of tetrahedra."""
    min_val = float('inf')
    max_val = float('-inf')
    for tet in tetrahedra:
        for v_idx in tet.vertices:
            val = scalar_values[v_idx]
            if val < min_val: min_val = val
            if val > max_val: max_val = val
    return min_val, max_val

def subdivide_bbox_3d(bbox):
    """Subdivide a 3D axis-aligned bounding box into 8 octants."""
    x0, y0, z0 = bbox[0]
    x1, y1, z1 = bbox[1]
    xm, ym, zm = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
    octants = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                new_min = (x0 + dx*(xm-x0), y0 + dy*(ym-y0), z0 + dz*(zm-z0))
                new_max = (xm + dx*(x1-xm), ym + dy*(y1-ym), zm + dz*(z1-zm))
                octants.append((new_min, new_max))
    return octants

def tet_in_octant(tet, octant):
    """Conservative check: if any vertex is inside the octant."""
    for v in tet.vertices:
        if (octant[0][0] <= v.x <= octant[1][0] and
            octant[0][1] <= v.y <= octant[1][1] and
            octant[0][2] <= v.z <= octant[1][2]):
            return True
    return False

def build_octree(tetrahedra, domain_bbox, nT, alpha, global_rbb, scalar_values):
    """Recursively build the domain-based octree."""
    rbb_min, rbb_max = compute_rbb_from_tets(tetrahedra, scalar_values)
    
    # Termination criterion based on RBB size
    global_range = global_rbb[1] - global_rbb[0]
    is_too_small = (global_range > 0) and ((rbb_max - rbb_min) < alpha * global_range)
    
    if len(tetrahedra) <= nT or is_too_small:
        return {'children': None, 'rbb_min': rbb_min, 'rbb_max': rbb_max, 'tetrahedra': tetrahedra}
    
    children = []
    octants = subdivide_bbox_3d(domain_bbox)
    for octant in octants:
        child_tets = [t for t in tetrahedra if tet_in_octant(t, octant)]
        if child_tets:
            child_node = build_octree(child_tets, octant, nT, alpha, global_rbb, scalar_values)
            children.append(child_node)
        else:
            children.append(None)
            
    # Aggregate RBB from children as per source
    child_rbb_mins = [c['rbb_min'] for c in children if c is not None]
    child_rbb_maxs = [c['rbb_max'] for c in children if c is not None]
    if child_rbb_mins:
        rbb_min = min(child_rbb_mins)
        rbb_max = max(child_rbb_maxs)
        
    return {'children': children, 'rbb_min': rbb_min, 'rbb_max': rbb_max, 'tetrahedra': None}

def query_octree(node, edge_start, edge_end):
    """Recursively query the octree for tetrahedra intersecting the FSCP edge."""
    candidates = []
    
    # Check intersection between edge and node's RBB interval
    if not line_segment_interval_intersect(edge_start, edge_end, node['rbb_min'], node['rbb_max']):
        return candidates
    
    if node['tetrahedra'] is not None:
        candidates.extend(node['tetrahedra'])
        return candidates
        
    if node['children'] is not None:
        for child in node['children']:
            if child is not None:
                candidates.extend(query_octree(child, edge_start, edge_end))
                
    return candidates

def line_segment_interval_intersect(p1, p2, interval_min, interval_max):
    """Check if line segment p1-p2 intersects 1D interval [interval_min, interval_max]."""
    if p1 == p2:
        return interval_min <= p1 <= interval_max
    t1 = (interval_min - p1) / (p2 - p1)
    t2 = (interval_max - p1) / (p2 - p1)
    if t1 > t2: t1, t2 = t2, t1
    return max(0.0, t1) <= min(1.0, t2)
```

**Parameters:**
- $n_T$: Threshold for the minimum number of tetrahedra per node. If the number of tetrahedra in a node's spatial region is $\le n_T$, the node becomes a leaf and stores the tetrahedra. Default/typical value: 1, but set to 5 for 5-subdivided regular grids in experiments [S1].
- $\alpha$: Fraction of the entire mesh's RBB used as a termination criterion for octree depth. If a node's RBB dimension is smaller than $\alpha$ times the corresponding global RBB dimension, recursion stops. Typical value: 0.001 offered the best trade-off in experiments [S1].

**Edge Cases and Pitfalls:**
- The octree is not necessarily balanced, and sub-trees can be arbitrarily deep, leading to many line-bounding-box intersection tests during query [S1].
- For 5-subdivided regular grids, the minimum number of tets per octree leaf is 5 (one voxel), causing the RBB of a leaf to intersect a FSCP edge even if none of its tets are actually intersected (false positives) [S1].
- The method uses a conservative AABB test in the range, which may return tetrahedra that do not actually intersect the fiber surface. These are discarded by the subsequent extraction algorithm [S1].

## Subtopics

### [Domain-based BVH with Range Bounding Boxes](2808-domain-based-bvh-with-range-bounding-boxes.md)
This method accelerates fiber surface extraction on tetrahedral meshes by organizing tetrahedra into a Bounding Volume Hierarchy (BVH) over the 2D range space, where each node stores a Range Bounding Box (RBB) and a list of tetrahedra whose RBBs are contained within it. It solves the problem of efficiently identifying which tetrahedra intersect a given edge of the Fiber Surface Control Polygon (FSCP) by reducing the query to a 2D intersection test between the FSCP edge and the node's RBB. Unlike the domain-based octree, which partitions the spatial domain, the BVH partitions the range space directly, resulting in fewer returned tetrahedra, smaller memory requirements, and faster queries for the same dataset.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** The octree stores RBBs for each node. Memory usage depends on the depth and balance of the tree. For the EthaneDiol dataset, the octree used 649.736 MB [S1].
- **Measured Performance:** On the EthaneDiol dataset, the octree (with $\alpha=0.001$) took 2.362s for pre-processing and 0.311s for extraction, querying 35.260% of tetrahedra [S1]. It provided an average speedup of 18x over the non-accelerated algorithm [S1].
- **Strengths:** Reduces the number of expensive polygon-polygon intersection tests to cheaper line-AABB tests. Interactive rates are achieved [S1].
- **Limitations:** Conservative nature leads to false positives. Unbalanced trees can lead to deep recursion and many intersection tests [S1].
- **When to use:** When the FSCP is complex and intersects many tetrahedra, but exact polygon tests are too slow. When memory allows for storing the octree structure [S1].
- **When not to use:** When the range distribution is highly clustered, leading to deep unbalanced trees, or when exact intersection is required without post-filtering [S1].

## Background
The method was introduced in the context of fast and exact fiber surface extraction for tetrahedral meshes [S1]. It extends the use of octrees, traditionally used for storing scalar function intervals (e.g., for isosurface extraction), to store range bounding boxes for polygon-polygon intersection filtering [S1]. The work builds on prior acceleration structures for volume rendering and mesh processing [S1].

## Sources
[S1] Fast and Exact Fiber Surfaces for Tetrahedral Meshes, https://hal.science/hal-01206120v2, fetched 2026-10-26
