# K-D Tree Subdivision

Also called: Binary Space Partitioning (BSP) Tree Construction, k-D Tree Volume Subdivision, k-d tree construction

## Overview
K-D Tree Subdivision partitions a 3D volume into subvolumes using a k-d tree structure with alternating binary subdivision of coordinate planes, enabling unambiguous front-to-back ordering for compositing [S3, S4, unofficial]. Unlike fixed viewpoint partitioning which minimizes overlap by slicing orthogonal to the view, k-d tree partitioning is view-independent and suitable for animation sequences where the viewpoint changes [S3, S4, unofficial]. It determines the front-to-back image compositing order hierarchically by recursive traversal, visiting the 'front' child before the 'back' child [S3, S4, unofficial].

## How it works
**Inputs:** A 3D volume grid of points (voxels) or an array of scattered data samples containing position $(x, y, z)$ and function value [S3, S4, unofficial][S6].
**Outputs:** A k-d tree structure defining subvolumes and a deterministic traversal order for front-to-back compositing or ray traversal [S3, S4, unofficial][S6].

**Data Structures:**
For grid volumes, the data is represented as a grid of points (voxels) [S3, S4, unofficial]. For point-based rendering, it stores scattered data points in an array [S6]. The k-d tree is a binary tree where every node represents a k-dimensional point [S2]. It performs a binary partition in one dimension at a time [S2]. Nodes can be stored with pointers or in a flat array [S4, unofficial][S6]. For array storage, the root is at index 1, and children of node $j$ are at $2j$ and $2j+1$ [S6].

**Steps:**
1. **Recursive Subdivision:** Start with the root node representing the bounding box of all samples [S6]. For a node at depth $i$, determine the split axis $d = i \pmod 3$ [S6]. Sort the vector $v$ of samples in the $x_d$ direction [S6]. Split $v$ into two halves, $v_1$ and $v_2$ [S6]. If $v$ is odd-sized, store a link to the midpoint and the pivot value in the current node [S6]. Recurse on $v_1$ and $v_2$ until the subvector length is 1 [S6]. Each leaf node contains exactly one sample [S6].
2. **BSP Construction Loop:** Select a dividing plane, partition the geometry into two sets with respect to the plane, form or add to the tree using the two newly created nodes, and recursively subdivide again or stop based on a heuristic [S5, unofficial].
3. **Boundary Replication:** When a volume is evenly subdivided, ray samples lying in the cut boundary region are lost because each voxel is located at a corner of the grid [S3, S4, unofficial]. To prevent this, replicate one layer of the boundary grid at each subvolume [S3, S4, unofficial]. For example, if splitting into Subvolume 1 and Subvolume 2 at layer $k$, Subvolume 1 includes layers $1$ to $k$, and Subvolume 2 includes layers $k$ to $n$, where layer $k$ is replicated in Subvolume 2 [S3, S4, unofficial].
4. **Traversal for Compositing/Raycasting:** Determine the front-to-back order by recursively traversing the k-d tree [S3, S4, unofficial]. Visit the 'front' child before the 'back' child [S3, S4, unofficial]. The definition of 'front' and 'back' depends on the view direction relative to the split plane [G]. For a split along axis $d$, if the view direction has a positive component along $d$, the child with higher coordinate values is 'front' [G].

**Formulas:**
- Tree height: $\lfloor \log_2(n + 1) \rfloor$ [S6].
- Worst-case number of nodes (when $n = 2^j$): $2n - 1$ [S6].
- Binary indexing operators: $a^0_d = a_d$, $a^j_d = (a^{j-1}_d) \ll 1$ (left shift), $a_j = (a_{j-1}) \gg 1$ (right shift) [S6].
- Father of node $b_d$ is $b_d \gg 1$ (right shift) [S6]. Children are $b_d \gg 1$ and $(b_d \gg 1) \oplus 1_d$ (XOR with 1) [S6].

**Parameters:**
- Alternating axis: $x, y, z$ repeating [S6].
- Leaf size: 1 sample [S6].

**Edge Cases and Pitfalls:**
- **Boundary Loss:** If boundary replication is not performed, black strips will appear in the composited image when the view vector is parallel to the cut plane [S3, S4, unofficial].
- **View Dependency:** The 'front' and 'back' children must be determined dynamically based on the current view direction during traversal [G].
- **Precision:** Floating-point pivot comparisons must handle degenerate cases where samples share identical coordinates along the split axis [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_kd_tree_ray(node, ray_o, ray_d, step, t_max, results):
    # Base case: leaf node
    if node.is_leaf:
        # Compute intersection distance with leaf bounding box
        t = compute_box_intersection(ray_o, ray_d, node.bbox)
        if 0.0 <= t <= t_max:
            results.append((t, node.sample_value))
        return

    # Recursive case: internal node
    axis = node.axis
    pivot = node.pivot
    
    # Compute distance to split plane
    if abs(ray_d[axis]) > 1e-9:
        t_split = (pivot - ray_o[axis]) / ray_d[axis]
    else:
        # Ray parallel to split plane
        t_split = float('inf') if ray_o[axis] > pivot else float('-inf')
        
    # Determine traversal order based on ray direction component
    if ray_d[axis] >= 0:
        front_child, back_child = node.right, node.left
    else:
        front_child, back_child = node.left, node.right
        
    # Traverse front child first (front-to-back order)
    traverse_kd_tree_ray(front_child, ray_o, ray_d, step, t_max, results)
    # Traverse back child
    traverse_kd_tree_ray(back_child, ray_o, ray_d, step, t_max, results)

def compute_box_intersection(o, d, bbox):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(d[i]) > 1e-9:
            t1 = (bbox.min[i] - o[i]) / d[i]
            t2 = (bbox.max[i] - o[i]) / d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if o[i] < bbox.min[i] or o[i] > bbox.max[i]:
                return -1.0
    return t_min if t_min >= 0.0 and t_min <= t_max else -1.0
```

## Subtopics

### Array-based kd-tree Construction
A data structure storing $n$ scattered data points in a 3D kd-tree to enable fast neighbor search, avoiding expensive Voronoi diagram computation for natural neighbors [S6]. It stores the tree in a single array where the root is at index 1, and children of node $j$ are at $2j$ and $2j+1$ [S6]. Binary indexing operators are used: $a^0_d = a_d$, $a^j_d = (a^{j-1}_d) \ll 1$ (left shift), $a_j = (a_{j-1}) \gg 1$ (right shift) [S6]. The father of node $b_d$ is $b_d \gg 1$ (right shift). Children are $b_d \gg 1$ and $(b_d \gg 1) \oplus 1_d$ (XOR with 1) [S6]. This method is chosen when fast neighbor search is required for point-based rendering [S6].

## Operating characteristics
- **Time Complexity:** Construction is $O(n \log n)$ due to sorting at each level [S6]. Traversal is $O(N)$ where $N$ is the number of nodes visited [G].
- **Memory Complexity:** $O(n)$ for storing samples and tree structure [S6].
- **Measured Performance:** Not given in the sources.
- **Strengths:** View-independent, suitable for animation [S3, S4, unofficial]. Hierarchical structure naturally supports parallel processing of sibling nodes during compositing [S3, S4, unofficial].
- **Limitations:** Requires boundary replication to avoid artifacts [S3, S4, unofficial]. Sorting at each level can be costly for large datasets [S6].
- **When to use:** When viewpoint is unknown or changes frequently (e.g., animation) [S3, S4, unofficial].
- **When not to use:** When a fixed orthographic viewpoint is guaranteed and minimal overlap is the primary optimization goal [S3, S4, unofficial].

## Background
The method was proposed to handle volume partitioning for distributed rendering where the viewpoint might change or be perspective [S3, S4, unofficial]. It builds on the concept of k-d trees for spatial partitioning [S3, S4, unofficial].

## Sources
[S1] A data distributed, parallel algorithm for ray-traced volume rendering, https://doi.org/10.1109/prs.1993.586080, fetched 2026-10-24
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S3] NASA Technical Reports Server (NTRS) 19940009248: A data distributed parallel algorithm for ray-traced volume rendering, https://archive.org/details/NASA_NTRS_Archive_19940009248, fetched 2026-10-26 (unofficial)
[S4] DTIC ADA270501: A Data Distributed Parallel Algorithm for Ray-Traced Volume Rendering, https://archive.org/details/DTIC_ADA270501, fetched 2026-10-26 (unofficial)
[S5] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
[S6] Direct Isosurface Extraction from Scattered Volume Data, https://doi.org/10.2312/vissym/eurovis06/099-106, fetched 2026-10-26
