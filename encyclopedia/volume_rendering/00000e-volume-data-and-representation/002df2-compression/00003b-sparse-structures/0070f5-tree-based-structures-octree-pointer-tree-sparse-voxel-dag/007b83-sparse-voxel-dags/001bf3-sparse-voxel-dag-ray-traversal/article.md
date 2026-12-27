# Sparse Voxel DAG Ray Traversal

Also called: Ray tracing a sparse voxel DAG, SVO DAG Ray Tracer

## Overview
A GPU-based ray traversal method for Sparse Voxel Directed Acyclic Graphs (SVDAGs) that efficiently computes visibility queries (shadows, ambient occlusion) and primary ray intersections [S1]. It builds on [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by leveraging the DAG's node sharing to reduce memory footprint while maintaining traversal speeds comparable to standard Sparse Voxel Octrees (SVOs) [S1][S2, unofficial]. Unlike standard SVO traversal, it simplifies the loop by omitting contour intersection tests and explicit distance maintenance, relying on the DAG's structure to handle identical subtrees without code complexity changes [S1].

## How it works
**Inputs:** A Sparse Voxel DAG representing geometry and a set of rays (primary, shadow, or ambient occlusion) [S1].
**Outputs:** Intersection points, visibility flags, or occlusion values [S1].

**Data Structures:**
The SVDAG node layout differs from standard SVOs to support compact pointer storage [S1].
* **Child Mask:** 4 bytes indicating which of the 8 octants are non-empty [S1].
* **Pointers:** Stored consecutively after the mask. Only pointers to non-empty children are stored, with each pointer being 4 bytes [S1].
* **Node Size:** Variable, dependent on the number of non-empty children [S1].

**Traversal Algorithm:**
The method uses a stack-based traversal similar to Laine and Karras [2010a], adapted for the DAG structure [S1].

1. **Initialization:** Push the root node and the ray origin onto the stack [G].
2. **Loop:** While the stack is not empty:
    a. Pop the current node and ray segment.
    b. **Leaf Check:** If the node mask is zero, it is a leaf; record the intersection or terminate the ray if the surface is opaque [G].
    c. **Mask Evaluation:** Read the 4-byte child mask [S1].
    d. **Child Traversal:** For each child bit set in the mask:
        i. Retrieve the corresponding pointer from the consecutive pointer array [S1].
        ii. Calculate the intersection of the ray with the child's bounding box (octant) [G].
        iii. If the ray intersects the child's box, push the child node and the clipped ray segment onto the stack [G].
3. **Termination:** The loop ends when all reachable nodes have been processed or the ray is fully occluded [G].

**Simplifications:**
* No intersection tests with contours are required [S1].
* Voxels are traversed in ray order, so maintaining the exact distance traveled along the ray is not necessary for basic visibility [S1].
* For primary ray intersection, the DAG provides the geometric hit point [S1]. Material information is retrieved by querying a separate, traditional SVO structure using the hit coordinates [S1].

**Beam Optimization (Primary Rays):**
* Rays are grouped into beams of size $8 \times 8$ pixels [S1].
* The traversal processes the beam as a unit to improve performance [S1].

**Soft Shadow Optimization:**
1. **Forward Beam:** Shoot a beam of four rays from the view-sample position to the area light [S1]. Find the conservative furthest distance where no geometry is intersected [S1]. Shorten all shadow rays by this distance [S1].
2. **Reverse Beam:** Trace the same beam rays in reverse (from light to view) to find the conservative interval where geometry *may* be intersected [S1]. This further refines the shadow ray length, improving traversal speed [S1].
3. **Early Termination:** If the entire beam has no intersection, no additional shadow rays are cast for those pixels [S1].

**Ambient Occlusion:**
* Approximated by casting rays over the hemisphere and averaging the occlusion of each ray [S1].
* The first-hit distance is mapped to a falloff function [S1].

**Formulas:**
* **Ray-Box Intersection (Slab Method):** For each axis $i \in \{x, y, z\}$, compute $t_1 = \frac{box_{min,i} - origin_i}{direction_i}$ and $t_2 = \frac{box_{max,i} - origin_i}{direction_i}$ [G]. Update $t_{enter} = \max(t_{enter}, \min(t_1, t_2))$ and $t_{exit} = \min(t_{exit}, \max(t_1, t_2))$ [G]. If $t_{enter} > t_{exit}$ or $t_{exit} < 0$, there is no intersection [G].
* **Octant Bounds:** Given parent bounds $[min_x, min_y, min_z, max_x, max_y, max_z]$ and octant index $k$, the midpoint is $m = \frac{min + max}{2}$ [G]. For bit $b$ of $k$, the child bound is $m$ if the bit is set, otherwise $min$ or $max$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_svdag(root_node, ray_origin, ray_direction):
    # Stack stores (node_ptr, ray_origin, ray_direction)
    stack = [(root_node, ray_origin, ray_direction)]
    hit_point = None
    
    while stack:
        node_ptr, origin, direction = stack.pop()
        
        # Leaf check: mask == 0 indicates a leaf node in SVO/SVDAG [G]
        if node_ptr.mask == 0:
            hit_point = compute_leaf_intersection(node_ptr, origin, direction)
            if hit_point is not None:
                return hit_point
            continue
            
        # Pointers are stored consecutively after the mask, compacted to non-empty children only [S1]
        pointers = node_ptr.pointers
        ptr_idx = 0
        
        for i in range(8):
            if (node_ptr.mask >> i) & 1:
                child_ptr = pointers[ptr_idx]
                ptr_idx += 1
                
                # Compute child octant bounds from parent bounds [G]
                child_bounds = compute_octant_bounds(i, node_ptr.bounds)
                
                # Ray-octant intersection
                t_hit = ray_box_intersect(origin, direction, child_bounds)
                
                if t_hit is not None:
                    stack.append((child_ptr, origin + direction * t_hit, direction))
                    
    return hit_point

def compute_octant_bounds(octant_index, parent_bounds):
    min_x, min_y, min_z, max_x, max_y, max_z = parent_bounds
    mid_x, mid_y, mid_z = (min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2
    # Standard bit packing: bit 0=x, bit 1=y, bit 2=z [G]
    x_min = mid_x if (octant_index & 1) else min_x
    x_max = max_x if (octant_index & 1) else mid_x
    y_min = mid_y if (octant_index & 2) else min_y
    y_max = max_y if (octant_index & 2) else mid_y
    z_min = mid_z if (octant_index & 4) else min_z
    z_max = max_z if (octant_index & 4) else mid_z
    return (x_min, y_min, z_min, x_max, y_max, z_max)

def ray_box_intersect(origin, direction, box_min, box_max):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    if t_max < 0:
        return None
    return t_min if t_min >= 0 else t_max

def compute_leaf_intersection(node_ptr, origin, direction):
    # Returns intersection point if leaf contains geometry, else None [G]
    # Implementation depends on leaf payload (e.g., triangle mesh or voxel density)
    return None
```

**Edge Cases & Pitfalls:**
* Zero direction components require axis-aligned slab checks to avoid division by zero [G].
* Boundary precision errors may cause missed intersections or gaps; using epsilon offsets or robust slab intersection is recommended [G].

## Subtopics

### [GPU Ray-tracing of SSVDAG](1361-gpu-ray-tracing-of-ssvdag.md)
A GPU raycasting algorithm for Symmetry-aware Sparse Voxel DAGs (SSVDAG) that extends standard SVDAG traversal to handle reflective transformations. It uses a multi-resolution Digital Differential Analyzer (DDA) with a full stack. The tracing routine is essentially unchanged from standard SVDAG tracing, with less than 15% overhead to handle tagged pointers that encode symmetry transformations. It is used for primary ray tracing and hard shadow ray tracing directly in the SSVDAG structure.

## Operating characteristics
* **Performance:** Traversal speed is comparable to standard SVOs. The overhead for SSVDAG tracing is less than 15% compared to standard SVO/SVDAG tracing [S2, unofficial].
* **Memory:** The DAG structure significantly reduces memory usage compared to SVOs by sharing identical subtrees. For example, a scene with 100 billion voxels can be stored in ~575 MB with SSVDAG, compared to 31.1 GB for an SVO [S2, unofficial].
* **Strengths:** High compression ratio for scenes with repetitive geometry or symmetry; efficient visibility queries; suitable for GPU rendering with limited memory budgets [S1][S2, unofficial].
* **Limitations:** Requires a separate structure for material information if not embedded in the DAG; construction of the DAG (especially SSVDAG with symmetry) can be complex [S1][S2, unofficial].
* **When to use:** When memory bandwidth is a bottleneck and the scene contains significant repetitive geometry or symmetry [S1][S2, unofficial].

## Background
The method was introduced by Kämpe et al. in "High resolution sparse voxel DAGs" (2014) [S1]. It builds on the concept of Sparse Voxel Octrees (SVOs) [Laine and Karras 2010a] and extends it by merging identical subtrees into a Directed Acyclic Graph (DAG) to reduce memory footprint [S1]. The SSVDAG variant was later introduced by Jaspe Villanueva et al. (2017) to incorporate symmetry-aware compression [S2, unofficial].

## Sources
[S1] High resolution sparse voxel DAGs, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S2] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
