# Octree Balance Subdivision


## Overview
Octree Balance Subdivision is the core refinement step in adaptive octree construction that splits a parent node into eight children while dynamically classifying each child based on implicit function evaluation [S1, unofficial]. It differs from uniform subdivision by determining child cell types (Empty, Full, or Leaf) through corner sign checks, and from constrained refinement by explicitly managing tree navigation to prevent orphaned children and maintain structural integrity [S1, unofficial].

## How it works
**Inputs:**
- Parent octree node (Branch or Leaf) [S1, unofficial].
- Parent bounding box defined by `bbox_min` and `bbox_max` [S1, unofficial].
- Current octree depth `d` [S1, unofficial].
- Scalar field function `func` returning `(values, gradients)` at query points [S1, unofficial].
- Isosurface value `iso_value` [S1, unofficial].
- Minimum and maximum octree depths `min_depth` and `max_depth` [S1, unofficial].

**Outputs:**
- Eight child nodes (Branch or Leaf) replacing the parent [S1, unofficial].
- Updated octree structure with the new children attached [S1, unofficial].

**Data Structures:**
- `LeafData`: Struct containing `corner_values` (array of 8 floats), `corner_gradients` (array of 8 vectors, optional), `iso_value` (float), and `cell_type` (enum: Empty, Full, Leaf) [S1, unofficial].
- `OctreeNode`: Struct containing `is_branch` (boolean), `children` (vector of 8 pointers, valid only if `is_branch` is true), `bbox_min` and `bbox_max` (bounding box), and `depth` (integer) [S1, unofficial].

**Steps:**
1. Compute child grid coordinates `(cx, cy, cz)` for each of the 8 octants by adding `child_scale` to the parent grid coordinates if the corresponding octant bit is set [S1, unofficial].
2. Compute child corner grid positions `(gx, gy, gz)` by adding `child_scale` to the child cell's base coordinates if the corresponding corner bit is set [S1, unofficial].
3. Retrieve the scalar value and gradient for each corner from an evaluation cache; if any gradient is missing, set a flag `has_grads` to false [S1, unofficial].
4. Construct a `LeafData` object with the 8 corner values and `iso_value`; if `has_grads` is true, attach the 8 corner gradients to the leaf [S1, unofficial].
5. Determine the child cell type: if the leaf has a sign change, classify as `Leaf`; if the corner mask is 0, classify as `Empty`; otherwise, classify as `Full` [S1, unofficial].
6. Compute the path to the current cell in the octree structure and navigate to it; if it is already a `Branch`, return immediately to avoid orphaning existing children [S1, unofficial].
7. Push the new child cells array to the octree's children vector and update the current cell to be a `Branch` pointing to this new index, which prevents use-after-free bugs caused by vector reallocation invalidating pointers [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class LeafData:
    corner_values: List[float]
    corner_gradients: Optional[List[Tuple[float, float, float]]]
    iso_value: float
    cell_type: str

@dataclass
class OctreeNode:
    is_branch: bool
    children: List['OctreeNode']
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    depth: int
    leaf_data: Optional[LeafData] = None

def compute_gradient_fd(func, pos, fd_step):
    """[G] Standard central finite difference for gradient estimation."""
    grad = np.zeros(3)
    for axis in range(3):
        pos_p = list(pos)
        pos_m = list(pos)
        pos_p[axis] += fd_step
        pos_m[axis] -= fd_step
        val_p, _ = func(np.array(pos_p))
        val_m, _ = func(np.array(pos_m))
        grad[axis] = (val_p - val_m) / (2.0 * fd_step)
    return tuple(grad)

def determine_cell_type(corner_values, iso_value):
    """[G] Standard implicit function classification based on corner signs."""
    mask = 0
    for j in range(8):
        if (corner_values[j] - iso_value) < 0:
            mask |= (1 << j)
    if mask == 0:
        return "Empty"
    elif mask == 255:
        return "Full"
    else:
        return "Leaf"

def octree_balance_subdivision(parent_node, func, iso_value, min_depth, max_depth, fd_step):
    """Subdivide a parent octree node into 8 children based on implicit function evaluation."""
    child_scale = tuple((parent_node.bbox_max[i] - parent_node.bbox_min[i]) / 2.0 for i in range(3))
    children = []
    
    for i in range(8):
        # Step 1 & 2: Compute child bounding box and corner positions
        child_bbox_min = list(parent_node.bbox_min)
        child_bbox_max = list(parent_node.bbox_min)
        for axis in range(3):
            if (i >> axis) & 1:
                child_bbox_min[axis] += child_scale[axis]
                child_bbox_max[axis] += child_scale[axis]
            else:
                child_bbox_max[axis] += child_scale[axis]
        
        corner_positions = []
        for corner_bit in range(8):
            pos = list(parent_node.bbox_min)
            for axis in range(3):
                if (corner_bit >> axis) & 1:
                    pos[axis] += child_scale[axis]
            corner_positions.append(tuple(pos))
        
        # Step 3: Evaluate scalar field and gradients
        corner_values = []
        corner_gradients = []
        has_grads = True
        for pos in corner_positions:
            val, grad = func(pos)
            corner_values.append(val)
            if grad is None:
                has_grads = False
                grad = compute_gradient_fd(func, pos, fd_step)
            corner_gradients.append(grad)
        
        # Step 4: Construct LeafData
        leaf_data = LeafData(
            corner_values=corner_values,
            corner_gradients=corner_gradients if has_grads else None,
            iso_value=iso_value,
            cell_type=determine_cell_type(corner_values, iso_value)
        )
        
        # Step 5: Determine cell type and create child node
        cell_type = leaf_data.cell_type
        child_node = OctreeNode(
            is_branch=(cell_type == "Full" and parent_node.depth + 1 < max_depth),
            children=[],
            bbox_min=tuple(child_bbox_min),
            bbox_max=tuple(child_bbox_max),
            depth=parent_node.depth + 1,
            leaf_data=leaf_data if cell_type != "Full" else None
        )
        children.append(child_node)
    
    # Step 6 & 7: Navigate and update tree structure
    if parent_node.is_branch:
        return
    
    parent_node.is_branch = True
    parent_node.children = children
```

## Subtopics

### [Octree Subdivision](4029-octree-subdivision.md)
Octree Subdivision splits a parent octree node into eight equal-sized child nodes by halving its bounding box along each axis. It redistributes existing surfels or voxel data to the new children. This is the fundamental geometric operation used within Octree Balance Subdivision to create the child nodes before their types are determined.

### [Graph-based Load Balancing for Parallel Subdivision](8380-graph-based-load-balancing-for-parallel-subdivision.md)
This method balances parallel workloads for isosurface extraction by distributing volumetric blocks such that each process holds an equal number of active cells for any isovalue. It differs from spatial-only partitioning by analyzing the distribution of active cells across isovalue thresholds, ensuring uniform computational load across parallel processes regardless of the specific isosurface threshold. It can be applied after Octree Balance Subdivision to distribute the resulting octree across multiple processors.

### Local Refinement and Manifold Verification
Algorithm to solve non-manifold configurations caused by local application of subdivision rules [S2]. It extracts information about ∂V shape in face-adjacent cells over faces of compact cells and recursively refines them if complex faces or edges are detected [S2]. The procedure executes as follows: 1. For every compact cell c, get adjacent cells at the same octree level [S2]. 2. For every adjacent cell through a face f, extract all leaf cells S face-adjacent with c [S2]. 3. Build a quadtree with faces of cells in S adjacent to c [S2]. 4. The quadtree contains F(x,y,z) values at vertices and represents the intersection between V and f [S2]. 5. Apply complex face and complex edge tests [S2]. 6. If a face is complex, divide the adjacent compact cell and add its sub-cells to the compact cells list [S2]. The test is recursively repeated until all compact cells having complex faces or edges have been eliminated by subdivision [S2]. Unlike Westermann et al. [19] who limit fixing to neighboring cells with at most one level of difference, this approach has no such limitation and is guided by topological complexity [S2].

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of leaf nodes, assuming constant-time evaluation of the implicit function [S1, unofficial].
- **Memory Complexity:** O(N) for storing the octree nodes [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Ensures manifold connectivity and avoids cracks in the extracted isosurface [S2]. Efficiently adapts to geometric features through dynamic cell classification [S1, unofficial].
- **Limitations:** Requires careful handling of topological complexity, which may trigger recursive refinement and increase computational cost [S2].
- **When to use:** When extracting isosurfaces from implicit functions with varying levels of detail and when manifold connectivity is critical [S1, unofficial].
- **When not to use:** When uniform resolution is sufficient or when the implicit function is too expensive to evaluate at many points [S1, unofficial].

## Background
Octree Balance Subdivision is a key component of adaptive octree construction algorithms for volume rendering and isosurface extraction [S1, unofficial]. It was developed to address the challenges of efficiently representing complex 3D data with varying levels of detail while maintaining topological correctness [S1, unofficial]. The method is widely used in modern isosurface extraction techniques, such as Manifold Dual Contouring, to generate high-quality meshes from implicit functions [S1, unofficial]. Local refinement extensions address non-manifold configurations that arise from local subdivision rules by analyzing topological complexity across face-adjacent cells [S2].

## Sources
[S1] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S2] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29
