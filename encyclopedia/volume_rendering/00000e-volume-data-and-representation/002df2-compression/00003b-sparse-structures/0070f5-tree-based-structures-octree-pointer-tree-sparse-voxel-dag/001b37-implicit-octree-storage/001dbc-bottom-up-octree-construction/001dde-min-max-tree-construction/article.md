# Min/Max Tree Construction

Also called: Acceleration Structure Build, Extrema Tree, GPU Min/Max Tree Construction, GPU Pre-processing, Min/Max Cell Construction, Min/Max Octree Construction, Quasi-interpolation Prefiltering

## Overview
Min/Max Tree Construction builds an acceleration structure embedded within an octree to accelerate volume rendering and isosurface extraction by enabling early rejection of nodes whose scalar value ranges do not contain the target isovalue [S1][S3, unofficial][S6, unofficial]. It adds approximately 22% memory overhead to the compressed octree data [S3, unofficial].

## How it works
**Inputs:** A scalar volume dataset (3D array) and an octree structure built via bottom-up consolidation (see [Bottom-up Octree Construction](1590-bottom-up-octree-construction.md)) [S3, unofficial].
**Outputs:** An octree where interior nodes store minimum and maximum scalar values of their children, enabling traversal pruning [S1].

**Data Structures:**
The min/max tree is stored within the existing octree nodes [S3, unofficial].
- **Leaf Nodes:** Do not store min/max pairs explicitly to save space. Instead, extrema are computed on-the-fly from voxel data during traversal or at the "cap" level [S3, unofficial].
- **Interior Nodes:** Store a `min` and `max` value (typically 32-bit floats or integers, matching the scalar precision) for each node [S3, unofficial].
- **Cap Nodes:** The immediate parents of the finest-level voxels. These nodes store min/max pairs derived from the 8 constituent voxels and their forward neighbors [S3, unofficial].

**Algorithm Steps:**
1. **Identify Cap Nodes:** Determine the maximum depth $d_{max}$ of the octree. The min/max tree storage begins at depth $d_{max} - 1$ (the cap nodes) [S3, unofficial]. Storing pairs at the finest leaf level is omitted because it would increase storage by over 3x [S3, unofficial].
2. **Compute Leaf Extrema (Cap Nodes):** For each cap node, compute the minimum and maximum scalar values of the cell it represents [S3, unofficial].
    - A cell is defined by 8 voxels at the finest resolution [S6, unofficial].
    - To account for the cell's boundaries, the computation must include "forward neighbors" in the positive X, Y, and Z dimensions [S3, unofficial].
    - For static resolution, this involves 27 voxel values (the 8 cell voxels plus their neighbors) [S6, unofficial].
    - For multiresolution octrees, neighbors may exist at different depths; the algorithm must include forward neighbors at each depth of the octree to handle cells of any power-of-two width [S3, unofficial].
3. **Recursive Bottom-Up Propagation:** For each interior node at depth $d < d_{max} - 1$:
    - Retrieve the min/max pairs from its 8 children [S3, unofficial].
    - Compute the node's min as the minimum of its children's mins [S1].
    - Compute the node's max as the maximum of its children's maxs [S1].
    - $min(node) = \min_{i=0..7}(min(child_i))$ [S3, unofficial].
    - $max(node) = \max_{i=0..7}(max(child_i))$ [S3, unofficial].
4. **Store Values:** Write the computed min/max pairs into the interior nodes [S3, unofficial]. Scalar values for cap nodes are retrieved from the original data only once during this phase; subsequent parent nodes are computed solely from children values [S3, unofficial].
5. **Consolidation Integration:** When child voxels consolidate into a parent during the octree build, the corresponding child nodes are removed, and the parent's min/max is updated based on the remaining children [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_min_max_tree(octree_nodes, max_depth, original_data):
    """
    Computes min/max pairs for all interior nodes of an octree.
    octree_nodes: List of node objects, each with attributes: depth, children, min, max, is_leaf.
    max_depth: The maximum depth of the octree (finest level).
    original_data: The raw 3D scalar array.
    """
    # Start from cap nodes (parents of finest voxels)
    start_depth = max_depth - 1
    
    # 1. Compute extrema for cap nodes
    for node in octree_nodes:
        if node.depth == start_depth:
            # Get the 8 voxels constituting this cell
            voxels = node.get_constituent_voxels()
            
            # Get forward neighbors in positive X, Y, Z directions
            neighbors = node.get_forward_neighbors()
            
            # Combine voxels and neighbors to find global min/max for this cell
            all_values = voxels + neighbors
            
            # Compute min and max
            node.min = min(all_values)
            node.max = max(all_values)

    # 2. Recursively compute for interior nodes up to root
    for depth in range(start_depth - 1, -1, -1):
        for node in octree_nodes:
            if node.depth == depth:
                children = node.get_children()
                
                # Initialize with extreme values
                current_min = float('inf')
                current_max = float('-inf')
                
                for child in children:
                    if child.min < current_min:
                        current_min = child.min
                    if child.max > current_max:
                        current_max = child.max
                
                node.min = current_min
                node.max = current_max

    return octree_nodes
```

**Parameters:**
- $d_{max}$: Maximum depth of the octree [S3, unofficial].
- Scalar Precision: Typically 32-bit float or integer, matching the source data [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Storage Overhead:** Storing min/max pairs for every scalar voxel increases storage by >3x. The solution is to omit leaf storage and start at $d_{max}-1$ [S3, unofficial].
- **Multiresolution Looseness:** In multiresolution octrees, the min/max bounds are looser than in static-resolution data because neighbors at coarser resolutions are included. This may reduce pruning efficiency slightly but is negligible in practice [S3, unofficial].
- **Neighbor Finding:** Computing leaf extrema requires efficient neighbor-finding, especially for multiresolution data where neighbors may be at different depths [S3, unofficial].

## Subtopics

### [AMR-KDTree Leaf Filtering](2732-amr-kdtree-leaf-filtering.md)
AMR-KDTree Leaf Filtering is a traversal optimization for Adaptive Mesh Refinement (AMR) volume rendering that accelerates isosurface extraction by pruning leaf nodes of an AMR-KDTree based on scalar value ranges. It builds on [Min/Max Tree Construction](1623-min-max-tree-construction.md) by applying the filtering specifically to the leaf nodes of the AMR-KDTree structure, which represent regions where all cells originate from the same brick.

### [Implicit Min/Max KD-Trees](8719-implicit-min-max-kd-trees.md)
Implicit Min/Max KD-Trees are a memory-efficient acceleration structure for coherent iso-surface ray tracing that stores min/max scalar values in a balanced binary kd-tree to enable early subtree culling. The structure is built by recursively splitting the volume at cell boundaries closest to the center in the largest dimension, ensuring a one-to-one mapping between volume cells and kd-tree voxels.

### Min-Max Grid Preprocessing
Min-Max Grid Preprocessing is a preprocessing step to compute minimum and maximum data values for each block, stored as a 2-channel volume texture [S4]. This allows occupancy determination with a single texture lookup during the occlusion culling pass where proxy geometry for occupied regions is determined [S4]. It could be recomputed for smaller volumes on the fly, e.g., when streaming time-varying data sets [S4].

### Min/Max Octree Acceleration
Min/Max Octree Acceleration is an acceleration structure for volume rendering encoding intensity values with non-zero transparency contributions, effectively encoding a single level of a min/max octree [S5, abstract only, unofficial]. It differs from standard min/max octree implementations by encoding only a single level [S5, abstract only, unofficial]. Alternatively, the structure can be an octree of binary values encoding node occupancy, as employed by Levoy [S5, abstract only, unofficial].

### Multiresolution Min/Max Tree Computation
Multiresolution Min/Max Tree Computation is a method to compute bounding min/max pairs for multiresolution voxels, accounting for neighbors at different depths and coarser resolutions to create a looser but accurate acceleration structure [S3, unofficial]. For static-resolution data, it computes min/max pairs for the immediate parents of finest voxels (cap nodes), reflecting the min/max of 8 scalar vertices constituting the cell [S3, unofficial]. For multiresolution leaf nodes, it computes the min/max of its cell, accounting for values of neighbors in the positive X and Y dimensions, including forward-neighbors at each depth of the octree to handle cells of any power-of-two width [S3, unofficial].

### View-Dependent Frustum Culling with Shearing Transformation
View-Dependent Frustum Culling with Shearing Transformation is an extension of the min-max octree technique by Livnat and Hansen using a shearing transformation visibility test for view-dependent frustum culling [S3, unofficial].

### Min/Max Tree Acceleration
Min/Max Tree Acceleration is a technique using an octree built from min/max values of voxel groups to accelerate isosurface extraction by pruning nodes where the isovalue does not fall within the range [S6, unofficial]. It traverses the octree from top-down, examining nodes only when the desired isovalue falls between the minimum and maximum values stored in the node [S6, unofficial]. Voxels are grouped into eights at the maximum depth level, and the min/max tree is built by examining 27 voxels: the original voxels and their neighbors constituting the far boundaries of the cells [S6, unofficial].

### Granular Resolution Octrees
Granular Resolution Octrees use a 3-level min-max octree stored within each brick (32x32x32) to determine transparent regions within a single brick [S7]. Nodes have states: opaque, transparent, or inhomogeneous [S7]. Level 0 has 8 nodes, Level 1 has 64 nodes, and Level 2 has 512 nodes [S7]. Each node stores min/max value pairs [S7]. Level 2 nodes store state in 1 bit [S7]. Level 1 nodes determine state by testing 1 byte containing all bits of its 8 children [S7]. Level 0 nodes explicitly store state in 2 bits per node (3 states) [S7]. Additional memory for Level 0 state is 2 bytes per brick [S7]. When classification changes, the octree is recursively evaluated by a summed area table for all bricks [S7].

## Operating characteristics
**Time Complexity:** The construction is $O(N)$ where $N$ is the number of octree nodes, as each node is visited once to compute its min/max from its children [S3, unofficial]. GPU pre-processing (OpenCL kernels) provides significant speedups: quasi-interpolation prefiltering up to ≈19-fold (e.g., MRI-Head: 17.2x) and min/max cell construction up to ≈26-fold (e.g., MRI-Head: 26.9x) compared to CPU [S2]. The gain is roughly proportional to the size of the dataset [S2].

**Memory Complexity:** The min/max tree adds approximately 22% additional memory footprint on top of raw scalar octree-compressed data [S3, unofficial]. This is calculated as one min/max pair for 8 voxels (at cap level) plus pairs for other interior nodes. Storing pairs for every scalar voxel would demand over three times the storage of the raw octree data [S3, unofficial].

**Performance:** The octree with min/max tree yields 3:1 or 4:1 lossless compression ratios [S3, unofficial]. It occupies an order of magnitude less memory footprint than a comparable kd-tree or hierarchical grid method [S3, unofficial]. The acceleration structure allows rejecting children without traversal, sparing cache misses [S3, unofficial].

**Strengths:** Significant reduction in traversal cost for isosurface extraction and ray casting; compact storage compared to alternative acceleration structures; effective pruning of empty or irrelevant regions [S3, unofficial].

**Limitations:** Additional memory overhead (22%); looser bounds in multiresolution settings may reduce pruning efficiency slightly; requires efficient neighbor-finding for leaf node computation [S3, unofficial].

## Background
The min/max tree was proposed by Wilhelms and Van Gelder as an acceleration structure embedded in a branch-on-need octree for trivially ignoring empty regions of a volume [S3, unofficial]. It was the first application of a min/max tree for acceleration in volume rendering [S6, unofficial]. Livnat et al. refined the interval tree concept in creating a span space tree [S3, unofficial]. Livnat and Hansen extended the technique with view-dependent frustum culling using a shearing transformation visibility test [S3, unofficial]. Westermann et al. implemented adaptive marching cubes on multiresolution octree data using this structure [S3, unofficial]. Pesco et al. proposed an occlusion test for the implicit itself, further reducing the cost of isosurface extraction at render-time [S3, unofficial]. The technique enables interactive rendering of data up to $512^3$ resolution [S3, unofficial].

## Sources
[S1] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://pdfs.semanticscholar.org/aef9/6e0dd17920d0c70cbf0dd43f494cab1c0bcc.pdf, fetched 2026-10-28
[S2] GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
[S3] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S4] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S5] Fast volume rendering using a shear-warp factorisation ... - ResearchGate, https://www.researchgate.net/publication/243763776_Fast_volume_rendering_using_a_shear-warp_factorisation_of_the_viewing_transform, fetched 2026-10-27 (abstract only, unofficial)
[S6] A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
[S7] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
