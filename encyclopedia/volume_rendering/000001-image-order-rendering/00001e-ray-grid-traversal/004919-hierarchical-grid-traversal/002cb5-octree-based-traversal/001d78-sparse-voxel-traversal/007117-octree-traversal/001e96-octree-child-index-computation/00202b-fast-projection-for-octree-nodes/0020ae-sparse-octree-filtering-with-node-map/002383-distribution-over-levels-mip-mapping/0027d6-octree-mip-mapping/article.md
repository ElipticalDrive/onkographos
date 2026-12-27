# Octree MIP-mapping

Also called: Octree MIP-map Generation, Voxel Hierarchy Filtering, Writing and Mipmapping Values

## Overview
Octree MIP-mapping generates filtered values for interior nodes of a sparse voxel octree by aggregating data from lower-resolution child nodes [S1][S2, unofficial]. It differs from simple averaging by employing a Gaussian weighting kernel to account for shared boundary voxels between neighboring bricks, ensuring optimal reconstruction filtering [S1][S2, unofficial].

## How it works
**Inputs:**
*   An octree structure with $n$ levels.
*   Leaf node values (RGBA32F) written from voxel fragments [S2, unofficial].
*   For surface attributes/light: Center, side, and corner voxel data from the level below [S3, unofficial].

**Outputs:**
*   Filtered values for all interior nodes, from level $n-2$ up to the root [S2, unofficial].

**Data Structures:**
*   **Voxel Values:** Stored as RGBA32F in a buffer object in global memory [S2, unofficial].
*   **Octree Nodes:** Each node at level $l$ contains a $3 \times 3 \times 3$ voxel brick [S1].
*   **Multiplicities:** Boundary voxels in a $3 \times 3 \times 3$ brick are shared with neighboring bricks. Each boundary voxel appears in multiple bricks, requiring inverse multiplicity weighting [S1].

**Steps:**

1.  **Write Leaf Values:**
    *   Launch one thread per entry in the voxel-fragment list [S2, unofficial].
    *   Each thread splats and merges voxel-fragment values into the leaf nodes of the octree using a scheme similar to the regular grid method [S2, unofficial].
    *   To prevent overwriting static parts of the structure and allow fast clearing, these elements are stored at the end of the buffers [S1].

2.  **Mipmap Interior Nodes (Standard Method):**
    *   Process levels from bottom to top in $n-1$ steps for an octree of $n$ levels [S1][S2, unofficial].
    *   At each step, launch one thread per non-empty node of the current level [S2, unofficial].
    *   Each thread computes the filtered value by averaging the values contained in its eight sub-nodes [S2, unofficial].
    *   **Weighting:** Because each node contains a $3 \times 3 \times 3$ voxel brick where boundary voxels reappear in neighboring bricks, each voxel must be weighted by the inverse of its multiplicity [S1]. This results in a $3 \times 3 \times 3$ Gaussian weighting kernel, which is an optimal reconstruction filter [S1].

3.  **Mipmap Interior Nodes (Surface Attributes and Light Variant):**
    *   Implemented in 3 passes to handle center, side, and corner voxels separately [S3, unofficial].
    *   **Pass 1:** Compute the center voxel value using the filtered values of 27 voxels from the level below [S3, unofficial].
    *   **Pass 2:** Compute half of the filtered response at the sides, processing 18 voxels for each side [S3, unofficial].
    *   **Pass 3:** Compute a quarter of the filtered response at the corners, processing 4 voxels for each corner [S3, unofficial].
    *   **Border Transfer:** Perform border transfer to complete the information from other octants after the three passes [S3, unofficial].
    *   **Weights:** Gaussian weights are applied: center weight is $1/4$, side weight is $1/8$, corner weight is $1/16$ [S3, unofficial].

**Formulas:**
*   **Gaussian Weight Variance:** For surface attribute filtering, the variance $\sigma^2$ is derived from distance $D$ as:
    $$ \sigma^2 = \frac{1-|D|}{|D|} $$
    [S3, unofficial]
*   **Weighting Kernel:** The effective kernel is a $3 \times 3 \times 3$ Gaussian kernel derived from inverse multiplicity of shared boundary voxels [S1].

**Parameters:**
*   **Voxel Format:** RGBA32F [S2, unofficial].
*   **Gaussian Weights (Surface/Light):** Center: $1/4$, Side: $1/8$, Corner: $1/16$ [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Shared Voxels:** Failure to weight voxels by the inverse of their multiplicity leads to incorrect filtering because boundary voxels are counted multiple times across neighboring bricks [S1].
*   **Zero Values in Light Filtering:** When filtering light information, avoid filtering zero values to prevent incorrect attenuation or loss of data [S3, unofficial].
*   **Static Data Overwrite:** Ensure leaf writing does not overwrite static parts of the octree structure; use buffer separation if necessary [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mipmap_octree_levels(octree_levels):
    """
    Perform MIP-mapping for interior nodes of an octree.
    octree_levels: list of node lists, index 0 = leaves, index n-1 = root.
    """
    # Process from bottom (level 1) to top (level n-2)
    for level_idx in range(1, len(octree_levels) - 1):
        current_nodes = octree_levels[level_idx]
        for node in current_nodes:
            if not node.is_empty():
                # Standard method: average values from 8 sub-nodes
                node.value = average_children(node.children)

def average_children(children):
    """Averages the values of 8 child nodes."""
    total = 0.0
    count = 0
    for child in children:
        total += child.value
        count += 1
    return total / count if count > 0 else 0.0

def mipmap_surface_attributes(octree_levels):
    """
    Variant for Surface Attributes and Light using 3 passes.
    """
    for level_idx in range(1, len(octree_levels) - 1):
        current_nodes = octree_levels[level_idx]
        
        # Pass 1: Center voxels (27 voxels from level below, weight 1/4)
        for node in current_nodes:
            if not node.is_empty():
                node.center_value = compute_center_value(node.children)
                
        # Pass 2: Side voxels (18 voxels per side, weight 1/8)
        for node in current_nodes:
            if not node.is_empty():
                node.side_value = compute_side_value(node.children)
                
        # Pass 3: Corner voxels (4 voxels per corner, weight 1/16)
        for node in current_nodes:
            if not node.is_empty():
                node.corner_value = compute_corner_value(node.children)
                
        # Border Transfer
        for node in current_nodes:
            if not node.is_empty():
                # Sources do not specify the exact implementation for this step.
                transfer_border_values(node)

def compute_center_value(children):
    # Aggregates 27 voxels from the level below with weight 1/4
    # Sources do not specify the exact implementation for this step.
    pass

def compute_side_value(children):
    # Aggregates 18 voxels per side with weight 1/8
    # Sources do not specify the exact implementation for this step.
    pass

def compute_corner_value(children):
    # Aggregates 4 voxels per corner with weight 1/16
    # Sources do not specify the exact implementation for this step.
    pass

def transfer_border_values(node):
    # Completes information from other octants
    # Sources do not specify the exact implementation for this step.
    pass
```

## Subtopics

### Octree MIP-mapping for Surface Attributes and Light
A technique to filter surface attribute and light information across octree levels using a MIP-mapped approach with Gaussian weights [S3, unofficial]. It is implemented in 3 passes to handle center, side, and corner voxels separately, followed by a border transfer [S3, unofficial]. It is chosen when directional information (normals, light directions) needs to be preserved more accurately than single values allow, as shown in [HSRG07] [S1]. Weights are center: 1/4, side: 1/8, corner: 1/16 [S3, unofficial]. Pitfall: Avoid filtering zero values to prevent incorrect attenuation [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of non-empty nodes, as one thread is launched per non-empty node per level [S2, unofficial]. The process takes $n-1$ steps for an octree of $n$ levels [S1][S2, unofficial].
*   **Memory Complexity:** Requires storage for filtered values at each level [G]. Voxel values are stored as RGBA32F in global memory [S2, unofficial].
*   **Performance:** On a Kepler-based NVIDIA GTX680, with maximum voxelization resolution $512^3$ (9 octree levels), the MIP-mapping step is a fraction of the total time, with most time spent in octree construction (flagging nodes) [S2, unofficial]. Overall performance is 30% to 58% faster compared to Fermi-based GTX480, with atomic fragment merging up to 80% faster [S2, unofficial].
*   **Strengths:** Reduces aliasing and bandwidth usage during ray traversal by providing pre-filtered data [G]. Efficient parallelization with one thread per node [S2, unofficial].
*   **Limitations:** Requires careful handling of shared boundary voxels to avoid incorrect filtering [S1]. May lose high-frequency detail if levels are too coarse [G].
*   **When to use:** When rendering large scenes with sparse voxel octrees and ray tracing/ray marching is used, to avoid sampling too many leaf nodes [G].
*   **When not to use:** When exact leaf-level detail is required, or when the octree is too small to benefit from hierarchical filtering [G].

## Background
Originated in the context of interactive indirect illumination using voxel cone tracing [S1] and sparse voxelization techniques [S2, unofficial]. The method was developed to efficiently filter voxel data for rendering, leveraging the hierarchical structure of the octree [G]. The Gaussian weighting kernel for MIP-mapping is cited as an optimal reconstruction filter [FP02] [S1]. The surface attribute variant references [HSRG07] for the accuracy of directional distributions over single values [S1].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
[S2] OpenGL Insights - Sparse Voxelization, https://icare3d.org/research/OpenGLInsights-SparseVoxelization.pdf, fetched 2026-10-29 (unofficial)
[S3] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
