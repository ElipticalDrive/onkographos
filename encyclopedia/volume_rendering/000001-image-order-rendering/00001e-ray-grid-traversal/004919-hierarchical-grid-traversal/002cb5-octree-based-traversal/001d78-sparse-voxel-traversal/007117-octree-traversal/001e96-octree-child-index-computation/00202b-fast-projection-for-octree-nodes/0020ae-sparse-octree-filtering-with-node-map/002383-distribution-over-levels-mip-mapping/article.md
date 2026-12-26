# Distribution over Levels (MIP-mapping)
Also called: Hierarchical Filtering, Octree MIP-map Generation, Octree MIP-map filtering, Three-pass MIP-mapping filtering

## Overview
Distribution over Levels propagates radiance values from the leaf nodes of a sparse voxel octree to higher levels to generate a MIP-map structure [S1]. It differs from naive hierarchical aggregation by using a three-pass strategy with uniform thread cost to prevent shared voxels from being computed up to eight times and to avoid unbalanced scheduling, while relying on the [Sparse Octree Filtering with Node Map](2337-sparse-octree-filtering-with-node-map.md) to finalize results by summing partial contributions across brick boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Radiance values (energy and direction) stored in leaf voxels after a photon splatting step [S1].
*   **Output:** Filtered radiance values stored in interior nodes forming a MIP-map structure [S1].

**Data Structures:**
The octree is organized into bricks (sub-volumes) [S1]. Voxel values store energy and direction using a Gaussian-Lobes representation [S1]. Neighbor pointers allow quick access to neighboring nodes and avoid thread collisions, making atomic operations unnecessary for brick boundary coordination [S1].

**Algorithm Steps:**
1.  **Pass 1: Center Voxel Computation.** [S1] Launch one thread per center voxel. [S1] Read the 27 child voxels from the lower level ($3 \times 3 \times 3$ grid). [S1] Compute the full filtered response. [S1]
2.  **Pass 2: Face Center Voxel Computation.** [S1] Launch one thread per voxel at the center of a node's faces. [S1] Compute half of the filtered response. [S1] Read the 18 child voxels from the lower level. [S1]
3.  **Pass 3: Corner Voxel Computation.** [S1] Launch one thread per corner voxel. [S1] Compute a partial filtering of voxels from a single octant. [S1]
4.  **Finalization (Transfer Step).** Apply the "Value Transfer to Neighboring Bricks" step to sum partial results across adjacent bricks and finalize the filtering [S1].

**Formulas:**
Let $V_{child,k}$ be the radiance value of a child voxel at the lower level [S1]. The partial contributions computed in each pass are: [S1]
*   Center: $V_{center} = \sum_{k=1}^{27} V_{child,k}$
*   Face: $V_{face} = \frac{1}{2} \sum_{k=1}^{18} V_{child,k}$
*   Corner: $V_{corner} = \sum_{k \in \text{octant}} V_{child,k}$
Exact kernel weights are not specified in the sources; uniform aggregation is assumed [G].

**Parameters:**
*   **Number of Passes:** 3 [S1].
*   **Kernel Size:** Implicitly defined by the octree structure (27, 18, or octant subsets) [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Octrees:** Launching threads for empty nodes wastes resources; the node map restricts execution to nodes containing photons [S1].
*   **Shared Voxels:** Naive per-voxel threading computes shared boundary voxels up to 8 times; the three-pass split avoids this redundancy [S1].
*   **Thread Scheduling:** Different voxel types have different computational costs; the three-pass design ensures each pass has roughly equal total cost, balancing GPU scheduling [S1].
*   **Boundary Coordination:** Neighbor pointers allow quick access to neighboring nodes and avoid thread collisions, making atomic operations unnecessary for brick boundary coordination [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distribution_over_levels(octree_nodes):
    # Pass 1: Center voxel (27 children)
    for node in octree_nodes:
        center = node.center_voxel
        total = 0.0
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    total += node.children[dx][dy][dz].value
        center.value = total

    # Pass 2: Face centers (18 children, half response)
    for node in octree_nodes:
        for face_axis in range(3): # 0: x, 1: y, 2: z
            for face_dir in (0, 2): # 0: min, 2: max
                face_v = node.face_centers[face_axis][face_dir]
                total = 0.0
                for dx in range(3):
                    for dy in range(3):
                        for dz in range(3):
                            # Skip the center slice along the face axis to get 18 voxels
                            if (face_axis == 0 and dx == 1) or \
                               (face_axis == 1 and dy == 1) or \
                               (face_axis == 2 and dz == 1):
                                continue
                            total += node.children[dx][dy][dz].value
                face_v.value += total / 2.0

    # Pass 3: Corners (8 children, single octant)
    for node in octree_nodes:
        for corner_idx in range(8):
            corner_v = node.corners[corner_idx]
            total = 0.0
            # Determine octant bounds based on corner index
            # e.g., corner_idx bits indicate min/max for x,y,z
            x_start = 0 if (corner_idx & 1) else 1
            y_start = 0 if (corner_idx & 2) else 1
            z_start = 0 if (corner_idx & 4) else 1
            for dx in range(x_start, x_start + 2):
                for dy in range(y_start, y_start + 2):
                    for dz in range(z_start, z_start + 2):
                        total += node.children[dx][dy][dz].value
            corner_v.value += total

    # Finalization: Apply "Value Transfer to Neighboring Bricks" to sum partial results across adjacent bricks [S1].
    # Note: Exact child indexing convention (node.children layout) depends on implementation [G].
```

## Subtopics

### [Octree MIP-mapping](4127-octree-mip-mapping.md)
Generates filtered values for interior nodes by aggregating data from lower-resolution child nodes. It differs from simple averaging by employing a Gaussian weighting kernel to account for shared boundary voxels between neighboring bricks, ensuring optimal reconstruction filtering.

### Gaussian-Lobes Representation for Radiance Filtering
A compact representation used to store the filtered distribution of incoming light directions in the octree mipmap levels, allowing for view-dependent treatment of NDF and BRDF [S1]. It enables filtering of incoming radiance into higher octree levels using a screen-space quad-tree analysis for parallel efficiency [S1].

## Operating characteristics
*   **Thread Cost:** Three separate passes ensure all threads have roughly the same cost, balancing GPU scheduling [S1].
*   **Performance:** Efficient due to neighbor pointers enabling quick access to neighboring nodes and avoiding thread collisions [S1].
*   **Strengths:** Prevents redundant computation of shared voxels, balances GPU thread scheduling, and integrates with sparse octree structures [S1].
*   **Limitations:** Requires a final transfer step to handle brick boundaries; performance degrades if threads are launched for empty nodes without the node map [S1].
*   **When to use:** Rendering scenes with complex indirect illumination using voxel cone tracing, particularly with dynamic light sources [S1].

## Background
The method originates from Interactive Indirect Illumination Using Voxel Cone Tracing [S1][S2]. It was developed to address the inefficiencies of naive hierarchical filtering in sparse voxel octrees by decomposing the process into three balanced passes and a brick-boundary transfer step [S1][S2].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S2] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
