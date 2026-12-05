# Distribution over Levels (MIP-mapping)
Also called: Hierarchical Filtering, Octree MIP-map Generation, Octree MIP-map filtering, Three-pass MIP-mapping filtering

## Overview
Distribution over Levels propagates radiance values from the leaf nodes of a sparse voxel octree to higher levels to generate a MIP-map structure [S1]. It differs from naive hierarchical aggregation by using a three-pass strategy with uniform thread cost to prevent shared voxels from being computed up to eight times and to avoid unbalanced scheduling, while relying on the [Sparse Octree Filtering with Node Map](2337-sparse-octree-filtering-with-node-map.md) to finalize results by summing partial contributions across brick boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Radiance values (energy and direction) stored in leaf voxels after a photon splatting step [S1].
*   **Output:** Filtered radiance values stored in interior nodes forming a MIP-map structure [S1].

**Data Structures:**
The octree is organized into bricks (sub-volumes) [S1]. Voxel values store energy and direction using a Gaussian-Lobes representation [S1]. Each node represents a voxel at a specific hierarchy level [S1].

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
def distribution_over_levels(octree):
    # Access interior nodes requiring filtering
    nodes = octree.interior_nodes
    
    # Pass 1: Center voxel (27 children)
    for node in nodes:
        center_v = node.center_voxel
        # Gather 3x3x3 child voxels from the lower level
        children_27 = [node.children[dx][dy][dz] for dx in range(3) for dy in range(3) for dz in range(3)]
        center_v.value = sum(children_27)
        
    # Pass 2: Face centers (18 children, half weight)
    for node in nodes:
        for face_idx in range(6):
            face_v = node.face_centers[face_idx]
            # Gather 3x3 children on the face plane (exact indices depend on octree layout)
            children_18 = [node.children[dx][dy][dz] for dx, dy, dz in get_face_indices(face_idx)]
            face_v.value += sum(children_18) / 2.0
            
    # Pass 3: Corners (8 children, single octant)
    for node in nodes:
        for corner_idx in range(8):
            corner_v = node.corners[corner_idx]
            # Gather 2x2x2 children in the octant (exact indices depend on octree layout)
            children_octant = [node.children[dx][dy][dz] for dx, dy, dz in get_corner_indices(corner_idx)]
            corner_v.value += sum(children_octant)

def get_face_indices(face_idx):
    # Returns 9 coordinate offsets for the 3x3 grid on the specified face
    # Implementation depends on octree child indexing convention
    pass

def get_corner_indices(corner_idx):
    # Returns 8 coordinate offsets for the 2x2x2 subgrid of the specified octant
    # Implementation depends on octree child indexing convention
    pass
```

## Subtopics

### [Octree MIP-mapping](4127-octree-mip-mapping.md)
Generates filtered values for interior nodes by aggregating data from lower-resolution child nodes. It differs from simple averaging by employing a Gaussian weighting kernel to account for shared boundary voxels between neighboring bricks, ensuring optimal reconstruction filtering.

### Gaussian-Lobes Representation for Radiance Filtering
A compact representation used to store the filtered distribution of incoming light directions in the octree mipmap levels, allowing for view-dependent treatment of NDF and BRDF [S1]. It enables filtering of incoming radiance into higher octree levels using a screen-space quad-tree analysis for parallel efficiency [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of interior nodes, $O(N_{interior})$, as each pass processes a subset of nodes with roughly equal total cost [S1].
*   **Memory Complexity:** Scales with the octree depth and MIP-map levels, mitigated by the sparse structure [S1].
*   **Measured Performance:** Efficient due to neighbor pointers enabling quick access to neighboring nodes and avoiding thread collisions [S1].
*   **Strengths:** Prevents redundant computation of shared voxels, balances GPU thread scheduling, and integrates with sparse octree structures [S1].
*   **Limitations:** Requires a final transfer step to handle brick boundaries; performance degrades if threads are launched for empty nodes without the node map [S1].
*   **When to use:** Rendering scenes with complex indirect illumination using voxel cone tracing, particularly with dynamic light sources [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The method originates from Interactive Indirect Illumination Using Voxel Cone Tracing [S1][S2]. It was developed to address the inefficiencies of naive hierarchical filtering in sparse voxel octrees by decomposing the process into three balanced passes and a brick-boundary transfer step [S1][S2].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S2] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
