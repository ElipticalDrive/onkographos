# Optimized Octant Generation

Also called: Merged Dual Cell Octant Method

## Overview
An optimization for isosurface extraction on Adaptive Mesh Refinement (AMR) data that reduces redundant computation by merging 'inner' octants into dual cells, while preserving crack-free continuity at level boundaries [S1, unofficial]. It builds on the [Octant Method](2648-octant-method.md) by avoiding the recomputation of vertex values for shared inner octants, which the naïve approach computes eight times [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: AMR-KDTree structure, isovalue, cell-centered scalar field data [S1, unofficial].
- Output: List of active octants encoded as 64-bit references, ready for ray tracing [S1, unofficial].

**Data structures:**
- **AMR-KDTree:** Hierarchical structure where leaf nodes store the value range of their finest level cells [S1, unofficial].
- **Octant Reference:** A 64-bit integer encoding the octant identity [S1, unofficial].
  - Bits 0–31: AMR-KDTree leaf index [S1, unofficial].
  - Bits 32–63: Octant ID within the leaf [S1, unofficial].

**Steps:**
1. **Filter Leaves:** Traverse all leaves of the AMR-KDTree. Ignore leaves whose stored value range does not contain the isovalue [S1, unofficial].
2. **Identify Inner Octants:** For remaining leaves, identify 'inner' octants within non-boundary regions. An 'inner' octant is defined as an octant that is also an octant of the corresponding dual cell [S1, unofficial].
3. **Merge Octants:** Merge identified inner octants into dual cells. Do not merge octants touching a level boundary [S1, unofficial].
4. **Set Vertex Values:** For merged dual cells, set vertex values to the cell values. The merged dual cell's vertices coincide with the cell centers [S1, unofficial].
5. **Compute Active Octants:** Compute the list of active octants in parallel [S1, unofficial].
6. **Encode References:** Encode each active octant into a 64-bit reference for the VoxelSource using the layout defined above [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimized_octant_generation(amr_kd_tree, isovalue):
    active_octants = []
    # Step 1: Filter leaves by isovalue range
    candidate_leaves = [leaf for leaf in amr_kd_tree.leaves if leaf.min_value <= isovalue <= leaf.max_value]
    
    # Step 5: Compute active octants in parallel (conceptually using TBB parallel_for)
    for leaf in candidate_leaves:
        for octant_id in range(8):
            # Step 2 & 3: Identify inner octants and merge into dual cells
            # Check if octant touches a level boundary [G]
            touches_boundary = False  # Sources do not specify the boundary check logic [G]
            if touches_boundary:
                # Step 4: Boundary octants processed individually using standard octant method [G]
                vertex_values = [0.0] * 8  # Sources do not specify the standard vertex computation [G]
                active_octants.append((leaf.index, octant_id, vertex_values))
            else:
                # Inner octant: merge into dual cell, set vertices to cell value
                cell_value = leaf.get_cell_value()
                vertex_values = [cell_value] * 8
                active_octants.append((leaf.index, octant_id, vertex_values))
                
    # Step 6: Encode references
    encoded_octants = []
    for leaf_idx, octant_id, vertex_values in active_octants:
        reference = leaf_idx | (octant_id << 32)
        encoded_octants.append({'reference': reference, 'vertex_values': vertex_values})
    return encoded_octants
```

**Parameters:**
- **Isovalue:** The scalar threshold used to filter leaves and extract the isosurface [S1, unofficial].
- **Parallelism:** TBB `parallel_for` is used for computing active octants [S1, unofficial].

**Edge cases and pitfalls:**
- **Level Boundaries:** Octants touching a level boundary cannot be merged into dual cells; they must be processed individually to maintain continuity [S1, unofficial].
- **Redundant Computation:** The naïve approach recomputes vertex values for shared 'inner' octants eight times [S1, unofficial].

## Subtopics

### Octant Decomposition and Initialization
In the naïve approach, all leaves of the AMR-KDTree are traversed, ignoring those that do not contain the isovalue. Each cell of the finest brick in the leaf is decomposed into eight octants using the octant method to compute vertex values [S1, unofficial]. A key pitfall in this initialization is that 'inner' octants (not touching a boundary) have vertex values re-computed eight times as they are shared with eight other octants, leading to significant redundant computation [S1, unofficial].

## Operating characteristics
**Time and memory complexity:**
- The optimization reduces the number of processed octants by 70.6%, from roughly 2 billion to 616 million on the LandingGear dataset [S1, unofficial].
- This yields a 64.76% improvement in performance on the LandingGear data [S1, unofficial].

**Strengths and limitations:**
- **Strengths:** Eliminates redundant computation of shared vertex values for inner octants. Maintains crack-free continuity. Simple to implement within existing ray tracing frameworks like OSPRay [S1, unofficial].
- **Limitations:** Requires careful handling of level boundaries to avoid cracks. The optimization applies only to non-boundary regions; octants at level boundaries must be processed individually [S1, unofficial].

**When to use:**
- Use when extracting isosurfaces from large AMR datasets with significant internal regions to reduce computational overhead [S1, unofficial].

## Background
Originated in the context of CPU isosurface ray tracing of AMR data, specifically within the OSPRay framework [S1, unofficial]. The method was developed to improve upon the naïve octant generation approach by leveraging the structure of dual cells in non-boundary regions [S1, unofficial]. It is evaluated on datasets such as LandingGear [S1, unofficial].

## Sources
[S1] CPU Isosurface Ray Tracing of Adaptive Mesh Refinement Data, https://www.sci.utah.edu/~feng/assets/papers/Fen-AMR-VIS18.pdf, fetched 2026-10-26 (unofficial)
