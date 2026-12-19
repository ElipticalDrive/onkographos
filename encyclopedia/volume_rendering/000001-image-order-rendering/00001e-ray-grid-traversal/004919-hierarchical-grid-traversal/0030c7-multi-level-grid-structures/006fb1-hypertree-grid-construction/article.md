# Hypertree Grid Construction

Also called: HyperTree Grid Resampling/Conversion, Hypertree Grid Generation

## Overview
Hypertree Grid Construction is a preprocessing method that converts unstructured or structured mesh data into a native hypertree grid format for efficient visualization [S1, unofficial]. It reduces the memory footprint by a factor of approximately 7 compared to unstructured grid representations, enabling full-resolution visualization of massive datasets such as the $3 \times 10^8$-cell "asteroid fall" simulation on a 16 GB laptop [S1, unofficial].

## How it works
**Inputs:** Unstructured mesh data or structured mesh data [S1, unofficial].
**Outputs:** A native hypertree grid data structure [S1, unofficial].

**Data Structures:**
The structure is composed of hypertrees, where only root-level cells are initially present in the constituting hypertrees [S1, unofficial]. Each hypertree represents a region of space, and the tree depth is denoted by $\delta$ [S1, unofficial]. The memory layout stores connectivity and data values, with fixed memory costs per hypertree that are high at low depths but progressively diluted as $\delta$ increases [S1, unofficial].

**Steps:**
1. **Data Ingestion:** For unstructured data, perform an offline conversion to map the mesh into the hypertree hierarchy [S1, unofficial]. For structured data, add coarser cells on top of the final leaves representing the Cartesian grid during streaming or reading [S1, unofficial].
2. **Hierarchy Construction:** Build the tree structure where increasing $\delta$ dilutes the fixed memory costs per hypertree [S1, unofficial].
3. **Optimization:** The resulting structure enables efficient traversal and filtering, with memory footprint improvements remaining constant across wide ranges of workload distribution schemes for highly refined meshes [S1, unofficial].

**Parameters:**
- **Tree Depth ($\delta$):** Controls the depth of the hypertree, typically ranging from 1 to 6 in synthetic tests [S1, unofficial]. Varying $\delta$ tunes the trade-off between fixed memory overhead and traversal efficiency [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Fixed Memory Costs:** At low depths, the fixed memory cost per hypertree is high and only decreases as $\delta$ increases [S1, unofficial].
- **Load Imbalance:** In parallel processing, applying filters causes load imbalance because the cost per cell varies depending on execution parameters and algorithm choice [S1, unofficial]. Rebalancing filters introduce memory overhead as the input mesh must be retained [S1, unofficial].

## Subtopics

### Parallel Hypertree Grid Processing
A parallelization strategy for hypertree grid visualization using autonomous processes that interact via message passing to distribute the mesh and improve restitution time [S1, unofficial]. It requires a **Ghost Cells** mechanism: for filters requiring neighbor information (e.g., isocontour or gradient computation), data is copied from other processes to the local process [S1, unofficial]. Efficiency depends on mesh distribution quality and computational load balancing, as filter application can cause load imbalance [S1, unofficial]. The method demonstrates strong scalability for 2D AMR meshes with $O(10^8)$ leaves, scaling almost optimally for memory footprint and super-optimally for execution time until maximum speedup [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory Footprint:** The hypertree grid object achieves an almost full order of magnitude improvement (factor of ~7) in memory footprint compared to unstructured grid representations [S1, unofficial].
- **Execution Time:** Linear speedup in execution time is observed when increasing tree depth $\delta \in [1; 6]$ in a synthetic hypertree grid [S1, unofficial].

**Measured Performance:**
- **Hardware:** Tested on "thin" 128 GB nodes of the Tera1000-1 supercomputer and a 16 GB laptop [S1, unofficial].
- **Dataset:** The "asteroid fall" simulation containing $3 \times 10^8$ cells [S1, unofficial].
- **Results:** Converting the "asteroid fall" dataset to a native hypertree grid enabled full-resolution visualization on a 16 GB laptop, eliminating the need for multiple supercomputer nodes [S1, unofficial]. Standard rendering of the unstructured data required 40 GB of memory and 0.05 fps, while hypertree grid rendering used 3 GB and 1-5 fps [S1, unofficial].

**Scaling:**
- Strong scalability is demonstrated for 2D AMR meshes with $O(10^8)$ leaves, scaling almost optimally for memory footprint and super-optimally for execution time until maximum speedup is achieved [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Enables interactive exploration of massive datasets on consumer hardware; demonstrates strong scalability in parallel environments; maintains constant memory improvement across workload distributions [S1, unofficial].
- **Limitations:** High fixed memory costs per hypertree at low depths; potential load imbalance during filter application requiring rebalancing, which adds memory overhead [S1, unofficial].

**When to Use:**
- Use for visualizing large-scale AMR simulations where memory constraints prevent direct unstructured grid rendering and interactive exploration is required [S1, unofficial].
- Use when parallel execution is available to handle large-scale HPC data and improve restitution time [S1, unofficial].

**When Not to Use:**
- Not given in the sources.

## Background
The method originates from research on the efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry [S1, unofficial]. It was developed to address the limitations of supercomputer-only visualization for datasets such as the "asteroid fall" simulation provided by Los Alamos National Laboratory/NASA [S1, unofficial]. The approach was first demonstrated by successfully exploiting the "asteroid" data on a 16 GB laptop instead of several supercomputer nodes, marking a significant shift in accessibility for HPC data analysis [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
