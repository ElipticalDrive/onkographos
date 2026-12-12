# Hypertree Grid Construction

Also called: HyperTree Grid Resampling/Conversion, Hypertree Grid Generation

## Overview
Hypertree Grid Construction is a preprocessing method that converts unstructured or structured mesh data into a native hypertree grid format to enable efficient visualization of large-scale Adaptive Mesh Refinement (AMR) simulations [S1, unofficial]. It distinguishes itself from sibling methods by specifically targeting the memory footprint reduction required to visualize massive datasets (e.g., $3 \times 10^8$ cells) on consumer hardware, leveraging a hierarchical tree structure that dilutes fixed memory costs as depth increases [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Unstructured mesh data or structured Cartesian grid data [S1, unofficial].
- **Output:** A native hypertree grid representation [S1, unofficial].

**Data Structures:**
The hypertree grid consists of hypertrees [S1, unofficial]. Each hypertree contains nodes representing cells [S1, unofficial]. The structure supports varying levels of refinement [S1, unofficial]. Only root-level cells are present in the constituting hypertrees, resulting in relatively high fixed memory costs per hypertree; as tree depth $\delta$ increases, these costs are progressively diluted by the ensuing greater number of hypertree cells [S1, unofficial].

**Steps:**
1. **Data Classification:** Determine if the input data is unstructured or structured [S1, unofficial].
2. **Unstructured Data Conversion:** If the input is an unstructured mesh (e.g., the “asteroid fall” dataset), perform an offline conversion to the native hypertree grid format [S1, unofficial].
3. **Structured Data Streaming:** If the input is structured data (e.g., the “bubbles” dataset), add coarser cells on top of the final leaves representing the actual Cartesian grid during the streaming or reading phase [S1, unofficial]. This effectively builds the hierarchical structure from the finest level upwards [S1, unofficial].

**Parameters:**
- **Tree Depth ($\delta$):** The depth of the hypertree [S1, unofficial]. Increasing $\delta$ increases the number of cells and dilutes fixed costs [S1, unofficial]. Typical values tested range from $\delta \in [1; 6]$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Overhead in Rebalancing:** Applying rebalancing filters causes memory overhead because the input mesh must be retained to potentially power other filters [S1, unofficial].
- **Load Imbalance:** The cost per cell varies depending on execution parameters and algorithm choice [S1, unofficial]. Filters requiring neighbor information (e.g., isocontour, gradient) can cause load imbalance if the mesh distribution is not optimal [S1, unofficial].

## Subtopics

### Parallel Hypertree Grid Processing
A parallelization strategy for hypertree grid visualization using autonomous processes interacting via message passing, distributing the mesh over processes to improve restitution time and handle large-scale HPC data [S1, unofficial]. It employs a "ghost cells" method where information from neighboring processes is copied to the local process for filters requiring neighbor data (e.g., isocontour or gradient computation) [S1, unofficial]. Efficiency depends heavily on the quality of mesh distribution and the balancing of computational loads, as cost per cell varies [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory Footprint:** The hypertree grid object shows almost a full order of magnitude improvement (factor of ~7) in memory footprint compared to unstructured grid representation [S1, unofficial]. This decrease remains constant across a wide range of workload distribution schemes for highly refined meshes [S1, unofficial].
- **Execution Time:** Strong scalability is demonstrated for a 2D AMR mesh with $O(10^8)$ leaves [S1, unofficial]. It scales almost optimally for memory footprint and super-optimally for execution time until maximum speedup is achieved [S1, unofficial]. Linear speedup in execution time is observed when increasing tree depth $\delta \in [1; 6]$ in a synthetic hypertree grid [S1, unofficial].

**Measured Performance:**
- **Hardware:** Tested on Tera1000-1 supercomputer nodes (128 GB “thin” nodes and 1 TB “fat” nodes) and a 16 GB laptop [S1, unofficial].
- **Dataset:** “Asteroid fall” simulation ($3 \times 10^8$ cells) [S1, unofficial].
- **Result:** Converting the “asteroid fall” dataset to a native hypertree grid allowed full-resolution visualization on a 16 GB laptop, replacing the need for multiple supercomputer nodes [S1, unofficial]. Standard rendering required 40 GB and 0.05 fps, while the hypertree grid required 3 GB and 1–5 fps [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Significant memory reduction, enabling interactive visualization of massive datasets on limited hardware [S1, unofficial]. Scalability with increasing processor count and tree depth [S1, unofficial].
- **Limitations:** Rebalancing filters incur memory overhead [S1, unofficial]. Load imbalance can occur if mesh distribution is poor or if filter costs vary significantly [S1, unofficial].

## Background
Hypertree Grid Construction was developed to address the challenges of visualizing large-scale, tree-based, adaptive mesh refinement (AMR) simulations with rectilinear geometry [S1, unofficial]. The “asteroid fall” dataset used for validation was provided by Los Alamos National Laboratory/NASA [S1, unofficial]. The method was notably applied to allow the “asteroid fall” dataset to be exploited on a 16 GB laptop for the first time, demonstrating the viability of hypertree grids for consumer-grade visualization of HPC data [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
