# Moving Walls Algorithm
## Overview
The Moving Walls Algorithm partitions a volume dataset into cells, where each cell contains one or more closely cropped blocks of volume data, using the bounding rectangle parameters of cropped slices as input [S1, unofficial]. It solves the problem of distributing non-uniform, sparse volume data across a cluster by matching the total size of each group of data blocks to target memory constraints [S1, unofficial]. Unlike sibling methods that rely on uniform grid partitioning or object-space decomposition, this approach drives partitioning by tightly cropped subvolumes to follow natural volume boundaries [S1, unofficial]. The base algorithm optimizes the partition with respect to a single viewpoint, while its dynamic programming variant produces a view-independent flex-block partition [S1, unofficial].
## How it works
**Inputs:**
* Bounding rectangle parameters of cropped slices, derived from a mask volume [S1, unofficial].
* Target memory size for each group of data blocks [S1, unofficial].

**Outputs:**
* A flex-block partition: a view-independent partition of cells containing a combination of empty space and cropped subvolumes [S1, unofficial].
* A kd-tree extracted from the partition output [S1, unofficial].
* A dependency graph look-up table representing image priority order for eight quantized view directions [S1, unofficial].

**Data Structures:**
* **Flex-block:** A cell in the partition containing cropped subvolumes and empty space [S1, unofficial].
* **Dependency Graph:** A look-up table storing the image priority order for each of eight quantized view directions, used for ray-task scheduling [S1, unofficial].

**Steps:**
1. Crop slices to one or more bounding rectangles of regions of interest using a mask volume [S1, unofficial].
2. Partition the scene into cells using a kd-tree space partition driven by the cropped slice bounding rectangle parameters [S1, unofficial].
3. Apply dynamic programming to find a solution to a relaxed version of the Load-Balanced Node Distribution (LBND) problem, creating flex-blocks within the kd-tree-like partition [S1, unofficial].
4. Extract the kd-tree from the output of the moving walls procedure [S1, unofficial].
5. Extract the image priority order for each of eight quantized view directions from the kd-tree and store it in a look-up table representing a dependency graph of flex-blocks [S1, unofficial].
6. Distribute flex-block parameters and the dependency graph across the cluster along with the cropped slices [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
* **Target Memory Size:** The desired size for each group of data blocks [S1, unofficial].
* **Search Tree Depth:** The maximum recursion depth, limited to prevent intractable computation and restrict data brick size relative to the whole dataset [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Memory Restriction:** Blocks are never created until the end of preprocessing because memory used by preprocessing unnecessarily restricts volume block sizes [S1, unofficial].
* **Intractability:** Without limiting the search tree depth, the recursion may become intractable [S1, unofficial].
* **Viewpoint Optimization:** The base partition is optimized with respect to a single viewpoint, whereas the dynamic programming variant yields a view-independent partition [S1, unofficial].
## Subtopics

### Moving Walls DP
A dynamic programming algorithm that finds a solution to a relaxed version of the LBND problem [S1, unofficial]. It applies dynamic programming to the slab-projection slices [S1, unofficial]. The output is a flex-block partition, a view-independent partition of cells which contain a combination of empty space and cropped subvolumes [S1, unofficial]. It is chosen when user control over the tradeoff between distribution quality and algorithm run time is required [S1, unofficial].

## Operating characteristics
* **Time Complexity:** The algorithm's run time is influenced by the search tree depth limit and the dynamic programming approach [S1, unofficial].
* **Memory Complexity:** Memory usage is managed by delaying block creation until the end of preprocessing [S1, unofficial].
* **Strengths:** Follows natural volume boundaries via tightly cropped subvolumes; provides view-independent partitioning in its DP variant; allows user control over the distribution quality versus run time tradeoff [S1, unofficial].
* **Limitations:** The search tree depth limit restricts data brick size relative to the whole dataset; the base algorithm optimizes for a single viewpoint [S1, unofficial].
* **When to use:** When distributing sparse, non-uniform volume data across a cluster and needing to match data block sizes to target memory constraints while following natural boundaries [S1, unofficial].
* **When not to use:** Not given in the sources.
## Background
The Moving Walls Algorithm was introduced in the context of massive data management for distributed volume visualization [S1, unofficial]. It is part of a system that includes cell-tree peeling algorithms and ray dependency graphs for efficient cell-processing scheduling [S1, unofficial]. The algorithm was developed to handle large datasets like the Visible Korean data set, where slices are cropped and stored on disk for distribution to render-nodes [S1, unofficial]. Volume blocks are created locally by render-nodes or during preprocessing for distribution [S1, unofficial].
## Sources
[S1] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
