# Grouped vs Interleaved Macro Distribution
Also called: Grouped Distribution, Interleaved Distribution, Random Distribution

## Overview
Grouped vs Interleaved Macro Distribution classifies how a node's allocated macros are spatially arranged within the global voxel dataset [S1, unofficial]. It addresses spatial locality to optimize cache coherence and manage inter-node communication during ray casting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Global voxel dataset size $V$ samples; number of processing nodes $N$; macro size; spatial arrangement of macros assigned to each node [S1, unofficial].
*   **Output:** Classification of the macro distribution as grouped, interleaved, or random [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1. Identify the set of macros assigned to a specific node [S1, unofficial].
2. Examine the spatial indices of the voxels contained within those macros [S1, unofficial].
3. Classify the distribution: if the macros form a spatially adjacent subset of the global dataset, the distribution is grouped; otherwise, it is interleaved or random [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
Macro size and grouping strategy [S1, unofficial]. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Fetches:** Resampling by ray casting requires data at neighboring points, creating a redistribution problem at node data boundaries [S1, unofficial]. Nodes must request neighboring voxels by fetching the macros that contain these voxels [S1, unofficial]. The cost of these fetches is a function of the macro size and grouping [S1, unofficial]. An adjacent (grouped) distribution may avoid these fetches by replicating the neighboring data at each node [S1, unofficial].
*   **Cache Coherence:** Grouped distributions have contiguously addressed data points, which improves cache coherence during ray casting and simplifies addressing during macro redistribution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# The source does not provide implementation pseudocode for this classification.
```

## Subtopics

### [Data Replication for Adjacent Macros](14149-data-replication-for-adjacent-macros.md)
Data Replication for Adjacent Macros is a distributed memory optimization strategy that eliminates inter-node communication during the raycasting phase by replicating boundary voxels from neighboring nodes into local memory. It solves the problem of accessing neighboring samples required for local resampling without incurring frequent fetches at data boundaries. It is chosen when the rendering algorithm requires spatial derivatives or multi-voxel sampling that extends beyond the local node's data partition [G]. Unlike non-adjacent macro distributions, which require replication for every individual macro and incur much higher costs, this method leverages the spatial locality of adjacent macro groups to minimize overhead.

### [Macro Distribution Granularity](16651-macro-distribution-granularity.md)
Macro distribution granularity classifies parallel volume rendering data distribution by defining the minimum redistribution quantum as a fixed-size chunk of data, termed a "macro". It solves the trade-off between the high addressing overhead of fine-grained arbitrary voxel access and the communication waste of coarse-grained node-level transfers. It sets itself apart from its siblings by establishing the fundamental unit of data movement, whereas [Grouped vs Interleaved Macro Distribution](13385-grouped-vs-interleaved-macro-distribution.md) determines the spatial arrangement of these units, and [Data Replication for Adjacent Macros](14149-data-replication-for-adjacent-macros.md) handles redundancy within them.

## Operating characteristics
*   **Time Complexity:** Communication cost depends on the macro size and grouping strategy [S1, unofficial]. Not given in the sources.
*   **Memory Complexity:** Grouped distributions may replicate neighboring data at each node to avoid fetches [S1, unofficial]. Not given in the sources.
*   **Strengths:** Grouped distributions offer better cache coherence during ray casting and simplify addressing during macro redistribution [S1, unofficial].
*   **Limitations:** Interleaved or random distributions do not inherently avoid boundary fetches through replication [S1, unofficial].
*   **When to Use:** Not given in the sources.

## Background
This classification appears in taxonomies of volume rendering algorithms on multicomputers [S1, unofficial].

## Sources
[S1] DTIC ADA236632: Taxonomy and Algorithms for Volume Rendering on Multicomputers, https://archive.org/details/DTIC_ADA236632, fetched 2026-10-26 (unofficial)
