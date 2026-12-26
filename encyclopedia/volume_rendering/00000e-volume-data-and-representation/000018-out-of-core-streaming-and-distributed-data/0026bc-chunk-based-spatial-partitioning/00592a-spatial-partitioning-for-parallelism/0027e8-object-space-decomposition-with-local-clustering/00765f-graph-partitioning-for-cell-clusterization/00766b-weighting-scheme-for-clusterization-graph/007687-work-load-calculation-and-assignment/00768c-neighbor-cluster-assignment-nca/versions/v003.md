# Neighbor Cluster Assignment (NCA)
## Overview
Neighbor Cluster Assignment (NCA) is a static data distribution scheme for parallel volume rendering where processors are assigned sets of spatially adjacent clusters [S1, unofficial]. It leverages object-space coherency to minimize communication costs during remapping by ensuring neighbor clusters project onto the same screen cells [S1, unofficial]. Unlike Scattered Cluster Assignment (SCA), which distributes clusters to balance preprocessing load, NCA groups neighbor clusters together, making it superior for visualizations involving many rotation operations due to its efficient hypergraph topology [S1, unofficial].
## How it works
NCA operates as a static distribution method, meaning the assignment of clusters to processors is determined at program startup and remains fixed throughout the execution [S1, unofficial]. While cluster replication may occur across processors, the first owner of any given cluster never changes [S1, unofficial].
**Inputs and Outputs:** Input is a set of clusters derived from volume data and a set of processors; output is a static mapping of clusters to processors [S1, unofficial].
**Data Structures:** Clusters group contiguous cells and may include attributes like cell count, total volume, and geometric centroid [S1, unofficial]. A hypergraph represents the data where nodes are clusters and hyperedges represent projection overlap or spatial adjacency [S1, unofficial]. Exact field layouts, sizes, and bit packing are not given in the sources [S1, unofficial].
**Algorithm Steps:**
1. Partition volume data into clusters based on spatial locality [G].
2. Build a hypergraph where connectivity reflects the likelihood of clusters projecting onto the same screen cells [S1, unofficial].
3. Assign sets of neighbor clusters to processors to ensure each processor receives a contiguous set of clusters in object space [S1, unofficial].
4. Lock the assignment at startup; subsequent remapping steps use this initial distribution as the baseline [S1, unofficial].
**Formulas and Parameters:** Let $C$ be the set of clusters and $P$ be the set of processors [G]. The assignment function $f: C \rightarrow P$ maps clusters to processors [G]. For NCA, if $c_i, c_j$ are neighbor clusters, $f(c_i) \approx f(c_j)$ is encouraged to maintain object-space coherency [S1, unofficial]. Typical values: Not given in the sources [S1, unofficial].
**Edge Cases and Pitfalls:** Preprocessing load imbalance occurs if neighbor clusters have varying cell sizes or shapes, as each processor receives clusters with nearly equal preprocessing costs only when cells are uniform [S1, unofficial]. If cell sizes vary, a processor assigned a set of large neighbor clusters incurs significantly higher preprocessing overhead than one assigned small clusters, increasing execution time [S1, unofficial]. The static nature prevents adaptation to dynamic changes in data density or view-dependent complexity during runtime [S1, unofficial].
## Subtopics

### Scattered Cluster Assignment
Scattered Cluster Assignment (SCA) is a static data distribution scheme where clusters are distributed as scattered as possible among processors, rather than grouped by spatial adjacency [S1, unofficial]. Like NCA, it is static at startup and the first owner never changes [S1, unofficial]. SCA reduces preprocessing overhead by ensuring that processors handle clusters with varying cell sizes and shapes, thereby balancing the preprocessing load across the system [S1, unofficial]. It is best suited for visualizations involving zooming operations, where local detail varies significantly [S1, unofficial]. The disadvantage of SCA is a slight increase in communication amount due to a more complicated hypergraph topology during the remapping phase [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Static assignment implies $O(1)$ runtime reconfiguration cost, but preprocessing time depends on the uniformity of cell sizes within assigned clusters [S1, unofficial].
* **Memory Complexity:** Requires storage for the static mapping and the hypergraph topology [S1, unofficial].
* **Performance:** NCA minimizes communication cost during hypergraph partitioning because neighbor clusters are likely to project onto the same screen cells, creating a better hypergraph topology [S1, unofficial]. It is the best possible static data distribution scheme for visualizations with many rotation operations [S1, unofficial].
* **Strengths:** High object-space coherency; minimized communication cost; optimal for rotational views [S1, unofficial].
* **Limitations:** Prone to preprocessing load imbalance if cell sizes/shapes vary significantly; static nature prevents adaptation to dynamic scene changes [S1, unofficial].
* **When to Use:** Use NCA when the visualization involves frequent rotations and the volume data has relatively uniform cell sizes [S1, unofficial].
* **When Not to Use:** Avoid NCA if the volume data has highly variable cell sizes/shapes (leading to preprocessing imbalance) or if the visualization involves significant zooming operations (where SCA is superior) [S1, unofficial].
## Background
NCA was proposed as part of a hypergraph-partitioning based remapping model for image-space parallel volume rendering [S1, unofficial]. It is designed to address the inefficiencies of static data distribution in parallel rendering environments by exploiting spatial locality [S1, unofficial]. The method is detailed in research concerning remapping models for parallel volume rendering [S1, unofficial].
## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
