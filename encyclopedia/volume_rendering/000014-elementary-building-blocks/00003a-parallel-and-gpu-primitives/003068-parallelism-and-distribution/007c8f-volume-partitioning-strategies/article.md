# Volume Partitioning Strategies

Also called: Block Skewing, Slab Partitioning

## Overview
Volume Partitioning Strategies divide a 3D volume dataset into distinct spatial partitions assigned to different processing units to enable parallel rendering and manage memory distribution [S1]. Unlike sibling methods that partition the image plane or ray lists, this approach partitions the underlying data structure itself [G]. It sets itself apart by focusing on static spatial decomposition (slabs or skewed blocks) to balance the load of active voxel traversal across processors, though it introduces specific viewing-angle dependencies and communication overheads [S1].

## How it works
**Inputs:** A 3D volume dataset, the number of processors $P$, and the viewing direction [S1].
**Outputs:** Partitioned volume data assigned to each processor, and the rendered image composed from these partitions [S1].

**Data Structures:**
The volume is decomposed into contiguous spatial blocks [S1].
1.  **Equal-sized Slabs:** The volume is cut into $P$ slabs of equal geometric size, aligned with the viewing direction [S1].
2.  **Repeated Slabs:** The volume is cut into finer, repeated slabs to reduce data-dependent load imbalance [S1].
3.  **Block Skewing:** The volume is partitioned using a skewing transformation to evenly distribute non-zero voxel data across processors [S1].

**Steps:**
1.  **Partitioning:**
    *   *Slabs:* Divide the volume extent into $P$ equal segments along the axis perpendicular to the viewing direction [S1].
    *   *Repeated Slabs:* Divide the volume into $P \times k$ smaller slabs and assign them to processors in a round-robin or striped fashion [S1].
    *   *Block Skewing:* Apply a skewing transformation to the voxel coordinates to map the 3D grid such that non-zero voxels are distributed more uniformly across processor boundaries [S1].
2.  **Assignment:** Assign each partition to a specific processor [S1].
3.  **Rendering:** Each processor renders its assigned partition by casting rays through the volume [S1].
4.  **Compositing:** The partial results from each processor are combined [S1]. In block skewing, this requires inter-processor communication because a single ray may traverse data owned by multiple processors [S1].

**Formulas:**
*   **Load Balance Metric:** Computed by normalizing the time each processor was busy over the lifetime of the computation [S1]. The sources do not provide a closed-form equation for this metric [S1].

**Parameters:**
*   **Number of Processors ($P$):** Determines the granularity of the partition [S1].
*   **Viewing Direction:** Critical for slab-based strategies [S1].

**Edge Cases and Pitfalls:**
*   **Viewing Parallel to Slab Boundaries:** When the viewing direction is parallel to the slab boundaries, each ray pierces all slabs, imposing a temporal dependence and doubling the render time [S1].
*   **Communication Overhead:** Block skewing increases inter-processor communication to ~20% of the total work, compared to ~7% for simple slabs [S1]. This communication can stall pipelines, negatively impacting the load balance metric despite uniform data distribution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def partition_volume(volume, num_processors, strategy, view_direction):
    """
    volume: list of slices representing the 3D volume along the partitioning axis
    num_processors: int P
    strategy: 'slab', 'repeated_slab', or 'block_skewing'
    view_direction: tuple (nx, ny, nz)
    """
    partitions = [[] for _ in range(num_processors)]
    total_slices = len(volume)
    
    if strategy == 'slab':
        # Divide volume into P equal slabs aligned with view direction
        slab_size = total_slices // num_processors
        for i in range(num_processors):
            start = i * slab_size
            end = (i + 1) * slab_size if i < num_processors - 1 else total_slices
            partitions[i].append(volume[start:end])
            
    elif strategy == 'repeated_slab':
        # Divide into finer slabs and distribute to reduce data-dependent load imbalance
        # Repetition factor k is not specified in sources [S1]
        k = 2
        finer_slabs = total_slices * k
        finer_size = total_slices // k
        for i in range(finer_slabs):
            start = i * finer_size
            end = (i + 1) * finer_size if i < finer_slabs - 1 else total_slices
            proc_id = i % num_processors
            partitions[proc_id].append(volume[start:end])
            
    elif strategy == 'block_skewing':
        # Partition using block skewing to evenly distribute non-zero voxel data
        # The exact skewing function is not detailed in the sources [S1]
        skewed_volume = volume
        block_size = total_slices // num_processors
        for i in range(num_processors):
            start = i * block_size
            end = (i + 1) * block_size if i < num_processors - 1 else total_slices
            partitions[i].append(skewed_volume[start:end])
            
    return partitions
```

## Subtopics

### [Span Space Partitioning](24921-span-space-partitioning.md)
A data distribution strategy for parallel volumetric rendering that distributes $N$ input metacells among $p$ processors to ensure active metacells for any isovalue are spread evenly, maintaining load balance without increasing total work relative to a sequential algorithm. It sets itself apart from simple round-robin or value-based hashing by using a two-stage sorting process on the metacell's scalar value range ($[v_{min}, v_{max}]$) to group potentially active cells together before striping them, thereby reducing the variance in active cell counts across processors for arbitrary isovalue thresholds.

## Operating characteristics
*   **Time Complexity:** Not explicitly given in terms of Big-O, but rendering time is affected by communication overhead [S1]. Block skewing adds a 19% premium on average rendering time due to higher communication costs [S1].
*   **Memory Complexity:** Static memory distribution prevents dynamic load balancing [S1].
*   **Measured Performance:**
    *   **Load Balance:** Equal-sized slabs 91%, Repeated slabs 92%, Block skewing 76% [S1].
    *   **Communication:** Simple slabs ~7% of work, Block skewing ~20% of work [S1].
    *   **Bandwidth:** Simple slabs achieve ~1 MB/s bandwidth, while block skewing achieves ~12 MB/s bisection bandwidth [S1].
*   **Strengths:**
    *   Simple slabs are easy to implement and have low communication overhead [S1].
    *   Block skewing provides the most uniform distribution of non-zero voxels [S1].
*   **Limitations:**
    *   Viewing parallel to slab boundaries causes significant performance degradation (doubling render time) due to temporal dependence [S1].
    *   Block skewing's high communication overhead can stall pipelines, leading to poor load balance metrics despite uniform data distribution [S1].
    *   Static distribution prevents dynamic load balancing [S1].
*   **When to Use:** Use simple slabs for scenes with uniform density and viewing directions perpendicular to slabs [S1]. Use block skewing for scenes with highly non-uniform density where communication bandwidth is sufficient [S1]. Avoid slab partitioning when viewing directions are parallel to slab boundaries [S1].

## Background
The strategies are described in the context of the GI-Cube architecture for volumetric global illumination and rendering [S1]. The work discusses the challenges of parallelizing volume rendering, particularly the issues of load imbalance and communication overhead in distributed memory systems [S1]. The specific metrics (load balance percentages, bandwidth) are derived from simulations and tests on the GI-Cube architecture [S1].

## Sources
[S1] PDF GI-Cube: An Architecture for Volumetric Global Illumination and Rendering, https://www3.cs.stonybrook.edu/~mueller/teaching/cse564/finalProjects/p119-dachille.pdf, fetched 2026-11-05
