# Slice-Based Data-Space Parallel Distribution

Also called: Data-space parallelism, Slice distribution

## Overview
Slice-Based Data-Space Parallel Distribution partitions a 3D voxel dataset into contiguous 2D slices and assigns them to parallel processors to enable local processing and reduce communication overhead [S1, unofficial]. Unlike display-space parallelism, which distributes rendering tasks across the image plane, this method distributes the source data itself, resulting in lower memory requirements per node and faster local data access, though it introduces merging overhead and may compute redundant voxels [S1, unofficial]. It builds on [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) by treating slices as the fundamental partitioning unit rather than arbitrary 3D chunks [G].

## How it works
**Inputs:** A 3D voxel dataset $\Omega$ with dimensions $X \times Y \times Z$ [S1, unofficial].
**Outputs:** A composite image or volume result derived from the merged contributions of all nodes [S1, unofficial].

**Data Structures:**
Each processor node $i$ maintains a local memory buffer storing a contiguous subset of 2D slices [S1, unofficial]. The global volume is decomposed into $N$ logical segments, where each segment $S_i$ consists of a set of slices $\{s_{i,1}, s_{i,2}, \dots, s_{i,k}\}$ [S1, unofficial]. The slices are aligned with the X-Y planes [S1, unofficial].

**Steps:**
1. **Partitioning:** The 3D voxel dataset is divided into contiguous 2D slices along the Z-axis (or the axis with the lowest resolution/correlation) [S1, unofficial]. The total number of slices $N_{\text{slices}}$ is distributed among $P$ processors [S1, unofficial].
2. **Assignment:** Each processor $p_j$ is assigned a specific subset of slices [S1, unofficial]. The assignment ensures that geometrically neighboring processors hold geometrically neighboring slice data to facilitate efficient merging [S1, unofficial].
3. **Storage:** The assigned slices are stored locally in the private memory of each node [S1, unofficial]. This reduces the need for remote memory access during the initial processing phase [S1, unofficial].
4. **Local Processing:** Each node independently processes its local slices [S1, unofficial]. This may include volume rendering or image processing operations [S1, unofficial]. Since the slices are interpreted as 2D images, standard 2D algorithms can be applied efficiently [S1, unofficial].
5. **Merging:** Partial results (sub-images or intermediate volume contributions) from all nodes are combined [S1, unofficial]. The merging process combines partial results on a 'back-to-front' basis [S1, unofficial]. If processors are arranged in a network topology that preserves the geometric order of the data, the partial result from one segment can be added to the partial result of its direct neighbor [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
* **Slice Orientation:** Slices are typically aligned with X-Y planes [S1, unofficial]. This choice maximizes the data-segment size in two directions (X and Y), allowing for longer-running loops in visualization and merging operations, which is more efficient on many computer architectures [S1, unofficial].
* **Resolution Consideration:** This orientation is chosen because voxel objects in medical imaging typically have higher resolution in X and Y than in Z [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Merging Overhead:** The requirement to merge partial results from all nodes adds computational overhead compared to purely local display-space methods [S1, unofficial].
* **Redundant Computation:** Some data is calculated by nodes that is not needed in the final result, particularly if the viewing angle or region of interest does not cover the entire volume [S1, unofficial].
* **Geometric Order:** The network architecture and processor assignment must preserve the geometric order of the data set to allow efficient neighbor-to-neighbor merging [S1, unofficial].

## Subtopics

### [Distributed Convolution with Data Overlap](20361-distributed-convolution-with-data-overlap.md)
A variant that handles local spatial filtering (convolution) by maintaining redundant copies of boundary data (overlap) on each node to minimize network traffic, specifically designed for slice-based distribution where operations are often restricted to 2D within slices.

## Operating characteristics
* **Memory:** Lower memory requirements per node compared to display-space parallelism, as each node only stores a fraction of the total voxel data [S1, unofficial].
* **Communication:** Communication overhead is reduced during processing due to local data access, though merging partial results introduces additional overhead [S1, unofficial].
* **Performance:** Fast access to local voxel data. Good load-balancing is achievable if the voxel data sizes assigned to each node are equal [S1, unofficial].
* **Scalability:** Suitable for scenarios where a large number of views are generated from a single dataset, as the lower communication need during processing outweighs the merging cost [S1, unofficial].
* **Limitations:** The merging operation introduces overhead. The method may compute voxels not needed in the final image, leading to potential inefficiency in specific viewing scenarios [S1, unofficial].

## Background
This method was implemented in a voxel-processor system using Transputers [S1, unofficial]. The decision to use slice-based data-space parallelism over display-space parallelism was driven by the need for lower communication needs when generating multiple views from a single dataset [S1, unofficial]. The approach leverages the fact that voxel data is often recorded on a slice basis and that image processing algorithms are generally based on 2D images [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
