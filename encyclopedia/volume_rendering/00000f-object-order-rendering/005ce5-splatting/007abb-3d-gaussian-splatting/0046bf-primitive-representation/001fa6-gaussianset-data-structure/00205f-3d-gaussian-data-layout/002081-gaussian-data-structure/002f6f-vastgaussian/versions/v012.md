# VastGaussian


## Overview
VastGaussian is a large-scale 3D Gaussian Splatting method that partitions a scene into spatially-disjoint regions to enable scalable training and rendering of massive environments [S2, S3, unofficial]. It solves the memory and time bottlenecks of global optimization by training independent models per region and merging them at render time [S1, S2, unofficial]. It distinguishes itself from naive spatial splitting by partitioning based on camera distribution projected onto the ground, iteratively adding viewpoints based on visibility criteria, and using decoupled appearance embeddings to handle varying lighting conditions [S2, S3, unofficial].

## How it works
**Inputs:** A set of training images with known camera poses; scene geometry defined by camera positions projected onto a ground plane [S3, unofficial].
**Outputs:** A set of 3D Gaussian primitives partitioned into spatial blocks, along with per-view appearance embeddings [S1, S3, unofficial].

**Data Structures:**
1. **Block Partition:** The scene is divided into spatially-disjoint regions (blocks) based on the distribution of training cameras projected onto the ground plane [S3, unofficial].
2. **Gaussian Set:** Each block maintains an independent set of 3D Gaussians (position, covariance, opacity, spherical harmonic coefficients) [S1, S2, unofficial].
3. **Appearance Embedding:** An optimizable vector per view (or per block-view pair) used to model appearance changes [S3, unofficial].

**Steps:**
1. **Partitioning:** Divide the large scene into spatially-disjoint blocks by projecting camera centers onto the ground plane and grouping them [S3, unofficial].
2. **Initialization:** Initialize 3D Gaussians within each block using standard 3DGS densification from SfM points [G].
3. **Iterative Training:** Train the 3DGS model independently for each block [S1, S2, unofficial]. Iteratively add more training viewpoints into the optimization process based on a visibility criterion [S3, unofficial].
4. **Appearance Modeling:** Model appearance changes (e.g., lighting variations) by optimizing a distinct appearance embedding for each view [S3, unofficial].
5. **Merging:** At render time, composite the independent block models [S1, S2, unofficial].

**Formulas:**
* **Partitioning Criterion:** Blocks $B_i$ are defined by projecting camera centers onto the ground plane and clustering them spatially [S3, unofficial]. Exact mathematical boundaries are not given in the sources [S1, S2, S3, unofficial].
* **Visibility Criterion:** Viewpoints are selected for block $B_i$ based on an iterative visibility criterion; the exact threshold or function is not given in the sources [S3, unofficial].
* **Appearance Embedding:** The color of a Gaussian is modulated by an optimizable appearance embedding $E_v$ for view $v$; the exact modulation function is not given in the sources [S3, unofficial].
* **Feathered Overlap:** Blending in overlapping regions uses a feathering function based on distance to block boundaries; the exact function is not given in the sources [S2, unofficial].

**Parameters:**
* **Block Size:** Not given in the sources [S1, S2, S3, unofficial].
* **Feathering Width:** Not given in the sources [S1, S2, S3, unofficial].
* **Visibility Threshold:** Not given in the sources [S1, S2, S3, unofficial].

**Edge Cases and Pitfalls:**
* **Boundary Artifacts:** Improper feathering can cause visible seams at block boundaries [S2, unofficial].
* **Lighting Inconsistency:** Without decoupled appearance handling, lighting changes across the scene may cause visible discontinuities [S2, S3, unofficial].

## Subtopics

### [Progressive Partitioning for Large-Scale 3DGS](8057-progressive-partitioning-for-large-scale-3dgs.md)
Progressive Partitioning is a data distribution strategy for training 3D Gaussian Splatting on large-scale scenes by dividing the environment into spatially-disjoint cells, each containing a subset of training cameras and 3D Gaussians. It solves the memory and time bottlenecks of global optimization by enabling parallel, lower-memory training per cell. It distinguishes itself from naive spatial splitting by using an airspace-aware visibility criterion to ensure sufficient supervision of the volume above the surface, preventing floaters and under-supervision. It is chosen when explicit airspace supervision is required to eliminate artifacts above ground level.

### [Large Scene Reconstruction via Chunking](8353-large-scene-reconstruction-via-chunking.md)
Large Scene Reconstruction via Chunking addresses the physical memory limits and scalability challenges inherent in 3D Gaussian Splatting when applied to massive environments. By partitioning the scene into spatially disjoint or distributed regions, it enables the reconstruction of datasets that would otherwise exceed GPU memory capacities. The method splits scenes into chunks based on camera distribution and SfM reconstruction, uniform grids, or dynamic hierarchies, and handles boundaries via skyboxes or pruning. It supports distributed training across multiple GPUs with dynamic load balancing. It is chosen when multi-GPU distributed training or dynamic hierarchical chunking is preferred over fixed spatial blocks.

### [Page Assignment and Merging](8355-page-assignment-and-merging.md)
Page Assignment and Merging partitions a 3D Gaussian Splatting scene into fixed-size memory pages mapped to a proxy triangular mesh, enabling virtual memory paging for scenes exceeding system RAM. It differs from sibling methods like Progressive Partitioning [8057-progressive-partitioning-for-large-scale-3dgs.md] and Chunking [8353-large-scene-reconstruction-via-chunking.md] by explicitly linking pages to mesh topology and using random ellipsoid sampling to handle inter-page Gaussian overlaps, rather than relying solely on axis-aligned bounding boxes or hierarchical octrees [G]. It is chosen when scenes exceed system RAM and require virtual memory paging tied to explicit mesh geometry.

### [Similarity Guided Partition](14399-similarity-guided-partition.md)
Similarity Guided Partition is a graph-based clustering algorithm that groups 3D Gaussians into spatially-disjoint blocks of bounded size based on spatial proximity and appearance similarity. It solves the problem of inefficient joint pruning by ensuring that potentially redundant Gaussians are evaluated together within the same optimization block. It sets itself apart from naive spatial partitioning by incorporating a scale-aware affinity metric that accounts for both geometric overlap and appearance consistency. It is chosen when joint pruning efficiency and appearance-consistent clustering are prioritized over pure geometric partitioning.

## Operating characteristics
* **Time Complexity:** Training time is reduced compared to global optimization due to parallel, per-block training [S2, unofficial].
* **Memory Complexity:** Memory usage is bounded by the size of the largest block, allowing reconstruction of scenes larger than GPU memory [S1, S2, unofficial].
* **Measured Performance:** Not given in the sources [S1, S2, S3, unofficial].
* **Scaling:** Scales to large-scale and city-scale environments [S2, unofficial].
* **Strengths:** Enables training of massive scenes; handles varying lighting via decoupled embeddings; supports iterative viewpoint addition for robust supervision [S2, S3, unofficial].
* **Limitations:** Requires careful handling of block boundaries; may introduce seams if feathering is not tuned; exact visibility thresholds and feathering functions are unspecified [S2, S3, unofficial].
* **When to Use:** Large-scale scenes (e.g., cities, large outdoor environments) where global optimization is infeasible [S2, S3, unofficial].
* **When Not to Use:** Small-scale scenes where global optimization is efficient and seamless [S2, unofficial].

## Background
VastGaussian was introduced in CVPR'24 [S2, unofficial]. It addresses the scalability challenges of 3D Gaussian Splatting for large-scale environments by partitioning the scene into spatially-disjoint regions, training per region, and merging with feathered overlap [S2, unofficial]. It also models appearance changes with an optimizable appearance embedding for each view [S3, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
