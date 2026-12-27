# VDB-based Neural Rendering

Also called: Hyan et al. VDB approach, Learning VDB from images

## Overview
VDB-based Neural Rendering is a method that directly learns a VDB (hierarchical data structure for sparse volumes) from a set of posed images for real-time rendering [S1]. It solves the problem of high memory consumption and slow rendering speeds associated with standard neural radiance fields by replacing dense grids with a sparse hierarchical structure [S1]. Unlike standard neural implicit representations that require normalized input spaces, this approach explicitly models the scene in a sparse hierarchical form to accelerate ray tracing, achieving a 10× to 20× speed-up over traditional NeRF with rendering quality comparable to Neural Volumes and Scene Representation Networks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of posed images (camera poses and corresponding 2D views) [S1].
*   **Output:** A learned VDB structure containing the scene representation, enabling real-time ray tracing [S1].

**Data Structures:**
The core data structure is a VDB, a hierarchical sparse volume representation [S1]. It is inspired by Sparse Voxel Octrees (SVO) [LK10] and Bounding Volume Hierarchies (BVH) [RW80] to model scenes in a sparse hierarchical form [S1]. Exact internal layout details (e.g., node sizes, leaf depth, bit-packing) are not provided in the sources [G].

**Method Steps:**
1.  **Initialization:** Initialize a sparse VDB structure to represent the 3D space [G].
2.  **Learning:** Train the VDB structure directly from the posed images [S1].
3.  **Topology Update:** Periodically update the sparse data structure during training because surfaces emerge only progressively [S1].
4.  **Rendering:** Use the learned VDB for real-time rendering via ray tracing [S1].

**Formulas and Parameters:**
*   **Speed-up:** The method achieves a 10× to 20× speed-up over traditional NeRF [S1].
*   **Trade-off:** There is an unavoidable trade-off between memory usage and precision arising from the voxel structure and the density grid [S1].
*   **Typical Parameters:** Not given in the sources [G].

**Pitfalls:**
*   **Complex Training:** The training process is more complex than standard NeRF because the sparse data structure must be periodically updated during training [S1].
*   **Precision vs. Memory:** High resolution increases memory consumption, while aggressive compression may reduce rendering precision [S1].

## Subtopics

### [Sparse Domain Decomposition with Expert Networks](8739-sparse-domain-decomposition-with-expert-networks.md)
A hybrid method that encodes sparse volumetric data by combining explicit hierarchical tree structures (VDB) with implicit neural representations for voxel values and topology. It solves the problem of high memory consumption in standard sparse volumes by replacing stored values with trained neural networks, enabling high-resolution storage and random access while maintaining compatibility with existing VDB pipelines. Unlike standard neural implicit representations that require normalized input spaces, NeuralVDB deliberately over-fits to the input volume to memorize it, trading statistical generalization for the flexibility to handle arbitrary input domains. Choose this variant when high-resolution storage with random access is required and compatibility with existing VDB pipelines is necessary [G].

## Operating characteristics
*   **Performance:** Achieves 10× to 20× speed-up over traditional NeRF [S1].
*   **Quality:** Rendering quality is comparable to Neural Volumes and Scene Representation Networks [S1].
*   **Memory:** Introduces a trade-off between memory usage and precision due to the voxel structure and density grid [S1].
*   **Training Complexity:** Requires periodic updates of the sparse data structure during training, making the process more complex than end-to-end differentiable methods that do not modify topology [S1].

## Background
The method was introduced by Hyan et al. [YLMM23] and is inspired by classical computer graphics techniques such as Bounding Volume Hierarchy (BVH) [RW80] and Sparse Voxel Octree (SVO) [LK10] [S1]. These techniques model scenes in a sparse hierarchical form to accelerate ray tracing [S1]. The approach builds on the VDB data structure [KLM22] [S1].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
