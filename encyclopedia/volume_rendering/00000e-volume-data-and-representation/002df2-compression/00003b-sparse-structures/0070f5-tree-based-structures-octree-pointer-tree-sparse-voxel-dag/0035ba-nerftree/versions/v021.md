# NerfTree

Also called: Efficient-NeRF (NerfTree)

## Overview
NerfTree is a two-level sparse voxel structure designed to accelerate the training and inference of Neural Radiance Fields (NeRF) by localizing geometry and radiance estimation to surface-adjacent regions [S1]. It distinguishes itself from standard NeRF and other sparse methods by explicitly decoupling coarse geometry caching from fine radiance refinement using a fixed two-level octree hierarchy [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of posed 2D images of a scene [G].
*   **Output:** A trained NerfTree data structure and associated neural networks for radiance estimation, enabling fast volume rendering [S1].

**Data Structures:**
The NerfTree is a two-level octree structure [S1].
1.  **Coarse Level:** A dense or semi-dense voxel volume storing approximate density values [S1]. This acts as a geometry cache to identify where the object surface lies [S1].
2.  **Fine Level:** Sparse voxel grids localized only in regions adjacent to the surface identified by the coarse level [S1]. These grids store high-resolution data for refining geometry and estimating radiance [S1].
Exact layouts, field sizes, and bit packing are not given in the sources [S1].

**Algorithm Steps:**
1.  **Coarse Localization:** Use the coarse density voxel volume to approximate the scene's geometry and localize the object's surface [S1].
2.  **Fine Refinement:** For rays passing through regions identified by the coarse level, activate the corresponding fine sparse voxel grids to refine the geometry representation and estimate radiance values with higher precision [S1].
3.  **Progressive Update:** Progressively update the density voxel volumes during the training process [S1].
4.  **Rendering:** The density voxel volumes are used during both training and testing to render images [S1].

**Parameters:**
*   **Tree Depth:** Fixed at two levels (Coarse and Fine) [S1].
*   **Voxel Resolution:** Not given in the sources [S1].
*   **Neural Network:** The specific architecture of the MLP used for radiance estimation is not detailed in the provided notes, though it is implied to be queried via the sparse grid coordinates [S1].

**Pitfalls:**
*   **Memory Trade-off:** The voxel structure and density grid introduce a larger memory footprint compared to standard NeRF [S1].
*   **Precision vs. Memory:** There is an unavoidable trade-off between memory usage and precision arising from the voxel structure [S1].

**Pseudocode:**
# Pseudocode not provided in the sources.

## Subtopics

### [Sparse spatial data structures for NeRF](8430-sparse-spatial-data-structures-for-nerf.md)
This family of methods uses sparse data structures (sparse grids, octrees, VDBs) to localize the surface interface and concentrate samples only in relevant regions, effectively skipping empty space to reduce MLP evaluations. It sets itself apart from dense NeRF implementations by explicitly avoiding unnecessary computations in empty space, which significantly reduces the number of required MLP evaluations and improves computational efficiency. It should be chosen when rendering speedups of up to 10 times compared to standard NeRF are required by skipping empty regions during ray tracing. NerfTree is a specific implementation within this family that uses a two-level octree for this purpose.

## Operating characteristics
*   **Training Speed:** Reduces training time by up to 88% compared to traditional NeRF [S1].
*   **Inference Speed:** Improves inference speed to more than 200 fps [S1].
*   **Memory Usage:** Higher memory footprint than standard NeRF due to the explicit voxel structures [S1].
*   **Strengths:** Significant acceleration in both training and rendering; effective localization of geometry [S1].
*   **Limitations:** Increased memory consumption; trade-off between precision and memory [S1].
*   **When to use:** Not given in the sources [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
NerfTree, also known as Efficient-NeRF, was introduced by Hyan et al. [HLC∗ 22] as an improvement over standard NeRF implementations [S1]. It builds upon multistage, coarse-to-fine strategies adopted by works like TNSVF [LGZL∗ 20] and others [SSC22, YLT∗ 21], but simplifies the hierarchy to a two-level octree [S1].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
