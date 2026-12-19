# Mega-NeRF Spatial Partitioning

Also called: Cell-based NeRF, Spatial Data Parallelism

## Overview
Mega-NeRF decomposes a large-scale 3D scene into localized spatial cells, each with its own centroid and dedicated neural network submodule, to enable parallel training and reduce memory consumption for virtual fly-throughs [S1]. Unlike global NeRF models that suffer from capacity limits and slow convergence on large scenes, this method distributes representational capacity across the scene geometry, allowing separate submodules to be trained on disjoint subsets of training pixels [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of calibrated camera poses (positions and orientations), corresponding images, and a scene bounding volume [S1].
*   **Output:** A set of neural network submodules $\{f^n\}$ associated with spatial centroids $\mathcal{N}$, and appearance embeddings $\{l^{(a)}\}$ for each input image $a$ [S1].

**Data Structures:**
1.  **Centroids ($\mathcal{N}$):** A set of 3D points $n = (n_x, n_y, n_z)$ representing the centers of spatial cells [S1].
2.  **Submodules ($f^n$):** For each centroid $n$, a fully connected neural network (MLP) similar to the standard NeRF architecture that takes position $\mathbf{x}$ and direction $\mathbf{d}$ as input [S1].
3.  **Appearance Embeddings ($l^{(a)}$):** A learnable vector associated with each training image $a$ to account for lighting variations [S1].
4.  **Trainsets:** For each submodule $f^n$, a subset of training pixels/rays [S1].

**Algorithm Steps:**

1.  **Centroid Initialization:**
    *   Tessellate the scene into a top-down 2D grid [S1].
    *   Fix the height ($z$-coordinate) of all centroids to a single value, as altitude variance is small relative to latitude/longitude differences in the target scenes [S1].
    *   Initialize the weights for each submodule $f^n$ and the appearance embeddings $l^{(a)}$ [S1].

2.  **Foreground/Background Decomposition:**
    *   Subdivide the scene into a foreground volume enclosing all camera poses and a background volume covering the complementary area [S1].
    *   Model these volumes with separate Mega-NeRF instances [S1].

3.  **Visibility Partitioning (Data Assignment):**
    *   For each training image $a$, sample points along camera rays [S1].
    *   Assign a pixel to the trainset of submodule $f^n$ only if the ray corresponding to that pixel intersects the spatial cell defined by centroid $n$ [S1].
    *   Apply an overlap factor (e.g., 15%) between adjacent cells to minimize visual artifacts at boundaries [S1].
    *   This reduces the initial aggregate trainset size per submodule by approximately 10x [S1].

4.  **Spatial Data Pruning (Post-Coarse Training):**
    *   After an initial coarse training phase, use the inferred geometry to prune irrelevant pixels [S1].
    *   If a submodule $f^n$ infers an occluder (e.g., a wall), remove pixels from other submodules $f^m$ that are occluded by this geometry [S1].
    *   This further reduces trainset sizes by a factor of 2x [S1].

5.  **Parallel Training:**
    *   Train each submodule $f^n$ independently using its assigned subset of pixels and the corresponding appearance embeddings $l^{(a)}$ [S1].

**Querying (Inference):**
Given a query point $\mathbf{x}$, direction $\mathbf{d}$, and image index $a$:
1.  Find the closest centroid $n \in \mathcal{N}$ to $\mathbf{x}$:
    $$ n = \arg\min_{n \in \mathcal{N}} \| n - \mathbf{x} \|^2 $$
2.  Compute opacity $\sigma$ and color $\mathbf{c}$ using the closest submodule:
    $$ \sigma = f^n(\mathbf{x}) $$
    $$ \mathbf{c} = f^n(\mathbf{x}, \mathbf{d}, l^{(a)}) $$
    [S1]

**Parameters:**
*   **Overlap Factor:** 15% (used to reduce boundary artifacts) [S1].
*   **Centroid Height:** Fixed to a single value for the scene [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion Handling:** Initial pixel assignment is based on camera positions, not geometry [S1]. Without the second-stage pruning, submodules may be trained on pixels occluded by geometry learned by other submodules [S1].
*   **Capacity Limits:** Scaling to very large scenes eventually hits model capacity limits, increasing reconstruction error if not partitioned [S2].

## Subtopics

### Scene Partitioning for Larger Scenes
Addresses the limitation where scaling a single Neural Implicit Volume (NIV) or NeRF to larger scenes causes model capacity limits and increased reconstruction error [S2]. It partitions the environment into a grid of smaller regions, training a separate NIV for each region to distribute representational capacity [S2]. This approach balances traditional spatial subdivision with neural network capacity allocation [S2]. Future extensions suggest integrating level-of-detail techniques to adaptively allocate capacity or select lower-frequency models based on camera position [S2].

## Operating characteristics
*   **Memory:** Significantly reduced compared to global NeRF because each submodule only stores weights for its local region, and trainsets are pruned to relevant pixels [S1].
*   **Compute:** Enables data parallelism because submodules can be trained simultaneously on different GPUs or cores [S1].
*   **Performance:** Visibility partitioning reduces the effective training data size per submodule by 10x compared to the aggregate set [S1]. Additional pruning provides a further 2x reduction [S1].
*   **Strengths:** Scalable to large-scale scenes (e.g., city blocks), reduces training time, and handles lighting variations via appearance embeddings [S1].
*   **Limitations:** Requires careful handling of cell boundaries (mitigated by overlap), and initial geometry-independent assignment may lead to inefficient training until pruning occurs [S1].

## Background
Mega-NeRF was introduced to address the scalability issues of NeRF for large-scale virtual fly-throughs [S1]. Standard NeRF models struggle with memory and training time as scene size increases [S1]. The method builds on the concept of spatial data parallelism, decomposing the scene into cells with centroids and corresponding MLP weights [S1]. It also incorporates appearance embeddings similar to NeRF in the Wild to handle lighting differences across images [S1]. The approach was presented in the context of constructing scalable NeRFs for virtual fly-throughs [S1].

## Sources
[S1] Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs, https://doi.org/10.1109/cvpr52688.2022.01258, fetched 2026-10-26
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
