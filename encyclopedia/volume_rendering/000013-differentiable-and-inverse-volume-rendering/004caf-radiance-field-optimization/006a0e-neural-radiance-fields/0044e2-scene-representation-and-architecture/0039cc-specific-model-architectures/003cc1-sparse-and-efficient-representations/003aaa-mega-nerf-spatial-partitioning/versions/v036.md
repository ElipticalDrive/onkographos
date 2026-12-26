# Mega-NeRF Spatial Partitioning

Also called: Cell-based NeRF, Spatial Data Parallelism

## Overview
Mega-NeRF decomposes a scene into spatial cells with centroids to train separate MLP submodules in parallel, reducing memory and training time for large-scale scenes [S1]. It sets itself apart from siblings by using a fixed spatial grid of centroids with per-image appearance embeddings rather than global or hash-based sparse structures [S1]. Builds on [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md). The method incorporates appearance embeddings per image similar to NeRF in the Wild [S1], and subdivides the scene into foreground and background volumes similar to NeRF++ [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Calibrated camera poses, corresponding images, and a scene bounding volume [S1].
- **Outputs:** A set of centroids $\mathcal{N}$, a set of MLP weights $\{f^n\}_{n \in \mathcal{N}}$, and appearance embeddings $\{l^{(a)}\}$ for each image $a$ [S1].
- **Query:** For a ray with origin $\mathbf{o}$ and direction $\mathbf{d}$, the renderer samples points $\mathbf{x}$ along the ray [G]. For each $\mathbf{x}$, it identifies the closest centroid $n$ and queries $f^n$ to obtain density $\sigma$ and color $\mathbf{c}$ [S1].

**Data Structures:**
1.  **Centroids ($\mathcal{N}$):** A set of 3D coordinates $\mathbf{n} = (n_x, n_y, n_z)$ [S1]. In the canonical implementation, these are arranged in a top-down 2D grid [S1]. The height ($z$) of all centroids is fixed to a single value, assuming small altitude variance relative to latitude/longitude differences [S1].
2.  **Submodules ($f^n$):** Each centroid $n$ has an associated Multi-Layer Perceptron (MLP) $f^n$ [S1]. The architecture mirrors the standard NeRF [G]:
    -   **Density Head:** Takes positional encoding $\gamma(\mathbf{x})$ and outputs scalar density $\sigma$ [G].
    -   **Color Head:** Takes $\gamma(\mathbf{x})$, viewing direction $\mathbf{d}$, and the appearance embedding $l^{(a)}$ of the camera that generated the ray [G]. It outputs RGB color $\mathbf{c}$ [S1].
3.  **Appearance Embeddings ($l^{(a)}$):** A vector associated with each input image $a$ to account for lighting variations across the scene [S1].
4.  **Trainsets:** Each submodule $f^n$ maintains a subset of training pixels [S1]. A pixel is assigned to cell $n$ if the ray corresponding to that pixel intersects the cell's spatial region [S1].

**Algorithm Steps:**

1.  **Scene Partitioning (Centroid Selection):** Tessellate the scene into a top-down 2D grid to determine centroid positions [S1]. Fix the $z$-coordinate of all centroids to a constant value [S1].
    *Limitation:* The fixed-height centroid assumption relies on small altitude variance relative to latitudinal/longitudinal differences [S1]. In scenes with significant vertical variation, this assumption may degrade spatial locality [S1].
2.  **Initialization:** Initialize the MLP weights $f^n$ for each cell $n$ and appearance embeddings $l^{(a)}$ for each image $a$ [S1].
3.  **Visibility Partitioning (Data Assignment):** For each training image $a$:
    a. Sample points along the camera rays for each pixel [S1].
    b. Identify which spatial cells (centroids) these rays intersect [S1].
    c. Add the pixel to the trainset of only those intersecting cells [S1].
    d. Apply an overlap factor (e.g., 15%) between adjacent cells to minimize boundary artifacts [S1].
    *Result:* This reduces the trainset size per submodule by approximately 10x compared to the aggregate scene trainset [S1].
4.  **Coarse Training:** Train the submodules $f^n$ using their respective assigned trainsets [S1]. This provides a coarse understanding of the scene geometry [S1].
5.  **Spatial Data Pruning (Visibility Pruning):** After coarse training, refine the trainsets:
    a. Use the inferred geometry from the coarse models to identify occluders [S1].
    b. For each cell $n$, remove pixels from its trainset if they are occluded by geometry inferred by *other* cells [S1]. For example, if a wall is inferred in cell $F$, pixels from images looking through that wall into cells $A$ and $B$ are pruned from $A$ and $B$ [S1].
    *Result:* This further reduces trainset sizes by a factor of 2x [S1].
6.  **Fine Training:** Train the pruned submodules to convergence [S1].

**Query Formula:**
At inference time, for a query point $\mathbf{x}$, direction $\mathbf{d}$, and image $a$:
$$
\mathbf{n} = \arg\min_{n \in \mathcal{N}} \|\mathbf{n} - \mathbf{x}\|^2
$$
$$
\sigma = f^n(\mathbf{x})
$$
$$
\mathbf{c} = f^n(\mathbf{x}, \mathbf{d}, l^{(a)})
$$
where $\mathbf{n}$ is the closest centroid to $\mathbf{x}$ [S1].

**Rendering:**
Standard volumetric rendering is applied using the sampled $\sigma$ and $\mathbf{c}$ values along the ray [G].

**Parameters:**
-   **Overlap Factor:** 15% (used to minimize visual artifacts near cell boundaries) [S1].
-   **Centroid Height:** Fixed to a single value (assumption of small altitude variance) [S1].

**Edge Cases and Pitfalls:**
-   **Occlusion Handling:** Initial pixel assignment is based on camera positions, not geometry [S1]. Pruning requires a coarse model first [S1].
-   **Boundary Artifacts:** Without overlap, discontinuities may appear between cells [S1]. The 15% overlap mitigates this [S1].
-   **Altitude Variance:** The fixed-height centroid assumption may fail in scenes with significant vertical variation (e.g., multi-story buildings with large height differences) [S1].

## Subtopics

### Scene Partitioning for Larger Scenes
This variant addresses the model capacity limits that arise when scaling Neural Implicit Volumes (NIV) to very large scenes, which leads to increased reconstruction error [S2]. It partitions the environment into a grid of smaller regions, training a separate NIV for each region to distribute representational capacity [S2]. It balances traditional spatial subdivision with neural network capacity allocation [S2]. A key extension involves integrating level-of-detail (LOD) techniques to allocate capacity adaptively or select a lower-frequency model based on the camera's position [S2].

## Operating characteristics
-   **Memory Complexity:** Linear with respect to the number of cells $|\mathcal{N}|$ [G]. Each cell stores a small MLP, which is significantly smaller than a global model for large scenes [S1].
-   **Training Time:** Reduced due to data parallelism [G]. Each submodule trains on a smaller, localized subset of pixels (reduced by ~20x total: 10x from visibility partitioning and 2x from spatial data pruning) [S1].
-   **Inference Latency:** Requires finding the closest centroid ($\mathcal{O}(|\mathcal{N}|)$ or $\mathcal{O}(\log |\mathcal{N}|)$ with spatial indexing) and querying one MLP [G].
-   **Strengths:** Scalable to city-scale scenes; reduces memory footprint; parallelizable training [S1].
-   **Limitations:** Fixed grid may not adapt to complex scene geometry; requires careful handling of boundaries and occlusions [S1, S2].
-   **When to Use:** Large-scale outdoor scenes with significant camera movement (virtual fly-throughs) where a single NeRF would exceed memory or capacity limits [S1].
-   **When Not to Use:** Small indoor scenes where a single NeRF suffices; scenes with high vertical complexity where fixed-height centroids are inappropriate [S1].

## Background
Mega-NeRF was introduced by [S1] to enable the construction of large-scale NeRFs for virtual fly-throughs [S1]. It builds on the observation that standard NeRFs hit capacity limits in large scenes [S1]. The concept of partitioning scenes to manage capacity is also discussed in the context of Neural Irradiance Volumes (NIV) by [S2], noting that scaling NIVs requires similar spatial subdivision strategies [S2].

## Sources
[S1] Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs, https://doi.org/10.1109/cvpr52688.2022.01258, fetched 2026-10-26
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
