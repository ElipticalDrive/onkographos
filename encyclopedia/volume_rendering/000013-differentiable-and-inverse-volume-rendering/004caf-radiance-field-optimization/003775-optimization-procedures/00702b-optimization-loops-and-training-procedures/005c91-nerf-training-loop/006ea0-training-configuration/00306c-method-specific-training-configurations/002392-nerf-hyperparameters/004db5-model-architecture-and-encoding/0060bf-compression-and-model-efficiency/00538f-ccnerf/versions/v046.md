# CCNeRF

Also called: Compressible-Composable NeRF, Rank-residual Decomposition NeRF

## Overview
CCNeRF is a neural field representation that enables efficient compression and composition of 3D scenes by learning a hybrid tensor rank decomposition of the scene volume without using neural networks for rendering [S1]. Unlike NeRF variants that rely on a shared MLP renderer (e.g., NSVF) or hybrid tensor-MLP approaches (e.g., TensoRF), CCNeRF models the radiance field *only* with tensor rank decomposition, preserving low-rank approximation properties to allow dynamic model size adjustment via rank truncation and arbitrary composition via rank concatenation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D images with known camera poses $(o, d)$ used to train the decomposition [S1].
*   **Output:** A compressed, composable 3D scene representation consisting of rank components and a weight matrix, capable of rendering colors $\hat{C}(r)$ for any ray $r$ [S1].

**Data Structures:**
The model represents a 3D scene as a 4D feature volume (density $\sigma$ and color $c$) decomposed into:
1.  **Rank Components:** A set of vectors or matrices [S1]. The method supports a hybrid decomposition:
    *   **Vector-based (CP):** Factor matrices $U^x, U^y, U^z$ for dimensions $x, y, z$ [S1].
    *   **Matrix-based (Triple Plane):** Factor matrices $\mathcal{U}^{xy}, \mathcal{U}^{yz}, \mathcal{U}^{zx}$ [S1].
    *   The ratio of vector- to matrix-based components is controllable [S1].
2.  **Rank Weight Matrix:** A matrix storing weights for different feature channels, mapping the decomposed components to the final output values [S1].

**Numbered Steps:**
1.  Initialize the decomposition components [G].
2.  During optimization, employ a **rank-residual learning strategy** to encourage lower-rank components to preserve the primary information of the scene, while higher-rank components capture residuals [S1].
3.  Query a 3D coordinate by projecting it into the decomposed vectors or matrices [S1].
4.  Perform weighted interpolation using the stored rank weights matrix to compute the density $\sigma$ and color $c$ at the coordinate [S1].
5.  To compress, apply an empirical **sort-and-truncate strategy** to sort rank components by importance and truncate them to a targeted rank $R_{target}$ [S1].
6.  To compose multiple models, concatenate their rank components along the rank dimension [S1].
7.  Record a transformation matrix for each object to control its position and orientation in the composed scene [S1].

**Formulas:**
The volume rendering equation computes the pixel color $\hat{C}(r)$ for a ray $r$ originating at $o$ with direction $d$, sampled at positions $t_i$:
$$ \hat{C}(r) = \sum_i T_i \alpha_i c_i $$
where:
*   $T_i = \prod_{j<i} (1 - \alpha_i)$ is the accumulated transmittance [S1].
*   $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity, with $\delta_i = t_{i+1} - t_i$ [S1].
*   $\sigma_i$ and $c_i$ are the density and color at sample $i$, obtained by querying the decomposed tensor [S1].

The underlying tensor decomposition (e.g., Tucker) for a 3D tensor $T \in \mathbb{R}^{H \times W \times D}$ is defined as:
$$ T_{i,j,k} = \sum_{p=1}^P \sum_{q=1}^Q \sum_{r=1}^R S_{p,q,r} U^x_{i,p} U^y_{j,q} U^z_{k,r} $$
where $S$ is the core tensor and $U^x, U^y, U^z$ are factor matrices [S1]. CCNeRF uses a hybrid variant where some factors are vectors (CP) and others are matrices (Triple Plane) [S1].

**Parameters:**
*   **Rank ($R$):** The number of components kept in the decomposition. Determines the trade-off between model size and rendering quality [S1].
*   **Hybrid Ratio:** The proportion of vector-based (CP) vs. matrix-based (Triple Plane) components [S1].

**Edge Cases and Pitfalls:**
*   **Truncation Optimality:** Standard truncated Higher-Order SVD (HOSVD) does not hold the optimal property of truncated SVD, yielding a quasi-optimal solution [S1].
*   **MLP Dependency:** Unlike TensoRF, CCNeRF avoids MLPs in the rendering path to preserve low-rank properties [S1]. Using MLPs would disturb the tensor rank decomposition and prevent compression/composition [S1].

## Operating characteristics
*   **Compression:** Achieves near-optimal low-rank approximation at any targeted rank without extra optimization, allowing dynamic trade-off between model size and quality [S1].
*   **Composition:** Supports arbitrary transformation and composition of different models by concatenating rank components, mitigating storage cost growth by compressing unimportant objects in the composed scene [S1].
*   **Rendering:** Does not use neural networks for rendering, which simplifies the pipeline and enables the composition capabilities [S1].
*   **Comparison:** Unlike NSVF, it does not use a shared renderer network [S1]. Unlike TensoRF, it does not use MLPs that prevent compression/composition [S1].

## Background
CCNeRF was introduced by Jiaxiang Tang, Xiaokang Chen, Jingbo Wang, and Gang Zeng from Peking University and the Chinese University of Hong Kong [S1]. The work addresses the difficulty of manipulating implicit NeRF representations, which are often restricted by shared renderer networks or suffer from large model sizes [S1]. It builds on the low-rank approximation properties of SVD and tensor decomposition techniques like Tucker and CP decomposition [S1]. The method was published in arXiv:2205.14870v2 on October 11, 2022 [S1].

## Sources
[S1] Compressible-Composable NeRF Via Rank-Residual Decomposition, https://doi.org/10.52202/068431-1076, fetched 2026-10-26
