# Static-Dynamic Factorization Regularization

Also called: Lslo(r), Static-Dynamic Density Regularization

## Overview
Static-Dynamic Factorization Regularization enforces a physically plausible scene decomposition by encouraging the spatial ratio of static to dynamic density to be binary (0 or 1) [S1]. This ensures that any point in space is occupied by either static or dynamic objects, but not both [S1]. It builds on [Plenoxels regularization ablation](901-plenoxels-regularization-ablation.md) by adding a regularization term $\mathcal{L}_{reg}$ weighted by $\lambda_{reg}$ to the standard reconstruction loss $\mathcal{L}_{recon}$ [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Spatial coordinates $\mathbf{x}$, time $t$, ray $\mathbf{r}$, and optionally a binary segmentation mask $M(\mathbf{x})$ indicating static regions [S2, unofficial].
*   **Output:** Regularization loss value $\mathcal{L}_{slo}(\mathbf{r})$ [S1].

**Data Structures:**
*   **Static Density Field:** $\sigma_s(\mathbf{x}, t)$, representing density not conditioned on deformation [S2, unofficial].
*   **Dynamic Density Field:** Represents density conditioned on deformation [S2, unofficial].

**Steps:**
1. Estimate a second static volume that is not conditioned on the deformation [S2, unofficial].
2. Introduce soft regularization losses to constrain static scene content [S2, unofficial].
3. Train the static NeRF on observations that do not contain moving and deforming parts with the help of a binary segmentation mask [S2, unofficial].
4. For each sampled point along a ray, compute the spatial ratio of static to dynamic density [S1].
5. Apply the regularization loss to encourage this ratio to be either 0 or 1 [S1].

**Formula:**
The source provides the term as $\mathcal{L}_{slo}(\mathbf{r}) = \sum_{t_0 \in [t-1,t+1]} \sigma_s^{t_0}(\mathbf{x}, t)$ [S1]. The exact equation structure is not fully recoverable from the garbled PDF text [S1]. Based on the surrounding text, it regularizes the magnitude of predicted scene flow vectors to encourage the scene to be static, and enforces the spatial ratio of static to dynamic density to be binary (0 or 1) [S1].

**Parameters:**
*   $\lambda_{reg}$: Weight for the regularization term. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundaries:** The method relies on accurate binary segmentation masks for training the static volume [S2, unofficial].

## Subtopics

### Static-Dynamic Factorization
This variant estimates a second static volume that is not conditioned on the deformation [S2, unofficial]. It introduces soft regularization losses to constrain static scene content [S2, unofficial]. A key aspect is training the static NeRF on observations that do not contain moving and deforming parts, using a binary segmentation mask as input [S2, unofficial]. This approach allows the static background to exploit multi-view clues from monocular input recordings across time [S2, unofficial].

## Operating characteristics
*   **Measured Performance:** Evaluated on the City-1M dataset, comprising 1.28 million images across 1700 videos gathered across a 105 km² urban area [S1].
*   **Strengths:** Enforces physically plausible scene decomposition, reducing artifacts from overlapping static and dynamic components [S1].
*   **Limitations:** Requires accurate binary segmentation masks for training the static volume [S2, unofficial]. The exact mathematical formulation of the loss is not fully clear from the sources [S1].
*   **When to Use:** When reconstructing dynamic scenes at large scales where enforcing physically plausible decomposition is beneficial [S1].

## Background
The method is applied within the SUDS framework for large-scale urban dynamic scenes [S1]. It builds on prior approaches that estimate a separate static volume or use soft regularization losses to handle static backgrounds [S2, unofficial]. The optimization uses the RMSProp optimizer to handle the high-dimensional, non-convex nature of the problem [S1].

## Sources
[S1] SUDS: Scalable Urban Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.01191, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
