# Edit-NeRF

Also called: EditNeRF

## Overview
Edit-NeRF is a pioneering method for editing implicit radiance fields by introducing a conditional neural field with latent vectors for shape and appearance to facilitate user-directed local edits [S2, S3]. It solves the problem of modifying 3D scenes by formulating editing as a joint optimization problem of NeRF network parameters and latent codes using Gradient-Latent Optimization (GLO) [S1]. It differs from its siblings [Instruct-NeRF2NeRF](12265-instruct-nerf2nerf.md) and [SINE](12350-sine.md) by explicitly modeling shape and appearance deformations through learnable latent codes and modular network components, rather than relying on 2D diffusion priors or cyclic geometric constraints [S1, S2].

## How it works
**Inputs and Outputs:**
* **Inputs:** A set of training images of an object category and user-provided image conditioning (e.g., reference images for shape or texture) to guide the latent codes [S1, S3].
* **Outputs:** An edited Neural Radiance Field (NeRF) capable of rendering the scene with the specified modifications [G].

**Data Structures:**
The model architecture consists of two coupled networks [S1]:
1. **Shared Shape Network ($F_{share}$):** A category-specific network that is not conditioned on instance-specific latent codes, acting as a deformation field [S1].
2. **Instance-Specific Shape Network ($F_{inst}$):** Conditioned on a shape latent code $z_s$ to capture instance-specific geometry variations [S1].
3. **Color/Appearance Network:** Conditioned on an appearance latent code $z_a$ (or $z_c$) to handle color and texture variations [S1, S3].
4. **Latent Codes:** Shape latent code $z_s$ and appearance/Color latent code $z_a$ (or $z_c$) [S1, S3].
Fields, sizes, and bit packing are not given in the sources [S1, S3].

**Numbered Steps:**
1. **Training Phase:** Train the model on multiple instances of the same object category to learn underlying part features in an unsupervised manner [S3].
2. **Optimization Loop (GLO):** The editing process is formulated as a joint optimization of the NeRF MLP weights and the latent codes $z_s, z_a$ [S1]. The optimization proceeds in three stages [S1]:
    a. Optimize photometric loss with respect to the latent codes $z_s, z_a$ while keeping MLP weights fixed [S1].
    b. Optimize photometric loss with respect to the MLP weights while keeping latent codes fixed [S1].
    c. Jointly optimize both latent codes and MLP weights [S1].
3. **Rendering:** For a ray $\mathbf{r}$, the color is computed using the volumetric rendering integral, conditioned on the shape and color latent codes $z_s$ and $z_c$ [S3]:
$$
\hat{C}(\mathbf{r}, z_s, z_c) = \sum_{i=1}^{N} c_i \alpha_i \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right)
$$
where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $\sigma_i$ is the density, $c_i$ is the color, and $\delta_i$ is the distance between samples [S3]. The density $\sigma$ and color $c$ are outputs of the conditional networks conditioned on $z_s$ and $z_c$ respectively [S3].
4. **User Guidance:** User input (2D image shape/texture) is used to initialize or guide the latent codes $z_s$ and $z_c$, propagating the edits to the 3D space [S3].

**Parameters:**
* $z_s, z_c$: Latent vectors. Dimensions are not specified in the sources [S1, S3].
* $N$: Number of samples per ray [G].
Typical values are not given in the sources [S1, S3].

**Edge Cases and Pitfalls:**
* **Limited Shape Operations:** The method only supports adding or deleting local parts of an object [S3].
* **Speed:** The editing process is slow due to the iterative optimization nature of the editing process [S3].

## Subtopics

### [Instruct-NeRF2NeRF](12265-instruct-nerf2nerf.md)
A diffusion-based method that iteratively updates the training dataset with edited images and retrains the NeRF, bypassing explicit 3D deformation fields.

### [SINE](12350-sine.md)
A method that modifies a single view and propagates changes using cyclic constraints and a proxy mesh for geometric accuracy.

## Operating characteristics
* **Time Complexity:** Slow due to the iterative optimization nature of the editing process [S3].
* **Memory Complexity:** Requires storing latent codes for each instance and the parameters for the shared and instance-specific networks [S1].
* **Strengths:** Enables user-directed local edits for color adjustments or selective removal of shape parts within specific object categories [S2].
* **Limitations:** Limited capability in shape operations (only local add/delete); slow editing process [S3].
* **When to use:** When explicit user control over local shape and appearance edits is required for a specific object category [G].
* **When not to use:** When global deformation or complex shape manipulation is needed, or when real-time editing is required [G].

## Background
Edit-NeRF was proposed by Liu et al. in 2021 [S3]. It is the first method to execute user-controlled deformation models on NeRF, proposing a modular network's conditional radiance field to guide model editing [S3]. It builds on the standard NeRF architecture by introducing conditional latent codes for shape and appearance [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
