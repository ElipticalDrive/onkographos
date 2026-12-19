# Gaussian Splatting Photometric Stereo

Also called: GS-PS

## Overview
Gaussian Splatting Photometric Stereo (GS-PS) is a calibrated photometric stereo method that represents the scene exclusively using 3D Gaussians to estimate surface normals and albedo [S1][S2, unofficial]. It solves the inverse problem of recovering geometry from multi-light images by optimizing Gaussian parameters to minimize a combined photometric and normal regularization loss [S2, unofficial]. Unlike deep learning-based photometric stereo methods, GS-PS optimizes an explicit physical image formation model, making it more explainable [S1][S2, unofficial]. It differs from standard 3D Gaussian Splatting by incorporating normal alignment constraints derived from depth gradients to ensure the Gaussians align with the true object surface [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ calibrated images of a static scene under different known light directions. The images are typically pre-processed using a composite image $c(x, y) = \max\{I_1(x, y), I_2(x, y), \dots, I_n(x, y)\}$ to handle potential saturation or multi-exposure issues [S2, unofficial].
*   **Outputs:** Optimized 3D Gaussian parameters (position $\mu_i$, covariance $\Sigma_i$, color $c_i$, opacity $\alpha_i$) and an estimated normal map [S1][S2, unofficial].

**Data Structures:**
Each Gaussian $i$ stores:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S1][S2, unofficial].
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (or its rotation/scale decomposition) [S1][S2, unofficial].
*   Color $c_i$ (represented via spherical harmonics for view-dependent effects, though standard GS-PS assumes Lambertian materials for the core photometric stereo formulation) [S2, unofficial].
*   Opacity $\alpha_i \in [0, 1]$ [S1][S2, unofficial].
*   *Note:* Standard GS-PS does not explicitly store a normal vector $\mathbf{n}_i$ for each Gaussian in the base formulation described in [S1][S2, unofficial]; normals are derived implicitly or rendered via splatting if extended. However, the optimization relies on comparing rendered normals against target normals [S1][S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Initialize a set of 3D Gaussians to represent the scene [G].
2.  **Rendering:**
    *   **Depth Map:** Render a depth map $\hat{D}$ from the current Gaussian set [G].
    *   **Normal Map (Target):** Compute the target normal map $\mathbf{n}_{target}$ by calculating the gradient of the rendered depth map $\hat{D}$ [S1][S2, unofficial].
    *   **Normal Map (Rendered):** Render the normal map $\hat{\mathbf{n}}$ using alpha compositing. If explicit normals are not stored, this step may involve deriving normals from the Gaussian geometry or using an extended rendering pipeline that splats normals [S2, unofficial]. The standard alpha compositing for normals is:
        $$ \hat{\mathbf{n}}_{uv} = \frac{\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)}{\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)} $$
        where $M$ is the set of Gaussians contributing to pixel $(u,v)$ [S3, unofficial].
    *   **RGB Image:** Render the RGB image $\hat{I}$ using standard Gaussian splatting [S1][S2, unofficial].
3.  **Loss Calculation:**
    *   **Photometric Loss ($L_c$):** Calculate the L1 loss between the rendered image $\hat{I}$ and the input image $I$ [S1][S2, unofficial].
        $$ L_c = \| \hat{I} - I \|_1 $$
    *   **Normal Regularization Loss ($L_n$):** Calculate the difference between the splatted normal map $\hat{\mathbf{n}}$ and the target normal map $\mathbf{n}_{target}$ derived from the depth gradient [S1][S2, unofficial]. The loss typically combines L1 distance and cosine distance:
        $$ L_n = \| \hat{\mathbf{n}} - \mathbf{n}_{target} \|_1 + (1 - \hat{\mathbf{n}} \cdot \mathbf{n}_{target}) $$
        [S3, unofficial].
    *   **Total Loss:**
        $$ L = L_c + \lambda L_n $$
        where $\lambda$ is the weighting factor for the normal regularization term [S1][S2, unofficial].
4.  **Optimization:**
    *   Update Gaussian parameters ($\mu_i, \Sigma_i, c_i, \alpha_i$) using gradient descent to minimize $L$ [S1][S2, unofficial]. The exclusive use of Gaussians allows for efficient gradient calculation [S1].
5.  **Adaptive Density Control:**
    *   **Pruning:** Remove Gaussians that are too large or have opacity below a threshold [S1][S2, unofficial].
    *   **Splitting/Cloning:** Clone or split Gaussians in regions requiring more detail, following the standard 3D Gaussian Splatting densification procedure [S1][S2, unofficial].

**Parameters:**
*   $\lambda$: Weighting factor for the normal regularization term. Typical values are not explicitly given in the sources, but it balances photometric accuracy and geometric consistency [S1].

**Edge Cases and Pitfalls:**
*   **Cast Shadows:** The current model does not account for cast shadows, leading to high angular estimation errors in regions where cast shadows are present on many input images [S1][S2, unofficial]. Errors are concentrated in these shadowed regions [S1][S2, unofficial].
*   **Lambertian Assumption:** The method assumes Lambertian materials. Specularities may violate the photometric stereo model [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_gs_ps(images, light_directions, initial_gaussians, lambda_weight, max_steps):
    gaussians = initial_gaussians
    for step in range(max_steps):
        # 1. Rendering
        depth_map = render_depth(gaussians)
        target_normals = compute_gradient_normals(depth_map)
        rendered_normals = render_normals_alpha_composite(gaussians)
        rendered_rgb = render_rgb(gaussians)

        # 2. Loss Calculation
        photometric_loss = l1_loss(rendered_rgb, images)
        normal_loss = l1_loss(rendered_normals, target_normals) + cosine_loss(rendered_normals, target_normals)
        total_loss = photometric_loss + lambda_weight * normal_loss

        # 3. Optimization
        gradients = compute_gradients(total_loss, gaussians)
        update_parameters(gaussians, gradients)

        # 4. Adaptive Density Control
        prune_large_low_opacity(gaussians)
        split_clone_for_detail(gaussians)
    return gaussians

def render_normals_alpha_composite(gaussians):
    # Computes alpha-composited normal map per pixel
    # M is the set of Gaussians sorted by depth contributing to each pixel
    normal_map = zeros_like(rendered_rgb)
    for u, v in pixel_coordinates:
        M = get_contributing_gaussians(gaussians, u, v)
        numerator = sum(n_i * alpha_i * prod(1 - alpha_j for j in range(i)) for i, n_i, alpha_i in M)
        denominator = sum(alpha_i * prod(1 - alpha_j for j in range(i)) for i, alpha_i in M)
        normal_map[u, v] = numerator / denominator
    return normal_map
```

## Subtopics

### Optimization with Stochastic Solids
A variant that optimizes scenes using photometric loss, normal consistency loss, and multi-view regularization [S3, unofficial]. It retains the standard Gaussian Splatting approximation for RGB and normals but computes depth using a stochastic solid method (Eq. 10 in [S3, unofficial]) to provide denser supervision for optimization [S3, unofficial]. This setting significantly improves shape reconstruction accuracy [S3, unofficial]. Experiments are evaluated using half-resolution images [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   The method leverages the efficient rendering engine of Gaussian Splatting, allowing for efficient gradient calculation [S1].
*   Fully volumetric rendering for all modalities (RGB, normals, depth) is computationally expensive [S3, unofficial]. The variant using stochastic solids for depth reduces this cost by using standard splatting for RGB and normals [S3, unofficial].
*   Optimization time is significantly faster than implicit NeRF methods (e.g., >12h for NeRF on DTU dataset vs. much less for GS-PS variants) [S3, unofficial].

**Measured Performance:**
*   On the DiliGenT dataset (Bear, Cat, Pot1 objects with Lambertian materials), GS-PS achieved mean angular errors of:
    *   Cat: 8.13°
    *   Bear: 10.11°
    *   Pot1: 4.12°
    [S2, unofficial].
*   Comparison with other methods on DiliGenT:
    *   Baseline [12] (Woodham): Cat 8.41°, Bear 8.39°, Pot1 8.89° [S2, unofficial].
    *   DANINet [7]: Cat 4.73°, Bear 4.11°, Pot1 6.41° [S2, unofficial].
    *   Uni MS-PS [2]: Cat 3.45°, Bear 3.14°, Pot1 4.12° [S2, unofficial].
*   On the DTU dataset, the variant with stochastic solids achieves accuracy comparable to GeoSVR, with the best results among explicit Gaussian Splatting-based approaches [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** More explainable than deep neural network methods because it optimizes an explicit physical image formation model [S1][S2, unofficial]. More explainable than inverse rendering methods using small networks because the optimized parameters (Gaussians) have a geometric interpretation [S1][S2, unofficial]. Efficient gradient calculation due to exclusive use of Gaussians [S1].
*   **Limitations:** Does not account for cast shadows, leading to errors in shadowed regions [S1][S2, unofficial]. Assumes Lambertian materials [S1].

**When to Use:**
*   Use when an explicit, geometrically interpretable representation is required [S1][S2, unofficial].
*   Use when computational efficiency is important compared to volumetric methods [S3, unofficial].
*   Avoid when cast shadows are prevalent and cannot be pre-processed or masked [S1][S2, unofficial].

## Background
The method builds on the baseline photometric stereo method by Woodham [12] (1980) and the 3D Gaussian Splatting base method by Kerbl et al. [5] (2023) [S1]. It was introduced to leverage the efficiency and explicit representation of Gaussian Splatting for calibrated photometric stereo [S1]. The approach was tested on synthetic images generated with Blender and real-world datasets like DiliGenT [S1][S2, unofficial]. Future work includes handling specular materials and detecting/taking into account cast shadows [S1].

## Sources
[S1] Photometric Stereo Using Gaussian Splatting And Inverse Rendering, https://hal.science/hal-05553367v1, fetched 2026-10-26
[S2] Stéréophotométrie par Gaussian Splatting et rendu inverse, https://hal.science/hal-05151330v1, fetched 2026-10-26 (unofficial)
[S3] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
