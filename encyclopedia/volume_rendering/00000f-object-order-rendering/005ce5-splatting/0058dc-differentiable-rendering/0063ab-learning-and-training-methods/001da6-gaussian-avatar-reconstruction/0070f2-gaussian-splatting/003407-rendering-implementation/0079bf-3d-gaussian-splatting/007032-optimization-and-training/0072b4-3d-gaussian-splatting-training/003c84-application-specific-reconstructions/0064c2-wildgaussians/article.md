# WildGaussians

Also called: Splatting in the Wild images with Appearance-conditioned Gaussians

## Overview
WildGaussians extends 3D Gaussian Splatting (3DGS) to handle "in-the-wild" photo collections characterized by varying illumination, occlusions, and transient objects [S2, S4]. It addresses standard 3DGS's lack of shared parameters across views by integrating robust DINO features for uncertainty modeling and a lightweight appearance modeling module [S1, S2]. Unlike NeRF-based methods that condition a global MLP on per-image embeddings, WildGaussians uses per-Gaussian and per-image embeddings to predict an affine transformation of the base color, preserving real-time rendering speeds [S2]. It sets itself apart from siblings like GauHuman and SplattingAvatar by focusing on unconstrained static scene reconstruction with transient occluders rather than dynamic human avatars or mesh-aligned bodies [S2, S4].

## How it works
**Inputs:** A set of $N$ images $\{I_j\}_{j=1}^N$ with known camera poses or projection matrices [S2].
**Outputs:** A set of 3D Gaussians $\{G_i\}$ optimized for static scene reconstruction, with an optional "baked" representation for fast rendering [S2, S4].

**Data Structures:**
1. **3D Gaussian $G_i$:** Mean $\mu_i \in \mathbb{R}^3$, positive semi-definite covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, opacity $\alpha_i \in [0, 1]$, view-dependent color $c_i$ parametrized by spherical harmonics (SH), and a per-Gaussian trainable appearance embedding $e_i \in \mathbb{R}^d$ [S2].
2. **Per-Image Embedding:** A trainable vector $l_j \in \mathbb{R}^{24}$ for each training image $j$ [S4].
3. **Appearance MLP $F_\theta$:** A multi-layer perceptron taking inputs $(c_i, e_i, l_j)$ and outputting parameters for an affine transformation of the base color (WildGaussians) or directly predicting image-dependent color and an opacity variation parameter (SWAG) [S2, S4].
4. **Uncertainty Predictor:** A trainable affine transformation taking DINO features as input to predict a per-pixel uncertainty mask [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_wild_gaussians(images, camera_poses):
    # 1. Initialization
    gaussians = initialize_from_sfm(images)  # [S2]
    per_image_embeddings = init_embeddings(len(images))  # [G]
    per_gaussian_embeddings = init_embeddings(len(gaussians))  # [G]
    appearance_mlp = MLP()  # [S2]
    uncertainty_predictor = AffineTransform()  # [S2]

    for epoch in range(max_epochs):
        for j, I_j in enumerate(images):
            # 2. Feature Extraction
            D_gt = extract_dino_v2(I_j)  # [S2]

            # 3. Rendering & Appearance Modeling
            # Project Gaussians to 2D image space
            sigma_2d = project_covariance(gaussians.covariance, camera_poses[j])  # [S2]
            # Compute base color via SH coefficients
            c_base = compute_sh_color(gaussians.color_coeffs, ray_directions)  # [S2]
            
            # Appearance MLP forward pass
            if method == "WildGaussians":
                affine_params = appearance_mlp(c_base, per_gaussian_embeddings, per_image_embeddings[j])  # [S2]
                c_modulated = apply_affine(c_base, affine_params)  # [S2]
            else:  # SWAG variant
                c_modulated, delta_alpha_param = appearance_mlp(c_base, per_gaussian_embeddings, per_image_embeddings[j])  # [S4]
                # Binary Concrete sampling for opacity variation
                U = sample_uniform(0, 1)  # [S4]
                delta_alpha = sigmoid(1/T * (log(abs(delta_alpha_param)) + log(U) - log(1-U)))  # [S4]
                alpha_final = max(gaussians.opacity - delta_alpha, 0)  # [S4]

            # Alpha compositing
            C_hat = alpha_composite(gaussians, c_modulated, sigma_2d)  # [S2]

            # 4. Uncertainty Modeling
            D_rendered = extract_dino_v2(C_hat)  # [S2]
            cosine_sim = cosine_similarity(D_gt, D_rendered)  # [S2]
            M_j = uncertainty_predictor(D_gt)  # [S2]

            # 5. Loss Computation
            loss_dssim = compute_dssim(C_hat, I_j)  # [S2]
            loss_l1 = compute_l1(C_hat, I_j)  # [S2]
            loss = lambda_dssim * loss_dssim + (1 - lambda_dssim) * loss_l1  # [S2]
            loss = apply_mask(loss, M_j)  # [S2]

            # 6. Optimization
            update_parameters(gaussians, per_image_embeddings, per_gaussian_embeddings, appearance_mlp, uncertainty_predictor, loss)  # [S2, S4]

    # 7. Baking
    baked_gaussians = bake_appearance(gaussians, appearance_mlp, per_image_embeddings)  # [S2]
    return baked_gaussians
```

**Parameters:**
* $\lambda_{dssim}$: Weighting factor for the DSSIM loss component [S2].
* $n$: Latent embedding size, set to $n=24$ [S4].
* $T$: Temperature for the Binary Concrete distribution (SWAG variant), set to $T=0.1$ to force a binary distribution from the start [S4].
* Hash Grid parameters (SWAG variant): Table size $2^{19}$, finest resolution $N_{max}=2048$, levels $L=12$, coarsest resolution $N_{min}=16$ [S4].

**Edge Cases and Pitfalls:**
* **Irreversible Geometry Loss:** Incorrect training signals (e.g., from occluders) can lead to irreversibly removing parts of the geometry due to 3DGS's engineered primitive growth and pruning process [S2].
* **Over-construction:** Failure cases include over-construction of static parts, specifically observed as black spots on roads in the Gate scene and fountain water in the Trevi Fountain scene [S4].
* **Affine Limitations:** Simple affine color transformations cannot model all appearance changes in in-the-wild scenarios; direct color prediction via MLP is required for complex variations [S4].
* **Evaluation Mode:** During evaluation, the uniform random variable $U$ in the Binary Concrete distribution is fixed at $0.5$ [S4].

## Subtopics

### [Dynamic Appearance Features Modeling](3776-dynamic-appearance-features-modeling.md)
Addresses global embedding limitations by extracting dynamic features from reference images and allowing per-Gaussian sampling from multiple feature maps to capture local highlights/shadows.

### [SWAG Variant](3777-swag-variant.md)
Uses a Hash Grid encoding for Gaussian centers and predicts opacity variation via Binary Concrete distribution to separate static and transient Gaussians.

## Operating characteristics
* **Time Complexity:** Training is one order of magnitude faster than previous implicit methods (NeRF-W, Ha-NeRF, CR-NeRF, RefinedFields) [S4]. Rendering speed matches standard 3DGS (real-time) after baking [S2].
* **Memory Complexity:** Requires storage for per-Gaussian embeddings and per-image embeddings. The Hash Grid variant (SWAG) adds memory for the hash table ($2^{19}$ entries) [S4].
* **Performance:** Improves 3DGS PSNR by an average margin of 5.01 dB on Phototourism scenes and 5 dB on NeRF-OSR benchmark [S4].
* **Strengths:** Handles varying illumination and transient occluders; maintains real-time rendering; robust to unconstrained photo collections [S1, S2].
* **Limitations:** May over-construct static geometry in complex scenes; requires careful tuning of uncertainty masking [S4].
* **When to use:** Reconstruction of static scenes from in-the-wild photo collections with transient objects and varying lighting [S2].
* **When not to use:** Dynamic human avatars (use GauHuman) or mesh-aligned bodies (use SplattingAvatar) [S2].

## Background
WildGaussians was introduced to address the challenges of 3D reconstruction from unconstrained "in-the-wild" images, which often contain occlusions, transient objects, and varying illumination [S2]. Standard 3DGS struggles with these conditions due to its explicit representation and lack of shared parameters across views [S2]. The method builds on the 3DGS framework [S2] and integrates concepts from NeRFs, such as per-image embeddings, but adapts them to the explicit Gaussian representation to maintain rendering speed [S2]. It leverages robust DINO features for uncertainty modeling to handle occluders effectively [S2].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] WildGaussians: 3D Gaussian Splatting in the Wild, https://arxiv.org/abs/2407.08447, fetched 2026-10-26
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] SWAG: Splatting in the Wild images with Appearance-conditioned Gaussians, https://doi.org/10.48550/arXiv.2403.10427, fetched 2026-10-29
