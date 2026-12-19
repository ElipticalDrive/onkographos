# WildGaussians

Also called: Splatting in the Wild images with Appearance-conditioned Gaussians

## Overview
WildGaussians extends 3D Gaussian Splatting (3DGS) to handle "in-the-wild" photo collections characterized by varying illumination, occlusions, and transient objects [S2, S4]. It addresses standard 3DGS's lack of shared parameters across views by integrating robust DINO features for uncertainty modeling and a lightweight appearance modeling module [S1, S2]. Unlike NeRF-based methods that condition a global MLP on per-image embeddings, WildGaussians uses per-Gaussian and per-image embeddings to predict an affine transformation of the base color, preserving real-time rendering speeds [S2]. It sets itself apart from sibling methods like GauHuman and SplattingAvatar by focusing on unconstrained static scene reconstruction with transient occluders rather than dynamic human avatars or mesh-aligned bodies [S2, S4].

## How it works
**Inputs:** A set of $N$ images $\{I_j\}_{j=1}^N$ with known camera poses or projection matrices [S2].
**Outputs:** A set of 3D Gaussians $\{G_i\}$ optimized for static scene reconstruction, with an optional "baked" representation for fast rendering [S2, S4].

**Data Structures:**
1. **3D Gaussian $G_i$:** Mean $\mu_i \in \mathbb{R}^3$, positive semi-definite covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, opacity $\alpha_i \in [0, 1]$, view-dependent color $c_i$ parametrized by spherical harmonics (SH) [S2].
2. **WildGaussians Variant:** Per-Gaussian trainable appearance embedding $e_i \in \mathbb{R}^{24}$ and per-image trainable embedding $l_j \in \mathbb{R}^{24}$ [S2, S4].
3. **SWAG Variant:** Hash Grid encoding $emb(x)$ for Gaussian centers, per-image trainable embedding $l_I \in \mathbb{R}^{24}$ [S4].
4. **Appearance MLP $F_\theta$:** A multi-layer perceptron (3 layers, 64 hidden units) [S4].
5. **Uncertainty Predictor:** A trainable affine transformation taking DINO features as input to predict a per-pixel uncertainty mask [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_wild_gaussians_variant(images, camera_poses, variant="wildgaussians"):
    # 1. Initialization
    gaussians = init_gaussians_from_sfm()  # [G] Standard 3DGS initialization from point cloud
    per_image_embeddings = [torch.randn(24) for _ in images]  # [S4]
    if variant == "wildgaussians":
        per_gaussian_embeddings = [torch.randn(24) for _ in gaussians]  # [S2]
    else:  # SWAG
        hash_grid = HashGrid(num_levels=12, coarsest_res=16, finest_res=2048, table_size=2**19)  # [S4]

    appearance_mlp = MLP(hidden_dims=[64, 64, 64])  # [S4]
    uncertainty_predictor = Linear(in_features=DINO_FEATURE_DIM, out_features=1)  # [S2]

    for epoch in range(MAX_EPOCHS):
        for j, I_j in enumerate(images):
            # 2. Feature Extraction
            D_gt = extract_dino_v2_features(I_j)  # [S2]

            # 3. Rendering & Appearance Modeling
            sigma_2d = project_covariance(gaussians.Sigma, camera_poses[j].W)  # [S2]
            mu_2d = project_mean(gaussians.mu, camera_poses[j].W)  # [G]
            c_base = compute_sh_color(gaussians.SH_coeffs, ray_directions)  # [G]

            if variant == "wildgaussians":
                affine_params = appearance_mlp(c_base, per_gaussian_embeddings, per_image_embeddings[j])  # [S2]
                c_modulated = apply_affine_transform(c_base, affine_params)  # [S2]
                alpha_final = gaussians.alpha  # [S2]
            else:  # SWAG
                emb_x = hash_grid.encode(gaussians.mu)  # [S4]
                c_modulated, delta_alpha_param = appearance_mlp(c_base, emb_x, per_image_embeddings[j])  # [S4]
                U = torch.rand_like(delta_alpha_param)  # [S4]
                delta_alpha = torch.sigmoid(1.0/0.1 * (torch.log(torch.abs(delta_alpha_param)) + torch.log(U) - torch.log(1-U)))  # [S4]
                alpha_final = torch.clamp(gaussians.alpha - delta_alpha, min=0)  # [S4]

            # Alpha compositing
            C_hat = alpha_composite_gaussians(mu_2d, sigma_2d, c_modulated, alpha_final)  # [G] Standard 3DGS compositing

            # 4. Uncertainty Modeling
            D_rendered = extract_dino_v2_features(C_hat)  # [S2]
            cosine_sim = cosine_similarity(D_gt, D_rendered)  # [S2]
            M_j = torch.sigmoid(uncertainty_predictor(D_gt))  # [S2]

            # 5. Loss Computation
            loss_dssim = compute_dssim(C_hat, I_j)  # [S2]
            loss_l1 = compute_l1(C_hat, I_j)  # [S2]
            loss = lambda_dssim * loss_dssim + (1 - lambda_dssim) * loss_l1  # [S2]
            loss = loss * M_j  # [S2]

            # 6. Optimization
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    # 7. Baking & Transient Separation
    if variant == "wildgaussians":
        baked_gaussians = bake_appearance(gaussians, appearance_mlp, per_image_embeddings)  # [S2]
    else:  # SWAG
        transient_mask = torch.var(delta_alpha, dim=0) != 0  # [S4]
        static_gaussians = gaussians[~transient_mask]  # [S4]
        baked_gaussians = static_gaussians  # [S4]
    return baked_gaussians
```

**Formulas:**
* **2D Covariance Projection:** $\Sigma'_i = J_W \Sigma_i W^T J_{1:2,1:2}^T$, where $J$ is the Jacobian of an affine approximation of the projection, $W$ is the viewing transformation, and $(\cdot)_{1:2,1:2}$ denotes the first two rows and columns [S2].
* **WildGaussians Loss:** $L_{3DGS} = \lambda_{dssim} DSSIM(\hat{C}, C) + (1 - \lambda_{dssim}) \|\hat{C} - C\|_1$, where $\hat{C}$ are predicted colors, $C$ are ground truth colors, and $\lambda_{dssim}$ is a weighting factor [S2].
* **SWAG Image-Dependent Color:** $c^I = F_\theta(c, emb(x), l_I)$, where $c$ is the Gaussian color, $emb(x)$ is the positional encoding of the center, and $l_I$ is the image embedding [S4].
* **SWAG Opacity Variation Sampling:** $\Delta \tilde{\alpha}^I = \text{sigmoid} \left[ \frac{1}{T} \left( \log(|\Delta \alpha^I|) + \log(U) - \log(1-U) \right) \right]$, where $U \sim \text{Uniform}(0,1)$ and $T$ is temperature [S4].
* **SWAG Final Opacity:** $\alpha^I = \max(\alpha - \Delta \tilde{\alpha}^I, 0)$, where $\alpha$ is the base Gaussian opacity [S4].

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

### SWAG Variant
Uses a Hash Grid encoding for Gaussian centers and predicts opacity variation via Binary Concrete distribution to separate static and transient Gaussians.

## Operating characteristics
* **Time Complexity:** Training is one order of magnitude faster than previous implicit methods (NeRF-W, Ha-NeRF, CR-NeRF, RefinedFields) [S4]. Rendering speed matches standard 3DGS (real-time) after baking [S2].
* **Memory Complexity:** Requires storage for per-Gaussian embeddings and per-image embeddings. The Hash Grid variant (SWAG) adds memory for the hash table ($2^{19}$ entries) [S4].
* **Performance:** Improves 3DGS PSNR by an average margin of 5.01 dB on Phototourism scenes and 5 dB on NeRF-OSR benchmark [S4].
* **Strengths:** Handles varying illumination and transient occluders; maintains real-time rendering; robust to unconstrained photo collections [S1, S2].
* **Limitations:** May over-construct static geometry in complex scenes; requires careful tuning of uncertainty masking [S4].
* **When to use:** Reconstruction of static scenes from in-the-wild photo collections with transient objects and varying lighting [S2].

## Background
WildGaussians was introduced to address the challenges of 3D reconstruction from unconstrained "in-the-wild" images, which often contain occlusions, transient objects, and varying illumination [S2]. Standard 3DGS struggles with these conditions due to its explicit representation and lack of shared parameters across views [S2]. The method builds on the 3DGS framework [S2] and integrates concepts from NeRFs, such as per-image embeddings, but adapts them to the explicit Gaussian representation to maintain rendering speed [S2]. It leverages robust DINO features for uncertainty modeling to handle occluders effectively [S2].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] WildGaussians: 3D Gaussian Splatting in the Wild, https://arxiv.org/abs/2407.08447, fetched 2026-10-26
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] SWAG: Splatting in the Wild images with Appearance-conditioned Gaussians, https://doi.org/10.48550/arXiv.2403.10427, fetched 2026-10-29
