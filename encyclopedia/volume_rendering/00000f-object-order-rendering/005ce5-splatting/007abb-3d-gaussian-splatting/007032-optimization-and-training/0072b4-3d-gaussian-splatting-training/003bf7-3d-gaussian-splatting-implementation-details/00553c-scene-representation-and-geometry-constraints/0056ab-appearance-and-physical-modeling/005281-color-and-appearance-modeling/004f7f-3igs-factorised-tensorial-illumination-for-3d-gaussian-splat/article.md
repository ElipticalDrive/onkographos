# 3iGS (Factorised Tensorial Illumination for 3D Gaussian Splatting)
## Overview
3iGS enhances 3D Gaussian Splatting (3DGS) by modeling outgoing radiance as a function of a continuous local illumination field and individual Gaussian BRDF attributes, rather than optimizing outgoing radiance in isolation [S1]. It solves the problem of inaccurate specular view-dependent effects in scenes with reflective surfaces by decoupling diffuse color from view-dependent specular highlights [S1]. Unlike vanilla 3DGS, which uses fixed spherical harmonics for view-dependent effects lacking physical interpretability, 3iGS provides a physically grounded representation by explicitly modeling incident illumination via factorized tensors and material properties via BRDF features [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A sparse point cloud (from SfM) or random initialization; multi-view images for optimization [S1].
*   **Output:** A set of 3D Gaussians with optimized parameters and a rendered image sequence [S1].

**Data Structures:**
1.  **3D Gaussian $i$:**
    *   Mean $\mu_i \in \mathbb{R}^3$: Position [S1].
    *   Opacity $\alpha_i \in \mathbb{R}$: Gaussian transparency parameter [S1].
    *   Scaling $S_i \in \mathbb{R}^3$ and Rotation $R_i \in \mathbb{R}^{3 \times 3}$: Used to derive covariance $\Sigma_i = R_i S_i S_i^T R_i^T$ [S1].
    *   Diffuse Color $\mathbf{c}_{d,i} \in \mathbb{R}^3$: Constant base color [S1].
    *   BRDF Features $\rho_i$: Repurposed 16x3 SH coefficients from 3DGS as BRDF feature channels, plus 4 additional parameters for base colour and roughness for IDE view-directional encoding [S1].
2.  **Illumination Grid $\mathcal{G}_l$:**
    *   Represented using compact factorized tensors [S1].
    *   Resolution: Coarse grid of $150^3$ voxels [S1].
    *   Structure: Vector-matrix spatial factorization with $R_L$ feature channels [S1].

**Numbered Steps:**

1.  **Covariance Transformation:**
    Compute the 2D covariance matrix $\Sigma'$ in screen space for rasterization [S1]. Given the viewing transformation matrix $W$ and the affine approximation of the projective transformation $J$:
    $$ \Sigma' = J W \Sigma W^T J^T $$
    where $\Sigma = R S S^T R^T$ [S1].

2.  **Illumination Query:**
    For each Gaussian $i$ at mean coordinate $\mathbf{x}_i$, compute the incoming illumination $L_i$ by interpolating from the learnable factorized tensor illumination grid $\mathcal{G}_l$:
    $$ \mathcal{G}_l : \{ \mathbf{x}_i \} \mapsto L_i $$
    The grid is formulated as:
    $$ \mathcal{G}_l = \sum_{r=1}^{R_L} \mathbf{A}_{L,r}^X \circ \mathbf{b}_{3r-2} + \mathbf{A}_{L,r}^Y \circ \mathbf{b}_{3r-1} + \mathbf{A}_{L,r}^Z \circ \mathbf{b}_{3r} $$
    where $\mathbf{A}$ are feature tensors and $\mathbf{b}$ are feature vectors [S1].

3.  **Specular Color Computation:**
    Shade each Gaussian by mapping the viewing direction $\omega_o$ (encoded with Integrated Directional Encoding, IDE), the Gaussian's BRDF features $\rho_i$, and the incoming illumination $L_i$ to the specular color $\mathbf{c}_s$ via a neural network $\mathcal{F}$:
    $$ \mathcal{F} : \{ \rho_i, L_i, \omega_o \} \mapsto \mathbf{c}_s $$
    [S1].

4.  **Radiance Assembly:**
    Compute the final outgoing radiance $\mathbf{c}(\omega_o)$ by linearly adding the diffuse color $\mathbf{c}_d$ and the specular color $\mathbf{c}_s(\omega_o)$:
    $$ \mathbf{c}(\omega_o) = \mathbf{c}_d + \mathbf{c}_s(\omega_o) $$
    [S1].

5.  **Rasterization:**
    Render the scene using the alpha-blending rasterization pipeline [S1]. For a pixel $u$, the color $\hat{\mathbf{C}}$ is the sum of $N$ ordered Gaussians:
    $$ \hat{\mathbf{C}} = \sum_{i \in N} T_i g_i(\mathbf{u} | \mu', \Sigma') \alpha_i \mathbf{c}_i $$
    where $T_i = \prod_{j=1}^{i-1} (1 - g_j(\mathbf{u} | \mu', \Sigma') \alpha_j)$ is the transmittance, and $g_i$ is the 2D Gaussian function centered at $\mu'$ with covariance $\Sigma'$ [S1].

6.  **Optimization Training Strategy:**
    *   **Phase 1 (Iterations 0–3,000):** Train the model using only the diffuse color $\mathbf{c}_d$ [S1].
    *   **Phase 2 (Iterations 3,000–30,000):** Add specular colors $\mathbf{c}_s$ to the Gaussians [S1].
    *   **Grid Boundary Management:** Define an initial boundary encapsulating the scene bounding box [S1]. Midway through training, shrink the illumination grid to fit the Gaussians and resample the grid with the same number of voxels [S1].

7.  **Loss Function:**
    Minimize the combined loss:
    $$ \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}} $$
    with $\lambda = 0.2$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def ide_encode(view_direction):
    # Standard Integrated Directional Encoding applied to view direction [G]
    return np.asarray(view_direction, dtype=np.float32)

def neural_network_F(features):
    # Minimal feedforward network mapping features to specular color [G]
    W1 = np.random.randn(32, features.shape[-1]).astype(np.float32)
    b1 = np.zeros(32, dtype=np.float32)
    W2 = np.random.randn(3, 32).astype(np.float32)
    b2 = np.zeros(3, dtype=np.float32)
    h = np.maximum(0, features @ W1.T + b1)
    return np.tanh(h @ W2.T + b2)

def compute_illumination(grid_components, gaussian_mean):
    # Interpolate from factorized tensor grid G_l at x_i using standard trilinear interpolation [G]
    # grid_components: dict with keys 'A_X', 'A_Y', 'A_Z', 'b', 'R_L'
    L = np.zeros(3, dtype=np.float32)
    for r in range(grid_components['R_L']):
        idx_b = 3 * r
        # Trilinear interpolation on each factor tensor along its respective axis
        A_X_interp = np.interp(gaussian_mean[0], grid_components['A_X'][r][0], grid_components['A_X'][r][1])
        A_Y_interp = np.interp(gaussian_mean[1], grid_components['A_Y'][r][0], grid_components['A_Y'][r][1])
        A_Z_interp = np.interp(gaussian_mean[2], grid_components['A_Z'][r][0], grid_components['A_Z'][r][1])
        b_vec = grid_components['b'][idx_b:idx_b+3]
        L += A_X_interp * b_vec[0] + A_Y_interp * b_vec[1] + A_Z_interp * b_vec[2]
    return L

def compute_specular(brdf_features, illumination, view_direction):
    ide_view = ide_encode(view_direction)
    input_features = np.concatenate([brdf_features, illumination, ide_view])
    c_s = neural_network_F(input_features)
    return c_s

def render_gaussians(gaussians, camera_params, illumination_grid, H, W):
    image = np.zeros((H, W, 3), dtype=np.float32)
    # Sort by camera-space depth
    depths = np.array([np.dot(g.mu, camera_params.view_dir) for g in gaussians])
    sorted_indices = np.argsort(depths)
    
    transmittance = np.ones((H, W), dtype=np.float32)
    for idx in sorted_indices:
        g = gaussians[idx]
        Sigma = g.R @ np.diag(np.square(g.S)) @ g.R.T
        Sigma_prime = camera_params.J @ camera_params.W @ Sigma @ camera_params.W.T @ camera_params.J.T
        Sigma_inv = np.linalg.inv(Sigma_prime)
        mu_prime = (camera_params.J @ camera_params.W @ np.concatenate([g.mu, 1.0]))[:2]
        
        L_i = compute_illumination(illumination_grid, g.mu)
        c_s = compute_specular(g.rho, L_i, g.view_direction)
        c = g.c_d + c_s
        
        coords = np.stack(np.meshgrid(np.arange(W), np.arange(H), indexing='ij'), axis=-1).astype(np.float32)
        diff = coords - mu_prime
        exponent = -0.5 * np.sum(diff @ Sigma_inv * diff, axis=-1)
        splat = np.exp(exponent)
        
        contribution = splat * g.alpha * c
        image += transmittance[..., np.newaxis] * contribution
        transmittance *= (1.0 - splat * g.alpha)
        
    return image
```

**Parameters:**
*   **Tensorial Illumination Field Resolution:** $150^3$ voxels [S1].
*   **BRDF Features:** 16x3 SH coefficients repurposed from 3DGS, plus 4 additional parameters (base color and roughness) for IDE encoding [S1].
*   **Loss Weight $\lambda$:** 0.2 [S1].
*   **Training Iterations:** 30,000 steps [S1].
*   **Rank $R_L$:** Number of feature channels for the illumination tensor [S1].
*   **Neural Network $\mathcal{F}$:** Architecture details (layers, activation functions) are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Grid Boundary Management:** The method defines an initial boundary encapsulating the scene bounding box, and midway through training shrinks the illumination grid to fit the Gaussians and resamples it with the same number of voxels [S1].
*   **Training Schedule:** The method mandates training with only diffuse color for the first 3,000 iterations before adding specular colours [S1].
*   **Covariance Derivation:** The covariance matrix is derived from learned scaling $S$ and rotation $R$ via $\Sigma = RSS^TR^T$ to avoid semi-positive definite constraints during optimisation [S1].
*   **Strengths:** The method significantly enhances the accuracy of specular view-dependent effects in scenes with reflective surfaces while maintaining rapid training and rendering speeds [S1].

## Subtopics

### [Physically-Based 3D Gaussian Splatting](16738-physically-based-3d-gaussian-splatting.md)
Physically-Based 3D Gaussian Splatting (PBR 3DGS) is a framework that assigns physically interpretable rendering attributes to Gaussian primitives and evaluates the rendering equation to produce per-Gaussian PBR colors, replacing the view-dependent spherical harmonics used in vanilla 3DGS with a physical Bidirectional Reflectance Distribution Function (BRDF). It solves the problem of inverse rendering and relighting by enabling the simulation of complex lighting interactions, which vanilla 3DGS cannot natively represent due to its lack of physical material definitions. Unlike vanilla 3DGS, which uses $k$-order spherical harmonics for view-dependent effects that lack physical interpretability, this method provides physical interpretability by explicitly modeling albedo, roughness, and metalness.

### [Variational Quantum Circuit (VQC) for View-Dependent Encoding](17531-variational-quantum-circuit-vqc-for-view-dependent-encoding.md)
This method replaces or modulates classical Spherical Harmonics (SH) with a Variational Quantum Circuit (VQC) to model view-dependent radiance and opacity for 3D Gaussians, specifically targeting high-frequency specular effects and reducing artifacts like "floaters". It sets itself apart from its parent [3iGS](13977-3igs-factorised-tensorial-illumination-for-3d-gaussian-splat.md) by using quantum-inspired entanglement and Bloch sphere mapping for directional encoding, and from its sibling [Physically-Based 3D Gaussian Splatting](16738-physically-based-3d-gaussian-splatting.md) by relying on learned quantum parameterizations rather than explicit physical scattering models.

### [Appearance-Aware 3D Gaussian Splatting](18281-appearance-aware-3d-gaussian-splatting.md)
AAGS reconstructs static scenes from unconstrained, in-the-wild photo collections by decoupling intrinsic object properties from extrinsic appearance conditions (lighting and post-processing) and explicitly removing transient objects. Unlike NeRF-based methods (e.g., NeRF-W, Ha-NeRF) which model transients explicitly with high overhead, or SWAG which requires additional Gaussian training for transients, AAGS leverages 3D Gaussian Splatting's fast rendering to use a lightweight 2D visibility mask for transient exclusion.

### [Intrinsic Decomposition of 3D Gaussian Splats](19245-intrinsic-decomposition-of-3d-gaussian-splats.md)
This method decomposes a radiance field represented as 3D Gaussian splats into three independent sets of Gaussian primitives: albedo ($G_A$), shading ($G_S$), and view-dependent residual ($G_R$). It solves the problem of multi-view consistent editing of object textures by allowing users to modify albedo without altering lighting, which is difficult when intrinsic components are entangled in a single representation. Unlike prior work that optimizes a single set of Gaussians or an MLP for all intrinsic quantities, this approach uses separate layers to better capture the misaligned sharp details of each component.

### [LE3D](21732-le3d.md)
LE3D is a method for High Dynamic Range (HDR) view synthesis from noisy RAW images that enables real-time rendering and fast training by replacing 3D Gaussian Splatting's (3DGS) spherical harmonics with a Color MLP, using Cone Scatter Initialization for Structure-from-Motion (SfM) enrichment, and applying depth distortion and near-far regularizations. It differs from its parent [3iGS](13977-3igs-factorised-tensorial-illumination-for-3d-gaussian-splat.md) by focusing specifically on RAW input handling and nighttime scene reconstruction rather than factorized tensorial illumination modeling.

### [Normal-GS](24577-normal-gs.md)
Normal-GS is a rendering strategy for 3D Gaussian Splatting (3DGS) that integrates surface normals into both the forward and backward passes of the rendering pipeline to simultaneously enhance image quality and enable accurate surface normal estimation. It addresses the fundamental disconnect in standard 3DGS where normal vectors do not influence the alpha-blended color query. By re-parameterizing color into diffuse and specular components using Integrated Directional Illumination Vectors (IDIV) and Integrated Directional Encoding (IDE), it differs from methods that rely on a single global environment map.

## Operating characteristics
*   **Time Complexity:** Rendering speed is comparable to 3DGS as illumination information is pre-calculated and stored in the volumes, allowing fast evaluation [S1].
*   **Memory Complexity:** The illumination field uses 87.5% less voxels compared to TensoRF on synthetic datasets [S1]. The compact representation maintains a low memory footprint compared to the number of optimized Gaussians, which is often a magnitude order or more higher [S1].
*   **Measured Performance:** On the Shiny Blender dataset, 3iGS achieves an average PSNR of 27.51, SSIM of 0.930, and LPIPS of 0.045 [S1]. It surpasses 3DGS quantitatively and qualitatively on synthetic datasets like NeRF Blender and Shiny Blender, and demonstrates superior performance on real-world scenes like Tanks and Temples [S1].
*   **Strengths:** The method significantly enhances the accuracy of specular view-dependent effects in scenes with reflective surfaces while maintaining rapid training and rendering speeds [S1].
*   **Limitations:** Requires careful tuning of the training schedule (diffuse first, then specular) and mid-training grid boundary resampling [S1].
*   **When to Use:** Suitable for scenes with reflective surfaces where surface colours change dramatically across viewing angles [S1].
*   **When Not to Use:** Scenes where physical relighting is required (use PBR 3DGS instead) or where extreme compactness of the illumination field is not needed and simpler SH models suffice [G].

## Background
3iGS (Factorised Tensorial Illumination for 3D Gaussian Splatting) was introduced by Z.J. Tang and T.J. Cham [S1]. It builds upon the 3D Gaussian Splatting framework [S1] and draws inspiration from conventional computer graphics engines that use baking techniques for fast rendering [S1]. It addresses the limitations of vanilla 3DGS, which optimizes outgoing radiance in isolation without accounting for adjacent Gaussians or scene lighting conditions, leading to poor view-dependent effects [S1]. The method is distinct from GaussianShader, which uses global differentiable environment lights stored in cube maps, by representing incident illumination locally with grid-based tensors [S1].

## Sources
[S1] 3iGS: Factorised Tensorial Illumination for 3D Gaussian Splatting, https://core.ac.uk/works/391741134, fetched 2026-10-29
[S2] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
[S3] Splat and Replace: 3D Reconstruction with Repetitive Elements, https://doi.org/10.1145/3721238.3730727, fetched 2026-10-26
