# Multi-task Loss for Phys3DGS

Also called: Phys3DGS Total Loss

## Overview
Phys3DGS defines a multi-task loss function to jointly optimize physically-based rendering (PBR) parameters and geometric regularization within a 3D Gaussian Splatting framework [S1, unofficial]. It distinguishes itself from standard photometric optimization by explicitly training albedo, metalness, roughness, and indirect illumination coefficients via a deferred rendering pipeline, while enforcing physical plausibility through bilateral smoothness and surface regularization [S1, unofficial].

## How it works
**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian $i$ stores position $\mathbf{p}_i$, covariance $\Sigma_i$ (or rotation/scale), opacity $\alpha_i$, base color (albedo) $\mathbf{c}_{base, i}$, metalness $m_i$, roughness $r_i$, and SH coefficients $\mathbf{c}_{indirect, i}$ for indirect illumination [S1, unofficial].
*   **Mesh:** A triangular mesh is used for surface regularization to constrain Gaussian positions [S1, unofficial].

**Parameters:**
*   $\lambda_{smooth}$: Weight for bilateral smoothness loss [S1, unofficial].
*   $\lambda_{o}$: Weight for opacity regularization [S1, unofficial].
*   $\lambda_{sc}$: Weight for Gaussian scale regularization [S1, unofficial].
*   $\lambda_{sr}$: Weight for surface regularization loss [S1, unofficial].
*   **Roughness Bounds:** Scaled and shifted to lie between $0.09$ and $1$ to prevent exceedingly strong specular reflectance [S1, unofficial].
*   **Clamping:** Base color and metallic values are clamped to $[0, 1]$ [S1, unofficial].

**Formulas:**
The total loss is defined as [S1, unofficial]:
$$ L_{total} = L_{L1} + L_{PBR} + \lambda_{smooth} L_{smooth} + \lambda_{o} L_{o} + \lambda_{sc} L_{sc} + \lambda_{sr} L_{sr} $$
Where:
*   $L_{L1}$: Volume rendering loss (photometric difference between rendered and ground truth images) [S1, unofficial].
*   $L_{PBR}$: Photometric loss specific to the PBR rendering pipeline [S1, unofficial].
*   $L_{smooth}$: Bilateral smoothness loss applied to all BRDF parameters (albedo, metalness, roughness) [S1, unofficial].
*   $L_{o}$: Masked opacity regularization [S1, unofficial].
*   $L_{sc}$: Gaussian scale regularization [S1, unofficial].
*   $L_{sr}$: Surface regularization loss (enforces Gaussians to stay near original mesh triangles) [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussians using a sparse point cloud (e.g., SfM) [S2]. Initialize PBR parameters (albedo, metalness, roughness, SH coefficients) [S1, unofficial].
2.  **Deferred Rendering:** Render the scene using the deferred PBR pipeline, computing indirect illumination using SH coefficients and applying BRDF models for base color, metalness, and roughness [S1, unofficial].
3.  **Loss Computation:**
    *   Compute $L_{L1}$ between the rendered image and ground truth [S1, unofficial].
    *   Compute $L_{PBR}$ as the photometric error in PBR space [S1, unofficial].
    *   Compute $L_{smooth}$ using a bilateral filter on BRDF parameters to ensure spatial smoothness while preserving edges [S1, unofficial].
    *   Compute $L_{o}$ for masked opacity regularization, $L_{sc}$ for Gaussian scale regularization, and $L_{sr}$ for surface regularization [S1, unofficial].
4.  **Parameter Clamping/Scaling:** Clamp base color and metalness to $[0, 1]$. Scale and shift roughness to $[0.09, 1]$ [S1, unofficial].
5.  **Optimization:** Minimize $L_{total}$ using gradient descent [S1, unofficial]. The surface regularization $L_{sr}$ back-propagates to prevent mesh vertices from undergoing dramatic position shifts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def compute_phys3dgs_loss(rendered_image, ground_truth_image, gaussians, mesh, hyperparams):
    # 1. Volume Rendering Loss (L_L1)
    L_L1 = sum(abs(rendered_image - ground_truth_image)) / len(rendered_image)
    
    # 2. PBR Photometric Loss (L_PBR)
    L_PBR = sum(abs(rendered_image - ground_truth_image)) / len(rendered_image)
    
    # 3. Bilateral Smoothness Loss (L_smooth)
    # Sources do not specify exact bilateral filter implementation [G].
    L_smooth = 0.0
    
    # 4. Masked Opacity Regularization (L_o)
    # Sources do not specify exact formula [G].
    L_o = 0.0
    
    # 5. Gaussian Scale Regularization (L_sc)
    # Sources do not specify exact formula [G].
    L_sc = 0.0
    
    # 6. Surface Regularization Loss (L_sr)
    # Enforces Gaussians to stay near original mesh triangles
    # Sources do not specify exact formula [G].
    L_sr = 0.0
    
    # Total Loss
    L_total = (L_L1 + L_PBR + 
               hyperparams.lambda_smooth * L_smooth + 
               hyperparams.lambda_o * L_o + 
               hyperparams.lambda_sc * L_sc + 
               hyperparams.lambda_sr * L_sr)
    
    return L_total

def update_gaussian_parameters(gaussians):
    # Clamp base color and metallic to [0, 1]
    gaussians.albedo = clamp(gaussians.albedo, 0, 1)
    gaussians.metalness = clamp(gaussians.metalness, 0, 1)
    
    # Scale and shift roughness to lie between 0.09 and 1
    gaussians.roughness = 0.09 + (1 - 0.09) * gaussians.roughness
```

## Subtopics

### Physical Losses
A method using explicit Gaussian radiance fields to create physically correct scenes, aiming to generate multi-object compositional scenes [S2]. It introduces "Physical Losses" to maintain correct contact relationships between objects, addressing the limited capability of explicit representations in modeling complex topological structures [S2].

## Operating characteristics
*   **Time Complexity:** Training involves two stages [S1, unofficial]. Stage 1 (vanilla 3DGS + SDF regularization) takes approximately 40k steps [S1, unofficial]. Stage 2 (PBR training) involves deferred rendering and BRDF optimization [S1, unofficial].
*   **Memory Complexity:** Requires storing additional Gaussian attributes (albedo, metalness, roughness, SH coefficients) [S1, unofficial].
*   **Performance:** Achieves high-quality novel view synthesis and relighting on synthetic scenes (e.g., TensoIR-Synthetic benchmark) [S1, unofficial].
*   **Strengths:** Physically plausible materials, relighting capability, robustness to mesh imperfections via regularization [S1, unofficial].
*   **Limitations:** Degenerate cases may occur due to imperfect mesh quality and large gradients in HDR space, requiring post-processing (bilateral denoiser) for real-time rendering [S1, unofficial].

## Background
Phys3DGS was introduced in the paper "Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering" [S1, unofficial]. It builds on 3D Gaussian Splatting [G] and integrates physically-based rendering principles. The method enables inverse rendering by optimizing material parameters and indirect illumination [S1, unofficial].

## Sources
[S1] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
