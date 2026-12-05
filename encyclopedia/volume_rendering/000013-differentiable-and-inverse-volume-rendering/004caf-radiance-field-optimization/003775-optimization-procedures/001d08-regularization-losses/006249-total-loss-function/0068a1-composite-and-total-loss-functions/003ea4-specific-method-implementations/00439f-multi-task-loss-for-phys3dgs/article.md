# Multi-task Loss for Phys3DGS

Also called: Phys3DGS Total Loss

## Overview
The multi-task loss function for Phys3DGS [S1, unofficial] optimizes physically-based 3D Gaussian Splatting parameters for inverse rendering, specifically recovering albedo, metalness, roughness, and indirect illumination [S1, unofficial]. It distinguishes itself from standard 3DGS optimization by integrating a deferred rendering pipeline for PBR parameters and enforcing physical plausibility through bilateral smoothness and geometric regularization [S1, unofficial]. Siblings like [HybridNeRF Optimization Loss](6045-hybridnerf-optimization-loss.md) focus on hybrid representations and [CF Loss](10573-cf-loss.md) on color field consistency [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training images, camera poses, an initial mesh for geometric constraints, and hyperparameters $\lambda_{smooth}, \lambda_{o}, \lambda_{sc}, \lambda_{sr}$ [S1, unofficial].
*   **Outputs:** Optimized Gaussian attributes including position, covariance, opacity, base color (albedo), metalness, roughness, and spherical harmonic (SH) coefficients for indirect illumination [S1, unofficial].

**Data Structures:**
Gaussians store standard 3DGS attributes plus PBR-specific fields [S1, unofficial]:
*   `base_color`: RGB tensor, clamped to $[0, 1]$ [S1, unofficial].
*   `metalness`: Scalar tensor, clamped to $[0, 1]$ [S1, unofficial].
*   `roughness`: Scalar tensor, scaled and shifted to lie between $0.09$ and $1$ to prevent exceedingly strong specular reflectance [S1, unofficial].
*   `indirect_illumination`: SH coefficients for lighting [S1, unofficial].

**Total Loss Formula:**
The total loss is a weighted sum of six components [S1, unofficial]:

$$ L_{total} = L_{L1} + L_{PBR} + \lambda_{smooth} L_{smooth} + \lambda_{o} L_{o} + \lambda_{sc} L_{sc} + \lambda_{sr} L_{sr} $$

Where:
*   $L_{L1}$: Volume rendering loss (photometric difference between rendered and ground truth images) [S1, unofficial].
*   $L_{PBR}$: Photometric loss specific to the PBR rendering pipeline [S1, unofficial].
*   $L_{smooth}$: Bilateral smoothness loss applied to all BRDF parameters (albedo, metalness, roughness) [S1, unofficial].
*   $L_{o}$: Masked opacity regularization [S1, unofficial].
*   $L_{sc}$: Gaussian scale regularization [S1, unofficial].
*   $L_{sr}$: Surface regularization loss [S1, unofficial].
*   $\lambda_{smooth}, \lambda_{o}, \lambda_{sc}, \lambda_{sr}$: Hyperparameters controlling the relative importance of each regularizer [S1, unofficial].

**Optimization Steps:**
1.  **Initialization:** Initialize Gaussian positions using sparse point clouds (e.g., from SfM) [S2]. Initialize PBR parameters (albedo, metalness, roughness, SH coefficients) [S1, unofficial].
2.  **Clamping and Scaling:** Clamp `base_color` and `metalness` to $[0, 1]$ [S1, unofficial]. Scale and shift `roughness` to ensure values lie between $0.09$ and $1$ [S1, unofficial].
3.  **Rendering:** Render images using a deferred rendering pipeline that separates PBR parameter computation [S1, unofficial]. A non-parametric bilateral denoiser post-processes the PBR result to cope with low samples per point [S1, unofficial].
4.  **Loss Computation:** Compute $L_{L1}$ and $L_{PBR}$ based on the rendered output [S1, unofficial]. Compute $L_{smooth}$ as a bilateral smoothness loss on BRDF parameters [S1, unofficial]. Compute $L_{sr}$ to enforce Gaussians to stay near their original mesh triangles, preventing large vertex updates during back-propagation [S1, unofficial]. Compute $L_{o}$ and $L_{sc}$ for opacity and scale regularization [S1, unofficial].
5.  **Update:** Minimize $L_{total}$ using gradient descent [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_phys3dgs_loss(rendered_image, ground_truth_image, gaussians, mesh, lambda_smooth, lambda_o, lambda_sc, lambda_sr):
    # 1. Clamp and Scale PBR parameters
    base_color = [max(0.0, min(1.0, c)) for c in gaussians.base_color]
    metalness = [max(0.0, min(1.0, m)) for m in gaussians.metalness]
    # Scale and shift roughness to [0.09, 1]
    r_min, r_max = min(gaussians.roughness), max(gaussians.roughness)
    roughness = [0.09 + (r - r_min) * (1.0 - 0.09) / (r_max - r_min + 1e-8) for r in gaussians.roughness]

    # 2. Compute Rendering Losses
    # L_L1: Standard L1 loss between rendered and ground truth
    L_L1 = sum(abs(r - g) for r, g in zip(rendered_image, ground_truth_image)) / len(rendered_image)
    
    # L_PBR: Photometric loss from PBR pipeline
    L_PBR = sum(abs(r - g) for r, g in zip(rendered_image, ground_truth_image)) / len(rendered_image)

    # 3. Compute Regularization Losses
    # L_smooth: Bilateral smoothness loss on BRDF parameters
    def bilateral_smoothness_loss(params):
        # Standard bilateral filter on spatial gradients
        grad = [abs(params[i+1] - params[i]) for i in range(len(params)-1)]
        return sum(g**2 for g in grad) / len(grad)
    L_smooth = bilateral_smoothness_loss(base_color) + bilateral_smoothness_loss(metalness) + bilateral_smoothness_loss(roughness)
    
    # L_o: Masked opacity regularization
    L_o = sum(o**2 for o in gaussians.opacity) / len(gaussians.opacity)
    
    # L_sc: Gaussian scale regularization
    L_sc = sum(s**2 for s in gaussians.scale) / len(gaussians.scale)
    
    # L_sr: Surface regularization (Gaussians stay near mesh triangles)
    def surface_regularization(positions, mesh):
        # Compute minimum distance from Gaussian centers to mesh triangles
        # Implementation depends on mesh representation; sources do not specify exact distance metric [G]
        dists = [compute_distance_to_mesh(p, mesh) for p in positions]
        return sum(d**2 for d in dists) / len(dists)
    L_sr = surface_regularization(gaussians.positions, mesh)

    # 4. Combine Losses
    L_total = (L_L1 + L_PBR + 
               lambda_smooth * L_smooth + 
               lambda_o * L_o + 
               lambda_sc * L_sc + 
               lambda_sr * L_sr)
    
    return L_total
```

**Edge Cases and Pitfalls:**
*   **Degenerate Specular:** Without scaling roughness to $[0.09, 1]$, pixels may exhibit exceedingly strong specular reflectance [S1, unofficial].
*   **Mesh Instability:** Large gradients in HDR space can cause dramatic position shifts in mesh vertices [S1, unofficial]. The surface regularization loss $L_{sr}$ is critical to prevent this by anchoring Gaussians to the original mesh triangles [S1, unofficial].
*   **Low Samples:** A non-parametric bilateral denoiser post-processes the PBR result to cope with low samples per point in real-time rendering contexts [S1, unofficial].

## Subtopics

### Physical Losses
A method using explicit Gaussian radiance fields to create physically correct scenes, aiming to generate multi-object compositional scenes [S2]. It introduces "Physical Losses" to maintain correct contact relationships between objects, addressing the limited capability of explicit representations in modeling complex topological structures [S2].

## Operating characteristics
*   **Time Complexity:** Stage 1 (including mesh extraction) takes approximately 40k steps (30k for vanilla 3DGS, 10k for SDF regularization) and finishes within an hour on average [S1, unofficial].
*   **Hardware:** Experiments conducted on a single NVIDIA RTX 4090 GPU [S1, unofficial].
*   **Strengths:** Enables physically-based inverse rendering with relighting capabilities; maintains geometric stability via mesh anchoring [S1, unofficial].
*   **Limitations:** Dependent on the quality of the initial surface mesh; imperfect mesh quality can lead to degenerate cases despite regularization [S1, unofficial].

## Background
Phys3DGS was introduced to address the need for physically-based 3D Gaussian Splatting for inverse rendering [S1, unofficial]. It builds on the 3DGS representation but extends it with PBR parameters and a deferred rendering pipeline [S1, unofficial]. The method was developed to improve upon existing relightable 3DGS methods like Relit3DGS and GIR [S1, unofficial].

## Sources
[S1] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
