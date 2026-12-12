# PBR-NeRF Joint Optimization

Also called: NeILF++-based inverse rendering, PBR-NeRF training phases

## Overview
PBR-NeRF Joint Optimization is a training procedure for physically based neural radiance fields that decouples geometry, material, and illumination estimation into three sequential phases before a final joint refinement [S1]. It solves the ill-posed inverse rendering problem by using explicit geometry priors to stabilize the SDF, then optimizing BRDF and incident light fields with physics-based constraints, and finally unifying all parameters [S1]. It differs from standard NeRF training by incorporating explicit surface normals, Eikonal regularization, and energy-conserving BRDF losses, and from NeILF++ by adding a dedicated geometry phase and joint optimization of the SDF with material parameters [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Multi-view RGB images, camera poses, and optionally a point cloud with normals (for datasets without ground-truth geometry like DTU) [S1].
*   **Outputs:** A NeRF SDF network $G(\mathbf{x})$, a BRDF MLP (Disney model parameters), and a NeILF MLP for incident light $L_i$ [S1].

**Data Structures**
*   **NeRF SDF Network:** MLP mapping 3D coordinates $\mathbf{x}$ to signed distance $G(\mathbf{x})$ and volume density/color features [S1].
*   **BRDF MLP:** MLP mapping surface position $\mathbf{x}$ and normal $\mathbf{n}$ to roughness $r$, metallicness $m$, and base color (albedo) [S1].
*   **NeILF MLP:** MLP mapping incident direction $\omega_i$ and position $\mathbf{x}$ to incident radiance $L_i(\mathbf{x}, \omega_i)$ [S1].
*   **Point Cloud:** Set of points $\{\mathbf{x}_{pcd}, \mathbf{n}_{pcd}\}$ used only in the Geometry phase for SDF initialization [S1].

**Formulas**
*   **Schlick Fresnel Approximation:**
    $$F(\boldsymbol{\omega}_o, \boldsymbol{\omega}_h; b, m) = F_0 + (1-F_0)(1 - \boldsymbol{\omega}_o \cdot \boldsymbol{\omega}_h)^5$$
    where $F_0 = 0.04(1-m) + bm$ [S1].
*   **Geometry Term (GGX):**
    $$G(\omega_i, \omega_o, \mathbf{n}; r) = G_1(\omega_i \cdot \mathbf{n}) G_1(\omega_o \cdot \mathbf{n})$$
    $$G_{\text{GGX}}(z; r) = \frac{2}{(2-r^2)z + r^2}$$
    [S1].
*   **Regularized Dirac Delta:**
    $$\delta_\epsilon(z) = \frac{\epsilon \pi^{-1}}{\epsilon^2 + z^2}$$
    [S1].

**Parameters**
*   $\lambda_{\text{NeRF}} = 1.0$ [S1].
*   $\lambda_{\text{Eik}} = 0.1$ (DTU), N/A (NeILF++) [S1].
*   $\lambda_{\text{Hess}} = 0.1$ (DTU), N/A (NeILF++) [S1].
*   $\lambda_{\text{surf}} = 0.01$ (DTU), N/A (NeILF++) [S1].
*   $\lambda_{\text{pcd}} = \text{N/A}$ (NeILF++), used for initialization in DTU [S1].
*   $\lambda_{\text{pbr}} = 1.0$ [S1].
*   $\lambda_{\text{smth}} = 0.5$ [S1].
*   $\lambda_{\text{ref}} = 0.1$ [S1].
*   $\lambda_{\text{cons}} = 0.01$ [S1].
*   $\lambda_{\text{spec}} = 0.01$ [S1].
*   $|S_L| = 256$ incident light directions [S1].
*   $T_{\text{spec}} = 1$ softmax temperature [S1].
*   $\epsilon$: Sharpness parameter for $\delta_\epsilon$ [S1].

**Steps**
1.  **Geometry Phase:**
    *   Initialize NeRF SDF.
    *   If ground-truth geometry is available (e.g., NeILF++ dataset), optimize only with $\mathcal{L}_{\text{NeRF}}$ [S1].
    *   If no ground-truth geometry (e.g., DTU dataset), optimize with $\mathcal{L}_{\text{geo}}$ [S1]:
        $$\mathcal{L}_{\text{geo}} = \lambda_{\text{NeRF}}\mathcal{L}_{\text{NeRF}} + \lambda_{\text{pcd}}\mathcal{L}_{\text{pcd}} + \lambda_{\text{Eik}}\mathcal{L}_{\text{Eik}} + \lambda_{\text{Hess}}\mathcal{L}_{\text{Hess}} + \lambda_{\text{surf}}\mathcal{L}_{\text{surf}}$$
        [S1].
    *   $\mathcal{L}_{\text{NeRF}} = ||L_{o,\text{NeRF}} - c||_2^2$ [S1].
    *   $\mathcal{L}_{\text{pcd}} = |G(\mathbf{x}_{\text{pcd}})| + (1 - \mathbf{n}_{\text{pcd}} \cdot \frac{\nabla_{\mathbf{x}} G(\mathbf{x}_{\text{pcd}})}{\|\nabla_{\mathbf{x}} G(\mathbf{x}_{\text{pcd}})\|})$ [S1].
    *   $\mathcal{L}_{\text{Eik}} = ||\nabla_{\mathbf{x}} G(\mathbf{x})|| - 1|$ [S1].
    *   $\mathcal{L}_{\text{Hess}} = ||\mathbf{H} G(\mathbf{x})||_1$ [S1].
    *   $\mathcal{L}_{\text{surf}} = \delta_\epsilon(G(\mathbf{x}))$ [S1].
    *   Freeze NeRF SDF weights [S1].

2.  **Material Phase:**
    *   Train NeILF and BRDF MLPs with frozen NeRF SDF [S1].
    *   Compute loss $\mathcal{L}_{\text{mat}}$ [S1]:
        $$\mathcal{L}_{\text{mat}} = \lambda_{\text{pbr}}\mathcal{L}_{\text{pbr}} + \lambda_{\text{smth}}\mathcal{L}_{\text{smth}} + \lambda_{\text{ref}}\mathcal{L}_{\text{ref}} + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}} + \lambda_{\text{spec}}\mathcal{L}_{\text{spec}}$$
        [S1].
    *   $\mathcal{L}_{\text{pbr}} = ||L_{o,\text{NeILF++}} - c||_2^2$ [S1].
    *   $\mathcal{L}_{\text{smth}} = (\|\nabla_{\mathbf{x}} r(\mathbf{x}_p)\| + \|\nabla_{\mathbf{x}} m(\mathbf{x}_p)\|) \exp(-\|\nabla_p I_p\|)$ [S1].
    *   $\mathcal{L}_{\text{ref}} = ||L_{i,\text{NeILF}}(\mathbf{x}_2, \boldsymbol{\omega}_i) - L_{o,\text{NeRF}}(\mathbf{x}_1, -\boldsymbol{\omega}_i)||_1$ where $\boldsymbol{\omega}_i = -\boldsymbol{\omega}_o$ [S1].
    *   $\mathcal{L}_{\text{cons}}$ and $\mathcal{L}_{\text{spec}}$ are physics-based losses defined in the source [S1].
    *   Unfreeze NeRF SDF [S1].

3.  **Joint Phase:**
    *   Jointly optimize NeRF SDF, BRDF, and NeILF MLPs [S1].
    *   Loss $\mathcal{L}_{\text{joint}} = \mathcal{L}_{\text{geo}} + \mathcal{L}_{\text{mat}}$ [S1].
    *   For each sample, use NeRF SDF twice:
        1.  Estimate $L_{o,\text{NeRF}}$ for $\mathcal{L}_{\text{geo}}$ and $\mathcal{L}_{\text{ref}}$ [S1].
        2.  Sphere trace to compute surface point $\mathbf{x}$ and normal $\mathbf{n}$ for $L_{o,\text{PBR}}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pbr_nerf_joint_optimization(images, poses, point_cloud=None, has_gt_geometry=False):
    # Initialize networks
    nerf_sdf = NeRFSDFNetwork()
    brdf_mlp = BRDFMLP()
    neilf_mlp = NeILFMLP()
    
    # Hyperparameters
    lambda_neRF = 1.0
    lambda_Eik = 0.1 if not has_gt_geometry else 0.0
    lambda_Hess = 0.1 if not has_gt_geometry else 0.0
    lambda_surf = 0.01 if not has_gt_geometry else 0.0
    lambda_pcd = 0.1 if not has_gt_geometry else 0.0 # Used only in geometry phase
    lambda_pbr = 1.0
    lambda_smth = 0.5
    lambda_ref = 0.1
    lambda_cons = 0.01
    lambda_spec = 0.01
    SL = 256
    T_spec = 1
    epsilon = 0.1 # Example value for delta_epsilon
    
    # Phase 1: Geometry
    print("Starting Geometry Phase")
    for epoch in range(geometry_epochs):
        for batch in get_batches(images, poses):
            rays = sample_rays(batch)
            # If GT geometry exists, evaluate L_NeRF at GT surface points
            if has_gt_geometry:
                x_gt = get_gt_surface_points(batch)
                L_o_neRF = render_neRF(nerf_sdf, x_gt, batch.view_dirs)
                L_NeRF = mse(L_o_neRF, batch.colors)
                loss_geo = lambda_neRF * L_NeRF
            else:
                # Sample points near surface for SDF regularization
                x_sdf = sample_sdf_points(nerf_sdf, batch)
                L_o_neRF = render_neRF(nerf_sdf, x_sdf, batch.view_dirs)
                L_NeRF = mse(L_o_neRF, batch.colors)
                
                # Point cloud loss (if available)
                if point_cloud is not None:
                    L_pcd = compute_pcd_loss(nerf_sdf, point_cloud)
                else:
                    L_pcd = 0.0
                    
                L_Eik = compute_eikonal_loss(nerf_sdf, x_sdf)
                L_Hess = compute_hessian_loss(nerf_sdf, x_sdf)
                L_surf = compute_surface_loss(nerf_sdf, x_sdf, epsilon)
                
                loss_geo = (lambda_neRF * L_NeRF + 
                            lambda_pcd * L_pcd + 
                            lambda_Eik * L_Eik + 
                            lambda_Hess * L_Hess + 
                            lambda_surf * L_surf)
            
            optimize(nerf_sdf, loss_geo)
            
    # Freeze NeRF SDF
    nerf_sdf.freeze()
    
    # Phase 2: Material
    print("Starting Material Phase")
    for epoch in range(material_epochs):
        for batch in get_batches(images, poses):
            rays = sample_rays(batch)
            # Render using NeILF++ with frozen SDF
            L_o_neilf = render_neilf(neilf_mlp, brdf_mlp, nerf_sdf, rays, SL)
            L_pbr = mse(L_o_neilf, batch.colors)
            
            # Smoothness loss
            r, m = brdf_mlp.get_params(rays)
            L_smth = compute_smoothness_loss(r, m, batch.image_gradients)
            
            # Inter-reflection loss
            # Ray 1: camera to surface (x1, wo)
            # Ray 2: surface to surface (x2, wi = -wo)
            L_ref = compute_interreflection_loss(neilf_mlp, nerf_sdf, rays)
            
            # Physics-based losses
            L_cons = compute_energy_conservation_loss(brdf_mlp, SL)
            L_spec = compute_specular_loss(brdf_mlp, SL, T_spec)
            
            loss_mat = (lambda_pbr * L_pbr + 
                        lambda_smth * L_smth + 
                        lambda_ref * L_ref + 
                        lambda_cons * L_cons + 
                        lambda_spec * L_spec)
            
            optimize(neilf_mlp, loss_mat)
            optimize(brdf_mlp, loss_mat)
            
    # Unfreeze NeRF SDF
    nerf_sdf.unfreeze()
    
    # Phase 3: Joint
    print("Starting Joint Phase")
    for epoch in range(joint_epochs):
        for batch in get_batches(images, poses):
            rays = sample_rays(batch)
            
            # Compute Geometry Loss components
            # 1. NeRF rendering for L_geo and L_ref
            x_neRF = sample_sdf_points(nerf_sdf, batch)
            L_o_neRF = render_neRF(nerf_sdf, x_neRF, batch.view_dirs)
            L_NeRF = mse(L_o_neRF, batch.colors)
            
            L_Eik = compute_eikonal_loss(nerf_sdf, x_neRF)
            L_Hess = compute_hessian_loss(nerf_sdf, x_neRF)
            L_surf = compute_surface_loss(nerf_sdf, x_neRF, epsilon)
            
            # Point cloud loss is NOT used in joint phase [S1]
            L_pcd = 0.0
            
            L_geo = (lambda_neRF * L_NeRF + 
                     lambda_pcd * L_pcd + 
                     lambda_Eik * L_Eik + 
                     lambda_Hess * L_Hess + 
                     lambda_surf * L_surf)
            
            # Compute Material Loss components
            # 2. PBR rendering for L_pbr, L_ref, L_cons, L_spec
            # Sphere trace to get x and n for PBR
            x_pbr, n_pbr = sphere_trace(nerf_sdf, rays)
            L_o_neilf = render_neilf_pbr(neilf_mlp, brdf_mlp, x_pbr, n_pbr, rays, SL)
            L_pbr = mse(L_o_neilf, batch.colors)
            
            r, m = brdf_mlp.get_params(x_pbr)
            L_smth = compute_smoothness_loss(r, m, batch.image_gradients)
            
            # Inter-reflection: L_i at x2 vs L_o at x1
            L_ref = compute_interreflection_loss_joint(neilf_mlp, nerf_sdf, rays)
            
            L_cons = compute_energy_conservation_loss_joint(brdf_mlp, SL)
            L_spec = compute_specular_loss_joint(brdf_mlp, SL, T_spec)
            
            L_mat = (lambda_pbr * L_pbr + 
                     lambda_smth * L_smth + 
                     lambda_ref * L_ref + 
                     lambda_cons * L_cons + 
                     lambda_spec * L_spec)
            
            loss_joint = L_geo + L_mat
            optimize(nerf_sdf, loss_joint)
            optimize(neilf_mlp, loss_joint)
            optimize(brdf_mlp, loss_joint)
```

**Edge Cases and Pitfalls**
*   **Disney BRDF Energy:** The Disney BRDF can create excess energy for unnormalized terms or when the Schlick Fresnel approximation is invalid, causing overly bright specular highlights [S1].
*   **Single Reflection:** Energy can be lost as the underlying microfacet BRDF models rough materials with single reflection instead of multiple scattering on the microsurface [S1].
*   **Point Cloud Usage:** The point cloud loss $\mathcal{L}_{\text{pcd}}$ is strictly optional and only used in the Geometry phase for SDF initialization; it is not used in the Joint phase [S1].

## Operating characteristics
*   **Time Complexity:** The method requires three distinct training phases, increasing total training time compared to single-phase NeRF. The Joint phase is the most expensive as it backpropagates through both SDF and material networks simultaneously [S1].
*   **Memory Complexity:** Requires storing gradients for three networks (NeRF SDF, BRDF MLP, NeILF MLP) during the Joint phase [S1].
*   **Performance:** PBR-NeRF improves lighting and material estimation compared to the NeILF++ baseline, reducing artifacts in incident light fields and enhancing albedo, roughness, and metallicness estimation [S1].
*   **Strengths:** Explicit geometry priors stabilize SDF learning; physics-based losses enforce energy conservation and realistic material properties [S1].
*   **Limitations:** Requires careful tuning of loss weights; sensitive to the Schlick Fresnel approximation validity; computationally intensive due to joint optimization [S1].
*   **When to use:** When high-fidelity material and lighting estimation is required, and ground-truth geometry is either available or can be approximated via point clouds [S1].
*   **When not to use:** When computational resources are limited, or when only view synthesis is needed without material/lighting decomposition [S1].

## Background
PBR-NeRF was introduced in the paper "PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields" [S1]. It builds upon NeILF++ [S1] and IDR [S1], extending them with a dedicated geometry phase and joint optimization strategy. The method was developed to address the limitations of NeILF++ in handling diverse lighting conditions and material estimation [S1]. It is used in computer vision and graphics for inverse rendering tasks, particularly in datasets like NeILF++ and DTU [S1].

## Sources
[S1] PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields, https://doi.org/10.1109/cvpr52734.2025.01025, fetched 2026-10-29
