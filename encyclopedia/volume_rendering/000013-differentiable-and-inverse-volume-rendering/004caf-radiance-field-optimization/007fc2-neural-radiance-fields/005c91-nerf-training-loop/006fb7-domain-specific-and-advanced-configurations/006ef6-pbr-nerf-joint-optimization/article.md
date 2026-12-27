# PBR-NeRF Joint Optimization

Also called: NeILF++-based inverse rendering, PBR-NeRF training phases

## Overview
PBR-NeRF Joint Optimization is a training procedure for physically based neural radiance fields that decouples geometry, material, and illumination estimation into three sequential phases before a final joint refinement [S1]. It solves the ill-posed inverse rendering problem by using explicit geometry priors to stabilize the signed distance function (SDF), then optimizing BRDF and incident light fields with physics-based constraints, and finally unifying all parameters [S1]. It differs from standard NeRF training by incorporating explicit surface normals, Eikonal regularization, and energy-conserving BRDF losses, and from NeILF++ by adding a dedicated geometry phase and joint optimization of the SDF with material parameters [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Multi-view RGB images, camera poses, and optionally a point cloud with normals (for datasets without ground-truth geometry like DTU) [S1].
*   **Outputs:** A NeRF SDF network $G(\mathbf{x})$, a BRDF MLP (Disney model parameters), and a NeILF MLP for incident light $L_i$ [S1].

**Data Structures**
*   **NeRF SDF Network:** MLP mapping 3D coordinates $\mathbf{x}$ to signed distance $G(\mathbf{x})$ and volume density/color features [S1].
*   **BRDF MLP:** MLP mapping surface position $\mathbf{x}$ and normal $\mathbf{n}$ to roughness $r$, metallicness $m$, and base color (albedo) [S1].
*   **NeILF MLP:** MLP mapping incident direction $\boldsymbol{\omega}_i$ and position $\mathbf{x}$ to incident radiance $L_i(\mathbf{x}, \boldsymbol{\omega}_i)$ [S1].
*   **Point Cloud:** Set of points $\{\mathbf{x}_{\text{pcd}}, \mathbf{n}_{\text{pcd}}\}$ used only in the Geometry phase for SDF initialization [S1].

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
*   $\lambda_{\text{pcd}} = 0.1$ (DTU), N/A (NeILF++) [S1].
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
    *   Initialize NeRF SDF [S1].
    *   If ground-truth geometry is available (e.g., NeILF++ dataset), optimize only with $\mathcal{L}_{\text{NeRF}}$ [S1].
    *   If no ground-truth geometry (e.g., DTU dataset), optimize with $\mathcal{L}_{\text{geo}}$ [S1]:
        $$\mathcal{L}_{\text{geo}} = \lambda_{\text{NeRF}}\mathcal{L}_{\text{NeRF}} + \lambda_{\text{pcd}}\mathcal{L}_{\text{pcd}} + \lambda_{\text{Eik}}\mathcal{L}_{\text{Eik}} + \lambda_{\text{Hess}}\mathcal{L}_{\text{Hess}} + \lambda_{\text{surf}}\mathcal{L}_{\text{surf}}$$
        [S1].
    *   $\mathcal{L}_{\text{NeRF}} = ||L_{o,\text{NeRF}} - c||_2^2$ [S1].
    *   $\mathcal{L}_{\text{pcd}} = |G(\mathbf{x}_{\text{pcd}})| + (1 - \mathbf{n}_{\text{pcd}} \cdot \frac{\nabla_{\mathbf{x}} G(\mathbf{x}_{\text{pcd}})}{\|\nabla_{\mathbf{x}} G(\mathbf{x}_{\text{pcd}})\|})$ [S1].
    *   $\mathcal{L}_{\text{Eik}} = | ||\nabla_{\mathbf{x}} G(\mathbf{x})|| - 1 |$ [S1].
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
import numpy as np

def mse(pred, target):
    return np.mean((pred - target) ** 2)

def compute_smoothness_loss(r_grad, m_grad, img_grad):
    return (np.linalg.norm(r_grad) + np.linalg.norm(m_grad)) * np.exp(-np.linalg.norm(img_grad))

def sphere_trace(sdf_net, ray_origin, ray_direction, max_steps=64, epsilon=1e-4):
    x = ray_origin
    for _ in range(max_steps):
        d = sdf_net(x)
        if abs(d) < epsilon:
            grad = sdf_net.gradient(x)
            norm_grad = np.linalg.norm(grad)
            if norm_grad < 1e-8: norm_grad = 1e-8
            return x, grad / norm_grad
        step = max(epsilon, d)
        x += step * ray_direction
    return None, None

def sample_light_direction(index, total):
    phi = 2.0 * np.pi * (index / total)
    theta = np.arccos(1.0 - 2.0 * ((index + 0.5) / total))
    return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])

def sample_rays(images, poses):
    rays = []
    for img, pose in zip(images, poses):
        for u in range(img.shape[1]):
            for v in range(img.shape[0]):
                origin = pose[:3, 3]
                direction = pose[:3, :3] @ np.array([u, v, 1.0])
                direction /= np.linalg.norm(direction)
                rays.append({'origin': origin, 'direction': direction, 'color': img[v, u]})
    return rays

def sample_sdf_points(sdf_net, rays, num_points=64):
    points = []
    for ray in rays:
        for t in np.linspace(0.0, 5.0, num_points):
            points.append(ray['origin'] + t * ray['direction'])
    return np.array(points)

def get_gt_surface_points(rays):
    return [ray['origin'] + ray['direction'] * 2.0 for ray in rays]

def compute_energy_conservation_loss(brdf_net, SL):
    # Formula not provided in sources [S1]
    return 0.0

def compute_specular_loss(brdf_net, SL, T_spec):
    # Formula not provided in sources [S1]
    return 0.0

def render_neilf(neilf_net, brdf_net, sdf_net, rays, SL):
    L_o = np.zeros((len(rays), 3))
    for i, ray in enumerate(rays):
        x, n = sphere_trace(sdf_net, ray['origin'], ray['direction'])
        if x is None: continue
        r, m, albedo = brdf_net(x, n)
        L_i = np.zeros(3)
        for j in range(SL):
            omega_i = sample_light_direction(j, SL)
            L_i += neilf_net(x, omega_i)
        F0 = 0.04 * (1 - m) + m * 0.5
        omega_o = ray['direction']
        omega_h = (omega_o + omega_i) / np.linalg.norm(omega_o + omega_i)
        F = F0 + (1 - F0) * (1 - np.dot(omega_o, omega_h)) ** 5
        L_o[i] = albedo * L_i * F
    return L_o

def apply_gradients(network, loss, lr=0.001):
    grad = network.gradient(loss)
    network.params -= lr * grad

def pbr_nerf_joint_optimization(images, poses, point_cloud=None, has_gt_geometry=False):
    sdf_net = NeRFSDFNetwork()
    brdf_net = BRDFMLP()
    neilf_net = NeILFMLP()
    
    lambda_neRF = 1.0
    lambda_Eik = 0.1 if not has_gt_geometry else 0.0
    lambda_Hess = 0.1 if not has_gt_geometry else 0.0
    lambda_surf = 0.01 if not has_gt_geometry else 0.0
    lambda_pcd = 0.1 if not has_gt_geometry else 0.0
    lambda_pbr = 1.0
    lambda_smth = 0.5
    lambda_ref = 0.1
    lambda_cons = 0.01
    lambda_spec = 0.01
    SL = 256
    T_spec = 1
    epsilon = 0.1
    
    rays = sample_rays(images, poses)
    
    # Phase 1: Geometry
    for epoch in range(1000): 
        for batch in zip(rays, images):
            if has_gt_geometry:
                x_gt = get_gt_surface_points(batch)
                L_o_neRF = sdf_net.render(x_gt, [r['direction'] for r in batch.rays])
                L_NeRF = mse(L_o_neRF, batch.colors)
                loss_geo = lambda_neRF * L_NeRF
            else:
                x_sdf = sample_sdf_points(sdf_net, batch.rays)
                L_o_neRF = sdf_net.render(x_sdf, [r['direction'] for r in batch.rays])
                L_NeRF = mse(L_o_neRF, batch.colors)
                
                L_pcd = 0.0
                if point_cloud is not None:
                    L_pcd = np.mean(np.abs(sdf_net(point_cloud.x))) + np.mean(1 - np.dot(point_cloud.n, sdf_net.gradient(point_cloud.x)))
                    
                L_Eik = np.mean(np.abs(np.linalg.norm(sdf_net.gradient(x_sdf)) - 1))
                L_Hess = np.mean(np.linalg.norm(sdf_net.hessian(x_sdf), ord=1))
                L_surf = np.mean((epsilon * np.pi**-1) / (epsilon**2 + sdf_net(x_sdf)**2))
                
                loss_geo = (lambda_neRF * L_NeRF + 
                            lambda_pcd * L_pcd + 
                            lambda_Eik * L_Eik + 
                            lambda_Hess * L_Hess + 
                            lambda_surf * L_surf)
            
            apply_gradients(sdf_net, loss_geo)
            
    sdf_net.freeze()
    
    # Phase 2: Material
    for epoch in range(1000):
        for batch in zip(rays, images):
            L_o_neilf = render_neilf(neilf_net, brdf_net, sdf_net, batch.rays, SL)
            L_pbr = mse(L_o_neilf, batch.colors)
            
            r, m = brdf_net.get_params(batch.rays)
            L_smth = compute_smoothness_loss(r, m, batch.image_gradients)
            
            x1, n1 = sphere_trace(sdf_net, batch.rays[0]['origin'], batch.rays[0]['direction'])
            x2 = x1 + 2.0 * n1
            L_ref = np.mean(np.abs(neilf_net(x2, -batch.rays[0]['direction']) - sdf_net.render(x1, -batch.rays[0]['direction'])))
            
            L_cons = compute_energy_conservation_loss(brdf_net, SL)
            L_spec = compute_specular_loss(brdf_net, SL, T_spec)
            
            loss_mat = (lambda_pbr * L_pbr + 
                        lambda_smth * L_smth + 
                        lambda_ref * L_ref + 
                        lambda_cons * L_cons + 
                        lambda_spec * L_spec)
            
            apply_gradients(neilf_net, loss_mat)
            apply_gradients(brdf_net, loss_mat)
            
    sdf_net.unfreeze()
    
    # Phase 3: Joint
    for epoch in range(1000):
        for batch in zip(rays, images):
            x_neRF = sample_sdf_points(sdf_net, batch.rays)
            L_o_neRF = sdf_net.render(x_neRF, [r['direction'] for r in batch.rays])
            L_NeRF = mse(L_o_neRF, batch.colors)
            
            L_Eik = np.mean(np.abs(np.linalg.norm(sdf_net.gradient(x_neRF)) - 1))
            L_Hess = np.mean(np.linalg.norm(sdf_net.hessian(x_neRF), ord=1))
            L_surf = np.mean((epsilon * np.pi**-1) / (epsilon**2 + sdf_net(x_neRF)**2))
            
            L_pcd = 0.0
            L_geo = (lambda_neRF * L_NeRF + 
                     lambda_pcd * L_pcd + 
                     lambda_Eik * L_Eik + 
                     lambda_Hess * L_Hess + 
                     lambda_surf * L_surf)
            
            x_pbr, n_pbr = sphere_trace(sdf_net, batch.rays[0]['origin'], batch.rays[0]['direction'])
            L_o_neilf = render_neilf(neilf_net, brdf_net, sdf_net, batch.rays, SL)
            L_pbr = mse(L_o_neilf, batch.colors)
            
            r, m = brdf_net.get_params(x_pbr)
            L_smth = compute_smoothness_loss(r, m, batch.image_gradients)
            
            L_ref = np.mean(np.abs(neilf_net(x2, -batch.rays[0]['direction']) - sdf_net.render(x1, -batch.rays[0]['direction'])))
            
            L_cons = compute_energy_conservation_loss(brdf_net, SL)
            L_spec = compute_specular_loss(brdf_net, SL, T_spec)
            
            L_mat = (lambda_pbr * L_pbr + 
                     lambda_smth * L_smth + 
                     lambda_ref * L_ref + 
                     lambda_cons * L_cons + 
                     lambda_spec * L_spec)
            
            loss_joint = L_geo + L_mat
            apply_gradients(sdf_net, loss_joint)
            apply_gradients(neilf_net, loss_joint)
            apply_gradients(brdf_net, loss_joint)
```

**Edge Cases and Pitfalls**
*   **Disney BRDF Energy:** The Disney BRDF can create excess energy for unnormalized terms or when the Schlick Fresnel approximation is invalid, causing overly bright specular highlights [S1].
*   **Single Reflection:** Energy can be lost as the underlying microfacet BRDF models rough materials with single reflection instead of multiple scattering on the microsurface [S1].
*   **Point Cloud Usage:** The point cloud loss $\mathcal{L}_{\text{pcd}}$ is strictly optional and only used in the Geometry phase for SDF initialization; it is not used in the Joint phase [S1].

## Operating characteristics
*   **Time Complexity:** The method requires three distinct training phases, increasing total training time compared to single-phase NeRF [S1].
*   **Memory Complexity:** Requires storing gradients for three networks (NeRF SDF, BRDF MLP, NeILF MLP) during the Joint phase [S1].
*   **Performance:** PBR-NeRF improves lighting and material estimation compared to the NeILF++ baseline, reducing artifacts in incident light fields and enhancing albedo, roughness, and metallicness estimation [S1].
*   **Strengths:** Explicit geometry priors stabilize SDF learning; physics-based losses enforce energy conservation and realistic material properties [S1].
*   **Limitations:** Requires careful tuning of loss weights; sensitive to the Schlick Fresnel approximation validity; computationally intensive due to joint optimization [S1].
*   **When to use:** When high-fidelity material and lighting estimation is required, and ground-truth geometry is either available or can be approximated via point clouds [S1].

## Background
PBR-NeRF was introduced in the paper "PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields" [S1]. It builds upon NeILF++ and IDR, extending them with a dedicated geometry phase and joint optimization strategy [S1]. The method was developed to address the limitations of NeILF++ in handling diverse lighting conditions and material estimation [S1]. It is used in computer vision and graphics for inverse rendering tasks, particularly in datasets like NeILF++ and DTU [S1].

## Sources
[S1] PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields, https://doi.org/10.1109/cvpr52734.2025.01025, fetched 2026-10-29
