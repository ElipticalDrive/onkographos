# PBR-NeRF Joint Optimization

Also called: NeILF++-based inverse rendering, PBR-NeRF training phases

## Overview
PBR-NeRF Joint Optimization is a three-phase training procedure for jointly estimating geometry, material, and illumination from multi-view images by integrating physics-based rendering constraints into the NeRF optimization loop [S1]. It distinguishes itself from standard NeRF training by decoupling geometry initialization from material learning, and by introducing specific physics-based losses that enforce physically plausible BRDFs and incident light fields, unlike the Lambertian or purely appearance-based baselines [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Multi-view images $c$ (ground truth RGB) [S1].
*   Camera poses (extrinsics and intrinsics) [S1].
*   Optional: Point cloud $\{x_{pcd}, n_{pcd}\}$ for SDF initialization, used only in the Geometry phase [S1].
*   Optional: Ground truth geometry, which allows skipping geometry priors [S1].

**Outputs:**
*   NeRF SDF network parameters for geometry estimation [S1].
*   NeILF MLP parameters for the incident light field [S1].
*   BRDF MLP parameters for material estimation (albedo, roughness, metallicness) [S1].

### Data Structures
The method relies on three neural networks:
1.  **NeRF SDF Network:** Outputs signed distance $G(x)$ and volume density $\sigma(x)$ at position $x$ [S1].
2.  **NeILF MLP:** Outputs incident radiance $L_i(x, \omega_i)$ at position $x$ for direction $\omega_i$ [S1].
3.  **BRDF MLP:** Outputs material parameters (roughness $r$, metallicness $m$) at position $x$ [S1].

### Parameters
*   $\lambda_{NeRF}$: Weight for NeRF rendering loss. Value: $1.0$ [S1].
*   $\lambda_{pcd}$: Weight for point cloud loss. Value: $0.1$ for DTU, N/A for NeILF++ [S1].
*   $\lambda_{Eik}$: Weight for Eikonal loss. Value: $0.1$ for DTU, N/A for NeILF++ [S1].
*   $\lambda_{Hess}$: Weight for Hessian loss. Value: $0.001$ for DTU, N/A for NeILF++ [S1].
*   $\lambda_{surf}$: Weight for surface loss. Value: $0.01$ for DTU, N/A for NeILF++ [S1].
*   $\lambda_{pbr}$: Weight for PBR rendering loss. Value: $1.0$ [S1].
*   $\lambda_{smth}$: Weight for smoothness loss. Value: $0.5$ [S1].
*   $\lambda_{ref}$: Weight for inter-reflection loss. Value: $0.1$ [S1].
*   $\lambda_{cons}$: Weight for energy conservation loss. Value: $0.01$ [S1].
*   $\lambda_{spec}$: Weight for specular loss. Value: $0.01$ [S1].
*   $|S_L|$: Number of incident light directions. Value: $256$ (increased from NeILF++ default of $128$) [S1].
*   $T_{spec}$: Softmax temperature for NDF-weighted Specular Loss. Value: $1$ [S1].
*   $\epsilon$: Sharpness parameter for regularized Dirac delta. Not given in the sources.

### Numbered Steps

**Phase 1: Geometry**
1.  Initialize the NeRF SDF network [S1].
2.  If ground truth geometry is available (e.g., NeILF++ dataset):
    *   Optimize only using $\mathcal{L}_{NeRF}$ [S1].
    *   Set $\lambda_{NeRF} = 1.0$ and all other geometry loss weights to $0$ [S1].
3.  If ground truth geometry is not available (e.g., DTU dataset):
    *   Optimize using $\mathcal{L}_{geo} = \lambda_{NeRF}\mathcal{L}_{NeRF} + \lambda_{pcd}\mathcal{L}_{pcd} + \lambda_{Eik}\mathcal{L}_{Eik} + \lambda_{Hess}\mathcal{L}_{Hess} + \lambda_{surf}\mathcal{L}_{surf}$ [S1].
    *   $\mathcal{L}_{NeRF} = || L_{o,NeRF} - c ||_2^2$, where $L_{o,NeRF}$ is the NeRF-rendered color [S1].
    *   $\mathcal{L}_{pcd} = |G(x_{pcd})| + (1 - n_{pcd} \cdot \frac{\nabla_x G(x_{pcd})}{||\nabla_x G(x_{pcd})||})$, used only for SDF initialization [S1].
    *   $\mathcal{L}_{Eik} = | ||\nabla_x G(x)|| - 1 |$ [S1].
    *   $\mathcal{L}_{Hess} = || H G(x) ||_1$, where $H$ is the Hessian matrix [S1].
    *   $\mathcal{L}_{surf} = \delta_\epsilon(G(x))$, where $\delta_\epsilon(z) = \frac{\epsilon \pi^{-1}}{\epsilon^2 + z^2}$ [S1].

**Phase 2: Material**
1.  Freeze NeRF SDF weights [S1].
2.  Train NeILF and BRDF MLPs using $\mathcal{L}_{mat} = \lambda_{pbr}\mathcal{L}_{pbr} + \lambda_{smth}\mathcal{L}_{smth} + \lambda_{ref}\mathcal{L}_{ref} + \lambda_{cons}\mathcal{L}_{cons} + \lambda_{spec}\mathcal{L}_{spec}$ [S1].
3.  $\mathcal{L}_{pbr} = || L_{o,NeILF++} - c ||_2^2$, supervising outgoing radiance from the PBR renderer [S1].
4.  $\mathcal{L}_{smth} = (||\nabla_x r(x_p)|| + ||\nabla_x m(x_p)||) \exp(-||\nabla_p I_p||)$, where $r$ is roughness, $m$ is metallicness, and $\nabla_p I_p$ is the image gradient at pixel $p$ [S1].
5.  $\mathcal{L}_{ref} = || L_{i,NeILF}(x_2, \omega_i) - L_{o,NeRF}(x_1, -\omega_i) ||_1$, where $\omega_i = -\omega_o$, supervising incident light at $x_2$ against outgoing radiance at $x_1$ [S1].
6.  $\mathcal{L}_{cons}$ and $\mathcal{L}_{spec}$ are physics-based losses defined in the source with weights $\lambda_{cons}=0.01$ and $\lambda_{spec}=0.01$ [S1].

**Phase 3: Joint**
1.  Unfreeze all networks (NeRF SDF, BRDF, NeILF) [S1].
2.  Optimize jointly using $\mathcal{L}_{joint} = \mathcal{L}_{geo} + \mathcal{L}_{mat}$ [S1].
3.  For each training sample, the NeRF SDF is used twice:
    *   To estimate $L_{o,NeRF}$ for $\mathcal{L}_{geo}$ and $\mathcal{L}_{ref}$ [S1].
    *   To sphere trace and compute position $x$ and normal $n$ for $L_{o,PBR}$ in $\mathcal{L}_{pbr}$ [S1].

### Formulas

**Schlick Fresnel Approximation:**
$$ F(\omega_o, \omega_h; b, m) = F_0 + (1-F_0)(1 - \omega_o \cdot \omega_h)^5 $$
where $F_0 = 0.04(1-m) + bm$ [S1].

**Geometry Term (GGX):**
$$ G(\omega_i, \omega_o, n; r) = G_1(\omega_i \cdot n) G_1(\omega_o \cdot n) $$
$$ G_{GGX}(z; r) = \frac{2}{(2-r^2)z + r^2} $$
where $r$ is roughness [S1].

**Loss Functions:**
$$ \mathcal{L}_{NeRF} = || L_{o,NeRF} - c ||_2^2 $$
$$ \mathcal{L}_{pcd} = |G(x_{pcd})| + \left(1 - n_{pcd} \cdot \frac{\nabla_x G(x_{pcd})}{||\nabla_x G(x_{pcd})||}\right) $$
$$ \mathcal{L}_{Eik} = | ||\nabla_x G(x)|| - 1 | $$
$$ \mathcal{L}_{Hess} = || H G(x) ||_1 $$
$$ \mathcal{L}_{surf} = \delta_\epsilon(G(x)) = \frac{\epsilon \pi^{-1}}{\epsilon^2 + G(x)^2} $$
$$ \mathcal{L}_{pbr} = || L_{o,NeILF++} - c ||_2^2 $$
$$ \mathcal{L}_{smth} = (||\nabla_x r(x_p)|| + ||\nabla_x m(x_p)||) \exp(-||\nabla_p I_p||) $$
$$ \mathcal{L}_{ref} = || L_{i,NeILF}(x_2, \omega_i) - L_{o,NeRF}(x_1, -\omega_i) ||_1 $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class NeRFSDFNetwork:
    def __init__(self): self.params = {}
    def __call__(self, x): return np.zeros(1)  # G(x), sigma(x)
    def get_gradient(self, x): return np.zeros(3)
    def get_hessian(self, x): return np.zeros((3, 3))

class NeILFNetwork:
    def __init__(self): self.params = {}
    def __call__(self, x, omega_i): return np.zeros(3)

class BRDFNetwork:
    def __init__(self): self.params = {}
    def __call__(self, x): return np.zeros(2)  # r, m

def volume_render(sdf, pose, rays):
    # Standard NeRF volume rendering using SDF and density
    return np.zeros(3)

def evaluate_pbr(x, n, r, m, L_i, SL, T_spec):
    # Schlick Fresnel
    F0 = 0.04 * (1 - m) + m * 0.04
    # GGX Geometry
    G1 = lambda z: 2.0 / ((2 - r**2) * z + r**2)
    G = G1(np.dot(x, n)) * G1(np.dot(x, n))
    # PBR evaluation
    return np.zeros(3)

def sphere_trace(sdf, origin, direction, max_steps=64):
    # Standard sphere tracing
    t = 0.0
    for _ in range(max_steps):
        d = sdf(origin + t * direction)
        if d < 1e-4: break
        t += d
    return origin + t * direction, np.zeros(3)

def pbr_nerf_joint_optimization(images, poses, point_cloud=None, gt_geometry=False):
    nerf_sdf = NeRFSDFNetwork()
    neilf_mlp = NeILFNetwork()
    brdf_mlp = BRDFNetwork()
    
    lambda_NeRF = 1.0
    lambda_pcd = 0.1 if not gt_geometry else 0.0
    lambda_Eik = 0.1 if not gt_geometry else 0.0
    lambda_Hess = 0.001 if not gt_geometry else 0.0
    lambda_surf = 0.01 if not gt_geometry else 0.0
    lambda_pbr = 1.0
    lambda_smth = 0.5
    lambda_ref = 0.1
    lambda_cons = 0.01
    lambda_spec = 0.01
    SL = 256
    T_spec = 1.0
    epsilon = 1e-3  # Not given in the sources
    inv_pi = 1.0 / math.pi
    
    # Phase 1: Geometry
    if not gt_geometry:
        if point_cloud is not None:
            for x_pcd, n_pcd in point_cloud:
                g_val = nerf_sdf(x_pcd)
                grad_g = nerf_sdf.get_gradient(x_pcd)
                l_pcd = abs(g_val) + (1 - np.dot(n_pcd, grad_g / np.linalg.norm(grad_g)))
                loss = lambda_pcd * l_pcd
                loss.backward()
                optimizer_sdf.step()
                optimizer_sdf.zero_grad()
        
        for x in sampled_points:
            g_val = nerf_sdf(x)
            grad_g = nerf_sdf.get_gradient(x)
            hess_g = nerf_sdf.get_hessian(x)
            
            l_eik = abs(np.linalg.norm(grad_g) - 1)
            l_hess = np.linalg.norm(hess_g, ord=1)
            l_surf = (epsilon * inv_pi) / (epsilon**2 + g_val**2)
            
            loss = lambda_Eik * l_eik + lambda_Hess * l_hess + lambda_surf * l_surf
            loss.backward()
            optimizer_sdf.step()
            optimizer_sdf.zero_grad()
            
    # Phase 2: Material
    for p in nerf_sdf.parameters(): p.requires_grad = False
    for image, pose in zip(images, poses):
        x1, n1, L_o_NeRF = volume_render(nerf_sdf, pose, rays)
        
        for x_p in surface_points:
            r, m = brdf_mlp(x_p)
            l_i = neilf_mlp(x_p, -omega_o)
            
            L_o_PBR = evaluate_pbr(x_p, n1, r, m, l_i, SL, T_spec)
            l_pbr = np.linalg.norm(L_o_PBR - image, p=2)**2
            
            grad_r = brdf_mlp.get_gradient(x_p, 'r')
            grad_m = brdf_mlp.get_gradient(x_p, 'm')
            grad_I = image_gradient(image, pixel_of(x_p))
            l_smth = (np.linalg.norm(grad_r) + np.linalg.norm(grad_m)) * math.exp(-np.linalg.norm(grad_I))
            
            x2, _ = sphere_trace(nerf_sdf, x_p, -omega_o)
            if x2 is not None:
                l_i_2 = neilf_mlp(x2, omega_o)
                l_ref = np.linalg.norm(l_i_2 - L_o_NeRF, p=1)
            else:
                l_ref = 0
                
            l_cons = compute_energy_conservation_loss(L_o_PBR, r, m)
            l_spec = compute_specular_loss(L_o_PBR, r, m, T_spec)
            
            loss = (lambda_pbr * l_pbr + lambda_smth * l_smth + 
                    lambda_ref * l_ref + lambda_cons * l_cons + lambda_spec * l_spec)
            loss.backward()
            optimizer_neilf.step()
            optimizer_brdf.step()
            optimizer_neilf.zero_grad()
            optimizer_brdf.zero_grad()
            
    # Phase 3: Joint
    for p in nerf_sdf.parameters(): p.requires_grad = True
    for image, pose in zip(images, poses):
        x1, n1, L_o_NeRF = volume_render(nerf_sdf, pose, rays)
        
        for x_p in surface_points:
            r, m = brdf_mlp(x_p)
            l_i = neilf_mlp(x_p, -omega_o)
            
            x_pbr, n_pbr = sphere_trace(nerf_sdf, x_p, omega_o)
            L_o_PBR = evaluate_pbr(x_pbr, n_pbr, r, m, l_i, SL, T_spec)
            l_pbr = np.linalg.norm(L_o_PBR - image, p=2)**2
            
            grad_r = brdf_mlp.get_gradient(x_p, 'r')
            grad_m = brdf_mlp.get_gradient(x_p, 'm')
            grad_I = image_gradient(image, pixel_of(x_p))
            l_smth = (np.linalg.norm(grad_r) + np.linalg.norm(grad_m)) * math.exp(-np.linalg.norm(grad_I))
            
            x2, _ = sphere_trace(nerf_sdf, x_p, -omega_o)
            if x2 is not None:
                l_i_2 = neilf_mlp(x2, omega_o)
                l_ref = np.linalg.norm(l_i_2 - L_o_NeRF, p=1)
            else:
                l_ref = 0
                
            l_cons = compute_energy_conservation_loss(L_o_PBR, r, m)
            l_spec = compute_specular_loss(L_o_PBR, r, m, T_spec)
            
            g_val = nerf_sdf(x_pbr)
            grad_g = nerf_sdf.get_gradient(x_pbr)
            hess_g = nerf_sdf.get_hessian(x_pbr)
            l_eik = abs(np.linalg.norm(grad_g) - 1)
            l_hess = np.linalg.norm(hess_g, ord=1)
            l_surf = (epsilon * inv_pi) / (epsilon**2 + g_val**2)
            l_geo = lambda_NeRF * np.linalg.norm(L_o_NeRF - image, p=2)**2 + \
                    lambda_Eik * l_eik + lambda_Hess * l_hess + lambda_surf * l_surf
            
            loss = l_geo + (lambda_pbr * l_pbr + lambda_smth * l_smth + 
                            lambda_ref * l_ref + lambda_cons * l_cons + lambda_spec * l_spec)
            loss.backward()
            optimizer_sdf.step()
            optimizer_neilf.step()
            optimizer_brdf.step()
            optimizer_sdf.zero_grad()
            optimizer_neilf.zero_grad()
            optimizer_brdf.zero_grad()
```

### Edge Cases and Pitfalls
*   **Disney BRDF Energy:** The Disney BRDF can create excess energy for unnormalized terms or when the Schlick Fresnel approximation is invalid, causing overly bright specular highlights [S1].
*   **Energy Loss:** Energy can be lost as the underlying microfacet BRDF models rough materials with single reflection instead of multiple scattering on the microsurface [S1].
*   **Point Cloud Dependency:** The point cloud loss $\mathcal{L}_{pcd}$ is strictly optional and only used for SDF initialization in the Geometry phase; it is not used in the Joint phase [S1].

## Operating characteristics
*   **Time Complexity:** The method involves three distinct training phases, with the Joint phase requiring two sphere traces per sample (one for NeRF rendering, one for PBR rendering), increasing computational cost compared to single-pass NeRF [S1].
*   **Memory Complexity:** Requires storing parameters for three networks (NeRF SDF, NeILF, BRDF) and intermediate renderings for loss computation [S1].
*   **Performance:** Improves lighting and material estimation compared to the NeILF++ baseline, reducing artifacts in incident light fields and enhancing albedo, roughness, and metallicness estimation [S1].
*   **Strengths:** Physically plausible materials and lighting; robust geometry estimation without ground truth via priors [S1].
*   **Limitations:** Computationally expensive due to multiple networks and sphere tracing; sensitive to Schlick Fresnel approximation validity [S1].
*   **When to use:** When physically accurate material and illumination recovery is required from multi-view images, especially in challenging lighting conditions [S1].

## Background
PBR-NeRF was introduced in the paper "PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields" [S1]. It builds upon NeILF++ and IDR, extending them with physics-based losses to enforce energy conservation and proper specular behavior [S1]. The method was developed to address limitations in existing inverse rendering techniques, such as artifacts in incident light fields and inaccurate material estimation [S1].

## Sources
[S1] PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields, https://doi.org/10.1109/cvpr52734.2025.01025, fetched 2026-10-29
