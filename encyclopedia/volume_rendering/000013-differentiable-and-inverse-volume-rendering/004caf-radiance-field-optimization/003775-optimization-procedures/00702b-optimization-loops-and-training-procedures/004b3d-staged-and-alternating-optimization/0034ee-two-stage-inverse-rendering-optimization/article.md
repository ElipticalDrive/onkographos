# Two-Stage Inverse Rendering Optimization

Also called: Hybrid Differentiable Rendering for Inverse Rendering, Two-Stage Optimization Strategy

## Overview
Two-Stage Inverse Rendering Optimization decouples the coupled optimization problem of geometry and reflectance into sequential phases to resolve ambiguities inherent in inverse rendering [S1, S2]. It first optimizes scene geometry using an approximate differentiable renderer (silhouette-based or Gaussian splatting) and subsequently optimizes reflectance parameters (albedo, roughness) and lighting using a physically-based differentiable renderer (ray-tracing) [S1, S2]. This separation distinguishes it from simultaneous optimization methods like [PhySG](16049-multi-stage-albedo-optimization.md) or [NeRF](4241-stage-based-differentiable-volume-radiance-field-training.md) by leveraging the stability of silhouette constraints for geometry and the physical accuracy of ray-tracing for material estimation [S1].

## How it works
The method partitions parameters $\theta$ into disjoint sets: geometry $\theta_g$ (vertex positions $\theta_p$, normals $n$, or Gaussian attributes $\mu, \Sigma, \alpha$) and reflectance $\theta_r$ (diffuse albedo $\theta_d$, specular albedo $\theta_s$, roughness $r$, environment map $L_{env}$) [S1, S2]. The optimization proceeds in two distinct stages, freezing inactive parameters in each stage [S1, S2].

### Inputs and Outputs
*   **Inputs:** A set of $N$ input images $I_{rgb}$ with known camera parameters, binary foreground masks $M$ (for Gaussian variant [S2]), and an initial geometry estimate (SfM/MVS mesh [S1] or pre-trained 3D Gaussians [S2]).
*   **Outputs:** Optimized geometry parameters ($\theta_p$ or $\mu, \Sigma, \alpha, n$), material parameters ($\theta_d, \theta_s, r$), and environment map $L_{env}$ [S1, S2].

### Data Structures
1.  **Geometry Representation:**
    *   **Mesh-based [S1]:** Vertex position matrix $V \in \mathbb{R}^{n \times 3}$, Laplacian matrix $L \in \mathbb{R}^{n \times n}$, face normals $n_i$.
    *   **Gaussian-based [S2]:** Position $\mu$, covariance $\Sigma$, opacity $\alpha$, color $c$, normal $n$.
2.  **Material Representation:**
    *   Diffuse albedo texture $\theta_d$.
    *   Specular albedo texture $\theta_s$ (or roughness $r$ in Gaussian variant [S2]).
    *   Environment map $L_{env}$ (e.g., $512 \times 128$ [S1] or $16 \times 32$ [S2]).
3.  **Lighting Model:**
    *   Cook-Torrance BRDF with GGX microfacet distribution $D(h, \alpha)$ [S1].
    *   Fresnel effect ignored [S1].
    *   Incident light $L_i(\omega_i)$ from environment map [S1].

### Numbered Steps

**Stage 1: Geometry Optimization**
1.  **Initialization:** Generate initial geometry using Structure-from-Motion (SfM) and Multi-View Stereo (MVS) [S1] or pretrain a standard 3D Gaussian model [S2]. Initialize environment map channels to $(0.5, 0.5, 0.5)$ [S1].
2.  **Forward Pass (Approximate Renderer):** Render silhouette images $I_{sil}(\theta_g)$ using an approximate differentiable renderer (e.g., Soft Rasterizer [S1]) or standard Gaussian splatting [S2].
3.  **Loss Computation:** Calculate the geometry loss $\mathcal{L}_{geo}$ (Eq. 1) or $\mathcal{L}_{init}$ (Eq. 11) [S1, S2].
    *   **Silhouette Loss [S1]:**
        $$ L_{sil} = 1 - \frac{\tilde{I}_{sil} \otimes I_{sil}}{\tilde{I}_{sil} \oplus I_{sil}} $$
        where $\tilde{I}_{sil}$ is ground truth silhouette, $I_{sil}$ is rendered silhouette, $\otimes$ is element-wise product, $\oplus$ is element-wise sum [S1].
    *   **Laplacian Regularization [S1]:**
        $$ L_{lap} = \|LV\|_2 $$
        where $V$ is the vertex coordinate matrix and $L$ is the mesh Laplacian matrix [S1].
    *   **Normal Consistency [S1]:**
        $$ L_{normal} = \sum_{i,j} [1 - (n_i \cdot n_j)] $$
        summed over triangle pairs $(i,j)$ sharing a common edge [S1].
    *   **Edge Length Loss [S1]:**
        $$ L_{edge} = \sum_i e_i $$
        where $e_i$ is the length of the $i$-th edge [S1].
    *   **Opacity-Mask Loss [S2] (if applicable):**
        $$ L_{mask} = \|\hat{\alpha} - M\|_1 $$
        where $\hat{\alpha}$ is rendered opacity and $M$ is binary foreground mask [S2].
    *   **Color/Normal Loss [S2]:** Standard Gaussian splatting color loss $L_c$ and normal loss $L_n$.
4.  **Update:** Minimize $\mathcal{L}_{geo}$ (or $\mathcal{L}_{init}$) with respect to geometry parameters $\theta_g$ only [S1, S2]. Freeze reflectance parameters $\theta_r$ [S1, S2].

**Stage 2: Reflectance Optimization**
1.  **Freeze Geometry:** Fix geometry parameters $\theta_g$ (vertex positions or Gaussian attributes) [S1, S2].
2.  **Forward Pass (Physically-Based Renderer):** Render color images $I_{rgb}(\theta_r)$ using a physically-based differentiable renderer (Mitsuba 2 for mesh variant [S1], OptiX-based ray tracer for Gaussian variant [S2]).
    *   Compute radiance $L_o(\omega_o; x)$ via the rendering equation:
        $$ L_o(\omega_o; x) = \int_{\Omega} L_i(\omega_i) f_r(\omega_o, \omega_i; x) (\omega_i \cdot n) d\omega_i $$
    *   Reflectance model:
        $$ f_r(\omega_o, \omega_i; x) = \theta_d(x) + \theta_s(\omega_o, \omega_i; x) $$
        $$ \theta_d(x) = \frac{\rho_d(x)}{\pi} $$
        $$ \theta_s(\omega_o, \omega_i; x) = \rho_s(x) \frac{D(h, \alpha) G(\omega_o, \omega_i, n(x))}{(\omega_i \cdot n)(\omega_o \cdot n)\pi} $$
3.  **Loss Computation:** Calculate the reflectance loss $\mathcal{L}_{ref}$ (Eq. 2) or $\mathcal{L}_{1pbr}$ [S1, S2].
    *   **Photometric Loss:**
        $$ L_{rgb} = \|\tilde{I}_{rgb} - I_{rgb}(\theta_r)\|_1 $$
    *   **Albedo Regularization [S1]:**
        $$ R(\theta_r) = \sum_p \left( \theta_s[p] - \frac{\sum_q \theta_s[q] k_{p,q}}{\sum_q k_{p,q}} \right)^2 + \sum_p \frac{(\theta_d[p] - \theta_d[q])^2}{2\sigma_2^2} $$
        where $k_{p,q} = \exp\left(-\frac{\|p-q\|_2^2}{2\sigma_1^2}\right)$ is a Gaussian kernel between vertices/pixels $p, q$ [S1].
    *   **Total Loss:**
        $$ L_{ref} = \lambda_{rgb} L_{rgb} + \lambda_{reg} R(\theta_r) $$
4.  **Update:** Minimize $\mathcal{L}_{ref}$ (or $\mathcal{L}_{1pbr}$) with respect to $\theta_r$ ($\theta_d, \theta_s, r, L_{env}$) only [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_inverse_rendering(input_images, camera_params, initial_geometry, masks=None, variant="mesh"):
    """
    Implements the two-stage optimization for inverse rendering.
    
    Args:
        input_images: List of ground truth RGB images.
        camera_params: Camera extrinsics and intrinsics.
        initial_geometry: Initial mesh vertices V or Gaussian attributes (mu, Sigma, alpha, n).
        masks: Optional binary foreground masks M.
        variant: "mesh" for S1, "gaussian" for S2.
        
    Returns:
        optimized_geometry, optimized_materials, optimized_env_map
    """
    
    # --- Stage 1: Geometry Optimization ---
    theta_g = initial_geometry.copy()
    theta_d = zeros_like(initial_geometry.texture)
    theta_s = zeros_like(initial_geometry.texture)
    r = ones_like(initial_geometry.texture)
    L_env = full((512, 128, 3), 0.5) if variant == "mesh" else full((16, 32, 3), 0.5) # [S1, S2]
    
    iters_stage1 = 200 if variant == "mesh" else 30000 # [S1, S2]
    lr = 0.0001 # [S1]
    
    for _ in range(iters_stage1):
        if variant == "mesh":
            I_sil = render_silhouette(theta_g.vertices, camera_params)
            L_sil = silhouette_loss(I_sil, ground_truth_silhouette)
            L_lap = laplacian_loss(theta_g.vertices)
            L_normal = normal_consistency_loss(theta_g.normals)
            L_edge = edge_length_loss(theta_g.edges)
            L_geo = lambda_sil * L_sil + lambda_lap * L_lap + lambda_normal * L_normal + lambda_edge * L_edge
        else:
            I_rgb_gs, alpha_hat = render_gaussian(theta_g, camera_params)
            L_c = color_loss(I_rgb_gs, input_images)
            L_n = normal_loss(theta_g.normals)
            L_mask = mask_loss(alpha_hat, masks) if masks is not None else 0.0
            L_geo = L_c + L_n + lambda_mask * L_mask
            
        grad_g = grad(L_geo, theta_g)
        theta_g = theta_g - lr * grad_g
        
    # --- Stage 2: Reflectance Optimization ---
    theta_g.requires_grad = False
    
    iters_stage2 = 400 # [S1, S2]
    max_depth = 3      # [S1]
    spp = 4            # Samples per pixel [S1]
    downsample = 4     # [S1]
    
    for _ in range(iters_stage2):
        I_rgb_pbr = render_pbr(
            geometry=theta_g, 
            materials={"theta_d": theta_d, "theta_s": theta_s, "r": r}, 
            env_map=L_env, 
            camera_params=camera_params,
            max_depth=max_depth,
            spp=spp,
            downsample=downsample
        )
        
        L_rgb = l1_loss(I_rgb_pbr, input_images)
        
        if variant == "mesh":
            R_theta = albedo_regularization(theta_s, theta_d)
            L_ref = lambda_rgb * L_rgb + lambda_reg * R_theta
        else:
            L_ref = L_rgb # [S2]
            
        grad_r = grad(L_ref, [theta_d, theta_s, r])
        grad_env = grad(L_ref, L_env)
        
        theta_d = theta_d - lr * grad_r[0]
        theta_s = theta_s - lr * grad_r[1]
        r = r - lr * grad_r[2]
        L_env = L_env - lr * grad_env
        
    return theta_g, theta_d, theta_s, r, L_env

# Standard helper operations
def grad(loss, params):
    return autograd.grad(loss, params, retain_graph=True)

def render_silhouette(vertices, camera_params):
    # Project vertices to screen space, compute coverage per pixel [G]
    return soft_rasterize(vertices, camera_params)

def silhouette_loss(I_sil, I_gt):
    return 1.0 - (I_sil * I_gt) / (I_sil + I_gt + 1e-6)

def laplacian_loss(V):
    # Compute mesh Laplacian matrix L from adjacency, return ||LV||_2 [G]
    L = compute_laplacian_matrix(V)
    return norm(L @ V)

def normal_consistency_loss(normals):
    # Sum [1 - dot(n_i, n_j)] over adjacent face pairs [G]
    return sum(1.0 - dot(n_i, n_j) for n_i, n_j in get_adjacent_face_normals(normals))

def edge_length_loss(edges):
    return sum(length(e) for e in edges)

def render_gaussian(gaussians, camera_params):
    return gaussian_splatting(gaussians, camera_params)

def color_loss(I_pred, I_gt):
    return l1(I_pred, I_gt)

def normal_loss(normals):
    return l1(normals, ground_truth_normals)

def mask_loss(alpha, M):
    return l1(alpha, M)

def render_pbr(geometry, materials, env_map, camera_params, max_depth, spp, downsample):
    return pbr_raytracer(geometry, materials, env_map, camera_params, max_depth, spp, downsample)

def l1_loss(I_pred, I_gt):
    return l1(I_pred, I_gt)

def albedo_regularization(theta_s, theta_d):
    # Compute Gaussian kernel k_{p,q} for adjacent vertices [G]
    k = exp(-sq_dist(vertices) / (2 * sigma1**2))
    reg_s = sum((theta_s[p] - weighted_avg(theta_s, k, p))**2 for p in vertices)
    reg_d = sum((theta_d[p] - theta_d[q])**2 / (2 * sigma2**2) for p, q in get_adjacent_vertices(vertices))
    return reg_s + reg_d

def weighted_avg(values, kernel, center):
    return sum(values[q] * kernel[center, q] for q in neighbors(center)) / sum(kernel[center, q] for q in neighbors(center))
```

### Parameters and Settings
*   **Environment Map Resolution:** $512 \times 128$ [S1] or $16 \times 32$ [S2].
*   **Ray Tracing Depth:** 3 bounces [S1].
*   **Image Downsampling:** Factor of 4 [S1].
*   **Samples Per Pixel (spp):** 4 [S1].
*   **Microfacet Distribution:** GGX [S1].
*   **Fresnel Effect:** Ignored [S1].
*   **Stage 1 Iterations:** 30,000 (Gaussian [S2]) or 200 per view (Mesh [S1]).
*   **Stage 2 Iterations:** 400 per view [S1, S2]. Note: Longer Stage 2 training degrades relighting quality as albedo absorbs illumination information [S2].

### Edge Cases and Pitfalls
*   **Stage 2 Overfitting:** Extending Stage 2 beyond 400 iterations causes the albedo to absorb illumination information, degrading relighting quality [S2].
*   **Memory Consumption:** Physically-based rendering is memory-intensive; downsampling images and limiting ray depth are necessary to avoid excessive memory usage [S1].
*   **Boundary Defects:** Initial SfM/MVS geometry may have boundary defects; the silhouette loss in Stage 1 is critical for correcting these [S1].
*   **Transparency Leakage:** In Gaussian variants, background color may leak through partially transparent regions; the opacity-mask loss $L_{mask}$ pulls splats closer to the surface [S2].

## Operating characteristics
*   **Time Complexity:** Stage 1 takes ~0.5 hours per example on NVIDIA RTX 3090 for the mesh variant [S1] and ~15 minutes on NVIDIA RTX A6000 for the Gaussian variant [S2]. Stage 2 takes 1.5–2.5 hours per example on NVIDIA RTX 3090 [S1] and ~10 minutes on NVIDIA RTX A6000 [S2].
*   **Memory Complexity:** High during Stage 2 due to ray-tracing overhead; mitigated by downsampling and limited bounce depth [S1].
*   **Strengths:** Decouples geometry and material estimation, leading to more stable convergence than simultaneous optimization [S1, S2]. Produces physically plausible materials suitable for relighting and direct deployment in graphics engines [S1].
*   **Limitations:** Requires good initial geometry (SfM/MVS) for Stage 1. Performance degrades if Stage 2 is over-trained [S2]. Computationally expensive compared to approximate rendering alone [S1].
*   **When to Use:** When high-fidelity material estimation and relighting are required, and initial geometry is available [S1, S2].
*   **When Not to Use:** When real-time performance is critical, or when no initial geometry estimate is available [S1, S2].

## Background
The method was introduced in [S1] (IJCAI-23) as a hybrid differentiable rendering approach for inverse rendering. It builds on the observation that approximate renderers are efficient for geometry but poor for material, while physically-based renderers are accurate for material but unstable for geometry optimization [S1]. It differs from NeRF, IDR, and PhySG by using triangle meshes and PBR materials (Cook-Torrance) instead of SDFs/occupancy functions and Spherical Gaussians, enabling direct deployment on graphics engines and better specular handling [S1]. The Gaussian variant [S2] adapts this two-stage strategy to 3D Gaussian Splatting, adding an opacity-mask loss to improve geometry proxy quality for ray-traced occlusion.

## Sources
[S1] Efficient Multi-View Inverse Rendering Using a Hybrid Differentiable Rendering Method, https://doi.org/10.24963/ijcai.2023/205, fetched 2026-10-26
[S2] VisibilitySplat: Ray-Traced Occlusion for Relighting with 3D Gaussian Splatting, https://doi.org/10.24132/csrn.2026-e17, fetched 2026-10-26
