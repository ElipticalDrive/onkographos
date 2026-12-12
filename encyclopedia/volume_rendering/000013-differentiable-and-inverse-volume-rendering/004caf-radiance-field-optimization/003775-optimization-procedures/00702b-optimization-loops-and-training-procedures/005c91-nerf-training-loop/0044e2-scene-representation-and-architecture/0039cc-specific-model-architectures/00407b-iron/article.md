# IRON

Also called: IRON, Inverse Rendering by Optimizing Neural SDFs and Materials, PIR (Photometric Inverse Rendering), Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization

## Overview
IRON is a neural inverse rendering pipeline that reconstructs high-quality 3D geometry and spatially varying materials from photometric images (multi-view images captured with a flashlight co-located with the camera) [S1]. It outputs triangle meshes and material textures suitable for standard graphics pipelines [S1]. Unlike standard NeRF variants that optimize a volumetric radiance field, IRON uses a hybrid optimization scheme: it first recovers correct object topology using volumetric rendering, then refines geometry and disentangles materials from lighting using edge-aware physics-based surface rendering [S1]. The first stage recovers topology because optimizing surface rendering from scratch frequently diverges or converges to incorrect topology without segmentation masks [S1]. The second stage is motivated because the volumetric nature of the first stage is inconsistent with the goal of producing mesh-compatible outputs [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of photometric images captured with a flashlight co-located with a moving camera [S1]. The method assumes opaque objects, no ambient light, and ignores shadows and global illumination effects (inter-reflections) for efficiency [S1].
*   **Output:** A triangle mesh and material textures (diffuse albedo, specular albedo, roughness) [S1].

**Data Structures:**
The method uses four Multi-Layer Perceptrons (MLPs) with positional encoding [S1, S2].
1.  **Neural SDF ($S_{\Theta_s}$):** Maps 3D location $\mathbf{x}$ to a scalar Signed Distance Field (SDF) value $S$ and a 256D local geometric feature descriptor $\mathbf{f}$ [S1, S2].
    *   Layout: $\mathbf{x} \in \mathbb{R}^3 \rightarrow (S, \mathbf{f}) \in \mathbb{R} \times \mathbb{R}^{256}$ [S1, S2].
2.  **Neural Diffuse Albedo ($\beta_{\Theta_\beta}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{n}, \mathbf{f})$ to diffuse albedo $\beta$ [S1].
    *   Layout: $(\mathbf{x}, \mathbf{n}, \mathbf{n}, \mathbf{f}) \in \mathbb{R}^3 \times \mathbb{R}^3 \times \mathbb{R}^3 \times \mathbb{R}^{256} \rightarrow \beta \in \mathbb{R}$ [S1].
    *   Note: In Stage 1, the surface normal $\mathbf{n}$ is replaced by the view direction $-\mathbf{d}$ to treat $\beta$ as a view-dependent radiance field [S1].
3.  **Neural Specular Albedo ($\kappa_{\Theta_\kappa}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{f})$ to specular albedo $\kappa$ [S1].
4.  **Neural Roughness ($\alpha_{\Theta_\alpha}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{f})$ to roughness $\alpha$ [S1]. Small values indicate shiny surfaces; large values indicate less shiny surfaces [S1].

**Parameters:**
*   Light intensity $L$ (scalar) [S1].
*   Light source position $\mathbf{o}$ (assumed co-located with camera in original IRON, but optimized in PIR variant) [S1, S2].
*   Hyperparameters for edge sampling: max steps $K$, step size $\epsilon$, threshold $\delta$ [S1].

**Numbered Steps:**

1.  **Stage 1: Volumetric Radiance Field Rendering (Topology Recovery)**
    *   Optimize $S_{\Theta_s}$ and $\beta_{\Theta_\beta}$ by treating $\beta_{\Theta_\beta}(\mathbf{x}, \mathbf{n}, \mathbf{n}, \mathbf{f})$ as a view-dependent neural radiance field [S1].
    *   Substitute the view direction $-\mathbf{d}$ for the second $\mathbf{n}$ in $\beta_{\Theta_\beta}$ [S1].
    *   Perform volumetric rendering of the neural SDF $S_{\Theta_s}$ and colors $\beta_{\Theta_\beta}(\mathbf{x}, \mathbf{n}, -\mathbf{d}, \mathbf{f})$ [S1].
    *   Goal: Recover correct object topology (number and location of holes) [S1].
    *   *Pitfall:* Skipping this stage and optimizing surface rendering from scratch often leads to divergence or local minima with incorrect topology unless segmentation masks are provided [S1].

2.  **Stage 2: Edge-aware Physics-based Surface Rendering (Refinement)**
    *   Jointly optimize $S_{\Theta_s}$, $\beta_{\Theta_\beta}$, $\kappa_{\Theta_\kappa}$, $\alpha_{\Theta_\alpha}$, and light intensity $L$ [S1].
    *   Use physics-based rendering to model surface interactions [S1].
    *   Light model: The flashlight is modeled as a point light source [S1, S2]:
        $$
        L_i(\mathbf{o}; \mathbf{x}) = \frac{L}{\|\mathbf{x} - \mathbf{o}\|^2}
        $$
        Where $L$ is light intensity, $\mathbf{x}$ is surface location, and $\mathbf{o}$ is light/camera position [S1].
    *   Implement edge sampling to generate unbiased gradient estimates for neural SDFs around depth discontinuities [S1].

**Edge Sampling Algorithm (Algorithm 1):**
To handle gradients at edges (occlusion boundaries) for neural SDFs:
1.  Input: Ray-surface intersection $\hat{\mathbf{x}}$ [S1].
2.  Initialize $\mathbf{x}_t = \hat{\mathbf{x}}$ [S1].
3.  Loop $i$ from 1 to $K$:
    *   Calculate normal $\mathbf{n}_t$ at $\mathbf{x}_t$ [S1].
    *   If $(\frac{\mathbf{x}_t - \mathbf{o}}{\|\mathbf{x}_t - \mathbf{o}\|_2})^T \mathbf{n}_t < \delta$, return $\mathbf{x}_t$ [S1].
    *   Else, update $\mathbf{x}_t \leftarrow \mathbf{x}_t + \epsilon \cdot (\mathbf{n}_t - \mathbf{o}_{-t} (\mathbf{o}_{-t})^T \mathbf{n}_t)$ [S1].
        *   *Note:* The term $\mathbf{o}_{-t}$ represents the normalized vector from the surface to the light/camera, i.e., $\frac{\mathbf{x}_t - \mathbf{o}}{\|\mathbf{x}_t - \mathbf{o}\|_2}$ [S1]. The update step projects the normal onto the tangent plane to move along the surface away from the light direction to find the edge point [S1].
4.  If loop finishes, return NOT FOUND [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def locate_edge_points(x_hat, o, K, epsilon, delta, get_normal):
    """
    Locate edge points for neural SDF rendering.
    
    Args:
        x_hat: numpy array, ray-surface intersection point.
        o: numpy array, light/camera position.
        K: int, max number of steps.
        epsilon: float, step size.
        delta: float, threshold for edge detection.
        get_normal: callable, returns surface normal at a point.
        
    Returns:
        numpy array: edge point, or None if not found.
    """
    x_t = x_hat.copy()
    
    for _ in range(K):
        n_t = get_normal(x_t)
        vec_to_light = x_t - o
        dist = np.linalg.norm(vec_to_light)
        
        if dist == 0:
            x_t = x_t + epsilon * n_t
            continue
            
        unit_vec_to_light = vec_to_light / dist
        dot_product = np.dot(unit_vec_to_light, n_t)
        
        if dot_product < delta:
            return x_t
        else:
            projection = dot_product * unit_vec_to_light
            tangent_component = n_t - projection
            x_t = x_t + epsilon * tangent_component
            
    return None

def cook_torrance_brdf(n, l, v, beta, kappa, alpha):
    """
    Standard Cook-Torrance BRDF evaluation [G].
    Args:
        n, l, v: numpy arrays, normal, light direction, view direction.
        beta: diffuse albedo.
        kappa: specular albedo.
        alpha: roughness parameter.
    Returns:
        numpy array, reflected radiance.
    """
    h = (l + v) / np.linalg.norm(l + v)
    nh = np.clip(np.dot(n, h), 0.0, 1.0)
    lh = np.clip(np.dot(l, h), 0.0, 1.0)
    nv = np.clip(np.dot(n, v), 0.0, 1.0)
    
    alpha_sq = alpha * alpha
    denom = 4.0 * max(nh * nh * (alpha_sq - 1.0) + 1.0, 1e-8)
    D = alpha_sq / (np.pi * denom * denom)
    
    F = 1.0 - lh
    F = np.power(F, 5.0)
    
    sg = 0.5
    radiance = beta * np.dot(n, l) / np.pi + kappa * D * F * sg / (4.0 * max(nh * nv, 1e-8))
    return radiance

def render_stage1(x, d, sdf_net, beta_net):
    """
    Stage 1: Volumetric rendering using beta as view-dependent color.
    """
    s, f = sdf_net(x)
    beta = beta_net(x, -d, -d, f)
    return s, beta

def render_stage2(x, n, f, o, L, sdf_net, beta_net, kappa_net, alpha_net):
    """
    Stage 2: Physics-based surface rendering.
    """
    beta = beta_net(x, n, n, f)
    kappa = kappa_net(x, n, f)
    alpha = alpha_net(x, n, f)
    
    dist_sq = np.linalg.norm(x - o)**2
    light_intensity = L / dist_sq
    
    l = (o - x) / np.linalg.norm(o - x)
    v = -l
    
    radiance = cook_torrance_brdf(n, l, v, beta, kappa, alpha) * light_intensity
    return radiance
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** IRON achieves significantly better inverse rendering quality compared to prior works [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Produces mesh-compatible outputs (triangle meshes and textures) [S1].
    *   Hybrid optimization ensures correct topology recovery (Stage 1) and detailed geometry/material disentanglement (Stage 2) [S1].
    *   Edge sampling algorithm improves reconstruction quality around depth discontinuities [S1].
*   **Limitations:**
    *   Assumes opaque objects [S1].
    *   Original IRON assumes ideal collocated camera-lighting and ignores self-shadows and inter-reflections [S1, S2].
    *   If Stage 1 is skipped, optimization diverges or gets stuck in local minima without segmentation masks [S1].
*   **When to use:** When high-quality 3D digitization, object manipulation, or relighting is required from photometric images, and mesh output is desired [S1, S2].
*   **When not to use:** For transparent/translucent objects, or when ambient light is present and cannot be ignored [S1].

## Background
*   **Origin:** IRON was proposed by Kai Zhang, Fujun Luan, Zhengqi Li, and Noah Snavely from Cornell University, Adobe Research, and Google Research [S1].
*   **Paper:** "IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images" [S1].
*   **History:** The method builds on neural SDF representations (like IDR, NeuS) and neural radiance fields (NeRF) [S1, S2]. It addresses the limitation that the volumetric nature of radiance field optimization is inconsistent with the goal of producing mesh-compatible outputs [S1].
*   **Development:** A subsequent method, PIR (Photometric Inverse Rendering), extends IRON by jointly optimizing light source position to account for self-shadows and using DINO features for material regularization, addressing IRON's simplifications [S2].

## Sources
[S1] IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images, https://doi.org/10.1109/cvpr52688.2022.00548, fetched 2026-10-26
[S2] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
