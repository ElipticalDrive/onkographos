# Dual Rendering Equation Optimization

Also called: Deformable Radiance Field Optimization, Volume Rendering and Optimization, Volume and Surface Rendering Loss

## Overview
Dual Rendering Equation Optimization is a differentiable volume rendering technique that simultaneously optimizes scene geometry and appearance by minimizing a combined loss derived from two distinct rendering models: a volumetric accumulation model and a surface reflectance model [S1, unofficial]. Unlike standard NeRF approaches that rely solely on volume rendering [4972-neural-radiance-fields.md], this method explicitly supervises surface properties (color, normals) alongside volumetric color, enabling robust reconstruction of scenes with complex surface interactions [S1, unofficial]. It is particularly suited for scenarios where surface geometry is as critical as volumetric density, such as tensor-based scene representations or deformable surgical tissue reconstruction [S1, unofficial][S2].

## How it works
The method optimizes a scene representation (typically a tensor field or neural radiance field) by evaluating two distinct rendering equations within a single differentiable pipeline and combining their errors [S1, unofficial][S2].

### Inputs and Outputs
*   **Inputs:** Camera poses, viewing directions, ground-truth RGB images $C_{gt}$, and optionally ground-truth depth maps $D_{gt}$ or normal maps $n_{gt}$ [S1, unofficial][S2].
*   **Outputs:** Optimized scene parameters (e.g., density $\sigma$, color $c$, BRDF parameters, displacement fields) [S1, unofficial][S2].

### Data Structures
The specific data structures depend on the underlying representation (Tensorial vs. Neural Field), but generally include:
1.  **Scene Tensor/Field:** Stores density $\sigma$, color $c$, and potentially BRDF parameters or displacement vectors at sampled 3D points [S1, unofficial][S2].
2.  **Ray Sampler:** Generates points $x_j$ along rays $r(t) = o + td$ [S1, unofficial][S2].
3.  **Networks:**
    *   $F_\Theta$: Predicts color and occupancy/density from spatial coordinates [S2].
    *   $G_\Phi$: Predicts additional attributes (e.g., displacement for deformable fields) [S2].
    *   $B_{dec}$: BRDF decoder predicting BRDF values $bval$ [S1, unofficial].

### Numbered Steps
1.  **Ray Sampling:** For each pixel, emit a ray $r$ from origin $o$ in direction $d$ [S1, unofficial][S2]. Sample $N$ (or $m$) points $x_j$ along the ray [S1, unofficial][S2]. In deformable contexts, points may be sampled via depth-cueing ray marching to concentrate samples near surfaces [S2].
2.  **Attribute Prediction:** Query the scene representation at each sampled point $x_j$ to obtain density $\sigma(x_j)$ and color $c(x_j)$ [S1, unofficial][S2]. For tensorial representations, also query surface normal $n(x_j)$ and BRDF value $bval$ [S1, unofficial].
3.  **Volume Rendering (Volumetric Branch):** Compute the volumetric color $C_{vl}(r)$ using the standard volume rendering integral [S1, unofficial]:
    $$ C_{vl}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i, \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    Where $\delta_i$ is the distance between adjacent samples [S1, unofficial].
4.  **Surface Rendering (Surface Branch):** Compute the surface color $L(x, d)$ by approximating the reflectance equation [S1, unofficial]:
    $$ L(x, d) = bval \cdot L_i(x, d) (n \cdot d) $$
    Where $L_i(x, d)$ is the incident light field (often ambient or precomputed) and $n$ is the surface normal [S1, unofficial].
    *Note: In deformable field optimizations (e.g., D-NeRF style), the rendered color $\hat{C}$ and depth $\hat{D}$ are computed using weights $w_j$ [S2]:*
    $$ w_j = (1 - \exp(-\sigma(x_j)\Delta s_j)) \exp\left(-\sum_{k=1}^{j-1} \sigma(x_k)\Delta s_k\right), \quad \Delta s_j = s_{j+1} - s_j $$
    $$ \hat{C}(r(s)) = \sum_{j=1}^{m-1} w_j c(x_j, d) $$
    $$ \hat{D}(r(s)) = \sum_{j=1}^{m-1} w_j s_j $$
    Where $\Delta s_j = s_{j+1} - s_j$ [S2].
5.  **Loss Calculation:** Compute the total loss based on the specific variant:
    *   **Tensorial/Surface Variant [S1, unofficial]:**
        $$ \text{loss} = \lambda_1 \| L(x, d) - C_{gt} \|_2^2 + \lambda_2 \| C_{vl}(r) - C_{gt} \|_2^2 + \lambda_3 \| n - n_{gt} \|_2^2 $$
    *   **Deformable/Depth Variant [S2]:**
        $$ \mathcal{C}(r(s)) = \| \hat{C}(r(s)) - I[u, v] \|_2^2 + \lambda \| \hat{D}(r(s)) - D_i[u, v] \| $$
        Where $I[u, v]$ is the ground-truth image pixel and $D_i[u, v]$ is the ground-truth depth [S2].
6.  **Optimization:** Update network parameters $\Theta$ and $\Phi$ using gradient descent [S1, unofficial][S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_dual_rendering(scene_params, camera_data, gt_images, gt_depths=None, gt_normals=None):
    # Constants from evidence [S1, unofficial][S2]
    lambda1 = 1.0  # Surface loss weight
    lambda2 = 1.0  # Volume loss weight
    lambda3 = 0.5  # Normal consistency weight
    lam_depth = 0.1  # Depth loss weight [S2]
    surface_threshold = 5000  # Iterations before activating surface loss [S1, unofficial]
    decay_factor = 0.99  # Iterative decay for volume loss weight [S1, unofficial]
    incident_light = 1.0  # Precomputed ambient light field [S1, unofficial]

    for iteration in range(max_iterations):
        frame = camera_data[iteration % len(camera_data)]  # [G]
        for pixel in frame:
            ray_o, ray_d = pixel.origin, pixel.direction
            points = sample_points_along_ray(ray_o, ray_d, N_or_m)  # [G]
            sigma, color = F_Theta(points)  # [G]
            normal, bval = B_dec(points) if surface_branch else (None, None)  # [G]

            if tensorial_variant:
                delta = points[1].depth - points[0].depth  # [G]
                T = 1.0
                C_vl = 0.0
                for i in range(len(points)):
                    C_vl += T * (1.0 - math.exp(-sigma[i] * delta)) * color[i]
                    T *= math.exp(-sigma[i] * delta)
                # Surface branch loss [S1, unofficial]
                if surface_branch:
                    # Compute dot product for a representative surface point
                    n_dot_d = sum(normal[j].x * ray_d.x + normal[j].y * ray_d.y + normal[j].z * ray_d.z for j in range(len(points))) / len(points)
                    L = bval * incident_light * n_dot_d
                    C_gt = gt_images[pixel.u, pixel.v]
                    n_gt = gt_normals[pixel.u, pixel.v] if gt_normals is not None else normal[0]
                    loss = lambda1 * (L - C_gt)**2 + lambda2 * (C_vl - C_gt)**2 + lambda3 * sum((normal[j].x - n_gt.x)**2 + (normal[j].y - n_gt.y)**2 + (normal[j].z - n_gt.z)**2 for j in range(len(normal)))
                    if iteration < surface_threshold:
                        lambda1 = 0.0
                    else:
                        lambda2 *= decay_factor
                else:
                    loss = lambda2 * (C_vl - gt_images[pixel.u, pixel.v])**2
            else:
                delta_s = [points[j+1].depth - points[j].depth for j in range(len(points)-1)]
                sigma_s = sigma[:-1]
                T = 1.0
                w = []
                for j in range(len(delta_s)):
                    w.append((1.0 - math.exp(-sigma_s[j] * delta_s[j])) * T)
                    T *= math.exp(-sigma_s[j] * delta_s[j])
                C_hat = sum(w[j] * color[j] for j in range(len(w)))
                D_hat = sum(w[j] * points[j].depth for j in range(len(w)))
                # Deformable/Depth loss [S2]
                I = gt_images[pixel.u, pixel.v]
                D_gt = gt_depths[pixel.u, pixel.v] if gt_depths is not None else 0.0
                loss = (C_hat - I)**2 + lam_depth * (D_hat - D_gt)
            loss.backward()  # [G]
        optimizer.step()  # [G]
```

### Parameters and Typical Values
*   $\lambda_1, \lambda_2, \lambda_3$: Loss weights for surface rendering, volume rendering, and normal consistency, respectively [S1, unofficial].
*   $\lambda$: Weight for depth loss in deformable optimization [S2].
*   $bval$: BRDF value decoded by $B_{dec}$ [S1, unofficial].
*   $N, m$: Number of samples per ray [S1, unofficial][S2].

### Edge Cases and Pitfalls
*   **Surface Initialization:** In the tensorial variant, $\lambda_1$ is set to 0 initially (before a certain number of iterations) because the scene surface is not yet defined [S1, unofficial]. Once the threshold is reached, $\lambda_2$ gradually decreases over subsequent iterations [S1, unofficial].
*   **Corrupt Depth:** In deformable surgical scenes, stereo depth maps may contain corrupt values due to fuzzy pixels or specular highlights [S2]. Supervising directly on depth can lead to overfitting and artifacts [S2]. Statistical depth refinement or smoothing is required to handle minority corrupt depth against majority normal depth [S2].
*   **Loss Bias:** Using $L_1$ loss in primal rendering can introduce bias, requiring large sample counts [S4]. Control variates can mitigate this [S4].

## Subtopics

### [Texture Optimization for Volume Synthesis](12807-texture-optimization-for-volume-synthesis.md)
Synthesizes a 3D cloud volume $V$ from example voxel blocks $C_{ex}$ by minimizing an energy function measuring the distance between input image pixel blocks and rendered voxel blocks. It adapts patch-based texture synthesis (Kwatra et al.) to 3D, treating voxel blocks as texture patches.

### Dual Rendering for Multi-View Optimization
Optimizes dynamic radiance fields using Time-of-Flight (C-ToF) and RGB data [S3]. Gaussians are rendered twice using a differentiable rasterizer: once for the C-ToF view to compute a quad loss, and once for the RGB view to compute a color loss [S3].

### Heterogeneous Volume Reconstruction with DRT
Reconstructs heterogeneous volumes using Differentiable Ray Tracing (DRT) [S4]. It processes full images (8-10 reference views) rather than random subsets [S4]. Control variates are used to reduce primal rendering overhead, as plain DRT without control variates requires ~4-8 times more samples to reach similar quality, while the adjoint phase runtime remains identical [S4].

## Operating characteristics
*   **Complexity:** The dual-branch approach increases computational cost compared to single-branch NeRF due to the additional surface integral approximation and normal/BRDF computations [S1, unofficial].
*   **Performance:** In deformable contexts, depth supervision helps stabilize reconstruction but requires careful handling of corrupt depth data [S2].
*   **Strengths:** Explicit surface supervision improves geometry accuracy and handles reflective surfaces better than pure volume rendering [S1, unofficial].
*   **Limitations:** Requires careful tuning of loss weights ($\lambda_1, \lambda_2, \lambda_3$) and iteration thresholds for surface activation [S1, unofficial]. Corrupt depth data can degrade performance if not refined [S2].

## Background
The concept of dual rendering equations originates from the need to jointly optimize volumetric and surface properties in scene representations [S1, unofficial]. The tensorial formulation was introduced in "STensoRRF: Tensorial Relighting Radiance Field for Single-Tensor Scene Representation" [S1, unofficial], which combines NeRF-style volume rendering with a reflectance equation for surface points. The deformable variant, often referred to as Deformable Radiance Field Optimization, was applied to robotic surgery reconstruction in "Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery" [S2], leveraging depth cues and displacement fields. Multi-modal optimization variants render Gaussians twice using a differentiable rasterizer to compute separate losses for C-ToF and RGB views [S3]. Adjoint-based inverse rendering variants reconstruct heterogeneous volumes using Differentiable Ray Tracing (DRT) with control variates to reduce primal rendering overhead [S4].

## Sources
[S1] STensoRRF:Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation, https://doi.org/10.20944/preprints202401.1085.v1, fetched 2026-10-30 (unofficial)
[S2] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
[S3] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S4] Recursive Control Variates for Inverse Rendering, https://research.nvidia.com/labs/rtr/publication/nicolet2023recursive/, fetched 2026-11-08
