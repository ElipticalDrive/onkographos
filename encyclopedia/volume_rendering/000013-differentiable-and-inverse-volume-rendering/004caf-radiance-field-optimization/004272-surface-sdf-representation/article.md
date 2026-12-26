# Surface-SDF Representation


## Overview
Surface-SDF Representation methods reconstruct 3D geometry and appearance by optimizing a Signed Distance Function (SDF) field alongside a color field, using differentiable volume rendering to supervise the SDF's zero-level set [G]. Builds on [Radiance-field optimization](44-radiance-field-optimization.md). Unlike standard radiance-field methods that model density as a free parameter, this family explicitly enforces geometric priors by mapping SDF values to volume density via the derivative of a cumulative distribution function, ensuring the surface is well-defined and converges with lower geometric bias [G]. It sets itself apart from occupancy-based methods (e.g., [Surface NeRF](7385-surface-nerf.md)) by providing a continuous, differentiable distance metric that facilitates more stable gradient-based optimization of surface topology [G].

## Shared principles
The core mechanism unifying this family is the conversion of an implicit SDF $f(\mathbf{x})$ into a volume density $\sigma(t)$ suitable for differentiable volume rendering [G]. This is achieved by treating the SDF as a potential function and deriving density from the probability distribution of the surface intersection along a ray [G].

**SDF to Density Conversion:**
Let a ray be defined as $\mathbf{p}(t) = \mathbf{o} + t\mathbf{v}$ [G]. The SDF value at a point is $d = f(\mathbf{p}(t))$ [G]. The weight function is derived from the probability density function (PDF) $\phi_s$, which is the derivative of a cumulative distribution function (CDF) $\Phi_s$ [G]. In the standard formulation (e.g., [NeuS](6060-neus.md)), $\Phi_s$ is the logistic sigmoid CDF:
$$ \Phi_s(x) = \frac{1}{1 + e^{-sx}} $$
$$ \phi_s(x) = \frac{s e^{-sx}}{(1 + e^{-sx})^2} $$
Here, $s$ is a sharpness parameter (often learnable) controlling the width of the surface layer [G].

**Alpha Computation:**
For a ray segment between $t_i$ and $t_{i+1}$, the alpha $\alpha_i$ (opacity) is computed using the CDF values at the endpoints to ensure unbiased volume rendering in the first-order approximation:
$$ \alpha_i = \max\left( \frac{\Phi_s(f(\mathbf{q}_i)) - \Phi_s(f(\mathbf{q}_{i+1}))}{\Phi_s(f(\mathbf{q}_i))}, 0 \right) $$
where $\mathbf{q}_i = \mathbf{p}(t_i)$ [G]. This formulation avoids the numerical instability of directly integrating density when the SDF gradient is not normalized [G].

**Eikonal Regularization:**
To ensure $f(\mathbf{x})$ represents a true distance function, the gradient magnitude is regularized to 1:
$$ L_{eikonal} = \sum_{\mathbf{x}} (\|\nabla f(\mathbf{x})\|_2 - 1)^2 $$
[G]. This constraint stabilizes training and ensures that the zero-level set corresponds to the actual surface [G].

**Rendering:**
The final color $C(\mathbf{o}, \mathbf{v})$ is accumulated via standard volume rendering:
$$ C(\mathbf{o}, \mathbf{v}) = \sum_i w_i \mathbf{c}_i, \quad w_i = T_i \alpha_i, \quad T_i = \prod_{j=0}^{i-1} (1 - \alpha_j) $$
where $\mathbf{c}_i$ is the color predicted by a color network at the sample point, often conditioned on the surface normal $\mathbf{n} = \nabla f / \|\nabla f\|$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_sdf_family(rays_o, rays_d, sdf_mlp, color_mlp, s, num_samples):
    """
    rays_o: list of [x, y, z] camera origins
    rays_d: list of [x, y, z] camera directions
    s: sharpness parameter
    """
    rendered_colors = []
    for o, d in zip(rays_o, rays_d):
        # 1. Ray Sampling
        t_samples = [i / (num_samples - 1) for i in range(num_samples)]
        points = [[o[j] + d[j] * t for j in range(3)] for t in t_samples]
        
        # 2. SDF and Gradient Evaluation
        sdf_vals = [sdf_mlp(p)[0] for p in points]
        normals = []
        for i, p in enumerate(points):
            eps = 1e-5
            df_dx = (sdf_mlp([p[0]+eps, p[1], p[2]])[0] - sdf_mlp([p[0]-eps, p[1], p[2]])[0]) / (2*eps)
            df_dy = (sdf_mlp([p[0], p[1]+eps, p[2]])[0] - sdf_mlp([p[0], p[1]-eps, p[2]])[0]) / (2*eps)
            df_dz = (sdf_mlp([p[0], p[1], p[2]+eps])[0] - sdf_mlp([p[0], p[1], p[2]-eps])[0]) / (2*eps)
            g = [df_dx, df_dy, df_dz]
            norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2) + 1e-5
            normals.append([g[0]/norm, g[1]/norm, g[2]/norm])
            
        # 3. Alpha Computation
        def phi_s(x):
            return 1.0 / (1.0 + math.exp(-s * x))
            
        alphas = []
        for i in range(len(sdf_vals) - 1):
            phi_curr = phi_s(sdf_vals[i])
            phi_next = phi_s(sdf_vals[i+1])
            alpha = max((phi_curr - phi_next) / (phi_curr + 1e-5), 0.0)
            alphas.append(alpha)
            
        # 4. Color Computation
        colors = []
        for i in range(len(alphas)):
            t_mid = (t_samples[i] + t_samples[i+1]) / 2.0
            p_mid = [o[j] + d[j] * t_mid for j in range(3)]
            n_mid = [(normals[i][j] + normals[i+1][j])/2.0 for j in range(3)]
            color = color_mlp(p_mid, d, n_mid)
            colors.append(color)
            
        # 5. Volume Rendering
        transmittance = 1.0
        rendered_color = [0.0, 0.0, 0.0]
        for i in range(len(alphas)):
            weight = transmittance * alphas[i]
            rendered_color = [rendered_color[j] + weight * colors[i][j] for j in range(3)]
            transmittance *= (1.0 - alphas[i])
        rendered_colors.append(rendered_color)
    return rendered_colors
```

## Subtopics

### [NeuS](6060-neus.md)
NeuS is the foundational method for this family, jointly optimizing an SDF network and a color network from multi-view RGB images. It differs from [Surface NeRF](7385-surface-nerf.md) by learning the SDF from scratch rather than extracting it from a pre-trained density field, and from [Instant-NSR](12440-instant-nsr.md) by using a standard MLP without hash encoding, which may converge slower but provides a baseline for the SDF-volume rendering formulation. Choose NeuS when high-fidelity geometry is required and computational resources allow for slower MLP-based training.

### [Surface NeRF](7385-surface-nerf.md)
Surface NeRF converts a pre-trained NeRF into a mesh and surface light field by optimizing a density grid and the NeRF parameters to support surface-only evaluation. It differs from [NeuS](6060-neus.md) and [Instant-NSR](12440-instant-nsr.md) by starting from an existing volume-rendered NeRF and extracting a mesh via isosurface extraction, whereas the siblings learn the SDF and radiance jointly from scratch using differentiable volume rendering. Choose this method when you have a pre-trained NeRF and want to accelerate rendering by avoiding volumetric raycasting, accepting potential noise in the initial geometry.

### [Instant-NSR](12440-instant-nsr.md)
Instant-NSR accelerates SDF-based reconstruction by using multi-resolution hash encoding (from [Instant-NGP](instant-ngp.md)) and a Truncated SDF (TSDF) formulation. It differs from [NeuS](6060-neus.md) by explicitly truncating the SDF range to $[-1, 1]$ via a sigmoid function $\pi(f(\mathbf{x}))$ before applying the density distribution, which prevents gradient explosion and numerical instability associated with large temperature parameters in hash grids. Choose this method when training speed is critical and the scene fits within the hash grid's resolution limits.

### [Neural Emitter Field](17084-neural-emitter-field.md)
The Neural Emitter Field (NEF) models light sources using an SDF-based pipeline, pre-integrating emission to enable real-time rendering of complex luminaires. It differs from sibling methods like [NeuS](6060-neus.md) which model scene geometry and albedo, by specifically focusing on the emission properties of light sources, often integrated into a larger SDF-based reconstruction pipeline. It avoids the linear scaling cost of analytical methods like LTC with respect to emitter vertex count. Choose this method when dealing with complex, dynamic, or physically-based lighting in a neural rendering context.

### [PIFu (SDF variant)](22505-pifu-sdf-variant.md)
This variant adapts PIFu by replacing the volume occupancy field with an SDF to describe human shape, providing more informative geometric priors than binary occupancy. It additionally predicts an RGB field for texture and estimates ambient light and surface reflectivity parameters to enable relighting in novel scenes. It differs from the original PIFu by using SDFs instead of occupancy fields, allowing for smoother surface extraction and better handling of fine details. Choose this method for single-view human reconstruction where geometric continuity and relighting capabilities are required.

### Neural Material Field
**Definition:**
Neural fields $F_a$ and $F_\rho$ model spatially-varying material using a GGX microfacet BRDF, where $F_a$ outputs diffuse ($K_d$) and specular ($K_s$) albedo, and $F_\rho$ outputs roughness ($\rho$) [S1].

**Formula:**
The material parameters are predicted from the latent code $z(\mathbf{x})$ of the SDF field $F_d$:
$$ K_d(\mathbf{x}), K_s(\mathbf{x}) = F_a(z(\mathbf{x})), \quad \rho(\mathbf{x}) = F_\rho(z(\mathbf{x})) \quad \text{[S1]} $$
Energy conservation is enforced via a regularization loss:
$$ L_{mreg} = \sum_{\mathbf{x} \in S} \|\hat{M}(\mathbf{x}) - \hat{M}(\mathbf{x}+\epsilon)\|_2 + \sum_{\mathbf{x} \in S} (\hat{K}_d(\mathbf{x}) + \hat{K}_s(\mathbf{x}) - 1)_+ \quad \text{[S1]} $$
where $\hat{M} \in \{\hat{K}_d, \hat{K}_s, \hat{\rho}\}$, $\epsilon$ is a small perturbation, and $(\cdot)_+$ is the ReLU function [S1].

**Pitfall:**
Energy conservation: The sum of diffuse and specular albedo must not exceed 1. This is enforced via the ReLU loss term [S1].

### Prior-guided SDF Adaptation
**Step:**
Iterate sphere tracing: Query $s(\mathbf{X}_n)$ at $\mathbf{X}_n = \mathbf{o} + (t_{start} + \sum_{i=0}^{n-1} s(\mathbf{X}_i)) \mathbf{d}$. Stop when $s(\mathbf{X}_n)$ converges to 0 or iterations exceed $n_{max}=12$ [S2].

**Formula:**
The 3D SDF loss ensures surface points predicted by an occupancy field have zero SDF value:
$$ L_{3D SDF} = \|s(\mathbf{X}_s)\|_2^2, \quad \text{where } \mathbf{X}_s \text{ are points where occupancy } o(\mathbf{X}_s) = 0.5 \quad \text{[S2]} $$
A mask loss aligns the intersection masks from the occupancy field ($M_{o,v}$) and the SDF field ($M_{s,v}$):
$$ L_{mask,v} = \|M_{o,v} - M_{s,v}\|_2^2 \quad \text{[S2]} $$

**Parameter:**
$n_{max}$: Maximum number of sphere tracing iterations, set to 12 empirically [S2].

### SDF Inverse Rendering Optimization Pipeline
**Step:**
Initialize the SDF field with a sphere geometry [S3]. Apply a coarse-to-fine scheme: repeatedly upscale the voxel grid resolution by a factor of 2 after a fixed, sufficiently large number of iterations [S3]. In each iteration, compute the L1 loss between a batch of reference images and the rendered images [S3]. After every iteration, redistances the SDF to enforce the eikonal constraint using a fast sweeping method [S3].

**Parameter:**
Adam optimizer learning rate set to $10^{-2}$ [S3].

**Layout:**
Voxel grids store the SDF values along with material parameters: albedo, roughness, and metallic [S3].

**Pitfall:**
Extreme gradients from poor sampling can cause optimization to diverge (local blow-ups); effective silhouette sampling reduces gradient variance and prevents this [S3].

## Background
The Surface-SDF representation family emerged as a solution to the "geometric bias" inherent in standard NeRF-based density representations, which often produce thick, noisy surfaces [G]. The foundational work [NeuS](6060-neus.md) introduced the differentiable volume rendering of SDFs, establishing the link between SDF gradients and surface normals for shading [G]. Subsequent works like [Instant-NSR](12440-instant-nsr.md) adapted this to hash grids for speed, while [Surface NeRF](7385-surface-nerf.md) explored post-processing existing NeRFs [G]. The family has been extended to include material modeling [S1], human reconstruction [S2], and emitter modeling [G], becoming a standard approach for high-fidelity neural surface reconstruction.

## Sources
[S1] I 2 -SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
[S2] HumanGen: Generating Human Radiance Fields with Explicit Priors, https://doi.org/10.1109/cvpr52729.2023.01207, fetched 2026-10-29
[S3] A Simple Approach to Differentiable Rendering of SDFs, https://doi.org/10.1145/3680528.3687573, fetched 2026-10-26
