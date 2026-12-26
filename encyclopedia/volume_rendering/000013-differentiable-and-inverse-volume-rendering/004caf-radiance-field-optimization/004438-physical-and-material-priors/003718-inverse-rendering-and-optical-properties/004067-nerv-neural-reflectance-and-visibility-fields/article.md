# NeRV (Neural Reflectance and Visibility Fields)
Also called: Neural Reflectance and Visibility Fields

## Overview
NeRV is a differentiable inverse rendering method that reconstructs a relightable 3D scene representation from images taken under unconstrained, known lighting conditions [S2]. It extends Neural Radiance Fields (NeRF) by explicitly modeling volume density, surface geometry, and material properties, while introducing a Neural Visibility Field to efficiently approximate light transport [S2]. Unlike sibling methods that are limited to single point lights or require prohibitively expensive brute-force visibility computations during optimization, NeRV enables training with arbitrary environment lighting and one-bounce indirect illumination by replacing line integrals with learned neural approximations [S2].

## How it works
**Inputs:** A set of images of a scene with known, unconstrained lighting (e.g., environment maps) and corresponding camera poses [S2].
**Outputs:** Three Multi-Layer Perceptrons (MLPs) representing the scene: a shape MLP, a reflectance MLP, and a visibility MLP [S2].

**Data Structures:**
1. **Shape MLP ($\text{MLP}_\theta$):**
   * Input: 3D position $\mathbf{x} \in \mathbb{R}^3$.
   * Output: Volume density $\sigma \in \mathbb{R}$ [S2].
2. **Reflectance MLP ($\text{MLP}_\psi$):**
   * Input: 3D position $\mathbf{x} \in \mathbb{R}^3$.
   * Output: Diffuse albedo $\mathbf{a} \in \mathbb{R}^3$ and specular roughness $\gamma \in \mathbb{R}$ [S2].
3. **Visibility MLP ($\text{MLP}_\phi$):**
   * Input: 3D position $\mathbf{x} \in \mathbb{R}^3$ and 2D incoming light direction $\boldsymbol{\omega}_i$ [S1, unofficial][S2].
   * Output: Approximated visibility $\tilde{V}_\phi \in [0, 1]$ and expected termination depth $t_0 \in \mathbb{R}$ [S2].

**Surface Normal:**
The surface normal $\mathbf{n}$ is computed as the negative normalized gradient of the shape MLP's output with respect to position, using automatic differentiation [S2]:
$$ \mathbf{n}(\mathbf{x}) = -\frac{\nabla_\mathbf{x} \sigma(\mathbf{x})}{\| \nabla_\mathbf{x} \sigma(\mathbf{x}) \|} $$

**Rendering Equation:**
The incident illumination $L_i$ is decomposed into direct lighting $L_e$ (from the environment map) and indirect lighting $L$ (reflected from other surfaces) [S2]. The reflected radiance $L_r$ at point $\mathbf{x}$ towards view direction $\boldsymbol{\omega}_o$ is:
$$ L_r(\mathbf{x}, \boldsymbol{\omega}_o) = \int_S (L_e(\mathbf{x}, \boldsymbol{\omega}_i) + L(\mathbf{x}, -\boldsymbol{\omega}_i)) R(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o) d\boldsymbol{\omega}_i $$
where $R$ is a microfacet BRDF parameterized by $\mathbf{a}$, $\gamma$, and $\mathbf{n}$ [S2].

**Direct Lighting Approximation:**
True visibility $V$ along a ray from $\mathbf{x}$ in direction $\boldsymbol{\omega}_i$ is replaced by the neural visibility approximation $\tilde{V}_\phi(\mathbf{x}, \boldsymbol{\omega}_i)$ [S2]. The direct lighting component of the camera ray radiance $L(\mathbf{c}, \boldsymbol{\omega}_o)$ becomes:
$$ \int_0^\infty V(\mathbf{x}(t), \mathbf{c}) \sigma(\mathbf{x}(t)) \int_S \tilde{V}_\phi(\mathbf{x}(t), \boldsymbol{\omega}_i) E(\mathbf{x}(t), -\boldsymbol{\omega}_i) R(\mathbf{x}(t), \boldsymbol{\omega}_i, \boldsymbol{\omega}_o) d\boldsymbol{\omega}_i dt $$
where $E$ is the environment map [S2]. This reduces complexity from quadratic to linear in samples per ray [S2].

**Indirect Lighting Approximation:**
1. The outermost integral for indirect lighting is approximated by a single point evaluation at the expected termination depth $t_0 = D(\mathbf{c}, -\boldsymbol{\omega}_o)$, treating the volume as a hard surface [S2]. Note that $t_0$ here refers to the depth along the camera ray, not the visibility MLP's output [S2].
2. The indirect contribution is computed as a spherical integral at this single point $\mathbf{x}(t_0)$:
   $$ \int_S L(\mathbf{x}(t_0), -\boldsymbol{\omega}_i) R(\mathbf{x}(t_0), \boldsymbol{\omega}_i, \boldsymbol{\omega}_o) d\boldsymbol{\omega}_i $$
   This reduces indirect lighting complexity from cubic to a double spherical integral [S2].

**Optimization Steps:**
1. Initialize the MLPs [G].
2. For each training iteration:
   a. Sample camera rays and stratified points along them [S2].
   b. Evaluate $\text{MLP}_\theta$ for $\sigma$ and $\text{MLP}_\psi$ for $\mathbf{a}, \gamma$ at sampled points [S2].
   c. Compute $\mathbf{n}$ via automatic differentiation of $\text{MLP}_\theta$ [S2].
   d. Evaluate $\text{MLP}_\phi$ for $\tilde{V}_\phi$ and $t_0$ for visibility queries [S2].
   e. Render the image using the approximated direct and indirect lighting integrals [S2].
   f. Compute the loss $\mathcal{L} = \| I_{\text{render}} - I_{\text{target}} \|^2$ [S1, unofficial][S2].
   g. Backpropagate to update all MLP weights [S2].
3. Supervise $\text{MLP}_\phi$ to be consistent with volume density samples observed during optimization [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sample_stratified_points(num_samples):
    # Returns uniformly spaced t values along the ray [G]
    return np.linspace(0.0, 10.0, num_samples)

def sample_spherical_directions(num_dirs):
    # Returns num_dirs unit vectors uniformly distributed on a sphere [G]
    phi = np.linspace(0, 2 * np.pi, num_dirs, endpoint=False)
    cos_theta = np.linspace(-1, 1, num_dirs)
    sin_theta = np.sqrt(1 - cos_theta**2)
    return np.column_stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta])

def find_expected_termination_depth(sigmas, t_values):
    # Finds the first t where cumulative opacity reaches ~1 [G]
    dt = t_values[1] - t_values[0]
    cum_opacity = np.cumsum(sigmas) * dt
    idx = np.argmax(cum_opacity >= 1.0)
    return t_values[idx] if idx < len(t_values) else t_values[-1]

def microfacet_brdf(albedo, roughness, normal, light_dir, view_dir):
    # Simplified microfacet BRDF approximation [G]
    return albedo / np.pi

def compute_transmittance(sigmas, t_values):
    # Computes T(t) = exp(-integral_0^t sigma ds) [G]
    dt = t_values[1] - t_values[0]
    cum_sigma = np.cumsum(sigmas) * dt
    return np.exp(-cum_sigma)

def render_neRV(camera_ray_origin, camera_ray_direction, env_map, 
                shape_mlp, reflectance_mlp, visibility_mlp, num_samples, num_dirs):
    # 1. Sample points along camera ray
    t_values = sample_stratified_points(num_samples)
    x_points = camera_ray_origin + t_values[:, None] * camera_ray_direction
    
    # 2. Evaluate Shape and Reflectance MLPs
    sigmas = shape_mlp(x_points)
    albedos, roughnesses = reflectance_mlp(x_points)
    
    # 3. Compute Surface Normals via Autodiff
    normals = -np.linalg.norm(shape_mlp.gradient(x_points), axis=1, keepdims=True)
    normals = shape_mlp.gradient(x_points) / normals
    
    # 4. Compute Direct Lighting
    direct_radiance = 0.0
    light_dirs = sample_spherical_directions(num_dirs)
    solid_angle = 4 * np.pi / num_dirs
    transmittance = compute_transmittance(sigmas, t_values)
    
    for light_dir in light_dirs:
        # Query Neural Visibility Field for direct light
        vis_direct = visibility_mlp(x_points, light_dir)
        
        # Get environment radiance
        env_radiance = env_map(-light_dir)
        
        # Compute BRDF
        brdf = microfacet_brdf(albedos, roughnesses, normals, light_dir, camera_ray_direction)
        
        # Accumulate direct lighting per Eq. 9
        direct_radiance += transmittance * sigmas * vis_direct * env_radiance * brdf * solid_angle
        
    # 5. Compute Indirect Lighting (One-bounce approximation)
    # Find expected termination depth along camera ray
    t_termination = find_expected_termination_depth(sigmas, t_values)
    x_termination = camera_ray_origin + t_termination * camera_ray_direction
    
    sigma_term = shape_mlp(x_termination)
    albedo_term, roughness_term = reflectance_mlp(x_termination)
    normal_term = -np.linalg.norm(shape_mlp.gradient(x_termination), axis=1, keepdims=True)
    normal_term = shape_mlp.gradient(x_termination) / normal_term
    
    indirect_radiance = 0.0
    for light_dir in light_dirs:
        # Query Neural Visibility Field for indirect light
        vis_indirect = visibility_mlp(x_termination, light_dir)
        
        # Approximate accumulated radiance L as one-bounce from environment [S2]
        env_radiance = env_map(-light_dir)
        
        brdf_term = microfacet_brdf(albedo_term, roughness_term, normal_term, light_dir, camera_ray_direction)
        
        # Accumulate indirect lighting per Eq. 10
        indirect_radiance += vis_indirect * env_radiance * brdf_term * solid_angle
        
    # 6. Combine
    final_color = direct_radiance + indirect_radiance
    return final_color
```

## Subtopics

### [NeRV Evaluation Variants](10273-nerv-evaluation-variants.md)
Inference-time strategies for NeRV, including using the learned visibility field (NVF), replacing it with brute-force ray tracing for sharper shadows (Trace), or deferring ray queries to diffuse intersections for non-diffuse materials.

## Operating characteristics
**Time Complexity:**
- Direct lighting: Reduced from quadratic to linear in samples per ray by using the neural visibility field instead of line integrals [S2].
- Indirect lighting: Reduced from cubic to a double spherical integral by approximating the volume as a hard surface at the expected termination depth [S2].
- Overall: Significantly faster than brute-force volumetric raymarching for environment lighting and global illumination [S2].

**Memory Complexity:**
- Requires storing three MLPs: shape, reflectance, and visibility [S2].
- No discrete data structures (octrees, BVHs) are rebuilt during optimization, avoiding the prohibitive cost of rebuilding such structures for every training iteration [S2].

**Strengths:**
- Supports arbitrary environment lighting and one-bounce indirect illumination [S2].
- Enables recovery of relightable models from images with significant shadows and self-occlusion [S1, unofficial].
- Efficient visibility approximation allows for optimization with complex lighting [S2].

**Limitations:**
- Indirect lighting is approximated as one-bounce, limiting accuracy for scenes with multiple bounces [S2].
- Brute-force light transport simulation through NeRF's volumetric representation is intractable for environment lights or global illumination without this approximation [S2].

**When to use:**
- When relighting and view synthesis are required under arbitrary lighting conditions [S2].
- When scenes have complex shadows and self-occlusion [S1, unofficial].
- When computational efficiency is critical for optimization with environment lighting [S2].

**When not to use:**
- When high-fidelity multi-bounce global illumination is required [S2].
- When the scene geometry is static and can be represented by traditional mesh-based methods with precomputed visibility [G].

## Background
NeRV was introduced by Pratul P. Srinivasan, Boyang Deng, Xiuming Zhang, Matthew Tancik, Ben Mildenhall, and Jonathan T. Barron in 2021 [S2]. It extends Neural Reflectance Fields, which were limited to single point lights and direct illumination, by introducing a neural visibility field to handle arbitrary lighting and global illumination [S2]. The method addresses the intractability of brute-force light transport simulation in NeRF's volumetric representation by learning visibility approximations that are consistent with the volume density during optimization [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] NeRV: Neural Reflectance and Visibility Fields for Relighting and View Synthesis, https://doi.org/10.1109/cvpr46437.2021.00741, fetched 2026-10-26
