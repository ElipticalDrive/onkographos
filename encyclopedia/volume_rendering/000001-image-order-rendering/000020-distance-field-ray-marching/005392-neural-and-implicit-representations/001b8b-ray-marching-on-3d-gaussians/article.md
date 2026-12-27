# Ray-marching on 3D Gaussians

Also called: Gaussian Ray Marching, 3DGS Ray Marcher, OTS Marcher

## Overview
Ray-marching on 3D Gaussians is a volume rendering method that evaluates the full Gaussian mixture along camera rays to accurately handle primitive overlap and compute the volumetric integral using an extinction-based model [S1]. It distinguishes itself from standard 3D Gaussian Splatting (3DGS) by performing adaptive sampling along rays, ensuring overlapping Gaussians are resolved with precision governed by sample count rather than relying on rasterization approximations [S1]. Unlike raytracing solutions for Gaussians, this method explicitly accounts for primitive overlap in the integration process [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians defined by mean position $\boldsymbol{\mu}_i$, covariance matrix $\boldsymbol{\Sigma}_i$ (or scale $\mathbf{s}_i$ and rotation $\mathbf{q}_i$), opacity $\alpha_i$, and spherical harmonic coefficients for color $\mathbf{c}_i(\mathbf{v})$ [G]. Camera parameters: origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
*   **Outputs:** Pixel color $C$ and optionally depth or normal [G].

**Data Structures:**
The method reuses the data structures of 3DGS: tensors storing weights, positions, scales, and rotations for each Gaussian primitive [S1].

**Algorithm Steps:**
1.  **Ray Initialization:** For each pixel, define ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
2.  **Adaptive Sampling:** Perform incremental steps along the ray to evaluate the Gaussian mixture [S1].
3.  **Overlap Resolution:** Evaluate the 3D density/opacity contribution of each Gaussian at the sampled points along the ray, rather than projecting to 2D [S1].
4.  **Volumetric Integration:** Compute accumulated color and transmittance using the extinction-based model, with precision governed by the sample count [S1].
5.  **Rendering Pipeline:** Execute a per-primitive pass, identical tiling and sorting kernels, and a per-pixel rendering kernel, sharing the structure of 3DGS but with distinct traversal and integration logic [S1].

**Formulas:**
The volumetric integral is computed along the ray. While the exact extinction formula is not detailed in the provided text, it is distinguished from the opacity model used in standard 3DGS [S1]. The standard volume rendering equation for color $C$ is:
$$ C = \sum_{k} T_k \cdot (1 - e^{-\sigma(t_k) \Delta t_k}) \cdot c(t_k) $$
$$ T_{k+1} = T_k \cdot e^{-\sigma(t_k) \Delta t_k} $$
where $\sigma$ is the density/extinction coefficient derived from the Gaussian parameters, $\Delta t_k$ is the step size, and $T_0 = 1$ [G].

**Parameters:**
*   **Sample Count:** Governs the precision of the overlap resolution [S1].
*   **Step Size:** Determined by adaptive sampling [S1].

**Edge Cases and Pitfalls:**
*   **Approximations:** The method serves as a baseline to study standard 3DGS approximations (spatial overlap, sorting, self-attenuation, projected shape approximation), which the authors found have negligible impact on still images with a large number of Gaussians [S1].
*   **Performance:** Ray marching is computationally more expensive than splatting due to the need for adaptive sampling and per-ray evaluation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march_gaussians(ray_origin, ray_direction, gaussians, num_samples):
    """
    Ray march through a scene of 3D Gaussians.
    
    Args:
        ray_origin: (3,) list, camera origin.
        ray_direction: (3,) list, normalized ray direction.
        gaussians: List of Gaussian objects with attributes:
                   - mean: (3,) position
                   - cov_inv: (3,3) list of lists, precomputed inverse covariance
                   - opacity: scalar
                   - get_color: function returning (3,) color for viewing direction
        num_samples: int, number of samples along the ray.
        
    Returns:
        color: (3,) list, final pixel color.
        transmittance: float, final transmittance.
    """
    accumulated_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    min_dist = 0.1
    max_dist = 100.0
    step_size = (max_dist - min_dist) / num_samples
    current_t = min_dist

    # Adaptive sampling logic not detailed in sources; fixed step used for implementation [G].
    for _ in range(num_samples):
        sample_point = [ray_origin[i] + current_t * ray_direction[i] for i in range(3)]
        density_contribution = 0.0
        weighted_color = [0.0, 0.0, 0.0]

        for g in gaussians:
            diff = [sample_point[i] - g.mean[i] for i in range(3)]
            # Mahalanobis distance squared: diff^T * cov_inv * diff
            dist_sq = sum(diff[i] * sum(g.cov_inv[i][j] * diff[j] for j in range(3)) for i in range(3))
            kernel_value = math.exp(-0.5 * dist_sq)
            density_contribution += g.opacity * kernel_value
            color = g.get_color(ray_direction)
            for c in range(3):
                weighted_color[c] += g.opacity * kernel_value * color[c]

        if density_contribution > 1e-6:
            point_color = [weighted_color[c] / density_contribution for c in range(3)]
        else:
            point_color = [0.0, 0.0, 0.0]

        sigma_delta_t = density_contribution * step_size
        alpha = 1.0 - math.exp(-sigma_delta_t)
        for c in range(3):
            accumulated_color[c] += transmittance * alpha * point_color[c]
        transmittance *= (1.0 - alpha)
        current_t += step_size

    return accumulated_color, transmittance
```

## Subtopics

### [OTS Marching Ray Marching Algorithm](1073-ots-marching-ray-marching-algorithm.md)
The OTS Marching Ray Marching Algorithm is a volumetric rendering method for 3D Gaussians that evaluates the full Gaussian mixture to accurately handle primitive overlap and compute the volumetric integral using an extinction-based model. It distinguishes itself from splatting-based approaches by performing adaptive binning and analytical integration along rays, ensuring that overlapping Gaussians are resolved with precision governed by sample count rather than relying on rasterization approximations. Unlike raytracing solutions for Gaussians, this method explicitly accounts for primitive overlap in the integration process. Choose it when accurate volumetric integration is required for analysis rather than real-time rendering.

### [View-dependent color with Spherical Harmonics](1369-view-dependent-color-with-spherical-harmonics.md)
This method represents the view-dependent color (radiance) of a 3D Gaussian primitive as a function of the viewing direction using spherical harmonics (SH) coefficients, allowing the primitive to exhibit specular highlights and reflections rather than a single static color. It sets itself apart from directionally invariant point representations by capturing high-frequency directional variations compactly, solving the problem of storing directional color variation without per-ray neural network queries. Choose it when directional lighting effects are critical to the scene's appearance.

### [Physics-based Gaussian Simulation](1457-physics-based-gaussian-simulation.md)
Physics-based Gaussian Simulation integrates continuum mechanics or particle dynamics directly into 3D Gaussian Splatting (3DGS), treating each Gaussian kernel as a discrete physical particle with volume. Unlike standard 3DGS which optimizes static appearance, this approach couples physical state (position, velocity, deformation) with radiometric properties to enable physically accurate dynamics, real-time interaction, and editing of high-fidelity virtual content. Choose it when simulating deformable or dynamic scenes is required.

### [Weighted Blending (Fuzzy Metaballs)](3691-weighted-blending-fuzzy-metaballs.md)
Weighted Blending is a sort-free rendering technique for 3D Gaussians that resolves the hidden-surface problem by computing a weighted average of intersection depths, avoiding the computational cost of sorting Gaussians by depth. Unlike NeRF-style methods that sort intersections and use closer Gaussians to attenuate further ones, this method blends all intersections simultaneously, extending Order Independent Transparency (OIT) concepts to 3D opaque surfaces. Choose it when avoiding sorting overhead is necessary while maintaining correct depth blending.

### [Two-Stage Optimization Pipeline](15284-two-stage-optimization-pipeline.md)
The Two-Stage Optimization Pipeline refers to two distinct post-processing pipelines in the literature: one for pose and geometry refinement, and another for inverse rendering and relighting. Both decouple geometric alignment from material and lighting optimization. Choose it when separating geometric alignment from material/lighting optimization improves convergence or accuracy.

### [Two-Stage Optimization Pipeline](15284-two-stage-optimization-pipeline.md)
A ray marching-based renderer that follows the 3DGS model of opacity, reusing the data structures (tensors with weights, positions, scales, and rotations), activation functions, and learning rates of 3DGS. Differs from OTS Marcher in the model of opacity/extinction used, but shares the same ray marching pipeline structure (per-primitive pass, tiling, sorting, per-pixel kernel). Choose it when compatibility with standard 3DGS training pipelines is prioritized over extinction-based accuracy.

### [Two-Stage Optimization Pipeline](15284-two-stage-optimization-pipeline.md)
A custom ray tracing solution for physically accurate volumetric integration of 3D Gaussians, potentially including scattering. Uses icosahedrons to bound Gaussians. Proposed an alternative kernel function to increase compactness. Choose it when physically accurate volumetric effects like scattering are required.

### [Two-Stage Optimization Pipeline](15284-two-stage-optimization-pipeline.md)
A proposal by Sun et al. to accelerate the ray tracing of pretrained 3D Gaussians using stochastic subsampling. Does not offer a backward pass. Reaches frame rates about 3× below 3DGS. Choose it when accelerating inference on pretrained models is necessary and training gradients are not required.

## Operating characteristics
*   **Time Complexity:** Higher than 3DGS splatting due to per-ray evaluation and adaptive sampling [S1]. Stochastic subsampling accelerates this but still results in lower frame rates (~3× below 3DGS) [S2].
*   **Memory Complexity:** Similar to 3DGS, reusing the same data structures [S1].
*   **Accuracy:** Serves as a baseline for analyzing standard 3DGS approximations, which were found to have negligible impact on still images [S1].
*   **Strengths:** Accurate handling of Gaussian overlap and volumetric properties for analysis [S1].
*   **Limitations:** Slower than splatting-based methods [S1, S2].

## Background
Ray-marching on 3D Gaussians was introduced to study the impact of approximations like spatial overlap and sorting in 3DGS [S1]. The authors found that these approximations have negligible impact on still images, especially with a large number of Gaussians [S1]. The method was developed to provide a more accurate baseline for evaluating 3DGS approximations [S1].

## Sources
[S1] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S2] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
