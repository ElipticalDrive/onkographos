# Differentiable Surface Point Reparameterization


## Overview
Differentiable Surface Point Reparameterization reparameterizes the surface intersection equation to make the intersection point differentiable with respect to the SDF MLP parameters [S1]. It solves the problem that standard root-finding for ray-surface intersection is non-differentiable, which blocks gradient backpropagation during training [S3]. It sets itself apart from standard ray marching by explicitly reparameterizing the intersection via the surface normal or by using linear interpolation between sampled points to create a smooth, differentiable path for gradients [S1, S3].

## How it works
### Inputs and Outputs
*   **Inputs**: Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G]. SDF function $S_{\Theta_g}(\mathbf{x})$ parameterized by $\Theta_g$, or a manifold predictor $M$ [S1, S3]. Scalar level $l_i$ (typically $0$ for SDFs) [S3]. Near and far plane distances $t_{\text{near}}$ and $t_{\text{far}}$ for ray bounding [S3].
*   **Outputs**: Intersection point $\mathbf{x}_i$ [S3]. Gradient $\frac{\partial \mathbf{x}_i}{\partial \Theta}$ with respect to network parameters [S1, S3].

### Data Structures
*   **SDF/Manifold Predictor**: A Multi-Layer Perceptron (MLP) [S3]. For GRAM, the manifold predictor $M$ is a lightweight MLP with 3 hidden layers [S3].
*   **Sampling Buffer**: An array of points sampled along the ray [S3]. For GRAM, 64 dense points are sampled between near and far planes [S3].

### Steps and Formulas
1.  **Normal-Based Reparameterization (Smooth Surfaces)** [S1].
    *   **Forward Pass**: Evaluate the SDF at an approximate intersection point $\mathbf{x}$ and compute the normal vector $\mathbf{n} = \nabla S_{\Theta_g}(\mathbf{x})$ [S1]. Compute the differentiable surface point $\mathbf{x}_{\Theta_g}$ using the reparameterization formula: $\mathbf{x}_{\Theta_g} = \mathbf{x} - \frac{S_{\Theta_g}(\mathbf{x})}{\|\mathbf{n}\|^2} \mathbf{n}$ [S1]. (Note: The source notation divides by $\mathbf{n}$, which is a typesetting artifact for the squared norm $\|\mathbf{n}\|^2$ [G]).
    *   **Backward Pass**: Compute gradients $\frac{\partial \mathbf{x}_{\Theta_g}}{\partial \Theta_g}$ using the chain rule through $\mathbf{n}$ and $S_{\Theta_g}(\mathbf{x})$ [S1].
2.  **Linear Intersection via Dense Sampling** [S3].
    *   **Sampling**: Evenly sample $N$ points along the ray between $t_{\text{near}}$ and $t_{\text{far}}$ [S3]. Let the points be $\mathbf{x}_1, \dots, \mathbf{x}_N$ [S3].
    *   **Evaluation**: Feed sampled points to the manifold predictor $M$ to obtain scalar values $s_i = M(\mathbf{x}_i)$ [S3].
    *   **Interval Search**: Search for the first interval $[\mathbf{x}_a, \mathbf{x}_b]$ (indices $a, b$) such that the scalar level $l_i$ falls between $s_a$ and $s_b$ [S3].
    *   **Interpolation**: Calculate the intersection $\mathbf{x}_i$ using linear interpolation: $\mathbf{x}_i = \mathbf{x}_a + \frac{l_i - s_a}{s_b - s_a} (\mathbf{x}_b - \mathbf{x}_a)$ [S3].
3.  **Handling Discontinuities (Implicit Function Theorem)** [S2].
    *   **Forward Pass**: The user specifies the SDF using a `RaymarchingLoop` primitive; the compiler automatically expands the loop to approach the zero set of the SDF [S2]. The discontinuity location $\mathbf{x}_d$ is never explicitly computed [S2].
    *   **Backward Pass**: The discontinuity is sampled by evaluating Boolean conditions, and backpropagation computes $\frac{\partial \mathbf{x}_d}{\partial \Theta_i}$ [S2]. The compiler classifies the cause of the discontinuity: if the ray intersects locally $C^1$ smooth geometry, it applies the implicit function theorem rule from Appendix D.1 of [S2]; if the discontinuity is caused by interior edges, it applies the rule from Appendix D.2 of [S2] [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def differentiable_ray_isosurface_intersection(ray_origin, ray_dir, t_near, t_far, manifold_predictor, num_samples=64, scalar_level=0.0):
    # 1. Sample points evenly along the ray between near and far planes
    t_values = [t_near + i * (t_far - t_near) / (num_samples - 1) for i in range(num_samples)]
    points = [ray_origin + t * ray_dir for t in t_values]

    # 2. Evaluate manifold predictor M at sampled points
    s_values = [manifold_predictor(p) for p in points]

    # 3. Search for the first interval where scalar_level falls between s_a and s_b
    for i in range(num_samples - 1):
        if (s_values[i] - scalar_level) * (s_values[i+1] - scalar_level) <= 0:
            x_a = points[i]
            x_b = points[i+1]
            s_a = s_values[i]
            s_b = s_values[i+1]
            break
    else:
        return None  # No crossing found within bounds

    # 4. Linear interpolation to find intersection
    denom = s_b - s_a
    if abs(denom) < 1e-8:
        x_i = x_a
    else:
        t_interp = (scalar_level - s_a) / denom
        x_i = x_a + t_interp * (x_b - x_a)

    return x_i
```

### Parameters and Edge Cases
*   **Number of Samples**: 64 points are used in GRAM [S3].
*   **MLP Architecture**: 3 hidden layers for the manifold predictor in GRAM [S3].
*   **Initialization**: Geometric initialization (spheres) is recommended to avoid irregular isosurfaces during training [S3].
*   **Edge Cases**: Zero denominator in interpolation is handled by falling back to the nearest sampled point [G]. Normal-based reparameterization fails at singularities where $\|\mathbf{n}\| \approx 0$ [G]. Discontinuities at silhouettes or interior edges require compiler classification and specific gradient rules rather than standard root finding [S2].

## Subtopics

### Implicit Function Theorem for Discontinuities
A method to differentiate discontinuities caused by object silhouettes or interior edges in implicitly defined geometry, extending the implicit function theorem from points on the zero set to discontinuities [S2]. It is chosen when the geometry contains non-smooth features where standard gradient-based root finding fails [S2]. It relies on compiler expansion of a `RaymarchingLoop` primitive and classification of the discontinuity type to apply the correct gradient rules [S2].

### Differentiable Ray-Isosurface Intersection
A differentiable method to compute ray-surface intersections for backpropagation in GAN training, using linear interpolation between two endpoints of an interval where the scalar field crosses a specific level [S3]. It is chosen for generative models like GRAM where a lightweight MLP predicts the manifold and dense sampling is feasible [S3].

## Operating characteristics
*   **Time Complexity**: Linear in the number of samples $N$ for the interpolation method [S3]. The normal-based method requires gradient computation, which is $O(N)$ for the forward pass and $O(N)$ for the backward pass via autograd [G].
*   **Memory Complexity**: $O(N)$ to store sampled points and SDF values [S3].
*   **Performance**: GRAM uses 64 samples per ray, which is dense but manageable for lightweight MLPs [S3].
*   **Strengths**: Enables end-to-end training of implicit surfaces in inverse rendering and GANs [S1, S3]. Handles discontinuities via compiler extensions [S2].
*   **Limitations**: Normal-based reparameterization requires stable normal estimation [S1]. Discontinuity handling depends on compiler capabilities [S2].
*   **When to Use**: Use when gradients through the intersection point are needed for optimization [S1, S3]. Use the discontinuity variant when silhouettes or interior edges are present [S2].

## Background
The concept of differentiable surface point reparameterization originated from the need to backpropagate through ray-surface intersections in inverse rendering and generative models [S1, S3]. PIR [S1] introduced the normal-based reparameterization formula to make the surface point differentiable with respect to SDF parameters. GRAM [S3] adopted a linear interpolation approach for differentiable ray-isosurface intersection in the context of Generative Adversarial Networks. The handling of discontinuities via the Implicit Function Theorem was developed to address limitations in previous methods that only applied to $C^1$ continuous geometry [S2].

## Sources
[S1] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S2] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
[S3] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27
