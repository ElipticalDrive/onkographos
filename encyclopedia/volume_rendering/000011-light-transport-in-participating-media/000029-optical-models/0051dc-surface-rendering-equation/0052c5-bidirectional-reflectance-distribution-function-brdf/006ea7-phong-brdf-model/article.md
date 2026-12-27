# Phong BRDF Model
Also called: Phong shading model, Phong BRDF reflectometry reconstruction
## Overview
The Phong BRDF Model is a parametric surface reflectance model used in differentiable rendering to optimize material properties by computing gradients of a loss function with respect to diffuse albedo, specular intensity, and shininess [S1]. It is distinguished from other BRDFs by its explicit parameterization designed for gradient-based inverse rendering optimization rather than physical microfacet theory [S1].
## How it works
**Inputs and Outputs**
*   **Inputs**: Incident direction $\vec{\omega}_i$, outgoing direction $\vec{\omega}_o$, specular direction $\vec{\omega}_s$, diffuse albedo $k_d$, specular intensity $k_s$, shininess exponent $\alpha$ [S1].
*   **Output**: Bidirectional Reflectance Distribution Function value $f_r(\vec{\omega}_i, \vec{\omega}_o, \vec{\omega}_s)$ [S1].

**Data Structures**
The model operates on scalar parameters and normalized direction vectors [G].

**Numbered Steps**
1. Normalize input direction vectors $\vec{\omega}_i$, $\vec{\omega}_o$, and $\vec{\omega}_s$ [G].
2. Compute the dot product between the incident direction and the specular direction: $c = \vec{\omega}_i \cdot \vec{\omega}_s$ [S1].
3. Clamp $c$ to $[0, 1]$ to handle back-face lighting and numerical precision [G].
4. Evaluate the diffuse term: $k_d / \pi$ [S1].
5. Evaluate the specular term: $k_s \frac{\alpha+2}{2\pi} c^\alpha$ [S1].
6. Return the sum of the diffuse and specular terms [S1].

**Formulas**
The primary formulation defines the BRDF as the sum of a diffuse term and a specular term [S1]:
$$f_r(\vec{\omega}_i, \vec{\omega}_o, \vec{\omega}_s) = k_d \frac{1}{\pi} + k_s \frac{\alpha+2}{2\pi} (\vec{\omega}_i \cdot \vec{\omega}_s)^\alpha$$
Where:
*   $k_d$: Diffuse albedo, controlling the base color and diffuse reflection intensity [S1].
*   $k_s$: Specular intensity, controlling the intensity of the specular highlight [S1].
*   $\alpha$: Shininess exponent, controlling the bright appearance and sharpness of the specular highlight [S1].
*   $\vec{\omega}_i$: Incident light direction vector.
*   $\vec{\omega}_o$: Outgoing view direction vector.
*   $\vec{\omega}_s$: Specular direction vector.
*   $\pi$: Mathematical constant pi.

A variant used for reflectometry reconstruction defines the BRDF as $f_r = 1 - \kappa_s + \kappa_s (\vec{\omega} \cdot \vec{\omega}')^\gamma$, where $0 \le \kappa_s \le 1$ and $\gamma \ge 0$ [S2, unofficial].

**Parameters**
*   $k_d \in [0, 1]$ [S1].
*   $k_s \in [0, 1]$ [S1].
*   $\alpha > 0$ [S1].
*   In reflectometry tests, $\kappa_s$ and $\gamma$ are reconstructed, with typical true values set to $\kappa_s = 0.7$ and $\gamma = 50$ [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def phong_brdf(omega_i, omega_o, omega_s, k_d, k_s, alpha):
    """
    Computes the Phong BRDF value based on the definition in [S1].
    
    Args:
        omega_i: Incident light direction vector (normalized).
        omega_o: Outgoing view direction vector (normalized).
        omega_s: Specular direction vector (normalized).
        k_d: Diffuse albedo scalar.
        k_s: Specular intensity scalar.
        alpha: Shininess exponent scalar.
        
    Returns:
        BRDF value f_r.
    """
    # Step 2: Compute cosine of the angle between incident and specular directions
    cos_theta = dot(omega_i, omega_s)
    
    # Step 3: Clamp to [0, 1] to handle back-face lighting and precision
    cos_theta = max(0.0, min(1.0, cos_theta))
    
    # Step 4: Diffuse term: k_d / pi
    diffuse_term = k_d / math.pi
    
    # Step 5: Specular term: k_s * (alpha + 2) / (2 * pi) * (omega_i . omega_s)^alpha
    specular_term = k_s * (alpha + 2.0) / (2.0 * math.pi) * (cos_theta ** alpha)
    
    # Step 6: Return sum
    return diffuse_term + specular_term
```

**Edge Cases and Pitfalls**
*   **Back-face Lighting**: The dot product $\vec{\omega}_i \cdot \vec{\omega}_s$ must be clamped to $[0, 1]$ to prevent undefined behavior in the power operation when light originates behind the surface [G].
*   **Gradient Computation**: When used in differentiable rendering, gradients with respect to $\alpha$ require careful handling due to the exponent, and optimization typically employs adaptive methods like Adam [S1].
*   **Test Configuration**: In reflectometry validation, path sorting is excluded to isolate BRDF reconstruction performance, and convergence is measured against a target epsilon [S2, unofficial].
## Subtopics

### [Phong BRDF with Precomputed Integrals](23029-phong-brdf-with-precomputed-integrals.md)
A shading method that accelerates the Phong BRDF model by precomputing integrals of incoming radiance over the hemisphere, replacing slow per-pixel numerical integration with table lookups and interpolation. It is distinguished from standard Phong shading by its reliance on precomputed hemispherical integrals for both diffuse and specular components, and from the standard Phong BRDF Model by its focus on runtime speed via tabulation rather than differentiable optimization of material parameters. Choose this variant when runtime speed is prioritized over gradient-based material optimization.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per surface point evaluation, involving a few dot products, a power operation, and basic arithmetic [G].
*   **Memory Complexity**: $O(1)$ for parameters, as no lookup tables are required unless using the precomputed variant [G].
*   **Strengths**: Simple to implement; computationally inexpensive; enables gradient-based optimization of material parameters for inverse rendering [S1].
*   **Limitations**: Empirical formulation; does not inherently enforce energy conservation or Helmholtz reciprocity without external normalization [G].
*   **When to use**: Differentiable rendering tasks where material parameters need to be optimized from observed images [S1].
*   **When not to use**: Physically based rendering requiring strict energy conservation or accurate view-dependent specular highlights [G].
## Background
The model was developed for differentiable rendering to enable inverse rendering and automatic material tuning by treating $k_d$, $k_s$, and $\alpha$ as optimization variables [S1]. It has been applied in reflectometry tests to reconstruct BRDF parameters from multi-view captures, indicating that path recycling is potentially beneficial for surface reflectometry tasks where light path geometry remains constant across iterations [S2, unofficial]. Convergence reached in 31 seconds with $\epsilon = 1\%$ using $N = 1.8 \times 10^6$ light paths [S2, unofficial]. The optimization procedure iteratively updates parameters using gradient-based methods until the loss function approaches a minimum [S1].
## Sources
[S1] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
[S2] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
