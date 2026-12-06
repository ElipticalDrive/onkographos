# Inverse Rendering with Shadow Rays

Also called: Radiance field with explicit direct illumination

## Overview
Inverse Rendering with Shadow Rays is a rendering and optimization technique that augments a global illumination radiance field with explicit direct illumination terms from known point light sources, computed via shadow rays to improve mesh reconstruction and novel view synthesis accuracy [S1]. It sets itself apart from sibling methods like the base Radiance Field Prediction Network by decoupling direct lighting from the learned global illumination residual, allowing for physically accurate shadow casting that rasterization-based point-based methods cannot achieve [S1].

## How it works
This method extends the radiance field representation by explicitly modeling direct illumination from known light sources while retaining a neural network to predict the residual appearance [S1].

**Inputs and Outputs**
*   **Inputs:**
    *   Scene geometry initialization: Dense point cloud, surface normals, and camera poses (typically extracted via COLMAP) [S1].
    *   Light source data: Positions of point light sources, which may vary per image in the experimental setup [S1].
    *   Canonicalized 3D points $x$ and view directions $\omega$ [S1].
*   **Outputs:**
    *   Radiance $L_{\text{sh.rays}}(x, \omega)$ for a given point and view direction [S1].
    *   Albedo $\alpha(x)$ as an additional output of the MLP [S1].

**Data Structures**
The method relies on the underlying Fast Dipole Sums representation [S1]. Key data structures include:
*   **Kernel Outputs:** $\bar{\ell}_\epsilon^k(x)$, the outputs of the Poisson kernel functions for $K$ kernels [S1].
*   **MLP:** A neural network taking inputs $(x, \omega, n_{\text{imp}}(x), \bar{\ell}_\epsilon^1(x), \dots, \bar{\ell}_\epsilon^K(x))$ [S1].
*   **Normals:** $n_{\text{imp}}(x)$, the normal at point $x$ [S1].

**Numbered Steps**
1.  **Initialization:** Initialize the scene with a dense point cloud, normals, and camera poses using COLMAP [S1]. Use ground truth point light positions for each view [S1].
2.  **Optimization Setup:** Prepare two optimization runs: one using the standard radiance field representation (global illumination only) and one augmented with shadow rays [S1].
3.  **Global Illumination Baseline:** For the baseline, use the radiance field representation defined in Equation 21 of the source, which models global (direct and indirect) illumination implicitly through the MLP and kernel outputs [S1].
4.  **Direct Illumination Augmentation:** For the shadow ray method, augment the radiance field equation to include explicit direct illumination terms for each point light source [S1].
5.  **Radiance Computation:** For each ray passing through point $x$ with direction $\omega$, compute the total radiance by summing the direct illumination from all light sources and the residual predicted by the MLP [S1].
6.  **Albedo and Transmittance:** Compute albedo $\alpha(x)$ as an additional output of the MLP [S1]. Compute transmittance $T(x, l_i)$ using quadrature and fast queries [S1].
7.  **Regularization Guard:** To prevent numerical errors and undefined values during training, apply a small cutoff (desingularization) in the denominator of the Poisson kernel [S1]. Do not set the kernel width parameter $\epsilon$ to 0 [S1].

**Formulas**
The total radiance with shadow rays is defined as [S1]:

$$
L_{\text{sh.rays}}(x, \omega) \equiv \sum_{i=1,2} L_d^i(x, \omega) + \text{MLP}(x, \omega, n_{\text{imp}}(x), \bar{\ell}_\epsilon^1(x), \dots, \bar{\ell}_\epsilon^K(x))
$$

Where $L_d^i(x, \omega)$ is the direct illumination from the $i$-th light source [S1]:

$$
L_d^i(x, \omega) \equiv \alpha(x) T(x, l_i) \frac{n_{\text{imp}}(x) \cdot (l_i - x)}{\|l_i - x\|^3}
$$

**Symbol Definitions:**
*   $L_{\text{sh.rays}}(x, \omega)$: Total radiance at point $x$ in direction $\omega$ with shadow rays [S1].
*   $L_d^i(x, \omega)$: Direct illumination contribution from light source $i$ [S1].
*   $\alpha(x)$: Albedo at point $x$, predicted by the MLP [S1].
*   $T(x, l_i)$: Exponential transmittance between point $x$ and light source $l_i$, computed via quadrature [S1].
*   $n_{\text{imp}}(x)$: Normal vector at point $x$ [S1].
*   $l_i$: Position of the $i$-th light source [S1].
*   $x$: 3D position of the point on the surface [S1].
*   $\text{MLP}(\dots)$: Neural network predicting the residual appearance based on position, view direction, normal, and kernel outputs [S1].
*   $\bar{\ell}_\epsilon^k(x)$: Kernel outputs for $k=1 \dots K$ [S1].

**Parameters**
*   **Light Sources:** Two point light sources are used in the primary experiment [S1].
*   **Kernel Regularization:** A small cutoff is applied to the Poisson kernel denominator to avoid numerical instability; $\epsilon \neq 0$ [S1].
*   **Quadrature:** Used for computing transmittance $T(x, l_i)$ [S1].

**Edge Cases and Pitfalls**
*   **Numerical Instability:** Setting the kernel width parameter $\epsilon$ to 0 (removing regularization) causes training failures due to numerical errors and undefined values [S1].
*   **Mesh Artifacts:** Using desingularization (a small cutoff in the denominator) without proper optimization can result in extracted meshes with strong artifacts [S1].
*   **Boundary Conditions:** The method assumes known light positions [S1]. If light positions are unknown or dynamic, the explicit shadow ray formulation requires adaptation [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def lerp(a, b, t):
    return [ai + t * (bi - ai) for ai, bi in zip(a, b)]

def distance(a, b):
    diff = [ai - bi for ai, bi in zip(a, b)]
    return math.sqrt(dot(diff, diff))

def compute_radiance_with_shadow_rays(x, omega, normals, light_positions, mlp, kernel_outputs, query_density):
    """
    Computes radiance at point x for view direction omega using shadow rays.
    
    Args:
        x: 3D point position (list of floats)
        omega: View direction (list of floats)
        normals: Surface normal at x (list of floats)
        light_positions: List of light source positions (list of lists)
        mlp: Function returning (albedo, residual_radiance)
        kernel_outputs: List of kernel outputs [l_1, ..., l_K]
        query_density: Function returning density sigma at a point
        
    Returns:
        radiance: Scalar radiance value
        albedo: Scalar albedo value
    """
    # 1. Compute albedo and residual appearance from MLP [S1]
    albedo, residual = mlp(x, omega, normals, kernel_outputs)
    
    # 2. Compute direct illumination from each light source
    direct_illumination = 0.0
    
    for light_pos in light_positions:
        light_vec = [li - xi for li, xi in zip(light_pos, x)]
        dist = distance(light_pos, x)
        dist_cubed = dist * dist * dist
        
        # Compute transmittance T(x, l_i) using quadrature [S1]
        # Note: Exact quadrature scheme not specified in sources; using standard trapezoidal rule [G]
        transmittance = compute_transmittance_quadrature(x, light_pos, query_density)
        
        # Lambertian shading term: alpha * T * (n . (l - x)) / ||l - x||^3
        dot_product = dot(normals, light_vec)
        direct_term = albedo * transmittance * dot_product / dist_cubed
        direct_illumination += direct_term
        
    # 3. Sum direct illumination and residual appearance
    total_radiance = direct_illumination + residual
    return total_radiance, albedo

def compute_transmittance_quadrature(start_point, light_point, query_density):
    """
    Computes exponential transmittance between start_point and light_point using quadrature.
    """
    # Number of quadrature samples not given in sources [G]
    num_samples = 10
    transmittance_integral = 0.0
    dist = distance(start_point, light_point)
    step_size = dist / num_samples
    
    for i in range(num_samples):
        t = (i + 0.5) / num_samples  # Midpoint rule for better accuracy [G]
        sample_point = lerp(start_point, light_point, t)
        # query_density is not defined in sources; assumes access to underlying radiance field density [G]
        density = query_density(sample_point)
        transmittance_integral += density * step_size
        
    return math.exp(-transmittance_integral)
```

## Subtopics

### Global Illumination Radiance Field (Base Method)
The underlying representation that models indirect and direct illumination implicitly through the MLP and kernel outputs [S1]. Choose this when light sources are unknown or when computational simplicity is prioritized over explicit shadow accuracy [S1]. See [Radiance Field Prediction Network](19916-radiance-field-prediction-network.md).

### Rasterization-Based Point Rendering
Methods like Gaussian surfels that use rasterization instead of ray tracing [S1]. Choose these for real-time performance where explicit shadow casting is not required [S1]. See [Gaussian Surfels](https://doi.org/10.1145/3687914).

## Operating characteristics
*   **Time Complexity:** Depends on the number of light sources and the cost of transmittance quadrature [S1]. Each ray requires querying the MLP and computing transmittance for each light source [S1].
*   **Memory Complexity:** Similar to the base radiance field, plus storage for light source positions [S1]. The MLP and kernel outputs dominate memory usage [S1].
*   **Measured Performance:** In the Lego scene experiment, rendering 200 images from random viewpoints with two point lights showed that optimizing with shadow rays resulted in extracted meshes with fewer artifacts and finer details, and images with more accurate shadows compared to the method without shadow rays [S1].
*   **Strengths:** Enables rendering of direct illumination from known light sources, which rasterization methods cannot do [S1]. Leads to fewer mesh artifacts and more accurate shadows in novel views [S1].
*   **Limitations:** Requires known light source positions [S1]. Numerical instability can occur if regularization is removed [S1]. Desingularization can introduce mesh artifacts if not handled carefully [S1].
*   **When to Use:** When reconstructing scenes with known illumination and high-fidelity shadow casting is required [S1].
*   **When Not to Use:** When light sources are unknown, or when real-time performance is critical and rasterization is sufficient [S1].

## Background
The method originates from the paper "3D Reconstruction with Fast Dipole Sums" [S1]. It builds upon the Fast Dipole Sums radiance field representation, which uses dipole sums to model global illumination [S1]. The specific augmentation with shadow rays was introduced to address the limitations of rasterization-based point-based methods in rendering explicit direct illumination and shadows [S1]. The technique was demonstrated on the NeRF Realistic Synthetic Lego scene, highlighting its ability to improve mesh reconstruction quality and novel view synthesis accuracy under varying lighting conditions [S1].

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
