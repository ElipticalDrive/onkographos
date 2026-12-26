# NRFF

Also called: Neural Radiance Feature Field

## Overview
NRFF is a method for encoding view-dependent specular effects in neural radiance fields by replacing the positional encoding and explicit illumination models of Ref-NeRF with a latent-space representation based on Anisotropic Spherical Gaussians (ASG) [S1]. It differs from its siblings by predicting ASG features via a spatial MLP and compressing them into a bottleneck vector processed by a Rendering Equation Encoding (REE) function before entering the directional MLP, rather than using standard roughness or Image-Based Lighting (IBL) parameters [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, and camera pose parameters [S1].
*   **Output:** Color $\mathbf{c}$, density $\sigma$, and auxiliary features [S1].

**Data Structures:**
1.  **Spatial MLP:** Uses Multiscale Tensor Decomposition (MTD) for coarse-to-fine scene representation [S1].
2.  **ASG Features:** A vector of 128 values representing $N = 8 \times 16$ lobes of ASGs on a unit sphere [S1].
3.  **Bottleneck Vector:** An anisotropic reflections vector $\mathbf{a}$ of length 2 [S1].
4.  **Scalar Coefficients:** $\lambda$ and $\mu$, modeling ASG shape in orthogonal directions [S1].
5.  **REE Vector:** An $8 \times 16 \times 2$ vector resulting from the REE function [S1].

**Steps:**
1.  **Spatial Encoding:** The spatial MLP processes $\mathbf{x}$ using MTD instead of Positional Encoding (PE) [S1].
2.  **ASG Feature Prediction:** The spatial MLP predicts ASG features for each point, resulting in a 128-dimensional vector [S1].
3.  **Bottleneck Compression:** An auxiliary ASG MLP converts the 128 ASG features into a bottleneck vector $\mathbf{a}$ of length 2 and two scalar coefficients $\lambda$ and $\mu$ [S1].
4.  **Rendering Equation Encoding (REE):** Compute the REE vector for the reflection direction $\boldsymbol{\omega}_r$ using the formula below [S1].
5.  **Directional Processing:** The directional MLP ingests the $8 \times 16 \times 2$ REE vector (replacing the roughness and IDE inputs of Ref-NeRF) along with $\mathbf{x}$ and $\mathbf{d}$ to predict color and density [S1].
6.  **Regularization:** Apply the feature regularization loss $L_f$ to encourage sparse feature representations [S1].

**Formulas:**
The Rendering Equation Encoding (REE) is defined as [S1]:
$$
\text{REE}(\boldsymbol{\omega}_r, \mathbf{a}, \lambda, \mu) = \sum_{i=0}^{N-1} a_i S(\boldsymbol{\omega}_r; \boldsymbol{\omega}_i) \exp\left(-\lambda_i (\boldsymbol{\omega}_r \cdot \boldsymbol{\omega}_{\lambda_i})^2 - \mu_i (\boldsymbol{\omega}_r \cdot \boldsymbol{\omega}_{\mu_i})^2\right)
$$
Where:
*   $N = 8 \times 16$ is the number of ASG lobes [S1].
*   $a_i$ is the bottleneck coefficient of the $i$-th ASG [S1].
*   $S(\boldsymbol{\omega}_r; \boldsymbol{\omega}_i) = \max(\boldsymbol{\omega}_r \cdot \boldsymbol{\omega}_i, 0)$ is a smooth term [S1].
*   $\lambda_i, \mu_i > 0$ are bandwidth coefficients related to orthogonal axes $\boldsymbol{\omega}_{\lambda_i}, \boldsymbol{\omega}_{\mu_i}$ [S1].
*   $\boldsymbol{\omega}_i$ covers the unit sphere (360 degrees) [S1].

The feature regularization loss is [S1]:
$$
L_f = \frac{\beta}{M} \sum_{i=0}^{M-1} \frac{|F_\tau^i|}{\tau}
$$
Where:
*   $M$ is the number of features in the density field representation [S1].
*   $F_\tau$ is the density field feature map [S1].
*   $\beta$ is a coefficient [S1].

**Parameters:**
*   $N$: Number of ASG lobes, set to $8 \times 16$ [S1].
*   $\mathbf{a}$: Anisotropic reflections bottleneck vector, length 2 [S1].
*   $\lambda, \mu$: Scalar coefficients, must be $> 0$ [S1].

**Edge Cases and Pitfalls:**
*   $\lambda$ and $\mu$ must be constrained to be positive to ensure valid ASG bandwidths [S1].
*   The REE function integrates specular contributions in the latent space; incorrect normalization of $\boldsymbol{\omega}_r$ may affect the dot products [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def max_val(a, b):
    return a if a > b else b

def exp(x):
    return math.exp(x)

def nrff_forward(x, d, surface_normal, precomputed_omega_i, precomputed_omega_lambda_i, precomputed_omega_mu_i):
    # 1. Spatial MLP with MTD
    # The source does not specify the exact architecture of the spatial MLP beyond using MTD [S1].
    spatial_features = [0.0] * 256  # Placeholder for standard MTD-based network output

    # 2. Predict ASG features (128 values: 8x16 lobes)
    asg_features = spatial_features[:128]

    # 3. Auxiliary ASG MLP
    # The source does not specify the exact architecture of the ASG MLP [S1].
    a = [0.0, 0.0]  # Bottleneck vector of length 2
    lambda_vec = [1.0] * 128  # Bandwidth coefficients for each lobe
    mu_vec = [1.0] * 128      # Bandwidth coefficients for each lobe

    # 4. Compute reflection direction
    # Standard reflection formula: r = 2(n·d)n - d
    nd = dot(surface_normal, d)
    omega_r = [2 * nd * surface_normal[k] - d[k] for k in range(3)]

    # 5. Compute REE vector (8x16x2)
    N = 128
    ree_flat = []
    for i in range(N):
        omega_i = precomputed_omega_i[i]
        omega_lambda_i = precomputed_omega_lambda_i[i]
        omega_mu_i = precomputed_omega_mu_i[i]

        s_term = max_val(dot(omega_r, omega_i), 0.0)
        exp_term = exp(
            -lambda_vec[i] * dot(omega_r, omega_lambda_i)**2 -
            mu_vec[i] * dot(omega_r, omega_mu_i)**2
        )
        # Source specifies a as length 2 but indexes up to N-1 in the formula [S1].
        a_i = a[i % 2]

        ree_flat.append(a_i * s_term * exp_term)

    # Reshape flat list to 8x16x2 tensor as specified by the source [S1].
    # The source does not detail how the second channel is derived, so both channels are populated identically.
    ree_vector = [[[0.0, 0.0] for _ in range(16)] for _ in range(8)]
    for idx, val in enumerate(ree_flat):
        row, col = divmod(idx, 16)
        ree_vector[row][col][0] = val
        ree_vector[row][col][1] = val

    # 6. Directional MLP
    # The source does not specify the exact architecture of the directional MLP [S1].
    color = [0.0, 0.0, 0.0]
    density = 0.0
    return color, density

def compute_loss(color_pred, color_gt, feature_map, tau, beta):
    # Standard reconstruction loss
    loss_color = sum((c - g)**2 for c, g in zip(color_pred, color_gt))
    # NRFF feature regularization
    M = len(feature_map)
    loss_f = (beta / M) * sum(abs(f) / tau for f in feature_map)
    return loss_color + loss_f
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** NRFF shows proficiency in encoding view-dependent effects, enabling superior rendering quality on diverse datasets compared to Ref-NeRF [S1].
*   **Strengths:** Efficient scene representation via MTD; effective modeling of specular effects via ASG and REE; sparse feature representation enhances interpretability and mitigates overfitting [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
NRFF was proposed by Albert Barreiro, Roger Marı́, Rafael Redondo, Gloria Haro, Carles Bosch, and David Berga from Eurecat and Universitat Pompeu Fabra [S1]. The method was submitted on 2024–07–09, accepted on 2025–01–17, and published in *Image Processing On Line* on 2025–03–12 [S1]. It builds on the Ref-NeRF architecture, introducing architectural improvements to better handle view-dependent effects [S1].

## Sources
[S1] Specularity in NeRFs: A Comparative Study of Ref-NeRF and NRFF, https://doi.org/10.5201/ipol.2025.562, fetched 2026-10-26
