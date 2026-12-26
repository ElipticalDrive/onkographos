# Gaussian Integration for Volume Rendering
Also called: Gaussian Quadrature Integration, Gaussian Quadrature for Volume Rendering

## Overview
Gaussian integration approximates the volume rendering integral as an unequally weighted sum of the integrand evaluated at $n$ unequally spaced sample points [S1, book]. It is chosen over equally spaced sampling when the transfer function and density vary smoothly, as it achieves greater accuracy for the same number of sample points by exploiting the degrees of freedom in sample positions and weights [S1, book].

## How it works
**Inputs:**
*   Ray origin $\mathbf{x}$ and direction $\boldsymbol{\omega}_0$ [S2, unofficial].
*   Near and far bounds $t_n, t_f$ defining the integration interval [S2, unofficial].
*   Number of quadrature points $N$ (denoted as $n$ in [S1, book]).
*   Precomputed quadrature nodes $\xi_k \in [-1, 1]$ and weights $w_k$ for the chosen order $N$ [S1, book].

**Outputs:**
*   Estimated radiance $L(\mathbf{x}, \boldsymbol{\omega}_0)$ [S2, unofficial].

**Data Structures:**
*   Quadrature nodes: Array of size $N$, values in $[-1, 1]$.
*   Quadrature weights: Array of size $N$, summing to $2$ for standard Legendre-Gauss quadrature [G].
*   Sample positions: Array of size $N$, computed along the ray parameter interval $[t_n, t_f]$ [G].

**Steps:**
1.  **Map nodes to ray interval:** Transform the standard quadrature nodes $\xi_k \in [-1, 1]$ to the ray parameter interval $[t_n, t_f]$ [G]. The sample position $\mathbf{x}_k$ along the ray is computed as $\mathbf{x}_k = \mathbf{x} + t_k \boldsymbol{\omega}_0$, where $t_k = \frac{t_f - t_n}{2}(\xi_k + 1) + t_n$ [G].
2.  **Compute segment distances:** Calculate the distance between adjacent quadrature points as $\Delta \mathbf{x}_j = \|\mathbf{x}_{j+1} - \mathbf{x}_j\|$ [S2, unofficial]. For the final sample $k=N$, the segment length extends to the far bound $t_f$ [G].
3.  **Evaluate integrand:** For each sample point $k=1 \dots N$, sample the volume density $\sigma(\mathbf{x}_k)$ and source radiance $L_s(\mathbf{x}_k, \boldsymbol{\omega}_0)$ [S2, unofficial].
4.  **Compute transmittance:** Calculate the accumulated transmittance $\hat{T}(\mathbf{x}, \mathbf{x}_k)$ from the ray origin to sample $k$ as the product of extinction factors for all preceding segments: $\hat{T}(\mathbf{x}, \mathbf{x}_k) = \prod_{j=1}^{k-1} e^{-\sigma(\mathbf{x}_j) \Delta \mathbf{x}_j}$ [S2, unofficial]. For $k=1$, $\hat{T}(\mathbf{x}, \mathbf{x}_1) = 1$ [S2, unofficial].
5.  **Compute contribution:** Calculate the radiance contribution for each sample using the term $(1 - e^{-\sigma(\mathbf{x}_k) \Delta \mathbf{x}_k})$, which represents the probability of scattering within the segment associated with sample $k$ [S2, unofficial].
6.  **Sum:** Accumulate the final radiance as the sum of all sample contributions [S2, unofficial].

**Formulas:**
The core approximation [S2, unofficial] is:
$$ L(\mathbf{x}, \boldsymbol{\omega}_0) \approx \sum_{k=1}^N \hat{T}(\mathbf{x}, \mathbf{x}_k) (1 - e^{-\sigma(\mathbf{x}_k) \Delta \mathbf{x}_k}) L_s(\mathbf{x}_k, \boldsymbol{\omega}_0) $$
where $\hat{T}(\mathbf{x}, \mathbf{x}_k) = \prod_{j=1}^{k-1} e^{-\sigma(\mathbf{x}_j) \Delta \mathbf{x}_j}$ and $\Delta \mathbf{x}_j = \|\mathbf{x}_{j+1} - \mathbf{x}_j\|$ [S2, unofficial].

The sample locations and weights are chosen such that the integral is exact for polynomials of maximum degree $2N-1$, utilizing the $2N$ degrees of freedom in the positions and weights [S1, book].

**Parameters:**
*   $N$: Number of quadrature points. Typical values depend on the smoothness of the transfer function; higher $N$ yields higher accuracy for smooth functions [S1, book].

**Edge Cases and Pitfalls:**
*   **Non-smooth Transfer Functions:** Gaussian integration performs poorly for non-smooth transfer functions selected to emphasize specific contour surfaces [S1, book]. In these cases, the integrand is not well-approximated by high-degree polynomials, and the method fails to capture sharp features accurately [S1, book].
*   **Precision:** The exponential terms in transmittance can suffer from underflow or overflow if density is very high or low; standard double-precision arithmetic is recommended [G].
*   **Boundary Segments:** The formula defines $\Delta \mathbf{x}_j$ strictly as the distance between adjacent quadrature points, leaving the segment length for the final sample $k=N$ undefined in the source notation [S2, unofficial]. Implementations typically extend the final segment to the ray's far bound $t_f$ to maintain integration bounds [G]. The segment from the ray origin to the first quadrature point is omitted in the source formula but should be included in practice to avoid missing early extinction [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_volume_rendering(ray_origin, ray_direction, t_near, t_far, density_field, emission_field, N):
    # Standard Legendre-Gauss nodes and weights for N<=5 [G]
    # In practice, these are precomputed constants.
    nodes = {1: [0.0], 2: [-0.5773502692, 0.5773502692], 3: [-0.7745966692, 0.0, 0.7745966692],
             4: [-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116],
             5: [-0.9061798459, -0.5384693101, 0.0, 0.5384693101, 0.9061798459]}
    weights = {1: [2.0], 2: [1.0, 1.0], 3: [0.5555555556, 0.8888888889, 0.5555555556],
               4: [0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451],
               5: [0.2369268851, 0.4786286705, 0.5688888889, 0.4786286705, 0.2369268851]}
    if N not in nodes:
        raise ValueError("N must be <= 5 for this implementation")
    qs_nodes = nodes[N]

    # Map nodes from [-1, 1] to ray interval [t_near, t_far]
    sample_positions = []
    for xi in qs_nodes:
        t = 0.5 * (t_far - t_near) * (xi + 1) + t_near
        sample_positions.append([ray_origin[i] + t * ray_direction[i] for i in range(3)])

    # Compute distances between adjacent quadrature points: delta_x[j] = ||x_{j+1} - x_j||
    delta_x = []
    for j in range(N - 1):
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(sample_positions[j + 1], sample_positions[j])))
        delta_x.append(dist)

    radiance = 0.0
    transmittance = 1.0

    for k in range(N):
        x_k = sample_positions[k]
        sigma = density_field.sample(x_k)
        L_s = emission_field.sample(x_k, ray_direction)

        # Segment length for sample k: distance to next point, or to far bound for last point
        if k < N - 1:
            dx_k = delta_x[k]
        else:
            # Distance from last sample to far bound
            x_far = [ray_origin[i] + t_far * ray_direction[i] for i in range(3)]
            dx_k = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_far, x_k)))

        # Include segment from ray origin to first sample point for physical correctness [G]
        if k == 0:
            dx_origin = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_k, ray_origin)))
            transmittance *= math.exp(-sigma * dx_origin)

        scattering_prob = 1.0 - math.exp(-sigma * dx_k)
        radiance += transmittance * scattering_prob * L_s
        transmittance *= math.exp(-sigma * dx_k)

    return radiance
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of quadrature points, as evaluating density and emission at $N$ points dominates the computation [S1, book].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, excluding the volume data structure [G].
*   **Performance:** Provides higher accuracy than equally spaced sampling for the same $N$ when the transfer function and density are smooth [S1, book].
*   **Strengths:** High accuracy for smooth integrands; fewer samples are needed compared to uniform sampling for the same error tolerance in smooth regions [S1, book].
*   **Limitations:** Poor performance for non-smooth transfer functions or sharp contours [S1, book]. Requires precomputed quadrature nodes and weights [S1, book].
*   **When to use:** Smooth density and transfer functions [S1, book].
*   **When not to use:** Sharp edges, discontinuities, or contour-based visualization where exact intersection is preferred [S1, book].

## Background
Gaussian integration is a classical numerical analysis technique applied to volume rendering to improve the accuracy of the discrete ray marching integral [S1, book]. It was introduced in volume rendering literature to address the limitations of equally spaced sampling for smoothly varying transfer functions [S1, book]. The method leverages the mathematical properties of orthogonal polynomials to place sample points optimally for polynomial approximation [G].

## Sources
[S1] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S2] TöRF: Time-of-Flight Radiance Fields for Dynamic Scene View Synthesis, https://doi.org/10.48550/arxiv.2109.15271, fetched 2026-10-29 (unofficial)
