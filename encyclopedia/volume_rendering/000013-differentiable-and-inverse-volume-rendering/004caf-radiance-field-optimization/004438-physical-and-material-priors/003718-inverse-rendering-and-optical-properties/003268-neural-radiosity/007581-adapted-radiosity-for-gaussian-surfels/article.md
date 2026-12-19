# Adapted Radiosity for Gaussian Surfels


## Overview
Adapted Radiosity for Gaussian Surfels is a forward rendering technique that solves the rendering equation for Gaussian surfels by assuming constant emission and BRDF within each kernel, and constant outgoing radiance within a kernel to derive a weighted residual solution [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ Gaussian surfels (kernels). Each kernel $j$ is defined by its center $\mathbf{t}_j$, surface normal $\mathbf{n}_j$, transparency factor $\alpha_j$, emission $E_j(\omega_O)$, and material properties (diffuse albedo $a^d$, specular albedo $a^s$, specular exponent $s$, mixing factor $k$) [S1].
*   **Output:** The outgoing radiance $L_O(\mathbf{x}, \omega_O)$ for points $\mathbf{x}$ within each kernel $i$ [S1].

**Data Structures:**
*   **Kernel $j$:**
    *   $\mathbf{t}_j \in \mathbb{R}^3$: Center position.
    *   $\mathbf{n}_j \in \mathbb{R}^3$: Surface normal.
    *   $\alpha_j \in [0, 1]$: Transparency factor.
    *   $a^d \in [0, 1]$: Diffuse albedo.
    *   $a^s \in [0, 1]$: Specular albedo.
    *   $s \in \mathbb{R}$: Specular exponent.
    *   $k \in [0, 1]$: Mixing factor.
    *   $E_j(\omega_O)$: Emission term.
*   **Spherical Harmonics (SH):** Coefficients $c_{lm}$ for the BRDF expansion, stored per kernel [S1].

**Formulas:**
The outgoing radiance $L_O(\mathbf{x}, \omega_O)$ for a point $\mathbf{x}$ in kernel $i$ is defined as [S1]:
$$ L_O(\mathbf{x}, \omega_O) = E_i(\omega_O) + \alpha_i(\mathbf{x}) \int_{\omega} f_i(\omega_I, \omega_O) L_I(\mathbf{x}, \omega_I) |\mathbf{n}_i \cdot \omega_I| d\omega_I $$
where $\Omega = \{\omega_I : \omega_I \cdot \mathbf{n}_i < 0\}$ is the visible hemisphere and $\alpha_i$ is the transparency factor [S1].

The incoming radiance $L_I(\mathbf{x}, \omega_I)$ is expanded as a sum over all kernels $j$ [S1]:
$$ L_I(\mathbf{x}, \omega_I) = \sum_{j=1}^N L_O(\mathbf{t}_j, \omega_I) \alpha_j(\mathbf{t}_j) \prod_{k=1}^{j-1} (1 - \alpha_k(\mathbf{t}_k)) $$

By swapping the integral and summation, the outgoing radiance is computed as [S1]:
$$ L_O(\mathbf{x}, \omega_O) = E_i(\omega_O) + \alpha_i(\mathbf{x}) \sum_{j=1}^N \int_{P_j} f_i(\omega_I, \omega_O) L_O(\mathbf{t}_j, \omega_I) v_{ji}(\mathbf{x}', \mathbf{x}) d\mathbf{x}' $$
where $v_{ji}$ is the decay component [S1].

The decay component $v_{ji}(\mathbf{x}', \mathbf{x})$ is defined as [S1]:
$$ v_{ji}(\mathbf{x}', \mathbf{x}) = \alpha_j(\mathbf{t}_j) \prod_{k=1}^{j-1} (1 - \alpha_k(\mathbf{t}_k)) \frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{x} - \mathbf{x}'\|_2^2} $$
where $\omega_I = (\mathbf{x} - \mathbf{x}')/\|\mathbf{x} - \mathbf{x}'\|_2$ [S1].

The BRDF $f_i$ is expanded using Spherical Harmonics [S1]. The coefficient $c_{00}$ is calculated as [S1]:
$$ c_{00} = 4ka^d + (1 - k)a^s $$
The coefficient $c_{lm}$ for odd $l$ is calculated as [S1]:
$$ c_{lm} = (-1)^m (1 - k) \frac{(s+1)(s-1) \cdots (s-l+2)}{(s+2)(s+4) \cdots (s+l+1)} a^s $$
The coefficient $c_{lm}$ for even $l$ is calculated as [S1]:
$$ c_{lm} = (-1)^m (1 - k) \frac{s(s-2) \cdots (s-l+2)}{(s+3)(s+5) \cdots (s+l+1)} a^s $$

**Parameters:**
*   **Spherical Harmonics Degree:** Up to 9-degree basis is used for reasonably glossy materials [S1].
*   **Specular Clamping:** The specular part of the BRDF is clamped to be 0 at the invisible hemisphere [S1].

**Steps:**
1. Compute the Spherical Harmonics coefficients $c_{lm}$ for each kernel's BRDF using the material parameters [S1].
2. Initialize the outgoing radiance $L_O$ for each kernel $i$ with its emission term $E_i(\omega_O)$ [S1].
3. For each kernel $j$, compute the occlusion factor $\prod_{k=1}^{j-1} (1 - \alpha_k(\mathbf{t}_k))$ [S1].
4. Compute the decay component $v_{ji}(\mathbf{x}', \mathbf{x})$ for points $\mathbf{x}'$ in kernel $j$ and $\mathbf{x}$ in kernel $i$ using the surface normals, distance, and occlusion factor [S1].
5. Integrate the product of the BRDF $f_i$, the outgoing radiance from kernel $j$'s center $L_O(\mathbf{t}_j, \omega_I)$, and the decay component $v_{ji}$ over the support $P_j$ of kernel $j$ [S1].
6. Multiply the integral result by the transparency factor $\alpha_i(\mathbf{x})$ and add it to $L_O(\mathbf{x}, \omega_O)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_sh_coefficients(ad, as_val, s, k, max_l):
    """Computes Spherical Harmonics coefficients for the BRDF per [S1]."""
    coeffs = {}
    for l in range(max_l + 1):
        for m in range(-l, l + 1):
            if l == 0:
                c = 4 * k * ad + (1 - k) * as_val
            elif l % 2 == 1:
                # Odd l: (s+1)(s-1)...(s-l+2) / (s+2)(s+4)...(s+l+1)
                num_terms = (l + 1) // 2
                num = 1.0
                for t in range(num_terms):
                    num *= (s + 1 - 2 * t)
                den = 1.0
                for t in range(num_terms):
                    den *= (s + 2 + 2 * t)
                c = ((-1) ** m) * (1 - k) * (num / den) * as_val
            else:
                # Even l: s(s-2)...(s-l+2) / (s+3)(s+5)...(s+l+1)
                num_terms = l // 2
                num = 1.0
                for t in range(num_terms):
                    num *= (s - 2 * t)
                den = 1.0
                for t in range(num_terms):
                    den *= (s + 3 + 2 * t)
                c = ((-1) ** m) * (1 - k) * (num / den) * as_val
            coeffs[(l, m)] = c
    return coeffs

def compute_outgoing_radiance(kernels, sh_degree=9):
    """
    Computes outgoing radiance for all kernels using Adapted Radiosity.
    kernels: List of Kernel objects with attributes t, n, alpha, ad, as_val, s, k, E, Lo.
    """
    N = len(kernels)
    # Precompute SH coefficients for each kernel's BRDF
    for i in range(N):
        ki = kernels[i]
        ki.sh_coeffs = compute_sh_coefficients(ki.ad, ki.as_val, ki.s, ki.k, sh_degree)
        ki.Lo = ki.E  # Initialize with emission E_i

    # Compute outgoing radiance using the adapted radiosity formulation
    for i in range(N):
        ki = kernels[i]
        sum_term = 0.0
        for j in range(N):
            kj = kernels[j]
            # Compute visibility/occlusion factor: product_{k=1}^{j-1} (1 - alpha_k)
            occlusion = 1.0
            for k_idx in range(j):
                occlusion *= (1.0 - kernels[k_idx].alpha)

            # Evaluate decay component at kernel centers (x = t_i, x' = t_j)
            x = ki.t
            x_prime = kj.t
            vec = [x[d] - x_prime[d] for d in range(3)]
            dist_sq = sum(v * v for v in vec)
            if dist_sq < 1e-9:
                continue
            dist = math.sqrt(dist_sq)
            omega_I = [v / dist for v in vec]

            n_i_dot_omega = abs(sum(ki.n[d] * omega_I[d] for d in range(3)))
            n_j_dot_omega = abs(sum(kj.n[d] * omega_I[d] for d in range(3)))

            v_ji = kj.alpha * occlusion * n_i_dot_omega * n_j_dot_omega / dist_sq

            # Sources do not provide the exact integration routine over P_j.
            # Approximated here as a point evaluation at the kernel center.
            integral_term = v_ji * kj.Lo

            sum_term += integral_term

        # Update outgoing radiance: L_O = E_i + alpha_i * sum(...)
        ki.Lo = ki.E + ki.alpha * sum_term
    return kernels
```

## Subtopics

### [Direct Illumination Rendering with Gaussian Surfels](23273-direct-illumination-rendering-with-gaussian-surfels.md)
This method computes the outgoing radiance of Gaussian surfels under direct illumination only, treating light sources as special infinitesimal emissive Gaussian surfels. It differs from global illumination variants by ignoring inter-reflections, resulting in a non-recursive equation that can be evaluated directly without iterative solvers. It builds on [Adapted Radiosity for Gaussian Surfels](23269-adapted-radiosity-for-gaussian-surfels.md) by specializing the framework to direct light transport.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Efficient forward rendering for Gaussian surfels; handles glossy materials via SH expansion [S1].
*   **Limitations:** Assumes constant emission and BRDF within each kernel; assumes constant outgoing radiance within a kernel for the residual form [S1].
*   **When to use:** When rendering scenes with Gaussian surfels and needing to account for indirect illumination and glossy materials [S1].
*   **When not to use:** When high-frequency spatial variations in radiance within a kernel are critical and cannot be approximated by a constant value [S1].

## Background
The method is described in "Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction" by Abhik Ahuja, David McAllister, and Angjoo Kanazawa (2023) [S1]. It builds on the rendering equation and extends the concept of radiosity to Gaussian surfels [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
