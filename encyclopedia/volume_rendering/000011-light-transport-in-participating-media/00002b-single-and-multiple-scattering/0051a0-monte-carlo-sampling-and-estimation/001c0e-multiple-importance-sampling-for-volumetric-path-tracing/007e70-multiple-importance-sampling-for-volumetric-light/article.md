# Multiple Importance Sampling for Volumetric Light

Also called: MIS for Volumetric Light

## Overview
A rendering technique using Multiple Importance Sampling (MIS) to combine two sampling strategies for volumetric light: light sampling based on voxel emission distribution and BRDF sampling based on the product of transmittance and emission along a line [S1, unofficial]. It solves the problem of robustly handling a large variety of surfaces (diffuse to mirror) and light sources (large to small arealights) without special case handling [S1, unofficial].

## How it works
The algorithm combines contributions from two distinct sampling strategies to estimate the direct lighting contribution at a shading point on a surface adjacent to or within a participating medium [S1, unofficial]. The two strategies are:
1. **Light Sampling:** Sampling the direction $\omega$ based on the voxel emission distribution [S1, unofficial].
2. **BRDF Sampling:** Sampling the direction $\omega$ based on the surface BRDF, where the density is weighted by the product of transmittance and emission along the line of sight [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Shading point $x$ on the surface [S1, unofficial].
    *   Surface normal $n$ [S1, unofficial].
    *   BRDF $f$ [S1, unofficial].
    *   Voxel grid data containing emission density $E$ and extinction coefficient $\sigma_t$ [S1, unofficial].
    *   Number of light samples $N_L$ and BRDF samples $N_B$ per shading point [S1, unofficial].
*   **Outputs:**
    *   Estimated radiance contribution $L$ [S1, unofficial].

### Data Structures
*   **Voxel Grid:** A 3D grid storing emission density $E(x)$ and extinction $\sigma_t(x)$ [S1, unofficial].
*   **Sampling Densities:**
    *   $p(\omega)$: Probability density function (PDF) for sampling direction $\omega$ using the BRDF [S1, unofficial].
    *   $p(x)$: PDF for sampling direction $\omega$ using the light emission distribution [S1, unofficial].
    *   $p(t|\omega)$: Conditional PDF representing the transmittance and emission density along the line defined by $\omega$ [S1, unofficial].

### Formulas
The MIS weights are calculated using the power heuristic [S1, unofficial]. The sources provide the final simplified forms for the contributions from each strategy [S1, unofficial].

For the **Light Sampling** strategy, the contribution $L_{light}$ is:
$$ L_{light} = \frac{p(x)^2}{(p(\omega)p(t|\omega))^2 + p(x)^2} \frac{f \cdot L}{p(x)} $$
where $L$ is the light contribution term (often $E(x)$ or integrated emission) [S1, unofficial].

For the **BRDF Sampling** strategy, the contribution $L_{brdf}$ is:
$$ L_{brdf} = \frac{(p(\omega)p(t|\omega))^2}{(p(\omega)p(t|\omega))^2 + p(x)^2} \frac{f \cdot L}{p(\omega)p(t|\omega)} $$

The total estimated radiance is the sum of the weighted contributions [S1, unofficial]. Note: The term $p(t|\omega)$ effectively accounts for the volumetric attenuation and emission along the ray segment [S1, unofficial]. The sources define the combined density for the BRDF strategy as the product $p(\omega)p(t|\omega)$ [S1, unofficial].

### Parameters
*   **Number of light samples per shading point:** 64 [S1, unofficial].
*   **Number of BRDF samples per shading point:** 64 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_volumetric_light_mis(shading_point, normal, brdf, voxel_grid, num_light_samples, num_brdf_samples):
    """
    Computes direct lighting contribution using MIS for volumetric light.
    """
    sum_light = 0.0
    sum_brdf = 0.0

    # Strategy 1: Light Sampling
    for _ in range(num_light_samples):
        omega = sample_light_distribution(voxel_grid)
        p_x = evaluate_light_pdf(omega, voxel_grid)
        p_t_cond = compute_transmittance_emission_pdf(omega, shading_point, voxel_grid)
        p_omega = evaluate_brdf_pdf(omega, normal, brdf)
        light_term = get_light_contribution(omega, voxel_grid)

        denominator = (p_omega * p_t_cond)**2 + p_x**2
        weight = p_x**2 / denominator
        estimator = (brdf.eval(omega, normal) * light_term) / p_x
        sum_light += weight * estimator

    # Strategy 2: BRDF Sampling
    for _ in range(num_brdf_samples):
        omega = sample_brdf(normal, brdf)
        p_omega = evaluate_brdf_pdf(omega, normal, brdf)
        p_t_cond = compute_transmittance_emission_pdf(omega, shading_point, voxel_grid)
        p_x = evaluate_light_pdf(omega, voxel_grid)
        light_term = get_light_contribution(omega, voxel_grid)

        denominator = (p_omega * p_t_cond)**2 + p_x**2
        weight = (p_omega * p_t_cond)**2 / denominator
        estimator = (brdf.eval(omega, normal) * light_term) / (p_omega * p_t_cond)
        sum_brdf += weight * estimator

    return sum_light / num_light_samples + sum_brdf / num_brdf_samples

def sample_light_distribution(voxel_grid):
    # Standard operation: build a cumulative distribution from voxel emission values,
    # then sample a direction using inverse transform or rejection sampling [G].
    return random_direction()

def evaluate_light_pdf(omega, voxel_grid):
    # Standard operation: lookup or interpolate emission density along omega
    # and normalize by total emission to get the PDF [G].
    return 1.0 / (4.0 * 3.14159)

def compute_transmittance_emission_pdf(omega, origin, voxel_grid):
    # Standard operation: ray-march through voxel_grid from origin along omega,
    # accumulating transmittance T = exp(-sigma_t * dt) and emission E [S1, unofficial].
    # Returns the product T * E or the integrated density [G].
    return 1.0

def evaluate_brdf_pdf(omega, normal, brdf):
    # Standard operation: evaluate the BRDF's sampling PDF at omega [G].
    return brdf.pdf(omega, normal)

def get_light_contribution(omega, voxel_grid):
    # Standard operation: sample or lookup emission density E along omega [G].
    return 1.0

def sample_brdf(normal, brdf):
    # Standard operation: draw random directions weighted by the BRDF lobe [G].
    return random_direction()
```

### Edge Cases and Pitfalls
*   **Zero PDFs:** If $p(x)$ or $p(\omega)$ is zero, the weight calculation must handle division by zero [G]. The power heuristic naturally handles this if one PDF is zero (weight becomes 0 or 1), but numerical stability should be checked [G].
*   **Specular Surfaces:** The method is designed to handle specular surfaces without artifacts, unlike point-based methods [S1, unofficial].

## Operating characteristics
*   **Measured Performance:** 40 seconds for a 1K resolution image of the Cornell Box with full global illumination, rendered on a 12-core machine with 64 light samples and 64 BRDF samples per shading point [S1, unofficial].
*   **Strengths:** Robust handling of diverse surfaces (diffuse to mirror) and light sources (large to small) without special case handling [S1, unofficial]. Integrates naturally into progressive renderers without preprocessing [S1, unofficial].
*   **Limitations:** Requires a voxel grid representation of the volume [S1, unofficial].

## Background
The technique builds on standard Multiple Importance Sampling principles [VG95, 1995] and is described in a technical report on emissive effects [S1, unofficial]. The method is particularly useful for emissive effects in participating media, such as flames or smoke, where traditional point-based methods may produce artifacts on specular surfaces [S1, unofficial].

## Sources
[S1] Multiple Importance Sampling for Emissive Effects, https://research.pixar.com/docs/2013.TechnicalReport.VH.pdf, fetched 2026-11-02 (unofficial)
[VG95, 1995] Eric Veach and Leonidas J. Guibas. Optimally combining sampling techniques for monte carlo rendering. In Proceedings of the 22nd annual conference on Computer graphics and interactive techniques, SIGGRAPH '95, pages 419–428, New York, NY, USA, 1995. ACM.
