# Multiple Importance Sampling for Volumetric Path Tracing

Also called: Volumetric MIS

## Overview
Multiple Importance Sampling (MIS) for volumetric path tracing reduces variance by combining contributions from unidirectional path sampling (phase function sampling) and light sampling (Next Event Estimation, NEE) [S1, S3]. It solves the problem of high variance when a path vertex is near a light source but was reached via scattering, or when the light source is small and hard to hit via scattering [S1]. Unlike standard path tracing which uses only one strategy, MIS balances these strategies using the power heuristic, requiring careful caching of PDFs across index-matching surfaces [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Current path vertex position $p$, incoming direction $\omega_i$, path throughput $\beta$, rescaled path probability $r_p$ (for unidirectional sampling up to $p$), and scene data (medium, lights, geometry) [S3].
*   **Output:** Estimated direct lighting contribution $\hat{L}$ at vertex $p$ [S3].

**Data Structures:**
To handle index-matching surfaces where the path skips scattering events, the main loop must cache:
1.  `dir_pdf`: The PDF of the latest phase function sampling in solid angle measure ($\text{rad}^{-2}$) [S1, S2].
2.  `nee_p_cache`: The position $p_{nee}$ of the last vertex that could issue NEE (None if on an index-matching surface) [S1].
3.  `multi_trans_pdf`: The product PDF of transmittance sampling through index-matching surfaces from the last phase function sampling [S1].

**Numbered Steps:**
1.  **Initialize Accumulators:** Initialize local accumulators $r_l = 1.0$ and $r_u = 1.0$ [S3].
2.  **Sample Light Source:** Use `Light::SampleLi` to sample a point on the light source [S3]. Consume two 2D sample dimensions and pass `true` for `allowIncompletePDF` to enable MIS [S3]. If no valid sample, zero radiance, or zero PDF, return zero [S3]. Compute the light PDF: $p_{light} = p_{selection} \times p_{point}$, where $p_{selection}$ is the light selection probability (PMF) and $p_{point}$ is the point sampling PDF [S3].
3.  **Evaluate Scattering Function:** Evaluate the phase function (for volume) or BSDF (for surface) at the vertex for the direction to the sampled light point [S3]. Let $\hat{f}$ be the value and $p_{scatter}$ be the PDF [S3]. Note that $\hat{f}$ includes the cosine factor for surface scattering but does **not** include the scattering coefficient $\sigma_s$ for volumetric scattering, as $\sigma_s$ is already accounted for in $\beta$ [S3].
4.  **Compute Transmittance and Geometry Terms:** Trace a shadow ray to the light point and compute transmittance $T_{ray}$ along this segment [S3].
5.  **Update Rescaled Path Probabilities:** Multiply the light path probability $r_l$ by the product of the rescaled path probability $r_p$ and the light sampling PDF $p_{light}$ [S3]:
    $$ r_l \leftarrow r_l \cdot r_p \cdot p_{light} $$
    Multiply the unidirectional path probability $r_u$ by the product of the rescaled path probability $r_p$ and the scattering function sampling PDF $p_{scatter}$ [S3]:
    $$ r_u \leftarrow r_u \cdot r_p \cdot p_{scatter} $$
6.  **Compute MIS Weights and Return Estimate:** 
    *   **Delta Lights:** If the light is a delta distribution, sampling the BSDF/phase function cannot intersect it [S3]. Use only the light sampling weight. Return:
        $$ \hat{L} = \frac{\beta \cdot \hat{f} \cdot T_{ray} \cdot L_s}{r_l.\text{Average}()} $$
        where $L_s$ is the light radiance and $r_l.\text{Average}()$ is the average of per-wavelength $r_l$ values [S3].
    *   **Non-Delta Lights (Area Lights):** Use both strategies [S3]. Return:
        $$ \hat{L} = \frac{\beta \cdot \hat{f} \cdot T_{ray} \cdot L_s}{(r_l + r_u).\text{Average}()} $$
        where $(r_l + r_u).\text{Average}()$ is the average of the sum of per-wavelength $r_l$ and $r_u$ values [S3].

**Formulas:**
*   Power heuristic weight for phase function vs NEE: $w = \frac{p_{phase}^2}{p_{phase}^2 + p_{nee}^2}$ [S2].
*   Phase function PDF for MIS: $p_{phase} = dir\_pdf \times multi\_trans\_pdf \times G$ [S1].
*   Throughput update for ratio tracking: $\text{current\_path\_throughput} \leftarrow \text{current\_path\_throughput} \times \frac{\text{transmittance}}{\text{avg}(\text{trans\_dir\_pdf})}$ [S2].

**Parameters:**
*   $\beta$: Path throughput factor representing the product of BSDF/phase function evaluations and transmittance along the path from the camera to the current vertex [S3].
*   $r_p$: Rescaled path probability for unidirectional sampling up to the vertex, interpreted as rescaled using $1/p_{l, \lambda_1}$ [S3].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Index-Matching Surfaces:** PDFs required for MIS may exist several bounces ago if the path skips index-matching surfaces. The main loop must cache `dir_pdf`, `nee_p_cache`, and `multi_trans_pdf` to resolve this [S1, S2].
*   **Delta Bounces:** If the previous scattering event was due to a delta-distribution, sampling the light is not a useful strategy. The MIS weight is based solely on the unidirectional PDFs [S3].
*   **Chromatic Media:** For delta lights, MIS still applies per-wavelength PDFs to reduce variance in chromatic media [S3].
*   **$\hat{f}$ Definition:** $\hat{f}$ does not include $\sigma_s$ for volume scattering [S3].
*   **PDF Accumulation:** When evaluating the PDF for one strategy, the PDF of the other must also be accumulated for ratio tracking and free-flight sampling decisions [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SampledSpectrum:
    def __init__(self, r, g, b):
        self.r, self.g, self.b = r, g, b
    def average(self):
        return (self.r + self.g + self.b) / 3.0
    def __mul__(self, other):
        return SampledSpectrum(self.r * other, self.g * other, self.b * other)
    def __truediv__(self, other):
        return SampledSpectrum(self.r / other, self.g / other, self.b / other)
    def __add__(self, other):
        return SampledSpectrum(self.r + other.r, self.g + other.g, self.b + other.b)
    def is_zero(self):
        return self.r == 0 and self.g == 0 and self.b == 0

def abs_dot(v, n):
    return abs(v.x * n.x + v.y * n.y + v.z * n.z)

def trace_transmittance(origin, target):
    # Computes transmittance along the ray segment from origin to target
    return 1.0

def sample_ld(intr, beta, r_p, light_sampler, sampler, lambda_val):
    # 1. Sample Light Source
    u = sampler.get_1d()
    sampled_light_opt = light_sampler.sample(intr.context, u)
    if not sampled_light_opt:
        return SampledSpectrum(0.0, 0.0, 0.0)
    
    sampled_light = sampled_light_opt.value
    light = sampled_light.light
    
    u_light = sampler.get_2d()
    ls_opt = light.sample_li(intr.context, u_light, lambda_val, allow_incomplete_pdf=True)
    if not ls_opt or not ls_opt.L or ls_opt.pdf == 0:
        return SampledSpectrum(0.0, 0.0, 0.0)
    
    ls = ls_opt.value
    light_pdf = sampled_light.p * ls.pdf
    
    # 2. Evaluate Scattering Function
    wo = intr.wo
    wi = ls.wi
    
    if intr.is_surface():
        bsdf = intr.as_surface().bsdf
        f_hat = bsdf.f(wo, wi) * abs_dot(wi, intr.as_surface().shading.n)
        scatter_pdf = bsdf.pdf(wo, wi)
    else:
        phase = intr.as_medium().phase
        f_hat = phase.p(wo, wi)
        scatter_pdf = phase.pdf(wo, wi)
        
    if f_hat.is_zero():
        return SampledSpectrum(0.0, 0.0, 0.0)
        
    # 3. Trace Shadow Ray and Compute Transmittance
    T_ray = trace_transmittance(intr.position, ls.pLight)
    if T_ray.average() == 0:
        return SampledSpectrum(0.0, 0.0, 0.0)
        
    # 4. Update Rescaled Path Probabilities
    r_l = 1.0
    r_u = 1.0
    r_l *= r_p * light_pdf
    r_u *= r_p * scatter_pdf
    
    # 5. Return Estimate
    if light.is_delta():
        return beta * f_hat * T_ray * ls.L / r_l.average()
    else:
        return beta * f_hat * T_ray * ls.L / (r_l + r_u).average()
```

## Subtopics

### [Extended Multiple Importance Sampling](1569-extended-multiple-importance-sampling.md)
Extended MIS combines estimators of integrals defined on spaces of different dimensions, such as standard path sampling and extended-space density estimators (e.g., photon mapping). It solves the problem of mixing unbiased path contributions with biased density estimates that operate on higher-dimensional spaces by deriving a balance heuristic that accounts for the additional integration over the kernel support inherent in extended-space techniques.

### [Multi-View Path Tracing with MWIS](1834-multi-view-path-tracing-with-mwis.md)
Multi-View Path Tracing with MWIS (MVPT) accelerates the rendering of heterogeneous participating media by exploiting redundancy across multiple camera views, such as in animated sequences or light fields. It jointly renders a sequence by reusing computation during simulation, specifically by transforming light paths from a base view to other views and generating a shared path suffix. Unlike standard multi-view methods that use unbiased MIS or discard shifted paths based on strict selection criteria, MVPT uses a self-normalized Multiple Weighted Importance Sampling (MWIS) estimator. This approach reweights samples to match a target probability density function (PDF), reducing variance caused by non-contributing strategies and large Jacobian variations, while remaining consistent with a rapidly vanishing bias.

### [Weighted Importance Sampling](1849-weighted-importance-sampling.md)
Weighted Importance Sampling (WIS) is a biased but consistent technique used to simulate the use of a known target probability density function (PDF) $p$ with samples drawn from an arbitrary source PDF $q$. In volumetric path tracing, it allows the estimator to benefit from a target distribution that is well-matched to the integrand, even when the actual sampling process follows a different source distribution. It sets itself apart from standard Multiple Importance Sampling (MIS) by not requiring the source PDF to be a mixture component of the target, and it differs from Resampled Importance Sampling (RIS) by avoiding the intractable resampling of path prefixes in unbounded scenarios.

### [Direct Lighting with MIS in VolPathIntegrator](1877-direct-lighting-with-mis-in-volpathintegrator.md)
Direct Lighting with MIS in VolPathIntegrator is a technique to estimate direct illumination in participating media by combining unidirectional path sampling and light path sampling using Multiple Importance Sampling (MIS). It solves the problem of high variance and color noise when estimating direct illumination in volumetric media. It sets itself apart from its siblings by evaluating the path PDFs at all wavelengths to enable spectral MIS, whereas [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md) focuses on unidirectional sampling alone, and [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md) uses path integration without this specific spectral MIS combination.

### [Unknown Distance PDF and MIS](9222-unknown-distance-pdf-and-mis.md)
A technique to enable Multiple Importance Sampling (MIS) for path-construction strategies, such as Next Event Estimation (NEE) or bidirectional methods, in rejection-based volumetric trackers where the free-path sample probability density function (PDF) cannot be evaluated exactly. It solves the problem of combining strategies by ensuring the unknown distance PDFs cancel out in the MIS weight calculation, allowing the weight to be computed based solely on directional PDFs. This sets it apart from general MIS applications by relying on the structural identity of the sampling tracker rather than explicit PDF evaluation.

### Power Heuristic for Light Sampling
A heuristic used to balance the contribution of different sampling strategies (e.g., light sampling vs. BRDF sampling) in path tracing to reduce variance [S4, unofficial]. The weight is calculated as:
$$ w = \frac{(n_f \cdot f_{\text{Pdf}})^2}{(n_f \cdot f_{\text{Pdf}})^2 + (n_g \cdot g_{\text{Pdf}})^2} $$
where $n_f$ and $n_g$ are the number of samples for each strategy, and $f_{\text{Pdf}}$ and $g_{\text{Pdf}}$ are the respective probability density functions [S4, unofficial].

### Multiple Importance Sampling for Phase Function and Next Event Estimation
Combines phase function sampling with next event estimation (NEE) by accumulating PDFs for ratio tracking (free-flight sampling decisions) and free-flight sampling (real/fake particle events) during NEE [S2]. When evaluating the PDF for one, the PDF of the other must also be accumulated [S2]. The path throughput is updated as:
$$ \text{current\_path\_throughput} \leftarrow \text{current\_path\_throughput} \times \frac{\text{transmittance}}{\text{avg}(\text{trans\_dir\_pdf})} $$
[S2].

### Resample Importance Sampling (RIS) for Volumetric Path Tracing
RIS jointly samples the lighting distribution and the phase function, addressing the low sampling quality of MIS for the product of two high-frequency functions [S5]. It uses a spatial-directional tree to represent incident radiance and is combined with MIS depending on the sharpness of the phase function to save computational cost [S5]. It handles any homogeneous participating media but uses naive distance sampling, which has a significant impact on convergence speed [S5].

## Operating characteristics
*   **Time Complexity:** Adds overhead for caching variables and computing additional PDFs (light and scattering) per vertex [S1, S3].
*   **Memory Complexity:** Requires caching `dir_pdf`, `nee_p_cache`, and `multi_trans_pdf` per path [S1].
*   **Strengths:** Correctly handles index-matching surfaces by preserving PDF history and reduces variance when combining strategies [S1, S3].
*   **Limitations:** Requires careful implementation of PDF caching across index-matching surfaces [S1]. For delta lights, MIS degenerates to single-strategy weighting [S3].

## Background
Originated from the need to reduce variance in volumetric path tracing, particularly when dealing with index-matching surfaces and small light sources [S1, S2]. The method was detailed in homework assignments for CSE 272 at UCSD [S1, S2] and in the "Physically Based Rendering" (PBRT) book, Chapter 14.2 [S3]. It builds on the principles of MIS introduced in surface path tracing [S3].

## Sources
[S1] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S2] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2022/homework2.pdf, fetched 2026-10-30
[S3] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
[S4] thewildnath/PathTracer, https://github.com/thewildnath/PathTracer, fetched 2026-10-26 (unofficial)
[S5] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
