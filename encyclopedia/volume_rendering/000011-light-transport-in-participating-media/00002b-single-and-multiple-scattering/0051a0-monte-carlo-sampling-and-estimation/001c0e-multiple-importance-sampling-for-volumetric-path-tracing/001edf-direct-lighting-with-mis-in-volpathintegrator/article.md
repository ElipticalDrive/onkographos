# Direct Lighting with MIS in VolPathIntegrator

Also called: Direct Lighting with MIS

## Overview
Direct Lighting with MIS in VolPathIntegrator is a technique to estimate direct illumination in participating media by combining unidirectional path sampling and light path sampling using Multiple Importance Sampling (MIS) [S1]. It solves the problem of high variance and color noise when estimating direct illumination in volumetric media [S1]. It sets itself apart from its siblings by evaluating the path PDFs at all wavelengths to enable spectral MIS, whereas [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md) focuses on unidirectional sampling alone, and [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md) uses path integration without this specific spectral MIS combination [S1].

## How it works
The method samples direct illumination by generating two types of path segments from a common path prefix $\bar{p}_{n-1}$: one via unidirectional path sampling and one via light path sampling [S1]. It evaluates the probability density functions (PDFs) for both strategies at all wavelengths to enable spectral MIS, reducing variance significantly compared to non-spectral approaches [S1].

### Inputs and Outputs
*   **Input**: A path prefix $\bar{p}_{n-1}$ ending at vertex $p_{n-1}$, including the path throughput weight $\beta$ and the unidirectional path PDF $p_u(\bar{p}_{n-1})$ up to that vertex [S1].
*   **Output**: An estimate of the direct lighting contribution at $p_{n-1}$, computed as the sum of contributions from the unidirectional and light path samples, weighted by MIS weights [S1].

### Data Structures
The implementation relies on standard volumetric path tracing data structures:
*   **Path Vertex**: Contains position, wavelength $\lambda$, and scattering properties [G].
*   **Throughput Weight ($\beta$)**: Accumulates the product of scattering albedo and transmittance factors along the path [S1].
*   **PDFs**: Computed per wavelength to support spectral MIS [S1].

### Numbered Steps
1.  **Sample Light Direction**: From the current vertex $p_{n-1}$, sample a point on a light source to determine the direction $\omega_n$ and the light vertex $p_n$ [S1].
2.  **Compute Unidirectional Path PDF ($p_u$)**:
    *   The path up to $p_{n-1}$ is shared between both strategies [S1].
    *   For the segment from $p_{n-1}$ to $p_n$, use delta tracking to find real-scattering vertices [S1].
    *   The PDF for the null-scattering path between two points $p_i$ and $p_j$ with $m$ intermediate null-scattering vertices is:
        $$ p_{null}(p_i, p_j) = \left( \prod_{k=1}^{m} \sigma_n(p_{i+k}) T_{maj}(p_{i+k-1} \rightarrow p_{i+k}) \right) T_{maj}(p_{i+m} \rightarrow p_j) $$
    *   The full unidirectional path PDF is:
        $$ p_u(\bar{p}_n) = p_u(\bar{p}_{n-1}) \frac{\sigma_s(p_{n-1})}{\sigma_{maj}} p_\omega(\omega_n) p_{null}(p_{n-1}, p_n) $$
    *   Here, $p_e(p_{i+k}) = \frac{\sigma_n(p_{i+k})}{\sigma_{maj}}$ is the probability of selecting a real scattering event at vertex $i+k$, and $p_{maj}(p_{i+k-1} \rightarrow p_{i+k}) = \sigma_{maj} T_{maj}(p_{i+k-1} \rightarrow p_{i+k})$ is the PDF of the majorant sampling [S1].
3.  **Compute Light Path PDF ($p_l$)**:
    *   Light path sampling follows the same approach up to $p_{n-1}$ [S1].
    *   At $p_{n-1}$, the light selects the direction [S1]. The transmittance along the last path segment is estimated using ratio tracking [S1].
    *   The PDF for the path between $p_i$ and $p_j$ with $m$ intermediate vertices sampled according to the majorant transmittance is:
        $$ p_{ratio}(p_i, p_j) = \left( \prod_{k=1}^{m} T_{maj}(p_{i+k-1} \rightarrow p_{i+k}) \sigma_{maj} \right) T_{maj}(p_{i+m} \rightarrow p_j) $$
    *   The full light sampling path PDF is:
        $$ p_l(\bar{p}_n) = p_u(\bar{p}_{n-1}) \frac{\sigma_s(p_{n-1})}{\sigma_{maj}} p_{l,\omega}(\omega_n) p_{ratio}(p_{n-1}, p_n) $$
    *   Note that $p_u$ and $p_l$ share common factors up to $p_{n-1}$ [S1].
4.  **Evaluate PDFs at All Wavelengths**:
    *   The VolPathIntegrator samples both types of paths according to the first wavelength $\lambda_1$ [S1].
    *   However, it evaluates these PDFs at all wavelengths so that MIS over wavelengths can be used [S1].
5.  **Compute MIS Weights**:
    *   Calculate MIS weights $w_u$ and $w_l$ for the unidirectional and light path samples, respectively, based on the evaluated PDFs at all wavelengths [S1].
6.  **Estimate Contribution**:
    *   Combine the contributions using the two-sample MIS estimator:
        $$ w_u(\bar{p}_n) \frac{\hat{T}(\bar{p}_n) L_e(p_n \rightarrow p_{n-1})}{p_{u, \lambda_1}(\bar{p}_n)} + w_l(\bar{p}'_n) \frac{\hat{T}(\bar{p}'_n) L_e(p' \rightarrow p'_{n-1})}{p_{l, \lambda_1}(\bar{p}'_n)} $$
    *   Here, $\hat{T}$ is the estimated transmittance, $L_e$ is the emitted radiance from the light, and $p_{u, \lambda_1}$ and $p_{l, \lambda_1}$ are the PDFs evaluated at $\lambda_1$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def direct_lighting_mis(path_prefix, scene, wavelengths):
    """
    Estimates direct lighting at the last vertex of path_prefix using MIS.
    
    Args:
        path_prefix: Path object ending at p_{n-1}, containing throughput beta, 
                     and unidirectional PDF p_u(p_{n-1}).
        scene: Scene containing light sources and volume data.
        wavelengths: Array of wavelengths to evaluate PDFs for spectral MIS.
        
    Returns:
        Radiance estimate.
    """
    p_n_minus_1 = path_prefix.vertices[-1]
    p_u_prefix = path_prefix.pdf_u

    # 1. Sample light direction
    light_sample = scene.sample_light(p_n_minus_1)
    p_n = light_sample.position
    omega_n = light_sample.direction
    L_e = light_sample.emitted_radiance
    p_l_omega = light_sample.direction_pdf

    # 2. Trace shadow ray with delta tracking to find null-scattering vertices
    null_vertices = []
    t = 0.0
    while True:
        u = random.uniform(0, 1)
        sigma_maj_at_t = scene.majorant_coefficient(p_n_minus_1 + t * (p_n - p_n_minus_1))
        t += -math.log(u) / sigma_maj_at_t
        if t >= distance(p_n_minus_1, p_n):
            break
        null_vertices.append(p_n_minus_1 + t * (p_n - p_n_minus_1))
    m = len(null_vertices)

    # 3. Compute p_null(p_{n-1}, p_n)
    p_null = 1.0
    for k in range(1, m + 1):
        p_k = null_vertices[k-1]
        p_k_minus_1 = null_vertices[k-2] if k > 1 else p_n_minus_1
        sigma_n_k = scene.null_scattering_coefficient(p_k)
        T_maj_prev = scene.majorant_transmittance(p_k_minus_1, p_k)
        p_null *= sigma_n_k * T_maj_prev
    p_last = null_vertices[-1] if m > 0 else p_n_minus_1
    p_null *= scene.majorant_transmittance(p_last, p_n)

    # 4. Compute p_ratio(p_{n-1}, p_n)
    p_ratio = 1.0
    for k in range(1, m + 1):
        p_k = null_vertices[k-1]
        p_k_minus_1 = null_vertices[k-2] if k > 1 else p_n_minus_1
        T_maj_prev = scene.majorant_transmittance(p_k_minus_1, p_k)
        sigma_maj_k = scene.majorant_coefficient(p_k)
        p_ratio *= T_maj_prev * sigma_maj_k
    p_last = null_vertices[-1] if m > 0 else p_n_minus_1
    p_ratio *= scene.majorant_transmittance(p_last, p_n)

    # 5. Evaluate PDFs at all wavelengths for spectral MIS
    p_u_wavelengths = []
    p_l_wavelengths = []
    for lam in wavelengths:
        sigma_s_lam = scene.scattering_coefficient(p_n_minus_1, lam)
        sigma_maj_lam = scene.majorant_coefficient(p_n_minus_1, lam)
        p_omega_lam = scene.phase_function_sample(p_n_minus_1, omega_n, lam)

        # Recompute p_null and p_ratio for this wavelength
        p_null_lam = 1.0
        for k in range(1, m + 1):
            p_k = null_vertices[k-1]
            p_k_minus_1 = null_vertices[k-2] if k > 1 else p_n_minus_1
            sigma_n_lam = scene.null_scattering_coefficient(p_k, lam)
            T_maj_prev = scene.majorant_transmittance(p_k_minus_1, p_k, lam)
            p_null_lam *= sigma_n_lam * T_maj_prev
        p_last = null_vertices[-1] if m > 0 else p_n_minus_1
        p_null_lam *= scene.majorant_transmittance(p_last, p_n, lam)

        p_ratio_lam = 1.0
        for k in range(1, m + 1):
            p_k = null_vertices[k-1]
            p_k_minus_1 = null_vertices[k-2] if k > 1 else p_n_minus_1
            T_maj_prev = scene.majorant_transmittance(p_k_minus_1, p_k, lam)
            sigma_maj_lam_k = scene.majorant_coefficient(p_k, lam)
            p_ratio_lam *= T_maj_prev * sigma_maj_lam_k
        p_last = null_vertices[-1] if m > 0 else p_n_minus_1
        p_ratio_lam *= scene.majorant_transmittance(p_last, p_n, lam)

        p_u_lam = p_u_prefix * (sigma_s_lam / sigma_maj_lam) * p_omega_lam * p_null_lam
        p_l_lam = p_u_prefix * (sigma_s_lam / sigma_maj_lam) * p_l_omega * p_ratio_lam

        p_u_wavelengths.append(p_u_lam)
        p_l_wavelengths.append(p_l_lam)

    # 6. Compute MIS weights (power heuristic, standard power 2 [G])
    power = 2
    w_u_list = []
    w_l_list = []
    for p_u, p_l in zip(p_u_wavelengths, p_l_wavelengths):
        w_u = (p_u ** power) / (p_u ** power + p_l ** power)
        w_l = 1.0 - w_u
        w_u_list.append(w_u)
        w_l_list.append(w_l)

    # Average weights over wavelengths
    w_u_avg = sum(w_u_list) / len(w_u_list)
    w_l_avg = sum(w_l_list) / len(w_l_list)

    # 7. Estimate transmittance using ratio tracking
    T_hat = 1.0
    for k in range(m):
        p_k = null_vertices[k]
        sigma_n = scene.null_scattering_coefficient(p_k)
        sigma_maj = scene.majorant_coefficient(p_k)
        T_hat *= sigma_n / sigma_maj
    p_last = null_vertices[-1] if m > 0 else p_n_minus_1
    T_hat *= scene.majorant_transmittance(p_last, p_n)

    # 8. Compute contribution using two-sample MIS estimator
    p_u_lambda1 = p_u_wavelengths[0]
    p_l_lambda1 = p_l_wavelengths[0]

    contribution_u = w_u_avg * (T_hat * L_e) / p_u_lambda1
    contribution_l = w_l_avg * (T_hat * L_e) / p_l_lambda1

    return contribution_u + contribution_l
```

### Parameters
*   **Wavelengths**: The set of wavelengths at which PDFs are evaluated for spectral MIS [S1].
*   **Power Heuristic Power**: Not given in the sources.

### Edge Cases and Pitfalls
*   **Shared Vertices**: Paths share the same vertices for all of $p_{n-1}$, so the transmittance factors and PDFs share common factors. This requires careful cancellation or computation to avoid redundancy and numerical instability [S1].
*   **Spectral MIS**: Failure to evaluate PDFs at all wavelengths leads to high variance and color noise [S1].
*   **Ratio Tracking**: Ratio tracking is used to estimate transmittance along the shadow ray [S1].

## Subtopics

### [Spectral+NEE MIS (Shadow Connection Routine)](1907-spectral-nee-mis-shadow-connection-routine.md)
Spectral+NEE MIS is a technique to reduce variance in rendering chromatic volumetric media by applying Multiple Importance Sampling (MIS) across different wavelength samples and combining unidirectional path sampling with next-event estimation (NEE). It solves the problem of high variance and color noise when estimating direct illumination in participating media with wavelength-dependent properties. It sets itself apart from its siblings by explicitly tracking spectral components during ratio-tracked shadow connections and combining them via MIS, whereas [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md) focuses on unidirectional sampling alone, and [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md) uses path integration without this specific spectral MIS combination.

### [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md)
Spectral MIS with Unidirectional Path Tracing is a volumetric path tracing method that renders spectrally varying media by combining per-channel sampling strategies via Multiple Importance Sampling (MIS). It solves the problem of high computational cost and color noise inherent in previous methods: independent tracking suffers from color noise, while spectral tracking requires a conservative global majorant that leads to excessive medium lookups. Unlike its siblings, it avoids the global bounding majorant by using unidirectional path construction with per-component MIS weights, reducing the number of expensive medium lookups while maintaining low color noise.

### [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md)
Path Integration (PI) is a rendering algorithm that computes light transport in participating media by identifying the Most Probable Path (MPP) and explicitly calculating radiance contributions along this specific trajectory, while handling contributions from other paths via analytic integration around the MPP. Unlike traditional Monte Carlo methods that spawn exponential numbers of rays, PI avoids this growth by using precomputed attenuation data structures and fixed-direction sampling, making it significantly faster for sparse and spatially-varying volumes where diffusion approximations are invalid.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: The use of spectral MIS reduces variance significantly, with MSE reduced by a factor of 149 in the tested scene [S1].
*   **Strengths**: Reduces color noise and variance in volumetric rendering by combining multiple sampling strategies and leveraging spectral information [S1].
*   **Limitations**: Increased computational cost due to evaluating PDFs at multiple wavelengths and the complexity of implementing spectral MIS [S1].
*   **When to Use**: When rendering volumetric media with wavelength-dependent properties and high variance in direct lighting estimates [S1].
*   **When Not to Use**: For simple, non-spectral media where the overhead of spectral MIS is not justified [S1].

## Background
The method is described in the context of the VolPathIntegrator in the PBRT book [S1]. It builds on the principles of Multiple Importance Sampling and ratio tracking for volumetric path tracing [S1].

## Sources
[S1] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
