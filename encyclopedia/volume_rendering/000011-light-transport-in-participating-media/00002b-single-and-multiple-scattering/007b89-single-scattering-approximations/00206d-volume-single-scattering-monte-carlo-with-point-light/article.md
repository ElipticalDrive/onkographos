# Volume Single Scattering (Monte Carlo with Point Light)
Also called: Single Scattering Volume Integration

## Overview
This method computes the radiance contribution of a single scattering event in a participating medium by integrating light transport using Monte Carlo sampling along the view ray [S1, S4, unofficial]. It specifically models the illumination from a point light source, calculating the in-scattered light that reaches the camera after one interaction with the medium [S1, unofficial]. Unlike deterministic ray marching approaches [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md] or precomputed analytical approximations [4188-single-scattering-approximation-with-precomputed-terms.md], this method uses stochastic distance sampling to estimate the integral, reducing bias at the cost of sampling noise [S1, unofficial]. It serves as a foundational unbiased technique for volume rendering, distinct from multiple scattering models [10687-multiple-scattering-models.md] which require additional bounces.

## How it works
**Inputs:**
*   `ray`: A camera ray defined by origin $O$, direction $D$, and maximum distance $t_{max}$ (distance to the nearest background surface intersection) [S1, unofficial].
*   `light`: A point light source with position $P_L$ and emitted radiance $L_e$ [S1, unofficial].
*   `volume`: A homogeneous participating medium defined by:
    *   $\sigma_s$: Scattering coefficient [S1, unofficial].
    *   $\sigma_t$: Total extinction coefficient (absorption + scattering) [S1, unofficial].
    *   $p(\omega_i, \omega_o)$: Phase function value, assumed constant for homogeneous volumes [S1, unofficial].
*   `MCsamples`: Integer number of Monte Carlo samples to take per pixel [S1, unofficial].

**Outputs:**
*   `Li`: The accumulated radiance at the camera pixel, including background transmission and single-scattered light [S1, unofficial].

**Data Structures:**
*   No complex data structures are required for the core integration loop. Standard 3D vectors for positions and colors are used [S1, unofficial].

**Steps:**

1.  **Calculate Background Contribution:**
    Determine the background radiance $L_{bg}$ by tracing the ray to its maximum extent $t_{max}$ [S1, unofficial].
    Calculate the transmittance from the ray origin to the background hit point using the Beer-Lambert law for a homogeneous medium:
    $$ T_{eye} = e^{-\sigma_t \cdot t_{max}} $$
    Initialize the accumulated radiance $L_i$ with the attenuated background:
    $$ L_i = L_{bg} \cdot T_{eye} $$

2.  **Initialize Monte Carlo Accumulator:**
    Initialize the scattered radiance accumulator $L_s$ to zero [S1, unofficial].

3.  **Monte Carlo Integration Loop:**
    Loop $i$ from $0$ to $MCsamples - 1$:
    
    a.  **Sample Distance:**
        Sample a distance $t_{sample}$ along the ray from the origin $O$ to $t_{max}$. The sampling distribution should be proportional to the extinction coefficient $\sigma_t$ to minimize variance (exponential distribution truncated at $t_{max}$) [S1, unofficial]. Let $pdf(t_{sample})$ be the probability density function value for the sampled distance [S1, unofficial].
        
    b.  **Calculate Sample Position:**
        Compute the 3D position of the scattering event:
        $$ P_{sample} = O + D \cdot t_{sample} $$
        
    c.  **Calculate Eye Transmittance:**
        Compute the transmittance from the camera to the scattering point:
        $$ T_{eye\_sample} = e^{-\sigma_t \cdot t_{sample}} $$
        
    d.  **Calculate Light Transmittance:**
        Compute the distance from the scattering point to the light source:
        $$ d_{light} = \| P_{sample} - P_L \| $$
        Compute the transmittance from the scattering point to the light source:
        $$ T_{light} = e^{-\sigma_t \cdot d_{light}} $$
        
    e.  **Calculate Incident Radiance:**
        Retrieve the emitted radiance from the point light at the scattering point. For a point light, this is typically:
        $$ L_{incident} = L_e \cdot \frac{1}{d_{light}^2} \cdot T_{light} $$
        *(Note: The source code [S1, unofficial] uses `getPixelColorPointLight` which implies this attenuation model)*.
        
    f.  **Accumulate Contribution:**
        Add the single scattering contribution to $L_s$, divided by the PDF to correct for the sampling distribution:
        $$ L_s = L_s + \frac{L_{incident} \cdot T_{eye\_sample} \cdot \sigma_s \cdot p(\omega_i, \omega_o) \cdot T_{light}}{pdf(t_{sample})} $$
        *(Note: The source [S1, unofficial] code shows `Le * transmittanceFromEye * sigmaS * pf * transmittanceFromLight / pdf`. The term `transmittanceFromLight` in the source code likely refers to the geometric attenuation or additional transmittance if the light is not a pure point source, but for a standard point light, the $1/d^2$ factor is part of $L_{incident}$ or handled by the light function. The formula above reflects the standard single scattering term $L_{incident} \cdot T_{eye} \cdot \sigma_s \cdot p \cdot T_{light}$)*.

4.  **Average and Finalize:**
    After the loop, average the scattered radiance:
    $$ L_{scattered} = \frac{L_s}{MCsamples} $$
    Add this to the background contribution:
    $$ L_i = L_i + L_{scattered} $$
    Return $L_i$ [S1, unofficial].

**Parameters:**
*   `t_MAX`: Distance from ray origin to background intersection [S1, unofficial].
*   `sigmaS`: Scattering coefficient [S1, unofficial].
*   `sigmaT`: Total extinction coefficient [S1, unofficial].
*   `pf`: Phase function value [S1, unofficial].
*   `MCsamples`: Number of samples. Typical values range from 1 to 16+ depending on desired noise level [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Density:** If $\sigma_t = 0$, transmittance is 1, and no scattering occurs. The PDF for distance sampling must handle this case (uniform sampling) to avoid division by zero or incorrect weighting [G].
*   **Light Inside Volume:** If the light source is inside the volume, the distance $d_{light}$ can be very small, leading to high radiance values. Clamping or careful handling of $1/d^2$ is required [G].
*   **PDF Mismatch:** If the sampling distribution does not match the integrand (e.g., sampling uniformly instead of exponentially), the variance will be high. The PDF must accurately reflect the sampling strategy [S1, unofficial].
*   **Numerical Underflow:** For large optical depths, $e^{-\sigma_t \cdot t}$ may underflow to zero. Use `exp(-max(sigma_t * t, 100.0))` or similar clamping to prevent NaNs or infinities in intermediate calculations [G].

## Subtopics

### [Ray Marching with In/Out-Scattering and Density Scaling](2318-ray-marching-with-in-out-scattering-and-density-scaling.md)
This method computes single scattering radiance by deterministic uniform ray marching, explicitly accounting for absorption, out-scattering, and in-scattering [2318-ray-marching-with-in-out-scattering-and-density-scaling.md]. It distinguishes between homogeneous and heterogeneous media using density scaling [2318-ray-marching-with-in-out-scattering-and-density-scaling.md]. Unlike the parent Monte Carlo method, it uses fixed steps and iterative accumulation, avoiding sampling noise but introducing discretization bias [2318-ray-marching-with-in-out-scattering-and-density-scaling.md]. Choose this for real-time applications where noise is unacceptable and performance is critical [2318-ray-marching-with-in-out-scattering-and-density-scaling.md].

### [Single Scattering Approximation with Precomputed Terms](4188-single-scattering-approximation-with-precomputed-terms.md)
This method uses pre-computed, direction-independent radiance components to improve efficiency [4188-single-scattering-approximation-with-precomputed-terms.md]. It replaces stochastic integration with deterministic ray marching and decouples the view-dependent phase function from pre-computed extinction terms [4188-single-scattering-approximation-with-precomputed-terms.md]. Choose this for multi-view scenarios where precomputation is feasible [4188-single-scattering-approximation-with-precomputed-terms.md].

### [Analytical Approximation of Single Scattering Radiance](4244-analytical-approximation-of-single-scattering-radiance.md)
This method approximates the phase function and incident radiance with low-order expansions to decompose scattering into pre-computed per-voxel terms [4244-analytical-approximation-of-single-scattering-radiance.md]. It avoids repeated ray tracing, making it efficient for differentiable rendering or multi-viewpoint reconstruction [4244-analytical-approximation-of-single-scattering-radiance.md]. Choose this when gradients are required or for fast multi-view synthesis [4244-analytical-approximation-of-single-scattering-radiance.md].

### [Volume Single Scattering (Monte Carlo with Sphere Light)](4549-volume-single-scattering-monte-carlo-with-sphere-light.md)
This method uses Monte Carlo integration with a sphere light for background and emission [4549-volume-single-scattering-monte-carlo-with-sphere-light.md]. It differs from the point light variant by employing equi-angular sampling for distance estimation to handle the extended light source geometry [4549-volume-single-scattering-monte-carlo-with-sphere-light.md]. Choose this when the light source has significant angular size [4549-volume-single-scattering-monte-carlo-with-sphere-light.md].

### [Volume Single Scattering (Uniform Ray Marching with Point Light Background)](4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md)
This method simulates single scattering using deterministic uniform ray marching with a fixed step size [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md]. It treats the volume as the primary light source and models background radiance using a point light model [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md]. Choose this for real-time rendering where noise-free single scattering is needed [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md].

### [BSSRDF Approximation with Dipole and Single Scattering](4750-bssrdf-approximation-with-dipole-and-single-scattering.md)
This method approximates subsurface light transport by combining a dipole diffusion model for multiple scattering with a single-scattering term [4750-bssrdf-approximation-with-dipole-and-single-scattering.md]. It treats light entry and exit as surface phenomena, avoiding full volumetric path tracing [4750-bssrdf-approximation-with-dipole-and-single-scattering.md]. Choose this for translucent materials like skin or marble [4750-bssrdf-approximation-with-dipole-and-single-scattering.md].

### [Physical Atmosphere Color Calculation](4820-physical-atmosphere-color-calculation.md)
This method provides a closed-form analytical approximation of atmospheric radiance, accounting for Rayleigh and Mie scattering [4820-physical-atmosphere-color-calculation.md]. It differs from Monte Carlo methods by using analytical formulas for sky and sun disk color [4820-physical-atmosphere-color-calculation.md]. Choose this for atmospheric rendering where physical accuracy of sky color is paramount [4820-physical-atmosphere-color-calculation.md].

### [Direct Single Scattering via Precomputed Integral](20414-direct-single-scattering-via-precomputed-integral.md)
This method computes direct single scattering radiance for surface points using a precomputed 2D integral function $\Gamma$ [20414-direct-single-scattering-via-precomputed-integral.md]. It replaces stochastic integration with texture-based lookup, eliminating noise but requiring precomputation memory [20414-direct-single-scattering-via-precomputed-integral.md]. Choose this for surface-based rendering with participating media shadows [20414-direct-single-scattering-via-precomputed-integral.md].

### Single Scattering with Direction Variance Culling
This method traverses a hierarchy of volume samples, discarding nodes not intersected by the camera ray [S5]. It tests direction variance and phase function values; if both are below a threshold, it gathers contribution from the leaf node using the formula:
$$ \text{single} = \alpha \sum_v p(\hat{\boldsymbol{h}}, \hat{\boldsymbol{d}}_v) \frac{I_v}{k_v} (e^{-\sigma_T d_{\text{near}}} - e^{-\sigma_T d_{\text{far}}}) $$
where $k_v$ is a density factor, $\alpha$ is an albedo multiplier, and $d_{near}, d_{far}$ are intersections with the sample volume [S5]. Choose this for hierarchical volume rendering where culling can significantly reduce sample count [S5].

### Sakas's Projective Polygonal Rendering
This method renders arbitrary volume densities using projective polygonal rendering and solid texturing [S6]. It derives the radiance equation for single scattering and solves it with front-to-back Monte Carlo sampling [S6]. Simplifications include neglecting absorption for low-density volumes and assuming constant density [S6]. It uses a Bresenham algorithm to traverse a voxel field created with fractal techniques [S6]. Choose this for artistic or fractal-based volume rendering [S6].

## Operating characteristics
*   **Time Complexity:** $O(MCsamples)$ per pixel, where $MCsamples$ is the number of Monte Carlo samples [S1, unofficial]. Each sample requires a light visibility check (transmittance calculation) [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory, as no precomputed data structures are needed for the integration itself [S1, unofficial].
*   **Measured Performance:** Performance depends heavily on the number of samples required to converge. For low noise, high sample counts are needed, making it slower than deterministic ray marching [S4, unofficial].
*   **Scaling:** Scales linearly with the number of samples. Parallelization is straightforward as each sample is independent [S1, unofficial].
*   **Strengths:** Unbiased result; handles complex light interactions without precomputation; flexible for arbitrary volume densities if $\sigma_t$ is known [S1, unofficial].
*   **Limitations:** Noisy with few samples; requires many samples for convergence in optically thick media; sensitive to PDF choice [S1, unofficial].
*   **When to Use:** When unbiased accuracy is required and precomputation is not feasible [S1, unofficial].
*   **When Not to Use:** When real-time performance is critical and noise is unacceptable (use ray marching [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md] or precomputed methods [4188-single-scattering-approximation-with-precomputed-terms.md]) [S4, unofficial].

## Background
The method originates from unbiased Monte Carlo integration techniques for light transport in participating media [S1, unofficial]. The specific implementation using a point light and homogeneous volume is documented in early ray tracing tutorials and open-source ray tracers [S1, unofficial]. The theoretical foundation relies on the radiative transfer equation and the Beer-Lambert law for transmittance [S3, S4, unofficial]. It is a standard component in educational ray tracers and foundational research in volume rendering [S1, S4, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] Volumes — Blender Manual, https://www.blender.org/manual/nb/3.6/render/materials/components/volume.html, fetched 2026-10-26
[S3] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S4] Ray Marching: Getting it Right!, https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers//ray-marching-get-it-right.html, fetched 2026-10-28 (unofficial)
[S5] Point-Based Rendering for Homogeneous Participating Media with Refractive Boundaries, https://doi.org/10.1109/TVCG.2017.2768525, fetched 2026-10-26
[S6] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
