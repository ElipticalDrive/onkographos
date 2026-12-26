# Homogeneous Medium Sampling

Also called: Homogeneous Volume Tracking, Tracking in Homogeneous Volumes

## Overview
Homogeneous Medium Sampling determines the distance to the next interaction (scattering or absorption) for a ray traversing a participating medium with uniform optical properties [S1, S5, S6, unofficial]. It solves the problem of estimating the integral form of the equation of transfer by stochastically selecting whether a ray interacts with the medium or exits to hit a surface, using the exponential distribution derived from Beer's law [S1, unofficial][S7]. It differs from its siblings by explicitly tracking the stochastic flight distance through the homogeneous medium to handle volume interactions and surface hits within the same traversal logic, whereas [Delta tracking](985-delta-tracking.md) uses a majorant for heterogeneous media and [Constant Distance Sampling](12250-constant-distance-sampling.md) uses fixed intervals [G].

## How it works
**Inputs:**
*   `ray`: A ray structure containing origin `o`, direction `d` (normalized), and maximum distance `tMax`.
*   `sigma_a`: Absorption coefficient (Spectrum or Vec3f).
*   `sigma_s`: Scattering coefficient (Spectrum or Vec3f).
*   `sigma_t`: Extinction coefficient, defined as $\sigma_t = \sigma_a + \sigma_s$ [S5, S6, unofficial].
*   `sampler`: A random number generator providing uniform samples in $[0, 1)$ [S7].
*   `arena`: Memory arena for allocating interaction objects [S7].

**Outputs:**
*   `mi`: A `MediumInteraction` object, initialized if a medium interaction is sampled, otherwise left invalid [S7].
*   `weight`: A Spectrum-valued weighting factor to update the path throughput [S7].

**Data Structures:**
*   `MediumInteraction`: Contains position `p`, incoming direction `wi`, time `time`, pointer to medium, and phase function `phase` [S7].
*   `IsValid()`: Returns true if `phase` is not null, indicating a valid medium interaction was sampled [S7].

**Steps:**
1.  **Spectral Channel Selection:** If the medium coefficients vary by wavelength (Spectrum), select a spectral channel $i$ uniformly from $n$ samples [S7].
    $$ i = \lfloor \text{sampler.Get1D()} \times n \rfloor $$
    Clamp $i$ to $[0, n-1]$ [S7].
2.  **Free Path Sampling:** Generate a uniform random number $u \in [0, 1)$ [S3][S5, unofficial]. Compute the collision-free distance $t_{sample}$ along the ray direction using the inverse CDF of the exponential distribution [S1, unofficial][S3, S7]:
    $$ t_{sample} = -\frac{\ln(1 - u)}{\sigma_t[i]} $$
    If the ray direction is not normalized, convert distance to ray parameter $t$:
    $$ t = \frac{t_{sample}}{\|d\|} $$
    [S6, unofficial][S7].
3.  **Boundary Check:** Determine if the interaction occurs within the ray's valid range [S7].
    $$ t_{clamped} = \min(t, t_{Max}) $$
    $$ \text{sampledMedium} = (t < t_{Max}) $$
    [S7].
    *   If `sampledMedium` is true, a medium interaction occurs at $p = \text{ray}(t)$ [S7].
    *   If `sampledMedium` is false, the ray exits the volume without scattering and hits the surface at $t_{Max}$ [S7].
4.  **Interaction Initialization:** If `sampledMedium` is true, initialize `mi` with the position, incoming direction $-d$, time, medium pointer, and a phase function (e.g., Henyey-Greenstein) [S7].
5.  **Transmittance Calculation:** Compute the beam transmittance from the ray origin to the interaction point (or surface) [S7]:
    $$ T_r = \exp(-\sigma_t \cdot t_{clamped} \cdot \|d\|) $$
    [S7].
6.  **PDF and Weight Calculation:** Compute the sampling density $p(t)$ [S7].
    *   If `sampledMedium` is true:
        $$ p(t) = \sigma_t[i] \cdot T_r $$
        The returned weight is:
        $$ \text{weight} = \frac{T_r \cdot \sigma_s[i]}{p(t)} = \frac{\sigma_s[i]}{\sigma_t[i]} $$
        [S7].
    *   If `sampledMedium` is false (surface hit):
        The probability of skipping the medium is $P(t \ge t_{Max}) = T_r$ [S3].
        The density is $p(t) = T_r$ [S7].
        The returned weight is:
        $$ \text{weight} = \frac{T_r}{p(t)} = 1 $$
        [S7].
    *   **Spectral Averaging:** If spectral sampling was used, the final PDF is the average of the densities across all channels $i=0 \dots n-1$ [S7]:
        $$ \text{pdf} = \frac{1}{n} \sum_{i=0}^{n-1} p_i(t) $$
        The weight is divided by this averaged PDF [S7].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SampleHomogeneousMedium(ray, sigma_a, sigma_s, sampler, arena):
    sigma_t = sigma_a + sigma_s
    n_channels = sigma_t.length() # Typically 3 for RGB
    
    # 1. Select spectral channel
    channel = min(int(sampler.Get1D() * n_channels), n_channels - 1)
    
    # 2. Sample free path distance
    u = sampler.Get1D()
    # Avoid log(0) by ensuring u is strictly less than 1, or handling max(1-u, epsilon)
    dist = -log(max(1.0 - u, 1e-8)) / sigma_t[channel]
    
    # Convert distance to ray parameter t
    # Assuming ray.d is normalized; if not, divide by length
    t = dist / length(ray.d)
    
    # 3. Boundary check
    t_clamped = min(t, ray.tMax)
    sampled_medium = (t < ray.tMax)
    
    mi = None
    if sampled_medium:
        # Initialize MediumInteraction
        pos = ray.o + ray.d * t_clamped
        mi = MediumInteraction(pos, -ray.d, ray.time, this, HenyeyGreenstein(g))
        
    # 4. Compute Transmittance
    # Use t_clamped for transmittance calculation to handle surface exit correctly
    tr = exp(-sigma_t * t_clamped)
    
    # 5. Compute PDF and Weight
    # Density for medium interaction: sigma_t * Tr
    # Density for surface interaction: Tr (probability of no interaction)
    density = []
    for i in range(n_channels):
        if sampled_medium:
            d_i = sigma_t[i] * tr[i]
        else:
            d_i = tr[i]
        density.append(d_i)
        
    pdf = sum(density) / n_channels
    
    if sampled_medium:
        weight = (tr * sigma_s) / pdf
    else:
        weight = tr / pdf
        
    return mi, weight
```

**Parameters:**
*   $\sigma_a, \sigma_s$: Constant absorption and scattering coefficients [S5, S6, unofficial].
*   $g$: Henyey-Greenstein asymmetry parameter, range $[-1, 1]$, default $0$ (isotropic) [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure $1-u$ is not exactly zero to avoid $\ln(0)$ [S4, unofficial].
*   **Surface Hit:** If $t \ge t_{Max}$, the method must return the surface interaction weight, not a medium interaction [S3, S7].
*   **Unnormalized Rays:** If the ray direction is not normalized, the distance $d$ must be converted to ray parameter $t$ by dividing by $\|d\|$ [S6, unofficial][S7].
*   **Shadow Rays:** Shadow rays scattering in the medium are counted as blocked, providing an unbiased estimate of transmittance [S8, unofficial].

## Subtopics

### [Free-path sampling](1844-free-path-sampling.md)
Explicitly tracks stochastic flight distance through homogeneous media to handle volume interactions and surface hits within the same traversal logic.

### [Majorant Iterator Ray Sampling](3075-majorant-iterator-ray-sampling.md)
Concrete implementation using stack-allocated iterators for heterogeneous regions, avoiding dynamic allocation overhead.

### [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md)
Generalizes homogeneous sampling by integrating spatially varying extinction coefficients along the ray.

### [Constant Distance Sampling](12250-constant-distance-sampling.md)
Advances light bundles in discrete steps of fixed length $\delta$, introducing deterministic bias for simplified traversal.

### [Homogeneous Emission + Absorption (Importance Sampling)](23693-homogeneous-emission-absorption-importance-sampling.md)
Estimates radiance from homogeneous media with emission by sampling interaction distances according to transmittance decay.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ray segment, assuming constant coefficient lookup [S1, S5, unofficial].
*   **Memory Complexity:** $O(1)$, no auxiliary data structures required beyond the interaction object [S7].
*   **Performance:** Highly efficient for homogeneous volumes. Convergence can be slow for high-order scattering media due to the large number of scattering events required before leaving objects [S2].
*   **Strengths:** Unbiased, exact sampling for homogeneous media, simple implementation [S5, unofficial][S7].
*   **Limitations:** Does not handle spatially varying density directly; requires [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md) or [Delta tracking](985-delta-tracking.md) for non-uniform media [G]. Highly anisotropic media ($g \approx 1$) yield noisy results due to high-frequency phase function sampling [S2].
*   **When to use:** Scenes with uniform fog, smoke, or haze where exact single/multiple scattering is required [S8, unofficial].
*   **When not to use:** Heterogeneous volumes or scenes with complex refractive boundaries where unidirectional path tracing is difficult [S2][S6, unofficial].

## Background
Homogeneous medium sampling originates from the fundamental application of Beer's Law in radiative transfer [S5, unofficial][S7]. It is a core component of Monte Carlo path tracing for participating media, as described in standard texts like *Physically Based Rendering* [S7]. The method was formalized in the context of volume rendering algorithms in the 1980s and 1990s, with implementations in modern renderers such as pbrt [S7] and various academic path tracers [S4, S6, S8, unofficial]. It is widely used in visual effects for simulating fog, smoke, and clouds [S8, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S3] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S4] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S5] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S6] PDF Volumetric Path Tracing, https://jugoodma.github.io/docs/740-paper.pdf, fetched 2026-10-27 (unofficial)
[S7] Light Transport II: Volume Rendering / Sampling Volume Scattering, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering.html, fetched 2026-10-28
[S8] Constant-density participating media (fog), https://github.com/adriendjn/mypbr/pull/4, fetched 2026-10-28 (unofficial)
