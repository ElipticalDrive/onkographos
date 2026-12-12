# Delta tracking

Also called: Null Collision Method, Null-scattering delta tracking, Delta Tracking with Null Collisions, Woodcock Tracking with Null Collisions, Null-scattering sampling

## Overview

Delta tracking is a Monte Carlo method for sampling the distance to the next interaction (scattering or absorption) in a heterogeneous participating medium [S7, S15, unofficial]. It solves the problem of unbiased free-path sampling in media where the extinction coefficient $\sigma_t(\mathbf{x})$ varies spatially, avoiding the numerical integration errors and bias inherent in deterministic ray marching [S18, S25]. Unlike ray marching, which discretizes the volume into fixed steps, delta tracking samples the continuous distribution exactly without grid constraints, treating the medium as if it were filled with fictitious "null" particles to homogenize the density to a constant upper bound (majorant) [S12][S19, unofficial]. This allows the use of closed-form exponential sampling for step sizes, with the actual interaction type determined probabilistically at each tentative collision [S12, S25].

## How it works

**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, direction $\mathbf{d}$ (normalized), interval $[t_{min}, t_{max}]$ within the medium bounds, and a volume data structure capable of evaluating the local extinction coefficient $\sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x})$ at any point $\mathbf{x}$ [S10, unofficial][S18].
*   **Output:** The distance $t$ to the next real interaction (scattering or absorption), or $t_{max}$ if the ray exits the volume without interaction [S7, unofficial][S18].

**Data Structures:**
*   **Majorant Coefficient ($\bar{\sigma}_t$):** A constant scalar value such that $\bar{\sigma}_t \ge \sigma_t(\mathbf{x})$ for all $\mathbf{x}$ along the ray [S15, unofficial][S25]. This is typically precomputed as the maximum extinction coefficient in the volume or a local region [S19, unofficial].
*   **Inverse Majorant ($\bar{\sigma}_t^{-1}$):** The reciprocal of the majorant, used to scale the exponential sampling [S13, unofficial].

**Parameters:**
*   **$\bar{\sigma}_t$:** The majorant extinction coefficient. Typical values depend on the volume; for normalized density $[0,1]$, it is often the sum of the maximum absorption and scattering coefficients [S7, S13, unofficial].
*   **Random Numbers:** Uniform random variables $\xi, \zeta \sim U[0, 1]$ [S9].

**Algorithm Steps:**

1.  **Initialize:** Set current distance $t = t_{min}$ [S18].
2.  **Sample Step:** Generate a uniform random number $\zeta \sim U[0, 1]$ [S7, S15, unofficial][S18]. Calculate the tentative step size $dt$ using the inverse CDF of the exponential distribution defined by the majorant:
    $$ dt = -\frac{\ln(1 - \zeta)}{\bar{\sigma}_t} $$
3.  **Advance:** Update the current position: $t \leftarrow t + dt$ [S2, book][S18].
4.  **Boundary Check:** If $t \ge t_{max}$, the ray has exited the volume without a collision. Return $t_{max}$ [S7, unofficial][S18].
5.  **Evaluate Density:** Evaluate the local extinction coefficient $\sigma_t(\mathbf{x})$ at the candidate position $\mathbf{x} = \mathbf{o} + t\mathbf{d}$ [S15, unofficial].
    *   *Pitfall:* If the evaluation returns NaN (e.g., out-of-bounds access), skip this step and continue to the next iteration to avoid incorrect shading [S2, book].
6.  **Acceptance Test:** Generate a second uniform random number $\xi \sim U[0, 1]$ [S9][S15, unofficial]. Calculate the acceptance probability:
    $$ p_{accept} = \frac{\sigma_t(\mathbf{x})}{\bar{\sigma}_t} $$
    *   If $\xi < p_{accept}$, the collision is **real** [S9][S15, unofficial]. Return $t$ as the distance to the next interaction.
    *   If $\xi \ge p_{accept}$, the collision is a **null collision** (fictitious) [S9][S15, unofficial]. The ray continues straight without scattering or absorbing [S8, unofficial][S19, unofficial]. Repeat from Step 2.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def delta_tracking(ray_origin, ray_direction, t_min, t_max, majorant_sigma_t, evaluate_extinction):
    """
    Samples the distance to the next real interaction in a heterogeneous volume.
    
    Args:
        ray_origin (vec3): Origin of the ray.
        ray_direction (vec3): Normalized direction of the ray.
        t_min (float): Start distance of the interval.
        t_max (float): End distance of the interval.
        majorant_sigma_t (float): Constant upper bound on extinction coefficient.
        evaluate_extinction (func): Function that returns sigma_t(x) at position x.
        
    Returns:
        float: Distance to the next real interaction, or t_max if none found.
    """
    t = t_min
    
    while True:
        # 1. Sample step size from exponential distribution with majorant
        zeta = random.random()
        dt = -math.log(1.0 - zeta) / majorant_sigma_t
        t += dt
        
        # 2. Check boundary
        if t >= t_max:
            return t_max
            
        # 3. Evaluate local extinction at candidate position
        pos = ray_origin + ray_direction * t
        sigma_t_local = evaluate_extinction(pos)
        
        # Handle NaN from out-of-bounds or invalid data
        if math.isnan(sigma_t_local):
            continue
            
        # 4. Acceptance/Rejection test
        xi = random.random()
        acceptance_prob = sigma_t_local / majorant_sigma_t
        
        if xi < acceptance_prob:
            # Real collision
            return t
        else:
            # Null collision: continue tracking
            pass
```

**Edge Cases and Pitfalls:**
*   **Majorant Tightness:** If $\bar{\sigma}_t$ is much larger than the typical $\sigma_t(\mathbf{x})$, the acceptance probability $p_{accept}$ becomes small, leading to many null collisions and high computational cost [S14, unofficial][S15, unofficial]. Minimizing $p_{\text{null}}$ corresponds to minimizing $\mu_{\text{max}}$ [S1, book].
*   **Loose Bounds:** If $\sigma_t(\mathbf{x}) > \bar{\sigma}_t$ at any point, $p_{accept} > 1$, breaking the logic. The majorant must be a strict upper bound [S7, unofficial][S25].
*   **Empty Spaces:** In volumes with large empty regions, a global majorant leads to inefficiency. Subdividing the volume into regions with local majorants reduces null collisions but introduces overhead from ray splitting at boundaries [S1, book][S14, unofficial].

## Subtopics

### [Ratio Tracking with Null Scattering](1044-ratio-tracking-with-null-scattering.md)
Ratio tracking is a Monte Carlo method for estimating transmittance in participating media that avoids the high variance of binary visibility estimators by accumulating a continuous product of null-scattering ratios. Unlike standard delta tracking, which terminates paths upon real scattering or absorption events, ratio tracking continues sampling along the ray using a majorant extinction, updating the transmittance estimate at every step based on the ratio of null to total extinction. This method is primarily used to estimate the uncollided radiance term in light transport, serving as a variance-reduced alternative to Russian roulette-based binary transmittance checks.

### [Woodcock Tracking with Variable Majorants](1084-woodcock-tracking-with-variable-majorants.md)
Woodcock Tracking with Variable Majorants is a Monte Carlo method for simulating light transport in participating media that reduces the variance and computational cost of standard Delta Tracking by using spatially varying upper bounds on the extinction coefficient. While standard Delta Tracking uses a single global majorant, this method subdivides the volume into regions (such as coarse grid macrocells) to compute tighter local majorants, thereby significantly reducing the number of null collisions in sparse or heterogeneous areas. It builds on [Delta tracking](985-delta-tracking.md) by optimizing the homogenization step, addressing the inefficiency of uniform majorants in volumes with large empty spaces.

### [Delta Tracking (Uniform Majorant)](1539-delta-tracking-uniform-majorant.md)
Delta Tracking (Uniform Majorant) is a simplified Monte Carlo tracking method that assumes a uniform majorant density and total extinction coefficient of 1.0. It samples the distance to the next interaction directly using the inverse CDF of the exponential distribution, avoiding local extinction evaluations but becoming inefficient when the majorant significantly exceeds the actual extinction in heterogeneous media.

### [Null Interactions Shift](1836-null-interactions-shift.md)
Null Interactions Shift is a bijective transformation method used in volumetric multi-view rendering to map medium interaction depths sampled on a base viewing segment to valid, corresponding depths on a target viewing segment. It solves the problem of reusing Monte Carlo samples across different camera viewpoints by ensuring that shifted interactions remain within the medium, thereby maintaining a well-defined probability density function (pdf). Unlike simpler random number replay techniques which may place interactions outside the medium, this method uses the majorant optical depth to guarantee validity. It builds on [Delta tracking](985-delta-tracking.md) by providing the specific mapping mechanism required when shifting prefixes between cameras.

### [Volume Path Tracing with Delta/Ratio Tracking](4982-volume-path-tracing-with-delta-ratio-tracking.md)
A path tracing method for volumetric rendering implemented in WGSL that uses delta tracking (Woodcock tracking) to sample scattering events and ratio tracking for transmittance estimation. It renders a 3D volume texture using ray-box intersection and Monte Carlo integration. It differs from standard path tracing by explicitly separating the sampling of scattering events (via rejection sampling in delta tracking) from the estimation of transmittance (via ratio tracking), allowing for distinct handling of emission and absorption in heterogeneous media.

### [Weighted Delta Tracking](9238-weighted-delta-tracking.md)
Weighted Delta Tracking is a Monte Carlo free-path sampling method that estimates radiance by allowing the sampling coefficient $\bar{\mu}(\mathbf{x})$ to be smaller than the true extinction coefficient $\mu_t(\mathbf{x})$. Unlike standard Delta Tracking, which requires a majorant to ensure unbiasedness through rejection sampling, Weighted Delta Tracking compensates for the "stretching" of the free-path probability density function (PDF) by assigning statistical weights to samples. This allows for more flexible sampling strategies and reduced average null collisions, at the cost of increased variance due to noisy weights. It is a generalization that encompasses Free-Path-Sampling Residual Ratio Tracking as a special case.

### [Delta Tracking with Volume State Changes](11135-delta-tracking-with-volume-state-changes.md)
This method extends standard delta tracking to handle scenarios where the volume density field changes between rendering iterations, such as during inverse rendering or optimization loops where path vertices are reused. It maintains unbiased sampling when the underlying medium properties evolve by requiring the majorant extinction coefficient to bound the density of both the previous (old) and current (new) volume states simultaneously.

### [Pink Noise Transmittance via Ensemble Averaging](14541-pink-noise-transmittance-via-ensemble-averaging.md)
This method computes the macroscopic transmittance of participating media characterized by 1/f (pink) fractal noise by interpreting the non-exponential transmittance as an ensemble average of random homogeneous realizations. It builds on [Delta tracking](985-delta-tracking.md) and differs from [Ratio Tracking with Null Interactions](1044-ratio-tracking-with-null-interactions.md) and [Woodcock Tracking with Variable Majorants](1084-woodcock-tracking-with-variable-majorants.md) by explicitly exploiting the scale-invariant property of pink noise to enable unbiased delta tracking for non-exponential media.

### Refractive Delta Tracking
A modification of the Delta Tracking algorithm to account for spatially varying Index of Refraction (IOR) by replacing the null interaction's directional constraint with a refraction function [S26]. The null interaction's directional component is defined as $H(\omega_0, x, \omega_i) = \{1 \text{ if } \omega_i = \text{refract}(\omega_0, \eta, n(x)) \text{ else } 0\}$, where $\omega_0$ is the incident direction, $\omega_i$ is the incoming direction for the null event, $\eta$ is the ratio of incident over outgoing IOR, and $n(x)$ is the normal of the refractive isosurface [S26]. The majorant coefficient $\bar{\mu}$ bounds the medium extinction for distance sampling, and $\eta(x)$ varies spatially [S26].

## Operating characteristics

**Time and Memory Complexity:**
*   **Time:** The expected number of steps (null collisions) per real interaction is proportional to the ratio $\bar{\sigma}_t / \sigma_t(\mathbf{x})$ [S14, unofficial]. In the worst case (large empty spaces), this can be very high, leading to $O(N)$ evaluations where $N$ is the number of null collisions [S15, unofficial].
*   **Memory:** The method requires storing the majorant coefficient and the volume data structure for density evaluation. Memory usage depends on the volume representation (e.g., 9.6 GB for 51 million particles in HACC dataset) [S2, book].

**Measured Performance:**
*   On the HACC dataset (51 million particles), delta tracking achieved 1.44 MR/s for path tracing and 6.0 MR/s for ray casting, compared to 2.85 MR/s and 11.4 MR/s for structured volumes, respectively [S2, book].
*   Rendering a cloud with delta tracking and Next Event Estimation (10 samples per pixel) took 248 seconds [S15, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Unbiased result [S19, unofficial][S25]; handles arbitrary heterogeneous media without grid constraints [G]; avoids numerical integration errors of ray marching [S18]; efficient for sparse volumes when combined with spatial acceleration structures (e.g., BVH, OpenVDB) [S1, book][S2, book].
*   **Limitations:** High variance and computational cost in volumes with large empty spaces if a loose global majorant is used [S15, unofficial]; sensitive to the "spikiness" of the density [S14, unofficial]; requires expensive memory accesses to evaluate extinction coefficients at every tentative collision [S5].

**When to Use:**
*   Use for unbiased volumetric path tracing in heterogeneous media, especially when combined with variance reduction techniques like variable majorants or ratio tracking [S1, book][S4].
*   Avoid when real-time performance is critical and the volume is dense with high extinction, as the number of null collisions may be prohibitive [S15, unofficial].

## Background

Delta tracking, also known as Woodcock tracking, originated in neutron transport in the 1960s [S14, unofficial]. It was introduced by Woodcock et al. [1965] as a method for simulating particle transport in heterogeneous media [S6][S14, unofficial]. The method was later generalized to arbitrary null-collision coefficients by Galtier et al. [S4]. In computer graphics, it has been widely adopted for unbiased volume rendering, particularly in path tracing frameworks, due to its ability to handle complex, spatially varying density fields without the bias of discrete ray marching [S1, book][S18]. It is a core component of modern volumetric path tracers, often combined with ratio tracking for transmittance estimation [S1, book][S4].

## Sources

[S1] Efficient Unbiased Volume Path Tracing on the GPU, https://doi.org/10.1007/978-1-4842-7185-8_43, fetched 2026-10-24 (book)
[S2] Path Tracing RBF Particle Volumes, https://link.springer.com/chapter/10.1007/978-1-4842-7185-8_44, fetched 2026-10-25 (book)
[S4] Combined volume and surface rendering with global illumination caching, https://doi.org/10.1007/s00371-023-02932-9, fetched 2026-10-26
[S5] Real-Time Denoising of Volumetric Path Tracing for Direct Volume Rendering, https://doi.org/10.1109/tvcg.2020.3037680, fetched 2026-10-26
[S6] Real-time interactive platform-agnostic volumetric path tracing in webGL 2.0, https://doi.org/10.1145/3208806.3208814, fetched 2026-10-28
[S7] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S8] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S9] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S10] shamanDevel/fV-SRN, https://github.com/shamanDevel/fV-SRN, fetched 2026-10-26 (unofficial)
[S12] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S13] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S14] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
[S15] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S18] Light Transport II: Volume Rendering / Sampling Volume Scattering, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering.html, fetched 2026-10-28
[S19] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S25] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
[S26] Can You See the Heat? A Null-Scattering Approach for Refractive Volume Rendering, https://doi.org/10.1145/3587421.3595427, fetched 2026-11-01
