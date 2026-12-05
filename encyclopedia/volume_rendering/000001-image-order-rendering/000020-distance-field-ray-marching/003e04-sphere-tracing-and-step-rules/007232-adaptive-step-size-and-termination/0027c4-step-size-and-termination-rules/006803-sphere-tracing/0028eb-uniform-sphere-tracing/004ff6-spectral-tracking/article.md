# Spectral Tracking

Also called: Single-Distribution Spectral Tracking, Vectorized Weighted Delta Tracking

## Overview
Spectral Tracking is a volumetric rendering technique that efficiently handles spectrally varying optical properties by invoking the collision tracker only once for all wavelengths, using a single majorant density to drive the sampling process [S3]. Unlike naive delta tracking which handles each wavelength separately or uses independent majorants, Spectral Tracking computes a spectrally resolved collision weight at each collision to counteract the discrepancy between the single sampling distribution and the true per-wavelength free-path distribution [S3]. This reduces the number of tracker invocations and leverages vectorized operations for RGB channels [S1, unofficial][S3].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume Scene Definition (`vsdf`) containing density volume, emission volume, and scattering albedo (`scatter`); input `ray` (origin `o`, direction `d`); maximum path distance `max_distance`; random number generator state `rng` [S2, unofficial].
*   **Output:** A pair containing the accumulated `path_length` and a spectral contribution vector (throughput/transmittance) `f` or `tr` [S2, unofficial].

**Data Structures:**
*   `vec3f`: A 3-component vector representing RGB spectral channels [S2, unofficial].
*   `wD`: A spectral weight vector of size $N_\lambda$ (typically 3 for RGB), initialized to ones [S3].
*   `sigma_t`, `sigma_s`, `sigma_a`, `sigma_n`: Spectral vectors for total extinction, scattering, absorption, and null (non-interaction) coefficients [S2, unofficial].

**Parameters:**
*   `majorant_density`: The bounding majorant for the total extinction coefficient across all wavelengths and space. Set to `density_vol->max_voxel * object->density_mult` [S1, unofficial][S2, unofficial].
*   `imax_density`: The inverse of the majorant density ($1 / \text{majorant\_density}$) [S2, unofficial].
*   `scatter`: The scattering albedo (ratio of scattering to total extinction), defined as a constant scalar per the `vsdf` [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Extract `object`, `density_vol`, `emission_vol`, and `scatter` from `vsdf` [S2, unofficial]. Compute `max_density = density_vol->max_voxel * object->density_mult` [S2, unofficial]. Set `majorant_density = max_density` [S2, unofficial]. Set `imax_density = 1.0f / majorant_density` [S2, unofficial]. Initialize `path_length = 0.0f` [S1, unofficial][S2, unofficial]. Initialize throughput/transmittance vectors: `tr = vec3f(1.0)` and `f = vec3f(1.0)` [S1, unofficial][S2, unofficial]. Compute scattering majorant weight: `sigma_s = scatter * majorant_density` and `Ps = sigma_s * imax_density` [S2, unofficial]. Initialize spectral weight vector: `wD = (1, 1, 1)` [S3].
2.  **Loop (Ray Marching):**
    *   **Sample Distance:** Sample a tentative distance $t$ using a uniform random number $\zeta \in [0, 1)$:
        $$ t = -\frac{\ln(1 - \zeta)}{\text{majorant\_density}} $$
        [S2, unofficial][S3]
    *   **Update Position:** Update `path_length` and current position:
        $$ \text{path\_length} \leftarrow \text{path\_length} + t $$
        $$ \text{current\_pos} = \text{ray}.o + \text{path\_length} \times \text{ray}.d $$
        [S2, unofficial][S3]
    *   **Termination Check:** If `path_length >= max_distance`, break the loop and return `{max_distance, f}` [S1, unofficial][S2, unofficial].
    *   **Evaluate Coefficients:** Evaluate the total extinction coefficient at `current_pos`:
        $$ \sigma_t = \text{vec3f}(\text{eval\_vpt\_density}(vsdf, \text{current\_pos})) $$
        [S2, unofficial]
    *   **Compute Null Coefficient:**
        $$ \sigma_n = \text{majorant\_density} - \sigma_t $$
        [S2, unofficial]
    *   **Compute Absorption Coefficient:**
        $$ \sigma_a = \sigma_t - \sigma_s $$
        [S2, unofficial]
    *   **Compute Probabilities:**
        $$ P_t = \sigma_t \times \text{imax\_density} $$
        $$ P_n = \sigma_n \times \text{imax\_density} $$
        $$ P_a = 1.0 - P_s - P_n $$
        [S2, unofficial]
    *   **Update Transmittance:** Update transmittance immediately:
        $$ tr \leftarrow tr \times \exp(-\sigma_t \times t) $$
        [S2, unofficial]
    *   **Event Selection:** Generate a random number $\xi \in [0, 1)$ [S2, unofficial].
        *   **Absorption:** If $\xi < P_a$:
            *   Compute contribution weight:
                $$ \text{contrib} = \frac{\sigma_a}{\text{majorant\_density} \times P_a} $$
            *   Normalize contribution:
                $$ \text{contrib} \leftarrow \frac{\text{contrib}}{\max(\text{contrib})} $$
            *   Set event type to `EVENT_ABSORB` and density to $\sigma_t$ [S2, unofficial].
            *   Return `{path_length, tr * contrib}` [S2, unofficial].
        *   **Scattering:** Else if $\xi < P_a + P_t$:
            *   Compute contribution weight:
                $$ \text{contrib} = \frac{\sigma_s}{\text{majorant\_density} \times P_s} $$
            *   Normalize contribution:
                $$ \text{contrib} \leftarrow \frac{\text{contrib}}{\max(\text{contrib})} $$
            *   Set event type to `EVENT_SCATTER` and density to $\sigma_t$ [S2, unofficial].
            *   Return `{path_length, tr * contrib}` [S2, unofficial].
        *   **Null Collision:** Else:
            *   Update spectral weight vector:
                $$ w_D \leftarrow w_D \times \frac{\sigma_n}{\text{majorant\_density} \times P_n} $$
                [S3]
            *   Update throughput:
                $$ f \leftarrow f \times \frac{\sigma_n}{\max(\sigma_n)} $$
                [S2, unofficial]
            *   Continue loop.
3.  **Final Return:** If the loop completes due to `max_distance`, return `{max_distance, f}` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eval_spectral_tracking(vsdf, max_distance, rng, ray):
    object = vsdf.object
    density_vol = object.density_vol
    scatter = vsdf.scatter
    max_density = density_vol.max_voxel * object.density_mult
    majorant_density = max_density
    imax_density = 1.0 / majorant_density
    path_length = 0.0
    tr = vec3f(1.0)
    f = vec3f(1.0)
    sigma_s = scatter * majorant_density
    Ps = sigma_s * imax_density
    wD = vec3f(1.0)

    while True:
        t = -math.log(1.0 - rng.rand()) / majorant_density
        path_length += t
        if path_length >= max_distance:
            break
        current_pos = ray.o + path_length * ray.d
        sigma_t = vec3f(eval_vpt_density(vsdf, current_pos))
        sigma_n = majorant_density - sigma_t
        sigma_a = sigma_t - sigma_s
        Pt = sigma_t * imax_density
        Pn = sigma_n * imax_density
        Pa = 1.0 - Ps - Pn
        tr *= math.exp(-sigma_t * t)
        xi = rng.rand()
        if max(Pa) > xi:
            contrib = sigma_a / (majorant_density * Pa)
            contrib /= max(contrib)
            vsdf.event = EVENT_ABSORB
            vsdf.density = sigma_t
            return path_length, tr * contrib
        elif max(Pt) > xi:
            contrib = sigma_s / (majorant_density * Ps)
            contrib /= max(contrib)
            vsdf.event = EVENT_SCATTER
            vsdf.density = sigma_t
            return path_length, tr * contrib
        else:
            wD *= sigma_n / (majorant_density * Pn)
            f *= sigma_n / max(sigma_n)
    return max_distance, f
```

**Edge Cases and Pitfalls:**
*   **Variance Growth:** The spectral weight $w_D$ can deviate from 1. If multiple collisions occur where the local weight is large, the path throughput may grow geometrically, increasing variance [S3]. Incorporating path history into collision probabilities can suppress this [S3].
*   **Majorant Tightness:** The majorant density should bound the maximum $\mu_t(x, \lambda)$ across all wavelengths to keep variance low. A loose majorant increases the probability of null collisions, reducing efficiency [S3].
*   **Implementation Errors:** Incorrect handling of the normalization of contributions or the order of probability checks can lead to incorrect results, such as overly dark or bright volumes [S2, unofficial].

## Subtopics

### [Unidirectional Spectral Tracking](14101-unidirectional-spectral-tracking.md)
Unidirectional Spectral Tracking is a spectral volume rendering technique that samples absorption, scattering, and null events using a majorant density to drive the sampling process, returning the path length and spectral contribution while handling Russian roulette implicitly via event selection. It differs from standard Spectral Tracking by focusing on unidirectional path tracing contexts, often integrated with Next Event Estimation (NEE) for thin media.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of collisions along the ray [G]. The number of collisions is determined by the majorant density and the optical thickness of the medium [G].
*   **Memory Complexity:** $O(1)$ per ray, as it only stores current position, throughput, and spectral weights [G].
*   **Performance:** In the translucent dragon scene, Spectral Tracking reduced the Light Transport Unit Variance (LTUV) by $2.70\times$ over standard Delta Tracking and reduced total render time by $22\%$ when combined with Decomposition Tracking [S3]. The decrease in render time is attributed to different path distributions and lower throughputs allowing Russian roulette to terminate paths earlier [S3].
*   **Strengths:** Efficiently handles spectrally varying media with a single tracker invocation. Reduces color noise compared to independent per-channel tracking [S4].
*   **Limitations:** Still prone to color noise if the majorant of a specific channel is under-sampled, though this is bounded by the number of techniques in MIS variants [S4]. Performance depends on the tightness of the majorant bound [S3].

## Background
Spectral Tracking was introduced by Kutz et al. as part of the "Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes" paper [S3]. It was implemented in Yocto/GL by RickyMexx as `eval_spectral_tracking` to compare differences between Delta Tracking and Spectral MIS [S1, unofficial]. The method addresses the inefficiency of handling spectrally resolved collision coefficients separately for each wavelength [S3].

## Sources
[S1] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S2] Regarding spectral tracking code wrong (eval_spectral_tracking), https://github.com/RickyMexx/yocto-gl-vpt/issues/4, fetched 2026-10-28 (unofficial)
[S3] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
[S4] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
