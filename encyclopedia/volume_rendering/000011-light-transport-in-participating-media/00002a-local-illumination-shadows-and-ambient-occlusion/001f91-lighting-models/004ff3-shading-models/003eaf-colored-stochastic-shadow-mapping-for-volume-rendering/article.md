# Colored Stochastic Shadow Mapping for Volume Rendering

Also called: CSSM for DVR, Colored Stochastic Shadow Mapping (CSSM), Colored Stochastic Shadow Mapping (CSSM) for Direct Volume Rendering, Stochastic Shadow Mapping for Volume Rendering

## Overview
Colored Stochastic Shadow Mapping (CSSM) is a two-step rendering technique for Direct Volume Rendering (DVR) that generates colored, translucent shadows using stochastic sampling [S1]. Unlike traditional shadow maps that produce binary, opaque shadows, CSSM allows translucent objects to cast partial shadows with accurate color information by adapting probabilistic photon traversal events to volumetric data [S1]. It sets itself apart from Deep Shadow Maps (DSM) by using significantly less texture memory (storing one depth value per color channel instead of piecewise linear control points) while producing higher-quality, softer colored shadows [S1].

## How it works
CSSM operates in two distinct phases: CSSM Generation (building the shadow map) and DVR Rendering (compositing the volume with shadow factors) [S1].

### Inputs and Outputs
*   **Inputs:** Volumetric dataset with opacity $\alpha$ and transmission properties $t_{\lambda}$ [S1]. Single point light source position [S1]. Camera view parameters [G]. CSSM texture resolution (e.g., $1024^2$, $2048^2$, $4096^2$) [S1]. Number of offset queries $m$ (typical values: 7, 13, or 21) [S1].
*   **Outputs:** CSSM texture storing three depth accumulators $(c_R, c_G, c_B)$ per fragment [S1]. Final rendered image with colored shadows [S1].

### Data Structures
*   **CSSM Texture:** An RGB color texture where each fragment stores three depth values $(c_R, c_G, c_B)$ initialized to 1.0 [S1].
*   **Offsets:** A predefined set of 2D spatial offsets $\Delta_j$ used during the rendering phase to query neighboring CSSM fragments [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_cssm(volume_data, light_position, cssm_texture, cssm_resolution):
    # Step 1: Iterate over all fragments of the CSSM texture
    for fragment in cssm_texture:
        # Step 2: Initialize depth accumulators for RGB channels
        cR, cG, cB = 1.0, 1.0, 1.0
        # Step 3: Cast and discretize a ray from the light source through the current fragment [Not given in the sources]
        segments = [] # Discretized ray segments from light to volume bounds
        # Step 4: Iterate through each segment i of the discretized ray from i = 1 to n
        for i, segment in enumerate(segments, 1):
            # Step 5: Compute the depth zi of segment i, normalized to the range [0,1]
            zi = segment.depth_normalized
            # Step 6: Generate a random number ri uniformly distributed in [0,1]
            ri = random.uniform(0.0, 1.0)
            # Step 7: For each wavelength lambda in {R, G, B}
            for channel in ['R', 'G', 'B']:
                alpha_i = volume_data.opacity(segment)
                t_i_lambda = volume_data.transmission_probability(segment, channel)
                rho_i_lambda = alpha_i * (1.0 - t_i_lambda)
                # Step 8: If the computed probability exceeds the random threshold, update the depth accumulator
                if rho_i_lambda > ri:
                    if channel == 'R': cR = min(cR, zi)
                    elif channel == 'G': cG = min(cG, zi)
                    elif channel == 'B': cB = min(cB, zi)
            # Step 9: Terminate the segment loop early if all color accumulators are smaller than 1
            if cR < 1.0 and cG < 1.0 and cB < 1.0:
                break
        # Step 10: Store the final accumulated depths in the CSSM fragment
        fragment.color = (cR, cG, cB)

def render_dvr_with_cssm(volume_data, cssm_texture, offsets, m):
    # Step 11: Iterate through all samples of the DVR approach
    for sample in volume_data.samples:
        # Step 12: Initialize shadow factors for RGB channels
        lR, lG, lB = 0.0, 0.0, 0.0
        # Step 13: Compute the sample position (sx, sy, sz) in the light coordinate system [Not given in the sources]
        sx, sy, sz = project_to_light_space(sample.position, light_position, camera)
        # Step 14: Iterate through m offset queries, for j = 1 to m
        for j in range(1, m + 1):
            delta = offsets[j - 1]
            # Step 15: Read the CSSM entries (cR, cG, cB) from the fragment located at (sx, sy) + delta
            cR_j, cG_j, cB_j = cssm_texture.sample(sx + delta.x, sy + delta.y)
            # Step 16: For each wavelength lambda, check if sample is in shadow and accumulate
            if cR_j > sz: lR += 1.0 / m
            if cG_j > sz: lG += 1.0 / m
            if cB_j > sz: lB += 1.0 / m
        # Step 17: Use shadow factors (lR, lG, lB) for illuminating sample
        sample.color *= (lR, lG, lB)
```

### Formulas
*   **Probability of non-transmission ($p_{i,\lambda}$):** The probability that a photon of wavelength $\lambda$ is not transmitted through the $i$-th volume segment is calculated as [S1]:
    $$ p_{i,\lambda} = \alpha_i \cdot (1 - t_{i,\lambda}) $$
    Where $\alpha_i$ is the opacity of the volume in segment $i$ [S1], and $t_{i,\lambda}$ is the conditional probability that the photon is transmitted given it interacts with the volume in segment $i$ [S1]. The derivation follows $p_{i,\lambda} = 1 - ((1 - \alpha_i) + \alpha_i \cdot t_{i,\lambda}) = \alpha_i \cdot (1 - t_{i,\lambda})$ [S1].
*   **Shadow Factor ($l_\lambda$):** The shadow factor for a color channel is the average of $m$ binary tests [S1]:
    $$ l_\lambda = \frac{1}{m} \sum_{j=1}^{m} \mathbb{I}(c_{\lambda,j} > s_z) $$
    Where $c_{\lambda,j}$ is the CSSM depth value for channel $\lambda$ at offset $j$ [S1], $s_z$ is the sample's depth in light space [S1], and $\mathbb{I}(\cdot)$ is the indicator function returning 1 if true and 0 otherwise [G].

### Parameters
*   **$\alpha_i$ (Opacity):** Derived from the volume's transfer function or data values [S1].
*   **$t_{i,\lambda}$ (Conditional Transmission):** Depends on the color properties of the volume in segment $i$ [S1].
*   **$m$ (Number of Offsets):** The number of offset queries used for denoising and averaging [S1]. Typical values are 7 (pleasing results with no noticeable noise), 13 (used in experiments), or 21 (softer shadows) [S1].
*   **$\Delta_j$ (Offsets):** Spatial offsets applied to CSSM lookup coordinates [S1]. Example set for $m=13$: $\{(0,0), (\pm3,\pm3), (\pm4,0), (0,\pm4), (\pm7,0), (0,\pm7)\}$ [S1].
*   **CSSM Resolution:** The resolution of the shadow map texture [S1]. Tested resolutions include $1024^2$, $2048^2$, and $4096^2$ [S1]. Higher resolution improves shadow detail but increases memory usage [S1].

### Edge Cases and Pitfalls
*   **Noise:** Stochastic generation introduces noise in the shadows [S1]. This is mitigated by averaging over multiple CSSM lookups with offsets [S1]. Complex scenes may require more offsets ($m$) to achieve pleasing results without noise [S1].
*   **Blurring:** Increasing $m$ softens shadows but increases computation time and causes blurring [S1].
*   **Single Light Source:** The method is limited to a single point light source [S1]. Additional light sources require additional shadow maps, which is a general limitation of shadow mapping approaches [S1].
*   **Translucency Handling:** Traditional Shadow Maps (TSM) use a threshold at opacity 0.5, leading to dark, incorrect shadows in the interior of translucent objects [S1]. CSSM handles this correctly by storing partial depths [S1].

## Operating characteristics
*   **Time Complexity:** CSSM generation time scales with shadow map resolution, but the rendering step performance is unaffected by shadow map resolution, depending instead on frame buffer resolution [S1]. Rendering time increases with the number of offsets $m$ due to additional texture fetches [S1]. For a $1024^2$ resolution, CSSM rendering time was measured at 4.9 ms, compared to 3.2 ms for Traditional Shadow Mapping (TSM) and 3.3 ms for Deep Shadow Mapping (DSM) [S1].
*   **Memory Complexity:** CSSM uses significantly less memory than Deep Shadow Maps (DSM) [S1]. CSSM stores one color buffer (3 values per fragment), while DSM with 3 nodes per channel stores 12 values per fragment (4x storage) [S1]. DSM memory scales linearly with the number of nodes, whereas CSSM memory is constant regardless of the offset count $m$ [S1].
*   **Strengths:** Produces higher-quality, softer, and colored shadows for translucent objects [S1]. Uses less texture memory than DSM [S1]. Compatible with mixed scenes containing both volume and surface renderings [S1].
*   **Limitations:** Limited to a single point light source [S1]. Stochastic noise requires averaging, which increases computation [S1]. Blurring increases with more offsets [S1].
*   **When to Use:** When colored, translucent shadows are required for DVR and memory is a constraint compared to DSM [S1]. Suitable for interactive applications where slightly higher rendering time is acceptable for quality gains [S1].
*   **When Not to Use:** When multiple light sources are needed, as each requires a separate shadow map [S1]. Traditional Shadow Mapping (TSM) is faster but cannot handle translucency [S1].

## Background
*   **Origin:** CSSM was proposed as an alternative to Deep Shadow Maps for Direct Volume Rendering [S1]. It adapts the CSSM concept, originally developed for surface rendering, to volumetric data [S1].
*   **History:** The method was implemented and tested within the Voreen framework, a GPU-based ray casting volume renderer [S1]. It was tested on synthetic datasets (e.g., Test Spheres) and real-world medical data (e.g., Walnut CT dataset) [S1].
*   **Usage:** Implemented in the Voreen framework [S1]. It is compatible with mixed scenes containing both volume and surface renderings; the CSSM can be generated for surfaces first, and then DVR can append to the same buffer without clearing [S1].

## Sources
[S1] Colored Stochastic Shadow Mapping for Direct Volume Rendering, https://doi.org/10.2312/eurovisshort.20181072, fetched 2026-10-26
