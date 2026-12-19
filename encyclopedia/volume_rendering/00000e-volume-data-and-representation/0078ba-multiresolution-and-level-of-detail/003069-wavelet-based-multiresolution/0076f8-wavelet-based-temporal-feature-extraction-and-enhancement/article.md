# Wavelet-based Temporal Feature Extraction and Enhancement

Also called: Multiscale time-feature enhancement, Time-feature extraction and enhancement, Wavelet-based temporal feature extraction

## Overview
This method is a compression-domain rendering technique for time-resolved volume data that uses wavelet multiresolution analysis to detect temporal singularities, retain time-varying structures, and suppress static regions to reduce memory usage and enhance feature visualization [S1]. It sets itself apart from standard spatial compression by explicitly analyzing the temporal evolution of wavelet coefficients to distinguish between static background and dynamic foreground, allowing for selective reconstruction based on temporal irregularity [S1].

## How it works
**Inputs:** A sequence of $T$ volume datasets, each of spatial dimensions $W \times H \times D$ (e.g., $64 \times 128^3$ or $128 \times 64^3$) [S1].
**Outputs:** A set of reconstructed volumes for each time step, where static regions are suppressed or blurred, and time-varying structures are enhanced [S1].

**Data Structures:**
The method operates on the temporal signal $f(t)$ at each spatial voxel $(x, y, z)$ [S1].
1.  **Scaling Coefficients ($c_{M,x,y,z}$):** Coarse approximation of the temporal signal at the coarsest level $M$ [S1].
2.  **Detail Coefficients ($d_{m,x,y,z}$):** Detail coefficients at scale $m$ ($m_0 \le m \le M$) [S1].
3.  **Lipschitz Regularity Map ($\alpha_{x,y,z}$):** A scalar value per voxel representing local temporal smoothness, derived from the decay rate of detail coefficients across scales [S1].

**Algorithm Steps:**

1.  **Preprocessing (Boundary Handling):**
    For each spatial voxel $(x, y, z)$, extract the temporal signal $f(t)$ of length $T$ [S1]. Apply inverse mirroring at the start and end points of the signal to mitigate boundary artifacts caused by finite filter support [S1]. Neglect filter entries below a certain threshold during processing to manage computational load [S1].

2.  **Wavelet Decomposition:**
    Apply the Fast Wavelet Transform (FWT) to the mirrored temporal signal using cubic B-Spline wavelets with 2 vanishing moments [S1]. Store the resulting scaling coefficients $c_{M,x,y,z}$ and detail coefficients $d_{m,x,y,z}$ for $m = m_0 \dots M$ [S1].

3.  **Singularity Detection and Lipschitz Regularity Estimation:**
    Analyze the temporal behavior of the wavelet coefficients to determine if the voxel exhibits temporal singularities (peaks, discontinuities, turbulent structures) [S1]. Calculate the local Lipschitz regularity $\alpha_{x,y,z}$ for each voxel from the decay rate of $|d_{m,x,y,z}|$ as scale $m$ increases [S1]. A voxel is considered to have a singularity if its Lipschitz regularity $\alpha_{x,y,z}$ falls between 0 and 2 [S1].

4.  **Feature Extraction/Enhancement Decision:**
    Classify each voxel based on $\alpha_{x,y,z}$ [S1]:
    *   **Time-Varying (Irregular):** If $\alpha_{x,y,z} \in [0, 2]$, the structure behaves irregularly over time [S1]. Retain all wavelet coefficients contributing to these detected singularities [S1].
    *   **Static (Regular):** If $\alpha_{x,y,z} > 2$ (or no singularity is detected), the region is static [S1]. Suppress these regions by discarding their detail coefficients or setting them to zero [S1].

5.  **Reconstruction Strategies:**
    Depending on the visualization goal, reconstruct the volume for each time step $t$ using one of two strategies [S1]:
    *   **Strategy A: Time-Feature Extraction (Enhancement):** Reconstruct the volume using only the coefficients from voxels identified as time-varying [S1]. For these voxels, perform the inverse wavelet transform using the retained coefficients [S1]. For static voxels, suppress the output (set to background/zero) [S1].
    *   **Strategy B: Temporal Blurring (Movement Examination):** To examine object movement, reconstruct each time step using only the coarsest resolution levels (e.g., 2 or 3 out of 7 total levels) for all voxels [S1]. This applies low-pass filtering in the time domain, projecting global information from neighboring time steps into the current volume [S1]. The amount of temporal blurring is controlled by the number of coarsest levels retained [S1].

6.  **Parallel Implementation:**
    Divide the volume into subblocks distributed over nodes [S1]. Perform individual wavelet transforms on each block [S1]. Handle global communication based on filter sequence length due to boundary dependencies [S1]. Perform local singularity detection and compression on equivalent subblocks for subsequent time steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def wavelet_temporal_feature_extraction(volumes, num_levels=7, lipschitz_threshold=2.0, coarsest_levels_for_blur=3):
    """
    volumes: List of 3D arrays (W, H, D), length T.
    Returns: List of reconstructed 3D arrays.
    """
    T = len(volumes)
    W, H, D = volumes[0].shape
    reconstructed_volumes = []

    # Storage for coefficients and regularity
    c_coeffs = [[[[] for _ in range(D)] for _ in range(H)] for _ in range(W)]
    d_coeffs = [[[[] for _ in range(D)] for _ in range(H)] for _ in range(W)]
    alpha_map = [[[0.0 for _ in range(D)] for _ in range(H)] for _ in range(W)]

    # Step 1-3: Decomposition and Regularity Estimation
    for x in range(W):
        for y in range(H):
            for z in range(D):
                # Extract temporal signal
                signal = [volumes[t][x][y][z] for t in range(T)]
                # Boundary handling
                mirrored = apply_inverse_mirroring(signal)
                # Decomposition
                c, d = fast_wavelet_transform(mirrored, num_levels)
                c_coeffs[x][y][z] = c
                d_coeffs[x][y][z] = d
                # Regularity estimation
                alpha_map[x][y][z] = estimate_lipschitz_regularity(d)

    # Step 5: Reconstruction
    for t in range(T):
        recon_vol = [[[0.0 for _ in range(D)] for _ in range(H)] for _ in range(W)]
        for x in range(W):
            for y in range(H):
                for z in range(D):
                    alpha = alpha_map[x][y][z]
                    if 0.0 <= alpha <= lipschitz_threshold:
                        # Strategy A: Enhancement (retain time-varying)
                        signal_recon = inverse_fast_wavelet_transform(c_coeffs[x][y][z], d_coeffs[x][y][z], num_levels)
                        recon_vol[x][y][z] = signal_recon[t]
                    else:
                        # Strategy B: Movement Examination (coarsest levels for all)
                        if coarsest_levels_for_blur < num_levels:
                            coarse_c = c_coeffs[x][y][z][:coarsest_levels_for_blur]
                            coarse_d = d_coeffs[x][y][z][:coarsest_levels_for_blur]
                            signal_recon = inverse_fast_wavelet_transform(coarse_c, coarse_d, coarsest_levels_for_blur)
                            recon_vol[x][y][z] = signal_recon[t]
        reconstructed_volumes.append(recon_vol)
    return reconstructed_volumes

def apply_inverse_mirroring(signal):
    """Mirrors start and end points to handle finite filter boundaries [S1]."""
    return signal[::-1] + signal + signal[-2::-1]

def fast_wavelet_transform(signal, num_levels):
    """Standard Mallat FWT: convolve with low-pass/high-pass filters, downsample by 2 [G]."""
    c, d = [], []
    current = signal
    h = [0.25, 0.75, 0.75, 0.25]
    g = [-0.25, 0.25, 0.75, -0.75]
    for _ in range(num_levels):
        conv_low = [sum(current[i+k] * h[k] for k in range(len(h))) for i in range(len(current) - len(h) + 1)]
        conv_high = [sum(current[i+k] * g[k] for k in range(len(g))) for i in range(len(current) - len(g) + 1)]
        c.append(conv_low[::2])
        d.append(conv_high[::2])
        current = conv_low[::2]
    return c, d

def inverse_fast_wavelet_transform(c, d, num_levels):
    """Inverse FWT: upsample, convolve with reconstruction filters, sum [G]."""
    current = c[-1]
    h_rec = [0.25, 0.75, 0.75, 0.25]
    g_rec = [0.25, -0.25, 0.75, 0.75]
    for i in range(num_levels - 1, -1, -1):
        low_up = [current[i//2] if i % 2 == 0 else 0.0 for i in range(len(current) * 2)]
        high_up = [d[i][j] if j % 2 == 0 else 0.0 for j in range(len(d[i]) * 2)]
        low_recon = [sum(low_up[i+k] * h_rec[k] for k in range(len(h_rec))) for i in range(len(low_up) - len(h_rec) + 1)]
        high_recon = [sum(high_up[i+k] * g_rec[k] for k in range(len(g_rec))) for i in range(len(high_up) - len(g_rec) + 1)]
        current = [low_recon[k] + high_recon[k] for k in range(len(low_recon))]
    return current

def estimate_lipschitz_regularity(detail_coeffs):
    """Estimates alpha from the decay rate of detail coefficients across scales [G]."""
    if len(detail_coeffs) < 2:
        return 0.0
    decay_rates = []
    for m in range(len(detail_coeffs) - 1):
        avg_m = sum(abs(c) for c in detail_coeffs[m]) / len(detail_coeffs[m])
        avg_m1 = sum(abs(c) for c in detail_coeffs[m+1]) / len(detail_coeffs[m+1])
        if avg_m1 > 0:
            decay_rates.append(math.log2(avg_m / avg_m1))
    return sum(decay_rates) / len(decay_rates) if decay_rates else 0.0
```

**Parameters:**
*   **Lipschitz Regularity Threshold:** 2. Used to detect singularities. Coefficients contributing to singularities with regularity $\le 2$ are retained [S1].
*   **Wavelet Type:** Cubic B-Spline wavelets with 2 vanishing moments [S1].
*   **Coarsest Levels for Blurring:** 2 or 3 out of 7 total levels, used for temporal blurring to examine movement [S1].
*   **Filter Threshold:** Filter entries below a certain threshold are neglected [S1].

**Edge Cases and Pitfalls:**
*   **Static Region Blur:** On coarser resolution levels, static regions can be influenced by coefficients belonging to turbulent areas [S1]. This causes smooth approximations to contribute to static regions, blurring structures away from the center [S1].
*   **Boundary Errors:** Infinite filter sequences require cutoff, leading to boundary errors [S1]. Inverse mirroring is used to mitigate this [S1].
*   **Complexity:** High numerical complexity due to the rendering integral evaluation based on wavelet expansion, the reconstruction step, and the pre-processing step for singularity detection [S1].

## Operating characteristics
*   **Memory Savings:** Significant compression is achieved [S1]. In a test case with a 512 MB sequence, compression to 74 MB saved 150 MB of memory [S1].
*   **Time Complexity:** High [S1]. The method involves a time-consuming evaluation of the rendering integral based on wavelet expansion, a reconstruction step for multiresolution representation, and a complex pre-processing step for singularity and local Lipschitz regularity detection [S1].
*   **Strengths:** Discriminates time-varying structures from static parts, enhancing understanding of dynamic phenomena like fluid fields or moving objects [S1]. Allows for temporal blurring to track movement [S1].
*   **Limitations:** Increased numerical complexity [S1]. Static regions may be blurred if influenced by turbulent coefficients at coarse scales [S1].
*   **When to Use:** Visualization of time-resolved volume data where distinguishing dynamic features from static background is critical (e.g., stochastic fractal clouds, moving high-density objects) [S1].
*   **When Not to Use:** When full temporal fidelity is required without suppression of static regions, or when computational resources are severely constrained due to the high complexity of the pre-processing and rendering steps [S1].

## Background
The method was proposed in a paper focusing on memory-minimizing approaches for the visualization of time-resolved volume data [S1]. It builds on the mathematical framework of Multi-Resolution Analysis (MRA) [S1]. The approach was tested on stochastic fractal cloud sequences (generated using Perlins hypertexture function and Taylors frozen turbulence hypothesis) and sequences with moving high-density objects [S1]. The author acknowledges Wim Sweldens and Heinrich Müller for valuable contributions [S1].

## Sources
[S1] Compression domain rendering of time-resolved volume data, https://ieeexplore.ieee.org/document/480809/, fetched 2026-10-29
