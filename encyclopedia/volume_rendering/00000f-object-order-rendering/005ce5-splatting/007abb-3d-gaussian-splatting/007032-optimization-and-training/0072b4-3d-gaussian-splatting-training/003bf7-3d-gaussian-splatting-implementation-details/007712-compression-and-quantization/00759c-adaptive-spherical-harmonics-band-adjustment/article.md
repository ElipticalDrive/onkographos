# Adaptive Spherical Harmonics Band Adjustment

Also called: Adaptive SH Bands, SH Band Culling, Variable SH, Variable SH Bands, Variable Spherical Harmonics Bands

## Overview
Adaptive Spherical Harmonics Band Adjustment is a post-processing compression technique for 3D Gaussian Splatting that reduces memory usage by assigning each Gaussian primitive only the necessary number of spherical harmonics (SH) bands (0 to 3), rather than storing all bands for all primitives [S1]. It addresses the wasteful memory utilization of fixed high-band SH, where 76% of the primitive storage (45 out of 59 floats) is typically consumed by SH coefficients to model view-dependent effects [S1]. Unlike siblings that use continuous budgets or codebooks for all attributes, this method specifically targets the redundancy in SH coefficients, exploiting the observation that most scene materials are diffuse and can be represented by a single RGB color [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained 3D Gaussian Splatting model with $N$ primitives, each having position, scale, rotation, opacity, and full SH coefficients (up to band 3) [S1]. The model is at the stage where densification has stopped (typically iteration 15,000) [S1].
*   **Output:** A compressed representation where primitives are partitioned into four sets based on their assigned SH band count ($b \in \{0, 1, 2, 3\}$), with higher-order coefficients omitted for primitives that do not require them [S1].

**Data Structures:**
The primitives are stored in four separate arrays (or sets), one for each band count [S1].
*   **Set $S_0$:** Primitives with 0 SH bands. Stored attributes: position (3), scale (3), rotation (4), opacity (1), RGB color (3). Total: 14 floats [S1].
*   **Set $S_1$:** Primitives with 1 SH band. Stored attributes: position (3), scale (3), rotation (4), opacity (1), RGB color (3), SH coefficients for $l=1$ (3 floats). Total: 17 floats [S1].
*   **Set $S_2$:** Primitives with 2 SH bands. Stored attributes: position (3), scale (3), rotation (4), opacity (1), RGB color (3), SH coefficients for $l=1$ (3 floats), SH coefficients for $l=2$ (5 floats). Total: 22 floats [S1].
*   **Set $S_3$:** Primitives with 3 SH bands. Stored attributes: position (3), scale (3), rotation (4), opacity (1), RGB color (3), SH coefficients for $l=1$ (3 floats), SH coefficients for $l=2$ (5 floats), SH coefficients for $l=3$ (7 floats). Total: 29 floats [S1].

**Steps:**
The method is applied once at the halfway point of training (15,000 iterations) to allow remaining optimization steps to compensate for quality degradation [S1]. A sparsity loss is introduced during optimization to discourage the use of higher bands unless necessary [S1].

1.  **Evaluate View-Dependence:** For each primitive, evaluate the color $\mathbf{c}_i$ from all $N$ input views [S1].
2.  **Calculate Transmittance:** For each view $i$, calculate the average transmittance $\bar{T}_i$ of the primitive across the pixels it splats to [S1].
    $$ \bar{T}_i = \frac{\sum_{k=1}^{P} T_{ik}}{P} $$
    where $P$ is the number of pixels the primitive is splatted to in view $i$, and $T_{ik}$ is the transmittance of the primitive for pixel $k$ [S1].
3.  **Approach 1 (Variance Check):** Calculate the per-channel average color $\mu_c$ and variance $\sigma_c$ weighted by $\bar{T}_i$ [S1]:
    $$ \mu_c = \frac{\sum_{i=1}^{N} \mathbf{c}_i \bar{T}_i}{\sum_{i=1}^{N} \bar{T}_i} $$
    $$ \sigma_c = \frac{\sum_{i=1}^{N} (\mathbf{c}_i - \mu_c)^2 \bar{T}_i}{\sum_{i=1}^{N} \bar{T}_i} $$
    If $\sigma_c < \sigma_{th}$ (threshold 0.04), assign the primitive to Set $S_0$ [S1]. Replace its RGB color with $\mu_c$ and disable all higher-order SH bands [S1].
4.  **Approach 2 (Distance Check):** For primitives not assigned to $S_0$, evaluate the color using only the first $b$ SH bands for $b \in \{0, 1, 2\}$, resulting in colors $\mathbf{c}_b$ [S1]. Calculate the Euclidean distance $d_b$ between the full color $\mathbf{c}_3$ and the reduced colors $\mathbf{c}_0, \mathbf{c}_1, \mathbf{c}_2$ for each view [S1].
5.  **Average Distances:** Average each distance value $d_b$ across all views, weighted by average transmittance $\bar{T}_i$ [S1].
6.  **Assign Bands:** Choose the lowest band $b$ for which the average distance is below threshold $\sigma_{cdist}$ (0.04) [S1]. Assign the primitive to Set $S_b$ and remove all higher bands [S1].
7.  **Store Sets:** Store the primitives in the four separate sets $S_0, S_1, S_2, S_3$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_sh_band_adjustment(primitives, views, sigma_th=0.04, sigma_cdist=0.04):
    """
    primitives: List of Gaussian primitives. Each primitive has:
        - pos: (3,)
        - scale: (3,)
        - rot: (4,)
        - opacity: (1,)
        - sh_coeffs: (45,) # 3 bands (l=0,1,2,3) flattened
        - visible_views: List of view indices where this primitive is visible
    views: List of view objects. Each view has:
        - id: int
        - direction: (3,) # Camera-to-primitive direction
        - get_transmittance(primitive): returns list of transmittances for pixels splatted by primitive [G]
        - evaluate_sh(coeffs, direction): returns color (3,) for given SH coefficients and direction [G]
    """
    sets = {0: [], 1: [], 2: [], 3: []}

    for prim in primitives:
        view_indices = prim.visible_views
        n_views = len(view_indices)

        if n_views == 0:
            # Handle degenerate case: primitive not visible in any view
            # Sources do not specify exact handling; default to 0 bands or cull [G]
            sets[0].append(prim)
            continue

        colors = []
        avg_transmittances = []

        for v_idx in view_indices:
            view = views[v_idx]
            # Evaluate full color for this view
            c_i = view.evaluate_sh(prim.sh_coeffs, view.direction)
            T_pixels = view.get_transmittance(prim)
            P = len(T_pixels)
            T_avg = sum(T_pixels) / P if P > 0 else 0.0

            colors.append(c_i)
            avg_transmittances.append(T_avg)

        sum_T = sum(avg_transmittances)
        if sum_T == 0:
            sets[0].append(prim)
            continue

        # Approach 1: Variance Check
        # Weighted mean color per channel
        mu_c = [0.0, 0.0, 0.0]
        for ch in range(3):
            mu_c[ch] = sum(colors[i][ch] * avg_transmittances[i] for i in range(n_views)) / sum_T

        # Weighted variance per channel
        sigma_c = [0.0, 0.0, 0.0]
        for ch in range(3):
            sigma_c[ch] = sum((colors[i][ch] - mu_c[ch])**2 * avg_transmittances[i] for i in range(n_views)) / sum_T

        # Check if variance is below threshold (using maximum channel variance as scalar metric)
        if max(sigma_c) < sigma_th:
            sets[0].append(prim)
            # Replace RGB color with average color and disable higher bands
            prim.sh_coeffs = [0.0] * 45
            prim.sh_coeffs[0:3] = mu_c
            continue

        # Approach 2: Distance Check
        full_color = colors
        distances = []

        for b in range(3): # b = 0, 1, 2
            # Construct reduced coefficients
            red_coeffs = [0.0] * 45
            if b == 0:
                red_coeffs[0:3] = prim.sh_coeffs[0:3]
            elif b == 1:
                red_coeffs[0:6] = prim.sh_coeffs[0:6]
            elif b == 2:
                red_coeffs[0:11] = prim.sh_coeffs[0:11]

            # Evaluate reduced color for each view
            reduced_colors = [view.evaluate_sh(red_coeffs, views[v_idx].direction) for v_idx in view_indices]

            # Calculate Euclidean distance per view
            d_b = [math.sqrt(sum((full_color[i][ch] - reduced_colors[i][ch])**2 for ch in range(3))) for i in range(n_views)]

            # Weighted average distance
            avg_d_b = sum(d_b[i] * avg_transmittances[i] for i in range(n_views)) / sum_T
            distances.append(avg_d_b)

        # Assign lowest band b where average distance < threshold
        assigned_band = 3
        for b in range(3):
            if distances[b] < sigma_cdist:
                assigned_band = b
                break

        sets[assigned_band].append(prim)

    return sets
```

**Parameters:**
*   **Densification stop iteration:** 15,000 iterations [S1].
*   **$\sigma_{th}$:** Threshold for Approach 1 variance, 0.04 [S1].
*   **$\sigma_{cdist}$:** Threshold for Approach 2 distance, 0.04 [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method assumes SH coefficients do not require very high dynamic range, making them suitable for this reduction [S1].
*   **Degenerate Input:** If a primitive is not visible in any view ($N=0$), transmittance is 0. The sources do not specify exact handling, so it defaults to 0 bands or is culled [G].
*   **Quality Degradation:** Disabling SH bands causes small quality degradation, mitigated by applying culling at 15K iterations and using sparsity loss [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Reduces storage per primitive from 59 floats to 14-29 floats depending on the assigned band count [S1].
*   **Measured Performance:** Results in a point distribution of 89% for 0 bands, 0.1% for 1 band, 2.7% for 2 bands, and 8.2% for 3 bands [S1]. Total memory reduction of approximately 87% with an average PSNR drop of 0.21 dB [S1].
*   **Strengths:** Significant memory reduction without substantial quality loss [S1].
*   **Limitations:** Requires a full pass over all views at a specific training stage [S1].

## Background
The method was introduced in "Reducing the Memory Footprint of 3D Gaussian Splatting" [S1]. It addresses the observation that fixed high-band SH is wasteful for diffuse materials [S1]. The method is applied at the halfway point of training (15,000 iterations) to allow optimization to compensate for the reduction [S1].

## Sources
[S1] Reducing the Memory Footprint of 3D Gaussian Splatting, https://doi.org/10.1145/3651282, fetched 2026-10-26
