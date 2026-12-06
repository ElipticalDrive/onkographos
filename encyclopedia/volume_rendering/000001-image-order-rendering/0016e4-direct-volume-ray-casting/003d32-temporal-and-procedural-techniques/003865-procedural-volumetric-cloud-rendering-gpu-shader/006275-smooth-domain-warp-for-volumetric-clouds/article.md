# Smooth Domain Warp for Volumetric Clouds
## Overview
Smooth Domain Warp eliminates repetitive tiling artifacts in volumetric cloud fields by applying a smooth, periodic domain warp to every noise read, ensuring the cloud field does not repeat at the original noise periods [S1, unofficial]. It sets itself apart from sibling techniques by using a fixed, large-period sine-based warp carried by wind, rather than procedural noise-driven warping, which can introduce unwanted shear [S1, unofficial].

## How it works
**Inputs and Outputs**
The method takes 3D voxel coordinates and a wind offset, and outputs warped coordinates for subsequent noise sampling [S1, unofficial].

**Data Structures**
*   `warp_period_vox`: Integer storing the warp period in voxels, typically $2^{23}$ (8,388,608) [S1, unofficial].
*   `WARP_AMPLITUDE`: Float storing the wave amplitude in periods, typically 0.015 [S1, unofficial].
*   `wind_offset`: 3D vector storing the wind displacement, updated per frame and wrapped at `warp_period_vox` [S1, unofficial].

**Parameters**
*   $P = 2^{23}$ voxels [S1, unofficial]. At 5 cm voxel size, $P$ equals 419 km [S1, unofficial].
*   $A = 0.015$ periods [S1, unofficial]. This results in a maximum stretch of 0.42 (typical ~0.2) [S1, unofficial].
*   Period hierarchy requires weather period $\le P / 4$, shape period $\le$ weather period, and detail period $\le$ shape period [S1, unofficial].

**Steps**
1.  Calculate the wind displacement for the current frame and update `wind_offset`, wrapping each component modulo $P$ [S1, unofficial].
2.  Compute the base position by adding `wind_offset` to the input voxel coordinates [S1, unofficial].
3.  For each axis, compute the warp offset using two sine waves with whole cycles per $P$ [S1, unofficial].
4.  Add the warp offset to the base position to obtain the final warped coordinates [S1, unofficial].
5.  Use the warped coordinates to sample the shape, weather, and detail noise fields [S1, unofficial].
6.  For light march and shadow pass points outside the cloud layer, skip the weather noise and its warp calculation [S1, unofficial].
7.  The light march reuses the start point's warp value for subsequent steps, similar to how it reuses the weather noise [S1, unofficial].

**Formulas**
Let $\vec{p}_{in}$ be the input voxel coordinates, $\vec{o}$ be `wind_offset`, and $P$ be the warp period in voxels.
Base position: $\vec{p}_{base} = \vec{p}_{in} + \vec{o}$ [S1, unofficial].
Warp component for axis $i$: $w_i = A \cdot P \cdot \left( \sin\left(2\pi \frac{p_{base,i}}{P} \cdot n_1\right) + \sin\left(2\pi \frac{p_{base,i}}{P} \cdot n_2\right) \right)$ [S1, unofficial].
Where $A$ is the warp amplitude in periods, and $n_1, n_2$ are distinct integers ensuring whole cycles per period [G].
Final warped coordinate: $\vec{p}_{warped} = \vec{p}_{base} + \vec{w}$ [S1, unofficial].

**Pitfalls**
*   **Shearing:** Using a warp read from the shape noise itself at a long period breaks repetition but shears clouds into streaks due to fine octaves (gradients ~1.5) [S1, unofficial].
*   **Clamping:** If the period hierarchy is violated, at tiny voxel sizes the frame's longest period would clamp all periods to the same value [S1, unofficial].
*   **Residual Repetition:** The field still repeats every warp period ($2^{23}$ voxels / 419 km at 5 cm) [S1, unofficial]. This is not fixed in this method [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_smooth_domain_warp(p_in, wind_offset, warp_period_vox, warp_amplitude, n1, n2):
    """
    Computes the smooth domain warp for volumetric clouds.
    
    Args:
        p_in (tuple): Input 3D voxel coordinates (x, y, z).
        wind_offset (tuple): Current wind offset vector (x, y, z), wrapped at warp_period_vox.
        warp_period_vox (int): Period of the warp in voxels (e.g., 2**23).
        warp_amplitude (float): Amplitude of the warp waves in periods (e.g., 0.015).
        n1 (int): First integer ensuring whole cycles per period [G].
        n2 (int): Second integer ensuring whole cycles per period [G].
        
    Returns:
        tuple: Warped 3D coordinates (x', y', z').
    """
    # Step 1: Base position with wind offset
    p_base = tuple(p + o for p, o in zip(p_in, wind_offset))
    
    # Step 2: Compute warp vector
    # Amplitude is in periods, so multiply by period to convert to voxel units
    amp_voxels = warp_amplitude * warp_period_vox
    
    w = []
    for p in p_base:
        term1 = math.sin(2 * math.pi * p / warp_period_vox * n1)
        term2 = math.sin(2 * math.pi * p / warp_period_vox * n2)
        w.append(amp_voxels * (term1 + term2))
        
    # Step 3: Apply warp
    p_warped = tuple(b + wi for b, wi in zip(p_base, w))
    return p_warped
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample [G].
*   **Memory Complexity:** $O(1)$ additional memory per sample [G].
*   **Measured Performance:** At 1280x720 resolution, the steady phase GPU cost increases by +0.17 ms (p50) for atmosphere + clouds above the layer and on the ground [S1, unofficial]. This cost was measured before passes skipped weather outside the layer, so the final cost is at most this [S1, unofficial].
*   **Full Amplitude Cost:** At full amplitude, the cost increase is +0.6 to +1.0 ms due to increased cloud cover (21% to 29–42%) caused by the warp landing on different parts of the weather noise [S1, unofficial].
*   **Strengths:** Effectively breaks repetition at shape and weather scales (42.1% pixel difference at shape period shift, 34.3% at weather period shift, targeting ~42% for unrelated fields) [S1, unofficial].
*   **Limitations:** Residual repetition at the warp period (419 km at 5 cm) [S1, unofficial]. Increased GPU cost at full amplitude due to higher cloud cover [S1, unofficial].

## Background
*   **Origin:** Introduced in the `opti-voxel` project by aobayama-gaming, specifically in pull request #148 [S1, unofficial].
*   **History:** Developed to address exact repetition every weather period (26.2 km) and shape period (6.55 km) on a flat world at 5 cm voxel size [S1, unofficial].
*   **Usage:** Used in the `opti-voxel` renderer for procedural volumetric cloud rendering [S1, unofficial].

## Sources
[S1] Clouds: warp every noise read, the field no longer repeats every 26 km, https://github.com/aobayama-gaming/opti-voxel/pull/148, fetched 2026-10-28 (unofficial)
