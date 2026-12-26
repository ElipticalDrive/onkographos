# Sun-Maragos Pyramid
Also called: Opening-based Pyramid
## Overview
The Sun-Maragos Pyramid is a multiresolution pyramid scheme for Maximum Intensity Projection (MIP) volume rendering that uses morphological opening for pyramidal analysis instead of erosion [S1, S2]. It improves approximation accuracy when rendering from higher levels of the pyramid compared to schemes using erosion [S1, S2]. It builds on [Morphological Pyramid](1641-morphological-pyramid.md) [G].
## How it works
**Inputs and outputs:**
- Input: A 3D volume signal $f$ defined on a discrete grid $\mathbb{Z}^3$ [S1, S2].
- Output: A pyramid of approximation levels and detail signals [S2].

**Data structures:**
- The pyramid consists of levels $L_0, L_1, \dots, L_N$ [G].
- Level $L_0$ is the original volume $f$ [G].
- Level $L_{k+1}$ is the downsampled approximation of level $L_k$ [S2].
- Detail signals $D_k$ are computed as the difference between $L_k$ and the reconstructed $L_{k+1}$ [S2].

**Parameters:**
- Structuring element $A$: A neighborhood defining the morphological operations [S2]. For flat pyramids, minima and maxima are computed in a local neighborhood of each voxel so that no new grey values are introduced [S2].
- The structuring element $A$ must contain the origin of $\mathbb{Z}^3$ [S2].
- Translates of the origin over an even number of grid steps are never contained in $A$ [S2].

**Formulas:**
- Morphological erosion: $\varepsilon_A(f)(x) = \min_{y \in A, x+y \in F} f(x+y)$ [S1, S2].
- Morphological dilation: $\delta_A(f)(x) = \max_{y \in A, x+y \in F} f(x+y)$ [S1, S2].
- Morphological opening: $\alpha_A(f)(x) = \delta_A(\varepsilon_A(f))(x)$ [S1, S2].
- The opening is increasing, anti-extensive ($\alpha_A(f) \leq f$), and idempotent ($\alpha_A(\alpha_A(f)) = \alpha_A(f)$) [S1, S2].
- REDUCE (Analysis): $\psi_A^\uparrow(f) = \text{DOWNSAMPLE}(\alpha_A(f))$ [S2].
- EXPAND (Synthesis): $\psi_A^\downarrow(f) = \delta_A(\text{UPSAMPLE}(f))$ [S2].
- Detail signal: $D_k = L_k - \psi_A^\downarrow(L_{k+1})$ [S2]. Ordinary subtraction is used, not morphological difference [S2].

**Steps:**
1. **Initialization:** Set $L_0 = f$ [G].
2. **Analysis (REDUCE):** For each level $k$ from 0 to $N-1$:
   a. Apply morphological opening $\alpha_A$ to $L_k$ to get $\alpha_A(L_k)$ [S2].
   b. Downsample $\alpha_A(L_k)$ by a factor of 2 in each spatial dimension to get $L_{k+1}$ [S2].
3. **Synthesis (EXPAND):** For each level $k$ from $N-1$ down to 0:
   a. Upsample $L_{k+1}$ by a factor of 2 in each spatial dimension [S2].
   b. Apply morphological dilation $\delta_A$ to the upsampled signal to get the reconstructed approximation $\hat{L}_k = \psi_A^\downarrow(L_{k+1})$ [S2].
4. **Detail Computation:** For each level $k$ from 0 to $N-1$:
   a. Compute detail signal $D_k = L_k - \hat{L}_k$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sun_maragos_pyramid(volume, structuring_element, num_levels):
    """
    Construct a Sun-Maragos pyramid for MIP volume rendering.
    
    Args:
        volume: 3D list of lists of lists representing the input volume f.
        structuring_element: List of (dx, dy, dz) tuples defining the neighborhood A.
        num_levels: Number of pyramid levels to generate.
        
    Returns:
        pyramid: List of approximation levels [L0, L1, ..., LN].
        details: List of detail signals [D0, D1, ..., D_{N-1}].
    """
    def get_shape(sig):
        return len(sig), len(sig[0]), len(sig[0][0])

    def morphological_erosion(signal, se):
        h, w, d = get_shape(signal)
        result = [[[0.0 for _ in range(d)] for _ in range(w)] for _ in range(h)]
        for x in range(h):
            for y in range(w):
                for z in range(d):
                    neighbors = []
                    for dx, dy, dz in se:
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if 0 <= nx < h and 0 <= ny < w and 0 <= nz < d:
                            neighbors.append(signal[nx][ny][nz])
                        else:
                            neighbors.append(signal[x][y][z])  # Clamp to boundary for flat pyramids [G]
                    result[x][y][z] = min(neighbors)
        return result

    def morphological_dilation(signal, se):
        h, w, d = get_shape(signal)
        result = [[[0.0 for _ in range(d)] for _ in range(w)] for _ in range(h)]
        for x in range(h):
            for y in range(w):
                for z in range(d):
                    neighbors = []
                    for dx, dy, dz in se:
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if 0 <= nx < h and 0 <= ny < w and 0 <= nz < d:
                            neighbors.append(signal[nx][ny][nz])
                        else:
                            neighbors.append(signal[x][y][z])  # Clamp to boundary for flat pyramids [G]
                    result[x][y][z] = max(neighbors)
        return result

    def morphological_opening(signal, se):
        return morphological_dilation(morphological_erosion(signal, se), se)

    def downsample(signal):
        h, w, d = get_shape(signal)
        return [[[signal[x][y][z] for z in range(0, d, 2)] for y in range(0, w, 2)] for x in range(0, h, 2)]

    def upsample(signal):
        h, w, d = get_shape(signal)
        new_h, new_w, new_d = h * 2, w * 2, d * 2
        result = [[[0.0 for _ in range(new_d)] for _ in range(new_w)] for _ in range(new_h)]
        for x in range(h):
            for y in range(w):
                for z in range(d):
                    result[x * 2][y * 2][z * 2] = signal[x][y][z]
        return result

    pyramid = [volume]
    details = []

    for k in range(num_levels):
        current_level = pyramid[-1]
        
        # Analysis: REDUCE
        opened = morphological_opening(current_level, structuring_element)
        next_level = downsample(opened)
        pyramid.append(next_level)
        
        # Synthesis: EXPAND (for detail computation)
        upsampled = upsample(next_level)
        reconstructed = morphological_dilation(upsampled, structuring_element)
        
        # Detail
        h, w, d = get_shape(current_level)
        detail = [[[current_level[x][y][z] - reconstructed[x][y][z] for z in range(d)] for y in range(w)] for x in range(h)]
        details.append(detail)
        
    return pyramid, details
```

**Edge cases and pitfalls:**
- Boundary conditions: The sources do not specify boundary handling for erosion and dilation [G]. The pseudocode assumes clamping to the nearest boundary value to satisfy the flat pyramid constraint that no new grey values are introduced [S2].
- The pyramid condition requires that the structuring element $A$ contains the origin and that translates of the origin over an even number of grid steps are never contained in $A$ [S2].
- The detail signals are computed using ordinary subtraction, not morphological difference [S2].

## Operating characteristics
- Time complexity: Not given in the sources [S1, S2].
- Memory complexity: Not given in the sources [S1, S2].
- Measured performance: Not given in the sources [S1, S2].
- Scaling: Not given in the sources [S1, S2].
- Strengths: Improves approximation accuracy when rendering from higher levels of the pyramid compared to schemes using erosion [S1, S2].
- Limitations: Not given in the sources [S1, S2].
- When to use: When higher approximation accuracy at coarser levels is desired for MIP volume rendering [S1, S2].
- When not to use: Not given in the sources [S1, S2].

## Background
- Origin: The Sun-Maragos pyramid was introduced by Sun and Maragos in the context of morphological image processing [S2]. It was later applied to multiresolution MIP volume rendering [S1, S2].
- History: The pyramid scheme was studied in morphological image processing by Sun and Maragos [S2].
- Usage: It is used in multiresolution algorithms for Maximum Intensity Projection (MIP) volume rendering, particularly for displaying magnetic resonance angiography (MRA) and ultrasound data [S1, S2].

## Sources
[S1] Comparison of Morphological Pyramids for Multiresolution MIP Volume Rendering, https://doi.org/10.2312/vissym/vissym02/061-070, fetched 2026-10-29
[S2] PDF Comparison of Morphological Pyramids for Multiresolution MIP Volume ..., https://www.cs.rug.nl/~roe/publications/MultiresMIPMorphPyrCompare-Vissym02.pdf, fetched 2026-11-16
