# Emission line ratio

Also called: Line Ratio Computation, /Hα ratio

## Overview
This method computes the ratio of physical emission lines (e.g., [NII] and Hα) on a voxel-by-voxel basis during ray traversal to highlight chemical or physical features in spectral data [S1]. It differs from aggregate methods (like MIP-based ratios) by applying the transfer function to the ratio at each step, allowing for real-time exploration of spectral line shapes, though it requires careful handling of noise and divergent bounds [S1].

## How it works
**Inputs:**
- `cube1`: 3D array (texture) representing the strongest emission line (e.g., Hα) [S1].
- `cube2`: 3D array (texture) representing the fainter emission line (e.g., [NII]) [S1].
- `step`: Vector of length 3 representing the ray increment in voxel coordinates [S1].
- `startLoc`: Vector of length 3 representing the starting location in 3D space (voxel indices) [S1].
- `N`: Number of steps to take along the ray [S1].
- `minThreshold1`: Lower bound threshold for `cube1` to discard low flux; value is 0.1011 for Hα [S1].
- `minThreshold2`: Lower bound threshold for `cube2` to discard low flux; value is 0.0826 for [NII] [S1].
- `transferFunction`: A function mapping the computed ratio to color and transparency state [S1].

**Outputs:**
- `fragment`: The final color and transparency of the pixel [S1].

**Data Structures:**
- The two spectral cubes are loaded into separate 3D textures on the GPU, aligned to the same unified grid [S1].
- Variables `val1` and `val2` store the sampled flux values from `cube1` and `cube2` respectively [S1].
- A state variable `vars` accumulates the transfer function output across steps [S1].

**Steps:**
1. Initialize variables (e.g., `loc` set to `startLoc`, `vars` initialized) [S1].
2. For $i$ from 1 to $N$:
   a. Sample `cube1` at `loc` to get `val1` and `cube2` at `loc` to get `val2` [S1].
   b. If `val1` > 0, compute the ratio $r = \text{val2} / \text{val1}$ [S1].
   c. Update `vars` via `transferFunction(vars, r)` [S1].
   d. Update `loc` by adding `step` ($\text{loc} \leftarrow \text{loc} + \text{step}$) [S1].
3. Set `fragment` via `setFragment(vars)` [S1].
4. Return `fragment` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_emission_line_ratio(cube1, cube2, step, start_loc, N, min_threshold1, min_threshold2, transfer_function):
    loc = list(start_loc)
    vars_state = []
    for i in range(1, N + 1):
        val1 = cube1[loc[0], loc[1], loc[2]]
        val2 = cube2[loc[0], loc[1], loc[2]]
        if val1 > 0:
            ratio = val2 / val1
            vars_state = transfer_function(vars_state, ratio)
        loc[0] += step[0]
        loc[1] += step[1]
        loc[2] += step[2]
    fragment = set_fragment(vars_state)
    return fragment

def set_fragment(vars_state):
    return vars_state
```

**Edge Cases and Pitfalls:**
- **Divergent Bounds:** Computing the ratio directly on raw data produces highly divergent bounds, rendering very few visual features visible [S1]. Intensity domain scaling or filtering (e.g., Gaussian smoothing) is often required to mitigate noise [S1].
- **Noise:** The inherent noisiness of spectral data requires fitting procedures or smoothing to provide high-precision line ratio maps [S1].
- **Viewing Angle:** The number of steps $N$ varies significantly with viewing angle, reaching approximately 1000 steps for side-on views [S1].

## Operating characteristics
- **Performance:** Computed at run-time on the GPU with no pre-computing required; each ray is processed in parallel [S1].
- **Strengths:** Enables interactive exploration of 3D structure components by rotating the cube, improving understanding of face-on view features [S1]. Allows mixing different algorithms (filtering and ratio) in real-time [S1].
- **Limitations:** Raw data ratios have divergent bounds; requires careful thresholding and smoothing [S1]. Not suitable for high-precision scientific maps without additional fitting procedures [S1].

## Background
This method was presented as a proof of concept for real-time coloring and filtering with graphics shaders in the context of astronomical data visualization (specifically the SAMI survey) [S1]. It was used to visualize [NII]/Hα ratios for the object GAMA-511867 [S1].

## Sources
[S1] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
