# Shape Removal with Occlusion Handling


## Overview
Shape Removal with Occlusion Handling is a procedure for removing an object part that is in front of another visible object [S1]. It differs from basic [Ray Subtraction](14029-ray-subtraction.md) by zeroing out the first mode of density along the ray instead of using simple interval subtraction [S1].

## How it works
**Inputs and Outputs:** The procedure takes density samples along a ray and returns modified samples where the target object's contribution is nullified [S1].

**Data Structures:** The method operates on a sequence of density values sampled along the ray [S1]. Exact layouts, fields, sizes, and bit packing are Not given in the sources [S1, S2].

**Steps:**
1. Identify the contiguous segment of the ray corresponding to the object part to be removed, defined as the "first mode of density" [S1].
2. Locate the start of the first mode: Find the first index $i_{\text{start}}$ such that the density is nonzero [S1].
3. Locate the end of the first mode: Find the first subsequent index $i_{\text{end}}$ where the density becomes zero [S1].
4. Zero out the density values within this interval: Set all density samples from $i_{\text{start}}$ to $i_{\text{end}}$ (exclusive) to zero [S1].

**Formulas:** The removal interval is defined as $[i_{\text{start}}, i_{\text{end}})$, where $i_{\text{start}}$ is the first index with $\rho_{i_{\text{start}}} \neq 0$ and $i_{\text{end}}$ is the first subsequent index with $\rho_{i_{\text{end}}} = 0$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remove_shape_with_occlusion(density_samples):
    n = len(density_samples)
    if n == 0:
        return density_samples
    start_idx = None
    for i in range(n):
        if density_samples[i] != 0:
            start_idx = i
            break
    if start_idx is None:
        return density_samples
    end_idx = None
    for i in range(start_idx, n):
        if density_samples[i] == 0:
            end_idx = i
            break
    if end_idx is None:
        end_idx = n
    for i in range(start_idx, end_idx):
        density_samples[i] = 0.0
    return density_samples
```

**Parameters:** The threshold for "nonzero" is strictly greater than zero [S1]. Typical values are Not given in the sources [S1, S2].

**Edge Cases and Pitfalls:** The procedure can be slow and may leave artifacts of incomplete removal [S1].

## Subtopics

### Convex Volumetric Cutting (Exclusion)
A convex volumetric cutting object can also be used to remove all the voxels located in its intersection with the volume, i.e. the voxels that are inside the given object determined by $U = U_a = U_b$ [S2]. In the examples below, we consider a cube as the cutting volume, where $U$ describes the cube dimensions and location [S2]. In the case of cutting by exclusion, the function $f_a$ computes the intersection between the cube and $\mathcal{R}_p$ [S2]. If no intersection exists, $f_a = r_1$; if there is intersection, $f_a$ assumes the value $c_2$, where the ray leaves the cutting cube [S2]. In both cases, $f_b = r_2$ [S2]. However, if the cutting object is in the middle of the volume data, a special procedure is needed for handling two sampling intervals [S2]. Interval 1 (closer to viewer) is defined as $f_a = r_1$ and $f_b = c_1$, corresponding to samples along the ray that are closer to the viewer [S2]. Interval 2 (farther) is defined as $f_a = c_2$ and $f_b = r_2$, corresponding to samples after the cutting object, and far from the user [S2].

## Operating characteristics
The procedure can be slow and may leave artifacts of incomplete removal [S1]. Time complexity, memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are Not given in the sources [S1, S2].

## Background
The method was proposed in the context of editing Conditional Radiance Fields, specifically to handle user-specified shape edits where the removed part occludes other scene elements [S1]. It addresses the practical limitation of earlier methods that assumed removed parts had nothing behind them [S1].

## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S2] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
