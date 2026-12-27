# SDF Growth Refinement

Also called: IES Error-Guided Sampling

## Overview
SDF Growth Refinement is a post-training optimization strategy that improves the reconstruction of thin objects in Signed Distance Field (SDF) representations by guiding SDF growth from spatial points where missing thin segments meet the surface, utilizing 2D image information [S1]. It addresses the challenge that standard SDF optimization deforms initial geometry to fit the target surface, which complicates thin object reconstruction because only sampled rays around the region are helpful [S1]. Unlike uniform or density-based sampling, this method uses an error-guided sampling strategy to iteratively increase sampling frequency in error-prone areas [S1]. The method builds on [Bubble Loss for Thin Object Recovery](17090-bubble-loss-for-thin-object-recovery.md) to recover gradients for thin structures where standard training fails.

## How it works
**Inputs:** $f$ (optimized SDF), $I_r$ (rendered images at training viewpoints), $I$ (input ground-truth images), $n$ (number of refinement steps) [S1].
**Outputs:** $f_r$ (refined SDF) [S1].
**Data Structures:** $e$ (2D error map, image-sized), $M_e$ (2D binary mask, image-sized, estimated growth points), $M_s$ (2D binary mask, image-sized, search region), $\text{mask\_sequence}$ (list of 2D binary masks) [S1].
**Definitions:**
* $\text{CalculateErrorMap}_{L1}(I_r, I)$: Computes the pixel-wise L1 absolute difference between $I_r$ and $I$ [S1].
* $\text{EstimateGrowthPoint}(I)$: Detects line endpoints in $I$ using [Zhou et al. 2019] and dilates them to form a candidate region [S1].
* $\text{ExpandRegion}(M)$: Dilates binary mask $M$ by a selected radius/structuring element [S1].
* $\text{SampleRaysInsideMask}(M)$: Casts rays through the camera frustum for pixels where $M$ is active [S1].
* $\text{OptimizeSDF}(f, \text{sampled\_rays})$: Updates SDF parameters by minimizing rendering loss on $\text{sampled\_rays}$ [G].

**Algorithm Steps:**
1. Render $f$ at training viewpoints to obtain $I_r$, then calculate the error map $e$ using L1 distance against $I$: $e \leftarrow \text{CalculateErrorMap}_{L1}(I_r, I)$ [S1].
2. Estimate initial growth points $M_e$ by detecting line endpoints in $I$ and dilating them: $M_e \leftarrow \text{EstimateGrowthPoint}(I)$ [S1].
3. Initialize the search region $M_s$ by expanding the error map: $M_s \leftarrow \text{ExpandRegion}(e)$ [S1].
4. Iterate $n$ times to generate a mask sequence: expand $M_e$, intersect with $M_s$ to update $M_e$, remove $M_e$ from $M_s$, and append $M_e$ to $\text{mask\_sequence}$ [S1].
5. For each step and mask in $\text{mask\_sequence}$, sample rays inside the mask and optimize $f$ using these rays [S1].
6. Output the refined SDF $f_r = f$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SDF_Growth_Refinement(f, I_r, I, n):
    e = CalculateErrorMap_L1(I_r, I)
    M_e = EstimateGrowthPoint(I)
    M_s = ExpandRegion(e)
    mask_sequence = []
    for step in range(1, n + 1):
        M_e = ExpandRegion(M_e) & M_s
        M_s = M_s - M_e
        mask_sequence.append(M_e)
    for step, mask in enumerate(mask_sequence):
        sampled_rays = SampleRaysInsideMask(mask)
        f = OptimizeSDF(f, sampled_rays)
    f_r = f
    return f_r

def CalculateErrorMap_L1(I_r, I):
    return [[abs(I_r[r][c] - I[r][c]) for c in range(len(I[0]))] for r in range(len(I))]

def EstimateGrowthPoint(I):
    # Detect line endpoints using Zhou et al. [2019] and dilate
    # Source does not provide the exact endpoint detection algorithm [S1]
    endpoints = set()
    return binary_dilate(endpoints, radius=1)

def binary_dilate(M, radius=1):
    if isinstance(M, set):
        expanded = set()
        for r, c in M:
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    expanded.add((r + dr, c + dc))
        return expanded
    else:
        coords = set()
        for r in range(len(M)):
            for c in range(len(M[0])):
                if M[r][c] > 0:
                    coords.add((r, c))
        expanded = set()
        for r, c in coords:
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    expanded.add((r + dr, c + dc))
        return expanded

def SampleRaysInsideMask(M):
    if isinstance(M, set):
        return list(M)
    else:
        return [(r, c) for r in range(len(M)) for c in range(len(M[0])) if M[r][c] > 0]

def OptimizeSDF(f, rays):
    # Updates SDF parameters by minimizing rendering loss on sampled rays [G]
    return f
```

**Parameters:**
* $n$: Number of refinement steps. Not given in the sources [S1].
* Dilation size for $\text{ExpandRegion}$: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
* **Geometry Deformation:** The interconnected nature of SDF optimization means that changes at one point affect the SDF values in a region, causing the initial geometry to deform to fit the target surface and complicating thin object reconstruction [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1].
* **Memory Complexity:** Not given in the sources [S1].
* **Strengths:** Specifically targets thin object reconstruction by guiding SDF growth from error-prone areas using 2D image information [S1].
* **Limitations:** Relies on accurate error map calculation and line endpoint detection; interconnected SDF optimization can lead to unwanted geometry deformation [S1].
* **When to use:** When reconstructing thin structures where standard SDF training fails to recover fine details [S1].
* **When not to use:** Not given in the sources [S1].

## Background
SDF Growth Refinement was proposed in the context of anti-aliased neural implicit surfaces [S1]. The authors observed that thin surface reconstruction using SDF is challenging due to the interconnected nature of SDF optimization, which deforms initial geometry to fit the target surface [S1]. The method builds on error-guided sampling to facilitate SDF growth, utilizing 2D image information to guide the refinement process [S1]. It is part of a broader effort to improve geometry reconstruction quality in neural rendering, particularly for thin objects where standard NeRF or SDF methods struggle [S1].

## Sources
[S1] Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail, https://doi.org/10.1145/3610548.3618197, fetched 2026-10-27
