# Uncertainty Rendering

Also called: Uncertainty Estimation in Ray Compositing, UncertaintyRenderer

## Overview
Uncertainty Rendering computes a scalar uncertainty value per pixel by weighting per-sample uncertainty estimates (`betas`) along a ray with transmittance weights [S2, unofficial]. It provides a separate uncertainty channel for downstream processing, distinguishing it from direct opacity modulation that alters the rendered RGB or alpha [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `weights` (tensor of shape $[N_{rays}, N_{samples}]$), `betas` (tensor of shape $[N_{rays}, N_{samples}]$) [G].
- Output: `uncertainty` (tensor of shape $[N_{rays}]$) [G].

**Data Structures:**
- `weights`: Transmittance weights for each sample along each ray, typically derived from the volume rendering integral [G].
- `betas`: Per-sample uncertainty values, often learned or estimated during the training phase [G].

**Steps:**
1. Compute the element-wise product of `weights` and `betas` for all samples along all rays [S2, unofficial].
2. Sum the products along the sample dimension to produce a single scalar uncertainty value per ray [S2, unofficial].

**Formula:**
The uncertainty $U$ for a single ray is calculated as:
$$ U = \sum_{i=1}^{N} w_i \beta_i $$
where:
- $N$ is the number of samples along the ray [G].
- $w_i$ is the transmittance weight of the $i$-th sample [G].
- $\beta_i$ is the per-sample uncertainty value [G].

**Parameters:** Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_uncertainty(weights, betas):
    # weights: 2D array of shape (num_rays, num_samples)
    # betas: 2D array of shape (num_rays, num_samples)
    # Returns: 1D array of shape (num_rays,)
    uncertainty = []
    for ray_idx in range(len(weights)):
        ray_sum = 0.0
        for sample_idx in range(len(weights[ray_idx])):
            ray_sum += weights[ray_idx][sample_idx] * betas[ray_idx][sample_idx]
        uncertainty.append(ray_sum)
    return uncertainty
```

**Edge Cases and Pitfalls:**
- Not given in the sources. [G]

## Subtopics

### [Post-Processing Speckle/Hole Insertion](24293-post-processing-speckle-hole-insertion.md)
Modifies standard volume rendering by overlaying a dithered bitmap of uncertainty values to create "holes" or speckles, visually indicating unreliable regions without altering structural integrity.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]

## Background
The formulation weights per-sample uncertainty by transmittance weights and is documented in the SDFStudio framework [S2, unofficial]. The associated post-processing technique for visualizing uncertainty is described in the Nerfstudio project [S1, unofficial].

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
