# Scatter-Add Accumulation

Also called: Accumulation Renderer, Accumulation Rendering, Ray Accumulation

## Overview
Scatter-Add Accumulation aggregates scalar values along a ray weighted by transmittance, supporting both packed and unpacked data layouts [S2, unofficial]. It solves the problem of non-deterministic or parallelized sample generation by using scatter-add operations to sum weighted contributions into a per-ray output buffer [S3, unofficial]. Unlike standard front-to-back compositing which requires strictly sorted samples, this method handles feature accumulation and weight-only accumulation via explicit ray indices [S2, S3, unofficial].

## How it works
**Inputs:**
- `weights`: Tensor containing per-sample weights for transmittance weighting [S2, unofficial].
- `values`: Optional Tensor containing per-sample features [S3, unofficial].
- `ray_indices`: Tensor mapping each sample to a specific ray index [S3, unofficial].
- `n_rays`: Integer representing the total number of rays [S3, unofficial].
- `C`: Number of feature channels, inferred from the output buffer shape $[n\_rays, C]$ [S3, unofficial].

**Outputs:**
- `accumulated_values`: Tensor of shape $[n\_rays, C]$ containing the final accumulated result per ray [S3, unofficial].

**Data Structures:**
- Output buffer initialized to zeros: $O \in \mathbb{R}^{n\_rays \times C}$ [S3, unofficial].

**Steps:**
1. **Check Layout:** Determine if samples are packed (associated with `ray_indices`) or unpacked (sequential per ray) [S2, S3, unofficial].
2. **Packed Samples (Scatter-Add):** Initialize output buffer $O = \text{zeros}((n\_rays, C))$ [S3, unofficial]. If `values` is provided, compute weighted features $W_{val} = weights[:, \text{None}] \times values$ [S3, unofficial]. Perform scatter-add: $O = O.\text{at}[ray\_indices].\text{add}(W_{val})$ [S3, unofficial]. If `values` is `None`, accumulate weights only by adding $weights[:, \text{None}]$ to the output buffer of shape $[n\_rays, 1]$ [S3, unofficial].
3. **Unpacked Samples (Sequential Sum):** If samples are ordered by ray, sum weights along the sample dimension (dim=-2): $O = \text{sum}(weights, \text{dim}=-2)$ [S1, S2, unofficial]. If values are present, sum weighted values similarly [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def scatter_add_accumulation(weights, values, ray_indices, n_rays, C=1):
    """
    Accumulate weighted values along rays using scatter-add.
    
    Args:
        weights: Tensor [M, 1] or [M, C], sample weights for transmittance weighting.
        values: Tensor [M, C] or None, sample features.
        ray_indices: Tensor [M], ray index for each sample.
        n_rays: int, total number of rays.
        C: int, number of feature channels.
        
    Returns:
        Tensor [n_rays, C], accumulated results.
    """
    # Initialize output buffer of shape [n_rays, C]
    output = torch.zeros((n_rays, C), dtype=torch.float32)
    if values is not None:
        # Ensure weights has shape [M, 1] for broadcasting
        w_exp = weights if weights.dim() > 1 else weights.unsqueeze(1)
        weighted_features = w_exp * values  # Shape: [M, C]
        # Scatter-add operation
        output.index_add_(0, ray_indices, weighted_features)
    else:
        # Weight-only accumulation: add weights[:, None] to buffer of shape [n_rays, 1]
        w_exp = weights if weights.dim() > 1 else weights.unsqueeze(1)
        if C == 1:
            output.index_add_(0, ray_indices, w_exp)
        else:
            output.index_add_(0, ray_indices, w_exp[:, :1])
    return output

def sequential_accumulation(weights, values):
    """
    Accumulate weighted values along rays when samples are ordered.
    
    Args:
        weights: Tensor [n_rays, M, 1] or [n_rays, M, C]
        values: Tensor [n_rays, M, C] or None
        
    Returns:
        Tensor [n_rays, C]
    """
    if values is not None:
        # Weighted sum along sample dimension (dim=-2)
        w_exp = weights if weights.dim() > 2 else weights.unsqueeze(2)
        return torch.sum(w_exp * values, dim=-2)
    else:
        # Sum weights along sample dimension (dim=-2)
        return torch.sum(weights, dim=-2)
```

**Edge Cases and Pitfalls:**
- Precision: Not given in the sources.
- Boundary Conditions: Not given in the sources.
- Degenerate Input: Not given in the sources.
- Atomicity: Not given in the sources.

## Subtopics

### Concentric Rectangular Band Accumulation
A multipass approach where pixel shader summation is performed by accumulating results from concentric rectangular bands emanating from the light source into successive outer bands [S5, book]. The accumulation formula is $L(s, \theta, \phi) = L_{i-1}(s, \theta, \phi) + L_i(s, \theta, \phi)$, where $L$ represents accumulated light and $i$ is the band index [S5, book]. This method is described as the minimal required sampling and computation limit, though it may not be most suited to current hardware design compared to single-pass execution [S5, book].

## Operating characteristics
- **Time Complexity:** $O(M)$ for scatter-add, where $M$ is the number of samples [G].
- **Memory Complexity:** $O(n\_rays \times C)$ for the output buffer [G].
- **Performance:** Not given in the sources.
- **Strengths:** Supports packed and unpacked layouts; flexible for both feature accumulation and weight-only accumulation [S2, S3, unofficial].
- **Limitations:** Not given in the sources.
- **When to Use:** When samples are generated out of order or in parallel batches; when only weight or feature accumulation is needed without transparency blending [G].
- **When Not to Use:** When front-to-back compositing with transparency is required; when samples are already sorted by ray [G].

## Background
The accumulation concept appears in volumetric light scattering post-processing, where it is contrasted with single-pass shader execution [S5, book]. Implementation details for packed and unpacked layouts are discussed in neural rendering frameworks [S2, S3, unofficial].

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S3] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S4] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S5] Volumetric Light Scattering as a Post-Process, https://developer.nvidia.com/gpugems/gpugems3/part-ii-light-and-shadows/chapter-13-volumetric-light-scattering-post-process, fetched 2026-10-27 (book)
