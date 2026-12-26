# Training Ray Sub-sampling

Also called: SampleRays Transform, Sub-sampling Rays

## Overview
Training Ray Sub-sampling is a dataset transform that selects a fixed number of rays from a multiview batch for training or rendering [S1, unofficial]. It operates by generating random indices and indexing into the input ray tensors and auxiliary data channels [S1, unofficial].

## How it works
**Inputs:** `inputs` (dictionary or object containing ray data) and `num_samples` (integer specifying the target ray count) [S1, unofficial].
**Outputs:** `out` (dictionary containing the sub-sampled tensors) [S1, unofficial].
**Data structures:** `inputs['rays']` is a tensor where the first dimension represents the total number of rays in the batch [S1, unofficial]. `inputs.ray_values()` returns an iterable of key-value pairs for auxiliary ray data such as colors or normals [S1, unofficial].
**Parameters:** `num_samples` defines the exact number of rays to extract per batch [S1, unofficial].

**Steps:**
1. **Generate Indices:** Compute a tensor of random integers `ray_idx` using `torch.randint(0, inputs['rays'].shape[0], [num_samples], device=device)` [S1, unofficial].
2. **Sub-sample Rays:** Extract the selected rays by indexing the main tensor and enforcing contiguous memory layout: `out['rays'] = inputs['rays'][ray_idx].contiguous()` [S1, unofficial].
3. **Sub-sample Auxiliary Data:** Iterate over `inputs.ray_values().items()`, and for each `channel_name` and `ray_value`, assign the indexed tensor to the output dictionary: `out[channel_name] = ray_value[ray_idx].contiguous()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def training_ray_sub_sampling(inputs, num_samples, device):
    """
    Sub-samples a fixed number of rays from the input batch.
    
    Args:
        inputs: Dictionary-like object with 'rays' tensor and ray_values() method.
        num_samples: Integer, number of rays to select.
        device: torch.device, target device for the output tensors.
        
    Returns:
        out: Dictionary containing sub-sampled rays and auxiliary data.
    """
    out = {}
    ray_idx = torch.randint(0, inputs['rays'].shape[0], [num_samples], device=device)
    out['rays'] = inputs['rays'][ray_idx].contiguous()
    for channel_name, ray_value in inputs.ray_values().items():
        out[channel_name] = ray_value[ray_idx].contiguous()
    return out
```

**Edge cases and pitfalls:**

## Subtopics

### Training Ray-Subsampling Scheme
A variant for dynamic 6-DoF video training that combines sub-sampling with temporal resolution adaptation [S2]. It initializes empty sets for ground truth rays (`raysGT`) and colors (`CGT`) [S2]. It iterates over $N$ videos and $M$ frames [S2]. For each frame $m$, it retrieves the ground truth color frame $C_{n,m}$ and corresponding rays $\text{rays}_{n,m}$ [S2]. If $m$ is not divisible by 8, it downsamples the color and rays by a factor of 4 using nearest-neighbor interpolation [S2]. If $m$ is not divisible by 4, it applies an additional downsampling by a factor of 2 using nearest-neighbor interpolation [S2]. It adds the potentially downsampled rays and colors to the output sets [S2].

## Operating characteristics

## Background
The method is implemented as a dataset transform in the Kaolin-Wisp repository [S1, unofficial]. A variant for dynamic 6-DoF video training was introduced in the HyperReel paper [S2].

## Sources
[S1] NVIDIAGameWorks/kaolin-wisp, https://github.com/NVIDIAGameWorks/kaolin-wisp, fetched 2026-10-26 (unofficial)
[S2] HyperReel: High-Fidelity 6-DoF Video with Ray-Conditioned Sampling, https://doi.org/10.1109/cvpr52729.2023.01594, fetched 2026-10-26
