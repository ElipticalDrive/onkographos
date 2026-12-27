# D-NeuS Surface Point Extraction

Also called: Backward-Facing SDF Filtering, D-NeuS Zero-Crossing Extraction

## Overview
D-NeuS Surface Point Extraction is a method to interpolate the zero-crossing of a Signed Distance Function (SDF) along a ray to determine the precise surface distance, while explicitly filtering for backward-facing surfaces to ensure correct normal orientation [S1, unofficial]. It improves surface reconstruction quality by recovering fine details compared to standard extraction methods [S1, unofficial].

## How it works
**Inputs:**
- `sdf`: A tensor of shape $(N, K)$ containing SDF values for $N$ rays and $K$ sample points along each ray [S1, unofficial].
- `distances`: A tensor of shape $(N, K)$ containing the corresponding distances from the camera origin for each sample point [S1, unofficial].
- `network_mask`: A boolean tensor of shape $(N,)$ indicating rays that have passed previous validity checks [S1, unofficial].

**Outputs:**
- `d_surface`: A tensor of shape $(N,)$ containing the interpolated surface distance for each ray [S1, unofficial]. Invalid rays are set to $0$ [S1, unofficial].

**Data Structures:**
- Boolean masks are used to identify valid intervals [S1, unofficial].

**Steps:**
1. **Identify Zero-Crossing Intervals:** Compute a boolean mask `sdf_bool_1` where a sign change occurs between adjacent samples: $\text{sdf\_bool\_1}[i, j] = (\text{sdf}[i, j+1] \times \text{sdf}[i, j] < 0)$ [S1, unofficial]. This identifies intervals $[d_j, d_{j+1}]$ where the surface lies [S1, unofficial].
2. **Identify Backward-Facing Surfaces:** Compute a boolean mask `sdf_bool_2` where the SDF value decreases along the ray direction: $\text{sdf\_bool\_2}[i, j] = (\text{sdf}[i, j+1] < \text{sdf}[i, j])$ [S1, unofficial]. Forward-facing surfaces (where SDF increases) are explicitly excluded to ensure consistent normal orientation [S1, unofficial].
3. **Combine Masks:** Compute the final valid interval mask by combining the two conditions: $\text{sdf\_bool}[i, j] = \text{sdf\_bool\_1}[i, j] \land \text{sdf\_bool\_2}[i, j]$ [S1, unofficial].
4. **Find Surface Segment Index:** For each ray $i$, find the last index $j$ where `sdf_bool[i, j]` is true using `torch.max` [S1, unofficial]. This index corresponds to the start of the segment containing the surface [S1, unofficial]. If no such interval exists, the ray is considered invalid [S1, unofficial].
5. **Initialize Output:** Initialize `d_surface` with zeros [S1, unofficial]. Create a mask `valid_mask` where `max_indices > 0` to identify rays with a valid surface intersection [S1, unofficial].
6. **Gather Values:** For rays in `valid_mask`, gather the SDF values and distances at the identified segment indices: $sdf_0 = \text{sdf}[i, \text{max\_indices}[i]]$, $sdf_1 = \text{sdf}[i, \text{max\_indices}[i] + 1]$, $d_0 = \text{distances}[i, \text{max\_indices}[i]]$, and $d_1 = \text{distances}[i, \text{max\_indices}[i] + 1]$ [S1, unofficial].
7. **Linear Interpolation:** Calculate the precise surface distance $d_{surface}$ using linear interpolation: $d_{surface}[i] = \frac{sdf_0 \cdot d_1 - sdf_1 \cdot d_0}{sdf_0 - sdf_1}$ [S1, unofficial]. This formula is derived from the equation of the line passing through $(d_0, sdf_0)$ and $(d_1, sdf_1)$, solving for $d$ when $sdf=0$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def d_neus_surface_extraction(sdf: torch.Tensor, distances: torch.Tensor, network_mask: torch.Tensor) -> torch.Tensor:
    # Step 1: Identify zero-crossing intervals
    sdf_bool_1 = (sdf[:, 1:] * sdf[:, :-1]) < 0
    
    # Step 2: Identify backward-facing surfaces (SDF decreasing)
    sdf_bool_2 = sdf[:, 1:] < sdf[:, :-1]
    
    # Step 3: Combine masks
    sdf_bool = torch.logical_and(sdf_bool_1, sdf_bool_2)
    
    # Step 4: Find the last index of a true value in sdf_bool for each ray
    # Reverse along the sample dimension to find the last True as the first True
    reversed_bool = torch.flip(sdf_bool, dims=[1])
    # torch.max on boolean tensor returns (values, indices)
    _, max_idx_rev = torch.max(reversed_bool, dim=1)
    # Convert to original indices: original_j = (K-2) - reversed_idx
    K = sdf.shape[1]
    max_indices = (K - 2) - max_idx_rev
    
    # Handle rays with no intersection: torch.max returns index 0 for all-False tensors
    has_intersection = torch.any(sdf_bool, dim=1)
    max_indices[~has_intersection] = -1
    
    # Step 5: Identify rays with a valid surface intersection
    valid_mask = (max_indices > 0) & network_mask
    
    # Initialize output
    d_surface = torch.zeros_like(network_mask.float())
    
    # Step 6 & 7: Gather and interpolate for valid rays
    if torch.any(valid_mask):
        idx = max_indices[valid_mask]
        # Gather values at idx and idx + 1
        sdf_0 = sdf[valid_mask, idx]
        sdf_1 = sdf[valid_mask, idx + 1]
        d_0 = distances[valid_mask, idx]
        d_1 = distances[valid_mask, idx + 1]
        
        # Linear interpolation
        denom = sdf_0 - sdf_1
        # Guard against division by zero [G]
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)
        d_surface[valid_mask] = (sdf_0 * d_1 - sdf_1 * d_0) / denom
        
    return d_surface
```

**Parameters:**
- None specific to the method itself, relies on the SDF and distance tensors from the parent method [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Forward-Facing Surfaces:** Explicitly excluded by the `sdf_bool_2` condition to ensure consistent normal orientation [S1, unofficial].
- **No Intersection:** If no zero-crossing is found or no backward-facing interval exists, `max_indices` will be $-1$ and the ray will be masked out [S1, unofficial].
- **Degenerate Intervals:** If $sdf_0 \approx sdf_1$, the denominator in the interpolation formula approaches zero; a guard replaces zero denominators with $1$ [G].
- **Index Bounds:** `max_indices` is derived from `sdf_bool` of length $K-1$, so `max_indices + 1` never exceeds $K-1$ [G].

## Operating characteristics
- **Time Complexity:** $O(N \cdot K)$ for mask computation and $O(N)$ for gathering and interpolation [G].
- **Memory Complexity:** $O(N \cdot K)$ for storing intermediate boolean masks [G].
- **Strengths:** Ensures consistent normal orientation by filtering backward-facing surfaces [S1, unofficial]. Simple and efficient linear interpolation [S1, unofficial].
- **Limitations:** Relies on the SDF being well-behaved (monotonic decrease in the backward-facing case) [G]. May fail if the surface is not sampled densely enough to capture the zero-crossing [G].
- **When to Use:** When extracting surfaces from neural implicit representations where normal consistency is important and the SDF convention is known [S1, unofficial].

## Background
D-NeuS is an extension of the NeuS (Neural Implicit Surfaces) method [S1, unofficial]. The code is based on [NeuS](https://github.com/Totoro97/NeuS) with some snippets borrowed from [MVSDF](https://github.com/jzhangbs/MVSDF) [S1, unofficial]. It aims to improve surface reconstruction quality with fine details recovered [S1, unofficial].

## Sources
[S1] fraunhoferhhi/D-NeuS, https://github.com/fraunhoferhhi/D-NeuS, fetched 2026-11-08 (unofficial)
