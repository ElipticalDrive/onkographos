# Depth to Distance Conversion

Also called: Depth to Distance, depth2dist, z_vals to dists

## Overview
Depth to Distance Conversion transforms sampled depth values ($z\_vals$) into segment distances ($dists$) along a ray, accounting for the cosine of the angle between the ray and the viewing direction [S1, S2, S3, S4, unofficial]. It builds on [Interpolation and Sampling Techniques](2787-interpolation-and-sampling-techniques.md) by converting depth coordinates into physical integration step sizes for volume rendering [S1, S2, S3, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `z_vals`, a dense tensor of shape $[N_{ray}, N_{sample}]$ containing sampled depth values along each ray [S2, unofficial].
*   **Input:** `cos_angle`, a dense tensor containing the cosine of the angle between the ray direction and the viewing direction, shaped to broadcast with `z_vals` [S1, S2, S3, S4, unofficial].
*   **Output:** `dists`, a dense tensor of shape $[N_{ray}, N_{sample}]$ containing the segment distances [S2, unofficial].

**Data Structures:**
The method operates on standard dense tensors. Each ray's samples are stored contiguously along the last dimension, with shape $[N_{ray}, N_{sample}]$ [S2, unofficial].

**Steps:**
1.  **Compute Raw Distances:** Calculate the difference between consecutive depth samples: `dists_raw = z_vals[..., 1:] - z_vals[..., :-1]` [S2, unofficial].
2.  **Handle Boundary Condition:** Append a large constant value to the end of the distance array to represent the distance from the last sample to the far clipping plane: `dists_padded = torch.cat([dists_raw, torch.full_like(dists_raw[..., :1], 1e10)], dim=-1)` [S1, S2, S3, S4, unofficial].
3.  **Angle Correction:** Scale the raw distances by the cosine of the angle to correct for perspective foreshortening: `dists = dists_padded * cos_angle.unsqueeze(-1)` [S1, S2, S3, S4, unofficial].

**Formulas:**
Let $z_{i,j}$ be the depth of the $j$-th sample on the $i$-th ray, and $c_{i,j}$ be the cosine factor for that sample.
1.  Raw differences:
    $$ dists'_{i,j} = z_{i,j+1} - z_{i,j} \quad \text{for } j = 0, \dots, N_{sample}-2 $$
2.  Boundary padding:
    $$ dists'_{i, N_{sample}-1} = C $$
    where $C = 10^{10}$ [S1, S2, S3, S4, unofficial].
3.  Final distance:
    $$ dists_{i,j} = dists'_{i,j} \times c_{i,j} $$

**Parameters:**
*   $C = 10^{10}$: Large constant appended to the final segment to prevent out-of-bounds integration [S1, S2, S3, S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Using $10^{10}$ for the last segment may cause numerical instability if scene scales vary drastically [S1, S2, S3, S4, unofficial].
*   **Depth Order:** `z_vals` must be sorted in increasing order (near to far); unsorted values produce negative distances that break compositing [G].
*   **Broadcasting:** `cos_angle` dimensions must align with `z_vals` for correct scaling; mismatched shapes require explicit unsqueezing or reshaping [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def depth_to_distance(z_vals: torch.Tensor, cos_angle: torch.Tensor) -> torch.Tensor:
    """
    Converts depth values (z_vals) to segment distances (dists).
    
    Args:
        z_vals (torch.Tensor): Shape [N_ray, N_sample]. Sampled depth values.
        cos_angle (torch.Tensor): Shape broadcastable to [N_ray, N_sample]. 
                                  Cosine of the angle between ray and viewing direction.
    
    Returns:
        torch.Tensor: Shape [N_ray, N_sample]. Segment distances.
    """
    # Step 1: Compute raw distances between consecutive samples
    # Shape: [N_ray, N_sample - 1]
    dists_raw = z_vals[..., 1:] - z_vals[..., :-1]
    
    # Step 2: Append a large constant (1e10) to handle the last segment
    # Shape: [N_ray, 1]
    last_segment = torch.full_like(dists_raw[..., :1], 1e10)
    dists_padded = torch.cat([dists_raw, last_segment], dim=-1)
    
    # Step 3: Scale by the cosine of the angle
    # cos_angle is unsqueezed to match dimensions for broadcasting
    dists = dists_padded * cos_angle.unsqueeze(-1)
    
    return dists
```

## Subtopics

### [NDC Points to Distance](2500-ndc-points-to-distance.md)
Converts sampled Normalized Device Coordinates (NDC) points to segment distances, accounting for the cosine of the viewing angle. It operates directly in NDC space, where uniform sampling steps do not correspond to uniform physical distances, unlike linear depth-to-distance methods.

### [Z-Buffer to Eye Coordinate Depth Conversion](24262-z-buffer-to-eye-coordinate-depth-conversion.md)
Converts normalized depth values from a Z-buffer back to eye-coordinate depth. This provides the initial depth value $z_e$ required by [Depth to Distance Conversion](2428-depth-to-distance-conversion.md).

## Operating characteristics
*   **Time Complexity:** $O(N_{ray} \times N_{sample})$ for the difference calculation and scaling [S2, unofficial].
*   **Memory Complexity:** $O(N_{ray} \times N_{sample})$ to store the output `dists` tensor [S2, unofficial].

## Background
Implemented in neural rendering pipelines that sample along rays [S1, S2, S3, S4, unofficial].

## Sources
[S1] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S2] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S3] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S4] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
