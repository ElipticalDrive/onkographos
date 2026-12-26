# Local Sampling
Also called: Surface-aware Sampling
## Overview
Local Sampling is a ray sampling strategy that concentrates evaluation points around a known surface representation (e.g., a depth texture) to minimize empty-space evaluations in volume rendering [S1]. It distinguishes itself from sibling methods like [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by leveraging geometric priors to achieve high quality with significantly fewer samples, though it relies on the availability of ground truth depth during training [S1].
## How it works
**Inputs and Outputs:**
- Input: Camera ray parameters, a trained neural radiance field (NeRF) or similar implicit representation, a ground truth depth texture (or depth oracle network output) representing the scene surface, and pixel coordinates $(u, v)$ [S1].
- Output: A set of sample positions along the ray [S1].

**Data Structures:**
- Depth Texture: Stores ground truth depth values per pixel [S1].
- Ray: Defined by origin $o$ and direction $d$ [S1].

**Steps:**
1. **Depth Retrieval:** Retrieve the ground truth depth $z_{gt}$ for the current pixel from the depth texture or depth oracle network [S1].
2. **Sample Placement:** Place a fraction of the total samples $N$ locally around $z_{gt}$ [S1]. The remaining samples are distributed uniformly in the empty space before and after the surface [S1].
3. **Volume Rendering:** Evaluate the neural network at the sample positions to obtain density $\sigma$ and color $c$, then perform standard volume integration [S1].

**Formulas:**
Sample positions along the ray are computed as $p_i = o + t_i \cdot d$, where $t_i$ are the sampled depths [G]. The volume rendering equation accumulates color $C = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) c_i$, where $T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$ is the transmittance, $\delta_i = t_{i+1} - t_i$ is the step size, and $\sigma_i, c_i$ are the density and color at sample $i$ [G].

**Parameters:**
- $N$: Total samples per ray. Tested values: [2, 4, 8, 16, 32, 64, 128] [S1].
- $N_{local}$: Number of samples placed locally. Can be as low as 2 with nearly no decrease in quality [S1].

**Edge Cases and Pitfalls:**
- **Depth Discontinuities:** A depth oracle network with a single depth output may smooth depth around discontinuities, causing local sampling to mix foreground and background features and distort the result [S1].
- **Inference Availability:** Ground truth depth is often unavailable during inference due to memory/computational constraints and the need for reprojection for novel views [S1].
- **NDC Sampling:** Sampling in Normalized Device Coordinates (NDC) reaches competitive results only at high sample counts (>64) and falls behind uniform sampling at lower counts because the network must reconstruct the nonlinear transformation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def local_sampling(ray_origin, ray_direction, depth_texture, nerf_model, u, v, total_samples=64, local_samples=2, depth_offset=0.5, min_depth=0.0, max_depth=100.0):
    # 1. Retrieve ground truth depth for the current pixel
    z_gt = depth_texture[u, v]
    
    # 2. Define sample depths along the ray
    # Local samples clustered around z_gt
    local_offsets = [depth_offset * (2 * i / max(1, local_samples - 1) - 1) for i in range(local_samples)]
    local_depths = [z_gt + offset for offset in local_offsets]
    
    # Uniform samples for the rest of the ray
    n_uniform = total_samples - local_samples
    uniform_depths = [min_depth + i * (max_depth - min_depth) / max(1, n_uniform) for i in range(n_uniform)]
    
    # Combine and sort all depths
    all_depths = sorted(uniform_depths + local_depths)
    
    # 3. Volume rendering loop
    accumulated_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    for i in range(len(all_depths)):
        t = all_depths[i]
        point = [ray_origin[j] + t * ray_direction[j] for j in range(3)]
        
        sigma, color = nerf_model(point)
        
        # Compute step size to the next sample
        if i + 1 < len(all_depths):
            delta_t = all_depths[i+1] - t
        else:
            delta_t = 0.0
            
        alpha = 1.0 - math.exp(-sigma * delta_t)
        transmittance *= (1.0 - alpha)
        accumulated_color = [accumulated_color[j] + transmittance * color[j] * alpha for j in range(3)]
        
        if transmittance < 1e-4:
            break
            
    return accumulated_color
```
## Subtopics

### [Mesh-based Sampling](6990-mesh-based-sampling.md)
Mesh-based Sampling localizes surface evaluation by estimating the volume density or Signed Distance Field (SDF) to define an inner and outer mesh boundary, using learned features attached to mesh vertices to estimate radiance. It sets itself apart from sibling methods by requiring only two samples per ray, significantly improving runtime efficiency while remaining applicable as a post-processing step to any existing NeRF models. Choose it when real-time performance is critical and mesh geometry is available or can be approximated.

## Operating characteristics
- **Time Complexity:** Reduced compared to uniform sampling due to fewer total samples needed for equivalent quality [S1].
- **Memory Complexity:** Requires storage for the depth texture or depth oracle network [S1].
- **Performance:** With local sampling, the number of samples can be reduced to two with nearly no decrease in quality [S1]. Log+warp adds about 1.3 dB in quality over uniform for local sampling [S1].
- **Strengths:** Significant gains in quality-speed tradeoff given an ideal sampling oracle [S1].
- **Limitations:** Ground truth depth is often not available during inference, making it a niche scenario without an oracle network [S1].
## Background
Originated in the context of NeRF optimization, specifically in the DONeRF paper, which explores using depth oracle networks to enable local sampling for real-time rendering of compact neural radiance fields [S1].
## Sources
[S1] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
