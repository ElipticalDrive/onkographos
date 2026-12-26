# Depth-Prior Ray Truncation

Also called: depthPriorLearned

## Overview
Depth-Prior Ray Truncation adjusts the near and far bounds of volumetric ray marching using a learned depth prior (disparity map) to restrict sampling to relevant depth ranges, thereby reducing artifacts such as "floaters" in empty space [S1, unofficial]. It builds on [Early Termination and Probabilistic Path Control](1791-early-termination-and-probabilistic-path-control.md) by replacing fixed or opacity-based termination thresholds with a geometrically informed integration interval [G]. It differs from standard empty-space skipping by using semantic depth information to define the integration interval rather than solely relying on geometric acceleration structures or opacity thresholds [G].

## How it works
**Inputs and Outputs:**
- **Input:** Ray origin $o$, ray direction $d$, pixel index, a boolean flag `depthPriorLearned`, and a pre-computed disparity map `groundTruth.disparityDevice` [S1, unofficial].
- **Output:** Updated ray bounds $t_{near}$ and $t_{far}$ for the volume integration loop [S1, unofficial].

**Data Structures:**
- `groundTruth.disparityDevice`: A 1D array or texture storing per-pixel disparity values $D[p]$ [S1, unofficial].

**Parameters:**
- `depthPriorLearned`: Boolean flag. If `true`, the depth prior is used; if `false`, standard AABB intersection is used [S1, unofficial].
- `scale_factor`: Constant $0.5$ applied to the disparity value [S1, unofficial].
- `far_offset`: Constant $10.0$ subtracted from the far bound [S1, unofficial].

**Steps:**
1. Compute the base ray bounds $t_{min}$ and $t_{max}$ from the axis-aligned bounding box (AABB) intersection of the ray with the volume [G].
2. If `depthPriorLearned` is `true`:
   a. Retrieve the disparity value $D[p]$ for the current pixel index $p$ from `groundTruth.disparityDevice` [S1, unofficial].
   b. Calculate the near bound: $t_{near} = t_{min} + D[p] \times 0.5$ [S1, unofficial].
   c. Calculate the far bound: $t_{far} = t_{max} - 10.0$ [S1, unofficial].
   d. Clamp $t_{near}$ and $t_{far}$ to ensure $t_{near} < t_{far}$ and both are within valid ray ranges (e.g., $\ge 0$) [G].
3. If `depthPriorLearned` is `false`:
   a. Set $t_{near} = t_{min}$ and $t_{far} = t_{max}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_aabb_intersect(origin, direction, aabb_min, aabb_max):
    """Standard ray-AABB intersection returning entry and exit t values [G]."""
    t1 = [(aabb_min[i] - origin[i]) / direction[i] for i in range(3)]
    t2 = [(aabb_max[i] - origin[i]) / direction[i] for i in range(3)]
    t_min_val = max(min(t1[0], t2[0]), min(t1[1], t2[1]), min(t1[2], t2[2]))
    t_max_val = min(max(t1[0], t2[0]), max(t1[1], t2[1]), max(t1[2], t2[2]))
    if t_min_val > t_max_val:
        return None, None
    return t_min_val, t_max_val

def compute_ray_bounds(ray_origin, ray_direction, pixel_index, disparity_map, use_depth_prior, aabb_min, aabb_max):
    """Computes t_near and t_far for volume rendering using depth-prior truncation [S1, unofficial]."""
    t_min, t_max = ray_aabb_intersect(ray_origin, ray_direction, aabb_min, aabb_max)
    if t_min is None:
        return None, None
    
    if use_depth_prior:
        disparity = disparity_map[pixel_index]
        # Guard against invalid disparity values (NaN, Inf, or negative) [G]
        if not math.isfinite(disparity) or disparity < 0:
            return t_min, t_max
        t_near = t_min + disparity * 0.5
        t_far = t_max - 10.0
        # Clamp to valid ray range and ensure valid interval [G]
        t_near = max(0.0, t_near)
        t_far = max(0.0, t_far)
        if t_near >= t_far:
            return t_min, t_max
        return t_near, t_far
    else:
        return t_min, t_max

def depth_prior_ray_march(ray_origin, ray_direction, pixel_index, disparity_map, use_depth_prior, 
                          aabb_min, aabb_max, step_size, density_field, color_field):
    """Performs volume rendering with depth-prior ray truncation [G]."""
    t_near, t_far = compute_ray_bounds(ray_origin, ray_direction, pixel_index, disparity_map, 
                                       use_depth_prior, aabb_min, aabb_max)
    if t_near is None:
        return [0.0, 0.0, 0.0], 0.0

    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    t = t_near
    # Standard front-to-back compositing loop [G]
    while t < t_far:
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        density = density_field.sample(pos)
        color = color_field.sample(pos)
        
        alpha_sample = 1.0 - math.exp(-density * step_size)
        color_sample = [color[i] * alpha_sample for i in range(3)]
        transmittance = 1.0 - acc_alpha
        
        acc_color = [acc_color[i] + color_sample[i] * transmittance for i in range(3)]
        acc_alpha = acc_alpha + alpha_sample * transmittance
        t += step_size
        
    return acc_color, acc_alpha
```

**Edge Cases and Pitfalls:**
- **Invalid Disparity:** If the disparity map contains invalid values (e.g., 0, NaN, or infinity) for a pixel, the calculated $t_{near}$ may be incorrect [G]. A guard should check for valid disparity values before applying the offset [G].
- **Negative Bounds:** Subtracting the `far_offset` (10.0) might result in $t_{far} < t_{near}$ or $t_{far} < 0$ [G]. Clamping to $\max(0.0, \cdot)$ and interval validation is required [G].
- **Coordinate System Mismatch:** Disparity is typically defined in image space, but the formula assumes it is scaled to ray-distance units [G]. The $0.5$ scaling factor bridges this unit gap [G].

## Subtopics

### [Auxiliary Depth Prediction Head](7207-auxiliary-depth-prediction-head.md)
The Auxiliary Depth Prediction Head trains a convolutional network to predict depth maps and confidence scores jointly with radiance field reconstruction. It differs from methods relying on third-party depth sources (e.g., COLMAP) by learning compact geometry end-to-end without external priors. The predicted depth is used to supervise rendered depth, narrow sampling ranges, and guide point sampling.

### Detached Finite-Surface Proxy
A finite integration endpoint for the water field determined by rendering object alpha and alpha-weighted camera-space depth without water, preventing the medium integral from moving object geometry [S2, unofficial].

**Definition:**
The proxy depth $z^*(p)$ for pixel $p$ is calculated as:
$$ z^*(p) = \text{stopgrad} \max \left( \frac{\sum_j w_j(p) z_j}{\sum_j w_j(p)}, \epsilon \right) $$
where $w_j(p) = T_j(p)\alpha_j(p)$, $T_j$ is the standard object visibility before Gaussian $j$, and pixels with negligible accumulated alpha use the farthest visible object depth [S2, unofficial]. The `stopgrad` operator prevents gradients from flowing back to the object geometry, ensuring the medium integral does not artificially shift object positions [S2, unofficial].

**Integration Endpoint:**
The integration endpoint in ray-distance units is:
$$ t^* = \frac{z^*}{\max(d^\text{cam}_{p,z}, \epsilon)} $$
where $d^\text{cam}_{p,z}$ is the camera-forward component of the unit world-space ray $r_p(t) = o + t d_p$ [S2, unofficial].

**Gaussian Integral:**
The integral of a water Gaussian $i$ along the ray segment $[0, t^*]$ is:
$$ L_i(p, z^*) = \int_0^{t^*} \phi_i(r_p(t)) dt $$
With $A_i = \Sigma_i^{-1}$, $q_i = o - \mu_i$, $a = d_p^\top A_i d_p$, $b = d_p^\top A_i q_i$, $c = q_i^\top A_i q_i$, the closed form is:
$$ L_i(p) = \frac{\exp[-\frac{1}{2}(c - b^2/a)] \pi}{2a (2\pi)^{3/2} |\Sigma_i|^{1/2}} \left[ \text{erf} \left( \frac{at+b}{\sqrt{2a}} \right) \right]_0^{t^*} $$
The finite-path RGB optical depths are then:
$$ \tau_k(p, z^*) = \sum_i m_{k,i} L_i(p, z^*) \quad \text{for } k \in \{D, B\} $$
[S2, unofficial]

## Operating characteristics
- **Time Complexity:** $O(1)$ per ray for bound calculation, assuming $O(1)$ lookup in the disparity map [G].
- **Memory Complexity:** Requires storage for the disparity map, which is proportional to the image resolution ($W \times H$) [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Effectively removes floaters in empty space by restricting sampling to the learned depth range [S1, unofficial].
- **Limitations:** Relies on the accuracy of the learned depth prior [G]. If the prior is inaccurate (e.g., due to occlusion or training errors), artifacts may persist [G].
- **When to use:** When rendering neural radiance fields or voxel-based volumes where floaters are a prominent issue and a depth prior is available [G].
- **When not to use:** When the depth prior is unavailable or unreliable, or in scenes with highly dynamic geometry where the prior cannot be updated in real-time [G].

## Background
Depth-Prior Ray Truncation is associated with the Clear-Plenoxels method, which aims to improve the visual quality of Plenoxels by addressing floaters [S1, unofficial]. The method leverages a learned depth prior to constrain the volumetric integration, a technique distinct from traditional empty-space skipping which relies on geometric acceleration structures [G].

## Sources
[S1] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S2] Optical-Mass Water Gaussians for Per-Scene Underwater Rendering, https://doi.org/10.21203/rs.3.rs-10938586/v1, fetched 2026-10-26 (unofficial)
