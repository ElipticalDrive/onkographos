# Truncated Depth-Based Sampling
## Overview
Truncated Depth-Based Sampling (TDBS) is a ray sampling strategy that utilizes monocular depth priors informed by a truncated normal distribution to optimize ray point sampling, improving convergence speed and accuracy of pose estimation in joint NeRF and pose optimization [S1]. It differs from uniform sampling by concentrating samples near the estimated surface depth, and from NoPe-NeRF by explicitly modeling the depth prior as a probability distribution rather than considering overall depth distortion [S1]. It builds on [Depth-Guided Sampling](7490-depth-guided-sampling.md) by providing a specific probabilistic mechanism for placing samples around the depth prior [S1].

## How it works
**Inputs:**
- Camera ray $r(t) = o + td$ for each pixel, where $o$ is the camera origin and $d$ is the viewing direction [S1].
- A coarse monocular depth map $D_{prior}$ estimated by a pre-trained network (e.g., DPT) [S1].
- Parameters:
  - $N_{total}$: Total number of sampling points per ray (typically 128) [S1].
  - $\bar{\sigma}$: Standard deviation of the truncated normal distribution (typically 0.1) [S1].
  - $[a, b]$: Truncation interval (typically $[0.001, 1.0]$) [S1].
  - Note: Source [S1] defines TDBS as drawing all $N_{total}$ points from the truncated normal distribution, while Source [S2] describes a hybrid composition of $N_{strat}$ stratified points and $N_{surface}$ depth-prior-guided points where $N_{strat} + N_{surface} = N_{total}$ [S2]. The method below follows the pure truncated normal formulation from [S1].

**Outputs:**
- A set of 3D points $\{x_i\}$ along the ray [S1].
- Rendered RGB and depth images after volume rendering and optimization [S1].

**Data Structures:**
- Depth prior $D_{prior}(u, v)$ for pixel $(u, v)$ [S1].
- Ray $r(t)$ parameterized by distance $t$ [S1].

**Steps:**
1. **Depth Prior Estimation:** Use a pre-trained monocular depth network (e.g., DPT) to estimate a coarse depth map $D_{prior}$ for each input image [S1].
2. **Ray Casting:** For each pixel, cast a camera ray $r(t) = o + td$ into the scene [S1].
3. **Truncated Normal Sampling:** Draw $N_{total}$ points along the ray using inverse distribution sampling from a truncated normal distribution centered on the depth prior [S1].
4. **Point Combination:** Sort the sampled points by their distance $t$ along the ray [G].
5. **Network Evaluation:** Feed the sorted 3D points $x_i$ and viewing directions $d$ into the radiance field MLP $F_\theta$ to estimate color $c$ and volume density $\sigma$ [S1].
6. **Volume Rendering:** Integrate color and density along the ray to render RGB and depth images [S1].
7. **Optimization:** Optimize the radiance field parameters $\theta$ and camera poses by minimizing the loss between rendered and target RGB/depth images [S1].

**Formula:**
The probability density function (PDF) of the truncated normal distribution is defined as [S1]:

$$
\psi(\bar{\mu}, \bar{\sigma}, a, b; x) = 
\begin{cases} 
0 & x \le a \\
\frac{\phi(\bar{\mu},\bar{\sigma}^2;x)}{\Phi(\bar{\mu},\bar{\sigma}^2;b) - \Phi(\bar{\mu},\bar{\sigma}^2;a)} & a < x < b \\
0 & b \le x
\end{cases}
$$

where:
- $\bar{\mu}$ is the mean (depth value) [S1].
- $\bar{\sigma}$ is the standard deviation (variance is $\bar{\sigma}^2$) [S1].
- $[a, b]$ is the truncation interval [S1].
- $\phi(\cdot)$ is the PDF of the normal distribution [S1].
- $\Phi(\cdot)$ is the CDF of the normal distribution [S1].

Inverse transform sampling is used to obtain points $x$ from this distribution [S1].

**Parameters:**
- $N_{total} = 128$ [S1].
- $\bar{\sigma} = 0.1$ [S1].
- $[a, b] = [0.001, 1.0]$ [S1].

**Edge Cases and Pitfalls:**
- **Invalid Depth Prior:** If the monocular depth estimate is unknown or invalid, the method falls back to using the rendered depth from the current network state as the prior [S2].
- **Coarse Depth Errors:** Coarse depth maps from pre-trained networks (e.g., DPT) fail to capture fine details and may be inaccurate or incorrect in many details, which can degrade rendering quality if used directly in a full-stage manner [S1]. This is mitigated by the coarse-to-fine training strategy [S1].
- **Precision and Scale:** The sources specify $a=0.001$, $b=1.0$, and $\bar{\sigma}=0.1$ [S1]. These values assume a normalized depth scale [G]. Implementers must ensure these values are consistent with the depth scale of the scene [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def normal_cdf(x, mu, sigma):
    """Standard normal CDF using math.erf."""
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))

def normal_ppf(p, mu, sigma):
    """Standard inverse normal CDF (PPF) approximation [G]."""
    # Beasley-Springer-Moro rational approximation
    if p <= 0.0: return -1e9
    if p >= 1.0: return 1e9
    a = [0, -3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [0, -5.447609879822406e+01, 1.615858368779771e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [0, -7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [0, 7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / \
               ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6])*q / \
               (((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / \
                ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1.0)

def sample_ray_truncated_depth(ray_origin, ray_direction, depth_prior, 
                               n_total=128, sigma=0.1, a=0.001, b=1.0):
    """
    Sample points along a ray using Truncated Depth-Based Sampling.
    
    Args:
        ray_origin: 3D vector, camera origin o
        ray_direction: 3D vector, viewing direction d
        depth_prior: float, estimated depth D_prior (or rendered depth if invalid)
        n_total: int, total number of samples per ray
        sigma: float, standard deviation of truncated normal
        a: float, lower bound of truncation
        b: float, upper bound of truncation
        
    Returns:
        points: array of shape (n_total, 3), 3D points along the ray
    """
    mu = depth_prior
    
    # Compute CDF at truncation bounds
    cdf_a = normal_cdf(a, mu, sigma)
    cdf_b = normal_cdf(b, mu, sigma)
    
    # Generate uniform random numbers in [cdf_a, cdf_b]
    u = np.random.uniform(cdf_a, cdf_b, n_total)
    
    # Inverse transform sampling
    z_samples = np.array([normal_ppf(p, mu, sigma) for p in u])
    
    # Convert to 3D points along the ray
    points = ray_origin + z_samples[:, np.newaxis] * ray_direction
    
    return points
```

## Subtopics

### [Coarse-to-Fine Training Strategy](10617-coarse-to-fine-training-strategy.md)
A training strategy that progressively improves depth precision to circumvent local minima and refine depth geometry. It sets itself apart from uniform training by dividing the optimization into distinct stages (coarse global, scene division, and fine local) to manage large-scale scenes or erroneous depth priors.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** TDBS improves convergence speed and accuracy of pose estimation compared to uniform sampling [S1]. It allows for more efficient point sampling and enhances scene representation capability [S2].
- **Strengths:** Explicitly exploits monocular depth priors, leading to more accurate depth geometry and faster convergence [S1]. Robust to depth noise when combined with inter-frame point constraints [S1].
- **Limitations:** Relies on the quality of the monocular depth prior. Coarse or inaccurate depth estimates can degrade rendering quality if not handled by a coarse-to-fine strategy [S1].
- **When to Use:** When monocular depth priors are available and the goal is to optimize both NeRF and camera poses jointly, especially in scenarios where uniform sampling is inefficient or inaccurate [S1].
- **When Not to Use:** When high-quality depth priors are unavailable and the fallback to rendered depth is insufficient, or when fine geometric details are critical and the coarse depth prior is significantly inaccurate [S1].

## Background
Truncated Depth-Based Sampling (TDBS) was proposed in the TD-NeRF paper [S1] to address the challenge of jointly optimizing neural radiance fields and camera poses without given camera poses [S1]. It builds on the observation that monocular depth priors can guide ray sampling more effectively than uniform sampling [S1]. The method was introduced to improve convergence speed and accuracy of pose estimation [S1]. It differs from NoPe-NeRF by explicitly using the truncated normal distribution for sampling [S1]. The approach has been further explored in the context of incremental joint learning for large-scale scenes [S2].

## Sources
[S1] TD-NeRF: Novel Truncated Depth Prior for Joint Camera Pose and Neural Radiance Field Optimization, https://doi.org/10.1109/iros58592.2024.10802634, fetched 2026-10-26
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
