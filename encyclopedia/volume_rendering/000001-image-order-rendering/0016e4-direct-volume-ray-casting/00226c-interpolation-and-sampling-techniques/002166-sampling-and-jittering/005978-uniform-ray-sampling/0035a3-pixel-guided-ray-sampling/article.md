# Pixel-guided ray sampling
Also called: Color-guided sampling, Pc sampling

## Overview
Pixel-guided ray sampling is a non-uniform sampling strategy that calculates a prior probability distribution based on the color variation (standard deviation) within pixel neighborhoods to identify high-information regions and sample rays accordingly [S1]. It addresses the inefficiency of uniform sampling by targeting areas with high color variance, assuming they contain richer texture or density details [S1].

## How it works
**Inputs and Outputs:**
- Image $I_i$ with height $H_i$ and width $W_i$ [S1].
- Pixel color values $c(u, v)$ for each pixel $(u, v)$ where $u \in [0, H_i]$ and $v \in [0, W_i]$ [S1].
- A probability distribution $P'_c(u, v)$ over the image domain [S1].
- Sampled rays $r_i(u, v)$ drawn from pixels according to $P'_c(u, v)$ [S1].

**Data Structures:**
- `colors`: A 2D array or tensor of shape $(H_i, W_i, C)$, where $C$ is the number of color channels (e.g., 3 for RGB) [G].
- `prob_map`: A 2D array of shape $(H_i, W_i)$ storing the normalized probability $P'_c(u, v)$ for each pixel [G].

**Parameters:**
- $n$: The size of the pixel neighborhood for computing standard deviation. Default value: 3 [S1].
- Threshold multiplier: 0.01, used to compute the lower bound threshold $s = 0.01 \times \text{mean}(P_c)$ [S1].

**Steps:**
1. **Compute Local Mean Color:** For each pixel $(u, v)$, compute the mean color $\bar{c}(u, v)$ of the $n \times n$ neighborhood centered at $(u, v)$ [S1]. The neighborhood indices $x'$ and $y'$ range from $u - \frac{n-1}{2}$ to $u + \frac{n-1}{2}$ and $v - \frac{n-1}{2}$ to $v + \frac{n-1}{2}$ respectively [S1].
2. **Compute Color Standard Deviation ($P_c$):** Calculate the standard deviation of colors in the neighborhood for each pixel $(u, v)$ [S1]. This value $P_c(u, v)$ represents the local color variation intensity [S1]. The standard deviation is computed using the variance identity for computational efficiency:
   $$ P_c(u, v) = \sqrt{E(c(x', y')^2) - E(c(x', y'))^2} $$
   where $E(\cdot)$ denotes the mean over the $n \times n$ neighborhood [S1]. Note: The source text contains a typo in the formula representation, but the standard identity implies subtracting the square of the mean from the mean of the squares [S1].
3. **Compute Global Statistics:** Find the maximum value of $P_c$ across the entire image: $P_{max} = \max_{u,v} (P_c(u, v))$ [S1]. Compute the mean of $P_c$ across the entire image: $P_{mean} = \text{mean}_{u,v} (P_c(u, v))$ [S1].
4. **Define Lower Bound Threshold ($s$):** Calculate the threshold $s$ to prevent underfitting by ensuring minimum sampling probability: $s = 0.01 \times P_{mean}$ [S1].
5. **Normalize Probability Distribution ($P'_c$):** Apply clamping and normalization to generate the final probability distribution $P'_c(u, v)$:
   $$ P'_c(u, v) = \frac{\text{clamp}(P_c(u, v), s, P_{max})}{P_{max}} $$
   Here, $\text{clamp}(val, min, max)$ restricts $val$ to the range $[min, max]$ [S1]. This ensures that pixels with very low color variation (potentially $P_c=0$) are assigned a minimum probability $s/P_{max}$, while high-variation pixels are scaled relative to the maximum observed variation [S1]. After normalization, the distribution $P'_c(u, v)$ lies within the interval $[0, 1]$ [S1].
6. **Sample Rays:** Sample rays $r_i(u, v)$ from pixel coordinates $(u, v)$ according to the probability distribution $P'_c(u, v)$ [S1]. This replaces the uniform distribution typically used in ray casting for training radiance fields [S1]. The actual ray generation step (e.g., stratified or Poisson-disk sampling weighted by $P'_c$) is a standard Monte Carlo procedure [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pixel_guided_ray_sampling(colors, n=3, alpha=0.01):
    """
    Compute pixel-guided probability distribution for ray sampling.
    
    Args:
        colors: np.ndarray of shape (H, W, C), pixel colors.
        n: int, neighborhood size (default 3).
        alpha: float, threshold multiplier (default 0.01).
        
    Returns:
        prob_map: np.ndarray of shape (H, W), normalized probability distribution.
    """
    H, W, C = colors.shape
    
    # Step 1 & 2: Compute local mean and standard deviation P_c
    # The source formula is scalar. We compute intensity as the mean of RGB channels [G].
    intensity = np.mean(colors, axis=2)  # Shape (H, W)
    
    # Step 3: Global Statistics & Step 4: Threshold s
    # We compute mean and mean-of-squares via a box filter to get P_c first.
    pad = n // 2
    padded = np.pad(intensity, pad, mode='constant')  # Zero-padding for boundaries [G]
    
    # Efficient 2D box filter using cumulative sums [G]
    def box_filter_2d(img, k):
        csum = np.cumsum(np.cumsum(np.pad(img, k//2, mode='constant'), axis=0), axis=1)
        h, w = img.shape
        return (csum[k:, k:] - csum[k:, :-k] - csum[:-k, k:] + csum[:-k, :-k]) / (k * k)
    
    mean_int = box_filter_2d(intensity, n)
    mean_sq_int = box_filter_2d(intensity**2, n)
    
    # Variance and Standard Deviation P_c
    variance = mean_sq_int - mean_int**2
    variance = np.maximum(variance, 0)  # Clamp to 0 to avoid numerical errors [G]
    P_c = np.sqrt(variance)
    
    P_max = np.max(P_c)
    P_mean = np.mean(P_c)
    s = alpha * P_mean
    
    # Step 5: Normalize
    # Clamp P_c between s and P_max, then divide by P_max
    prob_map = np.clip(P_c, s, P_max) / P_max
    
    return prob_map
```

**Edge Cases and Pitfalls:**
- **Boundary Pixels:** The source does not specify how to handle pixels at the image boundary where the $n \times n$ neighborhood extends outside the image [S1]. Zero-padding is used in the implementation [G].
- **Zero Variance:** If all pixels in a neighborhood have identical color, $P_c(u, v) = 0$ [S1]. The clamping step ensures this pixel still has a non-zero probability $s/P_{max}$, preventing it from being ignored entirely [S1].
- **Numerical Precision:** The variance calculation $E(c^2) - E(c)^2$ can suffer from catastrophic cancellation if color values are large and the variance is small [G]. Clamping variance to zero or using a two-pass algorithm is recommended [G].
- **Color Space:** The source uses "pixel colors $c$" but the formula is scalar [S1]. The implementation computes intensity as the mean of RGB channels to match the scalar formula [G].

## Subtopics

### [Depth-guided ray sampling](7815-depth-guided-ray-sampling.md)
Depth-guided ray sampling is a ray sampling strategy that uses depth information to concentrate sample points near geometric boundaries and object surfaces. It complements pixel-guided sampling by targeting areas with abrupt depth changes rather than color variation. The method addresses the inefficiency of uniform sampling, which often misses object surfaces and degrades rendering quality.

## Operating characteristics
- **Time Complexity:** Computing the probability map requires a box filter over the image, which is $O(H \times W \times n^2)$ naively or $O(H \times W)$ with separable filters or cumulative sums [G]. Sampling rays is $O(N)$ where $N$ is the number of rays [G].
- **Memory Complexity:** Requires storing the probability map $P'_c$, which is $O(H \times W)$ [S1].
- **Strengths:** Focuses computational resources on high-information regions (sharp color differences), potentially improving reconstruction quality in textured areas [S1].
- **Limitations:** Relies on color variation, which may not always correlate with geometric complexity or density boundaries [G].
- **When to Use:** When training radiance fields or volume rendering where texture detail is important and color variation is a good proxy for information richness [S1].

## Background
Pixel-guided ray sampling was introduced in the context of efficient ray sampling for radiance fields reconstruction [S1]. It is based on the intuition that pixels with substantial color differences from their surroundings encompass more scene details, while identical colors contain less information [S1]. The method was proposed to replace uniform sampling during the training of neural radiance fields (NeRF) to improve efficiency and quality [S1].

## Sources
[S1] Efficient ray sampling for radiance fields reconstruction, https://doi.org/10.1016/j.cag.2023.11.005, fetched 2026-10-27
