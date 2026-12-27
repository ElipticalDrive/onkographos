# Step Function Resampling

Also called: Inner/Outer Measures, Resample Step Function

## Overview
Step Function Resampling constructs inner and outer measures to resample a step function defined by endpoints $t_p$ and values $v_p$ into new intervals defined by endpoints $t$ [S1, S2, unofficial]. It solves the problem of aggregating discrete step-function data into a new grid, providing bounds (inner/outer) or exact integrals depending on the mode [S2, unofficial]. It is distinguished from its siblings by its explicit construction of inner and outer measures for query points, whereas [Blurring a Step Function](4383-blurring-a-step-function.md) focuses on smoothing and [Interval Sampling](7970-interval-sampling.md) derives boundaries from centers [S1, S2, unofficial].

## How it works
**Inputs:**
- Original step function endpoints: $t_p$ (shape $N$), values: $v_p$ (shape $N$) [S1, S2, unofficial].
- New interval endpoints: $t$ (shape $M$) [S2, unofficial].
- Parameter `use_avg`: Boolean. If `False`, returns the sum of the step function over each interval. If `True`, returns the average value weighted by interval width [S1, S2, unofficial].
- Parameter `eps`: Small value to prevent division by zero when `use_avg=True`. Default is `torch.finfo(t.dtype).eps` [S1, unofficial].

**Outputs:**
- Resampled values $v$ (shape $M-1$), representing the step function over the new intervals defined by $t$ [S2, unofficial].

**Data Structures:**
- Cumulative sum arrays (`cy1`, `acc`, `acc0`) of size $N+1$ [S1, S2, unofficial].
- Index arrays for search operations [G].

**Steps:**
1. **Handle `use_avg=True`:**
   - Compute interval widths of the original step function: $w_p = \text{diff}(t_p)$ [S1, S2, unofficial].
   - Resample the weighted values $v_p \cdot w_p$ using sum mode to get numerator $v_{numer}$ [S1, unofficial].
   - Resample the widths $w_p$ using sum mode to get denominator $v_{denom}$ [S1, unofficial].
   - Compute average: $v = \frac{v_{numer}}{\max(\epsilon, v_{denom})}$ [S1, unofficial].
   - Return $v$.
2. **Handle `use_avg=False` (Sum Mode):**
   - Compute cumulative sum of values with leading zero: $cy1 = [0, \text{cumsum}(v_p)]$ [S1, unofficial].
   - Find insertion indices of new endpoints $t$ into original endpoints $t_p$: $idx_{lo}, idx_{hi} = \text{searchsorted}(t_p, t)$ [S1, unofficial].
   - Gather cumulative values at indices: $cy1_{lo} = \text{take\_along\_dim}(cy1, idx_{lo})$ and $cy1_{hi} = \text{take\_along\_dim}(cy1, idx_{hi})$ [S1, unofficial].
   - Compute outer measure: $y_{0,outer} = cy1_{hi}[1:] - cy1_{lo}[:-1]$ [S1, unofficial].
   - Compute inner measure: $y_{0,inner} = \text{where}(idx_{hi}[:-1] \le idx_{lo}[1:], cy1_{lo}[1:] - cy1_{hi}[:-1], 0)$ [S1, unofficial].
   - Alternatively, compute cumulative sum $acc = \text{cumsum}(v_p)$, prepend zeros to get $acc0$, interpolate $acc0$ at $t$, and take differences to get $v$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def step_function_resampling(tp, vp, t, use_avg=False, eps=1e-8):
    """
    Resamples a step function defined by endpoints tp and values vp into new intervals t.
    
    Args:
        tp: Tensor of shape (N,), original step function endpoints.
        vp: Tensor of shape (N,), original step function values.
        t: Tensor of shape (M,), new interval endpoints.
        use_avg: Boolean. If True, returns weighted average. If False, returns sum.
        eps: Small value to prevent division by zero.
        
    Returns:
        v: Tensor of shape (M-1,), resampled values.
    """
    if use_avg:
        wp = torch.diff(tp, dim=-1)
        v_numer = step_function_resampling(tp, vp * wp, t, use_avg=False, eps=eps)
        v_denom = step_function_resampling(tp, wp, t, use_avg=False, eps=eps)
        return v_numer / torch.clamp_min(v_denom, eps)
    
    acc = torch.cumsum(vp, dim=-1)
    acc0 = torch.cat([torch.zeros_like(acc[..., :1]), acc], dim=-1)
    acc0_resampled = sorted_interp(t, tp, acc0)
    return torch.diff(acc0_resampled, dim=-1)

def sorted_interp(x, xp, fp):
    """
    Linear interpolation assuming xp is sorted.
    Handles edge cases by clamping x to [xp[0], xp[-1]].
    """
    x_clamped = torch.clamp(x, min=xp[0], max=xp[-1])
    indices = torch.searchsorted(xp, x_clamped, side='right') - 1
    indices = torch.clamp(indices, min=0, max=len(xp)-2)
    x0, x1 = xp[indices], xp[indices + 1]
    y0, y1 = fp[indices], fp[indices + 1]
    slope = (y1 - y0) / (x1 - x0 + 1e-8)
    return y0 + slope * (x_clamped - x0)
```

**Edge Cases and Pitfalls:**
- Division by zero in `use_avg=True` mode is handled by `clamp_min(eps)` [S1, unofficial].
- If $t_p$ contains duplicate values, `diff` may produce zero-width intervals, leading to potential numerical instability if not handled by `eps` [G].
- The `searchsorted` operation assumes $t_p$ is sorted; if not, it must be sorted first, and $v_p$ reordered accordingly [G].
- If $t$ contains values outside the range of $t_p$, interpolation should clamp or extrapolate depending on requirements. The provided pseudocode clamps [G].

## Subtopics

### [Interval Sampling](7970-interval-sampling.md)
Interval Sampling is a step function resampling method that derives interval boundaries from sampled centers rather than evaluating the function at discrete points. It ensures resulting intervals are symmetric around the chosen centers by reflecting adjacent midpoints to determine boundaries. It operates within a specified domain and is distinct from sibling methods like Max Dilation and CDF Integration.

### [Max Dilation](8984-max-dilation.md)
Max Dilation resamples a non-negative step function or weight distribution by expanding its support intervals via max-pooling, effectively smoothing or widening the distribution. It builds on [Step Function Resampling](7924-step-function-resampling.md) by providing a specific weight transformation logic that prioritizes peak preservation over mass integration.

### [CDF Integration from Weights](12191-cdf-integration-from-weights.md)
Computes the cumulative distribution function (CDF) from a set of discrete weights that sum to 1, treating them as a step function. It preserves the integral mass of the distribution rather than finding local extrema, and serves as the inverse operation to [Weight-PDF Conversion](12194-weight-pdf-conversion.md) [G].

### Soft Heaviside Approximations
Soft Heaviside Approximations provide differentiable approximations of the step function using smooth functions [S3]. Common approximations include:
- Gaussian approximation: $x \mapsto \frac{1}{2} \left( 1 + \text{erf} \frac{x}{\sqrt{2}} \right)$ [S3].
- Laplace approximation: $x \mapsto \begin{cases} \frac{1}{2} \exp(x) & \text{if } x \le 0 \\ 1 - \frac{1}{2} \exp(-x) & \text{if } x \ge 0 \end{cases}$ [S3].
- Logistic approximation: $x \mapsto \frac{1}{1 + \exp(-x)}$ [S3].
These are used in differentiable rendering contexts where gradients through discontinuities are required [S3]. Training parameters for such approximations in specific implementations include a batch size of 64, 250,000 total steps, a learning rate schedule of $10^{-4}$ for steps 0–150,000 and $3 \cdot 10^{-5}$ for steps 150,001–250,000, and a temperature parameter $\tau$ decreased by a factor of 0.3 after step 150,000 [S3].

### Temporal Step Function Resampling
Temporal Step Function Resampling applies step function resampling over time, often for bolometer signals or time-series data [S4, unofficial]. For each target time $t$ in new time points, it finds the closest indices $i_0$ and $i_1$ in the original time array such that $|bolo_t - t|$ and $|bolo_t - (t + dt)|$ are minimized, where $dt = 0.005$ [S4, unofficial]. It then computes the mean of the signal over the interval $[i_0, i_1+1]$ [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \log N + M \log N)$ for sorting and search operations, where $N$ is the number of original intervals and $M$ is the number of new intervals [G]. The cumulative sum and interpolation steps are linear $O(N + M)$ [G].
- **Memory Complexity:** $O(N + M)$ for storing cumulative sums and interpolated values [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Provides exact integrals (sum mode) or weighted averages efficiently. Inner/outer measures provide bounds for uncertainty quantification [S1, unofficial].
- **Limitations:** Assumes sorted input endpoints. Does not handle overlapping intervals in the original step function unless pre-processed [G].
- **When to use:** When resampling discrete step-function data to a new grid is required, especially in differentiable rendering pipelines where gradients are needed [S3].
- **When not to use:** When the input data is not a step function or when higher-order interpolation is required [G].

## Background
Step Function Resampling is a technique used in volume rendering and differentiable rendering to handle discontinuous functions [G]. It is built upon the concept of inner and outer measures to provide bounds for integration over intervals [G]. Soft Heaviside approximations for step functions have been used in differentiable rendering to enable gradient-based optimization, as seen in GenDR [S3]. Temporal resampling techniques are applied in plasma tomography for processing bolometer signals [S4, unofficial].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S3] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
[S4] diogoff/plasma-tomography, https://github.com/diogoff/plasma-tomography, fetched 2026-10-27 (unofficial)
